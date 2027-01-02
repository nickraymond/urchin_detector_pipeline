"""The YOLOX trainer behind the train job (S8 bite 4b; the interface is in app/train/worker.py).

The loop and its numbers are Nick's earlier trainer's, the known-good start
(`ADIN_SPI_OpenMV/ml/yolox_urchin/train.py` @ 994b8c2): YOLOX's own loss (SimOTA; `model(imgs,
targets)` in train mode), SGD + Nesterov, peak lr 0.01 / 64 x batch, linear warm-up over 3 epochs
(at most 1500 steps), cosine decay to 5 %, weight decay 5e-4 on conv / linear weights only, EMA
with ramped decay, BatchNorm eps 1e-3 and momentum 0.03.

The model is S6's definition (`app.modeldefs.yolox.build_model`: Nano / Tiny with the plain first
layer, the variant that compiled for both NPUs). Samples come from a frozen dataset version
(app/datasets/loaders.py) through app/train/samples.py; their order and augmentation are fixed by
(seed, epoch, index), so a run paused mid-epoch continues with exactly the steps it had left.

Review flags (spec "What gets trained"; D66; `loaders.run_frames`): frames with split check "no"
and frames with none of the run's classes fully checked are left out by the loader. A frame with
every class of the run fully checked trains as usual and is the only kind used for validation.
A frame with only some of them checked trains on its labeled boxes only: its box, class and
"object here" losses count, and the "nothing here" part of YOLOX's objectness loss is switched
off for the whole frame (`BoxesOnlyBCE`), because an animal of the unchecked class may sit there
unlabeled and objectness has no class. A labeled box of a class that is not fully checked on a
frame is not a target; it is painted over in grey so it teaches nothing either way.

Pre-training (spec stage 7; TRACKER S8 bite 3): a run whose recipe says `data: "outside"`
trains on the version's public sources only (app/datasets/outside.py `samples`; their train and
valid splits, one class, "urchin") and records them in `outside_used`. Another run may start from
such a model (`start.kind: "pretrained"`): at its first start the EMA weights of that model's
`checkpoints/best.pt` are loaded into every tensor of the same name and shape, except the
class-score layers (`head.cls_preds.*`) when the two models' class lists differ: those keep
their fresh values, also when only the number of classes is the same. What was loaded is in the
run record.
Published weights: YOLOX's COCO weights only, on Nick's word (D209; D62 kept them out before).

Each epoch ends with a check on the validation frames as S9 will score test frames (D90): each whole
frame at the model's eval factor, in overlapping tiles of the canvas (app/train/tiles.py), detections
merged across the seams; no colour, blur or haze; recall and precision at IoU 0.5, score 0.3, all
classes together, from the EMA weights. A few whole frames are saved with boxes drawn in `val_frames/`.

Device (D65): the Apple GPU when it is there. Its gradients were wrong at first (PR 72) because
the batch was laid out channels-last in memory (`from_numpy(NHWC).permute(...).float()` keeps
that layout), and in YOLOX's training graph the Apple GPU then gives wrong weight gradients
(measured 2026-11-27 on torch 2.10.0 and 2.13.0; right on the CPU; a plain conv stack is right in
both layouts, so the operation at fault is not isolated). `_batch` now hands over a contiguous
tensor. That alone is not a promise, so `load()` checks one small batch on both devices before
each start: if the gradients differ, the run uses the CPU and says so.
"""

from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from app import modeldefs
from app.datasets import loaders, versions
from app.modeldefs import yolox as ydef
from app.train import samples, tiles, yolox_mps

MAX_BOXES = 120          # targets per canvas (the earlier trainer's cap)
VAL_SCORE, VAL_IOU, NMS_IOU = 0.3, 0.5, 0.45
VAL_FRAMES = 4
DRAW_MAX = 1024         # px: the longer side of a drawn validation frame
GPU_CHECK_FRAMES, GPU_CHECK_LIMIT = 8, 0.05   # load(): devices agreeing give about 0.002; the margin of D65a
GPU_CHECK_MORE, GPU_CHECK_WILD = 4, 10   # batches more when the first one disagrees: rounding can decide a near tie in one
                         # batch (D246), which gave up to 1.9; over 10 is a fault at once
MAX_DETECTIONS = 100     # per canvas, as YOLOX's own evaluation keeps; an untrained head can fire
                         # on thousands of cells, which made one validation pass take 58 s (seen)
GREY = samples.GREY


class BoxesOnlyBCE(torch.nn.Module):
    """YOLOX's `bcewithlog_loss` (BCE with logits, no reduction) with one addition (D66). YOLOX's
    loss calls it twice per batch (`yolo_head.py` `get_losses` @ 6ddff48): first for "is there an
    object" on every anchor of every image, shape (images x anchors, 1), then for the class
    scores of the matched anchors. For an image flagged boxes-only, the first call's loss is
    zeroed on every anchor that has no object, so the image teaches "object here" on its labeled
    boxes and never "nothing here" (it has no objectness loss term there; the image still takes
    part in the batch's BatchNorm statistics). `begin()` is called before each forward pass."""

    def __init__(self):
        super().__init__()
        self.neg_ok, self.anchors, self.calls = None, 0, 0

    def begin(self, neg_ok, anchors: int = 0) -> None:
        """neg_ok: one bool per image of the coming batch (True = fully checked), or None.
        anchors: the model's anchors per image, so the objectness call can be told for sure
        (a one-class model's class call has one column too)."""
        self.neg_ok, self.anchors, self.calls = neg_ok, anchors, 0

    def forward(self, pred, target):
        loss = torch.nn.functional.binary_cross_entropy_with_logits(pred, target, reduction="none")
        self.calls += 1
        if self.calls == 1 and self.neg_ok is not None and not bool(self.neg_ok.all()):
            n = self.neg_ok.numel()
            if pred.dim() != 2 or pred.shape[1] != 1 or pred.shape[0] != n * self.anchors:
                raise RuntimeError("YOLOX's loss no longer computes the objectness loss first, "
                                   f"over every anchor (got shape {tuple(pred.shape)} for {n} "
                                   f"images of {self.anchors} anchors): BoxesOnlyBCE must be "
                                   "adapted to this YOLOX commit.")
            keep = self.neg_ok.repeat_interleave(pred.shape[0] // n).view(-1, 1) | (target > 0)
            loss = loss * keep.to(loss.dtype)
        return loss


def outside_samples(folder: Path, version: int, outside_dir) -> tuple[dict, list[dict]]:
    """Every outside source of a version as one class (index 0): ({"train": [...], "valid": [...]} samples as the
    trainer reads them, [{key, licence, attribution}] per source). Also S11's calibration tiles (app/fit/trained.py)."""
    from app.datasets import outside, versions
    manifest, _ = loaders.load(folder, version)
    entries = manifest.get("outside") or []
    if not entries or not outside_dir:
        raise RuntimeError(
            f"Dataset version {version} holds no outside data, or outside_data_dir is not set "
            "in config.local.toml: a run on outside data needs both.")
    vdir = versions.root(folder) / f"v{int(version)}"
    # shrunk copies of the outside photos (12 MP JPEG decoding was most of a step's time): in the data
    # folder, never in the outside folder, which is read-only (TRACKER S8)
    cache = outside_cache(folder)
    got, used = {"train": [], "valid": []}, []
    for e in entries:
        if not outside.BY_KEY.get(e["key"], {}).get("allowed"):
            raise RuntimeError(f"{e['key']} is not an allowed outside source.")
        rows = vdir / "outside" / e["rows"]       # the frozen list of images and boxes
        if not rows.is_file() or versions.sha256_file(rows) != e["sha256"]:
            raise RuntimeError(f"{rows} is missing or no longer matches the hash in the "
                               "version's manifest: the dataset version was changed by hand.")
        for split in got:
            for r in outside.samples(Path(outside_dir), vdir, e, split):
                got[split].append({**r, "boxes": [[0, *b] for b in r["boxes"]],
                                   "checked": [0], "ignore": [], "cache": str(cache)})
        # QE PR 90: the source's attribution text travels with the model, not only its key and licence
        used.append({**outside.attribution_of(e["key"]), "licence": e["licence"]})
    return got, used


def outside_cache(project_folder: Path) -> Path:
    """<data_dir>/cache/outside_images/: shrunk copies of outside images, shared by every project (the data
    folder is two levels above a project). Safe to delete: copies are made again as needed."""
    return Path(project_folder).parents[1] / "cache" / "outside_images"


def pick_device(wanted: str | None) -> str:
    if wanted in ("cpu", "mps", "cuda"):
        return wanted
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU of [cx, cy, w, h] boxes: (len(a), len(b))."""
    a1, a2 = a[:, None, :2] - a[:, None, 2:] / 2, a[:, None, :2] + a[:, None, 2:] / 2
    b1, b2 = b[None, :, :2] - b[None, :, 2:] / 2, b[None, :, :2] + b[None, :, 2:] / 2
    inter = np.clip(np.minimum(a2, b2) - np.maximum(a1, b1), 0, None).prod(-1)
    return inter / (a[:, None, 2:].prod(-1) + b[None, :, 2:].prod(-1) - inter + 1e-9)


def decode(maps, strides=ydef.STRIDES, score=VAL_SCORE) -> list[np.ndarray]:
    """The exported raw maps (app.modeldefs.yolox.export_module) -> per image an array of
    [cx, cy, w, h, score, class index], after NMS per class."""
    from torchvision.ops import batched_nms
    rows = []
    for out, stride in zip(maps, strides):
        out = out.float().cpu()
        b, ch, h, w = out.shape
        ys, xs = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        grid = torch.stack((xs, ys), 0).to(out.dtype)
        rows.append(torch.cat([(out[:, :2] + grid) * stride, out[:, 2:4].exp() * stride,
                               out[:, 4:]], 1).flatten(2))
    pred = torch.cat(rows, 2).permute(0, 2, 1)            # (B, anchors, 5 + classes)
    found = []
    for p in pred:
        conf, cls = (p[:, 4:5] * p[:, 5:]).max(1)
        keep = conf >= score
        p, conf, cls = p[keep], conf[keep], cls[keep]
        if len(conf) > 10 * MAX_DETECTIONS:           # keep NMS itself cheap
            top = conf.topk(10 * MAX_DETECTIONS).indices
            p, conf, cls = p[top], conf[top], cls[top]
        xyxy = torch.cat([p[:, :2] - p[:, 2:4] / 2, p[:, :2] + p[:, 2:4] / 2], 1)
        k = batched_nms(xyxy, conf, cls, NMS_IOU)[:MAX_DETECTIONS]   # best scores first
        found.append(torch.cat([p[k, :4], conf[k, None], cls[k, None].float()], 1).numpy())
    return found


class Trainer:
    LOSS_PARTS = ("iou_loss", "conf_loss", "cls_loss")     # the epoch line's loss parts (the loss dict's keys)

    def __init__(self, model_dir, recipe: dict, job: dict):
        self.dir, self.arch, self.t = Path(model_dir), recipe["arch"], recipe["train"]
        limits = job.get("limits") or {}
        self.device = pick_device(limits.get("device"))
        self.note, self.warning, self.gpu_check, self.no_valid, self.no_background = "", "", None, "", ""
        self.threads = int(limits.get("threads") or 4)
        torch.set_num_threads(self.threads)
        self.seed, self.canvas = int(self.t["seed"]), int(self.t["tile"])
        self.batch = int(self.t.get("batch") or 32)
        self.preset = self.t["augment"]
        # TRACKER S8: mosaic, a recipe option (off unless the recipe says; a recipe from before it has none), off for
        # the last `mosaic_off_last` epochs as in the earlier v2 recipe
        self.mosaic = float(self.t.get("mosaic") or 0.0)
        self.mosaic_off_last = int(self.t.get("mosaic_off_last") or 0)
        folder, version = self.dir.parents[1], self.t["dataset"]["version"]
        self.ids = list(self.t["class_ids"])
        self.start = self.t.get("start") or {"kind": "scratch"}
        if self.start.get("kind") not in ("scratch", "pretrained", "published"):
            raise RuntimeError(f"This trainer cannot start from {self.start.get('kind')} weights; "
                               "the recipe asks for them. Start from scratch, from a model "
                               "pre-trained here or from published weights (D209).")
        if self.start.get("kind") == "published":        # D209: checked before any work, not at the first epoch
            from app.train import starting
            if self.start.get("size") != self.arch.get("size"):
                raise RuntimeError(f"{self.start.get('name')} are {self.start.get('size')} weights; this run is "
                                   f"{self.arch.get('size')}.")
            self.published_file, problem = starting.published_path(self.dir.parents[3], self.start["name"])
            if problem:
                raise RuntimeError(problem)
        self.start_used = {"kind": "scratch"}
        self.outside_used = []
        if self.t.get("data") == "outside":
            self._outside_samples(folder, version, job.get("outside_dir"))
        else:
            full, boxes_only = loaders.run_frames(
                self._samples(folder, version, "train"), self.ids)
            self.no_background = loaders.background_warning(full, boxes_only)
            self.train = full + [{**s, "boxes_only": True} for s in boxes_only]
            self.valid, out_valid = loaders.usable(self._samples(folder, version, "valid"), self.ids)
            self.boxes_only, self.left_out = len(boxes_only), {"train": 0, "valid": out_valid}
            loaders.need_validation(self.valid)
            if not self.train:
                raise RuntimeError(f"Dataset version {version} has no training frame for these "
                                   "classes (see the Datasets page: what training will see).")
            for s in self.train[:1] + self.valid[:1]:
                loaders.verify_image(s)
        # D90: validation sees each whole frame at one factor from the training split, in tiles; worked out
        # at the run's first start and kept in recipe.json (the worker writes it), so a resume reuses it
        self.eval_scale = self.t.get("eval_scale") or self._eval_scale()
        factor = self.eval_scale["factor"]
        self.eval_overlap = int(self.t["eval_overlap"]) if "eval_overlap" in self.t else (
            tiles.overlap_of(self.train, self.eval_scale, self.canvas)[0] if factor else 0)
        # capped at half a canvas: the largest training objects may then be cut in every tile (QE PR 111)
        self.eval_overlap_capped = self.t.get("eval_overlap_capped", bool(
            factor and tiles.overlap_of(self.train, self.eval_scale, self.canvas)[1]))
        self.steps = max(1, len(self.train) // self.batch) if len(self.train) >= self.batch \
            else 1                                    # a tiny dataset: one short batch per epoch
        self.epochs = int(self.t["epochs"])
        # Lead call (D90): validate every val_every epochs and always the last; a recipe from before the
        # setting validated every epoch and keeps doing so
        self.val_every = max(1, int(self.t.get("val_every") or 1))
        self.model = self.opt = self.ema = None
        self.ema_updates = 0
        self.best = -1.0
        self.partial = None      # loss sums of an epoch paused part-way (kept in the checkpoint)

    def _eval_scale(self) -> dict:
        """One factor per model (D90): the cameras' tools cut their tiles with it. By each still's height when the dataset is
        validated or tested on stills of another height than it trains on (D270)."""
        if self.t.get("data") == "outside":
            return tiles.eval_scale(self.train)
        made = next((m for m in versions.list_versions(self.dir.parents[1]) if m["number"] == self.t["dataset"]["version"]), None)
        other = {f["height"] for f in (made or {}).get("frames", []) if f["split"] in ("valid", "test") and f.get("split_ok") != "no"}
        return tiles.eval_scale_for_set(self.train, other, self.canvas)

    def _outside_samples(self, folder: Path, version: int, outside_dir) -> None:
        """A pre-training run: every outside source of the version, as one class (index 0)."""
        got, used = outside_samples(folder, version, outside_dir)
        self.ids = [0]
        self.outside_used.extend(used)
        self.train, self.valid = got["train"], got["valid"]
        self.boxes_only, self.left_out = 0, {"train": 0, "valid": 0}
        if not self.train:
            raise RuntimeError(f"The outside data of version {version} has no training image.")
        if not self.valid:               # a source without a validation list: said, not refused
            self.no_valid = ("No validation images in this version's outside data: the run has "
                             "no validation curve, and the weights kept as best.pt are the last "
                             "epoch's.")
        for s in self.train[:1] + self.valid[:1]:     # frozen by size in bytes (DESIGN, bite 3)
            p = Path(s["image"])
            if not p.is_file() or p.stat().st_size != s["bytes"]:
                raise RuntimeError(f"{p} is missing or no longer the size the version froze: "
                                   "the outside data folder was changed.")

    def _load_start(self) -> None:
        """A fresh run that starts from a model pre-trained here: its best EMA weights go into
        every tensor of the same name and shape."""
        # a start from another project of the same data folder (Lead call, lead 8) names it; else this project
        base = (self.dir.parents[2] / str(self.start["project"]) / "models") if self.start.get("project") else self.dir.parent
        src = base / str(self.start.get("model")) / "checkpoints" / "best.pt"
        if not src.is_file():
            raise RuntimeError(f"The starting model's weights are missing: {src}.")
        have = torch.load(src, map_location="cpu", weights_only=True)["model"]
        from app.train import models
        theirs = models.read_recipe(src.parents[1])["arch"].get("classes")
        same_classes = theirs == self.arch["classes"]   # "urchin" is not "sea star" (QE PR 90)
        mine = self.model.state_dict()
        take = {k: v.to(mine[k].dtype) for k, v in have.items()
                if k in mine and mine[k].shape == v.shape
                and (same_classes or not k.startswith("head.cls_preds."))}
        self.model.load_state_dict(take, strict=False)
        fresh = sorted(k for k in mine if k not in take)
        self.start_used = {"kind": "pretrained", "model": self.start["model"],
                           "tensors_loaded": len(take), "tensors_fresh": len(fresh),
                           "fresh": fresh[:12], "its_classes": theirs}

    def _load_published(self) -> None:
        """D209: a fresh run from published YOLOX weights (COCO): every tensor of the same name and shape, except the
        80-class score layer. The plain first layer (ours: 3 input channels) and, on yoloxproto, the mask branch have
        no match and start fresh; a ReLU6 model takes weights trained with SiLU. All of it is recorded."""
        have = torch.load(self.published_file, map_location="cpu", weights_only=True)["model"]
        mine = self.model.state_dict()
        take = {k: v.to(mine[k].dtype) for k, v in have.items()
                if k in mine and mine[k].shape == v.shape and not k.startswith("head.cls_preds.")}
        self.model.load_state_dict(take, strict=False)
        fresh = sorted(k for k in mine if k not in take)
        self.start_used = {"kind": "published", "name": self.start["name"], "sha256": self.start.get("sha256"),
                           "tensors_loaded": len(take), "tensors_fresh": len(fresh), "fresh": fresh[:12],
                           "not_used": sorted(k for k in have if k not in take)[:12]}

    def describe(self) -> dict:
        import torchvision
        return {"device": self.device, "threads": self.threads,
                "warning": " ".join(w for w in (self.warning, self.no_background,
                                                self.no_valid) if w),
                "note": self.note, "batch": self.batch, "gpu_check": self.gpu_check,
                "steps_per_epoch": self.steps, "train_frames": len(self.train),
                "valid_frames": len(self.valid),
                # D66: training frames used for their labeled boxes only; validation frames
                # left out because not every class is fully checked on them
                "train_frames_boxes_only": self.boxes_only,
                "frames_left_out_not_fully_checked": self.left_out,
                # start_used: the kind really used; start_loaded: what a pre-trained start put in
                "start_used": self.start_used["kind"], "start_loaded": self.start_used,
                "outside_used": self.outside_used,
                "eval_scale": self.eval_scale, "eval_overlap": self.eval_overlap,
                "eval_overlap_capped": self.eval_overlap_capped,
                "libraries": {"torch": torch.__version__, "torchvision": torchvision.__version__,
                              "numpy": np.__version__, "yolox": ydef.CODE["commit"]}}

    # ---- model, optimizer, schedule ----

    def _samples(self, folder: Path, version: int, split: str) -> list[dict]:
        return loaders.detector_samples(folder, version, split, self.ids)["samples"]

    def _build_model(self):
        """The network to train (S10: the instance segmenter's trainer returns YOLOX plus its mask branch)."""
        return ydef.build_model(self.arch)

    def load(self) -> tuple[int, int]:
        torch.manual_seed(self.seed)
        model = self._build_model()
        yolox_mps.apply()
        model.head.bcewithlog_loss = BoxesOnlyBCE()   # no weights of its own: checkpoints unchanged
        for m in model.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.eps, m.momentum = 1e-3, 0.03
        if self.device == "mps":
            d = self._gpu_gradients_differ_by(model)
            # D65a (Lead call, lead 6): both devices against a float64 CPU pass; the GPU fails only when its error is
            # over 2x the CPU float32's plus GPU_CHECK_LIMIT. A non-smooth activation (ReLU6, D118) makes gradients
            # swing at rounding level on any device (CPU float32 vs float64: 0.33), so a fixed limit cannot tell a
            # GPU fault from rounding there; for SiLU both errors are about 0.0004
            limit = lambda d: 2 * d["cpu_vs_float64"] + GPU_CHECK_LIMIT
            right = lambda d: d["gpu_vs_float64"] <= min(limit(d), GPU_CHECK_WILD)
            # D246: where two cells of a max-pooling are equal but for rounding, the devices may pick different ones, and
            # the gradients of that batch differ although both are right. That stays small and shows in few batches: the GPU
            # is wrong when the difference is wild, or when one of a few other batches disagrees as well.
            ok, more = right(d), []
            if not ok and d["gpu_vs_float64"] <= GPU_CHECK_WILD:
                for k in range(1, GPU_CHECK_MORE + 1):
                    more.append(self._gpu_gradients_differ_by(model, k))
                    if not right(more[-1]):
                        break
                ok = right(more[-1])
            self.gpu_check = {"worst_relative_difference": round(d["gpu_vs_cpu"], 5),
                              "gpu_vs_float64": round(d["gpu_vs_float64"], 5),
                              "cpu_vs_float64": round(d["cpu_vs_float64"], 5),
                              "limit": round(limit(d), 5), "rule": f"GPU vs float64 at most 2 x CPU's + {GPU_CHECK_LIMIT} (D65a)",
                              # the same batch at every start: these frames as epoch 0 makes them
                              "frames": [f["file"] for f in self.train[:GPU_CHECK_FRAMES]]}
            if more:
                self.gpu_check["more"] = [{k: round(v, 5) for k, v in x.items()} for x in more]
                if ok:
                    self.note = (f"The Apple GPU is used: its first test batch differs from an exact pass by {d['gpu_vs_float64']:.3g}, "
                                 f"but {len(more)} other batches by {max(x['gpu_vs_float64'] for x in more):.3g} at most, so rounding decided it (D246).")
            if not ok:
                self.device = "cpu"
                self.warning = (
                    "This run trains on the CPU (slower): one test batch gave wrong gradients on the Apple GPU "
                    f"(worst difference from an exact float64 pass {d['gpu_vs_float64']:.3g}; the CPU's own rounding "
                    f"gives {d['cpu_vs_float64']:.3g}, so up to {limit(d):.3g} is rounding){', and another batch too' if more else ''}. The run's results are right; "
                    "tell the team so the GPU fault can be found.")
        self.model = model.to(self.device).train()
        decay, other = [], []
        for name, p in self.model.named_parameters():
            (decay if name.endswith("weight") and "bn" not in name else other).append(p)
        self.lr = float(self.t.get("lr") or 0.01 / 64 * self.batch)
        self.opt = torch.optim.SGD([{"params": decay, "weight_decay": 5e-4},
                                    {"params": other, "weight_decay": 0.0}],
                                   lr=self.lr, momentum=0.9, nesterov=True)
        last = self.dir / "checkpoints" / "last.pt"
        if self.start.get("kind") == "pretrained":
            if last.is_file():        # a resume: the weights are in last.pt; keep the first record
                self.start_used = {"kind": "pretrained", "model": self.start["model"],
                                   "note": "loaded at the run's first start"}
            else:
                self._load_start()
        elif self.start.get("kind") == "published":
            if last.is_file():
                self.start_used = {"kind": "published", "name": self.start["name"],
                                   "note": "loaded at the run's first start"}
            else:
                self._load_published()
        self.ema = {k: v.detach().clone().float() for k, v in self.model.state_dict().items()}
        if not last.is_file():
            return 0, 0
        ck = torch.load(last, map_location=self.device, weights_only=True)
        self.model.load_state_dict(ck["model"])
        self.opt.load_state_dict(ck["opt"])
        self.ema = {k: v.to(self.device) for k, v in ck["ema"].items()}
        self.ema_updates, self.best = ck["ema_updates"], ck.get("best", -1.0)
        self.partial = ck.get("partial")
        return ck["epoch"], ck["step"]

    def _gpu_gradients_differ_by(self, model, k: int = 0) -> dict:
        """One small batch (the k-th, as epoch k makes it) through copies of the model on the CPU in float32, the Apple GPU,
        and the CPU in float64 (the exact reference, D65a): for each pair the largest gradient difference of any parameter, as a share of that
        parameter's largest reference gradient (parameters whose gradient is next to nothing are measured against the
        largest gradient of the whole model); 1e30 when a gradient is not a number. Smooth models give about 0.0004 everywhere (measured)."""
        import copy
        n = min(GPU_CHECK_FRAMES, len(self.train))
        with ThreadPoolExecutor(self.threads) as pool:
            imgs, targets, _ = self._batch([(k * n + i) % len(self.train) for i in range(n)], pool, k, self.train, True)
        grads = {}
        for key, dev, dtype in (("cpu", "cpu", torch.float32), ("gpu", self.device, torch.float32),
                                ("exact", "cpu", torch.float64)):
            m = copy.deepcopy(model).to(dtype).to(dev).train()        # cast on the CPU first: MPS takes no float64
            m(imgs.cpu().to(dtype).to(dev), targets.cpu().to(dtype).to(dev))["total_loss"].backward()
            grads[key] = [p.grad.detach().cpu().double() for p in m.parameters() if p.grad is not None]

        def worst(a, ref):
            if not all(bool(g.isfinite().all()) for g in (*a, *ref)):       # max() passes over a NaN
                return 1e30
            top = max(float(g.abs().max()) for g in ref)
            return max(float((x - r).abs().max()) / (float(r.abs().max()) + 1e-3 * top + 1e-30) for x, r in zip(a, ref))
        return {"gpu_vs_cpu": worst(grads["gpu"], grads["cpu"]), "gpu_vs_float64": worst(grads["gpu"], grads["exact"]),
                "cpu_vs_float64": worst(grads["cpu"], grads["exact"])}

    def _lr(self, it: int) -> float:
        # the earlier rule (3 epochs, at most 1500 steps) assumed hundreds of steps per epoch;
        # with a small dataset 3 epochs can be 3 steps. So: at least 300 steps, but never more
        # than a third of the run. A guess, not measured: the NaN run that prompted it (42
        # frames, 1 step per epoch) was on the Apple GPU while its gradients were wrong (D65).
        total = self.epochs * self.steps
        warm = min(1500, max(3 * self.steps, min(300, total // 3)), max(1, total))
        if it < warm:
            return self.lr * (it + 1) / warm
        t = (it - warm) / max(1, total - warm)
        return self.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * t)))

    @torch.no_grad()
    def _ema_update(self, decay=0.9998, tau=2000) -> None:
        self.ema_updates += 1
        d = decay * (1 - math.exp(-self.ema_updates / tau))
        for k, v in self.model.state_dict().items():
            if v.dtype.is_floating_point:
                self.ema[k].mul_(d).add_(v.detach().float(), alpha=1 - d)
            else:
                self.ema[k].copy_(v)

    # ---- data ----

    def _made(self, sample: dict, epoch: int, index: int, train: bool) -> tuple[dict, np.ndarray]:
        """samples.make's canvas, and its image with the regions not fully checked painted grey."""
        on = train and self.mosaic > 0 and epoch < self.epochs - self.mosaic_off_last
        got = samples.make(sample, self.canvas, self.seed, epoch, index,
                           self.preset if train else "crop only",
                           mosaic=self.mosaic if on else 0.0, pool=self._mosaic_pool(sample) if on else None)
        return got, samples.painted(got)

    def _example(self, sample: dict, epoch: int, index: int, train: bool):
        got, img = self._made(sample, epoch, index, train)
        boxes = [[self.ids.index(c), cx, cy, w, h] for c, cx, cy, w, h in got["boxes"]][:MAX_BOXES]
        return img, boxes, not sample.get("boxes_only", False)

    def _mosaic_pool(self, sample: dict) -> list[dict]:
        """A mosaic's other frames are of the same kind: fully checked with fully checked, labeled-boxes-only with
        labeled-boxes-only, so one canvas never mixes frames that may and may not teach "nothing here"."""
        if not hasattr(self, "_pools"):
            self._pools = {k: [s for s in self.train if bool(s.get("boxes_only")) == k] for k in (False, True)}
        return self._pools[bool(sample.get("boxes_only"))]

    def _batch(self, picks: list[int], pool, epoch: int, source: list[dict], train: bool):
        made = list(pool.map(lambda i: self._example(source[i], epoch, i, train), picks))
        # NCHW and contiguous: with a channels-last layout (what permute() of the stacked images
        # leaves) YOLOX's gradients come out wrong on the Apple GPU (module docstring, D65)
        imgs = torch.from_numpy(np.ascontiguousarray(
            np.stack([m[0] for m in made]).transpose(0, 3, 1, 2))).float()
        targets = torch.zeros((len(made), MAX_BOXES, 5))
        for n, (_, boxes, *_) in enumerate(made):
            if boxes:
                targets[n, :len(boxes)] = torch.tensor(boxes, dtype=torch.float32)
        return imgs.to(self.device), targets.to(self.device), made

    # ---- one epoch ----

    def _step(self, picks: list[int], pool, epoch: int, it: int) -> dict:
        """One training step on the frames `picks`; `it` = steps since the run began (the
        learning-rate schedule's clock). Returns YOLOX's loss dict."""
        imgs, targets, made = self._batch(picks, pool, epoch, self.train, True)
        for g in self.opt.param_groups:
            g["lr"] = self._lr(it)
        self.model.head.bcewithlog_loss.begin(         # which images may teach "nothing here"
            torch.tensor([m[2] for m in made], device=self.device),
            sum((self.canvas // s) ** 2 for s in ydef.STRIDES))
        out = self.model(imgs, targets)
        self.opt.zero_grad(set_to_none=True)
        out["total_loss"].backward()
        self.opt.step()
        self._ema_update()
        return out

    def estimate(self, steps: int) -> dict:
        """Estimate (spec stage 8): time `steps` training steps after one warm-up step, then one
        validation pass. Call after load(). The weights change in memory only: no checkpoint
        and no metrics line (the worker never calls save()); the validation pass draws its
        frames into this folder's val_frames/ as it always does."""
        import time
        order = samples.order(len(self.train), self.seed, 0)
        times = []
        with ThreadPoolExecutor(self.threads) as pool:
            for i in range(steps + 1):
                at = (i % self.steps) * self.batch
                t = time.perf_counter()
                float(self._step(order[at:at + self.batch], pool, 0, i)["total_loss"].detach())
                times.append(time.perf_counter() - t)      # float() waits for the GPU
            t = time.perf_counter()
            self._validate(0, pool)
            val = time.perf_counter() - t
        return {"seconds_per_step": sum(times[1:]) / steps, "validation_seconds": val,
                "warm_up_seconds": times[0], "steps_timed": steps}

    def run_epoch(self, epoch: int, start_step: int, stop) -> dict:
        order = samples.order(len(self.train), self.seed, epoch)
        total, parts = 0.0, dict.fromkeys(self.LOSS_PARTS, 0.0)
        if start_step and self.partial and self.partial["at"] == [epoch, start_step]:
            total, parts = self.partial["total"], dict(self.partial["parts"])   # resumed mid-epoch
            done_before = start_step
        else:
            done_before = 0
        with ThreadPoolExecutor(self.threads) as pool:
            for step in range(start_step, self.steps):
                if stop():
                    self.partial = {"at": [epoch, step], "total": total, "parts": parts}
                    return {"done": False, "step": step}
                out = self._step(order[step * self.batch:(step + 1) * self.batch], pool,
                                 epoch, epoch * self.steps + step)
                loss = float(out["total_loss"].detach())
                if not math.isfinite(loss):           # fail loudly, never write NaN lines
                    raise RuntimeError(
                        f"The loss stopped being a number at epoch {epoch + 1}, step {step + 1} "
                        f"(learning rate {self._lr(epoch * self.steps + step):.5f}). The last "
                        "checkpoint is from before this epoch. Start a new run with more "
                        "epochs (a longer warm-up) or more frames.")
                total += loss
                for k in parts:
                    parts[k] += float(torch.as_tensor(out[k]).detach())
            # the epoch's mean; after a resume without the earlier steps' sums (an old
            # checkpoint), the mean of this worker's steps only
            n = max(1, self.steps - start_step + done_before)
            self.partial = None
            metrics = {"loss": round(total / n, 4),
                       **{k: round(v / n, 4) for k, v in parts.items()},
                       "lr": round(self._lr(epoch * self.steps + self.steps - 1), 6)}
            if self.validates(epoch):
                metrics.update(self._validate(epoch, pool))
        return {"done": True, "metrics": metrics}

    def validates(self, epoch: int) -> bool:
        """Is epoch (0-based) validated? Every val_every-th epoch and the last one."""
        return (epoch + 1) % self.val_every == 0 or epoch + 1 >= self.epochs

    def _val_frame(self, i: int) -> dict:
        """Validation frame i at the eval factor (D90), its not-fully-checked regions grey, cut into tiles."""
        got = samples.frame_at(self.valid[i], tiles.factor_of(self.eval_scale, self.valid[i], self.canvas), self.canvas)
        img = samples.painted(got)
        th, tw = img.shape[:2]
        cuts = []
        for ox, oy in tiles.plan(tw, th, self.canvas, self.eval_overlap):
            tile = np.full((self.canvas, self.canvas, 3), GREY, np.uint8)
            part = img[oy:oy + self.canvas, ox:ox + self.canvas]
            tile[:part.shape[0], :part.shape[1]] = part
            cuts.append((ox, oy, tile))
        truth = [[self.ids.index(c), cx, cy, w, h] for c, cx, cy, w, h in got["boxes"]]
        return {"image": img, "tiles": cuts, "truth": truth}

    @torch.no_grad()
    def _validate(self, epoch: int, pool) -> dict:
        """Recall and precision on the validation split as S9 will score it (D90): each whole frame at the
        eval factor, in overlapping tiles of the training canvas, detections merged with NMS across seams."""
        from torchvision.ops import batched_nms
        if not self.valid:
            return {}
        live = {k: v.clone() for k, v in self.model.state_dict().items()}
        self.model.load_state_dict({k: v.to(live[k].dtype) for k, v in self.ema.items()})
        detect = self._detector()
        tp = n_pred = n_true = n_tiles = 0
        out_dir = self.dir / "val_frames"
        out_dir.mkdir(exist_ok=True)
        try:
            for at in range(0, len(self.valid), self.batch):
                frames = list(pool.map(self._val_frame, range(at, min(at + self.batch, len(self.valid)))))
                flat = [(n, ox, oy, t) for n, f in enumerate(frames) for ox, oy, t in f["tiles"]]
                found: list[list[np.ndarray]] = [[] for _ in frames]
                for k in range(0, len(flat), self.batch):     # tiles in batches of the training size
                    part = flat[k:k + self.batch]
                    imgs = torch.from_numpy(np.ascontiguousarray(
                        np.stack([t for *_, t in part]).transpose(0, 3, 1, 2))).float().to(self.device)
                    for (n, ox, oy, _), det in zip(part, detect(imgs)):
                        if len(det):
                            th, tw = frames[n]["image"].shape[:2]
                            det = det[~tiles.cut_by_inner_edge(det, ox, oy, self.canvas, tw, th, self.eval_overlap)]
                            det[:, 0] += ox
                            det[:, 1] += oy
                            found[n].append(det)
                n_tiles += len(flat)
                for n, f in enumerate(frames):
                    det = np.concatenate(found[n]) if found[n] else np.zeros((0, 6), np.float32)
                    if len(det):                              # NMS again across the tiles' seams
                        t = torch.from_numpy(det)
                        xyxy = torch.cat([t[:, :2] - t[:, 2:4] / 2, t[:, :2] + t[:, 2:4] / 2], 1)
                        det = det[batched_nms(xyxy, t[:, 4], t[:, 5].long(), NMS_IOU).numpy()]
                    truth = np.array([b[1:] for b in f["truth"]], np.float32).reshape(-1, 4)
                    cls_t = [b[0] for b in f["truth"]]
                    used = set()
                    for d in det[np.argsort(-det[:, 4])] if len(det) else []:
                        iou = box_iou(d[None, :4], truth)[0] if len(truth) else np.zeros(0)
                        ok = [j for j in np.argsort(-iou) if iou[j] >= VAL_IOU and j not in used
                              and cls_t[j] == int(d[5])]
                        if ok:
                            used.add(ok[0])
                    tp, n_pred, n_true = tp + len(used), n_pred + len(det), n_true + len(truth)
                    if at + n < VAL_FRAMES:
                        self._draw(f["image"], truth, det, out_dir / f"val_{at + n}.png")
        finally:
            self.model.load_state_dict(live)
            self.model.train()
        recall = tp / n_true if n_true else 0.0
        precision = tp / n_pred if n_pred else 0.0
        (out_dir / "epoch.txt").write_text(f"{epoch + 1}\n")
        return {"val_recall": round(recall, 4), "val_precision": round(precision, 4),
                "val_objects": n_true, "val_tiles": n_tiles}

    def _detector(self):
        """tiles (N, 3, H, W, 0-255) -> per tile [cx, cy, w, h, score, class index] in tile pixels (S9 bite 6: the
        RF-DETR trainer has its own)."""
        export = ydef.export_module(self.model)       # eval mode, raw maps
        return lambda imgs: decode(export(imgs))

    @staticmethod
    def _draw(img: np.ndarray, truth: np.ndarray, det: np.ndarray, path: Path) -> None:
        """Ground truth in white, predictions in yellow; a whole frame larger than DRAW_MAX px is drawn
        smaller (the boxes with it)."""
        im = Image.fromarray(img)
        k = min(1.0, DRAW_MAX / max(im.size))
        if k < 1.0:
            im = im.resize((max(1, round(im.size[0] * k)), max(1, round(im.size[1] * k))), Image.BOX)
        d = ImageDraw.Draw(im)
        for boxes, colour in ((truth, (255, 255, 255)), (det[:, :4] if len(det) else [], (255, 220, 0))):
            for cx, cy, w, h in boxes:
                cx, cy, w, h = cx * k, cy * k, w * k, h * k
                d.rectangle([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], outline=colour)
        tmp = path.with_name(f".{path.name}.tmp")
        im.save(tmp, format="PNG")
        os.replace(tmp, path)

    # ---- checkpoints ----

    def save(self, epoch: int, step: int) -> None:
        ck = {"model": self.model.state_dict(), "opt": self.opt.state_dict(), "ema": self.ema,
              "ema_updates": self.ema_updates, "epoch": epoch, "step": step, "best": self.best,
              "partial": self.partial if step else None}
        last = self.dir / "checkpoints" / "last.pt"
        tmp = last.with_name(".last.pt.tmp")
        torch.save(ck, tmp)
        os.replace(tmp, last)
        if step == 0 and epoch > 0:                   # an epoch just ended: keep the best EMA
            rows = [r for r in _metrics(self.dir) if r["epoch"] == epoch - 1]
            scored = bool(rows) and "val_recall" in rows[0]
            score = rows[0]["val_recall"] + rows[0].get("val_precision", 0) if scored else None
            # without validation frames there is no "best": keep the newest epoch (QE PR 93);
            # with them, best.pt comes from validated epochs only (D90: val_every)
            if self.valid and not scored:
                return
            if not scored or score > self.best or not (self.dir / "checkpoints" / "best.pt").is_file():
                self.best = max(self.best, score) if scored else self.best
                tmp = last.with_name(".best.pt.tmp")
                torch.save({"model": self.ema, "epoch": epoch, "score": score,
                            "kept_as": "best validation score" if scored
                            else "last epoch (no validation frames)"}, tmp)
                os.replace(tmp, self.dir / "checkpoints" / "best.pt")

    def unload(self) -> None:
        self.model = self.opt = self.ema = None
        if self.device == "mps":
            torch.mps.empty_cache()


def _metrics(mdir: Path) -> list[dict]:
    from app.train import models
    return models.read_metrics(mdir)
