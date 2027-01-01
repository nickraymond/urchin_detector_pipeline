"""The RF-DETR-Seg Large trainer (D255): boxes, classes and masks, for a model that runs on a computer. It starts from
Roboflow's published weights (Apache-2.0; app/train/starting.py) or from an earlier RF-DETR-Seg Large trained here.

It runs in its own tool environment (`rfdetr-train-venv`: rfdetr 1.9.4 and torch 2.13, the pair that trains on the Apple
GPU). Two trainers are joined: RF-DETR's side (app/train/rfdetr.py: the network refused, fully checked frames only, its
loss, optimizer groups, gradient clip and EMA) and the instance segmenter's (app/train/instance.py: each box's outline
out of the COCO file, and mask scores at validation). Samples, pause and resume, checkpoints and best.pt are the YOLOX
trainer's, as for every model here. Its own:

- targets: an outline is drawn on a grid of 1/TARGET_STRIDE of the canvas (the network's masks are at 1/4);
- an object with a box but no outline teaches its box and class only. RF-DETR's matching compares masks too, so it
  gets the ellipse of its box there, and is left out of the mask losses;
- published weights load as rfdetr's own `load_pretrain_weights` does it (read in 1.9.4): every tensor of the same name
  and shape; of the query tensors (300 queries published, 200 used) and the 91-class score layers, the first rows;
- memory: a step takes its batch AT_ONCE pictures at a time and adds their gradients up before it moves. The losses are
  divided by the whole batch's object count, so the step is the one the batch would give. The GPU's cache is emptied every
  EMPTY_EVERY steps (on Nick's 32 GB Mac rfdetr's own trainer grew it to 30 GB at batch 4, 2026-12-31);
- the device check covers the backbone's gradients. The rest of the network picks its best proposals by score, and a near
  tie there can go either way between two devices, so a difference in it says nothing about a fault.
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")     # read by torch at import: an operation the GPU lacks runs on the CPU

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from app.modeldefs import rfdetr as rdef  # noqa: E402
from app.train import instance, rfdetr, yolox  # noqa: E402

TARGET_STRIDE = 2
AT_ONCE = 1                            # pictures in memory at a time; a step still learns from the whole batch
EMPTY_EVERY = 50                       # steps
GPU_LIMIT = 0.05                       # the backbone's worst relative gradient difference, GPU against CPU (D65's margin)
CUT = ("refpoint_embed.weight", "query_feat.weight")           # one row per query and group


def is_class_layer(key: str) -> bool:
    return "class_embed." in key


def box_ellipse(box: list[float], canvas: int, stride: int = TARGET_STRIDE) -> np.ndarray:
    """The ellipse inside a box [cx, cy, w, h] (canvas pixels), on the target grid."""
    g = canvas // stride
    im = Image.new("1", (g, g), 0)
    cx, cy, w, h = (v / stride for v in box)
    ImageDraw.Draw(im).ellipse([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], fill=1)
    return np.asarray(im, bool)


def only_outlined(loss_masks):
    """RF-DETR's mask losses over the matched objects that have an outline (targets' "outlined")."""
    def wrapped(outputs, targets, indices, num_boxes, **kw):
        kept = []
        for (src, tgt), t in zip(indices, targets):
            k = t["outlined"].to(tgt.device)[tgt]
            kept.append((src[k], tgt[k]))
        return loss_masks(outputs, targets, kept, num_boxes, **kw)
    return wrapped


class Trainer(rfdetr.Trainer, instance.Trainer):
    LOSS_PARTS = (*rfdetr.Trainer.LOSS_PARTS, "loss_mask_ce", "loss_mask_dice")
    NAME, STARTS, CPU_ONLY = "RF-DETR-Seg Large", ("scratch", "pretrained", "published"), False
    FAMILY, STEP = "rfdetr", rdef.LARGE_STEP

    def load(self) -> tuple[int, int]:
        at = super().load()
        self.crit.loss_masks = only_outlined(self.crit.loss_masks)
        if self.device != "cpu":
            self._check_gpu()
        return at

    def describe(self) -> dict:
        d = super().describe()
        d["partly_checked"] = "left out: RF-DETR trains on fully checked frames only (D94a)"
        d["libraries"]["mask_target_stride"], d["pictures_at_once"] = TARGET_STRIDE, AT_ONCE
        return d

    # ---- starting weights ----

    def _starting_weights(self, resumed: bool) -> None:
        kind = self.start.get("kind", "scratch")
        if kind == "scratch":
            return
        who = {k: self.start[k] for k in ("name", "model", "project") if self.start.get(k)}
        if resumed:                     # the weights are in last.pt; the first start's record stays
            self.start_used = {"kind": kind, **who, "note": "loaded at the run's first start"}
        elif kind == "published":
            self._take({"kind": kind, **who, "sha256": self.start.get("sha256")}, self._read(self.published_file), cut=True)
        else:
            from app.train import models
            base = (self.dir.parents[2] / who["project"] / "models") if "project" in who else self.dir.parent
            theirs = models.read_recipe(base / who["model"])["arch"]
            if (theirs.get("family"), theirs.get("size")) != (self.FAMILY, self.arch["size"]):
                raise RuntimeError(f"Model {who['model']} cannot start this run: it is {theirs.get('family')} "
                                   f"{theirs.get('size')}, this run is {self.FAMILY} {self.arch['size']}.")
            have = self._read(base / who["model"] / "checkpoints" / "best.pt")
            if theirs.get("classes") != self.arch["classes"]:      # "urchin" is not "sea star" (QE PR 90)
                have = {k: v for k, v in have.items() if not is_class_layer(k)}
            self._take({"kind": kind, **who, "its_classes": theirs.get("classes")}, have)

    @staticmethod
    def _read(path) -> dict:
        if not path.is_file():
            raise RuntimeError(f"The starting weights are missing: {path}.")
        return torch.load(path, map_location="cpu", weights_only=True)["model"]

    def _take(self, record: dict, have: dict, cut: bool = False) -> None:
        mine, take, rows = self.model.state_dict(), {}, []
        for k, v in have.items():
            if k not in mine:
                continue
            if cut and (k in CUT or is_class_layer(k)) and v.shape[0] > mine[k].shape[0] and v.shape[1:] == mine[k].shape[1:]:
                v = v[:mine[k].shape[0]]
                rows.append(k)
            if v.shape == mine[k].shape:
                take[k] = v.to(mine[k].dtype)
        fresh = sorted(k for k in mine if k not in take and mine[k].numel())
        other = [k for k in fresh if not is_class_layer(k)]
        if other:                       # a file of another size would train a mostly untrained network without a word
            raise RuntimeError(f"These starting weights do not fit RF-DETR-Seg Large: {len(other)} of {len(mine)} parts "
                               f"are missing or of another size, e.g. {other[:3]}.")
        self.model.load_state_dict(take, strict=False)
        self.start_used = {**record, "tensors_loaded": len(take), "tensors_fresh": len(fresh), "fresh": fresh[:12],
                           "first_rows_only": len(rows), "not_used": sorted(k for k in have if k not in take)[:12]}

    # ---- the GPU check ----

    def _backbone_gradients(self, device: str) -> list[torch.Tensor]:
        """Gradients of the backbone on one training canvas, for a fixed weighting of its feature maps, in float32."""
        import copy

        from rfdetr.utilities.tensors import nested_tensor_from_tensor_list
        net = copy.deepcopy(self.model.backbone).to(device).train()
        img, *_ = self._example(self.train[0], 0, 0, True)
        x = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)))[None].float().to(device)
        x = (x / 255.0 - self.means.to(device)) / self.stds.to(device)
        total = 0.0
        for i, f in enumerate(net(nested_tensor_from_tensor_list(x))[0]):
            w = torch.randn(f.tensors.shape, generator=torch.Generator().manual_seed(i)).to(device)
            total = total + (f.tensors * w).mean()
        total.backward()
        return [p.grad.detach().cpu().double() for p in net.parameters() if p.grad is not None]

    def _check_gpu(self) -> None:
        gpu, cpu = self._backbone_gradients(self.device), self._backbone_gradients("cpu")
        if not all(bool(g.isfinite().all()) for g in gpu):
            raise RuntimeError("The GPU gives gradients that are not numbers for this model. Nothing was trained; "
                               "set the tools up again, or tell the team which torch version this is: " + torch.__version__)
        top = max(float(g.abs().max()) for g in cpu)
        worst = max(float((a - b).abs().max()) / (float(b.abs().max()) + 1e-3 * top + 1e-30) for a, b in zip(gpu, cpu))
        self.gpu_check = {"worst_relative_difference": round(worst, 5), "limit": GPU_LIMIT, "part": "backbone"}
        if worst > GPU_LIMIT:           # kept on the GPU: on the CPU this model would need weeks, so the run says it instead
            self.warning = (f"The GPU's gradients differ from the CPU's by {worst:.3g} on a test picture (up to {GPU_LIMIT} is "
                            "rounding). Watch this run's scores, and tell the team.")

    # ---- data ----

    def _example(self, sample: dict, epoch: int, index: int, train: bool):
        got, img = self._made(sample, epoch, index, train)
        boxes, masks, outlined = [], [], []
        for (c, key), *box in got["boxes"][:yolox.MAX_BOXES]:
            boxes.append([self.ids.index(c), *box])
            polys = got.get("polys", {}).get(key) or []
            m = instance.outline_mask(polys, self.canvas, TARGET_STRIDE) >= 0.5
            outlined.append(bool(m.any()))
            masks.append(m if outlined[-1] else box_ellipse(box, self.canvas))
        return img, boxes, True, (masks, outlined)

    def _batch(self, picks: list[int], pool, epoch: int, source: list[dict], train: bool):
        return yolox.Trainer._batch(self, picks, pool, epoch, source, train)

    def _targets(self, made: list[tuple]) -> list[dict]:
        g, out = self.canvas // TARGET_STRIDE, super()._targets(made)
        for t, (_, _, _, (masks, outlined)) in zip(out, made):
            t["masks"] = torch.from_numpy(np.stack(masks) if masks else np.zeros((0, g, g), bool)).to(self.device)
            t["outlined"] = torch.tensor(outlined, dtype=torch.bool)
        return out

    def _objects(self, targets: list[dict]) -> float:
        """What RF-DETR divides its losses by: the objects of the batch, once per query group (criterion.py, 1.9.4)."""
        groups = 1 if self.crit.sum_group_losses else self.crit.group_detr
        return float(max(1, sum(len(t["labels"]) for t in targets) * groups))

    def _step(self, picks: list[int], pool, epoch: int, it: int) -> dict:
        imgs, _, made = self._batch(picks, pool, epoch, self.train, True)
        targets, w = self._targets(made), self.crit.weight_dict
        objects = self._objects(targets)
        self.opt.zero_grad(set_to_none=True)
        sums = dict.fromkeys(("total_loss", *self.LOSS_PARTS), 0.0)
        for k in range(0, len(made), AT_ONCE):
            some = targets[k:k + AT_ONCE]
            parts = self.crit(self.model(self._norm(imgs[k:k + AT_ONCE]), some), some, num_boxes=objects)
            total = sum(v * w[n] for n, v in parts.items() if n in w)
            total.backward()
            for n, v in {**parts, "total_loss": total}.items():
                if n in sums:
                    sums[n] = sums[n] + v.detach()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip)
        self.opt.step()
        self._ema_update()
        if self.device == "mps" and (it + 1) % EMPTY_EVERY == 0:
            torch.mps.empty_cache()
        return sums

    def _reader(self):
        from app.evaluate import rfdetr_seg as ev
        return lambda imgs: ev.read(self.post, self.model(self._norm(imgs)), self.canvas, len(self.ids), instance.VAL_FLOOR)
