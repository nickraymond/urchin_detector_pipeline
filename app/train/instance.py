"""The instance segmenter trainer (S10; TRACKER S10 "instance segmenter from the COCO outlines"): our own `yoloxproto`
(app/modeldefs/yoloxproto.py, D58): YOLOX Nano / Tiny with the plain first layer plus a prototype-mask branch, 16
prototypes at 1/4 of the input and 16 coefficients per box. An instance's mask is the coefficient-weighted sum of the
prototypes, cropped to its box; that step runs outside the model (YOLACT's idea, Bolya et al., 2019; no YOLACT code).

Everything a detector run does stays as app/train/yolox.py does it (this class is its subclass): samples, tiles,
augmentation and mosaic, SimOTA and YOLOX's box / objectness / class losses, EMA, checkpoints, validation of the boxes
(recall and precision in tiles at the eval scale, D90), the Apple GPU check (D65). Added:

- outlines: each target box brings its COCO outline from the version's `detector_coco.json` (the export's SAM masks,
  D41); app/train/samples.py moves it with its box, and it is drawn at the canvas's pixels, then averaged to the
  prototypes' 1/4 grid (soft targets, so a small urchin keeps its share of a cell);
- the mask loss: for every anchor SimOTA matched to a box, binary cross-entropy of its mask (its coefficients times
  the prototypes) against that box's outline, over the box only, averaged over the box's cells, then over the
  matched anchors (YOLACT's cropped mask loss). Weight MASK_WEIGHT against YOLOX's total (a first guess, not measured);
- an object with a box but no outline (imported box labels) teaches its box and class only: its anchors are left out of
  the mask loss (D227; before, an empty outline was its target, so the model learned to draw nothing);
- frames with only some of the run's classes fully checked, per object (D114's rule for the segmenter, applied to
  objects as D66 does for the detector): an object of a checked class teaches its box, class and mask; an object of
  an unchecked class teaches nothing (its box is painted grey, as the detector's); the frame never teaches "nothing
  here" (`BoxesOnlyBCE`). Validation uses fully checked frames only.

The checkpoint's keys are those of app.modeldefs.yoloxproto.build's network (backbone, head, proto, coef), so the
convert job can load a trained model as it loads the untrained candidate. The coefficients are raw (no tanh), as the
candidate that compiled in S6.
"""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image, ImageDraw

from app.datasets import loaders
from app.modeldefs import yoloxproto
from app.train import tiles, yolox

MASK_WEIGHT = 1.0        # the mask loss against YOLOX's total: a first guess, not measured
MASK_STRIDE = 4          # the prototypes are at 1/4 of the input (D58)
VAL_FLOOR = 0.01         # validation keeps predictions down to this score, for mask AP50 (the evaluate job's floor)


def no_outline(canvas: int, stride: int = MASK_STRIDE) -> np.ndarray:
    """The target of an object without an outline: -1, which `mask_loss` leaves out (a share is 0-1)."""
    return np.full((canvas // stride, canvas // stride), -1, np.float32)


def outline_mask(polys: list[np.ndarray], canvas: int, stride: int = MASK_STRIDE) -> np.ndarray:
    """An outline's polygons (canvas pixels) -> its share of each prototype cell, (canvas / stride)^2 float32 0-1:
    drawn at the canvas's own pixels, then averaged over stride x stride blocks."""
    im = Image.new("L", (canvas, canvas), 0)
    d = ImageDraw.Draw(im)
    for p in polys:
        if len(p) >= 3:
            d.polygon([tuple(map(float, xy)) for xy in p], fill=1)
    a = np.asarray(im, np.float32)
    g = canvas // stride
    return a[:g * stride, :g * stride].reshape(g, stride, g, stride).mean((1, 3))


def mask_logits(coefs: torch.Tensor, protos: torch.Tensor) -> torch.Tensor:
    """(n, K) coefficients and (K, h, w) prototypes -> (n, h, w) mask logits (the step outside the model)."""
    return (coefs @ protos.flatten(1)).view(-1, *protos.shape[1:])


def box_crop(boxes: torch.Tensor, h: int, w: int, stride: int = MASK_STRIDE) -> torch.Tensor:
    """(n, 4) boxes [cx, cy, w, h] in canvas pixels -> (n, h, w) 0/1: the prototype cells whose centre is in the box."""
    ys = (torch.arange(h, device=boxes.device, dtype=boxes.dtype) + 0.5) * stride
    xs = (torch.arange(w, device=boxes.device, dtype=boxes.dtype) + 0.5) * stride
    x0, x1 = (boxes[:, 0] - boxes[:, 2] / 2)[:, None], (boxes[:, 0] + boxes[:, 2] / 2)[:, None]
    y0, y1 = (boxes[:, 1] - boxes[:, 3] / 2)[:, None], (boxes[:, 1] + boxes[:, 3] / 2)[:, None]
    inx = ((xs[None] >= x0) & (xs[None] < x1)).to(boxes.dtype)
    iny = ((ys[None] >= y0) & (ys[None] < y1)).to(boxes.dtype)
    return iny[:, :, None] * inx[:, None, :]


def mask_loss(coefs: torch.Tensor, protos: torch.Tensor, matched: dict, targets: torch.Tensor,
              masks: torch.Tensor) -> torch.Tensor:
    """The cropped mask loss of one batch. coefs (B, K, anchors), the coefficient maps flattened as YOLOX orders its
    anchors (indexed in that layout: picking anchors from a permuted copy gave wrong gradients on the Apple GPU); protos (B, K, h, w); matched {image: (fg_mask,
    matched_gt_inds)} from SimOTA; targets (B, boxes, 5) [class, cx, cy, w, h]; masks (B, boxes, h, w) 0-1,
    or -1 for a box without an outline (`no_outline`): its anchors count neither in the sum nor in the average."""
    total, n = protos.sum() * 0.0, 0                     # a batch with no match: a zero that keeps the graph
    for b, (fg, gt) in matched.items():
        if not int(fg.sum()):
            continue
        gt = gt.to(protos.device)
        logits = mask_logits(coefs[b][:, fg.to(protos.device)].t(), protos[b])
        crop = box_crop(targets[b, gt, 1:5], *protos.shape[-2:])
        want = masks[b, gt]
        drawn = (want[:, 0, 0] >= 0).to(logits.dtype)           # 0 for a box without an outline
        bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, want.clamp(min=0), reduction="none")
        total = total + ((bce * crop).flatten(1).sum(1) / crop.flatten(1).sum(1).clamp(min=1) * drawn).sum()
        n += int(drawn.sum())
    return total / max(1, n)


class ProtoNet(torch.nn.Module):
    """yoloxproto's network with a training forward: `model(imgs, targets)` returns YOLOX's loss dict plus
    "mask_loss" (in "total_loss"). targets (B, boxes, 5 + (C/4)^2): YOLOX's [class, cx, cy, w, h], then each box's
    outline on the prototype grid. In eval mode it is yoloxproto's own forward (maps with coefficients, protos)."""

    def __init__(self, arch: dict):
        super().__init__()
        m = yoloxproto.build(arch)
        self.backbone, self.head, self.proto, self.coef = m.backbone, m.head, m.proto, m.coef
        self._infer = type(m).forward                    # yoloxproto's forward, on these same layers
        self.canvas = int(arch["input"][0])
        self._feats, self._matched, self._record = [], {}, False
        for conv in self.head.reg_convs:                 # bound methods, so a deep copy (the GPU check) hooks itself
            conv.register_forward_hook(self._tap)
        self.head.get_assignments = self._assign

    def _tap(self, module, args, out):
        if self._record:                                 # the head's box features, level by level: the coefficients' input
            self._feats.append(out)

    def _assign(self, batch_idx, *args, **kw):
        """YOLOX's SimOTA (as patched at the time of the call, app/train/yolox_mps.py), keeping which anchors matched
        which box of each image for the mask loss."""
        got = type(self.head).get_assignments(self.head, batch_idx, *args, **kw)
        self._matched[int(batch_idx)] = (got[1].detach(), got[3].detach())
        return got

    def forward(self, x, targets=None):
        if not self.training or targets is None:
            return self._infer(self, x)
        self._feats, self._matched, self._record = [], {}, True
        try:
            fpn = self.backbone(x)
            loss, iou, conf, cls, l1, num_fg = self.head(fpn, targets[..., :5], x)     # YOLOX.forward's training branch
            feats, matched = self._feats, self._matched
        finally:
            self._feats, self._matched, self._record = [], {}, False
        out = {"total_loss": loss, "iou_loss": iou, "l1_loss": l1, "conf_loss": conf, "cls_loss": cls, "num_fg": num_fg}
        coefs = torch.cat([c(f).flatten(2) for c, f in zip(self.coef, feats)], 2)
        protos = self.proto(fpn[0])
        g = protos.shape[-1]
        masks = targets[..., 5:].reshape(*targets.shape[:2], g, g)
        out["mask_loss"] = mask_loss(coefs, protos, matched, targets[..., :5], masks)
        out["total_loss"] = out["total_loss"] + MASK_WEIGHT * out["mask_loss"]
        return out


class Trainer(yolox.Trainer):
    FAMILY, STEP = "yoloxproto", MASK_STRIDE * 8          # the recipe's model family; the canvas is a multiple of STEP
    LOSS_PARTS = (*yolox.Trainer.LOSS_PARTS, "mask_loss")

    def __init__(self, model_dir, recipe: dict, job: dict):
        if recipe["arch"].get("family") != self.FAMILY:
            raise RuntimeError(f"This trainer trains {self.FAMILY} models only; the recipe is for "
                               f"{recipe['arch'].get('family')!r}.")
        if recipe["train"].get("data") == "outside":
            raise RuntimeError("The instance segmenter has no outside data to learn from: the public sources hold "
                               "boxes only, no outlines.")
        super().__init__(model_dir, recipe, job)
        if self.canvas % self.STEP:
            raise RuntimeError(f"The canvas ({self.canvas} px) must be a multiple of {self.STEP} px.")

    def _load_start(self) -> None:
        """D124: a start from a model pre-trained here: a YOLOX detector (or a yoloxproto) of this size and first
        layer. Its backbone, neck and box head go into the same-named tensors (YOLOX's own rule, `yolox._load_start`);
        the mask branch (`proto.*`, `coef.*`) starts fresh. Any other model (ReLU6, P2, another size) is refused, and
        every tensor loaded or left fresh is recorded in recipe.json."""
        from app.train import models
        base = (self.dir.parents[2] / str(self.start["project"]) / "models") if self.start.get("project") \
            else self.dir.parent
        theirs = models.read_recipe(base / str(self.start.get("model")))["arch"]
        mine = {k: self.arch.get(k) for k in ("size", "variant")}
        if theirs.get("family") not in ("yolox", "yoloxproto") or {k: theirs.get(k) for k in mine} != mine:
            raise RuntimeError(
                f"Model {self.start.get('model')} cannot start this run: it is {theirs.get('family')} "
                f"{theirs.get('size')} {theirs.get('variant')}, this run is yoloxproto {mine['size']} {mine['variant']} "
                "(D124: a YOLOX detector of the same size and first layer, SiLU; a ReLU6 or P2 model has other layers).")
        super()._load_start()
        have = torch.load(base / str(self.start["model"]) / "checkpoints" / "best.pt", map_location="cpu",
                          weights_only=True)["model"]
        state = self.model.state_dict()
        loaded = sorted(k for k in state if k in have and have[k].shape == state[k].shape
                        and (theirs.get("classes") == self.arch["classes"] or not k.startswith("head.cls_preds.")))
        self.start_used.update({"family": theirs.get("family"), "loaded": loaded,
                                "fresh": sorted(k for k in state if k not in set(loaded)),
                                "not_used": sorted(k for k in have if k not in set(loaded))})

    def _samples(self, folder, version: int, split: str) -> list[dict]:
        return loaders.detector_samples(folder, version, split, self.ids, outlines=True)["samples"]

    def _build_model(self):
        return ProtoNet(self.arch)

    def describe(self) -> dict:
        d = super().describe()
        d["libraries"]["yoloxproto"] = {"prototypes": yoloxproto.PROTOS, "mask_stride": MASK_STRIDE,
                                        "mask_weight": MASK_WEIGHT}
        d["partly_checked"] = "per object: checked classes teach box, class and mask; never \"nothing here\" (D114)"
        return d

    def _example(self, sample: dict, epoch: int, index: int, train: bool):
        got, img = self._made(sample, epoch, index, train)
        boxes, masks = [], []
        for (c, key), cx, cy, w, h in got["boxes"][:yolox.MAX_BOXES]:
            boxes.append([self.ids.index(c), cx, cy, w, h])
            polys = got.get("polys", {}).get(key) or []
            masks.append(outline_mask(polys, self.canvas) if any(len(p) >= 3 for p in polys) else no_outline(self.canvas))
        return img, boxes, not sample.get("boxes_only", False), masks

    def _reader(self):
        """float tiles (N, 3, H, W, 0-255) -> per tile (det, masks) as the evaluate job's predictor gives them."""
        from app.evaluate import instance as ev
        n_classes, strides = len(self.ids), self.arch["outputs"]["strides"]

        def read(imgs: torch.Tensor) -> list[tuple]:
            *maps, protos = self.model(imgs)
            return ev.decode(maps, protos, n_classes, strides, VAL_FLOOR, yolox.NMS_IOU, yolox.MAX_DETECTIONS)
        return read

    @torch.no_grad()
    def _validate(self, epoch: int, pool) -> dict:
        """YOLOX's box validation, then the masks on the same whole validation frames in tiles (the evaluate job's
        code, app/evaluate/instance.py): mask AP50 and mean mask IoU per object, averaged over the run's classes."""
        from app.evaluate import instance as ev
        out = super()._validate(epoch, pool)
        if not self.valid:
            return out
        live = {k: v.clone() for k, v in self.model.state_dict().items()}
        self.model.load_state_dict({k: v.to(live[k].dtype) for k, v in self.ema.items()})
        self.model.eval()
        read = self._reader()

        class Live:                                      # the evaluate job's predictor, on the weights in memory
            batch = self.batch

            def predict(_, tiles_):
                return read(torch.from_numpy(np.ascontiguousarray(tiles_.transpose(0, 3, 1, 2))).float().to(self.device))
        try:
            lines = {}
            for s in self.valid:
                boxes, ious, _ = ev.frame(s, tiles.factor_of(self.eval_scale, s, self.canvas), self.canvas, self.eval_overlap, Live(),
                                          yolox.NMS_IOU)
                lines[s["file"]] = {"boxes": [[self.ids[b[0]], *b[1:]] for b in boxes], "mask_iou": ious}
        finally:
            self.model.load_state_dict(live)
            self.model.train()
        figs = ev.figures(self.valid, lines, self.ids, yolox.VAL_SCORE, n_draws=0)["classes"]
        for key in ("mask_ap50", "mask_iou_mean"):
            vals = [f[key]["value"] for f in figs.values() if f[key]["value"] is not None]
            out[f"val_{key}"] = round(float(np.mean(vals)), 4) if vals else None
        return out

    def _batch(self, picks: list[int], pool, epoch: int, source: list[dict], train: bool):
        made = list(pool.map(lambda i: self._example(source[i], epoch, i, train), picks))
        imgs = torch.from_numpy(np.ascontiguousarray(
            np.stack([m[0] for m in made]).transpose(0, 3, 1, 2))).float()
        g = self.canvas // MASK_STRIDE
        targets = torch.zeros((len(made), yolox.MAX_BOXES, 5 + g * g))
        for n, (_, boxes, _, masks) in enumerate(made):
            if boxes:
                targets[n, :len(boxes), :5] = torch.tensor(boxes, dtype=torch.float32)
                targets[n, :len(boxes), 5:] = torch.from_numpy(np.stack(masks).reshape(len(boxes), -1))
        return imgs.to(self.device), targets.to(self.device), made
