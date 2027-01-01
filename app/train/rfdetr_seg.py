"""The RF-DETR-Seg trainer (D255, D259): boxes, classes and masks, for a model that runs on a computer, in every size of
app/modeldefs/rfdetr.py's "seg-". Two trainers are joined: app/train/rfdetr_det.py (weights, memory, the device check)
and the instance segmenter's (app/train/instance.py: each box's outline out of the COCO file, and mask scores at
validation). Its own:

- targets: an outline is drawn on a grid of 1/TARGET_STRIDE of the canvas (the network's masks are at 1/4);
- an object with a box but no outline teaches its box and class only. RF-DETR's matching compares masks too, so it
  gets the ellipse of its box there, and is left out of the mask losses.
"""

from __future__ import annotations

from app.train import rfdetr_det  # first: it sets torch's GPU fallback before torch is imported

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from app.train import instance, rfdetr, yolox  # noqa: E402

TARGET_STRIDE = 2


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


class Trainer(rfdetr_det.Trainer, instance.Trainer):
    LOSS_PARTS = (*rfdetr.Trainer.LOSS_PARTS, "loss_mask_ce", "loss_mask_dice")

    def load(self) -> tuple[int, int]:
        at = super().load()
        self.crit.loss_masks = only_outlined(self.crit.loss_masks)
        return at

    def describe(self) -> dict:
        d = super().describe()
        d["libraries"]["mask_target_stride"] = TARGET_STRIDE
        return d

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

    def _reader(self):
        from app.evaluate import rfdetr_seg as ev
        return lambda imgs: ev.read(self.post, self.model(self._norm(imgs)), self.canvas, len(self.ids), instance.VAL_FLOOR)
