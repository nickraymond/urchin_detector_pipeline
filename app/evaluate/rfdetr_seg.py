"""The RF-DETR-Seg predictor for the evaluate job (D255; every size, D259): best.pt's weights, inference only, in the tool
environment it trained in, on the GPU when there is one. `predict(tiles)` returns per tile (det [cx, cy, w, h, score,
class index], masks [(x0, y0, bool array)]) in tile pixels, as app/evaluate/instance.py reads every instance segmenter.
The trainer's validation reads the network through the same `read`."""

from __future__ import annotations

import numpy as np
import torch

from app.evaluate import rfdetr, run as runs


def cut_out(mask: np.ndarray) -> tuple[int, int, np.ndarray]:
    """A whole-tile mask as (x0, y0, the piece that holds every one of its pixels)."""
    ys, xs = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    if not len(ys):
        return 0, 0, np.zeros((0, 0), bool)
    return int(xs[0]), int(ys[0]), mask[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1].copy()


def read(post, out: dict, canvas: int, n_classes: int, floor: float) -> list[tuple]:
    """RF-DETR's outputs -> per tile (det, masks), best score first; the extra logit is never a class."""
    size = torch.tensor([[canvas, canvas]], device=out["pred_logits"].device).repeat(len(out["pred_logits"]), 1)
    found = []
    for r in post(out, size, score_threshold=floor):
        keep = r["labels"] < n_classes
        b, s, lab = (r[k][keep].float().cpu() for k in ("boxes", "scores", "labels"))
        xywh = torch.cat([(b[:, :2] + b[:, 2:]) / 2, b[:, 2:] - b[:, :2]], 1)
        det = torch.cat([xywh, s[:, None], lab[:, None]], 1).numpy().astype(np.float32)
        found.append((det, [cut_out(m) for m in r["masks"][keep][:, 0].cpu().numpy()]))
    return found


class Predictor(rfdetr.Predictor):
    CPU_ONLY = False

    @torch.no_grad()
    def predict(self, tiles: np.ndarray) -> list[tuple]:
        return read(self.post, self.net(self._inputs(tiles)), tiles.shape[1], self.n_classes, runs.SCORE_FLOOR)
