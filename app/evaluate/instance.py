"""The instance segmenter in the evaluate job and in its trainer's validation (S10, instance bite 2): masks out of
`yoloxproto`'s outputs (D58: coefficients x prototypes, cropped to the box; the step outside the model), whole frames
in tiles as the detector (D90), and each predicted mask scored against the true object's COCO outline.

- decode: the trainer's YOLOX decode with each kept box's 16 coefficients carried along; the mask logits are made at
  the prototypes' 1/4 grid, upsampled bilinear to the canvas, cut to the box, > 0 (sigmoid 0.5);
- a frame: tiles as `worker.cut`, copies cut by an inner tile edge dropped, NMS across the seams (`tiles.nms`), each
  mask kept as its box's piece of the resized frame; the true outlines drawn at the same scale;
- the figures, per class: **mask AP50** (COCO's AP at mask IoU 0.5: predictions in score order each take the unmatched
  true object of their class with the highest mask IoU >= 0.5) and **mask IoU per object** (each true object's best
  mask IoU among predictions of its class at the figures' threshold, 0 when none; mean, and the share >= 0.5), with
  D92's bootstrap over frames (or groups). The box figures stay the detector's (metrics.figures);
- a true object with a box but no outline (imported boxes) counts for the box figures only (D228): the mask figures leave
  it out, and a prediction on it (box IoU >= 0.5, one per object, as COCO ignores) is not wrong. A class without any
  outline has no mask figure.

A test line in predictions.jsonl keeps the boxes as the detector's and adds "mask_iou": [[box index, true object
index, IoU]] for every pair whose IoU is above 0, so the figures can be worked out again without the model.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from app.evaluate import metrics
from app.train import tiles

MASK_STRIDE = 4


# ---- decode ----

def decode(maps, protos, n_classes: int, strides, score: float, nms_iou: float, keep: int) -> list[tuple]:
    """yoloxproto's raw maps (sigmoids applied, coefficients raw) + protos -> per image (det [cx, cy, w, h, score,
    class index], masks [(x0, y0, bool array)] in canvas pixels, one per row of det)."""
    from torchvision.ops import batched_nms
    rows = []
    for out, stride in zip(maps, strides):
        out = out.float().cpu()
        b, ch, h, w = out.shape
        ys, xs = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        grid = torch.stack((xs, ys), 0).to(out.dtype)
        rows.append(torch.cat([(out[:, :2] + grid) * stride, out[:, 2:4].exp() * stride, out[:, 4:]], 1).flatten(2))
    pred = torch.cat(rows, 2).permute(0, 2, 1)            # (B, anchors, 5 + classes + K)
    protos = protos.float().cpu()
    canvas = protos.shape[-1] * MASK_STRIDE
    found = []
    for p, pr in zip(pred, protos):
        conf, cls = (p[:, 4:5] * p[:, 5:5 + n_classes]).max(1)
        sel = conf >= score
        p, conf, cls = p[sel], conf[sel], cls[sel]
        if len(conf) > 10 * keep:
            top = conf.topk(10 * keep).indices
            p, conf, cls = p[top], conf[top], cls[top]
        xyxy = torch.cat([p[:, :2] - p[:, 2:4] / 2, p[:, :2] + p[:, 2:4] / 2], 1)
        k = batched_nms(xyxy, conf, cls, nms_iou)[:keep]
        det = torch.cat([p[k, :4], conf[k, None], cls[k, None].float()], 1).numpy()
        masks = [_mask(c, pr, box, canvas) for c, box in zip(p[k, 5 + n_classes:], det[:, :4])]
        found.append((det, masks))
    return found


def _mask(coef: torch.Tensor, protos: torch.Tensor, box, canvas: int) -> tuple[int, int, np.ndarray]:
    """One box's mask (x0, y0, bool array) in canvas pixels: its logits on the prototype cells around the box (one cell
    of margin, so the bilinear upsampling gives the same pixels as upsampling the whole grid), x MASK_STRIDE, > 0."""
    cx, cy, bw, bh = (float(v) for v in box)
    # clipped first: an untrained head can give boxes of infinite size
    x0, x1 = (int(np.clip(v, 0, canvas)) for v in (np.floor(cx - bw / 2), np.ceil(cx + bw / 2)))
    y0, y1 = (int(np.clip(v, 0, canvas)) for v in (np.floor(cy - bh / 2), np.ceil(cy + bh / 2)))
    g = protos.shape[-1]
    gx0, gy0 = max(0, x0 // MASK_STRIDE - 1), max(0, y0 // MASK_STRIDE - 1)
    gx1, gy1 = min(g, -(-x1 // MASK_STRIDE) + 1), min(g, -(-y1 // MASK_STRIDE) + 1)
    if x1 <= x0 or y1 <= y0 or gx1 <= gx0 or gy1 <= gy0:
        return x0, y0, np.zeros((max(0, y1 - y0), max(0, x1 - x0)), bool)
    part = protos[:, gy0:gy1, gx0:gx1]
    logits = (coef @ part.flatten(1)).view(1, 1, *part.shape[1:])
    up = torch.nn.functional.interpolate(logits, scale_factor=MASK_STRIDE, mode="bilinear", align_corners=False)
    up = up[0, 0].numpy() > 0
    ox, oy = gx0 * MASK_STRIDE, gy0 * MASK_STRIDE
    return x0, y0, up[y0 - oy:y1 - oy, x0 - ox:x1 - ox].copy()


class Predictor:
    """best.pt of a yoloxproto model, inference only. predict(tiles) -> per tile (det, masks) as `decode`."""

    def __init__(self, model_dir, recipe: dict, job: dict):
        from app.evaluate import run as runs
        from app.modeldefs import yoloxproto
        from app.train import yolox as trainer
        limits = job.get("limits") or {}
        self.device = trainer.pick_device(limits.get("device"))
        torch.set_num_threads(int(limits.get("threads") or 4))
        self.batch = int(recipe["train"].get("batch") or 32)
        self.n_classes, self.score, self.nms = len(recipe["arch"]["classes"]), runs.SCORE_FLOOR, runs.NMS_IOU
        net = yoloxproto.build(recipe["arch"])
        weights = torch.load(Path(model_dir) / "checkpoints" / "best.pt", map_location="cpu", weights_only=True)["model"]
        mine = net.state_dict()
        net.load_state_dict({k: v.to(mine[k].dtype) for k, v in weights.items()})
        self.net = net.to(self.device).eval()
        self.strides = recipe["arch"]["outputs"]["strides"]

    @torch.no_grad()
    def predict(self, tiles_: np.ndarray) -> list[tuple]:
        imgs = torch.from_numpy(np.ascontiguousarray(tiles_.transpose(0, 3, 1, 2))).float().to(self.device)
        *maps, protos = self.net(imgs)
        return decode(maps, protos, self.n_classes, self.strides, self.score, self.nms, 100)


# ---- one frame ----

def _truth_mask(polys, sx: float, sy: float, box) -> tuple[int, int, np.ndarray]:
    """A true object's outline (frame pixels) drawn at the resized frame's scale, inside its scaled box."""
    _, x, y, w, h = box
    x0, y0 = int(np.floor(x * sx)), int(np.floor(y * sy))
    x1, y1 = int(np.ceil((x + w) * sx)), int(np.ceil((y + h) * sy))
    im = Image.new("1", (max(1, x1 - x0), max(1, y1 - y0)), 0)
    d = ImageDraw.Draw(im)
    for p in polys or []:
        pts = np.asarray(p, np.float32).reshape(-1, 2) * (sx, sy) - (x0, y0)
        if len(pts) >= 3:
            d.polygon([tuple(map(float, q)) for q in pts], fill=1)
    return x0, y0, np.asarray(im, bool)


def _touch(a: tuple, b: tuple) -> bool:
    """Do two masks' rectangles overlap? (x0, y0, bool array) each."""
    (ax, ay, am), (bx, by, bm) = a, b
    return ax < bx + bm.shape[1] and bx < ax + am.shape[1] and ay < by + bm.shape[0] and by < ay + am.shape[0]


def mask_iou(a: tuple, b: tuple) -> float:
    """IoU of two masks given as (x0, y0, bool array) in one frame's pixels."""
    (ax, ay, am), (bx, by, bm) = a, b
    x0, y0 = min(ax, bx), min(ay, by)
    x1, y1 = max(ax + am.shape[1], bx + bm.shape[1]), max(ay + am.shape[0], by + bm.shape[0])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    A, B = np.zeros((y1 - y0, x1 - x0), bool), np.zeros((y1 - y0, x1 - x0), bool)
    A[ay - y0:ay - y0 + am.shape[0], ax - x0:ax - x0 + am.shape[1]] = am
    B[by - y0:by - y0 + bm.shape[0], bx - x0:bx - x0 + bm.shape[1]] = bm
    union = int((A | B).sum())
    return float((A & B).sum()) / union if union else 0.0


def frame(sample: dict, factor, canvas: int, overlap: int, predictor, nms_iou: float) -> tuple[list, list, int]:
    """One test frame -> (boxes [class index, x, y, w, h, score] in native pixels, mask_iou [[box, true object, IoU]],
    tiles used). The sample needs "polygons" (loaders' outlines=True)."""
    boxes, ious, n, _ = found(sample, factor, canvas, overlap, predictor, nms_iou)
    return boxes, ious, n


def found(sample: dict, factor, canvas: int, overlap: int, predictor, nms_iou: float) -> tuple[list, list, int, dict]:
    """`frame`'s work, also returning what a picture needs: {"image" (the resized frame, grey where not fully
    checked), "masks" [(x0, y0, bool array)] one per box, "truth" [(x0, y0, bool array)] one per true object}, all in
    the resized frame's pixels."""
    from app.evaluate.worker import cut
    got, (tw, th), cuts = cut(sample, factor, canvas, overlap)
    rows, masks = [], []
    for k in range(0, len(cuts), predictor.batch):
        part = cuts[k:k + predictor.batch]
        for (ox, oy, _), (det, ms) in zip(part, predictor.predict(np.stack([t for *_, t in part]))):
            det = np.asarray(det, np.float32).reshape(-1, 6)
            for i in np.flatnonzero(~tiles.cut_by_inner_edge(det, ox, oy, canvas, tw, th, overlap)):
                x0, y0, m = ms[i]
                rows.append([det[i, 0] + ox, det[i, 1] + oy, *det[i, 2:6], len(masks)])
                masks.append((x0 + ox, y0 + oy, m))
    det = tiles.nms(np.asarray(rows, np.float32).reshape(-1, 7), nms_iou)
    s, W, H = got["scale"], sample["width"], sample["height"]
    sx, sy = tw / W, th / H
    truth = [_truth_mask(p, sx, sy, b) for b, p in zip(sample["boxes"], sample.get("polygons") or [])]
    boxes, ious, kept = [], [], []
    for cx, cy, w, h, sc, c, at in det:
        x0, y0 = max(0.0, float(cx - w / 2) / s), max(0.0, float(cy - h / 2) / s)
        x1, y1 = min(float(W), float(cx + w / 2) / s), min(float(H), float(cy + h / 2) / s)
        if x1 > x0 and y1 > y0:
            pm = masks[int(at)]
            for t, tm in enumerate(truth):
                if not _touch(pm, tm):                 # most pairs: no overlap, no arrays made
                    continue
                v = mask_iou(pm, tm)
                if v > 0:
                    ious.append([len(boxes), t, round(v, 4)])
            boxes.append([int(c), round(x0, 2), round(y0, 2), round(x1 - x0, 2), round(y1 - y0, 2), round(float(sc), 4)])
            kept.append(masks[int(at)])
    return boxes, ious, len(cuts), {"image": got["image"], "masks": kept, "truth": truth}


# ---- the figures ----

def outlined(sample: dict, t: int) -> bool:
    """Does true object t have an outline? A sample without "polygons" says nothing about them: all do."""
    polys = sample.get("polygons")
    return polys is None or t < len(polys) and any(len(p) >= 6 for p in polys[t] or [])


def _frame_stats(sample: dict, boxes: list, ious: list, c: int, threshold: float) -> tuple[list, int, list]:
    """One frame, one class (export id): ((score, hit) pairs for mask AP50, true objects with an outline, each one's mask
    IoU)."""
    truth = [t for t, b in enumerate(sample["boxes"]) if b[0] == c]
    mine = [t for t in truth if outlined(sample, t)]
    bare = [t for t in truth if t not in mine]
    preds = [i for i, b in enumerate(boxes) if b[0] == c]
    table = {(p, t): v for p, t, v in ious}
    used, scored = set(), []
    for p in sorted(preds, key=lambda i: -boxes[i][5]):
        best, at = metrics.IOU - 1e-12, -1
        for t in mine:
            v = table.get((p, t), 0.0)
            if t not in used and v >= best:
                best, at = v, t
        if at < 0 and bare:                      # on an object without an outline: neither right nor wrong
            over = metrics._iou(np.array([boxes[p][1:5]], float), np.array([sample["boxes"][t][1:5] for t in bare], float))[0]
            free = [(v, t) for v, t in zip(over, bare) if t not in used and v >= metrics.IOU - 1e-12]
            if free:
                used.add(max(free)[1])
                continue
        if at >= 0:
            used.add(at)
        scored.append((boxes[p][5], at >= 0))
    per_obj = [max([table.get((p, t), 0.0) for p in preds if boxes[p][5] >= threshold], default=0.0) for t in mine]
    return scored, len(mine), per_obj


def figures(frames: list[dict], lines: dict[str, dict], class_ids: list[int], threshold: float,
            groups: dict[str, str] | None = None, n_draws: int = metrics.DRAWS) -> dict:
    """frames: test samples with "boxes" (export class ids); lines: file -> {"boxes" (export class ids), "mask_iou"}.
    Returns {"classes": {id: {"mask_ap50", "mask_iou_mean", "mask_iou_50"}}, ...} with D92's intervals (none with
    n_draws=0: the trainer's validation)."""
    boot = metrics.draws([f["file"] for f in frames], groups, n=n_draws)
    out = {}
    for c in class_ids:
        st = [_frame_stats(f, lines[f["file"]]["boxes"], lines[f["file"]].get("mask_iou", []), c, threshold)
              for f in frames]

        def values(idx):
            scored = [x for i in idx for x in st[i][0]]
            objs = [v for i in idx for v in st[i][2]]
            n_true = sum(st[i][1] for i in idx)
            return {"mask_ap50": metrics.ap50(scored, n_true),
                    "mask_iou_mean": float(np.mean(objs)) if objs else None,
                    "mask_iou_50": float(np.mean([v >= metrics.IOU for v in objs])) if objs else None}
        point = values(range(len(frames)))
        boots = [values(idx) for idx in boot["index"]]
        n_true, n_frames = sum(s[1] for s in st), sum(1 for s in st if s[1])
        out[str(c)] = {k: metrics._fig(v, len(frames), n_true, metrics._percentiles([b[k] for b in boots])
                                       if v is not None else None) for k, v in point.items()}
        out[str(c)]["frames_with_class"] = n_frames
    return {"classes": out, "threshold": threshold, "iou": metrics.IOU, "frames": len(frames),
            "intervals": {"level": 0.95, **{k: v for k, v in boot.items() if k != "index"}}}
