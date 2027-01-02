"""The evaluation scale and tiles (DESIGN D90), used by the trainer's validation (TRACKER S8 Fixes 2) and,
in S9, by the evaluate job. numpy only, so it is tested without torch.

Training resizes each frame by a rule that needs its labels (samples.BAND). A frame the model has never seen
gets one factor per model instead: EVAL_BOX (44 px, the band's middle) over the median shorter box side of
the *training* split at native pixels, worked out when training first starts and kept in recipe.json
(`train.eval_scale`). The resized frame is cut into canvas-sized tiles that overlap by the largest
training box at that scale, so every object lies whole in at least one tile. A detection that touches an edge
the tile shares with a neighbour is the cut-off copy of an object some other tile holds whole: it is dropped
(`cut_by_inner_edge`). The rest are put back in frame coordinates and NMS runs again across the seams (the
trainer does that part).
"""

from __future__ import annotations

import re

import numpy as np

from app.train import samples

EVAL_BOX = (samples.BAND[0] + samples.BAND[1]) / 2       # 44 px
SCALE_LIMITS = (0.03, 1.5)                                # the bounds training itself uses (samples._scale)
EDGE_PX = 2                                               # a box this close to a tile's edge is taken as cut by it


def eval_scale(train: list[dict]) -> dict:
    """{"raw": 44 / median shorter side, "factor": the same clamped to SCALE_LIMITS, "median_side_px",
    "boxes"} over every box of the training samples; factor None when the training split has no box."""
    sides = sorted(min(b[3], b[4]) for s in train for b in s["boxes"])
    if not sides:
        return {"raw": None, "factor": None, "median_side_px": None, "boxes": 0}
    mid = len(sides) // 2
    median = sides[mid] if len(sides) % 2 else (sides[mid - 1] + sides[mid]) / 2
    raw = EVAL_BOX / max(median, 1e-6)
    return {"raw": round(raw, 6), "factor": round(min(max(raw, SCALE_LIMITS[0]), SCALE_LIMITS[1]), 6),
            "median_side_px": round(median, 3), "boxes": len(sides)}


def eval_scale_by_height(train: list[dict], canvas: int) -> dict:
    """eval_scale for a model that runs on a computer (D266): EVAL_BOX over the median shorter box side as a share of its
    still's height, so each still gets its own factor. Cameras film the same scene at 960 px and at 2988 px high; one factor
    from the large ones would show the model animals a third of their size on the small ones. With stills of one height it is
    eval_scale's factor. "factor" is the middle training still's, for a reader."""
    one = eval_scale(train)
    if not one["factor"]:
        return one
    share = float(np.median([min(b[3], b[4]) / s["height"] for s in train for b in s["boxes"]]))
    out = {**one, "per_height": round(EVAL_BOX / max(share, 1e-6) / canvas, 6), "rule": "by each still's height"}
    middle = float(np.median([s["height"] for s in train if s["boxes"]]))
    return {**out, "factor": factor_of(out, {"height": middle}, canvas)}


def eval_scale_for_set(train: list[dict], other_heights, canvas: int) -> dict:
    """A YOLOX run's (D270): `eval_scale`, one factor, as the cameras' tools use it; but by each still's height when the
    dataset's Validate or Test has a height that no training still has (`other_heights`). One factor from 2160 and 2988 px
    stills would show the model the animals of a 960 px Test at under half the size it learned them at."""
    return eval_scale_by_height(train, canvas) if set(other_heights) - {s["height"] for s in train} else eval_scale(train)


def overlap_of(train: list[dict], scale: dict, canvas: int) -> tuple[int, bool]:
    """(the tiles' overlap, whether it was capped) with each still at its own factor."""
    at = [{"boxes": [[*b[:3], b[3] * k, b[4] * k] for b in s["boxes"]]} for s in train for k in [factor_of(scale, s, canvas)]]
    return overlap(at, 1.0, canvas), wanted_overlap(at, 1.0) > overlap(at, 1.0, canvas)


def per_height(scale: dict) -> float | None:
    """Every still is cut into tiles of its own height / this number, whatever its size: a run brought in (D265), an
    RF-DETR model trained here (D266), a YOLOX one on a dataset with other heights in Test (D270); None for a model with one
    factor. The first model brought in says it in its rule only."""
    got = scale.get("per_height") or (re.match(r"tiles of a still's height / ([\d.]+)", scale.get("rule") or "") or [None, None])[1]
    return float(got) if got else None


def factor_of(scale: dict, still: dict, canvas: int) -> float | None:
    """The eval factor of one still: `train.eval_scale`'s, or the one that gives this still its tiles by height."""
    by = per_height(scale)
    return round(min(max(canvas * by / still["height"], SCALE_LIMITS[0]), SCALE_LIMITS[1]), 6) if by else scale.get("factor")


def factors(scale: dict, stills: list[dict], canvas: int) -> float | dict[str, float] | None:
    """As the figures take it (metrics.py): one number, or file -> factor where it differs by still."""
    return {s["file"]: factor_of(scale, s, canvas) for s in stills} if per_height(scale) else scale.get("factor")


def wanted_overlap(train: list[dict], factor: float) -> int:
    """The largest training box's longer side at the eval factor, plus the margin at each side that
    `cut_by_inner_edge` treats as touching: with this overlap that box lies whole and clear of the edges in some tile."""
    longest = max((max(b[3], b[4]) for s in train for b in s["boxes"]), default=0.0)
    return int(round(longest * factor) + 2 * EDGE_PX + 1)


def overlap(train: list[dict], factor: float, canvas: int) -> int:
    """The tiles' overlap: `wanted_overlap`, at most half a canvas. When it is capped, objects larger than
    `guaranteed(overlap)` may lie whole in no tile clear of the edges, so `cut_by_inner_edge` keeps their
    edge-touching copies (QE PR 111)."""
    return min(canvas // 2, wanted_overlap(train, factor))


def guaranteed(overlap_px: int) -> int:
    """The longest box side that some tile is sure to hold whole and clear of its inner edges."""
    return max(0, overlap_px - 2 * EDGE_PX - 1)


def origins(length: int, canvas: int, overlap_px: int) -> list[int]:
    """Tile starts along one side of `length` px: the first at 0, the last flush with the far edge,
    neighbours `canvas - overlap_px` apart or closer. A side shorter than the canvas is one tile at 0
    (the rest of the canvas is grey)."""
    if length <= canvas:
        return [0]
    step = max(1, canvas - overlap_px)
    starts = list(range(0, length - canvas, step))
    return starts + [length - canvas]


def plan(width: int, height: int, canvas: int, overlap_px: int) -> list[tuple[int, int]]:
    """Every tile's top-left corner (x, y) in the resized frame, row by row."""
    return [(x, y) for y in origins(height, canvas, overlap_px) for x in origins(width, canvas, overlap_px)]



def cut_by_inner_edge(det: np.ndarray, ox: int, oy: int, canvas: int, width: int, height: int,
                      overlap_px: int) -> np.ndarray:
    """For detections [cx, cy, w, h, ...] in tile coordinates: True where the box touches an edge of the tile
    that lies inside the frame (a neighbouring tile overlaps it) and is no longer than `guaranteed(overlap_px)`,
    so another tile holds it whole. Edges on the frame's own border never count; a larger box is always kept."""
    if not len(det):
        return np.zeros(0, bool)
    x1, y1 = det[:, 0] - det[:, 2] / 2, det[:, 1] - det[:, 3] / 2
    x2, y2 = det[:, 0] + det[:, 2] / 2, det[:, 1] + det[:, 3] / 2
    touches = (((x1 <= EDGE_PX) & (ox > 0)) | ((y1 <= EDGE_PX) & (oy > 0))
               | ((x2 >= canvas - EDGE_PX) & (ox + canvas < width)) | ((y2 >= canvas - EDGE_PX) & (oy + canvas < height)))
    return touches & (np.maximum(det[:, 2], det[:, 3]) <= guaranteed(overlap_px))


def nms(det: np.ndarray, iou: float) -> np.ndarray:
    """Non-maximum suppression per class on [cx, cy, w, h, score, class, ...] rows (numpy, no torch): the rows
    kept, best score first. The seam merge of the evaluate job (D90); the trainer uses torchvision's."""
    if not len(det):
        return det
    det = det[np.argsort(-det[:, 4], kind="stable")]
    x1, y1 = det[:, 0] - det[:, 2] / 2, det[:, 1] - det[:, 3] / 2
    x2, y2 = det[:, 0] + det[:, 2] / 2, det[:, 1] + det[:, 3] / 2
    area = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    keep, gone = [], np.zeros(len(det), bool)
    for i in range(len(det)):
        if gone[i]:
            continue
        keep.append(i)
        same = (det[:, 5] == det[i, 5]) & ~gone
        iw = np.clip(np.minimum(x2[i], x2) - np.maximum(x1[i], x1), 0, None)
        ih = np.clip(np.minimum(y2[i], y2) - np.maximum(y1[i], y1), 0, None)
        inter = iw * ih
        over = inter / (area[i] + area - inter + 1e-9) > iou
        gone |= same & over
    return det[keep]
