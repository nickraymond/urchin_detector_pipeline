"""One still, every setting (D221): the picture is recorded, shrunk and cut into windows as the N6 does, each separate
pass is run once, and every setting's boxes are put together from its passes. Merging and judging are the golden set's
(app/evaluate/golden.py), per class."""

from __future__ import annotations

import cv2
import numpy as np

from app.evaluate import golden
from app.optimize import settings as st

LOW = .05       # detections below this score are not kept: no score limit goes lower


def _to(rgb: np.ndarray, wide: int) -> np.ndarray:
    """The picture with its long side `wide` px."""
    h, w = rgb.shape[:2]
    k = wide / max(w, h)
    size = (max(1, round(w * k)), max(1, round(h * k)))
    return rgb if size == (w, h) else cv2.resize(rgb, size, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)


def recorded(rgb: np.ndarray, res: int) -> np.ndarray:
    """The still at the recording's size; never enlarged."""
    return _to(rgb, min(st.WIDE[res], max(rgb.shape[:2])))


def one(predictor, rec: np.ndarray, full: tuple[int, int], width: int, over: int, low: float = LOW) -> np.ndarray:
    """One pass at `width`: [x0, y0, x1, y1, score, class index] in the still's own pixels, boxes cut by an inner window
    edge dropped."""
    W, H = full
    im = _to(rec, width)
    h, w = im.shape[:2]
    at = [(x, y) for y in st.starts(h, over) for x in st.starts(w, over)]
    cut = np.full((len(at), st.TILE, st.TILE, 3), golden.GREY, np.uint8)
    for k, (x, y) in enumerate(at):
        part = im[y:y + st.TILE, x:x + st.TILE]
        cut[k, :part.shape[0], :part.shape[1]] = part
    out, edge = [np.zeros((0, 6))], golden.EDGE
    for a in range(0, len(at), predictor.batch):
        for (x, y), d in zip(at[a:a + predictor.batch], predictor.predict(cut[a:a + predictor.batch])):
            d = np.asarray(d, float).reshape(-1, 6)
            d = d[d[:, 4] >= low]
            x0, y0, x1, y1 = d[:, 0] - d[:, 2] / 2, d[:, 1] - d[:, 3] / 2, d[:, 0] + d[:, 2] / 2, d[:, 1] + d[:, 3] / 2
            seam = ((x > 0) & (x0 < edge)) | ((y > 0) & (y0 < edge)) | ((x + st.TILE < w) & (x1 > st.TILE - edge)) \
                | ((y + st.TILE < h) & (y1 > st.TILE - edge))
            out.append(np.stack([(x0 + x) * W / w, (y0 + y) * H / h, (x1 + x) * W / w, (y1 + y) * H / h, d[:, 4],
                                 d[:, 5]], 1)[~seam])
    d = np.concatenate(out)
    d[:, :4] = np.clip(d[:, :4], 0, [W, H, W, H])
    return d


def corners(boxes) -> list[list[float]]:
    return [[x, y, x + w, y + h] for x, y, w, h in boxes]


def still(predictor, rgb: np.ndarray, sample: dict, ids: list[int], settings: list[dict]) -> dict:
    """{"n": {class id: animals}, "s": {setting key: {class id: [[score, 1 found / 0 wrong], ...]}}}; a detection on a
    place that may hold an unlabeled animal counts neither way."""
    H, W = rgb.shape[:2]
    recs = {r: recorded(rgb, r) for r in {s["res"] for s in settings}}
    passes = {p: one(predictor, recs[p[0]], (W, H), p[1], p[2]) for p in sorted(st.looks(settings))}
    left = corners(sample["ignore"])
    truth = {c: {"urchin": corners([b[1:5] for b in sample["boxes"] if b[0] == c]), "ignore": left} for c in ids}
    alone = {(p, i): golden.merge(d[d[:, 5] == i][:, :5]) for p, d in passes.items() for i in range(len(ids))}
    out = {}
    for s in settings:
        got = {}
        for i, c in enumerate(ids):
            d = alone[(s["res"], s["shrink"], s["over"]), i]
            if s["second"]:
                d = golden.merge(np.concatenate([d, alone[(s["res"], s["second"], 64), i]]))
            d = d[np.argsort(-d[:, 4], kind="stable")]
            got[str(c)] = [[round(float(b[4]), 3), int(ok)] for b, ok in zip(d, golden.judge(d, truth[c])) if ok is not None]
        out[s["key"]] = got
    return {"n": {str(c): len(t["urchin"]) for c, t in truth.items()}, "s": out}
