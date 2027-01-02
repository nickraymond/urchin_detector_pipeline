"""A YOLOX model's score on the golden set: stills Nick checked by hand that no model ever learns from (Compare, D218).

`<data folder>/golden.json` says where the set is: {"name": "Golden set v1", "folder": <a folder with truth.json and
frames/>, "class": "urchin"}. Without it nothing is scored. truth.json: {still: {"urchin": [[x0, y0, x1, y1]], "star":
[...], "ignore": [...]}}; a box on an `ignore` area counts neither way.

Each still is looked at as the N6 camera does: at 1280 px wide and again at 640, cut into 256 px tiles that share 64 px
or more (28 + 6 tiles of a 1920 x 1080 frame). Boxes cut by an inner tile edge are dropped, the rest merged. A urchin is
found when a box overlaps it by IoU 0.5. The rules are those of the benchmark that set golden v1
(tracking_benchmark_v1/code: detect.py, stills.py, score_golden.py), kept to the letter so the numbers can be compared.

The result is `<model folder>/golden.json`, written once per best.pt at the end of the model's evaluation, or by the
`golden` job, which Compare's Score button starts for a trained model that has none. It is a report: nothing picks weights, cut-offs or
a starting model with it. A segmenter is scored by its boxes (D269): the set has no outlines.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from app import images
from app.datasets import versions
from app.evaluate import run as runs
from app.jobctl import Kind
from app.jobctl import worker as jw
from app.train import models

SETTINGS, RESULT = "golden.json", "golden.json"
WIDTHS, TILE, STEP, EDGE, GREY = (1280, 640), 256, 192, 3, 114
SAME, INSIDE, HIT = 0.45, 0.7, 0.5


class GoldenError(RuntimeError):
    """The golden set is named in golden.json but cannot be read."""


def settings(data_dir: Path) -> dict | None:
    """The golden set's {"name", "folder", "class", "truth", "truth_sha256"}; None when this app has none (no
    golden.json). A set that is named but not there raises GoldenError: nothing may skip it in silence (QC PR 353)."""
    p = Path(data_dir) / SETTINGS
    if not p.is_file():
        return None
    try:
        d = json.loads(p.read_text())
        truth = Path(d["folder"]) / "truth.json"
        got = {"name": d["name"], "folder": Path(d["folder"]), "class": d["class"], "truth": json.loads(truth.read_text()),
               "truth_sha256": versions.sha256_file(truth)}
        lost = [f for f in got["truth"] if not (got["folder"] / "frames" / f).is_file()]
    except OSError as e:
        raise GoldenError(f"The golden set was not found ({e.filename}). Connect its disk, or correct {p}.") from None
    except (ValueError, KeyError, TypeError) as e:
        raise GoldenError(f"The golden set could not be read ({type(e).__name__}: {e}). Correct {p}.") from None
    if lost:
        raise GoldenError(f"The golden set lacks {len(lost)} of its {len(got['truth'])} stills, e.g. {lost[0]}.")
    return got


def overlaps(b, others) -> tuple[np.ndarray, np.ndarray]:
    """IoU, and overlap over the smaller box, of one box against many."""
    x0, y0 = np.maximum(b[0], others[:, 0]), np.maximum(b[1], others[:, 1])
    x1, y1 = np.minimum(b[2], others[:, 2]), np.minimum(b[3], others[:, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    a, o = (b[2] - b[0]) * (b[3] - b[1]), (others[:, 2] - others[:, 0]) * (others[:, 3] - others[:, 1])
    return inter / (a + o - inter + 1e-9), inter / (np.minimum(a, o) + 1e-9)


def merge(d: np.ndarray) -> np.ndarray:
    d, keep = d[np.argsort(-d[:, 4])], []
    while len(d):
        keep.append(d[0])
        iou, inside = overlaps(d[0], d[1:])
        d = d[1:][(iou < SAME) & (inside < INSIDE)]
    return np.array(keep).reshape(-1, 5)


def starts(length: int) -> list[int]:
    n = max(1, math.ceil((length - TILE) / STEP - .03) + 1)
    return np.linspace(0, max(0, length - TILE), n).round().astype(int).tolist()


def look(predictor, im: Image.Image, width: int) -> np.ndarray:
    """One pass over a still at `width` px wide: [x0, y0, x1, y1, score] in the still's own pixels."""
    W, H = im.size
    w, h = width, round(H * width / W)
    rgb = cv2.resize(np.asarray(im), (w, h), interpolation=cv2.INTER_AREA)
    at = [(x, y) for y in starts(h) for x in starts(w)]
    cut = np.full((len(at), TILE, TILE, 3), GREY, np.uint8)
    for k, (x, y) in enumerate(at):
        part = rgb[y:y + TILE, x:x + TILE]
        cut[k, :part.shape[0], :part.shape[1]] = part
    out = [np.zeros((0, 5))]
    for a in range(0, len(at), predictor.batch):
        for (x, y), d in zip(at[a:a + predictor.batch], predictor.predict(cut[a:a + predictor.batch])):
            d = np.asarray(d[0] if isinstance(d, tuple) else d, float)         # a segmenter gives (boxes, masks).reshape(-1, 6)
            x0, y0, x1, y1 = d[:, 0] - d[:, 2] / 2, d[:, 1] - d[:, 3] / 2, d[:, 0] + d[:, 2] / 2, d[:, 1] + d[:, 3] / 2
            seam = ((x > 0) & (x0 < EDGE)) | ((y > 0) & (y0 < EDGE)) | ((x + TILE < w) & (x1 > TILE - EDGE)) \
                | ((y + TILE < h) & (y1 > TILE - EDGE))
            out.append(np.stack([(x0 + x) * W / w, (y0 + y) * H / h, (x1 + x) * W / w, (y1 + y) * H / h, d[:, 4]], 1)[~seam])
    d = np.concatenate(out)
    d[:, :4] = np.clip(d[:, :4], 0, [W, H, W, H])
    return merge(d)


def judge(d: np.ndarray, truth: dict) -> list[bool | None]:
    """Per box, best score first: found a urchin, did not, or None (on an area left out of the set)."""
    g, used, out = np.array(truth["urchin"], float).reshape(-1, 4), set(), []
    left = np.array(truth.get("ignore") or [], float).reshape(-1, 4)
    for b in d[np.argsort(-d[:, 4], kind="stable")]:
        iou = overlaps(b[:4], g)[0] if len(g) else np.zeros(0)
        iou[list(used)] = 0
        if len(g) and iou.max() >= HIT:
            used.add(int(np.argmax(iou)))
            out.append(True)
            continue
        x, y = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        on = len(left) and (((left[:, 0] <= x) & (x <= left[:, 2]) & (left[:, 1] <= y) & (y <= left[:, 3])).any()
                            or (np.clip(np.minimum(b[2], left[:, 2]) - np.maximum(b[0], left[:, 0]), 0, None)
                                * np.clip(np.minimum(b[3], left[:, 3]) - np.maximum(b[1], left[:, 1]), 0, None)
                                >= .5 * (b[2] - b[0]) * (b[3] - b[1])).any())
        out.append(None if on else False)
    return out


def figures(found: dict[str, np.ndarray], truth: dict) -> dict:
    """{"map50", "found", "correct" (shares at score 0.3, D91), "urchins"} from every still's boxes."""
    n, rows = sum(len(t["urchin"]) for t in truth.values()), []
    for f, t in truth.items():
        rows += [(s, ok) for s, ok in zip(np.sort(found[f][:, 4])[::-1], judge(found[f], t)) if ok is not None]
    a = np.array(sorted(rows, reverse=True), float).reshape(-1, 2)
    tp = np.cumsum(a[:, 1])
    r, p = tp / max(1, n), tp / np.arange(1, len(a) + 1)
    p = np.maximum.accumulate(p[::-1])[::-1]
    ap = np.mean([p[np.searchsorted(r, q)] if len(r) and q <= r[-1] else 0 for q in np.linspace(0, 1, 101)])
    sure = a[a[:, 0] >= runs.THRESHOLD, 1]
    return {"map50": round(float(ap), 4), "found": round(float(sure.sum() / max(1, n)), 4),
            "correct": round(float(sure.mean()), 4) if len(sure) else None, "urchins": n, "stills": len(truth)}


def score(mdir: Path, predictor, golden: dict) -> dict:
    """Score one model's best.pt and write <mdir>/golden.json; the same weights on the same set are not scored twice."""
    sha, out = versions.sha256_file(mdir / "checkpoints" / "best.pt"), mdir / RESULT
    had = result(mdir)
    if had and had.get("weights_sha256") == sha and had.get("truth_sha256") == golden["truth_sha256"]:
        return had
    found = {}
    for f in golden["truth"]:
        im = images.open_upright(golden["folder"] / "frames" / f).convert("RGB")
        found[f] = merge(np.concatenate([look(predictor, im, w) for w in WIDTHS]))
    got = {"set": golden["name"], "truth_sha256": golden["truth_sha256"], "weights_sha256": sha, "threshold": runs.THRESHOLD,
           **figures(found, golden["truth"])}
    tmp = mdir / f".{RESULT}.tmp"
    tmp.write_text(json.dumps(got, indent=1))
    os.replace(tmp, out)
    return got


def clean(d) -> dict | None:
    """A score record the page can draw: mAP50 a share from 0 to 1; Found and Correct too, else None. None without one."""
    share = lambda v: v if type(v) in (int, float) and 0 <= v <= 1 else None  # noqa: E731  (NaN fails both comparisons)
    if not isinstance(d, dict) or share(d.get("map50")) is None:
        return None
    return {**d, "found": share(d.get("found")), "correct": share(d.get("correct"))}


def result(mdir: Path) -> dict | None:
    """A model's golden.json; None when it has none or it holds no usable mAP50."""
    try:
        return clean(json.loads((mdir / RESULT).read_text()))
    except (OSError, ValueError):
        return None


TRAINERS = ("yolox", "yoloxproto")


def takes(recipe: dict, golden: dict) -> bool:
    """Only a one-class YOLOX detector or segmenter of the set's own class is scored."""
    return recipe["train"].get("trainer") in TRAINERS and recipe["arch"].get("classes") == [golden["class"]]


def other_name(recipe: dict, golden: dict) -> str:
    """The class of a one-class YOLOX model that looks like the set's under another name ("purple urchin"), else ""."""
    c = recipe["arch"].get("classes") or []
    near = recipe["train"].get("trainer") in TRAINERS and len(c) == 1 and golden["class"].lower() in str(c[0]).lower()
    return c[0] if near and c[0] != golden["class"] else ""


def due(mdir: Path, golden: dict) -> bool:
    """Has today's best.pt no score on this set yet?"""
    best, had = mdir / "checkpoints" / "best.pt", result(mdir)
    return best.is_file() and takes(models.read_recipe(mdir), golden) and not (
        had and had.get("truth_sha256") == golden["truth_sha256"] and had.get("weights_sha256") == versions.sha256_file(best))


def score_model(data_dir: Path, folder: Path, model_id: str, predictor=None) -> dict | None:
    """The evaluate job's last step and the golden job; None when there is no golden set or it is not for this model."""
    golden = settings(data_dir)
    mdir = models.root(folder) / model_id
    if golden is None:
        return None
    recipe = models.read_recipe(mdir)
    if not takes(recipe, golden):
        return None
    if predictor is None:
        from app.evaluate import instance, yolox
        predictor = (instance if recipe["train"]["trainer"] == "yoloxproto" else yolox).Predictor(mdir, recipe, {})
    return score(mdir, predictor, golden)


def main() -> None:
    """The `golden` job: a model whose evaluation could not score it on the golden set (Compare's Score)."""
    job = jw.load_job()
    got = score_model(job["data_dir"], Path(job["folder"]), job["model_id"])
    if got is None:
        raise GoldenError("The golden set is not for this model, or golden.json is gone.")
    jw.emit("done", message=f"scored {got['stills']} golden stills: mAP50 {got['map50']:.2f}")


def golden_kind() -> Kind:
    return Kind("golden", module="app.evaluate.golden", pausable=False)


if __name__ == "__main__":
    jw.run(main)
