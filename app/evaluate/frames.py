"""The per-frame view of one eval (S9 bite 3): every test frame with its true and predicted boxes, worst first.

    rows        one row per test frame: per class true / predicted / found at the eval's threshold (the matching of
                metrics.match, IoU 0.5), missed true boxes and false predictions; sorted by SORTS (default: the
                largest summed |count error|, the bake-off's figure, D91)
    overlay     the frame (upright, as exported) with the boxes drawn: true found white, true missed red,
                predictions that found a true box yellow, false ones cyan; JPEG bytes

Reads eval/<key>/eval.json and predictions.jsonl and the version's test frames; writes nothing. App side only, no
torch. The page is app/web/models_pages.py (/p/<name>/models/<id>/eval/<key>)."""

from __future__ import annotations

import io
import json
import re
from pathlib import Path

import numpy as np

from app.evaluate import metrics
from app.evaluate import run as runs
from app.train import models

# run.params' keys (D115: o-<outside source>-test-<hash> too); nothing else is a folder name
KEY = re.compile(r"^(v\d+|o-[a-z0-9_]+-test)-[0-9a-f]{12}(-w\d+)?(-b[0-9a-f]{8})?$")
COLOURS = {"found": (255, 255, 255), "missed": (255, 60, 60), "hit": (255, 220, 0), "false": (0, 220, 255)}
SORTS = {
    "count": ("largest count error first", lambda r: (-r["count_error"], -r["wrong"], r["file"])),
    "wrong": ("most missed + false boxes first", lambda r: (-r["wrong"], -r["count_error"], r["file"])),
    "file": ("by file name", lambda r: (r["file"],)),
}
LARGE_WIDTH = 3200       # as the Labeling page's large viewer (app/stages/label.py); smaller frames stay as they are


class FramesError(ValueError):
    """The eval cannot be shown (missing, unfinished or its test set changed): the message says why."""


def eval_folder(folder: Path, model_id: str, key: str) -> Path:
    if not KEY.match(key):
        raise FramesError(f"{key!r} is not an eval of this app (expected v<version>-<test hash>…).")
    out = runs.eval_dir(folder, models.model_dir(folder, model_id).name, key)
    if not (out / "eval.json").is_file():
        raise FramesError(f"Model {model_id} has no finished eval {key} (no eval.json): evaluate it from the model "
                          "list, or let the running evaluation finish.")
    return out


def load(folder: Path, model_id: str, key: str) -> dict:
    """{"eval": eval.json, "frames": the test samples, "predictions": file -> boxes, "names": class id -> name}."""
    out = eval_folder(folder, model_id, key)
    ev = json.loads((out / "eval.json").read_text())
    if ev.get("kind") == "segmenter":                 # S10 bite 2b: no boxes; its frames page comes with Compare (2c)
        raise FramesError(f"Eval {key} is a segmenter's: its per-frame view is not built yet; its figures are on the "
                          "model list.")
    ids = [int(c) for c in ev["class_ids"]]
    if ev.get("outside"):                             # D115: the outside source's own test split
        o = ev["outside"]
        frames = runs.outside_frames(o["dir"], o["key"])
        if not frames or not key.startswith(runs.outside_key(o["key"], frames)):
            raise FramesError(f"{o['label']} is no longer the one eval {key} scored: the boxes cannot be shown.")
        try:
            preds = runs.read_predictions(out, [f["file"] for f in frames])
        except RuntimeError as e:
            raise FramesError(str(e)) from None
        return {"eval": ev, "frames": frames, "predictions": preds, "names": {0: "urchin"}}
    frames = runs.test_frames(folder, int(ev["version"]), ids)
    if not frames or not key.startswith(f"v{ev['version']}-{runs.test_hash(frames, ids)}"):
        raise FramesError(f"Version {ev['version']}'s test split is no longer the one eval {key} scored (it was "
                          "changed by hand): the boxes cannot be shown against it.")
    try:
        preds = runs.read_predictions(out, [f["file"] for f in frames])
    except RuntimeError as e:
        raise FramesError(str(e)) from None
    recipe = models.read_recipe(models.model_dir(folder, model_id))
    t = recipe.get("train", {})
    names = {int(c): n for c, n in zip(t.get("class_ids") or [], recipe.get("arch", {}).get("classes", []))}
    return {"eval": ev, "frames": frames, "predictions": preds, "names": names}


def _one(sample: dict, boxes: list, c: int, threshold: float) -> dict:
    """True and predicted boxes of class c on one frame, each with whether it matched (metrics.match)."""
    t = np.array([b[1:5] for b in sample["boxes"] if b[0] == c], float).reshape(-1, 4)
    p = np.array([b[1:6] for b in boxes if b[0] == c and b[5] >= threshold], float).reshape(-1, 5)
    hit, found = metrics.match(p, t)
    return {"true": t, "pred": p, "hit": hit, "found": found}


def rows(data: dict, sort: str = "count", classes=None) -> list[dict]:
    """Per test frame: its classes' boxes and the frame's missed, false and |count error|; with `classes`, over
    those of the eval's scored classes only (the Compare page's side by side, QE PR 175)."""
    ev, thr = data["eval"], float(data["eval"]["threshold"])
    scored = [c for c in ev.get("scored_class_ids") or ev["class_ids"] if classes is None or int(c) in classes]
    out = []
    for i, s in enumerate(data["frames"]):
        per, missed, false, err = [], 0, 0, 0
        for c in scored:
            m = _one(s, data["predictions"].get(s["file"], []), int(c), thr)
            n_t, n_p, n_f = len(m["true"]), len(m["pred"]), int(m["found"].sum())
            if n_t or n_p:
                per.append({"name": data["names"].get(int(c), f"class {c}"), "true": n_t, "pred": n_p,
                            "found": n_f})
            missed, false, err = missed + n_t - n_f, false + n_p - int(m["hit"].sum()), err + abs(n_p - n_t)
        out.append({"i": i, "file": s["file"], "classes": per, "missed": missed, "false": false,
                    "wrong": missed + false, "count_error": err})
    return sorted(out, key=SORTS.get(sort, SORTS["count"])[1])


def overlay(data: dict, file: str, width: int = LARGE_WIDTH) -> bytes:
    from PIL import Image, ImageDraw

    from app import images
    sample = next((s for s in data["frames"] if s["file"] == file), None)
    if sample is None:
        raise FramesError(f"{file} is not a test frame of this eval.")
    im = images.open_upright(Path(sample["image"])).convert("RGB")
    k = im.width / float(sample["width"] or im.width)               # boxes are in the manifest's pixels
    s = min(1.0, width / im.width)
    if s < 1.0:
        im = im.resize((round(im.width * s), round(im.height * s)), Image.BILINEAR)
    d, line = ImageDraw.Draw(im), max(2, round(im.width / 800))
    thr = float(data["eval"]["threshold"])
    for c in data["eval"].get("scored_class_ids") or data["eval"]["class_ids"]:
        m = _one(sample, data["predictions"].get(file, []), int(c), thr)
        for boxes, ok, yes, no in ((m["true"], m["found"], "found", "missed"), (m["pred"], m["hit"], "hit", "false")):
            for (x, y, w, h, *_), good in zip(boxes, ok):
                x, y, w, h = (v * k * s for v in (x, y, w, h))
                d.rectangle([x, y, x + w, y + h], outline=COLOURS[yes if good else no], width=line)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=85)
    return buf.getvalue()
