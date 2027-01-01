"""Pictures of an instance segmenter's test frames (S10; Nick, via lead 8, 2026-11-30: "a visual ... of what their
instance segmentation looks like compared to the test data"): for each test frame of an evaluation, the frame at the
model's eval scale with the true outlines in white and the predicted masks (at the figures' score threshold) filled in
yellow with their box, written as PNG next to the evaluation (`eval/<key>/overlays/`). The laptop's reference for the
boards' own pictures. Read only on the model and the dataset; it writes nothing else.

    python -m app.evaluate.overlays --config <config.local.toml> <project> <model id> [<eval key>]
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from app.evaluate import instance as ev
from app.evaluate import run as runs
from app.train import models, tiles

DRAW_MAX = 1600            # px: the longer side of a picture
TRUTH, PRED = (255, 255, 255), (255, 220, 0)


def picture(image: np.ndarray, truth: list, masks: list, boxes: list, threshold: float) -> Image.Image:
    """The resized frame with true outlines (white edge) and the predicted masks at or above threshold (yellow fill,
    yellow box), shrunk to DRAW_MAX on its longer side."""
    im = Image.fromarray(image).convert("RGB")
    fill = np.zeros(image.shape[:2], bool)
    edge = np.zeros(image.shape[:2], bool)
    for (x0, y0, m), b in zip(masks, boxes):
        if b[5] >= threshold:
            h, w = m[:fill.shape[0] - y0, :fill.shape[1] - x0].shape
            fill[y0:y0 + h, x0:x0 + w] |= m[:h, :w]
    for x0, y0, m in truth:
        h, w = m[:edge.shape[0] - y0, :edge.shape[1] - x0].shape
        inner = np.zeros_like(m)
        inner[1:-1, 1:-1] = m[1:-1, 1:-1] & m[:-2, 1:-1] & m[2:, 1:-1] & m[1:-1, :-2] & m[1:-1, 2:]
        edge[y0:y0 + h, x0:x0 + w] |= (m & ~inner)[:h, :w]
    a = np.asarray(im).astype(np.float32)
    a[fill] = a[fill] * 0.55 + np.asarray(PRED, np.float32) * 0.45
    a[edge] = TRUTH
    im = Image.fromarray(a.astype(np.uint8))
    d = ImageDraw.Draw(im)
    for _, x, y, w, h, sc in boxes:
        if sc >= threshold:
            d.rectangle([x, y, x + w, y + h], outline=PRED)
    k = min(1.0, DRAW_MAX / max(im.size))
    if k < 1.0:
        im = im.resize((max(1, round(im.width * k)), max(1, round(im.height * k))), Image.BOX)
    return im


def render(folder: Path, model_id: str, key: str | None = None, limits: dict | None = None) -> Path:
    """Every test frame of the model's evaluation `key` (default: its newest) -> <eval dir>/overlays/<frame>.png."""
    folder = Path(folder)
    mdir = models.root(folder) / model_id
    recipe = models.read_recipe(mdir)
    if recipe["arch"].get("kind") != "instance":
        raise SystemExit(f"{model_id} is not an instance segmenter.")
    root = mdir / "eval"
    keys = sorted((p for p in root.iterdir() if (p / "eval.json").is_file()), key=lambda p: p.stat().st_mtime) \
        if root.is_dir() else []
    out_eval = (root / key) if key else (keys[-1] if keys else None)
    if out_eval is None or not (out_eval / "eval.json").is_file():
        raise SystemExit(f"{model_id} has no finished evaluation{' ' + key if key else ''}: evaluate it first.")
    ev_json = json.loads((out_eval / "eval.json").read_text())
    ids = list(recipe["train"]["class_ids"])
    frames = runs.test_frames(folder, int(ev_json["version"]), ev_json["class_ids"], outlines=True)
    predictor = ev.Predictor(mdir, recipe, {"limits": limits or {}})
    dest = out_eval / "overlays"
    dest.mkdir(exist_ok=True)
    canvas = int(ev_json["canvas"])
    for n, s in enumerate(frames, 1):
        factor = tiles.factor_of(ev_json["eval_scale"], s, canvas)
        boxes, _, _, pic = ev.found(s, factor, canvas, int(ev_json["eval_overlap"]), predictor, runs.NMS_IOU)
        sc = pic["image"].shape[1] / s["width"]
        drawn = [[ids[b[0]], b[1] * sc, b[2] * sc, b[3] * sc, b[4] * sc, b[5]] for b in boxes]
        im = picture(pic["image"], pic["truth"], pic["masks"], drawn, runs.THRESHOLD)
        p = dest / (Path(s["file"]).stem + ".png")
        tmp = p.with_name(f".{p.name}.tmp")
        im.save(tmp, format="PNG")
        os.replace(tmp, p)
        shown = sum(1 for b in boxes if b[5] >= runs.THRESHOLD)
        print(f"{n}/{len(frames)} {p.name}: {len(s['boxes'])} true, {shown} predicted at {runs.THRESHOLD}", flush=True)
    return dest


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("project")
    ap.add_argument("model_id")
    ap.add_argument("key", nargs="?")
    ap.add_argument("--device", default=None)
    a = ap.parse_args(argv)
    from app import config
    cfg = config.load(Path(a.config))
    print(render(Path(cfg.data_dir) / "projects" / a.project, a.model_id, a.key, {"device": a.device}))


if __name__ == "__main__":
    main()
