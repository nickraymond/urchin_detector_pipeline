"""What a dataset version holds, per split (D256; Nick, 2026-12-31: "capture the training split so we document the data set
and its breakdown"): videos, dives, stills, and per class the stills it is on, its objects and how many of them have a
mask. A training run keeps it in its recipe (app/train/worker.py), so a model says what it learned from even when nobody
opens the dataset again. Counted from the frozen files, never from the project's live labels.

"stills" are the detector's: a still the split check left out is counted apart (`left_out`). "no_answer" counts the places on
them where an animal is but nobody said which (ignore_boxes, D214): training learns nothing there."""

from __future__ import annotations

import csv
import json
from functools import lru_cache
from pathlib import Path

from app.datasets import versions
from app.datasets.combine import dive_of
from app.datasets.splits import SPLITS


def _has_mask(a: dict) -> bool:
    seg = a.get("segmentation")
    return isinstance(seg, dict) or any(len(p) >= 6 for p in seg or [])


def of(folder: Path, number: int) -> dict:
    """{"dataset_id", "name", "created", "grouped_by", "split_warning", "splits": {split: {"videos", "dives", "stills",
    "left_out", "no_answer"}}, "classes": [{"id", "name", split: {"stills", "objects", "masks"}}]}"""
    vdir = versions.root(folder) / f"v{int(number)}"
    return json.loads(_count(str(vdir), (vdir / "detector_coco.json").stat().st_mtime_ns))


@lru_cache(maxsize=64)
def _count(where: str, _stamp: int) -> str:
    """A frozen version is counted once; as text, so no caller can change what the next one gets."""
    vdir = Path(where)
    m = json.loads((vdir / "manifest.json").read_text())
    coco = json.loads((vdir / "detector_coco.json").read_text())
    with (vdir / "frame_metrics.csv").open(newline="") as fh:
        rows = {r["frame"]: r for r in csv.DictReader(fh)}
    used = {i["file_name"]: i["id"] for i in coco["images"]}
    split_of = {used[f["file"]]: f["split"] for f in m["frames"] if f["file"] in used}
    splits = {}
    for s in SPLITS:
        mine = [f for f in m["frames"] if f["split"] == s]
        on = [f for f in mine if f["file"] in used]
        splits[s] = {"videos": len({f["source"] for f in on if f.get("source")}),
                     "dives": len({dive_of(f, rows.get(f["file"], {})) for f in on}),
                     "stills": len(on), "left_out": len(mine) - len(on),
                     "no_answer": sum(len(f.get("ignore_boxes") or []) for f in on)}
    names = {c["id"]: c["name"] for c in m["classes"]}
    classes = {c["id"]: {"id": c["id"], "name": names.get(c["id"], c["name"]),
                         **{s: {"stills": set(), "objects": 0, "masks": 0} for s in SPLITS}} for c in coco["categories"]}
    for a in coco["annotations"]:
        at = classes[a["category_id"]][split_of[a["image_id"]]]
        at["stills"].add(a["image_id"])
        at["objects"] += 1
        at["masks"] += _has_mask(a)
    for c in classes.values():
        for s in SPLITS:
            c[s]["stills"] = len(c[s]["stills"])
    return json.dumps({"dataset_id": m.get("dataset_id", ""), "name": m.get("name", ""), "created": m.get("created"),
            "grouped_by": m.get("grouped_by"), "split_warning": m.get("split_warning"), "splits": splits,
            "classes": [c for c in classes.values() if any(c[s]["objects"] for s in SPLITS)]})
