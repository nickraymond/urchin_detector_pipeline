"""Made-up material for Optimize (D221): stills with dark round "urchins" and orange "sea stars" whose places are known,
frozen as a dataset, trained models without weights, and a stand-in for the 8-bit model that really looks at the picture,
so a finer look finds the smaller animals. Used by tests/test_optimize.py and the review copy (tools/annotate_demo.py)."""

import os
import json
import zlib
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from app.datasets import versions
from app.modeldefs import yolox, yoloxproto
from app.train import models
from tests.dataset_fixtures import dive, fake_export

INK = {1: (70, 30, 90), 3: (235, 130, 40)}                      # class id -> its colour on the made-up stills
SMALLEST = {"Nano": 13, "Tiny": 9, "Small": 7}                  # px a side in a window that a size still finds


def _paint(out: Path, wide: int, animals: int) -> None:
    """The export's pictures and boxes again, `wide` px and with animals to find."""
    p = out / "detector_coco.json"
    coco, tall = json.loads(p.read_text()), wide * 9 // 16
    coco["annotations"] = []
    for im in coco["images"]:
        rng = np.random.default_rng(zlib.crc32(im["file_name"].encode()))
        a = np.full((tall, wide, 3), (60, 92, 88), np.uint8)
        for k in range(animals):
            c, r = (3 if k % 3 == 2 else 1), int(wide * rng.uniform(.006, .026))
            x, y = int(rng.uniform(.04, .96) * wide), int(rng.uniform(.06, .94) * tall)
            cv2.circle(a, (x, y), r, INK[c], -1)
            coco["annotations"].append({"id": len(coco["annotations"]) + 1, "image_id": im["id"], "category_id": c,
                                        "bbox": [x - r, y - r, 2 * r, 2 * r], "area": 3 * r * r, "iscrowd": 0, "score": .9,
                                        "segmentation": [[x - r, y - r, x + r, y - r, x + r, y + r]], "added_by_hand": False})
        cv2.circle(a, (int(wide * rng.uniform(.1, .9)), int(tall * rng.uniform(.1, .9))), wide // 90, (90, 50, 100), -1)   # looks like one
        Image.fromarray(a).save(out / "images" / im["file_name"])
        Image.fromarray(np.zeros((tall, wide), np.uint8), mode="L").save(out / "seg_masks" / im["seg_mask"])
        im.update(width=wide, height=tall)
    p.write_text(json.dumps(coco))


def dataset(folder: Path, stills: int = 12, wide: int = 640, animals: int = 9) -> int:
    """Freeze a dataset of made-up stills, with `stills` in each of its small dives; its number."""
    out = fake_export(folder, dive("reef", 1, 4 * stills) + dive("cove", 2, stills) + dive("wall", 3, stills))
    _paint(out, wide, animals)
    return versions.freeze(folder)["number"]


def model(folder: Path, kind: str, size: str, version: int, classes=(1, 3)) -> str:
    names = [{1: "purple urchin", 3: "sea star"}[c] for c in classes]
    if kind == "detector":
        a, t = yolox.arch(size, 256, names, act="relu6"), {"trainer": "yolox", "model_type": f"yolox-{size}-relu6-conv"}
    else:
        a, t = yoloxproto.arch(size, 256, names), {"trainer": "instance", "model_type": f"yoloxproto-{size}-conv"}
    d = models.create(folder, f'{t["model_type"]}-256-c{len(names)}', {"arch": a, "train": {
        **t, "tile": 256, "epochs": 2, "dataset": {"version": version, "hash": "h"}, "class_ids": list(classes),
        "eval_scale": {"factor": 1.0}}})
    (d / "checkpoints").mkdir(exist_ok=True)
    (d / "checkpoints" / "best.pt").write_bytes(b"weights")
    return d.name


class Predictor:
    """The 8-bit model's stand-in: blobs of a class's colour, from the size its model still sees."""
    batch = 16

    def __init__(self, m: dict):
        self.least, self.classes = SMALLEST[m["size"]], m["classes"]
        if os.environ.get("BAD_MODEL") == m.get("code", "?"):
            raise RuntimeError("/Users/someone/data/m1/model_int8.tflite did not open.")
        self.bad = os.environ.get("BAD_PICTURE") == m.get("code", "?")

    def predict(self, stack):
        if self.bad:
            raise KeyError("data")
        out = []
        for tile in stack:
            got = []
            for i, c in enumerate(self.classes):
                near = (np.abs(tile.astype(int) - INK[c]).max(2) < 28).astype(np.uint8)
                n, _, stats, mid = cv2.connectedComponentsWithStats(near)
                for (x, y, w, h, area), (cx, cy) in zip(stats[1:], mid[1:]):
                    if min(w, h) >= self.least:
                        got.append([x + w / 2, y + h / 2, w, h, round(min(.95, .2 + w / 40), 3), i])
            out.append(np.array(got, float).reshape(-1, 6))
        return out

    def close(self):
        pass
