"""Made-up material for Optimize (D221): stills with dark round "urchins" and orange "sea stars" whose places are known,
frozen as a dataset, trained models without weights, and a stand-in for the 8-bit model that really looks at the picture,
so a finer look finds the smaller animals. Used by tests/test_optimize.py and the review copy (tools/annotate_demo.py)."""

import csv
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


def _sea(name: str) -> tuple[np.ndarray, list[tuple], list[tuple]]:
    """(the sea floor, its animals (class, x, y, r), things that only look like one)."""
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    f = cv2.resize(rng.integers(95, 175, (90, 200, 3), np.uint8), (1600, 720), interpolation=cv2.INTER_CUBIC)
    spots = []
    while len(spots) < 34:
        x, y, r = int(rng.integers(80, 1500)), int(rng.integers(60, 660)), int(rng.integers(9, 24))
        if all(np.hypot(x - a, y - b) > r + c + 10 for a, b, c in spots):
            spots.append((x, y, r))
    animals = [(3 if k % 3 == 2 else 1, *q) for k, q in enumerate(spots[:28])]
    return f, animals, [(x, y, 12) for x, y, _ in spots[28:]]


def _shot(f: np.ndarray, i: int, near: bool) -> tuple:
    """Frame i (30 a second) of a dive over the floor, and where a place of the floor is on it. With `near` strips of the bottom
    pass by at another speed, as when a camera moves in on rocks: no one motion fits the picture."""
    a, z, dx = .0002 * i, 1 + .0003 * i, 1.0 * i
    c, s = z * np.cos(a), z * np.sin(a)
    m = np.array([[c, -s, -60 - dx], [s, c, -80 - .2 * i]])
    pic = cv2.warpAffine(f, m, (640, 360))
    if near:                                                       # every second strip of the bottom passes at 3 times the speed
        fast = cv2.warpAffine(f, m + [[0, 0, -2 * dx], [0, 0, 0]], (640, 360))
        for y in range(0, 360, 80):
            pic[y:y + 40] = fast[y:y + 40]
    return pic, lambda x, y, r: (*(m[:, :2] @ (x, y) + m[:, 2]), r * z)


def filmed(folder: Path, media: Path, stills: int = 11, near: bool = False, only: tuple[str, ...] = ("reef", "cove", "wall")) -> int:
    """Freeze a dataset whose stills come from made-up videos (10 s at 30 a second, a still every 0.8 s) that are there to be
    read, for the dives in `only`; its number. Every animal on a still has its box."""
    out = fake_export(folder, dive("reef", 1, 4 * stills) + dive("cove", 2, stills) + dive("wall", 3, stills))
    coco = json.loads((out / "detector_coco.json").read_text())
    with (out / "frame_metrics.csv").open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    by, seen, taken = {im["file_name"]: im for im in coco["images"]}, {}, {}
    coco["annotations"] = []
    Path(media).mkdir(parents=True, exist_ok=True)
    for row in rows:
        name = Path(row["source"]).stem
        n = taken[name] = taken.get(name, -1) + 1
        part = f"{name}_{n // stills}"                             # a video holds `stills` of them
        if part not in seen:
            seen[part] = _sea(part)
            path = Path(media) / f"{part}.mp4"
            if name.split("-")[0] in only and not path.is_file():
                w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (640, 360))
                ground = _painted(seen[part])
                for i in range(300):
                    w.write(_shot(ground, i, near)[0][:, :, ::-1])
                w.release()
        at = round((.6 + .8 * (n % stills)) * 30)
        pic, place = _shot(_painted(seen[part]), at, near)
        im = by[row["frame"]]
        for c, *spot in seen[part][1]:
            x, y, r = place(*spot)
            b = np.clip([x - r, y - r, x + r, y + r], 0, [640, 360, 640, 360])
            if b[2] - b[0] > r and b[3] - b[1] > r:
                x0, y0, w, h = float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])
                coco["annotations"].append({"id": len(coco["annotations"]) + 1, "image_id": im["id"], "category_id": c,
                                            "bbox": [x0, y0, w, h], "area": w * h, "iscrowd": 0, "score": .9, "added_by_hand": False,
                                            "segmentation": [[x0, y0, x0 + w, y0, x0 + w, y0 + h]]})
        Image.fromarray(pic).save(out / "images" / im["file_name"])
        Image.fromarray(np.zeros((360, 640), np.uint8), mode="L").save(out / "seg_masks" / im["seg_mask"])
        im.update(width=640, height=360)
        row.update(source=str(Path(media) / f"{part}.mp4"), timestamp_ms=round(at * 1000 / 30))
    (out / "detector_coco.json").write_text(json.dumps(coco))
    with (out / "frame_metrics.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return versions.freeze(folder)["number"]


def _painted(sea: tuple) -> np.ndarray:
    f = sea[0].copy()
    for c, x, y, r in sea[1]:
        cv2.circle(f, (x, y), r, INK[c], -1)
    for x, y, r in sea[2]:
        cv2.circle(f, (x, y), r, (90, 50, 100), -1)
    return f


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
                near = cv2.inRange(np.ascontiguousarray(tile), *(np.clip(np.array(INK[c]) + d, 0, 255).astype(np.uint8) for d in (-39, 39)))
                n, _, stats, mid = cv2.connectedComponentsWithStats(near)
                for (x, y, w, h, area), (cx, cy) in zip(stats[1:], mid[1:]):
                    if min(w, h) >= self.least:
                        got.append([x + w / 2, y + h / 2, w, h, round(min(.95, .2 + w / 40), 3), i])
            out.append(np.array(got, float).reshape(-1, 6))
        return out

    def close(self):
        pass
