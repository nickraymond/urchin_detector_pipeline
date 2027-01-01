"""A project with a dataset, one trained model and drawn stills for the Results tests (D264). What the stand-in model below
finds follows from the colors, so every kind is known: a violet disc is an urchin to both (agreed), a magenta one is a sea star
to the person and an urchin to the model (other class), a dim one only the person saw (missed), an olive one only the model
(extra, as a sea star)."""

import json

import numpy as np
from PIL import Image, ImageDraw

from app import db
from app.datasets import versions
from app.sam import classes, results
from app.train import models
from tests.dataset_fixtures import dive, fake_export

URCHIN, STAR, ODD, DIM, ROCK = (90, 30, 140), (210, 100, 30), (200, 30, 130), (70, 95, 115), (160, 150, 50)
TRUTH = {URCHIN: 1, STAR: 3, ODD: 3, DIM: 1}           # the person's labels
SEES = {URCHIN: 0, STAR: 1, ODD: 0, ROCK: 1}           # the model's class index
CL = [{"id": 1, "name": "purple urchin", "kind": "object", "prompts": ["urchin"]},
      {"id": 3, "name": "sea star", "kind": "object", "prompts": ["sea star"]}]
W, H, CELL = 640, 480, 80


def layout(i: int, many: int = 1) -> list[tuple]:
    """The discs of still i: (color, column, row) of 80 px cells."""
    rng = np.random.default_rng(i)
    cells = [(c, r) for r in range(6) for c in range(8)]
    rng.shuffle(cells)
    plan = [URCHIN] * 4 * many + [STAR] * 2 * many + [ODD] * (2 * many if i % 2 == 0 else 0) + [DIM] * many + [ROCK] * many
    return [(colour, *cells[k]) for k, colour in enumerate(plan)]


def picture(discs: list[tuple]) -> Image.Image:
    img = Image.new("RGB", (W, H), (53, 81, 79))
    d = ImageDraw.Draw(img)
    for colour, c, r in discs:
        d.ellipse([c * CELL + 20, r * CELL + 20, c * CELL + 59, r * CELL + 59], fill=colour)
    return img


DISC = np.hypot(*np.mgrid[-19.5:20, -19.5:20]) <= 20


class Finder:
    """A predictor as app/evaluate/instance.py's: (det, masks) per tile; `Boxes` gives the boxes alone."""
    batch, device = 4, "none (fake)"

    def __init__(self, model_dir, recipe, job):
        pass

    def predict(self, tiles_):
        out = []
        for t in tiles_:
            det, masks = [], []
            for r in range(t.shape[0] // CELL):
                for c in range(t.shape[1] // CELL):
                    x, y = c * CELL + 39, r * CELL + 39
                    for colour, k in SEES.items():
                        if np.abs(t[y, x].astype(int) - colour).max() <= 12:
                            det.append([x + 1, y + 1, 40, 40, .95 - (c + r) * .03, k])
                            masks.append((x - 19, y - 19, DISC))
            out.append((np.asarray(det, np.float32).reshape(-1, 6), masks))
        return out


class Boxes(Finder):
    def predict(self, tiles_):
        return [det for det, _ in super().predict(tiles_)]


class Look:
    """The look-alike model's stand-in: the middle's color, and a little of where the disc is."""

    def __init__(self, job):
        pass

    def run(self, crops):
        from app.annotate import look
        out = np.zeros((len(crops), look.DIM), np.float32)
        out[:, :3] = crops[:, 100:124, 100:124].reshape(len(crops), -1, 3).mean(1) / 255
        out[:, 3] = crops.reshape(len(crops), -1).std(1) / 255
        return out


def project(folder, kind: str = "instance", stills: int = 4, many: int = 1, mixed: bool = False) -> str:
    """Fills an app project's folder; returns the model's id. `stills` of the dataset are Validate stills. `mixed`: every second
    still is twice as large, as from another camera."""
    frames = dive("reef", 1, stills * 2) + dive("cove", 2, stills) + dive("wall", 3, 2)
    out = fake_export(folder, frames)
    coco = json.loads((out / "detector_coco.json").read_text())
    by = {c["id"]: c for c in CL}
    (folder / classes.FILE_NAME).write_text(json.dumps({"settings": classes.parse(classes.DEFAULT_FILE.read_text())["settings"], "classes": CL}))
    (folder / "sam_raw").mkdir(exist_ok=True)
    (folder / "frames").mkdir(exist_ok=True)
    conn = db.connect(folder / "state.sqlite", create=True)
    coco["annotations"] = []
    for n, im in enumerate(coco["images"]):
        f, discs, units = im["file_name"], layout(n, many), {}
        z = 2 if mixed and n % 2 else 1
        w, h, disc = W * z, H * z, DISC.repeat(z, 0).repeat(z, 1)
        im.update(width=w, height=h)
        pic = picture(discs).resize((w, h), Image.NEAREST)
        pic.save(out / "images" / f)
        pic.save(folder / "frames" / f)
        k = 0
        for colour, c, r in discs:
            if colour not in TRUTH:
                continue
            k += 1
            cid, box = TRUTH[colour], [z * v for v in (c * CELL + 20, r * CELL + 20, c * CELL + 60, r * CELL + 60)]
            units.setdefault(by[cid]["name"], {"kind": "object", "settings": {}, "classes": {}, "masks": []})["masks"].append(
                {"mask_id": k, "class_id": cid, "score": .9, "box": box, "area": int(disc.sum()), "rle": results.encode({"box": box, "mask": disc}, w, h)})
            (x, y), a = box[:2], 20 * z
            coco["annotations"].append({"id": len(coco["annotations"]) + 1, "image_id": im["id"], "category_id": cid, "bbox": [x, y, 2 * a, 2 * a],
                                        "area": 1250 * z * z, "iscrowd": 0, "score": .9, "segmentation": [[x, y + a, x + a, y, x + 2 * a, y + a, x + a, y + 2 * a]],
                                        "added_by_hand": False})
        results.raw_path(folder, f).write_text(json.dumps({"format": 1, "frame": f, "width": w, "height": h, "units": units, "next_mask_id": k + 1}))
        conn.execute("INSERT OR REPLACE INTO frames (file, video, timestamp_ms, status) VALUES (?, 'abc123', ?, 'kept')", (f, n * 2000))
        conn.execute("INSERT INTO frame_review (frame, accepted, checked) VALUES (?, 1, '[1, 3]')", (f,))
    conn.commit()
    conn.close()
    (out / "detector_coco.json").write_text(json.dumps(coco))
    versions.freeze(folder)
    return model(folder, kind, {"factor": 1.0, "rule": "tiles of a still's height / 0.75, as in training"} if mixed else {"factor": 1.0})


def model(folder, kind: str = "instance", scale: dict | None = None) -> str:
    trainer = "yoloxproto" if kind == "instance" else "yolox"
    mdir = models.create(folder, f"{trainer}-nano-conv-640-c2", {
        "arch": {"kind": kind, "family": trainer, "classes": ["purple urchin", "sea star"], "size": "nano"},
        "train": {"trainer": trainer, "model_type": f"{trainer}-nano-conv", "dataset": {"version": 1, "hash": "h"}, "class_ids": [1, 3],
                  "tile": 640, "epochs": 2, "val_every": 1, "eval_scale": scale or {"factor": 1.0}, "eval_overlap": 0}})
    (mdir / "checkpoints").mkdir(exist_ok=True)
    (mdir / "checkpoints" / "best.pt").write_bytes(b"weights")
    return mdir.name
