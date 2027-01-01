"""Run by tests/test_rfdetr_seg_trainer.py on the python of RF-DETR-Seg Large's tool environment: its trainer on synthetic
frames (50 px boxes with round outlines on 320 x 240), 96 px canvases, 2 epochs, started from a made-up published file
of the real one's shape (300 queries, 91 classes), with a pause mid-epoch and a resume, then the evaluate job's predictor
on the weights it kept. Prints one JSON line."""

import hashlib
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from app import modeldefs
from app.datasets import loaders
from app.modeldefs import rfdetr as rdef
from app.train import models, starting, worker
from app.train.rfdetr_det import CUT, is_class_layer
from app.train.rfdetr_seg import Trainer, only_outlined
from tests.dataset_fixtures import frames

NAMES = ["purple urchin", "sea star"]


def disc(x, y, w, h):
    at = [2 * math.pi * k / 24 for k in range(24)]
    return [[v for a in at for v in (x + w / 2 + w / 2 * math.cos(a), y + h / 2 + h / 2 * math.sin(a))]]


def outlined(rows, bare=()):
    """Each box's round outline; `bare` = indices of the boxes without one in every frame."""
    return [{**s, "polygons": [[] if k in bare else disc(*b[1:]) for k, b in enumerate(s["boxes"])]} for s in rows]


def published(data: Path) -> dict:
    """A file as Roboflow's: this network's tensors, 1.5x the query rows and 91 class rows, in the data folder."""
    net = rdef.build_model(rdef.trained_arch("seg-large", 96, NAMES)).model.model
    state = {}
    for k, v in net.state_dict().items():
        if k == "_kp_active_mask":
            continue
        rows = v.shape[0] * 3 // 2 if k in CUT else 91 if is_class_layer(k) else None
        state[k] = torch.full((rows, *v.shape[1:]), 0.25) if rows else v
    f = data / "weights" / "published" / "made_up.pth"
    f.parent.mkdir(parents=True)
    torch.save({"model": state}, f)
    starting.PUBLISHED["made-up"] = {**starting.PUBLISHED["rfdetr-seg-large-coco"], "file": f.name,
                                     "sha256": hashlib.sha256(f.read_bytes()).hexdigest()}
    return starting.record({"kind": "published", "name": "made-up"})


def boxes_run(tmp: Path) -> dict:
    """D259: every size's trainer takes its own input size, and a detector trains, validates and predicts."""
    from app.evaluate.rfdetr import GpuPredictor
    from app.train import rfdetr_det
    data = {"train": frames(tmp, 2, "box_train"), "valid": frames(tmp, 1, "box_valid")}
    loaders.detector_samples = lambda folder, version, split, ids=None, outlines=False: {"samples": data[split]}
    loaders.verify_image = lambda s: None
    job = {"limits": {"threads": 4, "device": "cpu"}}

    def recipe(size, px):
        return {"arch": rdef.train_arch(size, px, NAMES),
                "train": {"trainer": "rfdetr-" + size[:3], "dataset": {"version": 1, "hash": "x"}, "class_ids": [1, 3], "tile": px,
                          "epochs": 1, "augment": "standard", "seed": 4, "val_every": 1, "batch": 2, "start": {"kind": "scratch"}}}
    out = {"takes": [(Trainer if s.startswith("seg") else rfdetr_det.Trainer)(tmp, recipe(s, v[1]), job).canvas
                     for s, v in rdef.TRAINED.items()]}
    r = recipe("det-small", 96)
    mdir = models.create(tmp / "projects" / "b", modeldefs.arch_key(r["arch"]), r)
    t = rfdetr_det.Trainer(mdir, r, job)
    t.load()
    out["row"] = t.run_epoch(0, 0, lambda: False)["metrics"]
    worker.write_metrics(mdir, [{"epoch": 0, **out["row"]}])
    t.save(1, 0)
    t.unload()
    out["predicted"] = list(GpuPredictor(mdir, r, job).predict(np.zeros((1, 96, 96, 3), np.uint8))[0].shape[1:])
    return out


def run(tmp: Path) -> dict:
    data = {"train": outlined(frames(tmp, 5, "train"), bare=(1,)), "valid": outlined(frames(tmp, 2, "valid"))}
    small = data["valid"][0]                                  # the same picture from a camera with twice the pixels (D266)
    Image.open(small["image"]).resize((640, 480), Image.NEAREST).save(tmp / "large.png")
    data["valid"].append({**small, "file": "large.png", "image": str(tmp / "large.png"), "width": 640, "height": 480,
                          "boxes": [[c, *(2 * v for v in b)] for c, *b in small["boxes"]], "ignore": [[2 * v for v in b] for b in small["ignore"]],
                          "polygons": [[[2 * v for v in p] for p in ps] for ps in small["polygons"]]})
    data["train"].append({**data["train"][-1], "file": "partly.png", "checked": [1]})       # left out (D94a)
    loaders.detector_samples = lambda folder, version, split, ids=None, outlines=False: {"samples": data[split]}
    loaders.verify_image = lambda s: None
    recipe = {"arch": rdef.train_arch("seg-large", 96, NAMES),
              "train": {"trainer": "rfdetr-seg", "dataset": {"version": 1, "hash": "x"}, "class_ids": [1, 3], "tile": 96,
                        "epochs": 2, "augment": "standard", "seed": 4, "val_every": 1, "batch": 2,
                        "start": published(tmp)}}
    mdir = models.create(tmp / "projects" / "p", modeldefs.arch_key(recipe["arch"]), recipe)
    job = {"limits": {"threads": 4, "device": "cpu"}}
    t = Trainer(mdir, recipe, job)
    out = {"load": list(t.load()), "steps": t.steps, "at_once": t.describe()["pictures_at_once"], "start": t.describe()["start_loaded"],
           "left_out": t.describe()["frames_left_out_partly_checked"],
           "query": float(t.model.query_feat.weight.detach().mean())}
    out["seen"] = [list(t._val_frame(i)["image"].shape[:2]) for i in (0, 2)]
    out["scale"] = t.describe()["eval_scale"]
    grads = t._backbone_gradients("cpu"), t._backbone_gradients("cpu")       # the GPU check, this device against itself
    out["same_device"] = [len(grads[0]), max(float((a - b).abs().max()) for a, b in zip(*grads))]
    with __import__("concurrent.futures").futures.ThreadPoolExecutor(2) as pool:
        _, _, made = t._batch([0, 1, 2, 3], pool, 0, t.train, True)
    targets = t._targets(made)
    out["targets"] = {"objects": sum(len(x["labels"]) for x in targets), "outlined": sum(int(x["outlined"].sum()) for x in targets),
                      "grid": list(targets[0]["masks"].shape[1:]), "empty": sum(int((~x["masks"].flatten(1).any(1)).sum()) for x in targets)}
    seen = []
    only_outlined(lambda o, tg, idx, n: seen.append([[int(v) for v in j] for _, j in idx]))(
        None, [{"outlined": torch.tensor([True, False, True])}], [(torch.tensor([5, 6, 7]), torch.tensor([2, 1, 0]))], 1)
    out["matched_kept"] = seen[0]
    rows = []
    res = t.run_epoch(0, 0, lambda: False)
    rows.append({"epoch": 0, **res["metrics"]})
    worker.write_metrics(mdir, rows)
    t.save(1, 0)
    calls = iter([False, True])                     # pause after epoch 1's first step
    res = t.run_epoch(1, 0, lambda: next(calls, True))
    out["paused"] = res
    t.save(1, res["step"])
    t.unload()
    t = Trainer(mdir, recipe, job)
    out["resumed_at"] = list(t.load())
    out["resumed_start"] = t.start_used
    res = t.run_epoch(*out["resumed_at"], lambda: False)
    rows.append({"epoch": 1, **res["metrics"]})
    worker.write_metrics(mdir, rows)
    t.save(2, 0)
    t.unload()
    out["rows"], out["files"] = rows, sorted(p.name for p in (mdir / "checkpoints").iterdir())
    out["network_attempts"] = len(t.network_attempts)
    from app.evaluate.rfdetr_seg import Predictor, cut_out
    det, masks = Predictor(mdir, recipe, job).predict(np.zeros((1, 96, 96, 3), np.uint8))[0]
    out["predicted"] = [len(det), len(masks), list(det.shape[1:])]
    m = np.zeros((9, 9), bool)
    m[2:5, 3:8] = True
    out["cut_out"] = [cut_out(m)[:2], list(cut_out(m)[2].shape), list(cut_out(m & False)[2].shape)]
    # an earlier RF-DETR-Seg Large as the start: same classes, every tensor
    again = {**recipe, "train": {**recipe["train"], "start": {"kind": "pretrained", "model": mdir.name}}}
    t = Trainer(models.create(tmp / "projects" / "p", modeldefs.arch_key(recipe["arch"]), again), again, job)
    t.load()
    out["pretrained"] = t.start_used
    # D268: its classes in another order, and one it never learned
    theirs = {k: v for k, v in t.model.state_dict().items() if is_class_layer(k)}
    more = {**again, "arch": rdef.train_arch("seg-large", 96, ["sea star", "anemone", "purple urchin"]),
            "train": {**again["train"], "class_ids": [3, 4, 1]}}
    for rows in data.values():
        rows[:] = [{**r, "checked": [*r["checked"], 4]} for r in rows]
    t = Trainer(models.create(tmp / "projects" / "p", modeldefs.arch_key(more["arch"]), more), more, job)
    t.load()
    mine = t.model.state_dict()
    out["by_name"] = [len(theirs), all(torch.equal(mine[k][i], theirs[k][j]) for k in theirs for i, j in ((0, 1), (2, 0), (3, 2)))]
    out["new_class"] = any(torch.equal(mine[k][1], row) for k in theirs if k.endswith("weight") for row in theirs[k])
    return out


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="rfdetr_seg_in_env_") as d:     # its checkpoints are over 1 GB
        got = run(Path(d))
        got["boxes"] = boxes_run(Path(d))
    json.dump(got, sys.stdout, default=float)
    print()
