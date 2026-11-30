"""Run by tests/test_rfdetr_trainer.py on RF-DETR's tool-environment python (it needs `transformers`): the RF-DETR
trainer on the YOLOX trainer tests' synthetic frames (50 px boxes on 320 x 240), 96 px canvases, 2 epochs, with a
pause mid-epoch 1 and a resume. Prints one JSON line: the metrics rows and what the checks saw."""

import json
import sys
import tempfile
from pathlib import Path

from app import modeldefs
from app.datasets import loaders
from app.modeldefs import rfdetr as rdef
from app.train import models, worker
from app.train.rfdetr import Trainer
from tests.test_yolox_trainer import frames


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="rfdetr_in_env_") as d:     # its checkpoints are ~600 MB
        run(Path(d))


def run(tmp: Path) -> None:
    data = {s: frames(tmp, n, s) for s, n in (("train", 8), ("valid", 4))}
    loaders.detector_samples = lambda folder, version, split, ids=None: {"samples": data[split], "left_out": []}
    loaders.verify_image = lambda s: None
    recipe = {"arch": rdef.arch(96, ["purple urchin", "sea star"]),
              "train": {"trainer": "rfdetr", "dataset": {"version": 1, "hash": "x"}, "class_ids": [1, 3], "tile": 96,
                        "epochs": 2, "augment": "standard", "seed": 4, "val_every": 1}}
    mdir = models.create(tmp / "p", modeldefs.arch_key(recipe["arch"]), recipe)
    job = {"limits": {"threads": 2}}
    t = Trainer(mdir, recipe, job)
    out = {"load": list(t.load()), "steps": t.steps, "describe": {k: t.describe()[k] for k in ("device", "libraries")}}
    with __import__("concurrent.futures").futures.ThreadPoolExecutor(2) as pool:
        imgs, _, made = t._batch([0, 1], pool, 0, t.train, True)
    out["boxes_in_batch"] = sum(len(m[1]) for m in made)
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
    t2 = Trainer(mdir, recipe, job)
    out["resumed_at"] = list(t2.load())
    res = t2.run_epoch(*out["resumed_at"], lambda: False)
    rows.append({"epoch": 1, **res["metrics"]})
    worker.write_metrics(mdir, rows)
    t2.save(2, 0)
    out["rows"] = rows
    out["network_attempts"] = t2.describe()["network_attempts"]
    import os
    import socket
    out["offline"] = [os.environ["HF_HUB_OFFLINE"], os.environ["TRANSFORMERS_OFFLINE"]]
    try:                                            # the guard itself: a lookup fails without leaving the laptop
        socket.getaddrinfo("localhost", 80)
        out["probe"] = "not refused"
    except OSError as e:
        out["probe"] = str(e)
    out["files"] = sorted(p.name for p in (mdir / "checkpoints").iterdir())
    json.dump(out, sys.stdout)
    print()


if __name__ == "__main__":
    main()
