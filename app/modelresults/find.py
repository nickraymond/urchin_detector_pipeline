"""The "results" job (D264): `python -m app.modelresults.find <job.json>`. The model looks at its dataset's Validate stills as
the evaluation looks at the Test ones (D90: same scale rule, tiles and NMS), in the model's own tool environment. One line per
still in predictions.jsonl: {"file", "boxes": [[class id, x, y, w, h, score]] in the still's pixels, from LIMIT up, "masks":
[{"x", "y", "w", "h", "bits"}, in the resized picture, or null from a model without outlines], "size": [w, h] of that
picture}. A new start skips the stills that are there."""

from __future__ import annotations

import base64
import json
import time
from pathlib import Path

import numpy as np

from app.datasets import loaders
from app.evaluate import run as runs
from app.jobctl import Kind
from app.jobctl import worker as jw
from app.train import models, tiles

PREDICTOR: str | None = None    # tests: "module:Class", a stand-in for every model
LIMIT = runs.THRESHOLD      # the score a find needs, the same as for Models' precision and recall


def still_samples(folder: Path, train: dict, instance: bool) -> list[dict]:
    """The Validate stills fully checked for the run's classes, as the trainer validated on."""
    ids = list(train["class_ids"])
    got = loaders.detector_samples(folder, int(train["dataset"]["version"]), "valid", ids, outlines=instance)
    return loaders.run_frames(got["samples"], ids)[0]


def params(cfg, folder: Path, model_id: str, rdir: Path) -> dict:
    """The job's parameters; ValueError with the reason when the model can't be looked at."""
    recipe = models.read_recipe(models.root(folder) / model_id)
    train = recipe["train"]
    spec = PREDICTOR or runs.PREDICTORS.get(train.get("trainer"))
    if recipe.get("arch", {}).get("kind") not in ("detector", "instance") or train.get("data") == "outside" or not spec:
        raise ValueError("Results are for object detection and instance segmentation models of this project.")
    instance = recipe["arch"]["kind"] == "instance"
    n = len(still_samples(folder, train, instance))
    if not n:
        raise ValueError("No Validate still of this model's dataset is fully checked, so there is nothing to compare with.")
    return {"folder": str(folder), "model": model_id, "class_ids": list(train["class_ids"]), "results": str(rdir), "frames": n, "predictor": spec,
            "trainer": train.get("trainer"), "tools_dir": str(cfg.tools_dir), "instance": instance, **runs.scale_for(folder, train)}


def kind() -> Kind:
    return Kind("results", module="app.modelresults.find", prepare=runs.prepare, item="still",
                progress=lambda p: (len(set(runs.done_files(Path(p["results"])))), int(p["frames"])))


def packed(m: tuple) -> dict:
    x, y, a = m
    return {"x": int(x), "y": int(y), "w": int(a.shape[1]), "h": int(a.shape[0]),
            "bits": base64.b64encode(np.packbits(a.astype(bool))).decode()}


def unpacked(m: dict) -> np.ndarray:
    bits = np.unpackbits(np.frombuffer(base64.b64decode(m["bits"]), np.uint8), count=m["w"] * m["h"])
    return bits.reshape(m["h"], m["w"]).astype(bool)


def main() -> None:
    from app.evaluate import worker as evaluating
    job = jw.load_job()
    ctl = jw.listen()
    folder, out = Path(job["folder"]), Path(job["results"])
    mdir = models.root(folder) / job["model"]
    recipe = models.read_recipe(mdir)
    ids, canvas, scale = list(recipe["train"]["class_ids"]), int(recipe["train"]["tile"]), job["eval_scale"]
    frames = still_samples(folder, recipe["train"], job["instance"])
    out.mkdir(parents=True, exist_ok=True)
    runs.trim(out)
    done, predictor = set(runs.done_files(out)), None
    for i, s in enumerate(frames, 1):
        if s["file"] in done:
            continue
        if ctl.pause_requested():
            jw.emit("paused")
            return
        t, factor = time.perf_counter(), tiles.factor_of(scale, s, canvas)
        if predictor is None:
            predictor = evaluating.load_predictor(job["predictor"], mdir, recipe, job)
        if job["instance"]:
            from app.evaluate import instance
            boxes, _, _, more = instance.found(s, factor, canvas, int(job["eval_overlap"]), predictor, runs.NMS_IOU)
            size, masks = [more["image"].shape[1], more["image"].shape[0]], more["masks"]
        else:
            boxes, _ = evaluating.frame(s, factor, canvas, int(job["eval_overlap"]), predictor)
            size, masks = [s["width"], s["height"]], [None] * len(boxes)
        keep = [k for k, b in enumerate(boxes) if b[5] >= LIMIT]
        line = {"file": s["file"], "size": size, "boxes": [[ids[boxes[k][0]], *boxes[k][1:]] for k in keep],
                "masks": [packed(masks[k]) if masks[k] is not None else None for k in keep]}
        with (out / "predictions.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(line) + "\n")
        jw.emit("item", i=i, n=len(frames), name=s["file"], seconds=round(time.perf_counter() - t, 3))
        jw.rest(ctl, job)
    jw.emit("done", message=f"Results: {len(frames)} Validate stills looked at")


if __name__ == "__main__":
    jw.run(main)
