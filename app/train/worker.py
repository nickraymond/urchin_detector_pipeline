"""Training as a job (S8 bite 4a; D32, D33): `python -m app.train.worker <job.json>`, the
"train" kind. One item per epoch. Nothing here imports torch: the trainer named in the job
file does the learning; this file owns the loop, the files and the pause rules.

A trainer is a class (see TRAINERS in app/train/job.py) with:

    __init__(model_dir, recipe, job)
    describe() -> dict                 library versions, device: recorded with the run
    load() -> (epoch, step)            restore checkpoints/last.* if there is one; where to go on
    run_epoch(epoch, start_step, stop) -> {"done": True, "metrics": {...}} when the epoch
                                       finished, or {"done": False, "step": s} when stop()
                                       became true: it finishes the step in progress first
    save(epoch, step)                  write checkpoints/last.* so that load() returns this
                                       position (under a temporary name, then renamed)
    unload()                           free the model
    estimate(steps) -> {"seconds_per_step", "validation_seconds"}   time a few steps after one
                                       warm-up step and one validation pass; nothing is saved

Rules (TRACKER S8 bite 4a):
- a checkpoint and a metrics line per epoch. The checkpoint is the truth about where the run
  is; on every start train.jsonl is cut back to the epochs before the checkpoint's, so a
  crash between the two writes repeats that epoch's line instead of doubling or losing it;
- Pause finishes the step, saves (also mid-epoch) and unloads; Resume starts a new worker,
  which continues from the last checkpoint: no step is repeated or skipped;
- with "patience" in the recipe (D255) the run ends early when that many validations in a row brought no better score
  (recall + precision, as best.pt is picked). The recipe's epochs then say what was run, `stopped_early` what was asked;
- Cancel ends the worker at once (D34a); checkpoints and metrics stay.

Estimate (bite 5; the D35 pattern): a job with "estimate" set loads the trainer on the recipe in
`models/.estimate/` (not a model: no number, never listed), times ESTIMATE_STEPS steps and one
validation pass, and writes `estimate.json` there. It saves no checkpoint and no metrics line
(the trainer's validation pass may draw its `val_frames/` into `models/.estimate/`; nothing
serves them). An estimate has nothing to resume: Pause stops it without a result, and Resume
runs it again from the start.
"""

from __future__ import annotations

import importlib
import json
import platform
import subprocess
import time
from datetime import datetime
from pathlib import Path

from app.jobctl import worker as jw
from app.train import models, times
from app.train.job import ESTIMATE_STEPS

REPO = Path(__file__).resolve().parents[2]


def code_version() -> dict:
    """The repo's commit and whether files differ from it (a run on changed code says so)."""
    try:
        sha = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True,
                                      stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(["git", "-C", str(REPO), "status", "--porcelain"],
                                             text=True, stderr=subprocess.DEVNULL).strip())
        return {"commit": sha, "changed_files": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": "unknown", "changed_files": None}


def write_metrics(mdir: Path, rows: list[dict]) -> None:
    tmp = mdir / ".train.jsonl.tmp"
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    tmp.replace(mdir / "train.jsonl")


def stalled(rows: list[dict], patience: int) -> bool:
    """Did the last `patience` validations bring no better score than one before them?"""
    scores = [r["val_recall"] + r.get("val_precision", 0) for r in rows if "val_recall" in r]
    return bool(patience) and len(scores) > patience and max(scores[-patience:]) <= max(scores[:-patience])


def note_breakdown(mdir: Path, recipe: dict) -> None:
    """D256: what the run's dataset holds, kept with the model. The record never stops a run: a failure is logged."""
    d = recipe["train"].get("dataset") or {}
    if "breakdown" in d or recipe["train"].get("data") == "outside":
        return
    from app.datasets import breakdown
    try:
        d["breakdown"] = breakdown.of(mdir.parents[1], d["version"])
    except (OSError, ValueError, KeyError) as e:
        jw.emit("note", message=f"The dataset's breakdown was not recorded: {type(e).__name__}: {e}")


def make_trainer(job: dict, mdir: Path, recipe: dict):
    module, _, cls = job["trainer"].partition(":")
    return getattr(importlib.import_module(module), cls)(mdir, recipe, job)


def estimate(job: dict, mdir: Path, recipe: dict, ctl) -> None:
    epochs = int(recipe["train"]["epochs"])
    t0 = time.perf_counter()
    trainer = make_trainer(job, mdir, recipe)
    if not hasattr(trainer, "estimate"):
        raise RuntimeError(f"The trainer {job['trainer']} cannot estimate (no estimate()).")
    try:
        trainer.load()
        load_s = time.perf_counter() - t0
        d = trainer.describe()
        if d.get("warning"):
            jw.emit("warning", message=d["warning"])
        if d.get("note"):
            jw.emit("note", message=d["note"])
        timed = None if ctl.pause_requested() else trainer.estimate(ESTIMATE_STEPS)
    finally:
        trainer.unload()
    if timed is None or ctl.pause_requested():     # Pause: no result; Resume starts over
        jw.emit("paused")
        return
    steps = int(d.get("steps_per_epoch") or 1)
    val_every = max(1, int(recipe["train"].get("val_every") or 1))
    passes = sum(1 for e in range(epochs) if (e + 1) % val_every == 0 or e + 1 == epochs)   # D90: val_every
    val_s = timed.get("validation_seconds", 0.0)
    per_epoch = steps * timed["seconds_per_step"] + val_s * passes / epochs   # validation spread over the epochs
    out = {"at": datetime.now().isoformat(timespec="seconds"), "epochs": epochs,
           "steps_per_epoch": steps, "seconds_per_step": round(timed["seconds_per_step"], 3),
           "validation_seconds": round(val_s, 3), "validation_passes": passes,
           # the whole run: its epochs plus one start (model load and the device check)
           "seconds_per_epoch": round(per_epoch, 3),
           "total_seconds": round(per_epoch * epochs + load_s),
           "load_seconds": round(load_s, 2), "steps_timed": ESTIMATE_STEPS,
           "device": d.get("device"), "warning": d.get("warning") or "",
           "train_frames": d.get("train_frames"), "valid_frames": d.get("valid_frames"),
           "code": code_version(), "recipe": recipe}
    models.write_json(mdir / "estimate.json", out)
    jw.emit("item", i=1, n=1, name="estimate", seconds=round(time.perf_counter() - t0, 2))
    jw.emit("done", message=f"estimate: {out['seconds_per_epoch']} s per epoch, about "
                            f"{out['total_seconds']} s for {epochs} epochs")


def main() -> None:
    job = jw.load_job()
    mdir = Path(job["model_dir"])
    recipe = models.read_recipe(mdir)
    epochs = int(recipe["train"]["epochs"])
    ctl = jw.listen()
    if job.get("estimate"):
        return estimate(job, mdir, recipe, ctl)
    t0 = time.perf_counter()
    trainer = make_trainer(job, mdir, recipe)
    epoch, step = trainer.load()
    rows = [r for r in models.read_metrics(mdir) if r["epoch"] < epoch]
    write_metrics(mdir, rows)
    if hasattr(trainer, "eval_scale"):         # D90: fixed at the first start, the same on every resume
        recipe["train"].setdefault("eval_scale", trainer.eval_scale)
        recipe["train"].setdefault("eval_overlap", trainer.eval_overlap)
        recipe["train"].setdefault("eval_overlap_capped", getattr(trainer, "eval_overlap_capped", False))
    note_breakdown(mdir, recipe)
    recipe["train"].setdefault("recorded", []).append({
        "at": datetime.now().isoformat(timespec="seconds"), "from_epoch": epoch,
        "from_step": step, "code": code_version(), "python": platform.python_version(),
        "platform": platform.platform(), "limits": job.get("limits"), **trainer.describe()})
    models.write_json(mdir / "recipe.json", recipe)
    jw.emit("loaded", seconds=round(time.perf_counter() - t0, 2))
    if recipe["train"]["recorded"][-1].get("warning"):     # e.g. a trainer that fell back to the CPU
        jw.emit("warning", message=recipe["train"]["recorded"][-1]["warning"])
    if recipe["train"]["recorded"][-1].get("note"):        # log only: the GPU kept although its first test batch differed (D246)
        jw.emit("note", message=recipe["train"]["recorded"][-1]["note"])
    val_every = int(recipe["train"].get("val_every") or 1)
    before = times.newest(mdir.parents[1], recipe["train"].get("model_type"), but=mdir.name)

    def left(rows: list[dict], done: int) -> float | None:         # D268: epochs that validate take longer
        plain, val = times.of_epochs(rows, epochs, val_every)
        if val is None and plain and before and before[0]:         # not validated yet: as much longer as in the run before
            val = plain * before[1] / before[0]
        return times.total((plain, val), done, epochs, val_every)
    for done in range(1, epoch + 1):           # epochs an earlier worker finished
        jw.emit("item", i=done, n=epochs, name=f"epoch {done}", skipped=True, left_s=left(rows, done) if done == epoch else None)
    patience = int(recipe["train"].get("patience") or 0)
    try:
        while epoch < epochs and not stalled(rows, patience):
            if ctl.pause_requested():
                jw.emit("paused")
                return
            t = time.perf_counter()
            res = trainer.run_epoch(epoch, step, ctl.pause_requested)
            if not res["done"]:                # paused mid-epoch: the step in progress is done
                trainer.save(epoch, res["step"])
                jw.emit("paused")
                return
            rows.append({"epoch": epoch, "seconds": round(time.perf_counter() - t, 2),
                         **res["metrics"]})
            write_metrics(mdir, rows)          # the line first, then the checkpoint (see above)
            trainer.save(epoch + 1, 0)
            epoch, step = epoch + 1, 0
            shown = {k: v for k, v in res["metrics"].items() if isinstance(v, (int, float))}
            jw.emit("item", i=epoch, n=epochs, name=f"epoch {epoch}",
                    seconds=rows[-1]["seconds"], metrics=shown, left_s=left(rows, epoch))
            if jw.rest(ctl, job) and epoch < epochs:
                jw.emit("paused")
                return
    finally:
        trainer.unload()
    if epoch < epochs:
        recipe["train"].update(epochs=epoch, stopped_early={"asked": epochs, "patience": patience})
        models.write_json(mdir / "recipe.json", recipe)
        jw.emit("item", i=epoch, n=epoch, name=f"epoch {epoch}", skipped=True)      # the job's row: 30 / 30, not 30 / 100
        jw.emit("done", message=f"stopped after {epoch} of {epochs} epochs: no better score in {patience} checks; model in {mdir}")
        return
    jw.emit("done", message=f"trained {epochs} epochs; model in {mdir}")


if __name__ == "__main__":
    jw.run(main)
