"""Deploy (S12 bite 4, D136): one trained model -> the devices the user ticks. Each device is one convert job on the
laptop at 256 px (int8, then the device's compiler: app/fit/trained.py and app/fit/convert.py, unchanged). The page
shows each device's ms per tile from the bench's real runs of the same model type and size (app/evaluate/combined.py)."""

from __future__ import annotations

from pathlib import Path

from app import modeldefs
from app.evaluate import combined
from app.fit import convert, trained
from app.jobctl import JobError
from app.studio.models import DEVICES
from app.train import models

PX = 256                              # the size every device compiled and was timed at (MILESTONE_1)
STEPS = ("Quantize", "Compile")       # a convert job's two steps (int8, then the device's compiler)
BUSY = ("scheduled", "queued", "running", "pausing", "paused", "interrupted")


def arch(folder: Path, model_id: str) -> dict:
    return trained.arch_at(models.read_recipe(models.root(folder) / model_id), PX)


def speeds(folder: Path, model_id: str, bench_dirs) -> dict[str, float | None]:
    """device -> ms per tile measured on the bench for this model type at 256 px (any class count), else None."""
    try:
        key = combined.speed_key(modeldefs.arch_key(arch(folder, model_id)))
    except (JobError, models.ModelError, modeldefs.ModelDefError):
        return dict.fromkeys(DEVICES)
    got = combined.ms_per_tile(combined.bench_runs_in(list(bench_dirs or [])), key)
    return {d: (got.get(d) or {}).get("ms") for d in DEVICES}


def submit(jc, cfg, folder: Path, model_id: str, devices: list[str]) -> list[str]:
    """Queue one convert job per ticked device that has no result and none waiting; returns the devices queued.
    Raises JobError / ModelError with a message for the page before anything is queued."""
    devices = [d for d in DEVICES if d in devices]
    if not devices:
        raise JobError("Pick at least one device.")
    plans = [trained.params(folder, model_id, PX, d, cfg.tools_dir, cfg.outside_data_dir, fit=cfg.fit)
             for d in devices]
    waiting = {(j["params"].get("folder"), j["params"].get("camera")) for j in jc.list()
               if j["kind"] == "convert" and j["state"] in BUSY}
    queued = []
    for d, p in zip(devices, plans):
        if (p["folder"], d) in waiting or convert.read_fit(p["folder"], d):
            continue
        jc.submit("convert", p, project=str(folder))     # UI review 1: the Jobs table names its project
        queued.append(d)
    return queued


def _why(fit: dict) -> str:
    """A failed fit.json in one line: its stage and the last line of its error."""
    lines = str(fit.get("error") or "").strip().splitlines()
    return f"{fit.get('stage') or 'compile'}: {lines[-1][:200] if lines else 'did not compile'}"


def building(jc, folder: Path, model_id: str, devices: list[str]) -> list[dict]:
    """One row per device: step (Queued / Quantize / Compile / Built / Failed), steps done of 2, and why it failed."""
    a = arch(folder, model_id)
    fdir = trained.fit_folder(models.root(folder) / model_id, a)
    jobs = {}
    for j in reversed(jc.list()):                     # oldest first: the newest job per device wins
        if j["kind"] == "convert" and j["params"].get("folder") == str(fdir):
            jobs[j["params"].get("camera")] = j
    out = []
    for d in [d for d in DEVICES if d in devices]:
        fit, job = convert.read_fit(fdir, d), jobs.get(d) or {}
        int8 = convert.int8_path(fdir).is_file()
        if fit and fit.get("converts"):
            step, done, css, why = "Built", 2, "done", ""
        elif fit:
            step, done, css, why = "Failed", 1, "", _why(fit)
        elif job.get("state") == "failed" or convert.int8_failed_path(fdir).is_file():
            step, done, css, why = "Failed", int(int8), "", job.get("error") or job.get("message") or "quantize failed"
        elif job.get("state") == "cancelled":
            step, done, css, why = "Stopped", int(int8), "", ""
        elif job.get("state") in ("running", "pausing"):
            step, done, css, why = (STEPS[1] if int8 else STEPS[0]), int(int8), "runn", ""
        elif job:
            step, done, css, why = "Queued", int(int8), "", ""
        else:
            step, done, css, why = "Not started", int(int8), "", ""
        out.append({"device": d, "name": DEVICES[d], "step": step, "done": done, "of": len(STEPS), "css": css,
                    "why": why, "job": job.get("id"), "active": job.get("state") in BUSY and step not in ("Built", "Failed")})
    return out
