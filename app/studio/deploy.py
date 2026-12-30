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


def _key_of(name: str) -> str:
    """A bench model name as a speed key: a station install names its file by path (".../fit/<arch key>/targets/..."),
    the timing cards by arch key; both become the same key (UI review 2: the install's timing reached no page)."""
    parts = Path(name).parts
    if "fit" in parts and parts.index("fit") + 1 < len(parts):
        name = parts[parts.index("fit") + 1]
    return combined.speed_key(name)


def speeds(folder: Path, model_id: str, bench_dirs) -> dict[str, float | None]:
    """device -> ms per tile measured on the bench: this model's own install run on the device if there is one, else
    the median of comparable runs of the same model type and size at 256 px (any class count), else None."""
    try:
        key = combined.speed_key(modeldefs.arch_key(arch(folder, model_id)))
    except (JobError, models.ModelError, modeldefs.ModelDefError):
        return dict.fromkeys(DEVICES)
    runs = combined.bench_runs_in(list(bench_dirs or []))
    own = {}
    for r in runs:                       # oldest first: the newest own run wins
        for name, ms in r["medians"].items():
            if f"/models/{model_id}/" in f"/{name}" and not r["diagnostic"]:
                own[r["board"]] = ms
    norm = [{**r, "medians": {_key_of(n): ms for n, ms in r["medians"].items()}} for r in runs]
    got = combined.ms_per_tile(norm, key)
    return {d: own.get(d) or (got.get(d) or {}).get("ms") for d in DEVICES}


def _built(folder, device: str, fit: dict | None) -> bool:
    """A build that can be used: its result says so and its file is there (QC on PR 372)."""
    return bool(fit and fit.get("converts") and not convert.build_again(fit)
                and (not fit.get("file") or (convert.fit_path(folder, device).parent / fit["file"]).is_file()))


def submit(jc, cfg, folder: Path, model_id: str, devices: list[str]) -> list[str]:
    """Queue one convert job per ticked device that is not built and has none waiting; returns the devices queued.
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
        fit = convert.read_fit(p["folder"], d)
        if (p["folder"], d) in waiting or _built(p["folder"], d, fit):
            continue
        if fit or convert.int8_failed_path(p["folder"]).is_file():
            p["again"] = True                            # a failed build is tried again when the user presses Build
        jc.submit("convert", p, project=str(folder))     # UI review 1: the Jobs table names its project
        queued.append(d)
    return queued


def _why(fit: dict) -> str:
    """A failed fit.json in one line: its stage and the last line of its error."""
    lines = str(fit.get("error") or "").strip().splitlines()
    return f"{fit.get('stage') or 'compile'}: {lines[-1][:200] if lines else 'did not compile'}"


def building(jc, folder: Path, model_id: str, devices: list[str]) -> list[dict]:
    """One row per device: step (Queued / Quantize / Compile / Built / Build again / Failed), steps done of 2, and why it
    failed."""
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
        state = job.get("state")
        live = state in BUSY and (not fit or (job.get("params") or {}).get("again"))   # a retry outranks the old result
        if _built(fdir, d, fit):
            step, done, css, why = "Built", 2, "done", ""
        elif live and state in ("running", "pausing"):
            step, done, css, why = (STEPS[1] if int8 else STEPS[0]), int(int8), "runn", ""
        elif live:
            step, done, css, why = "Queued", int(int8), "", ""
        elif state in ("error", "failed"):            # the newest build never got to a result, such as Docker being off
            step, done, css, why = "Failed", int(int8), "", str(job.get("message") or job.get("stop_reason") or state)[:300]
        elif fit and not fit.get("converts"):
            step, done, css, why = "Failed", 1, "", _why(fit)
        elif fit:                                    # built before the accuracy fix, or its file is gone
            step, done, css, why = "Build again", 1, "", ""
        elif convert.int8_failed_path(fdir).is_file():
            step, done, css, why = "Failed", 0, "", "quantize failed"
        else:
            step, done, css, why = ("Stopped" if state == "cancelled" else "Not started"), int(int8), "", ""
        out.append({"device": d, "name": DEVICES[d], "step": step, "done": done, "of": len(STEPS), "css": css,
                    "why": why, "job": job.get("id"), "active": state in BUSY and step not in ("Built", "Failed")})
    return out


# UI review 2 (Nick, 2026-12-08): Deploy is one page per device type. Each model row shows its score, its speed and
# its file size on that device, and its build (with Pause, Cancel and time left) and install, in place.
# D219: file bytes per (family, size) and device, measured from our own 256 px builds (2026-11-27 to 2026-12-29): the size
# hardly changes with classes or input (under 5 %), so Deploy knows before a build that a model is too big for a camera
BUILT_BYTES = {("yolox", "nano"): {"n6": 1_203_736, "ae3": 1_022_048, "pi": 1_188_464},
               ("yolox", "tiny"): {"n6": 5_275_192, "ae3": 5_184_576, "pi": 5_297_616},
               ("yolox", "s"): {"n6": 9_208_480, "ae3": 9_075_664, "pi": 9_264_808},
               ("yoloxproto", "nano"): {"n6": 1_321_792, "ae3": 1_113_056, "pi": 1_309_232},
               ("yoloxproto", "tiny"): {"n6": 5_463_136, "ae3": 5_361_424, "pi": 5_479_728},
               ("yoloxproto", "s"): {"n6": 9_525_520, "ae3": 9_383_552, "pi": 9_579_560}}
NO_LIMIT = {"pi": "no model-area limit: the file sits on the SD card"}


def fit_on(folder: Path, model_id: str, device: str) -> dict | None:
    try:
        return convert.read_fit(trained.fit_folder(models.root(folder) / model_id, arch(folder, model_id)), device)
    except (JobError, models.ModelError, OSError, ValueError):
        return None


def sizes(folder: Path, model_ids: list[str], device: str) -> dict[str, dict]:
    """model id -> {"bytes", "estimated"}: the device file's size from its build, or, before a build, the size of a
    built model of the same architecture on this device (the file's size depends on the architecture, not the
    weights) or of the same family and size (BUILT_BYTES), marked estimated; None when neither exists. Also "_limit": the device's model area and its source."""
    built, by_arch, limit = {}, {}, {"bytes": None, "source": NO_LIMIT.get(device, "")}
    if device in ("n6", "ae3"):     # UI review PR 330: the model area is known before any build (the boards' own config)
        from app.fit import ae3 as fit_ae3, n6 as fit_n6
        f = fit_n6 if device == "n6" else fit_ae3
        limit = {"bytes": f.MODEL_AREA_BYTES, "source": f.LIMIT_SOURCE}
    for mid in models.list_ids(folder):
        fit = fit_on(folder, mid, device)
        if fit and fit.get("converts") and fit.get("file_bytes"):
            built[mid] = fit["file_bytes"]
            by_arch.setdefault(fit.get("arch_key"), fit["file_bytes"])
            if fit.get("limit_bytes"):
                limit = {"bytes": fit["limit_bytes"], "source": fit.get("limit_source", "")}
    out: dict[str, dict] = {"_limit": limit}
    for mid in model_ids:
        if mid in built:
            out[mid] = {"bytes": built[mid], "estimated": False}
            continue
        try:
            a = arch(folder, mid)
            guess = by_arch.get(modeldefs.arch_key(a)) or BUILT_BYTES.get((a["family"], a["size"]), {}).get(device)
        except (JobError, models.ModelError, modeldefs.ModelDefError):
            guess = None
        out[mid] = {"bytes": guess, "estimated": True} if guess else {"bytes": None}
    return out


def typical_seconds(jc, device: str) -> float | None:
    """The median time of this app's finished builds for the device (started to ended), else None."""
    from datetime import datetime
    secs = []
    for j in jc.list():
        if j["kind"] == "convert" and j["state"] == "done" and (j.get("params") or {}).get("camera") == device:
            try:
                secs.append((datetime.fromisoformat(j["ended"]) - datetime.fromisoformat(j["started"])).total_seconds())
            except (TypeError, ValueError, KeyError):
                continue
    secs.sort()
    return secs[len(secs) // 2] if secs else None


def time_left(job: dict, typical: float | None) -> float | None:
    """Seconds left for a running build: the job's own estimate, else the typical build less the time it has run."""
    from datetime import datetime
    if job.get("eta_s"):
        return float(job["eta_s"])
    if typical is None or not job.get("started"):
        return None
    try:
        ran = (datetime.now() - datetime.fromisoformat(job["started"])).total_seconds()
    except ValueError:
        return None
    return max(typical - ran, 0.0)


def default_device(jc, folder: Path) -> str:
    """The device of this project's newest build, else the N6."""
    for j in jc.list():
        if j["kind"] == "convert" and j.get("project") == str(folder) and (j.get("params") or {}).get("camera") in DEVICES:
            return j["params"]["camera"]
    return "n6"
