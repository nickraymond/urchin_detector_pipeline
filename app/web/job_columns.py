"""UI review 1 (Nick, 2026-12-08): the Jobs table shows a job's standard facts as columns, not one free-text line:
what it ran on (item), its result, the images it used, and where its files are, with paths shortened (the full path
stays in a tooltip). Read from the job's message and params; a message this does not recognise stays the result."""

from __future__ import annotations

import re
from pathlib import Path

RESULTS_IN = re.compile(r";?\s*(?:results|model) in (\S+)\s*$")
KEYED = re.compile(r"^(\S*/\S+): (.+)$")


_NAMES: dict[str, tuple[float, dict]] = {}


def model_name(path: str) -> str:
    """UI review 2: the model's page name ("Detection 1") for a path inside projects/<p>/models/<id>/, else its short
    id ("m2"). Names are read once per project until its models folder holds others."""
    parts = Path(str(path)).parts
    for i, p in enumerate(parts[:-1]):
        if p == "models" and i > 0:
            mid, folder = parts[i + 1], Path(*parts[:i])
            try:
                stamp = sorted(p.name for p in (folder / "models").iterdir())      # an exFAT folder's own time may stay
                if _NAMES.get(str(folder), (None,))[0] != stamp:
                    from app.studio import models as studio_models
                    _NAMES[str(folder)] = (stamp, studio_models.names(folder))
                return _NAMES[str(folder)][1].get(mid) or mid.split("-")[0]
            except Exception:              # a moved or unreadable folder: the short id still says which model
                return mid.split("-")[0]
    return ""


def short_item(path: str) -> str:
    """A model file's path in a few words: "Detection 1 · n6" for projects/p/models/m2-…/fit/…/targets/n6/model_int8."""
    parts = Path(path).parts
    model = model_name(path)
    target = next((parts[i + 1] for i, p in enumerate(parts[:-1]) if p == "targets"), "")
    return " · ".join(x for x in (model, target) if x) or Path(path).name


def short_path(path: str) -> str:
    """The last two parts of a path: "20261207-194838-card15/score.json"."""
    return "/".join(Path(path).parts[-2:])


def _images(text: str) -> tuple[str, str]:
    """("scored 10 of 10 model × image runs", "reefcheck_r1 v1 test split") from "… (label (note))"."""
    i = text.find(" (")
    if i < 0 or not text.endswith(")"):
        return text, ""
    inner = text[i + 2:-1]
    return text[:i], re.sub(r"\s*\([^()]*\)\s*$", "", inner)


def columns(job: dict) -> dict:
    params = job.get("params") or {}
    msg = job.get("line") or job.get("message") or ""
    out = {"item": "", "result": msg, "images": "", "files": "", "files_full": ""}
    found = RESULTS_IN.search(msg)
    if found:
        out["files_full"], out["files"] = found.group(1), short_path(found.group(1))
        msg = msg[:found.start()].rstrip(" ;")
    keyed = [KEYED.match(p) for p in msg.split("; ")] if msg else []
    if keyed and all(keyed):                       # "path: result; path: result" (a bench run)
        out["item"] = ", ".join(short_item(m.group(1)) for m in keyed)
        msg = "; ".join(m.group(2) for m in keyed)
    out["result"], out["images"] = _images(msg)
    if not out["item"] and params.get("model_dir"):
        out["item"] = model_name(params["model_dir"]) or Path(params["model_dir"]).name.split("-")[0]
    if not out["files"] and params.get("model_dir"):
        out["files_full"], out["files"] = params["model_dir"], short_path(params["model_dir"])
    if not out["item"] and params.get("model_id") and job.get("project"):        # an evaluate job: the model's name
        out["item"] = model_name(str(Path(job["project"]) / "models" / params["model_id"]))
    if not out["item"] and params.get("camera") and params.get("folder"):           # a convert job: model · device
        item = short_item(params["folder"])
        out["item"] = item if item.endswith(params["camera"]) else f"{item} · {params['camera']}"
        out["files_full"], out["files"] = params["folder"], out["files"] or short_path(params["folder"])
    if not out["item"] and params.get("run_id"):
        out["item"] = str(params["run_id"]).split("-")[-1]          # "card15"
    if not out["files"] and params.get("run_id"):
        out["files"] = out["files_full"] = params["run_id"]
    return out


def when(stamp: str | None) -> str:
    """"12-07 21:30" from an ISO time: one short line, no wrap."""
    s = (stamp or "").replace("T", " ")
    return s[5:16] if len(s) >= 16 else s
