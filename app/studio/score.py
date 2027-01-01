"""UI review 2 (Nick, 2026-12-08): every trained model gets its scores without anyone pressing Evaluate. The Models
and Deploy pages call `queue` as they load: it submits one `evaluate` job (D90, the model's own test split) for the
newest trained model with no score yet, when no evaluation of the project is waiting or running and that model's last
evaluation did not fail. `scoring` says which models have one waiting or running, for the page's "Scoring" label."""

from __future__ import annotations

import threading
from pathlib import Path

from app.evaluate import golden
from app.evaluate import run as eval_runs
from app.jobctl import JobError
from app.train import models

BUSY = ("scheduled", "queued", "running", "pausing", "paused", "interrupted")
GAVE_UP = ("failed", "error", "cancelled")


def why(job: dict) -> str:
    """Why a job ended without a result, as its record says it."""
    return job.get("message") or job.get("stop_reason") or job["state"]


def _evals(jc, folder: Path) -> list[dict]:
    return [j for j in jc.list() if j["kind"] == "evaluate" and j.get("project") == str(folder)]


def scoring(jc, folder: Path) -> set[str]:
    return {j["params"].get("model_id") for j in _evals(jc, folder) if j["state"] in BUSY}


def queue(cfg, jc, folder: Path, rows: list[dict]) -> str:
    """Submit one evaluation if one is due; returns the model id queued, or ""."""
    jobs = _evals(jc, folder)
    if any(j["state"] in BUSY for j in jobs):
        return ""
    last = {}
    for j in reversed(jobs):                       # jc.list() is newest first: the newest per model wins
        last[j["params"].get("model_id")] = j["state"]
    for r in rows:                                 # newest first
        if r["status"] != "Trained" or not (r.get("deployable") or r.get("computer")) or r.get("scores"):
            continue
        if last.get(r["id"]) in GAVE_UP or last.get(r["id"]) == "done":
            continue                               # failed: the Advanced page says why; done: scores of old weights
        try:
            p = eval_runs.params(folder, r["id"], outside_dir=cfg.outside_data_dir)
            p["tools_dir"] = str(cfg.tools_dir)
            eval_runs.prepare(p)
            jc.submit("evaluate", p, project=str(folder))
        except (JobError, ValueError):
            continue
        return r["id"]
    return ""


def notes(jc, folder: Path, rows: list[dict]) -> dict[str, str]:
    """model id -> why it has no score yet (QE on PR 290: a bare "—" said nothing), for the "—" cell's tooltip."""
    last = {}
    for j in reversed(_evals(jc, folder)):
        last[j["params"].get("model_id")] = j
    out = {}
    for r in rows:
        if r.get("scores"):
            continue
        j = last.get(r["id"])
        if r["status"] != "Trained":
            out[r["id"]] = "Scored when training finishes."
        elif not (r.get("deployable") or r.get("computer")):
            out[r["id"]] = "Not scored here: score it on Advanced › Models."
        elif j and j["state"] in GAVE_UP:
            out[r["id"]] = (f"Scoring {j['state']}" + (f": {why(j)}" if why(j) != j["state"] else "") +
                            ". It is not tried again by itself: run Evaluate on Advanced › Models.")
        elif j and j["state"] == "done":
            out[r["id"]] = "Its last score was of older weights or another test set: run Evaluate on Advanced › Models."
        else:
            out[r["id"]] = "Waiting its turn: models are scored one at a time, newest first."
    return out


def after_train(cfg, jc, job: dict | None) -> str:
    """QE on PR 290 (03b4520): when a training run ends done, queue its project's due score at once instead of
    waiting for the Models or Deploy page to open (a scored model is a start for the next run). Returns the model id
    queued, or ""."""
    if not job or job.get("kind") != "train" or not job.get("project"):
        return ""
    from app.studio import models as studio_models
    folder = Path(job["project"])
    return queue(cfg, jc, folder, studio_models.rows(folder, cfg.data_dir))


def unscored(cfg, jc, folder: Path, rows: list[dict]) -> dict:
    """D218, for Compare: {"note": why the golden set cannot be used, or "", "unscored": [{"id", "name", "scoring",
    "can", "why"}]}, the trained models with no golden score (the set's disk was away when they were evaluated). Reads only:
    opening the page never starts a job. Only a queued or running job counts as scoring."""
    try:
        gold = golden.settings(cfg.data_dir)
    except golden.GoldenError as e:
        return {"note": str(e), "unscored": []}
    if gold is None:
        return {"note": "", "unscored": []}
    last: dict = {}
    for j in jc.list():                            # newest first: the newest job per model wins
        if j["kind"] in ("golden", "evaluate") and j.get("project") == str(folder):
            last.setdefault(j["params"].get("model_id"), j)
    out = []
    for r in rows:
        try:
            if r["status"] != "Trained":
                continue
            mdir = models.root(folder) / r["id"]
            other = golden.other_name(models.read_recipe(mdir), gold)
            if other:
                out.append({"id": r["id"], "name": r["name"], "scoring": False, "can": False,
                            "why": f"not scored: its class is \"{other}\", the golden set's is \"{gold['class']}\""})
            if other or not golden.due(mdir, gold):
                continue
        except (models.ModelError, KeyError):
            continue                               # a model that cannot be read says so on Models
        j = last.get(r["id"]) or {}
        out.append({"id": r["id"], "name": r["name"], "scoring": j.get("state") in ("queued", "running"), "can": True,
                    "why": why(j) if j.get("kind") == "golden" and j["state"] in GAVE_UP else ""})
    return {"note": "", "unscored": out}


_one_at_a_time = threading.Lock()


def score_golden(cfg, jc, folder: Path, rows: list[dict], model_id: str) -> bool:
    """Compare's Score button: queue one `golden` job; a second press while it waits or runs queues nothing."""
    with _one_at_a_time:
        if not any(u["id"] == model_id and u["can"] and not u["scoring"] for u in unscored(cfg, jc, folder, rows)["unscored"]):
            return False
        jc.submit("golden", {"data_dir": str(cfg.data_dir), "folder": str(folder), "model_id": model_id}, project=str(folder))
        return True
