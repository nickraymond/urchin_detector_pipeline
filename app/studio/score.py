"""UI review 2 (Nick, 2026-12-08): every trained model gets its scores without anyone pressing Evaluate. The Models
and Deploy pages call `queue` as they load: it submits one `evaluate` job (D90, the model's own test split) for the
newest trained model with no score yet, when no evaluation of the project is waiting or running and that model's last
evaluation did not fail. `scoring` says which models have one waiting or running, for the page's "Scoring" label."""

from __future__ import annotations

from pathlib import Path

from app.evaluate import golden
from app.evaluate import run as eval_runs
from app.jobctl import JobError
from app.train import models

BUSY = ("scheduled", "queued", "running", "pausing", "paused", "interrupted")
GAVE_UP = ("failed", "error", "cancelled")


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
        if r["status"] != "Trained" or not r.get("deployable") or r.get("scores"):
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
        elif not r.get("deployable"):
            out[r["id"]] = "Not scored here: score it on Advanced › Models."
        elif j and j["state"] in GAVE_UP:
            out[r["id"]] = (f"Scoring {j['state']}" + (f": {j.get('error')}" if j.get("error") else "") +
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


def queue_golden(cfg, jc, folder: Path, rows: list[dict], again: bool = False) -> dict:
    """D218: Compare calls this as it opens. A trained model without a golden score (the set's disk was away when it was
    evaluated) gets a `golden` job, one at a time. Returns {"note", "again"}: a line for the page, and whether to offer
    Score again. A failed job is tried again only with `again`."""
    try:
        gold = golden.settings(cfg.data_dir)
    except golden.GoldenError as e:
        return {"note": str(e), "again": False}
    if gold is None:
        return {"note": "", "again": False}
    jobs = [j for j in jc.list() if j["kind"] in ("golden", "evaluate") and j.get("project") == str(folder)]
    names = {r["id"]: r["name"] for r in rows}
    busy = next((j for j in jobs if j["state"] in BUSY), None)
    if busy:
        return {"note": f"Scoring {names.get(busy['params'].get('model_id'), 'a model')}", "again": False}
    last, failed = {}, None
    for j in reversed(jobs):                       # newest first in jobs: the newest per model wins
        if j["kind"] == "golden":
            last[j["params"].get("model_id")] = j
    for r in rows:
        try:
            if r["status"] != "Trained" or not golden.due(models.root(folder) / r["id"], gold):
                continue
        except (models.ModelError, KeyError):
            continue                               # a model that cannot be read says so on Models
        j = last.get(r["id"])
        if j and j["state"] in GAVE_UP and not again:
            failed = failed or (r, j)
            continue
        jc.submit("golden", {"data_dir": str(cfg.data_dir), "folder": str(folder), "model_id": r["id"]}, project=str(folder))
        return {"note": f"Scoring {r['name']}", "again": False}
    if failed:
        r, j = failed
        return {"note": f"{r['name']} was not scored: {j.get('error') or j['state']}", "again": True}
    return {"note": "", "again": False}
