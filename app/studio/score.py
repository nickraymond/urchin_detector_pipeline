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
from app.studio import compare
from app.train import models

BUSY = ("scheduled", "queued", "running", "pausing", "paused", "interrupted")
GAVE_UP = ("failed", "error", "cancelled")
_one_at_a_time = threading.Lock()              # around "what is under way" and the submit that follows


def why(job: dict) -> str:
    """Why a job ended without a result, as its record says it."""
    return job.get("message") or job.get("stop_reason") or job["state"]


def _evals(jc, folder: Path) -> list[dict]:
    return [j for j in jc.list() if j["kind"] == "evaluate" and j.get("project") == str(folder)]


def _own(jobs: list[dict]) -> list[dict]:
    """Without Compare's on another run's test set (D269): they say nothing about the model's own score."""
    return [j for j in jobs if not j["params"].get("for_compare")]


def scoring(jc, folder: Path) -> set[str]:
    return {j["params"].get("model_id") for j in _own(_evals(jc, folder)) if j["state"] in BUSY}


def queue(cfg, jc, folder: Path, rows: list[dict]) -> str:
    """Submit one evaluation if one is due; returns the model id queued, or ""."""
    with _one_at_a_time:                           # an open page and the end of a job can ask at once (QC on PR 401)
        jobs = _own(_evals(jc, folder))                # Compare's never hold a model's own scoring back (QC on PR 398)
        if any(j["state"] in BUSY for j in jobs):
            return ""
        last = {}
        for j in reversed(jobs):                      # jc.list() is newest first: the newest per model wins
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
    for j in reversed(_own(_evals(jc, folder))):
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
    """QE on PR 290 (03b4520): when a training run ends, queue its project's due score at once instead of
    waiting for the Models or Deploy page to open (a scored model is a start for the next run). When an evaluation ends, the next
    one: of several trainings in a row each gets its score (D272). Returns the model id queued, or ""."""
    if not job or job.get("kind") not in ("train", "evaluate") or not job.get("project"):
        return ""
    from app.studio import models as studio_models
    folder = Path(job["project"])
    return queue(cfg, jc, folder, studio_models.rows(folder, cfg.data_dir))


def golden_set(cfg) -> tuple[dict | None, str]:
    """(the golden set's settings or None, why it cannot be used or "")."""
    try:
        return golden.settings(cfg.data_dir), ""
    except golden.GoldenError as e:
        return None, str(e)


def compare_jobs(jc, folder: Path) -> dict[tuple, dict]:
    """(model id, test set) -> the newest job that scores it there. An evaluation ends with the golden set (D218)."""
    out: dict[tuple, dict] = {}
    for j in jc.list():                            # newest first
        if j["kind"] not in ("golden", "evaluate") or j.get("project") != str(folder):
            continue
        mid = j["params"].get("model_id")
        if j["kind"] == "evaluate":
            out.setdefault((mid, compare.test_set(str(j["params"].get("key") or ""))), j)
        if j["kind"] == "golden" or j["state"] in ("queued", "running"):
            out.setdefault((mid, compare.GOLDEN), j)
    return out


def compare_page(cfg, jc, folder: Path, rows: list[dict], kind: str, key: str, score: str = "map50") -> dict:
    """Compare's page (D269). Reads only: opening it never starts a job. `rows`: the model list's, archived ones too."""
    gold, note = golden_set(cfg)
    return {**compare.page(folder, rows, kind, key, score, gold, compare_jobs(jc, folder)), "note": note}


def compare_kind(cfg, folder: Path, rows: list[dict]) -> str:
    """The type Compare opens on when none is picked: one with scored runs, else one with runs; detection first."""
    gold, _ = golden_set(cfg)
    scored = (k for k in compare.KINDS if compare.page(folder, rows, k, "", "map50", gold, {})["any"])
    return next(scored, None) or next((k for k in compare.KINDS if any(r["kind"] == k for r in rows)), "detector")


def _is_own(cfg, folder: Path, mid: str, p: dict) -> bool:
    """Is this evaluation the model's own, as `queue` would submit it?"""
    try:
        return eval_runs.params(folder, mid, outside_dir=cfg.outside_data_dir)["key"] == p["key"]
    except (JobError, ValueError):
        return False


def score_all(cfg, jc, folder: Path, rows: list[dict], kind: str, key: str) -> tuple[int, str]:
    """Compare's Score button: a job for each run that can be scored on the picked set; a second press while they wait or run
    queues nothing. Returns (jobs queued, why a run was refused)."""
    with _one_at_a_time:
        got, n, refused = compare_page(cfg, jc, folder, rows, kind, key), 0, ""
        if not got["at"] or got["at"]["key"] != key:
            return 0, "This test set is gone."
        for mid in got["can"]:
            try:
                if key == compare.GOLDEN:
                    jc.submit("golden", {"data_dir": str(cfg.data_dir), "folder": str(folder), "model_id": mid}, project=str(folder))
                else:
                    p = {**eval_runs.params(folder, mid, test_set=key), "tools_dir": str(cfg.tools_dir)}
                    if not _is_own(cfg, folder, mid, p):
                        p["for_compare"] = True
                    eval_runs.prepare(p)
                    jc.submit("evaluate", p, project=str(folder))
                n += 1
            except (JobError, ValueError) as e:
                refused = str(e)
        return n, refused
