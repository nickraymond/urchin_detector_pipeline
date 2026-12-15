"""Clean up (D184): `python -m app.annotate.cleanup_worker <job.json>`. The rules on every still of the job, and with
Pre-check on, Gemma's yes / no on the masks the rules leave to it; each still's verdicts go to <project>/cleanup/ and
into the review state. Pause stops before the next still; a resumed job redoes only what is missing."""

from __future__ import annotations

import importlib
import sys
import time
from pathlib import Path

from app import db
from app.annotate import cleanup
from app.jobctl import worker as jw
from app.sam import classes


def judge_of(job: dict):
    if not job.get("precheck"):
        return None
    if job.get("judge_hook"):
        mod, fn = job["judge_hook"].split(":")
        return getattr(importlib.import_module(mod), fn)
    return lambda img, m, name: cleanup.ask(img, m, name, job["endpoint"], job["model"])


def main() -> None:
    job = jw.load_job()
    ctl = jw.listen()
    folder = Path(job["folder"])
    data = classes.read(folder)["data"]
    if not data:
        jw.fail(f"{folder / classes.FILE_NAME} is missing or has problems; fix the classes on Label.")
        return
    mins = cleanup.min_scores(data["classes"])
    judge = judge_of(job)
    conn = db.connect(folder / "state.sqlite")
    n = {"accept": 0, "reject": 0, "review": 0}
    try:
        files = job["files"]
        for i, f in enumerate(files, 1):
            if ctl.pause_requested():
                jw.emit("paused")
                return
            t = time.perf_counter()
            got = cleanup.run_still(folder, conn, f, mins, bool(job.get("precheck")), judge,
                                    log=lambda s: print(s, file=sys.stderr, flush=True))
            c = {k: sum(v["action"] == k for v in got.values()) for k in n}
            for k in n:
                n[k] += c[k]
            jw.emit("item", i=i, n=len(files), name=f, seconds=round(time.perf_counter() - t, 3), counts=c)
    finally:
        conn.close()
    jw.emit("done", message=f"Clean up: {n['reject']} removed, {n['accept']} accepted, {n['review']} to check")


if __name__ == "__main__":
    jw.run(main)
