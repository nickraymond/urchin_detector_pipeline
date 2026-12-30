"""Make the clips of Animals in video (D231): `python -m app.count.review_worker <job.json>`; job: {"folder", "every_s"}. A video
that can't be read does not stop the others; Pause stops before the next video."""

from __future__ import annotations

import time
from pathlib import Path

from app import db
from app.annotate import review_view
from app.count import animals, review
from app.jobctl import worker as jw
from app.sam import classes


def main() -> None:
    job = jw.load_job()
    ctl = jw.listen()
    folder = Path(job["folder"])
    data = classes.read(folder)["data"]
    conn = db.connect(folder / "state.sqlite")
    try:
        files = [s["file"] for s in review_view.label_stills(folder, conn, float(job["every_s"]))]
        want, _ = review.needs(folder, conn, files, data["classes"] if data else [])
        todo = review.current(want, review.clips(folder), review.answers(folder))[1]
    finally:
        conn.close()
    problems = []
    for i, w in enumerate(todo, 1):
        if ctl.pause_requested():
            jw.emit("paused")
            return
        t = time.perf_counter()
        try:
            review.make(folder, w)
        except animals.ClipError as e:
            problems.append(str(e))
        jw.emit("item", i=i, n=len(todo), name=Path(w["video"]).name, seconds=round(time.perf_counter() - t, 1))
        jw.rest(ctl, job)
    if problems:
        jw.fail(" ".join(problems))
    jw.emit("done", message=f"{len(todo)} clips")


if __name__ == "__main__":
    jw.run(main)
