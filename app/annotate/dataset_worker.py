"""Create dataset (D189): `python -m app.annotate.dataset_worker <job.json>`, the "dataset" kind. Accepts the job's
stills, exports, checks and freezes with the dataset ID. Not pausable: a stopped job leaves the stills accepted (Review
can reopen them) and at most a `v<N>.new/` that the next freeze removes."""

from __future__ import annotations

import time
from pathlib import Path

from app import db, project
from app.annotate import dataset
from app.datasets import correct, versions
from app.export import writers
from app.jobctl import worker as jw
from app.review import state
from app.sam import classes


def main() -> None:
    job = jw.load_job()
    folder = Path(job["folder"])
    files = job["files"]
    data = classes.read(folder)["data"]
    if not data:
        jw.fail(f"{folder / classes.FILE_NAME} is missing or has problems; fix the classes on Label.")
        return
    placed, approved = job.get("placed"), job.get("approved")   # D216: the page's split and masks; without them (the flywheel) as D189
    total = len(files) * (2 if job.get("into") else 3)              # accept, export and, for a dataset of its own, freeze
    last = [time.perf_counter()]

    def item(i: int, name: str) -> None:
        now = time.perf_counter()
        jw.emit("item", i=i, n=total, name=name, seconds=round(now - last[0], 3))
        last[0] = now

    conn = db.connect(folder / "state.sqlite")
    refused = 0
    try:
        for i, f in enumerate(files, 1):
            if not approved and not state.frame_state(conn, f).get("accepted"):
                try:
                    state.accept(conn, folder, f, data["classes"], action="dataset")    # nobody looked: D215
                except state.ReviewError:
                    refused += 1
            item(i, f)
        n = len(files)
        res = writers.run(folder, conn, lambda i, _n, name: item(n + min(i, n), name), use_filter=False,
                          only={f: approved[f] for f in files} if approved else None)
    finally:
        conn.close()
    if not res["ok"]:
        bad = ", ".join(c["name"] for c in res["checks"] if not c["ok"])
        jw.fail(f"The export did not pass its checks ({bad}); no dataset was made. The failed export is in "
                f"{res['folder']}.")
        return
    into = job.get("into")            # D244: the next version of the dataset these stills came from
    try:
        if into:
            got = correct.write(project.project_path(folder.parents[1], into["project"]), into["number"], folder, files,
                                dataset.next_id(folder.parents[1], into["letter"]), into["seen"])
        else:
            got = versions.freeze(folder, job.get("name") or "", lambda i, _n, name: item(2 * n + min(i, n), name),
                                  dataset_id=dataset.next_id(folder.parents[1], job.get("letter") or "s"), placed=placed)
    except versions.FreezeError as e:
        jw.fail(str(e))
        return
    m = got["manifest"]
    if into:
        jw.emit("done", message=f"{m['dataset_id']} made: {len(files)} stills corrected" if got["new"] else "Nothing changed: no new version")
        return
    left = f"; {refused} still{'s' if refused != 1 else ''} with an untyped urchin left out" if refused else ""
    if not got["new"]:
        old = next((v.get("dataset_id") for v in versions.list_versions(folder) if v["number"] == got["number"]), "")
        jw.emit("done", message=f"Nothing changed since {old or 'version ' + str(got['number'])}: no new dataset{left}")
        return
    jw.emit("done", message=f"{m['dataset_id']} frozen: {len(m['frames'])} stills{left}")


if __name__ == "__main__":
    jw.run(main)
