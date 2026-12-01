"""Re-screen (sprint SC bite 4, D101): `python -m app.screen.rescreen_worker <job.json>`. Every screened
still that has no score for one of the job's prompts gets it from its stored top-k patch features
through OWLv2's class head: no video decode, no image pass. Scores filled this way are listed in the
still's `rescored`, since they come from 32 patches rather than all of them (PoC: correlation
0.992-1.0 with a full pass). Each video's stills.jsonl is rewritten atomically after its stills;
a stop in between leaves the file as it was, and the next run redoes that video.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from app.jobctl import worker as jw
from app.screen import index, owl


def rescore_video(folder: Path, code: str, model, prompts: list[str]) -> int:
    recs = index.read_stills(folder, code)
    n = 0
    for r in recs:
        if r["status"] != "screened":
            continue
        need = [p for p in prompts if p not in (r.get("scores") or {})]
        if not need:
            continue
        got = model.rescore(index.read_feats(folder, code, r)["top"])
        r["scores"] = {**(r.get("scores") or {}), **{p: got[p] for p in need}}
        r["rescored"] = sorted(set(r.get("rescored") or []) | set(need))
        n += 1
    if n:
        p = index.video_dir(folder, code) / "stills.jsonl"
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
        os.replace(tmp, p)
    return n


def main() -> None:
    job = jw.load_job()
    ctl = jw.listen()
    folder = Path(job["folder"])
    t0 = time.perf_counter()
    model = owl.make(job)
    model.set_prompts(job["prompts"])
    jw.emit("loaded", seconds=round(time.perf_counter() - t0, 1))
    t1, total = time.perf_counter(), 0
    vids = [v for v in job["videos"] if index.read_stills(folder, v["path_code"])]
    for i, v in enumerate(vids, 1):
        if ctl.pause_requested():
            jw.emit("paused")
            return
        s = time.perf_counter()
        n = rescore_video(folder, v["path_code"], model, job["prompts"])
        total += n
        jw.emit("item", i=i, n=len(vids), name=v["path_code"], seconds=round(time.perf_counter() - s, 3),
                counts={"stills": n})
    secs = time.perf_counter() - t1
    jw.emit("done", message=f"{total} stills re-scored in {secs:.1f} s ({len(vids)} videos; "
                            f"{time.perf_counter() - t0:.1f} s with the model load)")


if __name__ == "__main__":
    jw.run(main)
