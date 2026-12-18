"""The flywheel turns by itself (Nick, 2026-12-18: "can we try to get round 3 automated?").

Waits until every mask of a round's batch has a phone answer, then: scores the round (score.py, saved beside the
round's record), merges the batch into the training project (merge.py) and starts the next round (round.py) on the
next batch of stills. Each step writes a line to <training project>/flywheel/<next round>.status.

The next batch's camera and dates are given (Lead call, D196 e: round 3 is CAM_0003 Dec 1-7, about 168 stills).

    python -m app.flywheel.auto <app url> <data dir> <training project> <round> <batch project> <org> <camera>
        <next round> <days of data in training after the merge> <date from> <date to>
"""

from __future__ import annotations

import json
import sqlite3
import sys
import time
from pathlib import Path

from app.flywheel import merge, round as rnd, score

POLL_S = 120


def left(batch: Path) -> int:
    """Masks of the batch with no review yet (what the phone still shows)."""
    con = sqlite3.connect(f"file:{batch / 'state.sqlite'}?mode=ro", uri=True)
    try:
        seen = {(r[0], r[1]) for r in con.execute("select frame, mask_id from mask_review where reviewed = 1")}
        kept = {r[0] for r in con.execute("select file from frames where status = 'kept'")}
    finally:
        con.close()
    n = 0
    for f in kept:
        p = batch / "sam_raw" / f"{f}.json"
        if p.exists():
            d = json.loads(p.read_text())
            n += sum(1 for u in d.get("units", {}).values() for m in u.get("masks", []) if (f, m["mask_id"]) not in seen)
    return n


def run(url, data_dir, train, name, batch, org, camera, next_name, days, date_from, date_to) -> dict:
    data = Path(data_dir)
    tdir, bdir = data / "projects" / train, data / "projects" / batch
    r = rnd.Round(url, data, train, next_name, f"ships_{next_name}")
    r.say(f"waiting for the review of {batch} to finish")
    while left(bdir):
        time.sleep(POLL_S)
    s = score.score(bdir, name)
    (bdir / "flywheel" / f"{name}_score.json").write_text(json.dumps(s, indent=1))
    r.say(f"{name} scored: OWL+SAM F1 {s['owl_sam']['f1']['value']:.2f}, model F1 {s['model']['f1']['value']:.2f}")
    if not any(x["round"] == name for x in json.loads((tdir / "flywheel" / "merged.json").read_text())["rounds"]):
        e = merge.run(tdir, bdir, name)
        r.say(f"{batch} merged: {e['stills']} stills")
    return rnd.run(url, data, train, next_name, f"ships_{next_name}", org, camera, date_from, date_to, days)


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) != 11:
        raise SystemExit(__doc__)
    print(run(*a[:8], float(a[8]), a[9], a[10]))
