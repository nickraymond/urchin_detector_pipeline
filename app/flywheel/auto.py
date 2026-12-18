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
import sys
import time
from pathlib import Path

from app import db, project
from app.annotate import phone, review_view
from app.flywheel import merge, refix, round as rnd, score

POLL_S = 120


def left(data: Path, batch: Path) -> int:
    """Masks the batch's phone review still shows: the phone server's own stills and queue (QE PR 334)."""
    info = project.open_project(data, batch.name)
    every = float({**project.DEFAULT_SETTINGS, **info.get("settings", {})}["seconds_between_samples"])
    conn = db.connect(batch / "state.sqlite")
    try:
        return len(phone.queue(batch, conn, [s["file"] for s in review_view.label_stills(batch, conn, every)]))
    finally:
        conn.close()


def run(url, data_dir, train, name, batch, org, camera, next_name, days, date_from, date_to) -> dict:
    data = Path(data_dir)
    tdir, bdir = data / "projects" / train, data / "projects" / batch
    r = rnd.Round(url, data, train, next_name, f"ships_{next_name}")
    r.say(f"waiting for the review of {batch} to finish")
    while left(data, bdir):
        time.sleep(POLL_S)
    s = score.score(bdir, name)
    (bdir / "flywheel" / f"{name}_score.json").write_text(json.dumps(s, indent=1))
    r.say(f"{name} scored: OWL+SAM F1 {s['owl_sam']['f1']['value']:.2f}, model F1 {s['model']['f1']['value']:.2f}")
    merged = tdir / "flywheel" / "merged.json"
    if not merged.exists() or not any(x["round"] == name for x in json.loads(merged.read_text())["rounds"]):
        e = merge.run(tdir, bdir, name)
        r.say(f"{batch} merged: {e['stills']} stills")
    if (tdir / "flywheel" / "refix.json").exists():
        conn = db.connect(tdir / "state.sqlite")
        try:
            r.say(f"refix: {refix.settle(tdir, conn)} old partly covered masks taken out after a Yes")
        finally:
            conn.close()
    return rnd.run(url, data, train, next_name, f"ships_{next_name}", org, camera, date_from, date_to, days)


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) != 11:
        raise SystemExit(__doc__)
    print(run(*a[:8], float(a[8]), a[9], a[10]))
