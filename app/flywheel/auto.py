"""Training rounds turn by themselves (Nick, 2026-12-18: "can we try to get round 3 automated?"; 2026-12-19: "images
from the 12th and later. And doing every three days for a new epoch").

One loop, one camera. For the newest round in the ledger it waits until every mask has a phone answer and scores it
(score.py, saved beside the round's record). When the next DAYS days of stills are complete it waits for the fixes the
person has begun on the batch (phone/fix.json), merges the batch into the training project (merge.py) and runs the
next round (round.py) on those days. The days start on the UTC day of the newest training still, so none is skipped;
stills already in training are left out of the batch. Days without a new still are skipped
(flywheel/skipped.json) and the next ones start where they ended. Everything is read from the files, so it can be stopped and
started at any point. Status lines go to <training project>/flywheel/<next round>.status.

    python -m app.flywheel.auto <app url> <data dir> <training project> <org> <camera> [--once]
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

from app import db, project
from app.annotate import phone, phone_fix, review_view
from app.flywheel import ledger, merge, refix, round as rnd, score
from app.jobctl.store import Store
from app.stages import nereus_media

POLL_S = 120
DAYS = 3


def left(data: Path, batch: Path) -> int:
    """Masks the batch's phone review still shows: the phone server's own stills and queue (QE PR 334)."""
    info = project.open_project(data, batch.name)
    every = float({**project.DEFAULT_SETTINGS, **info.get("settings", {})}["seconds_between_samples"])
    conn = db.connect(batch / "state.sqlite")
    try:
        return len(phone.queue(batch, conn, [s["file"] for s in review_view.label_stills(batch, conn, every)]))
    finally:
        conn.close()


def fixing(data: Path, batch: Path) -> int:
    """Boxes drawn, with SAM or back from it on the batch's fix page, not checked yet: merged now, they would be lost.
    By the page's own list (QE PR 337): a box SAM found nothing in, or one on a mask deleted since, never waits."""
    if not (batch / "phone" / "fix.json").is_file():
        return 0
    conn, store = db.connect(batch / "state.sqlite"), Store(data / "jobs" / "jobs.sqlite")
    try:
        todo = phone_fix.listing(batch, conn, SimpleNamespace(store=store))
        return sum(x["state"] in ("boxed", "wait", "check") for x in todo)
    finally:
        conn.close()
        store.close()


def skipped(tdir: Path) -> list[dict]:
    p = tdir / "flywheel" / "skipped.json"
    return json.loads(p.read_text()) if p.is_file() else []


def capture_days(folder: Path, camera: str) -> list[str]:
    """The UTC days (YYYY-MM-DD) of a project's kept stills of one camera, oldest first."""
    conn = db.connect(folder / "state.sqlite")
    try:
        src = [v for (v,) in conn.execute("select video from frames where status in ('kept','kept_hand')") if v]
    finally:
        conn.close()
    facts = [(nereus_media.camera(v), v) for v in src]
    return sorted({c[2][:10] for c, _ in facts if c and c[2] and c[0].endswith(f"/{camera}")})


def window(last_day: str) -> tuple[str, str, datetime]:
    """(first day, last day, when they are complete): the rest of the newest training day, then DAYS more."""
    first = datetime.strptime(last_day, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    last = first + timedelta(days=DAYS)
    return last_day, last.strftime("%Y-%m-%d"), last + timedelta(days=1)


def now() -> datetime:
    return datetime.now(timezone.utc)


def turn(url: str, data_dir, train: str, org: str, camera: str) -> dict:
    """Finish the newest round, then run the next one. {"skipped": ...} when its days hold no new still."""
    data = Path(data_dir)
    tdir = data / "projects" / train
    r = rnd.Round(url, data, train, "auto", "")      # until the round is known, a stop is told in auto.status
    try:
        cur = ledger.read(tdir)[-1]
        name, bdir = cur["round"], data / "projects" / cur["project"]
        next_name = f"r{int(name[1:]) + 1}"
        r = rnd.Round(url, data, train, next_name, "")
        scored = bdir / "flywheel" / f"{name}_score.json"
        if not scored.exists():
            r.say(f"waiting for the review of {bdir.name}")
            while left(data, bdir):
                time.sleep(POLL_S)
            s = score.score(bdir, name)
            scored.write_text(json.dumps(s, indent=1))
            r.say(f"{name} scored: OWL+SAM F1 {s['owl_sam']['f1']['value']:.2f}, "
                  f"model F1 {s['model']['f1']['value']:.2f}")
        merged = tdir / "flywheel" / "merged.json"
        is_in = merged.exists() and any(x["round"] == name for x in json.loads(merged.read_text())["rounds"])
        days = sorted(set(capture_days(tdir, camera)) | set([] if is_in else capture_days(bdir, camera)))
        if not days:
            raise rnd.RoundError(f"no stills of {camera} with a capture time in {train}")
        first, last, ready = window(max([days[-1]] + [x["to"] for x in skipped(tdir)]))
        batch = f"ships_{next_name}_{last[5:7]}{last[8:]}"
        if now() < ready:
            r.say(f"next batch: {camera} {first} to {last}, starts {ready.astimezone():%Y-%m-%d %H:%M}")
        while now() < ready:
            time.sleep(POLL_S)
        if not is_in:
            if fixing(data, bdir):
                r.say(f"waiting for the fixes on {bdir.name}")
            while fixing(data, bdir):
                time.sleep(POLL_S)
            e = merge.run(tdir, bdir, name)
            r.say(f"{bdir.name} merged: {e['stills']} stills")
        if (tdir / "flywheel" / "refix.json").exists():
            conn = db.connect(tdir / "state.sqlite")
            try:
                r.say(f"refix: {refix.settle(tdir, conn)} old partly covered masks taken out after a Yes")
            finally:
                conn.close()
    except Exception as e:
        r.say(f"stopped: {type(e).__name__}: {e}")
        raise
    try:      # run tells its own stops
        return rnd.run(url, data, train, next_name, batch, org, camera, first, last, float(len(days)))
    except rnd.NoNewStills:
        entry = {"round": next_name, "project": batch, "from": first, "to": last}
        project.write_json_atomic(tdir / "flywheel" / "skipped.json", skipped(tdir) + [entry])
        return {"skipped": entry}


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if x != "--once"]
    if len(a) != 5:
        raise SystemExit(__doc__)
    while True:
        print(turn(*a), flush=True)
        if "--once" in sys.argv:
            break
