"""Fold a reviewed flywheel round into the training project (D194, round 2), so the next model learns from every
reviewed batch: one growing training project, one batch project per round.

Copied, per kept still of the round: the picture (frames/), SAM's results (sam_raw/, the model's added masks included:
the review decides what is a ship, not who drew it), OWL's boxes (owl_stills/), and its rows in `stills`, `frames`,
`mask_review` and `frame_review`; the round's phone answers are appended to the training project's, so a mask answered
"Partly covered" stays on its fix list there. Nothing in the round's project changes.

If a database insert fails, the database is left as it was but the copied files stay; a second run after the fix
copies them again over themselves. Refuses before copying anything when a still of the round is already in the
training project, the two projects use different classes, or the round was merged before (`flywheel/merged.json` in
the training project). Only the answers about kept stills are appended, each undo applied first (undo lines
themselves are not copied: in the training project they would take back another round's answer).

    python -m app.flywheel.merge <training project folder> <round project folder> <round name>
"""

from __future__ import annotations

import json
import shutil
import sqlite3
import sys
import time
from pathlib import Path

from app import db

DIRS = (("frames", ""), ("sam_raw", ".json"), ("owl_stills", ".json"))
TABLES = ("stills", "frames", "mask_review", "frame_review")


class MergeError(RuntimeError):
    pass


def _kept(conn: sqlite3.Connection) -> list[str]:
    return [r[0] for r in conn.execute("select file from frames where status = 'kept' order by file")]


def run(train: Path, rnd: Path, round_name: str) -> dict:
    train, rnd = Path(train), Path(rnd)
    log_p = train / "flywheel" / "merged.json"
    merged = json.loads(log_p.read_text()) if log_p.exists() else {"rounds": []}
    if any(r["round"] == round_name for r in merged["rounds"]):
        raise MergeError(f"round {round_name} is already in {train.name} ({log_p})")
    if (train / "classes.yaml").read_text() != (rnd / "classes.yaml").read_text():
        raise MergeError(f"{train.name} and {rnd.name} have different classes.yaml: merge only rounds of one class set")
    src, dst = db.connect(rnd / "state.sqlite"), db.connect(train / "state.sqlite")
    try:
        files = _kept(src)
        clash = sorted(set(files) & {r[0] for r in dst.execute("select file from frames")})
        if clash:
            raise MergeError(f"{len(clash)} stills of {rnd.name} are already in {train.name}, e.g. {clash[0]}")
        for d, ext in DIRS:
            (train / d).mkdir(exist_ok=True)
            for f in files:
                p = rnd / d / (f + ext)
                if p.exists():
                    shutil.copy2(p, train / d / (f + ext))
        rows = {}
        for t in TABLES:
            key = "file" if t in ("stills", "frames") else "frame"
            cur = src.execute(f"select * from {t} where {key} in ({','.join('?' * len(files))})", files)
            cols = [c[0] for c in cur.description]
            data = cur.fetchall()
            dst.executemany(f"insert into {t} ({','.join(cols)}) values ({','.join('?' * len(cols))})", data)
            rows[t] = len(data)
        dst.commit()
    finally:
        src.close()
        dst.close()
    ans = rnd / "phone" / "answers.jsonl"
    n_ans = 0
    if ans.exists():
        kept, live = set(files), []
        for x in ans.read_text().splitlines():          # an undo takes back the answer before it, in the round
            if not x.strip():
                continue
            if json.loads(x).get("undo"):
                if live:
                    live.pop()
            else:
                live.append(x)
        lines = [x for x in live if json.loads(x).get("file") in kept]
        (train / "phone").mkdir(exist_ok=True)
        with open(train / "phone" / "answers.jsonl", "a") as f:
            f.write("".join(x + "\n" for x in lines))
        n_ans = len(lines)
    entry = {"round": round_name, "project": rnd.name, "stills": len(files), "rows": rows, "answers": n_ans,
             "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    merged["rounds"].append(entry)
    log_p.parent.mkdir(exist_ok=True)
    log_p.write_text(json.dumps(merged, indent=1))
    return entry


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    print(run(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]))
