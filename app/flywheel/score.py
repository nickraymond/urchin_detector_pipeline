"""Score both methods of a flywheel round from the reviewer's answers (round 1: before the missed-ship tap).

Truth: a mask the reviewer kept (mask_review: reviewed, not deleted) is a ship. Each kept mask counts once, as a
ship found by OWL+SAM (a SAM mask), by the model (an added mask, or a SAM mask the model matched at IoU >= 0.5), or
by both. Without the missed-ship tap, recall is against the ships that either method found.

Per method: precision = its kept masks / its reviewed masks; recall = its kept masks / all kept masks; F1.
Ranges: 2.5-97.5 % of 2,000 resamples of stills (the urchin scores' frame bootstrap).

    python -m app.flywheel.score <project folder> <round name>
"""

from __future__ import annotations

import json
import random
import sqlite3
import sys
from pathlib import Path

RESAMPLES = 2000


def per_still(folder: Path, round_name: str) -> dict[str, dict]:
    rec = json.loads((Path(folder) / "flywheel" / f"{round_name}.json").read_text())
    conn = sqlite3.connect(Path(folder) / "state.sqlite")
    rows = conn.execute("SELECT frame, mask_id, deleted, reviewed FROM mask_review").fetchall()
    conn.close()
    seen = {(f, m): (not d) for f, m, d, r in rows if r}
    out = {}
    for frame, s in rec["stills"].items():
        matched = {x["sam_mask"] for x in s["matched"]}
        added = {x["mask_id"] for x in s["model_added"]}
        sam, model = set(s["sam"]), matched | added
        c = {k: 0 for k in ("sam_rev", "sam_yes", "mod_rev", "mod_yes", "yes", "unreviewed")}
        for mid in sam | added:
            if (frame, mid) not in seen:
                c["unreviewed"] += 1
                continue
            yes = seen[(frame, mid)]
            c["yes"] += yes
            if mid in sam:
                c["sam_rev"] += 1
                c["sam_yes"] += yes
            if mid in model:
                c["mod_rev"] += 1
                c["mod_yes"] += yes
        out[frame] = c
    return out


def figures(stills: list[dict]) -> dict:
    t = {k: sum(s[k] for s in stills) for k in stills[0]} if stills else {}

    def prf(yes, rev):
        p = yes / rev if rev else 0.0
        r = yes / t["yes"] if t.get("yes") else 0.0
        return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}
    return {"owl_sam": prf(t.get("sam_yes", 0), t.get("sam_rev", 0)),
            "model": prf(t.get("mod_yes", 0), t.get("mod_rev", 0)), "counts": t}


def score(folder: Path, round_name: str, seed: int = 0) -> dict:
    stills = list(per_still(folder, round_name).values())
    point = figures(stills)
    rng = random.Random(seed)
    boots = [figures([rng.choice(stills) for _ in stills]) for _ in range(RESAMPLES)] if stills else []
    for method in ("owl_sam", "model"):
        for k in ("precision", "recall", "f1"):
            v = sorted(b[method][k] for b in boots)
            point[method][k] = {"value": round(point[method][k], 4),
                                "low": round(v[int(0.025 * len(v))], 4) if v else None,
                                "high": round(v[int(0.975 * len(v)) - 1], 4) if v else None}
    point["stills"] = len(stills)
    return point


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    print(json.dumps(score(Path(sys.argv[1]), sys.argv[2]), indent=1))
