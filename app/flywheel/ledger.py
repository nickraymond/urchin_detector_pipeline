"""A flywheel's rounds, one JSON file in the training project: `<project>/flywheel/ledger.json` (D194).

Each round names the project whose stills were reviewed (its `flywheel/<round>.json` and phone answers give the
scores), the model that ran on them, and what that model was trained on (masks, days of data). The Flywheel page
reads it; a project without a ledger has no Flywheel page.

    python -m app.flywheel.ledger add <training project> <round> <round project> <model id> <masks> <days> <date>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def path(folder: Path) -> Path:
    return Path(folder) / "flywheel" / "ledger.json"


def read(folder: Path) -> list[dict]:
    p = path(folder)
    return json.loads(p.read_text())["rounds"] if p.is_file() else []


def add(folder: Path, entry: dict) -> list[dict]:
    rounds = [r for r in read(folder) if r["round"] != entry["round"]] + [entry]
    rounds.sort(key=lambda r: (r["date"], r["round"]))
    p = path(folder)
    p.parent.mkdir(exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps({"rounds": rounds}, indent=1))
    tmp.replace(p)
    return rounds


if __name__ == "__main__":
    if len(sys.argv) != 9 or sys.argv[1] != "add":
        raise SystemExit(__doc__)
    _, _, proj, rnd, rproj, model, masks, days, date = sys.argv
    print(add(Path(proj), {"round": rnd, "project": rproj, "model": model, "masks": int(masks),
                           "days": float(days), "date": date}))
