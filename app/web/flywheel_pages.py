"""The Flywheel page (D194; Nick's reviewed mockup https://claude.ai/artifact/GFsZgzNEQ56DeDpSB4CsMy): for a project
with a flywheel ledger, each round's score of OWL+SAM and of the small model against the reviewer's phone answers,
as a chart (x: masks, days, version or epoch) and a table. Read only: rounds are added by the flywheel scripts."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from fastapi import Request
from fastapi.responses import HTMLResponse

from app.flywheel import ledger, score

# measured per 256 px tile on the bench rig, stock OpenMV v5.0.1, 2026-12-09 (rig_backup/2026-12-08_compare)
BOARD_MS_PER_TILE = {"yoloxproto-nano": {"N6": 21.3, "AE3": 48.6}}


def _job_seconds(data_dir: Path, project: Path, kinds: tuple[str, ...]) -> float | None:
    """Seconds of the newest done job of each kind for that project (the round's OWL and SAM), summed."""
    p = Path(data_dir) / "jobs" / "jobs.sqlite"
    if not p.is_file():
        return None
    conn = sqlite3.connect(p)
    try:
        total = 0.0
        for k in kinds:
            row = conn.execute("SELECT started, finished FROM jobs WHERE kind = ? AND project = ? AND state = 'done' "
                               "ORDER BY id DESC LIMIT 1", (k, str(project))).fetchone()
            if not row or not row[0] or not row[1]:
                return None
            total += (_t(row[1]) - _t(row[0]))
        return total
    except sqlite3.Error:
        return None
    finally:
        conn.close()


def _t(s: str) -> float:
    from datetime import datetime
    return datetime.fromisoformat(str(s)).timestamp()


def epochs(model_dir: Path) -> list[dict]:
    """The model's validated epochs: epoch, precision, recall, F1 on its own validation split."""
    out = []
    p = Path(model_dir) / "train.jsonl"
    if not p.is_file():
        return out
    for line in p.read_text().splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if "val_precision" in r:
            pr, rc = float(r["val_precision"]), float(r["val_recall"])
            out.append({"ep": r["epoch"], "p": pr, "r": rc, "f1": 2 * pr * rc / (pr + rc) if pr + rc else 0.0})
    return out


def rounds_view(cfg, folder: Path) -> dict:
    rows, speed = [], []
    for r in ledger.read(folder):
        rproj = Path(cfg.data_dir) / "projects" / r["project"]
        row = {**r, "scored": False}
        try:
            s = score.score(rproj, r["round"])
            c = s["counts"]
            row.update(scored=c.get("yes", 0) > 0, stills=s["stills"], left=c.get("unreviewed", 0),
                       owl=s["owl_sam"], model_s=s["model"], ships=c.get("yes", 0))
        except (OSError, ValueError, KeyError, sqlite3.Error):
            pass
        rows.append(row)
    newest = rows[-1] if rows else None
    if newest:
        rproj = Path(cfg.data_dir) / "projects" / newest["project"]
        try:
            rec = json.loads((rproj / "flywheel" / f"{newest['round']}.json").read_text())
            n = max(1, len(rec["stills"]))
            tiles = sum(v.get("tiles", 0) for v in rec["stills"].values()) / n
            owl_s = _job_seconds(cfg.data_dir, rproj, ("owl_stills", "sam"))
            if owl_s:
                speed.append({"m": "OWL+SAM", "d": "Mac", "ms": owl_s / n * 1000, "src": "this round's OWL and SAM jobs"})
            speed.append({"m": newest["model"], "d": "Mac", "ms": rec["seconds"] / n * 1000, "src": "this round's run"})
            for d, ms in BOARD_MS_PER_TILE["yoloxproto-nano"].items():
                speed.append({"m": newest["model"], "d": d, "ms": ms * tiles,
                              "src": f"{ms} ms per tile on the bench (2026-12-09) x {tiles:.0f} tiles"})
        except (OSError, ValueError, KeyError):
            pass
    model_dir = Path(folder) / "models" / newest["model"] if newest else None
    return {"rounds": rows, "speed": speed, "epochs": epochs(model_dir) if model_dir else [],
            "newest": newest}


def register(app, templates, with_project) -> None:
    @app.get("/p/{name}/flywheel", response_class=HTMLResponse)
    def flywheel_page(request: Request, name: str):
        def work(cfg, info, conn):
            v = rounds_view(cfg, info["folder"])
            return templates.TemplateResponse(request, "flywheel.html", {"cfg": cfg, "info": info, **v,
                                                                         "data": json.dumps(v)})
        return with_project(request, name, work)
