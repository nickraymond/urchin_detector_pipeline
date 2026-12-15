"""Review (Annotate step 2, D182): the stills grouped by the source entry they came from, one fold per entry, so a
person can go back to a video and see how it was sliced (Nick, 2026-12-15). Read only; leaving a still out is the
frame review's D / K (app/stages/review.py), which moves the file to rejected/ and back, never erasing it."""

from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path

from app.annotate import sources
from app.screen import videos as screen_videos
from app.stages import nereus_media

SHOWN = ("kept", "kept_hand", "rejected")
# The mockup's columns, in its order; "on" = shown until the person changes it (the Columns picker, kept in the browser)
COLUMNS = [("src", "Source", "90px", True, False), ("name", "Name", "minmax(0, 2fr)", True, False),
           ("who", "Device / diver", "minmax(0, 1fr)", True, False), ("date", "Date", "minmax(0, 1fr)", False, False),
           ("len", "Length", "80px", False, False), ("size", "Size", "80px", False, True),
           ("loc", "Location", "minmax(0, 1fr)", False, False), ("kept", "Kept", "70px", True, True),
           ("out", "Left out", "80px", True, True)]


def _short_day(day: str) -> str:
    return day[5:] if len(day) == 10 else day or "…"


def _mtime_day(path: str) -> str:
    try:
        return datetime.fromtimestamp(Path(path).stat().st_mtime).strftime("%Y-%m-%d")
    except OSError:
        return "–"


def caption(file: str, src: str, ms: int | None) -> str:
    """Under a still: its video and time ("GX010442 · 0:04"), a Nereus still's capture time (its file is named by a
    media id, which says nothing to a person), else its file name."""
    if ms is None:
        f = nereus_media.facts(src) if src else None
        if f and f["date"]:
            return f"{f['date']} {f['time']}".strip()
        return Path(src or file).name
    s = round(ms / 1000)
    return f"{Path(src).stem} · {s // 60}:{s % 60:02d}"


def groups(folder: Path, conn: sqlite3.Connection, every_s: float) -> list[dict]:
    rows = {f: (src, ms, st) for f, src, ms, st in conn.execute(
        "SELECT file, video, timestamp_ms, status FROM frames ORDER BY video, timestamp_ms, file")}
    out = []
    for e in sources.views(folder, conn, [], every_s):
        files = [f for f in sources.frames_of(conn, e) if rows.get(f, (None, None, ""))[2] in SHOWN]
        if e["kind"] == "nereus":   # UI review PR 320: by capture time (the file names are random media ids)
            files.sort(key=lambda f: ((nereus_media.facts(rows[f][0]) or {}).get("at") or "", rows[f][1] or 0, f))
        else:
            files.sort(key=lambda f: (rows[f][0] or "", rows[f][1] or 0, f))
        stills = [{"file": f, "out": rows[f][2] == "rejected", "caption": caption(f, rows[f][0], rows[f][1]),
                   "video": Path(rows[f][0] or "").name, "t": None if rows[f][1] is None else rows[f][1] / 1000}
                  for f in files]
        kept = sum(not s["out"] for s in stills)
        if e["kind"] == "nereus":
            place = next((p for f in files if (p := (nereus_media.facts(rows[f][0]) or {}).get("place"))), "")
            cells = {"src": "NEREUS", "name": e["org_name"], "who": e["camera_name"],
                     "date": f"{_short_day(e.get('from', ''))} → {_short_day(e.get('to', ''))}",
                     "len": f"{e['videos']} videos" if e["videos"] not in ("0", 0) else "–",
                     "size": e["size"], "loc": place or "–"}
        else:
            diver = screen_videos.meta(e["path"]).get("diver") if e["kind"] == "video" else ""
            cells = {"src": "LOCAL", "name": e["name"], "who": diver or "–", "date": _mtime_day(e["path"]),
                     "len": e.get("length") or "–", "size": e["size"], "loc": "–"}
        cells.update(kept=str(kept), out=str(len(stills) - kept))
        out.append({"id": e["id"], "k": "cloud" if e["kind"] == "nereus" else "local", "cells": cells,
                    "stills": stills, "kept": kept, "left_out": len(stills) - kept})
    return out


def label_stills(folder: Path, conn: sqlite3.Connection, every_s: float) -> list[dict]:
    """The kept stills in Review's order, each with "file · source" as the mockup writes it ("37702.jpg ·
    BMCAM_000"): a Nereus camera, a video's name, or a folder's name (Label, Clean up and the phone review)."""
    from app.stages import label
    out, seen = [], set()
    entries = {e["id"]: e for e in sources.read(folder)}
    for g in groups(folder, conn, every_s):
        e = entries.get(g["id"], {})
        src = (e.get("camera_name") if e.get("kind") == "nereus" else None)
        for st in g["stills"]:
            if st["out"] or st["file"] in seen:
                continue
            seen.add(st["file"])
            # UI review PR 321: the still's human name as Review shows it (a Nereus capture time, "GX010442 ·
            # 0:04", a photo's name), never a media id; then its camera or folder
            where = src or ("" if e.get("kind") == "video" else e.get("name", "").rstrip("/"))
            out.append({"file": st["file"], "name": st["caption"] + (f" · {where}" if where else "")})
    for f in label.frames_to_label(conn):      # kept stills outside every entry
        if f not in seen:
            out.append({"file": f, "name": f})
    return out
