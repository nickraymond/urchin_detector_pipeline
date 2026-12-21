"""What Import knows about a file it fetched (Build 4, SI): the camera, the capture time and the position, read
from the Import record beside the file (`nereus_import.json`, D170). The pages show it next to a name like
`med_….mp4`, which says nothing to a person. Read-only; a missing or damaged record just gives no note."""

from __future__ import annotations

import json
from pathlib import Path

RECORD = "nereus_import.json"
_cache: dict[str, tuple[int, dict]] = {}


def _record(folder: Path) -> dict:
    path = folder / RECORD
    try:
        stamp = path.stat().st_mtime_ns
    except OSError:
        return {}
    hit = _cache.get(str(path))
    if hit and hit[0] == stamp:
        return hit[1]
    try:
        record = json.loads(path.read_text())
        record = record if isinstance(record, dict) and isinstance(record.get("files"), dict) else {}
    except (OSError, ValueError):
        record = {}
    _cache[str(path)] = (stamp, record)
    return record


def camera(path: str | Path) -> tuple[str, str, str] | None:
    """("<customer id>/<camera id>", name, captured_at) of a file Import fetched from a camera, else None (D199)."""
    path = Path(path)
    record = _record(path.parent)
    row = record.get("files", {}).get(path.name)
    cid = row.get("camera_id") if isinstance(row, dict) else None
    if not cid:
        return None
    cameras = record.get("cameras") if isinstance(record.get("cameras"), dict) else {}
    at = row.get("captured_at") if isinstance(row.get("captured_at"), str) else ""
    return f"{record.get('org_id') or ''}/{cid}", str(cameras.get(str(cid)) or cid), at


def facts(path: str | Path) -> dict | None:
    """{"camera", "date", "time", "at" (the full captured_at), "place"} (each may be "") for a file Import fetched, else None. Date and time
    are UTC, as the dashboard lists them."""
    path = Path(path)
    record = _record(path.parent)
    row = record.get("files", {}).get(path.name)
    if not isinstance(row, dict):
        return None
    cameras = record.get("cameras") if isinstance(record.get("cameras"), dict) else {}
    at = row.get("captured_at") if isinstance(row.get("captured_at"), str) else ""
    lat, lon = row.get("lat"), row.get("lon")
    numbers = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (lat, lon))
    camera = row.get("camera_id")
    return {"camera": str(cameras.get(str(camera)) or camera or ("upload" if row.get("source") == "upload" else "")),
            "date": at[:10], "time": at[11:16], "at": at, "place": f"{lat:.4f}, {lon:.4f}" if numbers else ""}


def note(path: str | Path) -> str:
    """One line for a page: "Pier camera · 2026-12-02 11:00 UTC · 37.8000, -122.4000"; "" for any other file."""
    f = facts(path)
    if not f:
        return ""
    when = f"{f['date']} {f['time']} UTC".strip() if f["date"] else ""
    return " · ".join(p for p in (f["camera"], when, f["place"]) if p)


def org_name(path: str | Path) -> str:
    """The customer's name the Import job saved beside its files ("" for an older import or any other file)."""
    name = _record(Path(path).parent).get("org_name")
    return name if isinstance(name, str) else ""
