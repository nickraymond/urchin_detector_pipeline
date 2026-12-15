"""Add media (Annotate step 1, D182): the project's media sources, one entry per row of the mockup's two tables.

`annotate/sources.json` in the project folder holds the entries; everything else (status, stills, size) is read from
the project's database and the job list, so the file never disagrees with the frames on disk.

- A Nereus entry is one customer + camera + span of days, with the media ids the dashboard listed when it was added.
  Its stills and videos are the project's frames / videos whose source file is named by one of those ids (Import
  saves `<media_id>.<ext>`, D173).
- A local entry is one video (it waits until Slice) or one folder of still images (copied in when added).
"""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime
from pathlib import Path

from app.project import write_json_atomic

FILE = "sources.json"
_ADOPT = threading.RLock()   # sources.json is written from page loads too (adopt)
SLICE_S_PER_STILL = 1.0    # one ffmpeg seek + JPEG save + scores per still (DEV_LOG 2026-11-24: 0.5-0.8 s for 4K/5.3K)
IMPORT_BYTES_PER_S = 15e6  # a download over the dashboard's signed links, measured roughly on staging (Dec 14)
IMPORT_S_PER_FILE = 0.5
VIDEO_GUESS_S = 30.0       # a camera video whose row lists no length


def path(folder: Path) -> Path:
    return Path(folder) / "annotate" / FILE


def read(folder: Path) -> list[dict]:
    p = path(folder)
    if not p.is_file():
        return []
    data = json.loads(p.read_text())
    return list(data.get("entries") or [])


def _flags(folder: Path) -> dict:
    p = path(folder)
    if not p.is_file():
        return {}
    data = json.loads(p.read_text())
    return {k: v for k, v in data.items() if k != "entries"}


def write(folder: Path, entries: list[dict]) -> None:
    p = path(folder)
    p.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(p, {**_flags(folder), "entries": entries})


def next_id(entries: list[dict], prefix: str) -> str:
    n = max((int(e["id"][1:]) for e in entries if e["id"][:1] == prefix and e["id"][1:].isdigit()), default=0)
    return f"{prefix}{n + 1}"


def add(folder: Path, entry: dict) -> dict:
    with _ADOPT:
        return _add(folder, entry)


def _add(folder: Path, entry: dict) -> dict:
    entries = read(folder)
    entry = {"id": next_id(entries, "n" if entry["kind"] == "nereus" else "l"),
             "added": datetime.now().isoformat(timespec="seconds"), **entry}
    entries.append(entry)
    write(folder, entries)
    return entry


def update(folder: Path, entry_id: str, **changes) -> None:
    with _ADOPT:      # QC nit PR 321: under the same lock as add / remove / adopt
        entries = read(folder)
        for e in entries:
            if e["id"] == entry_id:
                e.update(changes)
        write(folder, entries)


def name_orgs(folder: Path, orgs: list[dict]) -> int:
    """Adopted Nereus entries from imports that never saved the customer's name show its id (Mac check, PR 321):
    once the dashboard's customer list is at hand, those ids become names. Returns how many entries changed."""
    names = {str(o.get("org_id")): str(o.get("name")) for o in orgs if o.get("org_id") and o.get("name")}
    with _ADOPT:
        entries = read(folder)
        n = 0
        for e in entries:
            if e.get("kind") == "nereus" and e.get("org_name") in ("", e.get("org")) and e.get("org") in names:
                e["org_name"] = names[e["org"]]
                n += 1
        if n:
            write(folder, entries)
        return n


def remove(folder: Path, entry_id: str) -> dict | None:
    """Takes the entry off the list, and remembers what it held so `adopt` never brings it back."""
    with _ADOPT:
        entries = read(folder)
        gone = next((e for e in entries if e["id"] == entry_id), None)
        if gone:
            r = _flags(folder).get("removed") or {}
            r = {k: list(r.get(k) or []) for k in ("media", "files", "videos")}
            r["media"] += gone.get("media") or []
            r["files"] += gone.get("files") or []
            r["videos"] += [gone["path"]] if gone["kind"] == "video" else []
            p = path(folder)
            write_json_atomic(p, {**_flags(folder), "removed": r, "entries": [e for e in entries if e["id"] != entry_id]})
        return gone


def nereus_entry(org: str, org_name: str, camera: str, camera_name: str, day_from: str, day_to: str,
                 items: list[dict]) -> dict:
    """An entry from the dashboard's media rows for this customer, camera and span (call 3)."""
    rows = [m for m in items if isinstance(m, dict) and isinstance(m.get("media_id"), str)]
    videos = [m for m in rows if m.get("kind") == "video"]
    return {"kind": "nereus", "org": org, "org_name": org_name, "camera": camera, "camera_name": camera_name,
            "from": day_from, "to": day_to, "media": [m["media_id"] for m in rows],
            "listed_stills": len(rows) - len(videos), "listed_videos": len(videos),
            "listed_bytes": sum(int(m.get("bytes") or 0) for m in rows),
            "listed_video_s": sum(float(m.get("duration_s") or VIDEO_GUESS_S) for m in videos)}


# --- what the page shows -------------------------------------------------------------------------------------------

def size_text(n: int | None) -> str:
    if not n:
        return "–"
    for unit, k in (("GB", 1e9), ("MB", 1e6), ("KB", 1e3)):
        if n >= k:
            v = n / k
            return f"{v:.1f} {unit}" if v < 10 and unit == "GB" else f"{round(v)} {unit}"
    return f"{n} B"


def length_text(s: float | None) -> str:
    if not s:
        return ""
    s = round(s)
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


def minutes_text(s: float) -> str:
    return f"~{max(1, round(s / 60))} min" if s < 5400 else f"~{s / 3600:.1f} h"


def project_rows(conn: sqlite3.Connection) -> tuple[list[tuple], list[tuple]]:
    """(frames: (file, source path, status), videos: (path, duration_s, size_bytes))."""
    return (list(conn.execute("SELECT file, video, status FROM frames")),
            list(conn.execute("SELECT path, duration_s, size_bytes FROM videos")))


KEPT = ("kept", "kept_hand")
IMPORTED = (*KEPT, "rejected")   # UI review PR 320: Add media counts what came in; Review owns the kept count


def views(folder: Path, conn: sqlite3.Connection, jobs: list[dict], every_s: float) -> list[dict]:
    """Every entry with what the tables show: status (and its style), stills, videos, size, length, slice."""
    frames, videos = project_rows(conn)
    by_source: dict[str, list[str]] = {}
    for _file, src, st in frames:
        by_source.setdefault(src or "", []).append(st)
    stem_frames: dict[str, list[str]] = {}
    for src, sts in by_source.items():
        stem_frames.setdefault(Path(src).stem, []).extend(sts)
    video_by_path = {p: (d, b) for p, d, b in videos}
    video_by_stem = {Path(p).stem: (p, d, b) for p, d, b in videos}
    active = [j for j in jobs if j.get("state") in ("queued", "running", "pausing")]
    out = []
    for e in read(folder):
        v = dict(e)
        if e["kind"] == "nereus":
            ids = set(e.get("media") or [])
            stills = sum(st in IMPORTED for i in ids for st in stem_frames.get(i, []))
            here = [i for i in ids if i in stem_frames or i in video_by_stem]
            vids = [video_by_stem[i] for i in ids if i in video_by_stem]
            # QC PR 320: this entry's own Import job (jobs come newest first), never another kind's
            imp = next((j for j in jobs if j.get("kind") == "nereus_import"
                        and (j.get("params") or {}).get("entry") == e["id"]), None)
            unsliced = any(i not in stem_frames for i in ids if i in video_by_stem)
            if imp and imp.get("state") in ("queued", "running", "pausing", "paused"):
                status = "importing"
            elif imp and imp.get("state") == "error" and not here:
                status = "failed"
            elif here and (not unsliced or e.get("adopted")):   # an adopted entry has no span to import again
                status = "imported"
            else:   # not fetched yet, or a video in the project with no stills: Import fetches what is missing, slices
                status = "new"
            v.update(stills=str(stills) if here else str(e.get("listed_stills", 0)),
                     videos=str(len(vids) if here else e.get("listed_videos", 0)),
                     size=size_text(e.get("listed_bytes")),
                     status=status)
        elif e["kind"] == "video":
            sts = by_source.get(e["path"], [])
            d, b = video_by_path.get(e["path"], (e.get("duration_s"), e.get("bytes")))
            slicing = any(e["path"] in ((j.get("params") or {}).get("videos") or []) for j in active
                          if j["kind"] == "slice")
            status = "slicing" if slicing else "sliced" if sts else "waiting"
            v.update(kind_text="video", size=size_text(b), length=length_text(d),
                     stills=str(sum(st in IMPORTED for st in sts)) if sts else f"~{max(1, round((d or 0) / every_s))}",
                     status=status, can_slice=status == "waiting", est_s=(d or 0) / every_s * SLICE_S_PER_STILL)
        else:   # a folder of still images, copied in when it was added
            files = set(e.get("files") or [])
            n = sum(1 for f, _src, st in frames if f in files and st in IMPORTED)
            v.update(kind_text="stills", size=size_text(e.get("bytes")), length="", stills=str(n), status="ready",
                     can_slice=False)
        v["cls"] = {"imported": "st done", "sliced": "st done", "ready": "st done", "importing": "st run",
                    "slicing": "st run"}.get(v["status"], "st")
        out.append(v)
    return out


def import_seconds(entries: list[dict], every_s: float) -> float:
    """What Import costs for these new Nereus entries: the download, then slicing their videos."""
    return sum(e.get("listed_bytes", 0) / IMPORT_BYTES_PER_S
               + IMPORT_S_PER_FILE * (e.get("listed_stills", 0) + e.get("listed_videos", 0))
               + e.get("listed_video_s", 0) / every_s * SLICE_S_PER_STILL for e in entries)


def frames_of(conn: sqlite3.Connection, entry: dict) -> list[str]:
    """The project frames that came from this entry (for leaving them out when the entry is removed)."""
    if entry["kind"] == "nereus":
        ids = set(entry.get("media") or [])
        return [f for f, src in conn.execute("SELECT file, video FROM frames") if Path(src or "").stem in ids]
    if entry["kind"] == "video":
        return [f for (f,) in conn.execute("SELECT file FROM frames WHERE video = ?", (entry["path"],))]
    files = set(entry.get("files") or [])
    return [f for (f,) in conn.execute("SELECT file FROM frames") if f in files]


def adopt(folder: Path, conn: sqlite3.Connection) -> int:
    """Under a lock (two page loads at once). A row removed with × stays removed (QC PR 321): remove() lists what it
    held, and adopt leaves that out."""
    with _ADOPT:
        return _adopt(folder, conn)


def _adopt(folder: Path, conn: sqlite3.Connection) -> int:
    """Media a project got before Annotate (Media Ingest, the old Import from Nereus, Extract): entries for it, so Add
    media and Review list it as they list new media (Mac check of main a8ab490 on Nick's projects). A video gets a
    video entry; still images get one entry per folder; files an Import fetched get one Nereus entry per customer
    and camera, spanning their capture days. Nothing is copied or moved. Returns the number of entries added."""
    from app.stages import nereus_media
    entries = read(folder)
    gone = _flags(folder).get("removed") or {}
    covered = {f for e in entries for f in frames_of(conn, e)} | set(gone.get("files") or [])
    have_videos = {e.get("path") for e in entries if e["kind"] == "video"} | set(gone.get("videos") or [])
    nereus_ids = {i for e in entries if e["kind"] == "nereus" for i in e.get("media") or []} | set(gone.get("media") or [])
    sizes = {p: b for p, b in conn.execute("SELECT path, size_bytes FROM stills")}
    new: list[dict] = []
    clouds: dict[tuple[str, str], dict] = {}

    def cloud(src: str, kind: str, size: int | None) -> bool:
        f = nereus_media.facts(src)
        if f is None:
            return False
        stem = Path(src).stem
        if stem in nereus_ids:
            return True
        org = Path(src).parent.name
        org_name = nereus_media.org_name(src) or org      # the import record's name, else the customer's id
        g = clouds.setdefault((org, f["camera"]), {"kind": "nereus", "org": org, "org_name": org_name, "camera": "",
                                                   "camera_name": f["camera"], "days": set(), "media": [],
                                                   "listed_stills": 0, "listed_videos": 0, "listed_bytes": 0,
                                                   "listed_video_s": 0.0, "adopted": True})
        if stem not in g["media"]:
            g["media"].append(stem)
            g["listed_" + kind] += 1
            g["listed_bytes"] += int(size or 0)
        if f["date"]:
            g["days"].add(f["date"])
        return True

    for p, d, b in conn.execute("SELECT path, duration_s, size_bytes FROM videos ORDER BY path"):
        if p in have_videos or cloud(p, "videos", b):
            continue
        new.append({"kind": "video", "path": p, "name": Path(p).name, "bytes": b, "duration_s": d, "adopted": True})
    folders: dict[str, list[str]] = {}
    for f, src in conn.execute("SELECT file, video FROM frames WHERE timestamp_ms IS NULL ORDER BY file"):
        if f in covered or not src or cloud(src, "stills", sizes.get(src)):
            continue
        folders.setdefault(str(Path(src).parent), []).append(f)
    srcs = dict(conn.execute("SELECT file, video FROM frames WHERE timestamp_ms IS NULL"))
    for d, files in folders.items():
        new.append({"kind": "stills", "path": d, "name": Path(d).name + "/", "files": files,
                    "bytes": sum(int(sizes.get(srcs[f]) or 0) for f in files), "adopted": True})
    for g in clouds.values():
        days = sorted(g.pop("days"))
        new.append({**g, "from": days[0] if days else "", "to": days[-1] if days else ""})
    for e in new:
        add(folder, e)
    return len(new)
