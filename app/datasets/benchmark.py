"""The benchmark's videos (D216; QC PR 351): <data folder>/benchmark.json {"test": [video names], "validate": [video
names]}. A "test" video never trains anything: its stills are Test in every dataset, whatever page or job makes it
(versions.plan and combine.plan ask `held`). Names go with or without their ending; space and _ are the same.

A file that can't be read stops every dataset, so a mistake in it never turns a benchmark video into an ordinary one."""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path

from app import project
from app.stages import nereus_media

FILE = "benchmark.json"


class BenchmarkError(ValueError):
    pass


def norm(name: str) -> str:
    """A video's name as benchmark.json compares it: no ending (.mov, .MP4 ...), space = _, any case."""
    return re.sub(r"[\s_]+", "_", re.sub(r"\.(mp4|mov|m4v|avi|mkv|mts)$", "", str(name).strip(), flags=re.I)).lower()


def read(data_dir: Path) -> dict[str, dict[str, str]] | None:
    """{"test": {compared name: name as written}, "validate": ...}; None without the file; BenchmarkError when it can't be
    used, so a mistake in it never turns a benchmark video into an ordinary one."""
    try:
        d = json.loads((Path(data_dir) / FILE).read_text())
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        raise BenchmarkError(f"{FILE} can't be read. Fix it first.") from None
    if not isinstance(d, dict) or not d or set(d) - {"test", "validate"} or not all(
            isinstance(v, list) and all(isinstance(n, str) and n.strip() for n in v) for v in d.values()):
        raise BenchmarkError(f'{FILE} must be {{"test": [video names], "validate": [video names]}}. Fix it first.')
    return {k: {norm(n): n for n in d.get(k) or []} for k in ("test", "validate")}


def source(path: str, ms: int | None) -> tuple[str, str]:
    """(key, name) of the video a still came from; still images go by camera and day, else by folder."""
    p = Path(path)
    if ms is not None or not path:
        return path or "stills", p.stem or "stills"
    f = nereus_media.facts(path)
    if f and f["camera"]:
        name = f"{f['camera']} {f['date']}".strip()
        return name, name
    return str(p.parent), p.parent.name or "stills"


def note(data_dir: Path) -> str:
    """What the page says about benchmark.json; "" when it is there and every name is a video of some project."""
    known = read(data_dir)
    if known is None:
        return f"No {FILE}: no benchmark video is held back."
    have: set[str] = set()
    for name in project.list_projects(data_dir):
        try:
            c = sqlite3.connect(f"file:{project.project_path(data_dir, name) / 'state.sqlite'}?mode=ro", uri=True)
            try:
                have |= {norm(Path(v).name) for (v,) in c.execute("SELECT path FROM videos")}
                have |= {norm(source(v or "", ms)[1]) for v, ms in c.execute(
                    "SELECT video, max(timestamp_ms) FROM frames GROUP BY video")}
            finally:
                c.close()
        except sqlite3.Error:
            continue
    lost = [n for k in known for x, n in known[k].items() if x not in have]
    return f"{FILE} names no video here: {', '.join(lost)}" if lost else ""


def held(data_dir: Path, rows: list[dict]) -> dict[str, str]:
    """{still: its video's name} of the benchmark's Test videos, from a frame_metrics.csv's rows."""
    test = (read(data_dir) or {}).get("test")
    named = {r["frame"]: source(r["source"], int(float(r["timestamp_ms"])) if r.get("timestamp_ms") else None)[1]
             for r in rows} if test else {}
    return {f: n for f, n in named.items() if norm(n) in test}
