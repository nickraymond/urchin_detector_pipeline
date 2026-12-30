"""Use for (Annotate step 1, D220; Nick approved the page 2026-12-29 11:51 PM PT): which videos train, validate and test,
chosen at Add media, before labeling.

`annotate/use_for.json` in the project holds the slider ("a", "b", %) and per video {"use": a part of split.PARTS, "hand":
a person chose it, "cut": [[from, to, part], ...] when "use" is "cut"}. The page suggests the parts (web/templates/
_split.js, dsPlace), keeps what a person chose, and saves what it shows; Dataset starts from it. Nothing here touches a
label, a still or a frozen dataset.

A video is known by benchmark.source's key: its path; still images by their folder (Nereus ones by camera and day). A
stretch's from / to are seconds of a video, or places in the folder's stills in name order (`places`). Videos of one
dive get one part, so near-identical scenes never sit on both sides."""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path

from app.annotate import sources
from app.datasets import benchmark
from app.export.splits import _when, site_date
from app.project import write_json_atomic
from app.stages import ingest, nereus_media

FILE = "use_for.json"
USES = ("train", "valid", "test", "cut", "off")
START = (70, 90)
_LOCK = threading.RLock()


class UseError(ValueError):
    pass


def path(folder: Path) -> Path:
    return Path(folder) / "annotate" / FILE


def read(folder: Path) -> dict:
    """{"a", "b", "videos": {key: {"use", "hand", "cut"}}}; the start (70 / 20 / 10, no videos) without the file or when it
    can't be read: the page suggests again, and no label depends on it."""
    try:
        d = json.loads(path(folder).read_text())
        a, b = int(d["a"]), int(d["b"])
        videos = {k: _mark(v) for k, v in d["videos"].items()}
        if 0 < a < b < 100:
            return {"a": a, "b": b, "videos": videos}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    return {"a": START[0], "b": START[1], "videos": {}}


def _mark(v: dict) -> dict:
    use = v["use"]
    if use not in USES:
        raise UseError("Unknown part.")
    out = {"use": use, "hand": bool(v.get("hand"))}
    if use == "cut":
        out["cut"] = stretches(v.get("cut"))
    return out


def stretches(posted) -> list[list]:
    """The stretches of a cut video, checked: in order, never overlapping, each with a part."""
    try:
        got = [[float(x), float(y), str(p)] for x, y, p in posted]
    except (TypeError, ValueError):
        raise UseError("The stretches could not be read. Reload the page.") from None
    at = 0.0
    for x, y, p in got:
        if p not in ("train", "valid", "test") or not at <= x < y < float("inf"):
            raise UseError("The stretches could not be read. Reload the page.")
        at = y
    if not got:
        raise UseError("The stretches could not be read. Reload the page.")
    return got


def part_at(cut: list[list], t: float) -> str:
    """The part of a still at `t` (seconds, or its place): "off" in a gap. The last stretch has no end: a still at the
    very end of a video, or added to a folder later, belongs to it. The same rule is dsAt in _split.js."""
    for i, (x, y, p) in enumerate(cut):
        if x <= t and (t < y or i == len(cut) - 1):
            return p
    return "off"


def places(conn) -> dict[str, float]:
    """{still: its seconds in its video, or its place among its folder's stills}."""
    out: dict[str, float] = {}
    folders: dict[str, list[dict]] = {}
    for f, src, ms in conn.execute("SELECT file, video, timestamp_ms FROM frames"):
        if ms is not None:
            out[f] = ms / 1000
        else:
            folders.setdefault(benchmark.source(src or "", ms)[0], []).append({"file": f, "timestamp_ms": None})
    for files in folders.values():
        for i, r in enumerate(sorted(files, key=_when)):
            out[r["file"]] = float(i)
    return out


def dive(src: str) -> str:
    """The dive a file came from: site and date of its name or folder, else the camera and day of a file Import fetched, else the GoPro recording its chapter belongs to,
    else "" (its own)."""
    got = site_date(src)
    if got:
        return got
    fetched = nereus_media.facts(src)
    if fetched and fetched["camera"] and fetched["date"]:
        return f"{fetched['camera']} {fetched['date']}"
    rec, _chapter = ingest.recording_of(Path(src))
    return str(Path(src).parent / rec) if rec != Path(src).stem else ""


def unfinished(jobs: list[dict]) -> set[str]:
    """The videos a slice job has not finished with: until then their stills say nothing about their length."""
    return {p for j in jobs if j["kind"] == "slice" and j["state"] in ("scheduled", "queued", "running", "pausing", "paused", "interrupted")
            for p in (j.get("params") or {}).get("videos") or []}


def rows(folder: Path, conn, local: list[dict], every_s: float, labeled: set[str], standing: dict,
         slicing: set[str] = frozenset()) -> list[dict]:
    """The page's rows as _split.js reads them, one per file or folder of Add media: i entry id, d dive, m stills, v = it is
    a video, e = the count is an estimate, l length (seconds, or stills), ks its keys, s [[1, 1 = was Test | 2 = was Train]]
    and t [[key, place]] per still, b and w as in split.page_data, h = it has labels: its part stays put.
    `slicing`: videos still being sliced; they count by their length, as before slicing."""
    at = places(conn)
    src_of = {f: (src or "", ms) for f, src, ms, st in conn.execute("SELECT file, video, timestamp_ms, status FROM frames")
              if st in sources.IMPORTED}
    count: dict[str, int] = {}
    for f, src, ms in conn.execute("SELECT file, video, timestamp_ms FROM frames"):
        k = benchmark.source(src or "", ms)[0]
        count[k] = count.get(k, 0) + 1
    by_video: dict[str, list[str]] = {}
    for f, (src, _ms) in src_of.items():
        by_video.setdefault(src, []).append(f)
    out = []
    for e in local:
        video = e["kind"] == "video"
        files = sorted(by_video.get(e["path"], []) if video else [f for f in e.get("files") or [] if f in src_of],
                       key=lambda f: at[f])
        key = {f: benchmark.source(*src_of[f])[0] for f in files}
        keys = [e["path"]] if video else list(dict.fromkeys(key.values()))
        if not keys:
            continue
        seconds, has_labels = float(e.get("duration_s") or 0) if video else 0.0, any(f in labeled for f in files)
        if e.get("path") in slicing:
            files = []
        length = seconds if video else count[keys[0]]
        was = standing["stills"]
        marks = [standing["videos"].get(k) or benchmark_only(standing, k) for k in keys]
        b = next((x for x in marks if x[0] == 2), None) or next((x for x in marks if x[0] == 3), None) or marks[0]
        first = src_of[files[0]][0] if files else e["path"]
        out.append({"i": e["id"], "d": dive(first) or keys[0], "v": video, "l": length, "ks": [[k, count.get(k, 0)] for k in keys],
                    "m": len(files) if files else max(1, round(seconds / every_s)), "e": not files, "every": every_s,
                    "s": [[1, was.get(f, 0)] for f in files], "t": [[keys.index(key[f]), at[f]] for f in files],
                    "b": b[0], "w": b[1], "h": has_labels})
    return out


def benchmark_only(standing: dict, key: str) -> tuple[int, str]:
    """A video with no stills yet: only benchmark.json can say something about it."""
    name = benchmark.norm(benchmark.source(key, 0)[1])
    return (2, "Benchmark") if name in standing["test"] else (1, "") if name in standing["validate"] else (0, "")


def save(folder: Path, body: dict, known: list[dict]) -> dict:
    """What the page shows, saved: {"a", "b", "videos": {key: {"use", "hand", "cut"}}}. `known` = rows(): a video that is
    not on the page is refused, and one that is Test or Off only never gets another part. Marks of videos taken off the
    list go."""
    try:
        a, b = int(body["a"]), int(body["b"])
        videos = {str(k): _mark(v) for k, v in dict(body["videos"]).items()}
    except (KeyError, TypeError, ValueError, AttributeError, OverflowError) as e:
        raise UseError(str(e) if isinstance(e, UseError) else "The split could not be read. Reload the page.") from None
    if not 0 < a < b < 100:
        raise UseError("Each part needs a share.")
    of = {k: r for r in known for k, _n in r["ks"]}
    if set(videos) - set(of):
        raise UseError("The files changed. Reload the page.")
    for k, v in videos.items():
        if of[k]["b"] == 2 and v["use"] not in ("test", "off"):
            raise UseError(f"{Path(k).name} is Test or Off only ({of[k]['w']}).")
    d = {"a": a, "b": b, "videos": videos}
    with _LOCK:
        p = path(folder)
        p.parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(p, d)
    return d
