"""Slice videos into stills (Annotate step 1, D182): `python -m app.annotate.slice_worker <job.json>`.

Per video, one still every `every_s` seconds (the project's seconds_between_samples), full size from the original
(read only, extract.grab), then the project's blur and near-duplicate filters on that video's stills alone. Unlike
the Extract job, a slice never touches another video's frames, so videos can be sliced one at a time. A still already
in the project is not decoded again (resume); Pause stops before the next still.

job: {"folder", "videos": [path, ...], "nereus_media": [media_id, ...]} (Nereus videos are found after their Import
ran, by the media id in their file name).
"""

from __future__ import annotations

import importlib
import os
import time
from pathlib import Path

from app import db
from app.jobctl import worker as jw
from app.stages import extract


def videos_of(conn, job: dict) -> list[dict]:
    want, ids = set(job.get("videos") or []), set(job.get("nereus_media") or [])
    rows = conn.execute("SELECT path, path_code, duration_s FROM videos ORDER BY path").fetchall()
    return [{"path": p, "path_code": c, "duration_s": d} for p, c, d in rows if p in want or Path(p).stem in ids]


def plan(videos: list[dict], every_s: float) -> list[tuple[dict, float]]:
    return [(v, t) for v in videos for t in extract._times(0.0, float(v["duration_s"] or 0.0), every_s)]


def filter_video(conn, folder: Path, video_path: str, blur_percent: float, duplicate_distance: int) -> None:
    """The saved filters on one video's stills (extract.filter_frames, which works per video anyway)."""
    rows = [r for r in extract.frame_rows(conn) if r["video"] == video_path]
    for file, st in extract.filter_frames(rows, blur_percent, duplicate_distance)["status"].items():
        extract.move_home(folder, file, st)
        conn.execute("UPDATE frames SET status = ? WHERE file = ?", (st, file))
    conn.commit()


def run(job: dict, should_pause=lambda: False, on_item=lambda i, n, name, made: None) -> int | None:
    folder = Path(job["folder"])
    every = float(job.get("every_s") or 2.0)
    blur, dup = extract.saved_filters(folder)
    out = extract.frames_dir(folder)
    out.mkdir(parents=True, exist_ok=True)
    conn = db.connect(folder / "state.sqlite")
    try:
        vids = videos_of(conn, job)
        todo = plan(vids, every)
        have = {f for (f,) in conn.execute("SELECT file FROM frames")}
        new, last_video = 0, None
        for i, (v, t) in enumerate(todo):
            if last_video is not None and v["path"] != last_video:
                filter_video(conn, folder, last_video, blur, dup)
            last_video = v["path"]
            if should_pause():
                return None
            name = extract.frame_name(v["path"], v["path_code"], t)
            made = False
            if name not in have:
                if not Path(v["path"]).is_file():
                    raise FileNotFoundError(f"Video not found: {v['path']}. Plug in the SSD and press Slice again; "
                                            "finished stills are kept.")
                im = extract.grab(v["path"], t)
                tmp = out / (name + ".tmp")
                im.save(tmp, format="JPEG", quality=extract.JPEG_QUALITY)
                os.replace(tmp, out / name)
                conn.execute("INSERT OR REPLACE INTO frames (file, video, timestamp_ms, blur_score, hash, status) "
                             "VALUES (?, ?, ?, ?, ?, 'kept')",
                             (name, v["path"], round(t * 1000), extract.blur_score(im), extract.dhash(im)))
                conn.commit()
                have.add(name)
                new, made = new + 1, True
            on_item(i + 1, len(todo), name, made)
        if last_video is not None:
            filter_video(conn, folder, last_video, blur, dup)
        return new
    finally:
        conn.close()


def use_grab_hook(job: dict) -> None:
    if job.get("grab_hook"):                     # tests only
        module, fn = job["grab_hook"].split(":")
        extract.grab = getattr(importlib.import_module(module), fn)(extract.grab, job)


def run_with_events(job: dict, ctl) -> int | None:
    """run() with an "item" event per still (also used by the Nereus import job for its own videos)."""
    use_grab_hook(job)
    last = [time.perf_counter()]

    def item(i: int, n: int, name: str, made: bool) -> None:
        now = time.perf_counter()
        extra = {"seconds": round(now - last[0], 2)} if made else {"skipped": True}
        last[0] = now
        jw.emit("item", i=i, n=n, name=name, new=made, **extra)
        if made:
            jw.rest(ctl, job)

    return run(job, ctl.pause_requested, item)


def main() -> None:
    job = jw.load_job()
    ctl = jw.listen()
    jw.emit("loaded", seconds=0.0)
    new = run_with_events(job, ctl)
    if new is None:
        jw.emit("paused")
        return
    jw.emit("done", message=f"{new} new stills")


def slice_kind():
    from app.jobctl import Kind
    return Kind("slice", module="app.annotate.slice_worker", item="still")


if __name__ == "__main__":
    jw.run(main)
