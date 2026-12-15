"""Import from Nereus as a job (Build 4, SI bite 2b): `python -m app.stages.nereus_import_worker <job.json>`.

Lists a customer's media on the dashboard, downloads the files over their signed links into the customer's
import folder in the data folder (app/cloud/fetch.py: checked, resumable), then adds them to the project through
the ordinary add-from-folder steps, so nothing after this knows they came from the cloud. A camera's video
arrives as its original raw H.264 stream; the job puts it in an MP4 beside it, frame for frame, and the project
works on that MP4 (D176). A phone's HEIC photo gets a JPEG beside it the same way (D178).
The job file names the staff key's file, never the key.
"""

from __future__ import annotations

import time
from pathlib import Path

from app import db
from app.cloud import convert, fetch, settings
from app.cloud.client import ID, Client, CloudError
from app.jobctl import worker as jw
from app.stages import extract, heic, ingest


def import_dir(data_dir: Path, org_id: str) -> Path:
    """One folder per customer, in the data folder: <data>/nereus_imports/<org_id>/."""
    if not ID.fullmatch(org_id):
        raise ValueError(f"{org_id!r} is not a customer id")
    return Path(data_dir) / "nereus_imports" / org_id


def job_params(folder: Path, data_dir: Path, cloud: settings.Cloud, org_id: str, camera_id: str = "",
               time_from: str = "", time_to: str = "") -> dict:
    return {"folder": str(folder), "import_dir": str(import_dir(data_dir, org_id)), "org_id": org_id,
            "camera_id": camera_id or None, "from": time_from or None, "to": time_to or None,
            "thumbs_dir": str(Path(data_dir) / "thumbs"),
            "dashboard_url": cloud.dashboard_url, "staff_key_file": str(cloud.staff_key_file)}


def count(n: int, thing: str) -> str:
    return f"{n} {thing}" + ("" if n == 1 else "s")


def wrap_camera_videos(dest: Path, record: dict, ids: set) -> int:
    """Each raw H.264 stream this run fetched gets an MP4 beside it (`convert.wrap_h264`), listed in the record
    under the MP4's name with what was measured, so Publish can place its frames (D170). Returns how many were
    made now; one that cannot be wrapped is recorded as failed and the rest go on."""
    made = 0
    for name in sorted(record["files"]):
        raw = dest / name
        if raw.suffix != ".h264" or raw.stem not in ids:
            continue
        mp4, row = raw.with_suffix(".mp4"), record["files"][name]
        if mp4.name in record["files"] and mp4.is_file():
            continue
        try:
            got = convert.wrap_h264(raw, mp4, row.get("fps"))
        except convert.ConvertError as e:
            record["failed"][raw.stem] = str(e)
            continue
        # the MP4's own size and SHA-256; the raw stream's stay on its own row (Nick's Mac test, 2026-12-14)
        record["files"][mp4.name] = {**row, "content_type": "video/mp4", "bytes": mp4.stat().st_size,
                                     "sha256": fetch.file_sha256(mp4), "made_from": name, "how": got["how"],
                                     "fps_assumed": got["fps_assumed"],
                                     **{k: got[k] for k in ("width", "height", "fps", "frame_count", "duration_s")}}
        made += 1
    fetch._write(dest / fetch.RECORD, record)
    return made


def convert_heic_photos(dest: Path, record: dict, ids: set) -> int:
    """Each HEIC photo this run fetched gets a JPEG beside it (`heic.to_jpeg`), listed in the record under the
    JPEG's name with the photo's media id, so the project and Publish work on the JPEG (D178). On a machine
    that cannot convert, the photos are listed as skipped; one that fails to convert is recorded as failed."""
    made = 0
    for name in sorted(record["files"]):
        src = dest / name
        if src.suffix != ".heic" or src.stem not in ids:
            continue
        jpg, row = src.with_suffix(".jpg"), record["files"][name]
        if jpg.name in record["files"] and jpg.is_file():
            continue
        if not heic.tool():
            record["skipped"][src.stem] = heic.NO_TOOL
            continue
        try:
            got = heic.to_jpeg(src, jpg)
        except heic.HeicError as e:
            record["failed"][src.stem] = str(e)
            continue
        record["files"][jpg.name] = {**row, "content_type": "image/jpeg", "bytes": jpg.stat().st_size,
                                     "sha256": fetch.file_sha256(jpg), "made_from": name, "how": "sips", **got}
        made += 1
    fetch._write(dest / fetch.RECORD, record)
    return made


def main() -> None:
    job = jw.load_job()
    ctl = jw.listen()
    key, problem = settings.read_key(Path(job["staff_key_file"]))
    if problem:
        jw.fail(problem)
    client = Client(job["dashboard_url"], key)
    jw.emit("loaded", seconds=0.0)
    try:
        items = list(client.media(job["org_id"], camera_id=job.get("camera_id"),
                                  time_from=job.get("from"), time_to=job.get("to")))
    except CloudError as e:
        jw.fail(str(e))
    last = [time.perf_counter()]

    class Paused(Exception):
        pass

    def progress(i: int, n: int, name: str) -> None:
        if i:       # called before each file: the one before it is done
            now = time.perf_counter()
            jw.emit("item", i=i, n=n, name=name, seconds=round(now - last[0], 2))
            last[0] = now
        if ctl.pause_requested():
            raise Paused

    folder, dest = Path(job["folder"]), Path(job["import_dir"])
    try:
        record = fetch.fetch_media(client, job["org_id"], items, dest, progress)
    except Paused:
        jw.emit("paused")       # files fetched so far are kept; Resume fetches the rest
        return
    except CloudError as e:
        jw.fail(str(e))
    if items:
        jw.emit("item", i=len(items), n=len(items), name="adding to the project", seconds=0.0)
    ids = {m.get("media_id") for m in items if isinstance(m, dict)}
    try:        # camera names, so pages can say "Pier camera" beside a file named by its media id
        record["cameras"] = {**(record.get("cameras") or {}),
                             **{str(c["camera_id"]): str(c.get("name") or c["camera_id"])
                                for c in client.cameras(job["org_id"]) if isinstance(c, dict) and "camera_id" in c}}
    except CloudError:
        pass    # the names are a nicety; the import does not fail for them
    try:        # the customer's name, so Annotate can name media from an older project by it (QC PR 321)
        record["org_name"] = next((str(o.get("name")) for o in client.orgs()
                                   if isinstance(o, dict) and o.get("org_id") == job["org_id"] and o.get("name")),
                                  record.get("org_name") or "")
    except CloudError:
        pass
    fetch._write(dest / fetch.RECORD, record)
    wrap_camera_videos(dest, record, ids)
    convert_heic_photos(dest, record, ids)
    conn = db.connect(folder / "state.sqlite")
    try:
        # Only what this run asked for: the folder is shared by every import of this customer (D173), and another
        # camera's or another week's files must not ride along (QC PR 306).
        mine = {dest / name for name in record["files"] if Path(name).stem in ids}
        stills = ingest.add_stills(conn, dest, extract.frames_dir(folder), only=mine) if mine else {"added": 0}
        found = [v for v in ingest.scan(dest) if v.path in mine] if mine else []
        videos = ingest.add(conn, found)
        if job.get("thumbs_dir"):       # the picture the pages show beside a video; the folder picker makes it
            for v in found:             # for videos it lists, and these never pass through it
                ingest.thumbnail(v, Path(job["thumbs_dir"]))
        conn.commit()
    finally:
        conn.close()
    sliced = ""
    if job.get("slice") and found:   # Annotate (D182, QC PR 320): this import's videos into stills, in this job
        from app.annotate import slice_worker
        new = slice_worker.run_with_events({**job["slice"], "folder": str(folder),
                                            "videos": [str(v.path) for v in found]}, ctl)
        if new is None:
            jw.emit("paused")   # Resume fetches nothing new and slices the stills still missing
            return
        sliced = f"; {count(new, 'still')} sliced"
    failed, skipped = len(record["failed"]), len(record.get("skipped") or {})
    jw.emit("done", message=(f"{count(stills['added'], 'new still image')} and {count(videos, 'new video')} imported"
                             + sliced
                             + (f"; {count(skipped, 'file')} left out as not a kind the app takes" if skipped else "")
                             + (f"; {failed} could not be fetched or read" if failed else "")
                             + (f" (see {dest / fetch.RECORD})" if failed or skipped else "")))


def import_kind():
    from app.jobctl import Kind
    return Kind("nereus_import", module="app.stages.nereus_import_worker", item="file")


if __name__ == "__main__":
    jw.run(main)
