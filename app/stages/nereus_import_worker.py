"""Import from Nereus as a job (Build 4, SI bite 2b): `python -m app.stages.nereus_import_worker <job.json>`.

Lists a customer's media on the dashboard, downloads the files over their signed links into the customer's
import folder in the data folder (app/cloud/fetch.py: checked, resumable), then adds them to the project through
the ordinary add-from-folder steps, so nothing after this knows they came from the cloud. A camera video is not
imported: its link is the dashboard's small browser copy (about 480 x 270), too small to label (D168, QC PR 301).
The job file names the staff key's file, never the key.
"""

from __future__ import annotations

import time
from pathlib import Path

from app import db
from app.cloud import fetch, settings
from app.cloud.client import ID, Client, CloudError
from app.jobctl import worker as jw
from app.stages import extract, ingest


def import_dir(data_dir: Path, org_id: str) -> Path:
    """One folder per customer, in the data folder: <data>/nereus_imports/<org_id>/."""
    if not ID.fullmatch(org_id):
        raise ValueError(f"{org_id!r} is not a customer id")
    return Path(data_dir) / "nereus_imports" / org_id


def job_params(folder: Path, data_dir: Path, cloud: settings.Cloud, org_id: str, camera_id: str = "",
               time_from: str = "", time_to: str = "") -> dict:
    return {"folder": str(folder), "import_dir": str(import_dir(data_dir, org_id)), "org_id": org_id,
            "camera_id": camera_id or None, "from": time_from or None, "to": time_to or None,
            "dashboard_url": cloud.dashboard_url, "staff_key_file": str(cloud.staff_key_file)}


def count(n: int, thing: str) -> str:
    return f"{n} {thing}" + ("" if n == 1 else "s")


def wanted(items: list[dict]) -> tuple[list[dict], int]:
    """(the rows to fetch, how many camera videos were left out)."""
    keep = [m for m in items if not (isinstance(m, dict) and m.get("kind") == "video" and m.get("source") != "upload")]
    return keep, len(items) - len(keep)


def main() -> None:
    job = jw.load_job()
    ctl = jw.listen()
    key, problem = settings.read_key(Path(job["staff_key_file"]))
    if problem:
        raise RuntimeError(problem)
    client = Client(job["dashboard_url"], key)
    jw.emit("loaded", seconds=0.0)
    try:
        items, small = wanted(list(client.media(job["org_id"], camera_id=job.get("camera_id"),
                                                time_from=job.get("from"), time_to=job.get("to"))))
    except CloudError as e:
        raise RuntimeError(str(e)) from None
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
        raise RuntimeError(str(e)) from None
    if items:
        jw.emit("item", i=len(items), n=len(items), name="adding to the project", seconds=0.0)
    conn = db.connect(folder / "state.sqlite")
    try:
        # Only what this run asked for: the folder is shared by every import of this customer (D173), and another
        # camera's or another week's files must not ride along (QC PR 306).
        ids = {m.get("media_id") for m in items if isinstance(m, dict)}
        mine = {dest / name for name in record["files"] if Path(name).stem in ids}
        stills = ingest.add_stills(conn, dest, extract.frames_dir(folder), only=mine) if mine else {"added": 0}
        videos = ingest.add(conn, [v for v in ingest.scan(dest) if v.path in mine]) if mine else 0
        conn.commit()
    finally:
        conn.close()
    failed = len(record["failed"])
    jw.emit("done", message=(f"{count(stills['added'], 'new still image')} and {count(videos, 'new video')} imported"
                             + (f"; {failed} could not be fetched (see {dest / fetch.RECORD})" if failed else "")
                             + (f"; {count(small, 'camera video')} left out (only a small browser copy exists)"
                                if small else "")))


def import_kind():
    from app.jobctl import Kind
    return Kind("nereus_import", module="app.stages.nereus_import_worker", item="file")


if __name__ == "__main__":
    jw.run(main)
