"""Build 4, SI bite 2e: convert one waiting upload to its web copy, as a job (D174).

A person uploads a video on the Nereus dashboard; the Mac makes the web copy (D168, `app/cloud/convert.py`). The app
asks the dashboard once a minute for waiting videos (`Poller`) and, when no other job is queued or running, queues
one job for the oldest. One video per job: a training or labeling job queued meanwhile starts as soon as that video
is done. Runs the app cannot see are respected through a PAUSE file or the `auto_convert` switch. The job file
names the staff key file, never the key.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

from app.cloud import convert, settings
from app.cloud.client import Client, CloudError
from app.jobctl import worker as jw

POLL_S = 60.0          # D168: once a minute while the app is open
RETRY_S = 1800.0       # a video that did not end ready is not tried again for 30 minutes (one claim's length)
BUSY = ("queued", "running", "pausing")
PAUSE = "PAUSE"        # an empty file of this name in the work folder holds conversions (QC PR 307)


def workdir(data_dir: Path) -> Path:
    return Path(data_dir) / "nereus_convert"


def pause_file(data_dir: Path) -> Path:
    """A run outside the app's queue (a detached training or labeling script) creates this file to keep the Mac,
    and removes it when done: the same convention as the training chain's PAUSE file."""
    return workdir(data_dir) / PAUSE


def job_params(data_dir: Path, cloud: settings.Cloud, media_id: str) -> dict:
    return {"media_id": media_id, "workdir": str(workdir(data_dir)), "dashboard_url": cloud.dashboard_url,
            "staff_key_file": str(cloud.staff_key_file)}


def main() -> None:
    job = jw.load_job()
    key, problem = settings.read_key(Path(job["staff_key_file"]))
    if problem:
        raise RuntimeError(problem)
    client = Client(job["dashboard_url"], key)
    jw.emit("loaded", seconds=0.0)
    try:
        row = next((r for r in client.conversions() if isinstance(r, dict) and r.get("media_id") == job["media_id"]), None)
    except CloudError as e:
        raise RuntimeError(str(e)) from None
    if row is None:
        jw.emit("done", message=f"{job['media_id']} is no longer waiting; nothing to do")
        return
    folder = Path(job["workdir"])
    folder.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    result = convert.convert_one(client, row, folder)
    if result["state"] != "ready":
        raise RuntimeError(f"{job['media_id']}: {result['state']}. {result['message']}")
    jw.emit("item", i=1, n=1, name=job["media_id"], seconds=round(time.perf_counter() - started, 2))
    jw.emit("done", message=(f"{job['media_id']}: web copy ready, {result['width']} x {result['height']}, "
                             f"{result['frame_count']} frames" + (f"; {result['message']}" if result["message"] else "")))


def convert_kind():
    from app.jobctl import Kind
    return Kind("nereus_convert", module="app.stages.nereus_convert_worker", item="video", pausable=False)


class Poller:
    """Asks the dashboard for waiting videos and queues one conversion when the Mac is free. `tick()` is one round;
    `start()` runs it every `every_s` seconds on a daemon thread, the first round one interval after the start."""

    def __init__(self, jc, data_dir: Path, cloud: settings.Cloud, every_s: float = POLL_S, retry_s: float = RETRY_S):
        self.jc, self.data_dir, self.cloud = jc, Path(data_dir), cloud
        self.every_s, self.retry_s = every_s, retry_s
        self.waiting: list[dict] = []        # what the page shows: media_id, org_id, bytes, uploaded_at
        self.error = ""
        self.held = ""                       # why nothing is queued although videos wait; shown on the page
        self.checked = False
        self._tried: dict[str, float] = {}
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="nereus-convert-poll", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _loop(self) -> None:
        while not self._stop.wait(self.every_s):
            try:
                self.tick()
            except Exception as e:      # the thread must outlive any one bad round
                self.error = f"Could not check for waiting videos: {e}"

    def tick(self) -> int | None:
        """One round. Returns the id of the job it queued, if any."""
        key, problem = settings.read_key(self.cloud.staff_key_file)
        if problem:
            self.error = problem
            return None
        try:
            rows = [r for r in Client(self.cloud.dashboard_url, key).conversions()
                    if isinstance(r, dict) and isinstance(r.get("media_id"), str)]
        except CloudError as e:
            self.error = str(e)
            return None
        self.error, self.checked = "", True
        self.waiting = [{k: r.get(k) for k in ("media_id", "org_id", "bytes", "uploaded_at")} for r in rows]
        self.held = ""
        if not self.cloud.auto_convert:
            self.held = "Conversion is off: auto_convert = false in config.local.toml."
        elif pause_file(self.data_dir).exists():
            self.held = f"Conversion is held while {pause_file(self.data_dir)} exists."
        if self.held or any(j["state"] in BUSY for j in self.jc.list()):
            return None                 # something has the Mac (D168); the next round looks again
        now = time.monotonic()
        for r in rows:
            if now - self._tried.get(r["media_id"], -self.retry_s) >= self.retry_s:
                self._tried[r["media_id"]] = now
                return self.jc.submit("nereus_convert", job_params(self.data_dir, self.cloud, r["media_id"]))
        return None


if __name__ == "__main__":
    jw.run(main)
