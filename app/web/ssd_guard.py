"""The SSD unplugged while the app runs (Nick, 2026-12-18: "make the ssd unplugged a more visible error since that's
likely to happen again"). Every page then shows one plain screen, "SSD not connected", in place of whatever failed,
and reloads itself until the SSD is back. An error no page handles is written to a log off the SSD, with its
traceback, and shows a page with the error line and a Restart button: a copy of the app that outlived an unplug
keeps old handles on the SSD and fails on every page (2026-12-18, :8795) until it starts again.

Only a data folder or settings file under /Volumes/<name> counts as "on an SSD"; a missing folder elsewhere stays the
existing setup problem on the dashboard."""

from __future__ import annotations

import os
import sys
import threading
import time
import traceback
from pathlib import Path

from app import config

# On the Mac's own disk: ~/NereusData links into the SSD's disk image (2026-12-16), so a log there is gone with it
ERROR_LOG = Path.home() / "Library" / "Logs" / "UrchinDetector" / "app_errors.log"


def volume(p: Path | None) -> Path | None:
    """/Volumes/<name> for a path on an external drive, else None."""
    if p is None:
        return None
    parts = Path(p).expanduser().absolute().parts
    return Path(*parts[:3]) if len(parts) >= 3 and parts[1] == "Volumes" else None


def missing_ssd(config_path: Path) -> dict | None:
    """{volume, path} when the SSD holding the data folder (or the settings file) is not plugged in, else None."""
    cfg = config.load(config_path)
    for p in (cfg.data_dir, cfg.path):
        # the path itself, or where its links lead (~/NereusData links into a disk image on the SSD)
        for v in {volume(p), volume(Path(os.path.realpath(p))) if p is not None else None} - {None}:
            if not v.is_dir():
                return {"volume": v.name, "path": str(p)}
        if p is not None:
            return None   # the data folder (or, without one, the settings file) decides
    return None


def log_error(request_path: str, exc: BaseException, log: Path | None = None) -> Path | None:
    """Append the error and its traceback to the log; None when the log cannot be written (the page still shows)."""
    log = log or ERROR_LOG
    try:
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "a") as f:
            f.write(f"--- {time.strftime('%Y-%m-%d %H:%M:%S')} {request_path}\n")
            f.write("".join(traceback.format_exception(exc)))
        return log
    except OSError:
        return None


def restart_soon(delay: float = 0.5) -> None:
    """Start this process again with the same command line (its open files on the SSD are dropped)."""
    def go():
        os.execv(sys.executable, [sys.executable, *sys.orig_argv[1:]])
    threading.Timer(delay, go).start()
