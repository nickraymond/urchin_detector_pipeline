"""A phone's HEIC / HEIF photo as a JPEG the rest of the app can read (Build 4, SI bite 5a; D178).

Pillow reads no HEIC here and no library is added for it: macOS's own `sips` does the work, and the app runs on
the Mac. On a machine without `sips` the photo is left out with that reason; nothing fails. The original is only
read and stays beside the JPEG.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from PIL import Image

TIMEOUT_S = 120
NO_TOOL = "a HEIC photo, and this machine has no sips (part of macOS) to make a JPEG from it"


class HeicError(Exception):
    pass


def tool() -> str | None:
    return shutil.which("sips")


def to_jpeg(src: Path, dest: Path) -> dict:
    """Make `dest` (a JPEG) from the HEIC `src`, through `dest`.part. Returns {"width", "height"} of the JPEG the
    right way up, as the app shows it: sips keeps a turned photo's EXIF orientation tag and does not turn the
    pixels (measured on the Mac, 2026-12-14). Raises HeicError, leaving no file, when sips is missing, fails or writes no usable image."""
    sips = tool()
    if not sips:
        raise HeicError(NO_TOOL)
    part = dest.with_name(dest.stem + ".part.jpg")       # sips picks the format from the suffix too
    try:
        try:
            done = subprocess.run([sips, "-s", "format", "jpeg", "-s", "formatOptions", "best", str(src),
                                   "--out", str(part)], capture_output=True, text=True, timeout=TIMEOUT_S)
        except (OSError, subprocess.TimeoutExpired) as e:
            raise HeicError(f"sips did not finish on {src.name}: {e}") from None
        if done.returncode != 0 or not part.is_file():
            said = (done.stderr or done.stdout).strip().splitlines()[-1:] or ["no message"]
            raise HeicError(f"sips could not make a JPEG from {src.name}: {said[0][:200]}")
        try:        # trust the file, not the exit code: decode all of it
            with Image.open(part) as im:
                if im.format != "JPEG":
                    raise ValueError(f"it is {im.format}")
                im.load()
                size = im.size
                if im.getexif().get(0x0112) in (5, 6, 7, 8):      # shown turned a quarter: width and height swap
                    size = size[::-1]
        except Exception as e:      # Pillow raises many types for a damaged file
            raise HeicError(f"the JPEG sips made from {src.name} cannot be read: {e}") from None
        part.replace(dest)
        return {"width": size[0], "height": size[1]}
    finally:
        part.unlink(missing_ok=True)
