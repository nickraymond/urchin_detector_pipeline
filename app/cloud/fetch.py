"""Import's file side (Build 4, SI bite 2a): download a customer's media over the signed links the data API
returned, check every file, and leave them in one local folder with a record of where each came from.

    record = fetch_media(client, org_id, items, folder, progress=lambda done, total, name: ...)

The folder then goes through the app's ordinary ingest (stills or videos from a folder), so nothing after this
knows the files came from the cloud. Files are named by media id, never by any text a user typed. A file is kept
only when its size, its SHA-256 (when the dashboard gave one) and its first bytes all fit; a bad download is
removed and reported, and the files already fetched stay. Running it again fetches only what is missing.

Standard library only. The staff key is never sent to a signed link.
"""

from __future__ import annotations

import hashlib
import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable

from app.cloud import settings
from app.cloud.client import ID, Client, CloudError

RECORD = "nereus_import.json"
CHUNK = 1 << 20
# content type -> (suffix, the check its first 12 bytes must pass)
KINDS = {
    "image/jpeg": (".jpg", lambda h: h[:3] == b"\xff\xd8\xff"),
    "image/png": (".png", lambda h: h[:8] == b"\x89PNG\r\n\x1a\n"),
    "video/mp4": (".mp4", lambda h: h[4:8] == b"ftyp"),
    "video/quicktime": (".mov", lambda h: h[4:8] in (b"ftyp", b"moov", b"wide", b"free", b"mdat")),
}
KEPT = ("media_id", "camera_id", "kind", "content_type", "bytes", "sha256", "captured_at", "lat", "lon", "width",
        "height", "fps", "frame_count", "duration_s")


def download(url: str, dest: Path, size: int, sha256: str | None, head_ok, timeout: float = 60.0) -> None:
    """One signed link into `dest`, through `dest`.part. Raises CloudError and leaves no file when anything is off."""
    if problem := settings.url_problem(url.split("?")[0].split("#")[0]):
        raise CloudError("bad_link", f"The dashboard gave a download link the app will not open: {problem}")
    part = dest.with_name(dest.name + ".part")
    digest, got, head = hashlib.sha256(), 0, b""
    try:
        with urllib.request.urlopen(urllib.request.Request(url), timeout=timeout) as resp, open(part, "wb") as out:
            while chunk := resp.read(CHUNK):
                got += len(chunk)
                if got > size:
                    break
                head = head if len(head) >= 12 else (head + chunk)[:12]
                digest.update(chunk)
                out.write(chunk)
    except urllib.error.HTTPError as e:
        part.unlink(missing_ok=True)
        raise CloudError("link_refused", f"The download link for {dest.name} answered {e.code}.",
                         "Links last an hour; a fresh one is asked for once.", e.code) from None
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        part.unlink(missing_ok=True)
        raise CloudError("download_failed", f"Downloading {dest.name} stopped: {getattr(e, 'reason', e)}.",
                         "Check the connection and the free space, then run the import again; it resumes.") from None
    problem = (f"is {got} bytes, not the {size} the dashboard listed" if got != size else
               "does not match the SHA-256 the dashboard listed" if sha256 and digest.hexdigest() != sha256.lower() else
               "does not start like the kind of file it is listed as" if not head_ok(head) else "")
    if problem:
        part.unlink(missing_ok=True)
        raise CloudError("bad_file", f"{dest.name} {problem}.", "It was not kept. Tell the dashboard's owner which "
                                                                "media item it is; the rest of the import is unaffected.")
    os.replace(part, dest)


def fetch_media(client: Client, org_id: str, items: list[dict], folder: Path,
                progress: Callable[[int, int, str], None] | None = None) -> dict:
    """Fetch `items` (rows from client.media) into `folder`. Returns the record it also writes there:
    {"org_id", "files": {file name: the item's facts}, "failed": {media_id: why}}."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    record_path = folder / RECORD
    record = json.loads(record_path.read_text()) if record_path.is_file() else {"org_id": org_id, "files": {}}
    if record.get("org_id") != org_id:
        raise CloudError("wrong_folder", f"{folder} already holds another customer's import.",
                         "Each import folder belongs to one customer; use a new folder.")
    record["failed"] = {}
    for n, item in enumerate(items):
        media_id, ctype = str(item.get("media_id")), item.get("content_type")
        if progress:
            progress(n, len(items), media_id)
        if not ID.fullmatch(media_id) or ctype not in KINDS or not isinstance(item.get("bytes"), int):
            record["failed"][media_id[:64]] = f"not a file the app takes (content type {ctype!r})"
            continue
        suffix, head_ok = KINDS[ctype]
        dest = folder / (media_id + suffix)
        if not (dest.is_file() and dest.stat().st_size == item["bytes"] and dest.name in record["files"]):
            try:
                try:
                    download(item["url"], dest, item["bytes"], item.get("sha256"), head_ok)
                except CloudError as e:
                    if e.code != "link_refused":
                        raise
                    fresh = client.media_item(org_id, media_id)      # the link may have run out: one fresh one
                    download(fresh["url"], dest, item["bytes"], item.get("sha256"), head_ok)
            except CloudError as e:
                record["failed"][media_id] = str(e)
                continue
        record["files"][dest.name] = {k: item.get(k) for k in KEPT if k in item}
        _write(record_path, record)        # after every file: a stopped import loses nothing it fetched
    _write(record_path, record)
    if progress:
        progress(len(items), len(items), "")
    return record


def _write(path: Path, data: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True))
    os.replace(tmp, path)
