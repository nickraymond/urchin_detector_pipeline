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
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable

from app.cloud import settings
from app.cloud.client import ID, Client, CloudError

RECORD = "nereus_import.json"
CHUNK = 1 << 20
HEIF_BRANDS = (b"heic", b"heix", b"hevc", b"hevx", b"heim", b"heis", b"mif1", b"msf1", b"heif")
# an MP4 video's major brand; other ISO files (AVIF, M4A audio, CR3 raw photos, 3GP) are not taken (QC PR 312)
MP4_BRANDS = (b"isom", b"iso2", b"iso4", b"iso5", b"iso6", b"mp41", b"mp42", b"avc1", b"M4V ", b"MSNV", b"dash")
UNTYPED = "application/octet-stream"      # the dashboard does not know the type: the first bytes decide


def sniff(head: bytes) -> str | None:
    """The content type the first 12 bytes of a file show, for a row listed as application/octet-stream; None when
    they are not a photo or video the app takes. A raw H.264 stream is not guessed: its start code is too common."""
    if head[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if head[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if head[4:8] == b"ftyp":
        brand = head[8:12]
        return ("image/heic" if brand in HEIF_BRANDS else "video/quicktime" if brand == b"qt  " else
                "video/mp4" if brand in MP4_BRANDS else None)
    return None


# content type -> (suffix, the check its first 12 bytes must pass)
KINDS = {
    "image/jpeg": (".jpg", lambda h: h[:3] == b"\xff\xd8\xff"),
    "image/png": (".png", lambda h: h[:8] == b"\x89PNG\r\n\x1a\n"),
    "video/mp4": (".mp4", lambda h: h[4:8] == b"ftyp"),
    "video/quicktime": (".mov", lambda h: h[4:8] in (b"ftyp", b"moov", b"wide", b"free", b"mdat")),
    # a phone's photo; the app works on a JPEG made from it on this machine (D178)
    "image/heic": (".heic", lambda h: h[4:8] == b"ftyp" and h[8:12] in HEIF_BRANDS),
    "image/heif": (".heic", lambda h: h[4:8] == b"ftyp" and h[8:12] in HEIF_BRANDS),
    # a camera's original video: a raw H.264 stream, which begins with a start code (dashboard lead, 2026-12-14; D176)
    "video/h264": (".h264", lambda h: h[:4] == b"\x00\x00\x00\x01" or h[:3] == b"\x00\x00\x01"),
}
HEX64 = re.compile(r"[0-9a-fA-F]{64}")
MAX_REDIRECTS = 3
KEPT = ("media_id", "source", "camera_id", "kind", "content_type", "bytes", "sha256", "captured_at", "lat", "lon", "width",
        "height", "fps", "frame_count", "duration_s")


class _SafeRedirect(urllib.request.HTTPRedirectHandler):
    """A signed link may redirect (no key travels with it), but only a few times and only to an address the app
    would open in the first place: https, or this laptop for the stand-in (QC PR 299, finding 6)."""

    max_redirections = MAX_REDIRECTS

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if link_problem(newurl):
            raise urllib.error.HTTPError(newurl, code, "redirect to an address the app will not open", headers, fp)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_opener = urllib.request.build_opener(_SafeRedirect)


def link_problem(url) -> str | None:
    """Why a signed link is refused, or None. Its query (the signature) is not part of the address check."""
    if not isinstance(url, str) or not url:
        return "it is not a web address"
    return settings.url_problem(url.split("#")[0].split("?")[0])


def row_problem(item: dict) -> str | None:
    """Why a media row from the dashboard cannot be fetched, or None. Checked before anything is opened, so a
    malformed row is one failed file, never a crashed import (QC PR 299, finding 2)."""
    if item.get("content_type") not in KINDS:
        return f"not a kind of file the app takes ({item.get('content_type')!r})"
    size, sha = item.get("bytes"), item.get("sha256")
    if not isinstance(size, int) or isinstance(size, bool) or size < 0:
        return f"its listed size is not a whole number of bytes ({size!r})"
    if sha is not None and not (isinstance(sha, str) and HEX64.fullmatch(sha)):
        return "its listed SHA-256 is not 64 hex characters"
    if problem := link_problem(item.get("url")):
        return f"the dashboard gave a download link the app will not open: {problem}"
    return None


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, dest: Path, size: int, sha256: str | None, head_ok, timeout: float = 60.0) -> None:
    """One signed link into `dest`, through `dest`.part. Raises CloudError and leaves no file when anything is off."""
    if problem := link_problem(url):
        raise CloudError("bad_link", f"The dashboard gave a download link the app will not open: {problem}")
    part = dest.with_name(dest.name + ".part")
    digest, got, head = hashlib.sha256(), 0, b""
    try:
        with _opener.open(urllib.request.Request(url), timeout=timeout) as resp, open(part, "wb") as out:
            while chunk := resp.read(CHUNK):
                got += len(chunk)
                if got > size:
                    break
                head = head if len(head) >= 12 else (head + chunk)[:12]
                digest.update(chunk)
                out.write(chunk)
    except urllib.error.HTTPError as e:
        part.unlink(missing_ok=True)
        if 300 <= e.code < 400:     # not an expired link: asking for a fresh one would not help (QC PR 299 re-check)
            raise CloudError("redirect_refused", f"The download link for {dest.name} redirects ({e.code}) too often or "
                             "to an address the app will not open.", "It was not followed. Tell the dashboard's "
                             "owner which media item it is.", e.code) from None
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


def peek(url: str, timeout: float = 30.0) -> bytes:
    """The first 12 bytes behind a signed link (a Range request; a server that sends the whole file anyway is
    simply not read further)."""
    if problem := link_problem(url):
        raise CloudError("bad_link", f"The dashboard gave a download link the app will not open: {problem}")
    try:
        with _opener.open(urllib.request.Request(url, headers={"Range": "bytes=0-11"}), timeout=timeout) as resp:
            return resp.read(12)
    except urllib.error.HTTPError as e:
        raise CloudError("link_refused", f"A download link answered {e.code}.", "", e.code) from None
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise CloudError("download_failed",
                         f"Reading the start of a file stopped: {getattr(e, 'reason', e)}.") from None


def _typed(client: Client, org_id: str, item: dict, folder: Path, record: dict) -> dict | None:
    """An untyped row with the type its first bytes show, or None when they show nothing the app takes or a
    type that is not the row's kind (an image row never becomes a video). A file typed on an earlier run and
    still in the folder is not asked for again. A refused link gets one fresh one, as a download does."""
    for name, row in record["files"].items():
        if (isinstance(row, dict) and row.get("media_id") == item["media_id"] and row.get("typed_by") == "first bytes"
                and row.get("content_type") in KINDS and (folder / name).is_file()):
            return {**item, "content_type": row["content_type"], "typed_by": "first bytes"}
    try:
        head = peek(item.get("url"))
    except CloudError as e:
        if e.code != "link_refused":
            raise
        item = {**item, "url": client.media_item(org_id, item["media_id"]).get("url")}
        head = peek(item["url"])
    found = sniff(head)
    if not found or (item.get("kind") in ("image", "video") and not found.startswith(item["kind"] + "/")):
        return None
    return {**item, "content_type": found, "typed_by": "first bytes"}


def fetch_media(client: Client, org_id: str, items: list[dict], folder: Path,
                progress: Callable[[int, int, str], None] | None = None) -> dict:
    """Fetch `items` (rows from client.media) into `folder`. Returns the record it also writes there:
    {"org_id", "files": {file name: the item's facts}, "failed": {media_id: why}, "skipped": {media_id: why}}.
    Failed = the app takes this kind of file and could not get it; skipped = not a kind of file the app takes.
    A file whose row lists no SHA-256 is kept on its size and first bytes and marked `"verified": false`."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    record_path = folder / RECORD
    record = _read_record(record_path, org_id)
    record["failed"], record["skipped"] = {}, {}
    for n, item in enumerate(items):
        item = dict(item) if isinstance(item, dict) else {}
        media_id = item.get("media_id")
        if progress:
            progress(n, len(items), str(media_id))
        if not isinstance(media_id, str) or not ID.fullmatch(media_id):
            record["failed"][f"row {n + 1}"] = "its media id is missing or not an id"
            continue
        if item.get("sha256") == "":        # staging lists none (2026-12-15): the same as not listed
            item["sha256"] = None
        listed = item.get("content_type")
        if listed == UNTYPED:
            try:
                item = _typed(client, org_id, item, folder, record)
            except CloudError as e:
                record["failed"][media_id] = str(e)
                continue
            if item is None:
                record["skipped"][media_id] = ("no type listed, and its first bytes are not a photo or video "
                                               "the app takes, or not the kind its row says")
                continue
        elif listed not in KINDS:
            record["skipped"][media_id] = f"not a kind of file the app takes ({listed!r})"
            continue
        if problem := row_problem(item):
            record["failed"][media_id] = problem
            continue
        suffix, head_ok = KINDS[item["content_type"]]      # by content type, never by the upload's own name
        dest = folder / (media_id + suffix)
        if not _already_here(dest, item, record):
            try:
                try:
                    download(item["url"], dest, item["bytes"], item.get("sha256"), head_ok)
                except CloudError as e:
                    if e.code != "link_refused":
                        raise
                    fresh = client.media_item(org_id, media_id)      # the link may have run out: one fresh one
                    if problem := link_problem(fresh.get("url")):
                        raise CloudError("bad_link", f"The fresh download link for {dest.name} will not be opened: "
                                                     f"{problem}.") from None
                    download(fresh["url"], dest, item["bytes"], item.get("sha256"), head_ok)
            except CloudError as e:
                record["failed"][media_id] = str(e)
                continue
        record["files"][dest.name] = {**{k: item.get(k) for k in KEPT if k in item},
                                      "verified": bool(item.get("sha256")),
                                      **({"typed_by": item["typed_by"]} if item.get("typed_by") else {})}
        _write(record_path, record)        # after every file: a stopped import loses nothing it fetched
    _write(record_path, record)
    if progress:
        progress(len(items), len(items), "")
    return record


def _already_here(dest: Path, item: dict, record: dict) -> bool:
    """A file from an earlier run is taken as fetched only if it is still the listed size and, when the dashboard
    lists a SHA-256, still hashes to it (QC PR 299, finding 3). Otherwise it is fetched again."""
    if not (dest.name in record["files"] and dest.is_file() and dest.stat().st_size == item["bytes"]):
        return False
    return not item.get("sha256") or file_sha256(dest) == item["sha256"].lower()


def _read_record(path: Path, org_id: str) -> dict:
    if not path.is_file():
        return {"org_id": org_id, "files": {}}
    try:
        record = json.loads(path.read_text())
        ok = isinstance(record, dict) and isinstance(record.get("files"), dict)
    except (ValueError, OSError):
        ok = False
    if not ok:
        raise CloudError("bad_record", f"{path} cannot be read as an import record.",
                         f"Fix: move {path.name} aside (keep it for a look) and run the import again; files already "
                         "there are checked and fetched again only if they do not match.")
    if record.get("org_id") != org_id:
        raise CloudError("wrong_folder", f"{path.parent} already holds another customer's import.",
                         "Each import folder belongs to one customer; use a new folder.")
    return record


def _write(path: Path, data: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True))
    os.replace(tmp, path)
