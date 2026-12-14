"""Web copies of uploaded video, made on this laptop (Build 4, SI bite 2d; D168; calls 7 to 11).

    for result in run_waiting(client, workdir, busy=lambda: False): ...

A person uploads a video on the dashboard; it waits there until this app claims it, downloads the original over
its signed link, converts it with ffmpeg to the one H.264 MP4 the dashboard's player and this app both use,
measures that file, uploads it in parts and reports it done. Every number reported is read from the finished
web copy, never from the original. The original and the web copy are removed from `workdir` afterwards; the
web copy comes back through Import like any other media.

Standard library plus the ffmpeg and ffprobe the app already needs. The staff key is never sent to a signed link.
"""

from __future__ import annotations

import json
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, Iterator

from app.cloud import fetch
from app.cloud.client import ID, Client, CloudError

RENEW_S = 600            # a claim lasts 30 minutes; it is renewed every 10 while ffmpeg runs
PRESET = "slow"
MAX_W, MAX_H = 3840, 2160
# Never wider or taller than 3840 x 2160, never upscaled, and even sides (yuv420p needs them).
SCALE = (f"scale=w='min({MAX_W},iw)':h='min({MAX_H},ih)':force_original_aspect_ratio=decrease:force_divisible_by=2")
PROBE_TIMEOUT_S = 3600   # counting frames decodes the whole file


class ConvertError(Exception):
    """The video itself cannot be converted; `code` and the message go to the dashboard (call 11)."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _last_line(text: str) -> str:
    return (text.strip().splitlines() or ["no message"])[-1][:300]


def facts(path: Path) -> dict:
    """What ffprobe reads from a video file, with every frame counted: width, height, rate (the average frame
    rate as ffprobe's own fraction), fps, frame_count, duration_s, codec, pix_fmt, audio."""
    def probe(*args: str) -> dict:
        try:
            r = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", *args, str(path)],
                               capture_output=True, text=True, timeout=PROBE_TIMEOUT_S)
        except (OSError, subprocess.TimeoutExpired) as e:
            raise ConvertError("ffprobe_failed", f"ffprobe could not run on {path.name}: {e}") from None
        if r.returncode != 0:
            raise ConvertError("unreadable_video", f"ffprobe cannot read {path.name}: {_last_line(r.stderr)}")
        return json.loads(r.stdout or "{}")
    video = probe("-select_streams", "v:0", "-count_frames", "-show_entries",
                  "stream=codec_name,pix_fmt,width,height,avg_frame_rate,nb_read_frames:format=duration")
    stream = (video.get("streams") or [None])[0]
    if not stream:
        raise ConvertError("no_video", f"{path.name} has no video stream.")
    rate = str(stream.get("avg_frame_rate") or "0/0")
    num, _, den = rate.partition("/")
    try:
        fps = float(num) / float(den or 1)
        out = {"width": int(stream["width"]), "height": int(stream["height"]), "rate": rate, "fps": round(fps, 6),
               "frame_count": int(stream["nb_read_frames"]), "duration_s": float(video["format"]["duration"]),
               "codec": stream.get("codec_name", ""), "pix_fmt": stream.get("pix_fmt", "")}
    except (KeyError, ValueError, ZeroDivisionError, TypeError):
        raise ConvertError("unreadable_video", f"ffprobe gave no size, frame rate or frame count for {path.name}.") from None
    if fps <= 0 or out["frame_count"] < 1:
        raise ConvertError("unreadable_video", f"{path.name} has no frames or no frame rate.")
    out["audio"] = bool(probe("-select_streams", "a:0", "-show_entries", "stream=codec_name").get("streams"))
    return out


def ffmpeg_version() -> str:
    try:
        r = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True, timeout=30)
        return (r.stdout.splitlines() or [""])[0].removeprefix("ffmpeg version ").split(" ")[0]
    except (OSError, subprocess.TimeoutExpired):
        return ""


def ffmpeg_args(src: Path, dest: Path, rate: str, fps: float, audio: bool, preset: str = PRESET) -> list[str]:
    """The agreed web copy (dashboard doc 2026-12-14): software x264 CRF 18, 8-bit 4:2:0, the original's frame
    rate made constant, a keyframe at least every second, the index at the front, AAC when there is sound."""
    return ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(src), "-map", "0:v:0",
            *(["-map", "0:a:0", "-c:a", "aac", "-b:a", "128k"] if audio else ["-an"]),
            "-vf", SCALE, "-c:v", "libx264", "-preset", preset, "-crf", "18", "-pix_fmt", "yuv420p",
            "-fps_mode", "cfr", "-r", rate, "-g", str(max(1, int(fps))), "-movflags", "+faststart", str(dest)]


def settings_text(rate: str, fps: float, audio: bool, preset: str = PRESET) -> str:
    return (f"libx264 preset {preset} crf 18 yuv420p cfr {rate} g {max(1, int(fps))} "
            f"max {MAX_W}x{MAX_H} faststart {'aac 128k' if audio else 'no audio'}")


def encode(src: Path, dest: Path, source: dict, renew: Callable[[], None], preset: str = PRESET,
           renew_s: float = RENEW_S) -> dict:
    """Run ffmpeg, calling `renew` every `renew_s` seconds. Returns facts(dest) after checking it is what was asked."""
    cmd = ffmpeg_args(src, dest, source["rate"], source["fps"], source["audio"], preset)
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    except OSError as e:
        raise ConvertError("ffmpeg_failed", f"ffmpeg could not start: {e}") from None
    due = time.monotonic() + renew_s
    try:
        while proc.poll() is None:
            time.sleep(0.2)
            if time.monotonic() >= due:
                renew()
                due = time.monotonic() + renew_s
    except BaseException:       # a lost claim, Ctrl-C: ffmpeg must not run on
        proc.kill()
        proc.wait()
        dest.unlink(missing_ok=True)
        raise
    err = proc.stderr.read() if proc.stderr else ""
    if proc.returncode != 0 or not dest.exists():
        dest.unlink(missing_ok=True)
        raise ConvertError("ffmpeg_failed", f"ffmpeg stopped on {src.name}: {_last_line(err)}")
    made = facts(dest)
    wrong = ("is not H.264" if made["codec"] != "h264" else "is not 8-bit 4:2:0" if made["pix_fmt"] != "yuv420p" else
             "is larger than 3840 x 2160" if made["width"] > MAX_W or made["height"] > MAX_H else "")
    if wrong:
        dest.unlink(missing_ok=True)
        raise ConvertError("bad_web_copy", f"The web copy of {src.name} {wrong}.")
    return made


def upload_parts(path: Path, links: dict, timeout: float = 600.0) -> list[dict]:
    """PUT the file to its part links (call 9's answer). Returns [{part_number, etag}] for call 10."""
    size, part_bytes, parts = path.stat().st_size, links.get("part_bytes"), links.get("parts")
    if (not isinstance(part_bytes, int) or isinstance(part_bytes, bool) or part_bytes < 1 or not isinstance(parts, list)
            or not all(isinstance(p, dict) for p in parts)
            or sorted(p.get("part_number") for p in parts if isinstance(p.get("part_number"), int)) != list(range(1, -(-size // part_bytes) + 1))):
        raise CloudError("bad_answer", "The dashboard's upload links do not cover the web copy part by part.",
                         "Its answer must hold part_bytes and one {part_number, url} per part.")
    done = []
    with open(path, "rb") as f:
        for p in sorted(parts, key=lambda p: p["part_number"]):
            if problem := fetch.link_problem(p.get("url")):
                raise CloudError("bad_link", f"The dashboard gave an upload link the app will not open: {problem}")
            f.seek((p["part_number"] - 1) * part_bytes)
            data = f.read(part_bytes)
            req = urllib.request.Request(p["url"], data=data, method="PUT")
            try:
                with fetch._opener.open(req, timeout=timeout) as resp:
                    etag = resp.headers.get("ETag")
            except urllib.error.HTTPError as e:
                raise CloudError("link_refused", f"Upload link {p['part_number']} answered {e.code}.",
                                 "Links last an hour; fresh ones are asked for once.", e.code) from None
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                raise CloudError("upload_failed", f"Uploading part {p['part_number']} stopped: {getattr(e, 'reason', e)}.",
                                 "Check the connection; the video is offered again when its claim runs out.") from None
            if not etag:
                raise CloudError("bad_answer", f"Upload link {p['part_number']} gave no ETag.")
            done.append({"part_number": p["part_number"], "etag": etag})
    return done


def convert_one(client: Client, row: dict, workdir: Path, preset: str = PRESET, renew_s: float = RENEW_S) -> dict:
    """One waiting video (a row of call 7) from claim to ready. Returns {"media_id", "state", "message"} with state
    ready, failed (told to the dashboard), lost_claim, or stopped (the claim is left to run out and the video
    is offered again)."""
    media_id = row.get("media_id") if isinstance(row, dict) else None
    if not isinstance(media_id, str) or not ID.fullmatch(media_id):
        return {"media_id": str(media_id), "state": "stopped", "message": "The dashboard listed a video with no usable id."}
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    original, web = None, workdir / f"{media_id}.web.mp4"
    lease_id = None
    try:
        lease = client.claim_conversion(media_id)
        lease_id = lease.get("lease_id")
        if not isinstance(lease_id, str) or not lease_id:
            raise CloudError("bad_answer", "The dashboard's claim answer has no lease_id.")
        renew = lambda: client.claim_conversion(media_id, lease_id)     # noqa: E731
        try:
            kind = fetch.KINDS.get(row.get("content_type"))
            if kind is None or not row.get("content_type", "").startswith("video/"):
                raise ConvertError("unsupported_type", f"{row.get('content_type')!r} is not a video type this app converts.")
            item = {**row, "url": lease.get("original_url")}
            if problem := fetch.row_problem(item):
                raise CloudError("bad_row", f"The dashboard's row for {media_id} cannot be fetched: {problem}.")
            original = workdir / f"{media_id}.original{kind[0]}"
            fetch.download(item["url"], original, row["bytes"], row.get("sha256"), kind[1], timeout=600.0)
            renew()
            source = facts(original)
            made = encode(original, web, source, renew, preset, renew_s)
            renew()
            links = client.web_copy_links(media_id, lease_id, web.stat().st_size, fetch.file_sha256(web))
            try:
                parts = upload_parts(web, links)
            except CloudError as e:
                if e.code != "link_refused":
                    raise
                links = client.web_copy_links(media_id, lease_id, web.stat().st_size, fetch.file_sha256(web))
                parts = upload_parts(web, links)        # the links may have run out: one fresh set
            measured = {k: made[k] for k in ("width", "height", "fps", "frame_count", "duration_s")}
            measured["converter"] = {"ffmpeg": ffmpeg_version(),
                                     "settings": settings_text(source["rate"], source["fps"], source["audio"], preset)}
            client.complete_conversion(media_id, lease_id, parts, measured)
            return {"media_id": media_id, "state": "ready", "message": "", **measured}
        except ConvertError as e:
            client.fail_conversion(media_id, lease_id, e.code, str(e))
            return {"media_id": media_id, "state": "failed", "message": str(e)}
    except CloudError as e:
        state = "lost_claim" if e.status == 409 else "stopped"
        return {"media_id": media_id, "state": state, "message": str(e)}
    finally:
        for f in (original, web):
            if f is not None:
                f.unlink(missing_ok=True)
                f.with_name(f.name + ".part").unlink(missing_ok=True)


def run_waiting(client: Client, workdir: Path, busy: Callable[[], bool] = lambda: False,
                preset: str = PRESET) -> Iterator[dict]:
    """Convert every waiting video, oldest first, one at a time. Nothing starts while `busy()` is true: a training
    or labeling job has the Mac (D168). Yields one result per video tried."""
    for row in list(client.conversions()):
        if busy():
            return
        yield convert_one(client, row, workdir, preset)
