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
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, Iterator

from app.cloud import fetch, settings
from app.cloud.client import ID, Client, CloudError

RENEW_S = 600            # a claim lasts 30 minutes; it is renewed every 10 while ffmpeg runs
PRESET = "slow"
LONG, SHORT = 3840, 2160
# The original's resolution, up to 3840 x 2160 for a landscape picture and 2160 x 3840 for a portrait one (iw and
# ih are the picture after ffmpeg has applied its rotation). Never upscaled; even sides (yuv420p needs them).
SCALE = (f"scale=w='if(gte(iw,ih),min({LONG},iw),min({SHORT},iw))':h='if(gte(iw,ih),min({SHORT},ih),min({LONG},ih))'"
         ":force_original_aspect_ratio=decrease:force_divisible_by=2"
         # Limited ("tv") range out: GoPro and rig clips are full range (yuvj420p), and ffmpeg 8 keeps that through
         # -pix_fmt yuv420p, which browsers then show too dark or too flat (bite 2e, 2026-12-14).
         ":out_range=tv")
HDR_TRANSFERS = ("smpte2084", "arib-std-b67")      # PQ and HLG
PROBE_TIMEOUT_S = 3600   # counting frames decodes the whole file
ENCODE_MIN_S, ENCODE_PER_S = 3600, 120      # ffmpeg is stopped after an hour, or 2 minutes per second of video
LOCAL_ONLY = ("-protocol_whitelist", "file")    # a crafted upload cannot make ffmpeg or ffprobe open an address
FREE_FACTOR, FREE_EXTRA = 4, 1 << 30        # room for the original and its web copy, and 1 GiB to spare
MISMATCH = 0.01                             # frame counts more than 1 % apart are flagged


ABS_PATH = re.compile(r"(?<![\w.])~?/(?:[^\s:'\"/]+/)*([^\s:'\"/]*)")


def no_paths(text: str, roots: tuple = ()) -> str:
    """`text` with every known folder (`roots`, the home folder) taken out whole, then any other folder path cut to
    its last part. A failure's message goes to the dashboard, and a path on this Mac can hold the login name
    (Nick, 2026-12-14; D180). The known folders go first because the cut stops at a space: a drive may be named
    "Nick R SSD" (QC PR 315)."""
    known = {str(r) for root in (*roots, Path.home()) for r in (Path(root), Path(root).resolve())}
    for root in sorted(known, key=len, reverse=True):
        if len(root) > 1:
            text = text.replace(root + "/", "").replace(root, "(folder)")
    return ABS_PATH.sub(lambda m: m.group(1) or "(folder)", text)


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
            r = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", *LOCAL_ONLY, *args, str(path)],
                               capture_output=True, text=True, timeout=PROBE_TIMEOUT_S)
        except (OSError, subprocess.TimeoutExpired) as e:
            raise ConvertError("ffprobe_failed", f"ffprobe could not run on {path.name}: {e}") from None
        if r.returncode != 0:
            raise ConvertError("unreadable_video", f"ffprobe cannot read {path.name}: {_last_line(r.stderr)}")
        return json.loads(r.stdout or "{}")
    video = probe("-select_streams", "v:0", "-count_frames", "-show_entries",
                  "stream=codec_name,pix_fmt,color_range,color_transfer,width,height,avg_frame_rate,nb_read_frames"
                  ":format=duration")
    stream = (video.get("streams") or [None])[0]
    if not stream:
        raise ConvertError("no_video", f"{path.name} has no video stream.")
    rate = str(stream.get("avg_frame_rate") or "0/0")
    num, _, den = rate.partition("/")
    try:
        fps = float(num) / float(den or 1)
        out = {"width": int(stream["width"]), "height": int(stream["height"]), "rate": rate, "fps": round(fps, 6),
               "frame_count": int(stream["nb_read_frames"]), "duration_s": float(video["format"]["duration"]),
               "codec": stream.get("codec_name", ""), "pix_fmt": stream.get("pix_fmt", ""),
               "color_range": stream.get("color_range", ""), "color_transfer": stream.get("color_transfer", "")}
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


# HDR (PQ or HLG, as phones record by default) to standard video: to linear light, to BT.709 primaries, tone-mapped
# (hable), then BT.709 limited range (D177). Needs ffmpeg built with zimg (the zscale filter).
TONEMAP = ("zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,tonemap=tonemap=hable:desat=0,"
           "zscale=t=bt709:m=bt709:r=tv,format=yuv420p")
SDR_TAGS = ("-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709")


def can_tonemap() -> bool:
    try:
        r = subprocess.run(["ffmpeg", "-hide_banner", "-filters"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return False
    names = {line.split()[1] for line in r.stdout.splitlines() if len(line.split()) > 2}
    return {"zscale", "tonemap"} <= names


def ffmpeg_args(src: Path, dest: Path, rate: str, fps: float, audio: bool, preset: str = PRESET,
                hdr: bool = False) -> list[str]:
    """The agreed web copy (dashboard doc 2026-12-14): software x264 CRF 18, 8-bit 4:2:0, the original's frame
    rate made constant, a keyframe at least every second, the index at the front, AAC when there is sound.
    `hdr`: the original is PQ or HLG and is tone-mapped to standard BT.709 first."""
    return ["ffmpeg", "-nostdin", "-v", "error", "-y", *LOCAL_ONLY, "-i", str(src), "-map", "0:v:0",
            *(["-map", "0:a:0", "-c:a", "aac", "-b:a", "128k"] if audio else ["-an"]),
            "-vf", (TONEMAP + "," if hdr else "") + SCALE, "-c:v", "libx264", "-preset", preset, "-crf", "18",
            "-pix_fmt", "yuv420p", "-color_range", "tv", *(SDR_TAGS if hdr else ()),
            "-fps_mode", "cfr", "-r", rate, "-g", str(max(1, int(fps))), "-movflags", "+faststart", str(dest)]


def settings_text(rate: str, fps: float, audio: bool, preset: str = PRESET, hdr: bool = False) -> str:
    return (f"libx264 preset {preset} crf 18 yuv420p cfr {rate} g {max(1, int(fps))} "
            f"tv range max {LONG}x{SHORT} faststart {'aac 128k' if audio else 'no audio'}"
            + (" hdr tone-mapped (zscale, hable) to bt709" if hdr else ""))


class Renewer:
    """Keeps one claim alive from a background thread for the whole of convert_one: the download, counting frames
    and the upload can each outlast a 30-minute claim, as ffmpeg can. `lost` holds the error once a renewal is
    refused; the work then stops at its next check."""

    def __init__(self, renew: Callable[[], object], every_s: float = RENEW_S):
        self._renew, self._every, self._stop, self.lost = renew, every_s, threading.Event(), None
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.wait(self._every):
            try:
                self._renew()
            except CloudError as e:
                if e.status == 409:         # the claim is gone; a network blip is tried again next round
                    self.lost = e
                    return
            except Exception as e:          # noqa: BLE001  a crash here must not end the renewals unseen
                self.lost = CloudError("renew_failed", f"Renewing the claim stopped: {e}.")
                return

    def check(self) -> None:
        if self.lost is not None:
            raise self.lost

    def __enter__(self) -> "Renewer":
        self._thread.start()
        return self

    def __exit__(self, *_) -> None:
        self._stop.set()
        self._thread.join(timeout=60)


NOMINAL_FPS = 30        # a raw H.264 stream carries no dependable frame rate; see wrap_h264


def count_frames(path: Path, *input_args: str) -> int:
    try:
        r = subprocess.run(["ffprobe", "-v", "error", *LOCAL_ONLY, *input_args, "-select_streams", "v:0", "-count_frames",
                            "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(path)],
                           capture_output=True, text=True, timeout=PROBE_TIMEOUT_S)
        return int(r.stdout.strip().split(",")[0]) if r.returncode == 0 else 0
    except (OSError, subprocess.TimeoutExpired, ValueError, IndexError):
        return 0


def wrap_h264(src: Path, dest: Path, fps: float | None = None, timeout_s: float = 3600.0) -> dict:
    """Put a camera's raw H.264 stream (no container, so no times and no seeking) into an MP4 the app can work
    with, frame for frame. Returns facts(dest) plus "fps_assumed" and "how" (copied or re-encoded).

    A raw stream has no dependable frame rate, so the MP4 is timed at `fps` when the dashboard lists one and at a
    nominal 30 otherwise ("fps_assumed"). A frame's number is right either way: frame n of the MP4 is frame n of
    the stream. The stream is copied untouched when that keeps every frame; a stream with reordered frames loses
    some in a copy, so it is decoded and encoded again (x264, CRF 18) instead."""
    assumed = not (isinstance(fps, (int, float)) and not isinstance(fps, bool) and 1 <= fps <= 240)
    rate = str(NOMINAL_FPS if assumed else fps)
    want = count_frames(src, "-f", "h264")
    if want < 1:
        raise ConvertError("unreadable_video", f"{src.name} is not a readable H.264 stream.")
    part = dest.with_name(dest.name + ".part")
    made, how = None, ""
    for how, codec in (("copied", ["-c:v", "copy"]),
                       ("re-encoded", ["-vf", "scale=out_range=tv", "-c:v", "libx264", "-preset", "fast", "-crf", "18",
                                       "-pix_fmt", "yuv420p", "-color_range", "tv", "-x264-params", "range=tv"])):   # limited range, as D171
        try:
            r = subprocess.run(["ffmpeg", "-v", "error", "-y", *LOCAL_ONLY, "-fflags", "+genpts", "-r", rate, "-f", "h264",
                                "-i", str(src), "-an", *codec, "-movflags", "+faststart", "-f", "mp4", str(part)],
                               capture_output=True, text=True, timeout=timeout_s)
        except (OSError, subprocess.TimeoutExpired) as e:
            part.unlink(missing_ok=True)
            raise ConvertError("ffmpeg_failed", f"ffmpeg could not wrap {src.name}: {e}") from None
        if r.returncode == 0 and part.is_file() and count_frames(part) == want:
            made = facts(part)
            break
    if made is None:
        part.unlink(missing_ok=True)
        raise ConvertError("frame_count", f"{src.name} holds {want} frames, and no MP4 of it kept them all.")
    os.replace(part, dest)
    # The rate the frames were timed at, not ffprobe's average over the file (29.94 for a 30-a-second copy on the
    # Mac): frame n sits at n / fps exactly, and Publish works a frame's number out from that.
    used = float(rate)
    return {**made, "fps": used, "duration_s": round(want / used, 6), "fps_assumed": assumed, "how": how}


def encode(src: Path, dest: Path, source: dict, check: Callable[[], None] = lambda: None, preset: str = PRESET,
           timeout_s: float | None = None) -> dict:
    """Run ffmpeg; `check` is called a few times a second and stops it by raising (a lost claim). ffmpeg is also
    stopped after `timeout_s`. Returns facts(dest) after checking it is what was asked."""
    hdr = source.get("color_transfer") in HDR_TRANSFERS
    if hdr and not can_tonemap():
        # A plain 8-bit conversion of HDR comes out washed out and off in colour (bite 2e on the Mac), so without
        # the tone-mapping filters the video is refused rather than spoiled.
        raise ConvertError("hdr_not_supported", f"{src.name} is HDR video ({source['color_transfer']}) and this "
                           "Mac's ffmpeg has no zscale filter to convert it. Fix: brew reinstall ffmpeg (it "
                           "includes zimg), or upload a standard (SDR) version.")
    cmd = ffmpeg_args(src, dest, source["rate"], source["fps"], source["audio"], preset, hdr)
    limit = timeout_s if timeout_s is not None else max(ENCODE_MIN_S, ENCODE_PER_S * source["duration_s"])
    with tempfile.TemporaryFile(mode="w+", errors="replace") as log:    # a file, not a pipe: a pipe fills and stalls ffmpeg
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=log)
        except OSError as e:
            raise ConvertError("ffmpeg_failed", f"ffmpeg could not start: {e}") from None
        started = time.monotonic()
        try:
            while proc.poll() is None:
                time.sleep(0.2)
                check()
                if time.monotonic() - started > limit:
                    raise ConvertError("ffmpeg_timeout", f"ffmpeg was stopped after {int(limit)} s on {src.name}.")
        except BaseException:       # a lost claim, the time limit, Ctrl-C: ffmpeg must not run on
            proc.kill()
            proc.wait()
            dest.unlink(missing_ok=True)
            raise
        log.seek(0)
        err = log.read()[-4000:]
    if proc.returncode != 0 or not dest.exists():
        dest.unlink(missing_ok=True)
        raise ConvertError("ffmpeg_failed", f"ffmpeg stopped on {src.name}: {_last_line(err)}")
    made = facts(dest)
    wrong = ("is not H.264" if made["codec"] != "h264" else
             f"is {made['pix_fmt']} ({made['color_range'] or 'no range tag'}), not 8-bit 4:2:0 limited range"
             if made["pix_fmt"] != "yuv420p" or made["color_range"] not in ("tv", "") else
             "is larger than 3840 x 2160" if max(made["width"], made["height"]) > LONG
             or min(made["width"], made["height"]) > SHORT else
             f"is still HDR ({made['color_transfer']})" if made["color_transfer"] in HDR_TRANSFERS else "")
    if wrong:
        dest.unlink(missing_ok=True)
        raise ConvertError("bad_web_copy", f"The web copy of {src.name} {wrong}.")
    return made


def frame_note(source: dict, made: dict) -> str:
    """Empty when the web copy has about as many frames as the original; else a sentence for the log and the
    dashboard. A varying-frame-rate original may differ honestly; the web copy's count is the reference either way."""
    a, b = source["frame_count"], made["frame_count"]
    if abs(a - b) <= max(2, MISMATCH * a):
        return ""
    return f"The web copy has {b} frames and the original {a}: more than 1 % apart."


def workdir_problem(workdir: Path, need: int, repo: Path = settings.REPO) -> str | None:
    """Why this video cannot be converted in `workdir` now, or None. Video never goes into the repo (SPEC hard
    constraints), and the disk must hold the original and its web copy."""
    workdir = Path(workdir).resolve()
    if workdir == repo.resolve() or repo.resolve() in workdir.parents:
        return f"the work folder {workdir} is inside the code folder; it must be in the data folder"
    workdir.mkdir(parents=True, exist_ok=True)
    free, wanted = shutil.disk_usage(workdir).free, need * FREE_FACTOR + FREE_EXTRA
    if free < wanted:
        return (f"{workdir} has {free / 2**30:.1f} GiB free and this video needs about {wanted / 2**30:.1f} GiB. "
                "Free some space; the video stays waiting")
    return None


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


def convert_one(client: Client, row: dict, workdir: Path, preset: str = PRESET, renew_s: float = RENEW_S,
                timeout_s: float | None = None) -> dict:
    """One waiting video (a row of call 7) from claim to ready. Returns {"media_id", "state", "message"} with state
    ready, failed (told to the dashboard), lost_claim, or stopped (nothing told: the video stays waiting, or its
    claim runs out and it is offered again)."""
    media_id = row.get("media_id") if isinstance(row, dict) else None
    if not isinstance(media_id, str) or not ID.fullmatch(media_id):
        return {"media_id": str(media_id), "state": "stopped", "message": "The dashboard listed a video with no usable id."}
    size = row.get("bytes")
    if not isinstance(size, int) or isinstance(size, bool) or size < 0:
        return {"media_id": media_id, "state": "stopped", "message": "The dashboard listed this video with no size."}
    if problem := workdir_problem(workdir, size):
        return {"media_id": media_id, "state": "stopped", "message": f"Not started: {problem}."}
    workdir = Path(workdir)
    original, web = None, workdir / f"{media_id}.web.mp4"
    try:
        lease = client.claim_conversion(media_id)
        lease_id = lease.get("lease_id")
        if not isinstance(lease_id, str) or not lease_id:
            raise CloudError("bad_answer", "The dashboard's claim answer has no lease_id.")
        with Renewer(lambda: client.claim_conversion(media_id, lease_id), renew_s) as claim:
            try:
                kind = fetch.KINDS.get(row.get("content_type"))
                # a raw H.264 stream is a camera's file (Import wraps it, D176), never an upload to convert
                if kind is None or not row.get("content_type", "").startswith("video/") or kind[0] == ".h264":
                    raise ConvertError("unsupported_type", f"{row.get('content_type')!r} is not a video type this app converts.")
                item = {**row, "url": lease.get("original_url")}
                if problem := fetch.row_problem(item):
                    raise CloudError("bad_row", f"The dashboard's row for {media_id} cannot be fetched: {problem}.")
                original = workdir / f"{media_id}.original{kind[0]}"
                fetch.download(item["url"], original, size, row.get("sha256"), kind[1], timeout=600.0)
                claim.check()
                source = facts(original)
                claim.check()
                made = encode(original, web, source, claim.check, preset, timeout_s)
                note = frame_note(source, made)
                web_size, web_sha = web.stat().st_size, fetch.file_sha256(web)
                claim.check()
                try:
                    parts = upload_parts(web, client.web_copy_links(media_id, lease_id, web_size, web_sha))
                except CloudError as e:
                    if e.code != "link_refused":
                        raise
                    claim.check()       # the links may have run out: one fresh set
                    parts = upload_parts(web, client.web_copy_links(media_id, lease_id, web_size, web_sha))
                claim.check()
                measured = {k: made[k] for k in ("width", "height", "fps", "frame_count", "duration_s")}
                measured["converter"] = {"ffmpeg": ffmpeg_version(), "source_frame_count": source["frame_count"],
                                         "settings": settings_text(source["rate"], source["fps"], source["audio"], preset,
                                                                   source["color_transfer"] in HDR_TRANSFERS)}
                client.complete_conversion(media_id, lease_id, parts, measured)
                return {"media_id": media_id, "state": "ready", "message": note,
                        "source_frame_count": source["frame_count"], **measured}
            except ConvertError as e:
                claim.check()
                client.fail_conversion(media_id, lease_id, e.code, no_paths(str(e), (workdir,)))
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
