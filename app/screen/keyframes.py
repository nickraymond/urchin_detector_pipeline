"""A video's keyframes only, shrunk to fit SIZE x SIZE (D100): `ffmpeg -skip_frame nokey`
decodes no other frame, which is what makes the screen fast (PoC: 0.87-8.6 s for 4 videos of
63-200 s, against 165 s to decode every frame of a 182 s 4K clip). The source is only read.

Frames come out of ffmpeg as PPM images on a pipe (nothing is written); their times come from
the `showinfo` filter on stderr, one line per frame in the same order. ffmpeg turns videos with
rotation metadata upright by default, as Extract's grab does.
"""

from __future__ import annotations

import re
import subprocess
import threading
from typing import Iterator

from PIL import Image

PTS = re.compile(r"\bn:\s*(\d+)\b.*\bpts_time:\s*(-?[0-9.]+)")


class DecodeError(RuntimeError):
    """ffmpeg could not read the video; the message has its last error lines."""


def command(video_path: str, size: int) -> list[str]:
    vf = (f"scale={size}:{size}:force_original_aspect_ratio=decrease:force_divisible_by=2,"
          "showinfo")
    return ["ffmpeg", "-hide_banner", "-nostdin", "-loglevel", "info",
            "-skip_frame", "nokey", "-i", video_path, "-an", "-sn", "-dn",
            "-vf", vf, "-fps_mode", "passthrough", "-f", "image2pipe", "-c:v", "ppm", "-"]


def _read_ppm(stream) -> Image.Image | None:
    """One binary PPM (P6, maxval 255) from the pipe; None at the end of the stream."""
    fields: list[bytes] = []
    token = b""
    while len(fields) < 4:
        c = stream.read(1)
        if not c:
            if not fields and not token:
                return None
            raise DecodeError("ffmpeg's frame stream ended inside a frame header")
        if c == b"#" and not token:          # a comment line in the header
            stream.readline()
            continue
        if c.isspace():
            if token:
                fields.append(token)
                token = b""
            continue
        token += c
    if fields[0] != b"P6" or fields[3] != b"255":
        raise DecodeError(f"unexpected frame format from ffmpeg: {fields[0]!r} {fields[3]!r}")
    w, h = int(fields[1]), int(fields[2])
    data = stream.read(w * h * 3)
    if len(data) != w * h * 3:
        raise DecodeError("ffmpeg's frame stream ended inside a frame")
    return Image.frombytes("RGB", (w, h), data)


class Keyframes:
    """Iterate (time in seconds, RGB image) over a video's keyframes, in order. close() ends
    ffmpeg at once (Pause and Cancel); leaving the loop early must call it."""

    def __init__(self, video_path: str, size: int = 960):
        self.video_path = video_path
        self.proc = subprocess.Popen(command(video_path, size), stdin=subprocess.DEVNULL,
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self._times: dict[int, float] = {}
        self._tail: list[str] = []
        self._seen = threading.Condition()
        self._err_done = False
        threading.Thread(target=self._read_err, name="ffmpeg-stderr", daemon=True).start()

    def _read_err(self) -> None:
        try:
            for raw in self.proc.stderr:
                line = raw.decode(errors="replace").rstrip()
                m = PTS.search(line) if "showinfo" in line else None
                with self._seen:
                    if m:
                        self._times[int(m.group(1))] = float(m.group(2))
                    elif line:
                        self._tail = (self._tail + [line])[-8:]
                    self._seen.notify_all()
        except (OSError, ValueError):   # closed by close()
            pass
        with self._seen:
            self._err_done = True
            self._seen.notify_all()

    def _time_of(self, n: int) -> float:
        with self._seen:
            # showinfo prints a frame's line before the encoder writes it, but the two pipes are
            # read apart: wait until that line has arrived (or stderr has ended)
            ok = self._seen.wait_for(lambda: n in self._times or self._err_done, timeout=60)
            if not ok or n not in self._times:
                raise DecodeError(f"no time for keyframe {n} of {self.video_path}")
            return self._times.pop(n)

    def __iter__(self) -> Iterator[tuple[float, Image.Image]]:
        n = 0
        try:
            while True:
                im = _read_ppm(self.proc.stdout)
                if im is None:
                    break
                yield self._time_of(n), im
                n += 1
            code = self.proc.wait(timeout=60)
            if code != 0:
                raise DecodeError(f"ffmpeg could not read the keyframes of {self.video_path} "
                                  f"(exit {code}): " + " | ".join(self._tail[-3:]))
            if n == 0:
                raise DecodeError(f"ffmpeg found no keyframes in {self.video_path}: "
                                  + (" | ".join(self._tail[-3:]) or "no output"))
        finally:
            self.close()

    def close(self) -> None:
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.wait()
        for f in (self.proc.stdout, self.proc.stderr):
            try:
                f.close()
            except OSError:
                pass
