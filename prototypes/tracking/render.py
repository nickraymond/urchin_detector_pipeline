"""Prototype: track one saved detection file (detect.py) and draw it: box, ID, trail and running count, as an MP4.

    python render.py boxes.json out.mp4 --mode camera [--dump tracks.json] [--no-video]
"""
import argparse
import colorsys
import json
import subprocess

import cv2
import numpy as np

from detect import frames
from track import Tracker

FONT = cv2.FONT_HERSHEY_DUPLEX


def color(n):
    r, g, b = colorsys.hsv_to_rgb(n * 0.381966 % 1, 0.75, 1)
    return int(b * 255), int(g * 255), int(r * 255)


def text(f, s, x, y, scale, col=(255, 255, 255)):
    (w, h), _ = cv2.getTextSize(s, FONT, scale, 2)
    cv2.rectangle(f, (int(x) - 4, int(y) - h - 7), (int(x) + w + 4, int(y) + 6), (0, 0, 0), -1)
    cv2.putText(f, s, (int(x), int(y)), FONT, scale, col, 2, cv2.LINE_AA)


def run(det, mode, draw=None):
    d = json.load(open(det)) if isinstance(det, str) else det
    tr, out, trails = Tracker(mode), {}, {}
    for i, f in frames(d["video"], d["t0"], d["seconds"], d["window"], d["stride"], d["pre"]):
        shown = tr.step(i, f, d["boxes"].get(str(i)))
        out[i] = [[k.id, *k.box.round(1).tolist(), k.missed] for k in shown]
        if draw:
            draw(i, f, shown, tr, trails)
    return tr, out


def drawer(sink, label):
    def draw(i, f, shown, tr, trails):
        for k in shown:
            trails.setdefault(k.id, []).append(tuple(int(v) for v in k.c))
            pts, c = trails[k.id][-30:], color(k.id)
            cv2.polylines(f, [np.array(pts, np.int32)], False, c, 3, cv2.LINE_AA)
            x0, y0, x1, y1 = k.box.astype(int)
            cv2.rectangle(f, (x0, y0), (x1, y1), c, 3 if not k.missed else 1, cv2.LINE_AA)
            text(f, str(k.id), max(x0 + 4, 4), max(y0 - 6, 70), 0.8, c)
        text(f, f"{label}   urchins so far: {tr.count}", 14, 34, 0.85)
        sink(f)
    return draw


def clean(sink):
    """For showing to others: boxes and IDs only, from the first ID on. Every tracked box is drawn, right or wrong.
    A box glides to each new look instead of jumping (drawing only, the tracker does not see it)."""
    def draw(i, f, shown, tr, trails):
        for k in tr.tracks:
            k.ease *= 0.8
        if not tr.count:
            return
        at = [(k.id, color(k.id), (k.box + k.ease).round().astype(int)) for k in shown]
        for n, c, (x0, y0, x1, y1) in at:
            cv2.rectangle(f, (x0, y0), (x1, y1), (0, 0, 0), 4, cv2.LINE_AA)
            cv2.rectangle(f, (x0, y0), (x1, y1), c, 2, cv2.LINE_AA)
        for n, c, (x0, y0, x1, y1) in at:                    # after all boxes, so no box covers an ID
            (w, h), _ = cv2.getTextSize(str(n), FONT, 0.62, 1)
            x, y = min(max(x0 - 1, 0), f.shape[1] - w - 8), max(y0, h + 9)
            cv2.rectangle(f, (x, y - h - 9), (x + w + 8, y), c, -1)
            dark = 0.11 * c[0] + 0.59 * c[1] + 0.3 * c[2] < 130
            cv2.putText(f, str(n), (x + 4, y - 5), FONT, 0.62, (255, 255, 255) if dark else (0, 0, 0), 1, cv2.LINE_AA)
        sink(f)
    return draw


def encoder(path, w=1280, h=720):
    return subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                             "-r", "30", "-i", "-", "-c:v", "libx264", "-preset", "fast", "-crf", "21", "-threads", "3",
                             "-pix_fmt", "yuv420p", "-movflags", "+faststart", path], stdin=subprocess.PIPE)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("boxes"); a.add_argument("out")
    a.add_argument("--mode", default="camera", choices=["plain", "camera"])
    a.add_argument("--clean", action="store_true", help="boxes and IDs only: no trail, label or count")
    a.add_argument("--label", default=""); a.add_argument("--dump"); a.add_argument("--no-video", action="store_true")
    a = a.parse_args()
    cv2.setNumThreads(2)
    if a.no_video:
        tr, out = run(a.boxes, a.mode)
    else:
        enc = encoder(a.out)
        sink = lambda f: enc.stdin.write(f.tobytes())
        tr, out = run(a.boxes, a.mode, clean(sink) if a.clean else drawer(sink, a.label or a.mode))
        enc.stdin.close()
        if enc.wait():
            raise SystemExit(f"ffmpeg failed on {a.out}")
    lens = {}
    for v in out.values():
        for r in v:
            lens[r[0]] = lens.get(r[0], 0) + 1
    ms = {k: round(float(np.mean(v)), 2) for k, v in tr.ms.items() if v}
    print(a.boxes.split("/")[-1], a.mode, "ids", tr.count, "median frames shown", np.median(list(lens.values()) or [0]),
          "camera lost", tr.camera.lost, "ms", ms)
    if a.dump:
        json.dump({"mode": a.mode, "ids": tr.count, "ms": ms, "frames": out}, open(a.dump, "w"))
