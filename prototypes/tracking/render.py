"""Prototype: track one saved detection file (detect.py) and draw it: box, ID, trail and running count, as an MP4.

    python render.py boxes.json out.mp4 --mode camera [--dump tracks.json] [--no-video]
"""
import argparse
import colorsys
import json
import subprocess

import cv2
import numpy as np

import track
from detect import frames
from track import Camera, Tracker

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
    tr.camera = Moves()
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
        chips(f, [(n, c, b[0], b[1]) for n, c, b in at])        # after all boxes, so no box covers an ID
        sink(f)
    return draw


def chips(f, at):
    for n, c, x0, y0 in at:
        (w, h), _ = cv2.getTextSize(str(n), FONT, 0.62, 1)
        x, y = min(max(x0 - 1, 0), f.shape[1] - w - 8), max(y0, h + 9)
        cv2.rectangle(f, (x, y - h - 9), (x + w + 8, y), c, -1)
        dark = 0.11 * c[0] + 0.59 * c[1] + 0.3 * c[2] < 130
        cv2.putText(f, str(n), (x + 4, y - 5), FONT, 0.62, (255, 255, 255) if dark else (0, 0, 0), 1, cv2.LINE_AA)


class Moves(Camera):
    """The tracker's own camera, remembering its last motion so masks can be moved by the same amount."""

    def step(self, bgr):
        self.last = super().step(bgr)
        return self.last


class Masks:
    """--clean for a segmenter: each ID's mask filled in its color, no box. The tracker knows nothing about masks.

    A track that used a detection on this look takes that detection's mask; on every other frame its mask is moved by
    the camera motion. Drawn masks fade from the old shape to the new one over a few frames."""
    S = 2                                                          # masks are drawn at half size

    def __init__(self, sink, d):
        self.sink, self.d, self.now, self.soft = sink, d, {}, {}

    def __call__(self, i, f, shown, tr, trails):
        m = tr.camera.last
        half = m.copy()
        half[:, 2] /= self.S
        size = (f.shape[1] // self.S, f.shape[0] // self.S)
        alive = {id(k) for k in tr.tracks}
        self.now = {k: [p @ m[:, :2].T + m[:, 2] for p in v] for k, v in self.now.items() if k in alive}
        self.soft = {k: cv2.warpAffine(v, half, size) for k, v in self.soft.items() if k in alive}
        boxes = np.array(self.d["boxes"].get(str(i), []), float).reshape(-1, 5)
        for k in tr.tracks:
            if k.seen == i and len(boxes):                         # its detection: same score, nearest center
                same = np.flatnonzero(boxes[:, 4] == k.score)
                n = same[np.argmin(np.hypot(*((boxes[same, :2] + boxes[same, 2:4]) / 2 - k.c).T))]
                new = [np.array(p).reshape(-1, 2) for p in self.d["masks"][str(i)][n]]
                self.now[id(k)] = new or self.now.get(id(k), [])
        if not tr.count:
            return
        paint, cover, at = np.zeros((size[1], size[0], 3), np.float32), np.zeros((size[1], size[0]), np.float32), []
        for k in shown:
            hard = np.zeros((size[1], size[0]), np.float32)
            cv2.fillPoly(hard, [np.round(p / self.S * 16).astype(np.int32) for p in self.now.get(id(k), [])], 1.0, cv2.LINE_AA, 4)
            old = self.soft.get(id(k))
            v = self.soft[id(k)] = hard if old is None else old + 0.25 * (hard - old)
            paint += v[..., None] * color(k.id)
            cover += v
        for k in shown:
            on = (self.soft[id(k)] > 0.5).astype(np.uint8)
            edge = [c * self.S for c in cv2.findContours(on, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]]
            if edge:
                x, y, *_ = cv2.boundingRect(np.concatenate(edge))
                at.append((k.id, color(k.id), x, y, edge))
        a = cv2.resize(np.minimum(cover, 1) * 0.45, (f.shape[1], f.shape[0]))[..., None]
        flat = cv2.resize(paint / np.maximum(cover, 1e-3)[..., None], (f.shape[1], f.shape[0]))
        f[:] = np.clip(f * (1 - a) + flat * a, 0, 255).astype(np.uint8)
        for _, c, _, _, edge in at:
            cv2.polylines(f, edge, True, c, 2, cv2.LINE_AA)
        chips(f, [r[:4] for r in at])
        self.sink(f)


def encoder(path, w=1280, h=720):
    return subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                             "-r", "30", "-i", "-", "-c:v", "libx264", "-preset", "fast", "-crf", "21", "-threads", "3",
                             "-pix_fmt", "yuv420p", "-movflags", "+faststart", path], stdin=subprocess.PIPE)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("boxes"); a.add_argument("out")
    a.add_argument("--mode", default="camera", choices=["plain", "camera"])
    a.add_argument("--clean", action="store_true", help="boxes and IDs only: no trail, label or count")
    a.add_argument("--start", type=float, default=track.START); a.add_argument("--keep", type=float, default=track.KEEP)
    a.add_argument("--label", default=""); a.add_argument("--dump"); a.add_argument("--no-video", action="store_true")
    a = a.parse_args()
    cv2.setNumThreads(2)
    track.START, track.KEEP = a.start, a.keep              # score cut-offs belong to the detector, see README
    if a.no_video:
        tr, out = run(a.boxes, a.mode)
    else:
        enc = encoder(a.out)
        sink = lambda f: enc.stdin.write(f.tobytes())
        d = json.load(open(a.boxes))
        tr, out = run(d, a.mode, (Masks(sink, d) if "masks" in d else clean(sink)) if a.clean else drawer(sink, a.label or a.mode))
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
        json.dump({"mode": a.mode, "start": a.start, "keep": a.keep, "ids": tr.count, "ms": ms, "frames": out}, open(a.dump, "w"))
