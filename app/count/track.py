"""One ID per animal across a video's frames, from detector looks a few frames apart (D223).

Ported from the tracking prototype (branch claude/project-thread-1d559v, prototypes/tracking/track.py at dd4d105), whose
settings were chosen on Reef Check dive footage, never on the golden set's clips. Same rules, same results
(tests/test_count.py holds the prototype's own output); three things are arranged differently:

  - the camera's motion comes in from outside, so several classes share one measurement, and the caller decides if it is
    measured between every two frames or once per look;
  - the score limits are arguments, because every model's scores mean something else;
  - moving=False is the prototype's "plain": each box carries on at its own last speed, for a camera that stands still.
"""

from __future__ import annotations

import cv2
import numpy as np

START, KEEP = 0.40, 0.15              # the prototype's nano: may start a track / is enough to continue one
CONFIRM = 3                           # looks that must find an animal before it gets an ID and is counted
IOU_MIN, NEAR = 0.20, 0.50            # a match: overlap, or else centers within NEAR box sizes (and similar size)
FORGET = {True: 15, False: 5}         # looks missed before a track ends, by `moving`: only the camera's motion says where to wait
SMOOTH = 0.6                          # weight of the new box against the carried one
WIDE = 320                            # px: motion is measured on the frame shrunk to this width
STILL = np.eye(2, 3)


def overlaps(b, others) -> tuple[np.ndarray, np.ndarray]:
    """IoU, and overlap over the smaller box, of one box against many [x0, y0, x1, y1, ...]."""
    x0, y0 = np.maximum(b[0], others[:, 0]), np.maximum(b[1], others[:, 1])
    x1, y1 = np.minimum(b[2], others[:, 2]), np.minimum(b[3], others[:, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    a, o = (b[2] - b[0]) * (b[3] - b[1]), (others[:, 2] - others[:, 0]) * (others[:, 3] - others[:, 1])
    return inter / (a + o - inter + 1e-9), inter / (np.minimum(a, o) + 1e-9)


def moved(box, m: np.ndarray) -> np.ndarray:
    """A box after the picture moved by m: its center goes along, its size follows the zoom."""
    box = np.asarray(box, float)
    c = m[:, :2] @ ((box[:2] + box[2:4]) / 2) + m[:, 2]
    half = (box[2:4] - box[:2]) / 2 * np.hypot(m[0, 0], m[1, 0])
    return np.concatenate([c - half, c + half])


class Camera:
    """Motion of the whole picture since the last frame given: shift, turn and zoom, from ~150 followed corners (RANSAC)."""

    def __init__(self):
        self.prev, self.lost = None, 0

    def step(self, bgr: np.ndarray) -> np.ndarray:
        """2x3, in the frame's own pixels; no motion for the first frame, or when too little could be followed (counted
        in `lost`)."""
        small = bgr.shape[1] / WIDE
        g = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (WIDE, round(bgr.shape[0] / small)), interpolation=cv2.INTER_AREA)
        prev, self.prev, m = self.prev, g, None
        if prev is not None:
            p = cv2.goodFeaturesToTrack(prev, 150, 0.01, 8)
            if p is not None and len(p) >= 8:
                q, ok, _ = cv2.calcOpticalFlowPyrLK(prev, g, p, None, winSize=(15, 15), maxLevel=3)
                ok = ok.ravel() == 1
                if ok.sum() >= 8:
                    m, inl = cv2.estimateAffinePartial2D(p[ok], q[ok], ransacReprojThreshold=1.0)
                    if m is not None and inl.sum() < 8:
                        m = None
            self.lost += m is None
        if m is None:
            return STILL.copy()
        m = m.copy()
        m[:, 2] *= small
        return m


SQUARE = 64                           # px: the N6 measures the shift on the frame's middle square, shrunk to this


def square(bgr: np.ndarray) -> np.ndarray:
    """The picture the N6 measures a shift on."""
    h, w = bgr.shape[:2]
    x = max(0, (w - h) // 2)
    gray = cv2.cvtColor(bgr[:, x:x + h], cv2.COLOR_BGR2GRAY)
    return np.round(cv2.resize(gray, (SQUARE, SQUARE), interpolation=cv2.INTER_AREA)).astype(np.float32)


def shift(new: np.ndarray, old: np.ndarray) -> np.ndarray:
    """2x3, in pixels of the two squares: how far the picture moved from one look to the next, as the N6 measures it
    (phase correlation, no turn or zoom). No motion when nothing could be measured."""
    h = np.fft.fft2(new) * np.conj(np.fft.fft2(old))
    size = np.abs(h)
    r = np.fft.ifft2(np.divide(h, size, out=np.zeros_like(h), where=size > 1e-9)).real
    n = len(r)
    y, x = np.unravel_index(r.argmax(), r.shape)
    fx = fy = total = 0.0
    for i in range(-2, 2):
        for j in range(-2, 2):
            f = r[(y + i) % n, (x + j) % n]
            fx, fy, total = fx + (x + j) * f, fy + (y + i) * f, total + f
    m = STILL.copy()
    if total and r.sum():
        tx, ty = fx / total, fy / total
        tx, ty = tx - n if tx >= n / 2 else tx, ty - n if ty >= n / 2 else ty
        if abs(tx) <= n / 2 and abs(ty) <= n / 2:
            m[:, 2] = tx, ty
    return m


class Track:
    def __init__(self, box, score: float, frame: int):
        self.box, self.score, self.v = np.array(box, float), score, np.zeros(2)
        self.id, self.hits, self.missed, self.seen = None, 1, 0, frame
        self.found = self.box.copy()                         # the detection itself, as the last look had it

    @property
    def c(self) -> np.ndarray:
        return (self.box[:2] + self.box[2:]) / 2


class Tracker:
    """step() once per frame; `count` = the animals counted so far."""

    def __init__(self, moving: bool, start: float = START, keep: float = KEEP, confirm: int = CONFIRM, forget: int | None = None):
        self.moving, self.start, self.keep, self.confirm = moving, start, keep, confirm
        self.forget = FORGET[moving] if forget is None else forget
        self.tracks, self.count = [], 0

    def step(self, i: int, size: tuple[int, int], m: np.ndarray, boxes=None) -> list[Track]:
        """Frame i of (width, height); m = the camera's motion since the step before (unused with a camera that stands
        still); boxes = this frame's look [[x0, y0, x1, y1, score]], None on a frame without one. The IDs in the picture."""
        for k in self.tracks:
            k.box = moved(k.box, m) if self.moving else k.box + np.tile(k.v, 2)
        if boxes is not None:
            self._look(i, np.array(boxes, float).reshape(-1, 5))
        return [k for k in self.tracks if k.id and k.missed <= 2 and 0 <= k.c[0] < size[0] and 0 <= k.c[1] < size[1]]

    def _look(self, i: int, d: np.ndarray) -> None:
        d = d[d[:, 4] >= self.keep]
        pairs = []
        for ti, k in enumerate(self.tracks):
            if not len(d):
                break
            iou, _ = overlaps(k.box, d)
            size, sizes = np.sqrt(np.prod(k.box[2:] - k.box[:2])), np.sqrt(np.prod(d[:, 2:4] - d[:, :2], axis=1))
            dist = np.hypot(*((d[:, :2] + d[:, 2:4]) / 2 - k.c).T) / size
            ratio = sizes / size
            for di in np.flatnonzero((iou >= IOU_MIN) | ((dist <= NEAR) & (ratio > 0.5) & (ratio < 2))):
                # strong detections and tracks that already have an ID choose first
                pairs.append((d[di, 4] >= self.start, k.id is not None, iou[di] - dist[di], ti, di))
        used_t, used_d = set(), set()
        for *_, ti, di in sorted(pairs, reverse=True):
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            k, b = self.tracks[ti], d[di]
            old, gap = k.c, i - k.seen
            k.box = SMOOTH * b[:4] + (1 - SMOOTH) * k.box
            if not self.moving and gap:                      # the speed that would have landed on the new box
                k.v = k.v + 0.7 * ((b[:2] + b[2:4]) / 2 - old) / gap
            k.score, k.hits, k.missed, k.seen, k.found = float(b[4]), k.hits + 1, 0, i, b[:4].copy()
        for ti, k in enumerate(self.tracks):
            if ti not in used_t:
                k.missed += 1
        for di in range(len(d)):
            if di not in used_d and d[di, 4] >= self.start:
                if not any(overlaps(d[di], k.box[None])[1][0] > 0.7 for k in self.tracks):     # not a second box on a tracked one
                    self.tracks.append(Track(d[di, :4], float(d[di, 4]), i))
        self.tracks = [k for k in self.tracks if k.missed <= (self.forget if k.id else 1)]
        for k in sorted(self.tracks, key=lambda k: -k.hits):
            if k.id is None and k.hits >= self.confirm:
                self.count += 1
                k.id = self.count


def looks_at(frames: int, pace: float, fps: float = 30, step: int = 1) -> list[int]:
    """The frames a camera with `pace` looks a second gets to; step = only every so many frames were detected on."""
    out, k = [], 0
    while (i := round(k * fps / pace / step) * step) < frames:
        if not out or i > out[-1]:
            out.append(i)
        k += 1
    return out


def run(tracker: Tracker, frames: int, size: tuple[int, int], looks: dict[int, list], motion) -> dict[int, list[list]]:
    """The IDs shown at each look, for score.score: {frame: [[ID, x0, y0, x1, y1], ...]}. The motion is applied once per
    look, as on the N6: motion(this look's frame, the last one's) -> 2x3."""
    out, last = {}, None
    for i in range(frames):
        look = i in looks
        m = motion(i, last) if look and last is not None and tracker.moving else STILL
        shown = tracker.step(i, size, m, looks[i] if look else None)
        if look:
            out[i], last = [[k.id, *k.box.tolist()] for k in shown], i
    return out
