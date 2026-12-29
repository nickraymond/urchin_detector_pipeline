"""Prototype: one ID per urchin across video frames, from detector looks a few frames apart.

  plain   each box carries on at its own last speed (SORT style); knows nothing about the picture
  camera  each box is moved by the camera's motion, measured between every two frames on a 320x180 gray copy

Everything else is shared by both: matching, thresholds, when an ID is counted. Settings were chosen on Reef Check
dive footage (South Wreck 21-7-30 f9), never on the golden-set clips.
"""
import time

import cv2
import numpy as np

from detect import overlaps

START, KEEP = 0.40, 0.15    # score that may start a track / that is enough to continue one
CONFIRM = 3                 # looks that must find an urchin before it gets an ID and is counted
IOU_MIN, NEAR = 0.20, 0.50  # a match: overlap, or else centers within NEAR box sizes (and similar size)
FORGET = {"plain": 5, "camera": 15}   # looks missed before a track ends (1 s, 3 s): only camera knows where to wait
SMOOTH = 0.6                # weight of the new box against the carried one
SMALL = 4                   # motion is measured on the frame shrunk this many times


class Camera:
    """Motion of the whole picture between two frames: shift, turn and zoom, from ~150 followed corners (RANSAC)."""

    def __init__(self):
        self.prev, self.lost = None, 0

    def step(self, bgr):
        g = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), None, fx=1 / SMALL, fy=1 / SMALL, interpolation=cv2.INTER_AREA)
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
            return np.eye(2, 3)
        m = m.copy()
        m[:, 2] *= SMALL
        return m


class Track:
    def __init__(self, box, score, frame):
        self.box, self.score, self.v = np.array(box, float), score, np.zeros(2)
        self.id, self.hits, self.missed, self.seen, self.ease = None, 1, 0, frame, np.zeros(4)

    @property
    def c(self):
        return (self.box[:2] + self.box[2:]) / 2


class Tracker:
    def __init__(self, mode):
        self.mode, self.tracks, self.count, self.camera = mode, [], 0, Camera()
        self.ms = {"motion": [], "match": []}

    def step(self, i, bgr, boxes=None):
        """One frame; boxes = this frame's detector look [[x0, y0, x1, y1, score]] or None between looks."""
        t = time.perf_counter()
        if self.mode == "camera":
            m = self.camera.step(bgr)
            zoom = np.hypot(m[0, 0], m[1, 0])
            for k in self.tracks:
                c, half = m[:, :2] @ k.c + m[:, 2], (k.box[2:] - k.box[:2]) / 2 * zoom
                k.box = np.concatenate([c - half, c + half])
        else:
            for k in self.tracks:
                k.box += np.tile(k.v, 2)
        t2 = time.perf_counter()
        self.ms["motion"].append((t2 - t) * 1e3)
        if boxes is not None:
            self.look(i, np.array(boxes, float).reshape(-1, 5), bgr.shape)
            self.ms["match"].append((time.perf_counter() - t2) * 1e3)
        return [k for k in self.tracks if k.id and not k.missed > 2 and self.inside(k, bgr.shape)]

    @staticmethod
    def inside(k, shape):
        x, y = k.c
        return 0 <= x < shape[1] and 0 <= y < shape[0]

    def look(self, i, d, shape):
        d = d[d[:, 4] >= KEEP]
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
                pairs.append((d[di, 4] >= START, k.id is not None, iou[di] - dist[di], ti, di))
        used_t, used_d = set(), set()
        for *_, ti, di in sorted(pairs, reverse=True):
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            k, b = self.tracks[ti], d[di]
            gap = i - k.seen
            old = k.c
            carried = k.box
            k.box = SMOOTH * b[:4] + (1 - SMOOTH) * k.box
            k.ease = k.ease + carried - k.box               # for drawing only: lets a box glide to its new place
            if self.mode == "plain" and gap:                # the speed that would have landed on the new box
                k.v = k.v + 0.7 * ((b[:2] + b[2:4]) / 2 - old) / gap
            k.score, k.hits, k.missed, k.seen = b[4], k.hits + 1, 0, i
        for ti, k in enumerate(self.tracks):
            if ti not in used_t:
                k.missed += 1
        for di in range(len(d)):
            if di not in used_d and d[di, 4] >= START:
                near = [k for k in self.tracks if overlaps(d[di], k.box[None])[1][0] > 0.7]
                if not near:                                 # not a second box on an urchin that has a track
                    self.tracks.append(Track(d[di, :4], d[di, 4], i))
        self.tracks = [k for k in self.tracks if k.missed <= (FORGET[self.mode] if k.id else 1)]
        for k in sorted(self.tracks, key=lambda k: -k.hits):
            if k.id is None and k.hits >= CONFIRM:
                self.count += 1
                k.id = self.count
