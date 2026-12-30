"""Counting around the checked stills (D237): what each setting finds in the few seconds of video around a Validate or Test
still, counted as the camera does it: a look every so often, the camera's motion taken off between looks, one ID an animal.

A still of a dataset version is fully checked, so the animals on it are the truth without another answer. The tracker runs
from BEFORE seconds ahead of the still; its IDs are compared with the still's animals for up to BESIDE seconds either
side: each animal is carried along by the corners of the picture around it (`Field`), so near and far things may move
differently, as when a diver swims forward. Only the part of the picture the still shows is
judged: what comes into view later was never checked. An animal on two stills counts on both.

Against the 7 hand-counted clips (16 settings of four models, 2026-12-30): found is about 5 points higher than in the full
count, wrong about the same, and the settings come in nearly the same order."""

from __future__ import annotations

import csv
import functools
from pathlib import Path

import cv2
import numpy as np

from app.count import animals, score, track
from app.datasets import versions
from app.optimize import look
from app.optimize import settings as st

BEFORE, BESIDE, LEAST = 3.0, 2.0, 1.0    # s: the tracker's run-up, how far a still's animals are followed, and at least, both sides together
LOOKS = round((BEFORE + BESIDE) * st.LOOKS_A_SECOND) + 1       # at most, a still
FULL = 4096                              # px: a video's frames are read at their own size
ALIKE = .8                               # how much the video's frame looks like the still, at least (1 = the same)
CHECK = 960                              # px: the frames' width for following the corners, at most
CORNERS, APART, AROUND = 600, 12, 12     # corners in a picture, px between them, and how many say where a place has gone
OFF, MOST = .3, .25                      # an animal is lost when a quarter of the corners around it disagree by more than this share of its
                                         # size; the still's time ends when more than MOST of its animals in view are lost


@functools.lru_cache(maxsize=64)
def _moments(path: str, mtime: float) -> dict[str, tuple[str, float]]:
    with open(path, newline="") as f:
        return {r["frame"]: (r["source"], float(r["timestamp_ms"]) / 1000) for r in csv.DictReader(f) if r.get("source") and r.get("timestamp_ms")}


def filmed(folder: Path, number: int, samples: list[dict]) -> list[dict]:
    """The stills taken from a video that is there to be read, each with its "video" and "at" (s)."""
    p = versions.root(folder) / f"v{int(number)}" / "frame_metrics.csv"
    try:
        at = _moments(str(p), p.stat().st_mtime)
    except (OSError, ValueError, KeyError):
        return []
    there = {v: Path(v).is_file() for v in {at[s["file"]][0] for s in samples if s["file"] in at}}
    return [{**s, "video": at[s["file"]][0], "at": at[s["file"]][1]} for s in samples if s["file"] in at and there[at[s["file"]][0]]]


# ---- the video around one still

def read(sample: dict, picture: np.ndarray, sizes: set[int], rest) -> dict | None:
    """The seconds around a still, whose RGB `picture` says that the video is the right one: {"size", "fps", "still": its frame, "frames", "looks": {frame: {recording size: picture}},
    "squares" (for the camera's own shift), "field": the corners followed, "reach": (first, last frame the still's
    animals are followed to)}. None when the still cannot be used: its animals cannot be followed."""
    start = max(0.0, sample["at"] - BEFORE)
    times, grays, looks, squares, size, small = [], [], {}, {}, None, {}
    fps = _fps(sample["video"])
    every = max(1, round(fps / st.LOOKS_A_SECOND))
    for i, (t, bgr) in enumerate(animals.frames(Path(sample["video"]), start, sample["at"] + BESIDE - start + .5 / fps, FULL)):
        size = (bgr.shape[1], bgr.shape[0])
        times.append(t)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        wide = min(CHECK, size[0])
        grays.append(cv2.resize(gray, (wide, round(wide * size[1] / size[0])), interpolation=cv2.INTER_AREA))
        if abs(t - sample["at"]) <= 1.5 / fps:
            small[i] = _small(bgr[:, :, ::-1])
        if i % every == 0:
            rest()
            squares[i] = track.square(bgr)
            looks[i] = {r: look.recorded(bgr[:, :, ::-1], r) for r in sizes}
    if abs(size[0] / size[1] - sample["width"] / sample["height"]) > .02:
        return None                                                      # not the video's own picture: cut or turned since
    still = int(np.argmin(np.abs(np.array(times) - sample["at"])))
    if not small or max(float((x * _small(picture)).mean()) for x in small.values()) < ALIKE:
        return None                                                      # another video, or another moment of it
    k = grays[still].shape[1] / sample["width"]
    boxes = [np.array(b) * k for b in look.corners([b[1:5] for b in sample["boxes"]])]
    field = Field(grays, still, k / (size[0] / sample["width"]))
    lo, hi = (field.follow(way, round(BESIDE * fps), boxes, set(looks)) for way in (-1, 1))
    if hi - lo < LEAST * fps:
        return None
    return {"size": size, "fps": fps, "every": every, "still": still, "frames": len(times), "looks": looks, "squares": squares,
            "field": field, "reach": (lo, hi)}


def _small(rgb: np.ndarray) -> np.ndarray:
    """The picture as 64 x 36 grays around 0, so that the mean of two such pictures' product is their correlation."""
    g = cv2.resize(cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2GRAY), (64, 36), interpolation=cv2.INTER_AREA).astype(float)
    return (g - g.mean()) / max(float(g.std()), 1e-6)


def _fps(video: str) -> float:
    cap = cv2.VideoCapture(video)
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) if cap.isOpened() else 0
    finally:
        cap.release()
    if not 1 <= fps <= 1000:
        raise animals.ClipError(f"{Path(video).name} cannot be read. Is its disk connected?")
    return fps


class Field:
    """The corners of a still's picture followed one by one through the frames around it. Every corner knows its place on the
    still; new ones, where old ones are gone, get theirs from the corners around them. All inside in pixels of `grays`;
    `carry` and `back` take and give the video's own, `small` times those."""

    def __init__(self, grays: list[np.ndarray], still: int, small: float):
        self.grays, self.still, self.small = grays, still, small
        self.first = self._new(grays[still], np.zeros((0, 2)))
        self.kept = {still: (self.first, self.first)}                      # frame: (places on the still, places there)

    def _new(self, gray: np.ndarray, have: np.ndarray) -> np.ndarray:
        free = np.full(gray.shape, 255, np.uint8)
        for x, y in have:
            cv2.circle(free, (int(x), int(y)), APART, 0, -1)
        got = cv2.goodFeaturesToTrack(gray, CORNERS - len(have), .005, APART, mask=free) if len(have) < CORNERS else None
        return np.zeros((0, 2)) if got is None else got[:, 0].astype(float)

    def follow(self, way: int, most: int, boxes: list[np.ndarray], keep: set[int]) -> int:
        """The last frame, going `way` (-1 or 1) from the still, where most of `boxes` that are in view can be followed; the
        frames `keep` on the way are kept for carry and back."""
        h, w = self.grays[0].shape
        if not boxes:                                                    # an empty still: nine places instead
            boxes = [np.array([x - w / 32, y - w / 32, x + w / 32, y + w / 32]) for x in (w / 5, w / 2, .8 * w) for y in (h / 5, h / 2, .8 * h)]
        o, p, last = self.first, self.first, self.still
        for i in range(self.still + way, self.still + way * (most + 1), way):
            if not 0 <= i < len(self.grays) or len(p) < AROUND:
                break
            o, p = self._step(self.grays[i - way], self.grays[i], o, p)
            there = [_box(b, o, p) for b in boxes]
            seen = [ok for b, ok in there if b is None or _inside((b[:2] + b[2:]) / 2, (w, h))]
            if len(p) < AROUND or sum(not ok for ok in seen) > MOST * len(seen):
                break
            last = i
            if i in keep:
                self.kept[i] = (o, p)
        return last

    def _step(self, a: np.ndarray, b: np.ndarray, o: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h, w = a.shape
        p0 = p.astype(np.float32)[:, None]
        q, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, p0, None, winSize=(21, 21), maxLevel=4)
        r, ok2, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, winSize=(21, 21), maxLevel=4)
        good = (ok.ravel() == 1) & (ok2.ravel() == 1) & (np.abs(r - p0).max(axis=(1, 2)) < 1) \
            & (q[:, 0, 0] >= 0) & (q[:, 0, 1] >= 0) & (q[:, 0, 0] < w) & (q[:, 0, 1] < h)
        o, p = o[good], q[good, 0].astype(float)
        if AROUND <= len(p) < .8 * CORNERS:
            new = self._new(b, p)
            if len(new):
                o, p = np.concatenate([o, [_move(x, p, o)[0] for x in new]]), np.concatenate([p, new])
        return o, p

    def carry(self, i: int, box: np.ndarray) -> tuple[np.ndarray, bool]:
        """(where the still's `box` is in frame i, whether the corners around it agree)."""
        b, ok = _box(np.asarray(box, float) * self.small, *self.kept[i])
        return b / self.small, ok

    def back(self, i: int, x: float, y: float) -> np.ndarray:
        """The place on the still of a point of frame i."""
        o, p = self.kept[i]
        return _move(np.array([x, y]) * self.small, p, o)[0] / self.small


def _move(x: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, float, float]:
    """A point among the corners `a` taken to `b` by the nearest of them, shifted, turned and zoomed: (place, zoom, how far a
    quarter of those corners are off). Corners on something else, such as a fish, get little say."""
    far = np.hypot(*(a - x).T)
    near = np.argsort(far)[:AROUND]
    a, b, w = a[near], b[near], np.ones(len(near))
    for _ in range(3):
        v = w / w.sum()
        ca, cb = v @ a, v @ b
        p, q = a - ca, b - cb
        size = v @ (p ** 2).sum(1) + 25                                  # +25 px2: a few close corners say little about a zoom
        c, s = (v @ (p * q).sum(1) + 25) / size, v @ (p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]) / size
        turn = np.array([[c, -s], [s, c]])
        off = np.hypot(*(p @ turn.T - q).T)
        w = np.minimum(1, max(1.0, 1.5 * float(np.median(off))) / np.maximum(off, 1e-6))
    return turn @ (x - ca) + cb, float(np.hypot(c, s)), float(np.percentile(off, 75))


def _box(box: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray | None, bool]:
    if len(a) < AROUND:
        return None, False
    half = (box[2:] - box[:2]) / 2
    at, zoom, off = _move((box[:2] + box[2:]) / 2, a, b)
    return np.r_[at - zoom * half, at + zoom * half], off <= OFF * max(6.0, 2 * float(np.sqrt(half.prod())))


# ---- one still, every setting that is counted

def count(predictor, film: dict, sample: dict, ids: list[int], settings: list[dict], uses: dict[str, dict], tracker: dict, moving: bool,
          rest) -> dict:
    """{use: {setting key: {class id: [animals, found, wrong, twice]}}} around one still. uses = {"live" / "after": {setting
    key: looks a second}}; tracker = {"start", "continue"}; rest() is called between looks, and may raise."""
    size, seen = film["size"], {}
    for i, recs in film["looks"].items():
        rest()
        for p in sorted(st.looks(settings)):
            d = look.one(predictor, recs[p[0]], size, p[1], p[2], tracker["continue"])
            for c in range(len(ids)):
                seen[p, i, c] = look.golden.merge(d[d[:, 5] == c][:, :5])
    k = np.array([size[0] / sample["width"], size[1] / sample["height"]] * 2)
    left = {f"l{j}": np.array(b) * k for j, b in enumerate(look.corners(sample["ignore"]))}
    shifts: dict[tuple[int, int], np.ndarray] = {}

    def motion(i: int, last: int) -> np.ndarray:
        if (i, last) not in shifts:
            m = track.shift(film["squares"][i], film["squares"][last]).copy()
            m[:, 2] *= size[1] / track.SQUARE
            shifts[i, last] = m
        return shifts[i, last]

    out: dict[str, dict] = {u: {} for u in uses}
    for s in settings:
        first, second = (s["res"], s["shrink"], s["over"]), (s["res"], s["second"], 64)
        for use, paces in uses.items():
            if s["key"] not in paces:
                continue
            when = [i for i in track.looks_at(film["frames"], min(paces[s["key"]], st.LOOKS_A_SECOND), film["fps"], film["every"])
                    if i in film["looks"]]
            per = {}
            for c, cid in enumerate(ids):
                boxes = {i: look.golden.merge(np.concatenate([seen[first, i, c], seen[second, i, c]])) if s["second"] else seen[first, i, c]
                         for i in when}
                shown = follow(track.Tracker(moving, tracker["start"], tracker["continue"]), when, size, boxes, motion, film["frames"])
                there = {j: np.array(b) * k for j, b in enumerate(look.corners([b[1:5] for b in sample["boxes"] if b[0] == cid]))}
                per[str(cid)] = judge(shown, there, left, film["field"], size, film["reach"])
            out[use][s["key"]] = per
    return out


def follow(tracker: track.Tracker, when: list[int], size: tuple[int, int], boxes: dict[int, np.ndarray], motion, frames: int) -> dict:
    """track.run. With a moving camera nothing happens between two looks, so only the looks are stepped through."""
    if not tracker.moving:
        return track.run(tracker, frames, size, boxes, motion)
    out, last = {}, None
    for i in when:
        shown = tracker.step(i, size, track.STILL if last is None else motion(i, last), boxes[i])
        out[i], last = [[k.id, *k.box.tolist()] for k in shown], i
    return out


def judge(shown: dict[int, list[list]], there: dict, left: dict, field, size: tuple[int, int], reach: tuple[int, int]) -> list[int]:
    """[animals, found, wrong, twice]: the IDs shown while the still's animals (`there`) and the places nobody could name
    (`left`) can be followed. Left out are IDs outside the part of the picture the still shows, and those next to an animal
    that is lost at that moment."""
    truth, leave, ids = {}, {}, {}
    for i, rows in shown.items():
        if not reach[0] <= i <= reach[1]:
            continue
        at = {(k, n): field.carry(i, b) for k, group in enumerate((there, left)) for n, b in group.items()}
        truth[i], leave[i] = ({n: b.tolist() for (g, n), (b, ok) in at.items() if g == k and ok} for k in (0, 1))
        lost = [b for b, ok in at.values() if not ok]
        ids[i] = []
        for r in rows:
            x, y = (r[1] + r[3]) / 2, (r[2] + r[4]) / 2
            if _inside(field.back(i, x, y), size) and not any(abs(x - (b[0] + b[2]) / 2) < b[2] - b[0] and abs(y - (b[1] + b[3]) / 2) < b[3] - b[1] for b in lost):
                ids[i].append(r)
    got = score.score(truth, ids, leave)
    return [len(there), got["found"], got["wrong"], got["twice"]]


def _inside(p: np.ndarray, size: tuple[int, int]) -> bool:
    return 0 <= p[0] < size[0] and 0 <= p[1] < size[1]


def together(lines: list[dict], use: str, key: str) -> dict[str, list[int]]:
    """{class id: [animals, found, wrong, twice]} over the stills."""
    out: dict[str, list[int]] = {}
    for x in lines:
        for c, v in x["count"][use][key].items():
            out[c] = [a + b for a, b in zip(out.get(c, [0] * 4), v)]
    return out
