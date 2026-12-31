"""Counting around the checked stills (D237): what each setting finds in the few seconds of video around a Validate or Test
still, counted as the camera does it: a look every so often, the camera's motion taken off between looks, one ID an animal.

A still of a dataset version is fully checked, so the animals on it are the truth without another answer. The tracker runs
from BEFORE seconds ahead of the still; its IDs are compared with the still's animals for up to BESIDE seconds either
side: each animal is carried along by the picture's motion right there (`Field`), so near and far things may move
differently, as when a diver swims forward. Only the part of the picture the still shows is
judged: what comes into view later was never checked. An ID on a place the still leaves out (D242: an area too dark to
label may be a third of the picture) counts neither way. An animal on two stills counts on both.

Against the 7 hand-counted clips (16 settings of four models after a recording, 2026-12-30): found and wrong are within a
point of the full count, and the settings come in nearly the same order."""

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

METHOD = 2                               # goes up with every change to how a still is counted, here or in app/count: runs count again (D240)
BEFORE, BESIDE, LEAST = 3.0, 2.0, 1.0    # s: the tracker's run-up, how far a still's animals are followed, and at least, both sides together
LOOKS = round((BEFORE + BESIDE) * st.LOOKS_A_SECOND) + 1       # at most, a still
FULL = 4096                              # px: a video's frames are read at their own size
ALIKE = .8                               # how much the video's frame looks like the still, at least (1 = the same)
CHECK = 640                              # px: the frames' width for following, at most
OFF = .25                                # a point of an animal is lost when there and back differ by more than this share of its size
SAME = .5                                # how much an animal looks as it did on the still, at least; else it is lost at that moment
MOST = .25                               # the still's time ends when more than this share of its animals in view are lost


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
    "squares" (for the camera's own shift), "field": the motion followed, "reach": (first, last frame the still's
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
    k = np.array([size[0] / sample["width"], size[1] / sample["height"]] * 2)
    boxes, left = ([np.array(b) * k for b in look.corners(x)] for x in ([b[1:5] for b in sample["boxes"]], sample["ignore"]))
    field = Field(grays, still, grays[still].shape[1] / size[0], boxes, left, max(1, round(fps / 10)))
    lo, hi = (field.follow(way, round(BESIDE * fps), set(looks)) for way in (-1, 1))
    if hi - lo < LEAST * fps:
        return None
    return {"size": size, "fps": fps, "every": every, "still": still, "frames": len(times), "looks": looks, "squares": squares,
            "field": field, "reach": (lo, hi), "out": left}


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
    """Where the places of a still's picture go in the frames around it: OpenCV's dense flow from step to step, there and back
    (adapted from box_motion.py, written for the 7 hand-counted clips). `boxes` (the still's animals) and `left` (places nobody could name) are followed one by one, with their size;
    `back` takes any point of a frame to the still. All inside in pixels of `grays`; what comes in and goes out is in the
    video's own, `small` times those."""

    def __init__(self, grays: list[np.ndarray], still: int, small: float, boxes: list[np.ndarray], left: list[np.ndarray] = (), step: int = 3):
        self.grays, self.still, self.small, self.step = grays, still, small, step
        h, w = grays[0].shape
        self.animals = len(boxes)
        places = [[x - w / 32, y - w / 32, x + w / 32, y + w / 32] for x in (w / 5, w / 2, .8 * w) for y in (h / 5, h / 2, .8 * h)]
        self.boxes = np.array([np.asarray(b, float) * small for b in [*boxes, *left]] + ([] if self.animals else places))
        self.first = np.arange(len(self.boxes)) < self.animals if self.animals else np.arange(len(self.boxes)) >= len(left)
        self.flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        self.plain = np.dstack(np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)))
        self.looks = [_patch(grays[still], b) for b in self.boxes]
        self.kept = {still: (self.boxes, np.ones(len(self.boxes), bool), self.plain)}      # frame: (boxes, followed, each pixel's place on the still)

    def follow(self, way: int, most: int, keep: set[int]) -> int:
        """The last frame, going `way` (-1 or 1) from the still, where most of the animals in view can be followed (on a
        still without any, of nine places instead); the frames `keep` on the way are kept for carry and back."""
        h, w = self.grays[0].shape
        boxes, sure, there = self.kept[self.still]
        at, end = self.still, min(len(self.grays) - 1, max(0, self.still + way * most))
        while at != end:
            to = next((i for i in range(at + way, at + way * self.step, way) if i in keep or i == end), at + way * self.step)
            go = self.flow.calc(self.grays[at], self.grays[to], None)
            come = self.flow.calc(self.grays[to], self.grays[at], None)
            got = [_moved(b, go, come) for b in boxes]
            boxes, sure = np.array([b for b, _ in got]), sure & np.array([ok for _, ok in got])
            q = self.plain + come
            there = cv2.remap(there, q[..., 0], q[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(-1e5, -1e5))
            ok = sure & np.array([not self.animals or _alike(self.grays[to], b, look) for b, look in zip(boxes, self.looks)])
            seen = [k for b, k in zip(boxes[self.first], ok[self.first]) if _inside((b[:2] + b[2:]) / 2, (w, h))]
            if sum(not k for k in seen) > MOST * len(seen):
                break
            at = to
            if at in keep:
                self.kept[at] = (boxes, ok, there)
        return at

    def carry(self, i: int, n: int) -> tuple[np.ndarray, bool]:
        """(where box `n` is in frame i, whether it is surely there)."""
        boxes, ok, _ = self.kept[i]
        return boxes[n] / self.small, bool(ok[n])

    def back(self, i: int, x: float, y: float) -> np.ndarray:
        """The place on the still of a point of frame i."""
        there = self.kept[i][2]
        h, w = there.shape[:2]
        return there[min(h - 1, max(0, int(y * self.small))), min(w - 1, max(0, int(x * self.small)))] / self.small


def _moved(box: np.ndarray, go: np.ndarray, come: np.ndarray) -> tuple[np.ndarray, bool]:
    """A box after one step of flow, by the points of its oval that come back to where they were: shifted and zoomed."""
    h, w = go.shape[:2]
    c, half = (box[:2] + box[2:]) / 2, (box[2:] - box[:2]) / 2
    t = (np.arange(12) + .5) / 6 - 1
    u, v = (a.ravel() for a in np.meshgrid(t, t))
    oval = np.hypot(u, v) <= 1                                           # a box's corners are mostly rock
    p = np.stack([c[0] + u[oval] * half[0], c[1] + v[oval] * half[1]], 1).astype(np.float32)
    p = p[(p[:, 0] >= 0) & (p[:, 0] <= w - 1) & (p[:, 1] >= 0) & (p[:, 1] <= h - 1)]
    if len(p) < 8:
        return box, False
    f = cv2.remap(go, p[:, 0], p[:, 1], cv2.INTER_LINEAR).reshape(-1, 2)
    q = p + f
    r = cv2.remap(come, q[:, 0], q[:, 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(-1, 2)
    good = np.hypot(*(f + r).T) <= max(1.0, OFF * half.mean() * 2)
    if good.sum() < max(8, .4 * len(p)):
        return box + np.tile(np.median(f, 0), 2), False
    m, _ = cv2.estimateAffinePartial2D(p[good], q[good], ransacReprojThreshold=1.0)
    zoom = float(np.hypot(m[0, 0], m[1, 0])) if m is not None else 0
    at = m[:, :2] @ c + m[:, 2] if .7 < zoom < 1.4 else c + np.median(f[good], 0)
    half = half * (zoom if .7 < zoom < 1.4 else 1)
    return np.r_[at - half, at + half], True


def _patch(gray: np.ndarray, box: np.ndarray) -> np.ndarray:
    """What a box and a little around it look like, as 20 x 20 grays around 0; the sum of two patches' product is 1 for the same."""
    c, half = (box[:2] + box[2:]) / 2, np.maximum((box[2:] - box[:2]) * .6, 4)
    m = np.array([[half[0] / 10, 0, c[0] - half[0]], [0, half[1] / 10, c[1] - half[1]]], np.float32)
    g = cv2.GaussianBlur(cv2.warpAffine(gray, m, (20, 20), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                        borderMode=cv2.BORDER_REPLICATE).astype(float), (0, 0), 1.2)
    g -= g.mean()
    return g / max(float(np.sqrt((g * g).sum())), 1e-6)


def _alike(gray: np.ndarray, box: np.ndarray, look: np.ndarray) -> bool:
    """Whether the box still holds what it held on the still, give or take 2 px."""
    return any(float((_patch(gray, box + np.array([x, y, x, y])) * look).sum()) >= SAME for x in (0, -2, 2) for y in (0, -2, 2))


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
    n = len(sample["boxes"])
    left = range(n, n + len(sample["ignore"]))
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
                there = [j for j, b in enumerate(sample["boxes"]) if b[0] == cid]
                per[str(cid)] = judge(shown, there, left, film["field"], size, film["reach"], film["out"])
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


def judge(shown: dict[int, list[list]], there, left, field, size: tuple[int, int], reach: tuple[int, int], out=()) -> list[int]:
    """[animals, found, wrong, twice]: the IDs shown while the still's animals (`there`) and the places nobody could name
    (`left`) can be followed, both as numbers of the field's boxes. An ID whose place on the still is in one of the boxes
    `out` (the same places, on the still) and that is on no animal counts neither way, also when that place can't be followed.
    Left out are IDs outside the part of the picture the still shows, and those next to an animal that is lost at that moment."""
    truth, leave, ids = {}, {}, {}
    for i, rows in shown.items():
        if not reach[0] <= i <= reach[1]:
            continue
        at = {(k, n): field.carry(i, n) for k, group in enumerate((there, left)) for n in group}
        truth[i], leave[i] = ({n: b.tolist() for (g, n), (b, ok) in at.items() if g == k and ok} for k in (0, 1))
        lost = [b for (g, _), (b, ok) in at.items() if g == 0 and not ok]
        animal, ids[i] = np.array([*truth[i].values()], float).reshape(-1, 4), []
        for r in rows:
            x, y = (r[1] + r[3]) / 2, (r[2] + r[4]) / 2
            p = field.back(i, x, y)
            if not _inside(p, size) or any(abs(x - (b[0] + b[2]) / 2) < b[2] - b[0] and abs(y - (b[1] + b[3]) / 2) < b[3] - b[1] for b in lost):
                continue
            ids[i].append(r)
            if any(b[0] <= p[0] <= b[2] and b[1] <= p[1] <= b[3] for b in out) and \
                    not (len(animal) and score.overlaps(np.array(r[1:5], float), animal)[0].max() >= score.ON):
                leave[i]["id", r[0]] = r[1:5]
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
