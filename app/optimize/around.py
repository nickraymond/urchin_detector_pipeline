"""Counting around the checked stills (D237): what each setting finds in the few seconds of video around a Validate or Test
still, counted as the camera does it: a look every so often, the camera's motion taken off between looks, one ID an animal.

A still of a dataset version is fully checked, so the animals on it are the truth without another answer. The tracker runs
from BEFORE seconds ahead of the still; its IDs are compared with the still's animals for up to BESIDE seconds either
side, as far as the picture's motion carries the animals along reliably. Only the part of the picture the still shows is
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
CHECK = 640                              # px: the frames' width for checking the motion
OFF, POINTS = .3, 12                     # the motion is off when a quarter of the followed corners are further from it than this share of
                                         # an animal's size; with fewer corners nobody can tell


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

def read(sample: dict, sizes: set[int], rest) -> dict | None:
    """The seconds around a still: {"size", "fps", "still": its frame, "frames", "looks": {frame: {recording size: picture}},
    "squares" (for the camera's own shift), "at": [3x3 from the still to each frame], "reach": (first, last frame the still's
    animals are followed to)}. None when the still cannot be used: the motion around it cannot be followed."""
    start = max(0.0, sample["at"] - BEFORE)
    times, grays, looks, squares, motions, size = [], [], {}, {}, [], None
    camera = track.Camera()
    fps = _fps(sample["video"])
    every = max(1, round(fps / st.LOOKS_A_SECOND))
    for i, (t, bgr) in enumerate(animals.frames(Path(sample["video"]), start, sample["at"] + BESIDE - start + .5 / fps, FULL)):
        size = (bgr.shape[1], bgr.shape[0])
        times.append(t)
        motions.append(camera.step(bgr))
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        grays.append(cv2.resize(gray, (CHECK, round(CHECK * size[1] / size[0])), interpolation=cv2.INTER_AREA))
        if i % every == 0:
            rest()
            squares[i] = track.square(bgr)
            looks[i] = {r: look.recorded(bgr[:, :, ::-1], r) for r in sizes}
    if abs(size[0] / size[1] - sample["width"] / sample["height"]) > .02:
        return None                                                      # not the video's own picture: cut or turned since
    still = int(np.argmin(np.abs(np.array(times) - sample["at"])))
    if abs(times[still] - sample["at"]) > 1.5 / fps:
        return None
    at = _from(motions, still)
    sides = [np.sqrt(b[3] * b[4]) * CHECK / sample["width"] for b in sample["boxes"]]
    far = OFF * max(4.0, float(np.median(sides)) if sides else CHECK / 16)
    beside = round(BESIDE * fps)
    lo, hi = (reach(grays, at, still, way, beside, far, CHECK / size[0]) for way in (-1, 1))
    if hi - lo < LEAST * fps:
        return None
    return {"size": size, "fps": fps, "every": every, "still": still, "frames": len(times), "looks": looks, "squares": squares,
            "at": at, "reach": (lo, hi)}


def _fps(video: str) -> float:
    cap = cv2.VideoCapture(video)
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) if cap.isOpened() else 0
    finally:
        cap.release()
    if not 1 <= fps <= 1000:
        raise animals.ClipError(f"{Path(video).name} cannot be read. Is its disk connected?")
    return fps


def _from(motions: list[np.ndarray], still: int) -> list[np.ndarray]:
    """3x3 per frame: from the still to that frame."""
    at = animals.places(motions)
    back = np.linalg.inv(at[still])
    return [m @ back for m in at]


def reach(grays: list[np.ndarray], at: list[np.ndarray], still: int, way: int, most: int, far: float, small: float) -> int:
    """The last frame, going `way` (-1 or 1) from the still, where corners followed one by one are still where the motion of
    the whole picture puts them. It is off when the camera moves forward over a bumpy bottom: near things then move more."""
    p0 = cv2.goodFeaturesToTrack(grays[still], 200, .01, 8)
    if p0 is None:
        return still
    last, p, zoom = still, p0, np.diag([small, small, 1.0])
    h, w = grays[still].shape
    for i in range(still + way, still + way * (most + 1), way):
        if not 0 <= i < len(grays):
            break
        q, ok, _ = cv2.calcOpticalFlowPyrLK(grays[i - way], grays[i], p, None, winSize=(15, 15), maxLevel=3)
        b, ok2, _ = cv2.calcOpticalFlowPyrLK(grays[i], grays[i - way], q, None, winSize=(15, 15), maxLevel=3)
        keep = (ok.ravel() == 1) & (ok2.ravel() == 1) & (np.abs(b - p).max(axis=(1, 2)) < 1) \
            & (q[:, 0, 0] >= 0) & (q[:, 0, 1] >= 0) & (q[:, 0, 0] < w) & (q[:, 0, 1] < h)
        p, p0 = q[keep], p0[keep]
        if len(p) < POINTS:
            break
        m = zoom @ at[i] @ np.linalg.inv(zoom)
        want = p0[:, 0] @ m[:2, :2].T + m[:2, 2]
        if np.percentile(np.hypot(*(p[:, 0] - want).T), 75) > far:
            break
        last = i
    return last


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
                per[str(cid)] = judge(shown, there, left, film["at"], size, film["reach"])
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


def judge(shown: dict[int, list[list]], there: dict, left: dict, at: list[np.ndarray], size: tuple[int, int], reach: tuple[int, int]) -> list[int]:
    """[animals, found, wrong, twice]: the IDs shown while the still's animals (`there`) and the places nobody could name
    (`left`) can be followed, those outside the part of the picture the still shows left out."""
    truth, leave, ids = {}, {}, {}
    for i, rows in shown.items():
        if not reach[0] <= i <= reach[1]:
            continue
        truth[i], leave[i] = ({n: track.moved(b, at[i][:2]).tolist() for n, b in group.items()} for group in (there, left))
        back = np.linalg.inv(at[i])
        ids[i] = [r for r in rows if _inside(back @ [(r[1] + r[3]) / 2, (r[2] + r[4]) / 2, 1], size)]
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
