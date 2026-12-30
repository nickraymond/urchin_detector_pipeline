"""The animals in a clip, for a person to count (D223): which stretch of a video to use, the animals found on its looks
followed through every frame, and a person's answers turned into the truth that score.py counts against.

An animal is {"class": id, "score": its best detection, "marks": {frame: box}}: where it was seen. Between and beyond its
marks it is carried by the camera's motion, so this is for animals that stay where they are (urchins, stars,
anemones); a fish that swims off is only right on its marks."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from app.count.track import Camera, Tracker, moved, overlaps

SECONDS, WIDE = 20.0, 1280            # a clip's length; the frames' width for motion and boxes
SMALL = 8                             # px: a box cut smaller than this by the picture's edge is out of view
LOW = .05                             # labels are proposals a person checks: nearly every score may start an animal


class ClipError(RuntimeError):
    """The video cannot be read."""


def stretch(seen: list[tuple[float, int]], length: float, seconds: float = SECONDS) -> float:
    """Where the clip starts in a video of `length` seconds: the stretch with the most animals a still.
    seen = [(a still's time, its animals)]; the earliest of equals, 0 for a short video or one without stills."""
    if length <= seconds or not seen:
        return 0.0
    best, start = -1.0, 0.0
    for t in sorted({min(max(0.0, t), length - seconds) for t, _ in seen}):
        here = [n for at, n in seen if t <= at <= t + seconds]
        mean = sum(here) / len(here) if here else 0
        if mean > best:
            best, start = mean, t
    return start


def frames(path: Path, start: float, seconds: float = SECONDS, wide: int = WIDE):
    """(seconds into the video, BGR picture at most `wide` px across), every frame of the stretch."""
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ClipError(f"{Path(path).name} cannot be read. Is its disk connected?")
        if start:
            cap.set(cv2.CAP_PROP_POS_MSEC, 1000 * start)
        n = 0
        while True:
            ok, f = cap.read()
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000              # after reading: this frame's own time
            if not ok or t >= start + seconds - 1e-4:
                break
            if t < start - 1e-4:                                    # a seek may land on the frame before
                continue
            if f.shape[1] > wide:
                f = cv2.resize(f, (wide, round(f.shape[0] * wide / f.shape[1])), interpolation=cv2.INTER_AREA)
            n += 1
            yield t, f
        if not n:
            raise ClipError(f"{Path(path).name} has no picture at {start:.0f} s.")
    finally:
        cap.release()


def motion(pictures) -> list[np.ndarray]:
    """The camera's motion into each frame from the one before."""
    camera = Camera()
    return [camera.step(f) for f in pictures]


def places(motions: list[np.ndarray]) -> list[np.ndarray]:
    """3x3 per frame: from the clip's first frame to this one."""
    at, out = np.eye(3), []
    for m in motions:
        at = np.vstack([m, [0, 0, 1]]) @ at
        out.append(at)
    return out


def follow(looks: dict[int, list], motions: list[np.ndarray], size: tuple[int, int]) -> list[dict]:
    """Every animal seen on the looks ({frame: [[x0, y0, x1, y1, score, class id], ...]}), each once, by first sight.
    One look is enough and none is forgotten while the clip runs: a person says which are animals."""
    kinds = sorted({int(b[5]) for rows in looks.values() for b in rows})
    trackers = {c: Tracker(True, LOW, LOW, confirm=1, forget=len(motions) + 1) for c in kinds}
    out: dict[tuple, dict] = {}
    for i, m in enumerate(motions):
        rows = looks.get(i)
        for c, tr in trackers.items():
            tr.step(i, size, m, None if rows is None else [b[:5] for b in rows if int(b[5]) == c])
            for k in tr.tracks if rows is not None else ():
                if k.seen == i:
                    a = out.setdefault((c, k.id), {"class": c, "score": 0.0, "marks": {}})
                    a["score"] = max(a["score"], k.score)
                    a["marks"][i] = [round(float(v), 1) for v in k.found]
    return sorted(out.values(), key=lambda a: (min(a["marks"]), a["class"]))


def tapped(point: tuple[float, float], frame: int, kind: int, animals: list[dict], size: tuple[int, int]) -> dict:
    """An animal a person tapped because it was missed: a box around the point, as large as its class usually is."""
    sides = [np.sqrt((b[2] - b[0]) * (b[3] - b[1])) for a in animals if a["class"] == kind for b in a["marks"].values()]
    half = (float(np.median(sides)) if sides else size[0] / 16) / 2
    x, y = point
    return {"class": kind, "score": None, "marks": {frame: [x - half, y - half, x + half, y + half]}}


def _box(marks: dict[int, list], i: int, at: list[np.ndarray], size: tuple[int, int]) -> list[float] | None:
    """An animal's box on frame i, from the marks on both sides of it, the nearer one weighing more."""
    sides = [max((k for k in marks if k <= i), default=None), min((k for k in marks if k >= i), default=None)]
    got = [(1 / (abs(i - k) + .01), moved(marks[k], (at[i] @ np.linalg.inv(at[k]))[:2])) for k in {*sides} - {None}]
    b = sum(w * x for w, x in got) / sum(w for w, _ in got)
    b = np.clip(b, 0, [*size, *size])
    return [float(v) for v in b] if b[2] - b[0] > SMALL and b[3] - b[1] > SMALL else None


def through(animals: dict, motions: list[np.ndarray], size: tuple[int, int]) -> dict[int, dict]:
    """{frame: {name: box}} for every frame an animal is in view."""
    out: dict[int, dict] = {i: {} for i in range(len(motions))}
    if not motions:
        return out
    at = np.array(places(motions))
    back, frame, edge = np.linalg.inv(at), np.arange(len(at)), np.array([*size, *size], float)
    for n, a in animals.items():                            # _box() for all frames at once: a clip has 1,200 at 60 a second
        ks = np.array(sorted(a["marks"]))
        total, weight = np.zeros((len(at), 4)), np.zeros(len(at))
        for j, k in enumerate(ks):
            near = (frame >= (ks[j - 1] if j else 0)) & (frame <= (ks[j + 1] if j + 1 < len(ks) else len(at)))
            near &= (frame == k) | ~np.isin(frame, ks)      # on a mark, that mark alone
            m, b = at[near] @ back[k], np.array(a["marks"][k], float)
            c = m[:, :2, :2] @ ((b[:2] + b[2:4]) / 2) + m[:, :2, 2]
            half = np.outer(np.hypot(m[:, 0, 0], m[:, 1, 0]), (b[2:4] - b[:2]) / 2)
            w = 1 / (np.abs(frame[near] - k) + .01)
            total[near] += w[:, None] * np.hstack([c - half, c + half])
            weight[near] += w
        b = np.clip(total / weight[:, None], 0, edge)
        for i in np.flatnonzero((b[:, 2] - b[:, 0] > SMALL) & (b[:, 3] - b[:, 1] > SMALL)):
            out[int(i)][n] = b[i].tolist()
    return out


def settle(animals: list[dict], answers: dict[int, object]) -> tuple[dict[int, dict], dict[int, dict]]:
    """(the animals to count, the ones nobody could name), by their place in `animals`. An answer is "yes", "no",
    "leave" (Can't tell, Several merged) or {"same": number}; an animal without an answer is left out like "leave", so a
    half-checked clip never calls a setting wrong."""
    def head(n: int) -> int:
        been = []
        while isinstance(answers.get(n), dict) and n not in been:
            been.append(n)
            n = answers[n]["same"]
        if n in been:                                       # animals that point at each other: the first of the circle
            return min(been[been.index(n):])                # stands, not one that only leads into it (QC of PR 359)
        return n

    keep, leave = {}, {}
    for n, a in enumerate(animals):
        first = head(n)
        said = answers.get(first)
        if isinstance(said, dict):
            said = "yes"
        if said == "no":
            continue
        group = keep if said == "yes" else leave
        whole = group.setdefault(first, {"class": animals[first]["class"], "score": animals[first]["score"], "marks": {}})
        whole["marks"].update({k: b for k, b in a["marks"].items() if k not in whole["marks"] or n == first})
    return keep, leave


def nearest(animals: list[dict], n: int, motions: list[np.ndarray], size: tuple[int, int], many: int = 3) -> list[int]:
    """"Same as which?": the animals of its class that come closest to animal n while either is marked, closest first."""
    at, mine, far = places(motions), animals[n], []
    for k, a in enumerate(animals):
        if k == n or a["class"] != mine["class"]:
            continue
        best = None
        for i in {*mine["marks"], *a["marks"]}:
            x, y = _box(mine["marks"], i, at, size), _box(a["marks"], i, at, size)
            if x and y:
                d = float(np.hypot((x[0] + x[2] - y[0] - y[2]) / 2, (x[1] + x[3] - y[1] - y[3]) / 2))
                d *= 1 - float(overlaps(np.array(x), np.array([y]))[0][0])
                best = d if best is None else min(best, d)
        if best is not None:
            far.append((best, k))
    return [k for _, k in sorted(far)[:many]]
