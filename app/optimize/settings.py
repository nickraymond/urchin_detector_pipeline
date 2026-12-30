"""The settings Optimize tries, the N6's speed with each, and the ranking (D221).

A setting: the recording's size ("res", its height), the width each picture is shrunk to ("shrink"), how much the 256 px
windows share ("over", px at least), and a second, coarser look ("second", its width, 0 = off). The levels are those of
the N6 test of 2026-12-29 (doe_numbers.json), so its results and these can be compared.

Speeds are the N6 project's numbers of 2026-12-30 (doe_numbers-20261230T082914-8b2d.json); Tiny's are those of the new Tiny (m8),
timed the same day: 1.8 looks a second live, 877 ms a look for 18 windows and 420 for 8 after a recording. Three live paces are measured
(MEASURED, all 768 px wide, 8 windows, moving); every other figure is worked out from measured parts and shown with "~"."""

from __future__ import annotations

import math

TILE = 256
WIDE = {1080: 1920, 720: 1280, 540: 960, 360: 640}            # a recording's height -> its width
RECORDS = {1080: 17.5, 720: 29.3}                             # frames a second of recording alone, where measured
SHRINK = (1920, 1536, 1280, 1152, 960, 768, 640, 456)
OVERLAP = (64, 16, 112)                                       # the camera app's own rule first, so it names a tie
SECOND = (0, 640, 456)
FACTORS = ("Resolution", "Shrink size", "Windows", "Second look")
SIZES = ("Nano", "Tiny", "Small")
FIRST = {"res": 720, "shrink": 768, "over": 64, "second": 0}  # what a factor stays at when it is not ticked

LIVE = {"Nano": (1.27, 56.0, 25.8), "Tiny": (1.23, 58.7, 49.1),    # stretch, ms a look, ms a window while
        "Small": (1.23, 58.7, 117.4)}                         # recording; Small not measured: the slow end, 27.7 / (4 n + 2)
SHIFT_MS = 18.9                                               # following the camera, part of the ms a look
MEASURED = {("Nano", 720): 3.01, ("Tiny", 720): 1.80, ("Nano", 1080): 1.73}   # looks a second
MODEL_MS = {"Nano": 10.67, "Tiny": 31.1, "Small": 50.1}       # the detector alone on one window; Nano measured
MASKS = 23.35 / 10.67                                         # the segmenter's time over the detector's (Nano, measured)
AT_1080 = {"Nano": 1.73 / 3.01, "Tiny": 1.0, "Small": .15 / .25}   # Tiny, Small: app/studio/compare.py N6_SPEED
AFTER_LOOK = {"Nano": 45.0, "Tiny": 54.4, "Small": 56.0}
AFTER_WINDOW = {"Nano": 22.8, "Tiny": 45.7, "Small": 62.2}
AFTER_SHIFT_MS, READ_MS, LOOKS_A_SECOND = 13.0, 100.0, 5      # a picture read back from the card, as the N6 project says

IN_VIEW_S = (.57, 1.3, 1.97, 2.6, 3.3, 4.0, 4.6, 5.23, 6.0, 7.0)   # how long an animal was in view (131 on 7 clips)
SPREAD, SEEN = 2.0, 3
FEW = 4                                                       # settings of a size, per use, counted on video (D237)


def starts(length: int, over: int = 64) -> list[int]:
    """Where the windows begin along one side, evenly spread, sharing `over` px or more (golden.starts for 64)."""
    n = max(1, math.ceil((length - TILE) / (TILE - over) - .03) + 1)
    return [round(i * max(0, length - TILE) / max(1, n - 1)) for i in range(n)]


def windows(width: int, over: int) -> int:
    """Windows of one 16:9 picture shrunk to `width`."""
    return len(starts(width, over)) * len(starts(round(width * 9 / 16), over))


def count(s: dict) -> int:
    return windows(s["shrink"], s["over"]) + (windows(s["second"], 64) if s["second"] else 0)


def slow(res: int) -> bool:
    """The camera is known to record this size below 25 frames a second."""
    return RECORDS.get(res, 25) < 25


def key(s: dict) -> str:
    return f'{s["res"]}-{s["shrink"]}-{s["over"]}-{s["second"]}'


def first(factor: str, levels) -> int:
    """The level an unticked factor stays at: the usual one, else the nearest there is."""
    want = FIRST[factor]
    return min(levels, key=lambda v: (abs(v - want), v))


def grid(long_side: int, factors) -> list[dict]:
    """Every setting to try on stills of this size. A recording size larger than the stills is left out: it would show
    detail that is not there. Settings that cut the very same windows are one setting."""
    res = [r for r, w in WIDE.items() if w <= long_side] or [360]
    res = res if "Resolution" in factors else [first("res", res)]
    out, seen = [], set()
    for r in res:
        shrink = [w for w in SHRINK if w <= WIDE[r] or (r < 720 and w <= 1152)]
        for w in shrink if "Shrink size" in factors else [first("shrink", shrink)]:
            overs = [o for o in OVERLAP if o < 112 or w <= 1280]
            for over in overs if "Windows" in factors else [FIRST["over"]]:
                for second in SECOND if "Second look" in factors else (0,):
                    cut = (r, w, tuple(starts(w, over)), tuple(starts(round(w * 9 / 16), over)), second)
                    if second > .75 * w or cut in seen:
                        continue
                    seen.add(cut)
                    s = {"res": r, "shrink": w, "over": over, "second": second}
                    out.append({**s, "windows": count(s), "key": key(s)})
    return out


def base(settings: list[dict]) -> dict:
    """The setting nothing was changed in: the usual level of every factor (of those tried)."""
    r = first("res", [s["res"] for s in settings])
    w = first("shrink", [s["shrink"] for s in settings if s["res"] == r])
    return next(s for s in settings if s["res"] == r and s["shrink"] == w and s["over"] == FIRST["over"] and not s["second"])


def looks(settings: list[dict]) -> set[tuple[int, int, int]]:
    """The separate passes over a still that all the settings need: (res, width, overlap)."""
    return {(s["res"], s["shrink"], s["over"]) for s in settings} | {(s["res"], s["second"], 64) for s in settings if s["second"]}


def few_work(settings: list[dict]) -> int:
    """About how many windows the laptop runs per look for a size's best few, before anyone knows which they are."""
    return min(work(settings), round(2 * FEW * sum(s["windows"] for s in settings) / len(settings)))


def work(settings: list[dict]) -> int:
    """Windows the laptop runs per still."""
    return sum(windows(w, over) for _, w, over in looks(settings))


def pace(kind: str, size: str, s: dict, moving: bool) -> tuple[float, bool]:
    """(detections a second while recording, is it an estimate). Small: the slow end of its range. Never more than
    LOOKS_A_SECOND: we ask for no more, and live the camera makes about 3 to 5 whatever it is asked for (N6 project)."""
    n = s["windows"]
    known = kind == "detector" and moving and (s["shrink"], n) == (768, 8) and MEASURED.get((size, s["res"]))
    if known:
        return known, False
    stretch, look, window = LIVE[size]
    ms = stretch * (look + window * n)
    if not moving:
        ms -= stretch * SHIFT_MS
    if kind == "instance":
        ms += stretch * (MASKS - 1) * MODEL_MS[size] * n
    return min(LOOKS_A_SECOND, 1000 / ms * (AT_1080[size] if s["res"] == 1080 else 1)), True


def wait(kind: str, size: str, s: dict, moving: bool, video_s: float = 5) -> float:
    """Seconds the camera needs for `video_s` seconds of recording, afterwards. Always an estimate."""
    window = AFTER_WINDOW[size] + ((MASKS - 1) * MODEL_MS[size] if kind == "instance" else 0)
    return video_s * LOOKS_A_SECOND * (AFTER_LOOK[size] - (0 if moving else AFTER_SHIFT_MS) + window * s["windows"] + READ_MS) / 1000


def _seen(n: int, p: float) -> float:
    """The chance that an animal found on a share p of stills is found on SEEN or more of n looks. The same animals are
    missed look after look, so p differs per animal (a beta spread), as the counted clips show."""
    if n < SEEN:
        return 0.0
    a, b, lg = p * SPREAD, (1 - p) * SPREAD, math.lgamma
    both = lg(a) + lg(b) - lg(a + b)
    return 1 - sum(math.comb(n, k) * math.exp(lg(a + k) + lg(b + n - k) - lg(a + b + n) - both) for k in range(SEEN))


def counted(found: float, a_second: float) -> float:
    """The share of animals the tracker counts live: seen SEEN times while in view. Only used to rank (QC: checked
    against six setups counted on 7 clips, tests/test_optimize.py); the page never shows it."""
    if found <= 0:
        return 0.0
    p, total = min(found, .999), 0.0
    for t in IN_VIEW_S:
        n = min(60.0, a_second * t)
        low = _seen(int(n), p)
        total += low + (n - int(n)) * (_seen(int(n) + 1, p) - low)
    return total / len(IN_VIEW_S)


def f1(found: float, wrong: float) -> float:
    """Found and right in one number; wrong = the share of the detections that is no such animal."""
    right = 1 - wrong
    return 2 * found * right / (found + right) if found + right > 0 else 0.0


def net(found: float, wrong: float) -> float:
    """Animals found minus wrong detections, both per animal there: one wrong takes back one found (D232). Below 0 when more
    is wrong than right."""
    return found - wrong


def net_of_share(found: float, wrong: float) -> float:
    """The same with `wrong` as a share of the detections, for how far chance can move it (runs.noise): finding fewer
    animals at the same share of wrong ones. Nothing right (a share of 1) has nothing left to lose."""
    return net(found, found * wrong / (1 - wrong)) if wrong < 1 else 0.0
