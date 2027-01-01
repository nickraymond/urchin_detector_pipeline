"""The Models page's plot (D262; Nick approved the picture 2027-01-01 9:02 AM PT): accuracy against speed, a snapshot of the
recent training. How a model changes over its runs is Compare's job.

Points: the models scored on the same test set as the newest scored one, the newest of each architecture, type and size.
Accuracy: box mAP50 for both types, the one score they share (a segmenter's table row keeps its mask mAP50, D228).
Speed: the median seconds per test still of that same evaluation, on this computer: reading and tiling the picture, the
model and its decoding; the median leaves out the slow first still. A model scored on another device is left out."""

from __future__ import annotations

import json
import math
import re
import statistics
from functools import lru_cache
from pathlib import Path

from app.evaluate import run as runs
from app.studio.compare import _text, _ticks
from app.studio.models import KIND_ORDER

COLORS = {"YOLOX": "#c026d3", "RF-DETR": "#0b949e"}
OTHER = "#6b6b70"
TITLES = {"detector": "detection", "instance": "segmentation"}


@lru_cache(maxsize=256)
def _seconds(path: Path, stamp: tuple) -> float | None:
    """`stamp` (the file's time and size) makes a changed file count again; the page reloads while a model trains."""
    got = [line["seconds"] for _, line in runs._lines(path) if isinstance(line.get("seconds"), (int, float)) and line["seconds"] > 0]
    return statistics.median(got) if got else None


@lru_cache(maxsize=64)
def _per_tile(path: Path, stamp: tuple) -> float | None:
    """Seconds per tile: what a set of stills of another size costs."""
    got = [line for _, line in runs._lines(path) if line.get("seconds") and line.get("tiles")]
    return sum(line["seconds"] for line in got) / sum(line["tiles"] for line in got) if got else None


def _timed(folder, row: dict) -> dict | None:
    """One model's point, or None when it has no score or no times."""
    sc = row.get("scores") or {}
    if row.get("kind") not in KIND_ORDER or sc.get("map50") is None:
        return None
    at = runs.eval_dir(Path(folder), row["id"], sc["key"])
    try:
        st = (at / "predictions.jsonl").stat()
        device = json.loads((at / "eval.json").read_text()).get("device")
    except (OSError, ValueError):
        return None
    s = _seconds(at, (st.st_mtime_ns, st.st_size))
    return s and {"code": row["code"], "arch": row["arch"], "size": row["arch_size"], "kind": row["kind"], "map50": sc["map50"],
                  "s": s, "per_tile": _per_tile(at, (st.st_mtime_ns, st.st_size)), "test": (re.sub(r"-b[0-9a-f]{8}$", "", sc["key"]), device)}


def points(folder, rows: list[dict]) -> list[dict]:
    """`rows` newest first (models.rows)."""
    got = [p for p in (_timed(folder, r) for r in rows) if p]
    out: dict[tuple, dict] = {}
    for p in got:
        if p["test"] == got[0]["test"]:
            out.setdefault((p["kind"], p["arch"], p["size"]), p)
    return list(out.values())


def _mark(kind: str, color: str, x: float, y: float, title: str = "") -> str:
    at = f'fill="{color}" stroke="#fff" stroke-width="2"><title>{title}</title>'
    if kind == "instance":
        return f'<rect x="{x - 6:.1f}" y="{y - 6:.1f}" width="12" height="12" {at}</rect>'
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6.5" {at}</circle>'


def _log_ticks(lo: float, hi: float) -> list[float]:
    out = [m * 10 ** e for e in range(-4, 4) for m in (1, 2, 5)]
    return [t for t in out if lo <= t <= hi]


def _labels(marks: list[tuple], w: int, numbers: list[tuple] = ()) -> list[tuple]:
    """((x, y), text, anchor) of each point's size, where it covers no point, no other label and none of the
    time axis's `numbers` (their middles). `marks` (x, y, text, is it
    its line's last). In a crowd the line ends get theirs first and a point without room has none: its line is in the
    order of the sizes, the title and the table name it."""
    taken = [(x - 7, y - 7, x + 7, y + 7) for x, y, *_ in marks] + [(x - 14, y - 10, x + 14, y + 2) for x, y in numbers]
    firsts = [i for i, m in enumerate(marks) if m[3]]
    out = []
    for i in firsts + [i for i in range(len(marks)) if i not in firsts]:
        x, y, t, last = marks[i]
        wide, right, under, over = 7.5 * len(t), (x + 11, y + 4, "start"), (x + 11, y + 14, "start"), (x - 9, y - 7, "end")
        for lx, ly, anchor in (right, under, over) if last else (under, over):
            x0 = lx if anchor == "start" else lx - wide
            box = (x0, ly - 10, x0 + wide, ly + 2)
            if box[0] >= 42 and box[2] <= w and not any(box[0] < b[2] and b[0] < box[2] and box[1] < b[3] and b[1] < box[3] for b in taken):
                taken.append(box)
                out.append(((lx, ly), t, anchor))
                break
    return out


def legend(points: list[dict]) -> str:
    seen = dict.fromkeys((p["arch"], p["kind"]) for p in points)
    return "".join(f'<span><svg width="16" height="16" viewBox="0 0 16 16">{_mark(k, COLORS.get(a, OTHER), 8, 8)}</svg>{a} {TITLES[k]}</span>'
                   for a, k in sorted(seen, key=lambda s: (s[1], s[0] != "YOLOX")))


def chart(points: list[dict], w: int, h: int) -> str:
    """Inline SVG; one line per architecture and type through its sizes, the time on a log axis."""
    left, right, top, bottom = 42, 2, 30, 46
    end = w - 66                                   # room for the last label
    ys = _ticks([p["map50"] for p in points], (.01, .02, .05, .1, .2))
    if len(ys) < 2:                                # every score is exactly 1
        ys = [.9, 1.0]
    lo, hi = min(p["s"] for p in points) / 1.35, max(p["s"] for p in points)
    if hi / lo < 5:                                # one model, or all as fast: still room for a tick or two
        lo, hi = lo / 1.5, max(hi, lo / 1.5 * 5)
    x = lambda v: left + math.log(v / lo) / math.log(hi / lo) * (end - left)  # noqa: E731
    y = lambda v: top + (ys[-1] - v) / (ys[-1] - ys[0]) * (h - top - bottom)  # noqa: E731
    s = "".join(f'<line x1="{left}" x2="{w - right}" y1="{y(t):.1f}" y2="{y(t):.1f}" stroke="#dcdce1"/>' + _text(left - 8, y(t) + 4, f"{t:.2f}", "end") for t in ys)
    s += f'<line x1="{left}" x2="{w - right}" y1="{h - bottom}" y2="{h - bottom}" stroke="#141414"/>'
    s += "".join(_text(x(t), h - bottom + 18, f"{t:g}") for t in _log_ticks(lo, hi))
    s += _text(left, top - 14, "MAP50, BOXES", "start") + _text(w - right, h - 4, "SECONDS PER STILL, MAC", "end")
    groups: dict[tuple, list[dict]] = {}
    for p in points:
        groups.setdefault((p["arch"], p["kind"]), []).append(p)
    for (a, _), ps in groups.items():
        ps.sort(key=lambda p: p["s"])
        if len(ps) > 1:
            s += f'<polyline fill="none" stroke="{COLORS.get(a, OTHER)}" stroke-width="2" points="' + " ".join(f'{x(p["s"]):.1f},{y(p["map50"]):.1f}' for p in ps) + '"/>'
    for p in points:
        s += _mark(p["kind"], COLORS.get(p["arch"], OTHER), x(p["s"]), y(p["map50"]),
                   f'{p["code"]} {p["arch"]} {p["size"]}: mAP50 {p["map50"]:.2f}, {p["s"]:.2f} s')
    for at, t, anchor in _labels([(x(p["s"]), y(p["map50"]), p["size"], p is groups[p["arch"], p["kind"]][-1]) for p in points], w,
                                 [(x(t), h - bottom + 18) for t in _log_ticks(lo, hi)]):
        s += _text(*at, t, anchor, True)
    return f'<svg class="c" viewBox="0 0 {w} {h}" role="img" aria-label="Accuracy and speed">{s}</svg>'
