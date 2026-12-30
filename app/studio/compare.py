"""Compare (D218; Nick approved the page 2026-12-29 5:19 PM PT): each model size's accuracy on the golden set, its speed on
the N6, and how its versions did.

Accuracy: `<model folder>/golden.json` (app/evaluate/golden.py), written when a model finishes training. A version is a
trained model of that size, oldest first, archived ones too. `<project>/golden_before.json` can add versions trained
outside this project: [{"type", "id", "date", "map50", "found", "correct"}].

Speed: measured by the N6 project on the board, 2026-12-29, 34 windows of 256 px per picture (N6_SPEED, N6_PICTURE_S):
bench/results/2026-12-29_n6_yolox_small_tiny.md in the bristlemouth-camera-n6 repo. The N6 always detects on 1280 px copies of the
picture, so one accuracy holds for every camera setting and only the speed changes.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from app.evaluate import golden, listing
from app.train import models

SIZES = (("Nano", "yolox-nano-relu6-conv", "#c026d3"), ("Tiny", "yolox-tiny-conv", "#0b949e"),
         ("Small", "yolox-s-conv", "#4c1d95"))
SCORES = (("map50", "mAP50"), ("found", "Found"), ("correct", "Correct"))
# camera setting, frames a second kept while detecting, line color, whole-picture detections a second by size
N6_SPEED = (("1080p", "15–16 fps", "#0b3c8c", {"Nano": .46, "Tiny": .45, "Small": .15}),
            ("720p", "25–29 fps", "#2a78d6", {"Nano": .85, "Tiny": .41, "Small": .25}),
            ("720p", "18–22 fps", "#7fb2ee", {"Nano": 1.49, "Tiny": .63, "Small": .33}))
N6_PICTURE_S = {"Nano": .61, "Tiny": 1.34, "Small": 2.00}        # one whole picture (34 tiles), not recording


def _before(folder: Path) -> list[dict]:
    """golden_before.json's usable rows; a broken file or row is left out, never an error on the page."""
    try:
        rows = json.loads((Path(folder) / "golden_before.json").read_text())
    except (OSError, ValueError):
        return []
    rows = [golden.clean(r) for r in rows] if isinstance(rows, list) else []
    return [r for r in rows if r and isinstance(r.get("date"), str) and isinstance(r.get("type"), str)]


def versions(folder: Path) -> dict[str, list[dict]]:
    """{size: [{"v": "v1", "id", "date", "map50", "found", "correct"}]}, oldest first; only scored ones."""
    got, top = _before(folder), models.root(folder)
    for mdir in top.iterdir() if top.is_dir() else []:
        r = golden.result(mdir)
        if r:
            row = listing.row(folder, mdir.name)
            got.append({"type": row.get("type"), "id": mdir.name, "date": row.get("date") or "", **r})
    return {name: [{**r, "v": f"v{i}"} for i, r in enumerate(sorted((r for r in got if r["type"] == t),
                                                                   key=lambda r: r["date"]), 1)]
            for name, t, _ in SIZES}


def page(folder: Path, score: str) -> dict:
    """The cards and both charts' numbers. A card shows the size's best version, and what it gained on the one before."""
    got, cards = versions(folder), []
    for name, _, color in SIZES:
        rows = got[name]
        best = max(rows, key=lambda r: r["map50"], default=None)
        i = rows.index(best) if best else 0
        cards.append({"name": name, "color": color, "best": best, "picture_s": N6_PICTURE_S[name],
                      "gain": round(best["map50"], 2) - round(rows[i - 1]["map50"], 2) if i else None})
    return {"cards": cards, "versions": got, "any": any(got.values()), "score": score if score in dict(SCORES) else "map50"}


def _mark(name: str, x: float, y: float, title: str) -> str:
    c = next(c for n, _, c in SIZES if n == name)
    at = f'fill="{c}" stroke="#fff" stroke-width="2"><title>{title}</title>'
    if name == "Nano":
        return f'<rect x="{x - 5:.1f}" y="{y - 5:.1f}" width="10" height="10" {at}</rect>'
    if name == "Tiny":
        return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5.5" {at}</circle>'
    return f'<path d="M{x:.1f} {y - 7:.1f}l7 7l-7 7l-7 -7z" {at}</path>'


def _text(x: float, y: float, t: str, anchor: str = "middle", strong: bool = False) -> str:
    return f'<text{" class=d" if strong else ""} x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}">{t}</text>'


def _axes(w: int, h: int, box: tuple, ys: list[float], y, fmt: str, xs: list[tuple[float, str]], label: str) -> str:
    left, right, top, bottom = box
    s = "".join(f'<line x1="{left}" x2="{w - right}" y1="{y(t):.1f}" y2="{y(t):.1f}" stroke="#dcdce1"/>'
                + _text(left - 8, y(t) + 4, format(t, fmt), "end") for t in ys)
    s += "".join(_text(x, h - bottom + 18, t) for x, t in xs)
    return s + (f'<line x1="{left}" x2="{w - right}" y1="{h - bottom}" y2="{h - bottom}" stroke="#141414"/>'
                + _text(w - right, h - 4, label, "end"))


def _ticks(values: list[float], steps: tuple) -> list[float]:
    """Round ticks around the values, at most 1."""
    lo, hi = min(values), max(values)
    step = next((s for s in steps if (hi - lo) / s <= 5), steps[-1])
    a, b = math.floor(lo / step + 1e-9), math.ceil(hi / step - 1e-9)
    b = max(b, a + 1)
    return [round(k * step, 4) for k in range(a, b + 1) if k * step <= 1 + 1e-9]


def _apart(labels: list[tuple], gap: float = 15) -> list[tuple]:
    """(x, y, text, anchor) labels, the ones that would touch moved up."""
    out: list[tuple] = []
    for x, y, t, a in sorted(labels, key=lambda v: -v[1]):
        while hit := [oy for ox, oy, *_ in out if abs(x - ox) < 60 and abs(y - oy) < gap]:
            y = min(hit) - gap
        out.append((x, y, t, a))
    return out


def speed_chart(cards: list[dict], w: int, h: int) -> str:
    """One line per camera setting through the sizes' best versions: accuracy against detections a second."""
    acc = {c["name"]: c["best"]["map50"] for c in cards if c["best"]}
    if not acc:
        return ""
    box = left, right, top, bottom = (42, 30, 34, 46)
    x = lambda v: left + v / 1.6 * (w - left - right)  # noqa: E731
    low = min(acc, key=acc.get)                    # the settings' names stand under the size with the lowest accuracy
    names = sorted((x(per[low]), what, fps) for what, fps, _, per in N6_SPEED)
    apart = min(b[0] - a[0] for a, b in zip(names, names[1:])) >= 64
    room = 44 if apart else 16 * len(names) + 12   # px kept free for them between the lowest point and the axis
    ys = _ticks(list(acc.values()), (.01, .02, .05, .1, .2))
    y = lambda v: top + (ys[-1] - v) / (ys[-1] - ys[0]) * (h - top - bottom - room)  # noqa: E731
    s = _axes(w, h, box, ys, y, ".2f", [(x(t), f"{t:g}") for t in (0, .5, 1, 1.5)], "DETECTIONS PER SECOND")
    s += _text(left, top - 14, "MAP50", "start")
    under = ""
    for k, (at, what, fps) in enumerate(names):
        if apart:
            under += _text(at, y(acc[low]) + 22, what, strong=True) + _text(at, y(acc[low]) + 37, fps)
        else:                                      # too close: one line each, the leftmost lowest, tied to its point
            ty = y(acc[low]) + 8 + 16 * (len(names) - k)
            s += f'<path d="M{at:.1f} {y(acc[low]):.1f}V{ty - 4:.1f}h5" fill="none" stroke="#9a9aa0"/>'
            under += (f'<text x="{at + 8:.1f}" y="{ty:.1f}"><tspan class="d">{what}</tspan> {fps}</text>')
    for _, _, color, per in N6_SPEED:
        s += (f'<polyline fill="none" stroke="{color}" stroke-width="2.5" points="'
              + " ".join(f"{x(per[n]):.1f},{y(v):.1f}" for n, v in acc.items()) + '"/>')
    s += under
    for what, fps, _, per in N6_SPEED:
        for n, v in acc.items():
            s += _mark(n, x(per[n]), y(v), f"{n}, {what} {fps}: {per[n]:.2f} a second, mAP50 {v:.2f}")
    fast = N6_SPEED[-1][3]
    for lx, ly, t, a in _apart([(x(fast[n]) + (7 if n != "Nano" else 0), y(v) + (-7 if n != "Nano" else -13), n,
                                 "start" if n != "Nano" else "middle") for n, v in acc.items()]):
        s += _text(lx, ly, t, a, True)
    return f'<svg class="c" viewBox="0 0 {w} {h}" role="img" aria-label="Accuracy and speed while recording">{s}</svg>'


def version_chart(got: dict[str, list[dict]], score: str, w: int, h: int) -> str:
    rows = {n: [(i, r[score]) for i, r in enumerate(rs) if r.get(score) is not None] for n, rs in got.items()}
    rows = {n: r for n, r in rows.items() if r}
    if not rows:
        return ""
    box = left, right, top, bottom = (42, 60, 14, 42)
    n = max(len(r) for r in got.values())
    ys = _ticks([.5, 1, *(v for r in rows.values() for _, v in r)], (.1, .2))       # as Nick approved: 0.5 to 1.0
    y = lambda v: top + (ys[-1] - v) / (ys[-1] - ys[0]) * (h - top - bottom)  # noqa: E731
    first, room = left + 60, w - left - right - 80
    x = lambda i: first + i * min(room / max(1, n - 1), 330)  # noqa: E731
    every = next(k for k in range(1, n + 1) if k * (x(1) - x(0)) >= 34)     # names that would touch: every 2nd, 3rd ...
    s = _axes(w, h, box, ys, y, ".1f", [(x(i), f"v{i + 1}") for i in range(n) if (n - 1 - i) % every == 0], "VERSION")
    labels = []
    for name, _, color in SIZES:
        if name not in rows:
            continue
        off = {"Nano": 0, "Tiny": -9, "Small": 9}[name]
        at = [(x(i) + off, y(v)) for i, v in rows[name]]
        if len(at) > 1:
            s += f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in at)}"/>'
        for (a, b), (i, v) in zip(at, rows[name]):
            s += _mark(name, a, b, f"{name} v{i + 1}: {v:.2f}")
        a, b = at[-1]
        labels.append((a - 12, b + 4, name, "end") if name == "Tiny" else (a + 12, b + 4, name, "start"))
    s += "".join(_text(a, b, t, k, True) for a, b, t, k in _apart(labels))
    return f'<svg class="c" viewBox="0 0 {w} {h}" role="img" aria-label="Versions">{s}</svg>'
