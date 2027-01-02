"""Compare (D218, D269; Nick approved the pictures 2027-01-01 4:12 PM PT): how the models did over their runs, one test set at a
time, detection and segmentation apart.

A test set is the golden set (app/evaluate/golden.py; YOLOX models, by their boxes) or the Test part of a dataset one of the
runs was scored on. Scores of two sets are never in one chart or one gain, and on a Test neither are those of runs that cut their
stills at one factor and by each still's height (D270): those have a line each. A run without a score on the picked set can be
scored on it (app/studio/score.py on_set), unless it learned from those stills (app/train/clean.py) or lacks a class.
Archived runs stay when they have a score. `<project>/golden_before.json` can add detectors trained outside this project:
[{"type", "id", "date", "map50", "found", "correct"}].

Speed: seconds per still of the run's evaluation on this computer; with the golden set a detector's on the N6, measured by the
N6 project on the board, 2026-12-29, 34 windows of 256 px per picture (N6_SPEED, N6_PICTURE_S):
bench/results/2026-12-29_n6_yolox_small_tiny.md in the bristlemouth-camera-n6 repo. The N6 always detects on 1280 px copies of the
picture, so one accuracy holds for every camera setting and only the speed changes.
"""

from __future__ import annotations

import html
import json
import math
import re
from pathlib import Path

from app.evaluate import golden
from app.evaluate import run as runs
from app.studio import ids
from app.train import clean, models, tiles

GOLDEN = "golden"
KINDS = {"detector": "detection", "instance": "segmentation"}         # kind -> the page's ?kind=
SCORES = (("map50", "mAP50"), ("found", "Found"), ("correct", "Correct"))
SIZES = {"yolox-nano-relu6-conv": "Nano", "yolox-tiny-conv": "Tiny", "yolox-s-conv": "Small"}      # the N6's three, and golden_before's
ORDER = ("Nano", "Tiny", "Small", "Medium", "Base", "Large", "XL", "2XL")
# the hue is the architecture's, as on Models' plot; the shade is the size's, darker for larger
SHADES = {"YOLOX": {"Nano": "#d946ef", "Tiny": "#a21caf", "Small": "#4a044e", "Medium": "#2e0231"},
          "RF-DETR": {"Nano": "#7ccad0", "Small": "#56b9c0", "Medium": "#30a6ae", "Base": "#30a6ae", "Large": "#0b949e", "XL": "#08727a", "2XL": "#054b50"}}
OTHER = "#6b6b70"
TILES = 34                                                    # of one golden still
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


def color(arch: str, size: str) -> str:
    return SHADES.get(arch, {}).get(size, OTHER)


def test_set(key: str) -> str:
    """An eval's key without the mark of newer weights."""
    return re.sub(r"-b[0-9a-f]{8}$", "", key)


def _eval(r: dict, key: str) -> dict | None:
    """The run's newest evaluation on test set `key`, of today's weights."""
    return next((e for e in r["evals"] if test_set(e["key"]) == key and not e["stale"]), None)


def _recipe(folder, mid: str) -> dict:
    try:
        return models.read_recipe(models.root(folder) / mid)
    except models.ModelError:
        return {}


def _on_golden(recipe: dict, gold: dict | None) -> bool:
    try:
        return bool(gold) and golden.takes(recipe, gold)
    except (KeyError, AttributeError):
        return False


def sets(folder: Path, kind: str, rows: list[dict], gold: dict | None, before: list[dict], truth: str | None) -> list[dict]:
    """[{"key", "name"}], the golden set first, then the newest dataset's Test. `rows`: this kind's."""
    out, found = [], {}
    done = [g for r in rows if (g := golden.result(models.root(folder) / r["id"]))]
    if before or done or any(r["has_best"] and _on_golden(_recipe(folder, r["id"]), gold) for r in rows):
        out.append({"key": GOLDEN, "name": (gold or {}).get("name") or next((g["set"] for g in done if g.get("set")), "Golden set"),
                    "scored": bool(before) or any(g.get("truth_sha256") == truth for g in done)})
    for r in rows:
        for e in r["evals"]:
            m = runs.TEST_SET.match(test_set(e["key"]))
            if m and not m[3] and not e["stale"] and not e["outside"]:
                found.setdefault(m[0], (int(m[1]), e["frames"]))
    for key, (version, stills) in sorted(found.items(), key=lambda x: (-x[1][0], x[0])):
        name = ids.dataset_name(folder, version) or ids.dataset_code(version)
        out.append({"key": key, "name": f"{name} Test · {stills} still{'' if stills == 1 else 's'}", "version": version, "stills": stills, "scored": True})
    for x in out:                                  # the same Test for other classes: say which
        if sum(y["name"] == x["name"] for y in out) > 1:
            x["name"] += " · " + x["key"].split("-")[1][:4]
    return out


def _mean(classes: dict, ids_: list[int], fig: str) -> float | None:
    vals = [v for c in ids_ if (v := ((classes.get(str(c)) or {}).get(fig) or {}).get("value")) is not None]
    return sum(vals) / len(vals) if vals else None


def _score(folder: Path, r: dict, key: str, ids_: list[int]) -> dict:
    """The run's figures on a dataset's Test: means over the set's classes, and the seconds per still there; {} without."""
    from app.studio import plot
    e = _eval(r, key)
    if e is None:
        return {}
    at = runs.eval_dir(folder, r["id"], e["key"])
    try:
        m, st = json.loads((at / "metrics.json").read_text()), (at / "predictions.jsonl").stat()
    except (OSError, ValueError):
        return {}
    boxes = m.get("classes") or {}
    top = _mean((m.get("masks") or {}).get("classes") or {}, ids_, "mask_ap50") if r["kind"] == "instance" else _mean(boxes, ids_, "ap50")
    return {"done": True, "map50": top, "found": _mean(boxes, ids_, "recall"), "correct": _mean(boxes, ids_, "precision"),
            "s": plot._seconds(at, (st.st_mtime_ns, st.st_size))}


def _speed(folder: Path, r: dict, tiles: int = 0) -> float | None:
    """Seconds per still in the run's newest evaluation, or for `tiles` tiles at its time per tile."""
    from app.studio import plot
    for e in r["evals"]:
        at = runs.eval_dir(folder, r["id"], e["key"])
        try:
            st = (at / "predictions.jsonl").stat()
        except OSError:
            continue
        stamp = (st.st_mtime_ns, st.st_size)
        s = (plot._per_tile(at, stamp) or 0) * tiles if tiles else plot._seconds(at, stamp)
        if s:
            return s
    return None


def _cannot(folder: Path, r: dict, recipe: dict, at: dict, ids_: list[int], gold: dict | None) -> tuple[str, str]:
    """("", "") when the run can be scored on the set, else (its status on the page, why)."""
    if at["key"] == GOLDEN:
        if gold is None:
            return "Not scored", "The golden set is not there."
        if not _on_golden(recipe, gold):
            other = golden.other_name(recipe, gold) if recipe.get("arch") and recipe.get("train") else ""
            return "Not scored here", (f'Its class is "{other}", the golden set\'s is "{gold["class"]}".' if other else
                                       f'The golden set scores YOLOX models that find "{gold["class"]}" only.')
        return "", ""
    train = recipe.get("train") or {}
    if r["outside"] or not train.get("dataset") or train.get("trainer") not in runs.PREDICTORS:
        return "Not scored here", "It is scored on its own test set only."
    if not ids_ or set(ids_) - set(train.get("class_ids") or []):
        return "Not scored here", "It doesn't know every class of this test set."
    return "", ""


def _saw(folder: Path, r: dict, at: dict) -> tuple[str, str]:
    """A run that learned from the set's stills has no honest score on it. What can't be read counts, but on its own dataset."""
    if at["key"] == GOLDEN:
        return "", ""
    try:
        if clean.learned_from(folder, at["version"], r["id"], clean.SCORED[:1]):
            return "Learned from it", "It, or the model it started from, learned from a dive or still of this test set."
    except clean.Unknown as e:
        if r["version"] != at["version"]:
            return "Not scored here", f"What it learned from can't be read ({e})."
    return "", ""


def _truth(folder: Path, rows: list[dict], gold: dict | None) -> str | None:
    """Which version of the golden set the page shows: today's, or without the set that of the newest score. Scores of two
    versions never share a line (QC on PR 398)."""
    if gold:
        return gold["truth_sha256"]
    had = [(p.stat().st_mtime, g.get("truth_sha256")) for r in rows
           if (g := golden.result(models.root(folder) / r["id"])) and (p := models.root(folder) / r["id"] / golden.RESULT)]
    return max(had, key=lambda x: x[0])[1] if had else None


def _row(folder: Path, r: dict, at: dict, ids_: list[int], gold: dict | None, truth: str | None, job: dict | None) -> dict:
    """One run on the picked set."""
    recipe = _recipe(folder, r["id"])
    out = {"id": r["id"], "code": r["code"], "name": r["label"], "arch": r["arch"], "size": r["arch_size"], "type": r["model_type"],
           "date": r["date"], "dataset": r["dataset_name"] or r["dataset"], "map50": None, "found": None, "correct": None,
           "s": None, "status": r["status"], "css": r["css"], "why": "", "can": False, "cost": 0, "archived": r["archived"],
           "by_height": _by_height(folder, r, at["key"], recipe)}
    if r["status"] != "Trained":                   # the model list's own word: Paused 5 %, Training 40 %
        return out
    status, why = _saw(folder, r, at)
    if not status:
        if at["key"] == GOLDEN:
            mdir = models.root(folder) / r["id"]
            had = golden.result(mdir)
            got = {} if had is None or had.get("truth_sha256") != truth or _on_golden(recipe, gold) and golden.due(mdir, gold) else {"done": True, **had}
        else:
            got = _score(folder, r, at["key"], ids_)
        if got:
            out.update({k: got.get(k) for k in ("map50", "found", "correct", "s")})
            return {**out, "done": True, **({"status": "Archived", "css": ""} if r["archived"] else {})}
        status, why = _cannot(folder, r, recipe, at, ids_, gold)
    if not status and job:
        if job["state"] in ("queued", "running", "scheduled", "pausing"):
            return {**out, "status": "Scoring", "css": "runn", "scoring": True}
        if job["state"] in ("paused", "interrupted"):
            return {**out, "status": "Scoring paused", "css": "", "why": "Resume it on Jobs."}
        if job["state"] in ("failed", "error"):
            why = job.get("message") or job.get("stop_reason") or ""
            status = "Scoring failed"
    can = not status or status == "Scoring failed"
    return {**out, "status": status or "Not scored", "css": "", "why": why, "can": can and not r["archived"]}


def _by_height(folder: Path, r: dict, key: str, recipe: dict) -> bool | None:
    """Are this run's stills scaled by their own height (D270), not by one factor: as its score on the set was made, else as
    its recipe says. None: not known before its first start, and on the golden set, which has one way for every model."""
    if key == GOLDEN:
        return None
    scale = (recipe.get("train") or {}).get("eval_scale")
    if e := _eval(r, key):
        try:
            scale = json.loads((runs.eval_dir(folder, r["id"], e["key"]) / "eval.json").read_text()).get("eval_scale") or scale
        except (OSError, ValueError):
            pass
    return tiles.per_height(scale) is not None if scale else False if r["status"] == "Trained" else None


def _groups(rows: list[dict]) -> list[dict]:
    """The runs of each architecture and size, oldest first, with what each gained on the scored run before it."""
    by: dict[tuple, list[dict]] = {}
    newest = {(r["arch"], r["size"], r["type"]): r["by_height"] for r in rows if r.get("by_height") is not None}
    for r in rows:
        k = (r["arch"], r["size"], r["type"])
        way = r.get("by_height")
        by.setdefault((*k, newest.get(k, False) if way is None else way), []).append(r)
    place = lambda k: (k[0] != "YOLOX", k[0], ORDER.index(k[1]) if k[1] in ORDER else len(ORDER), k[2], not k[3])  # noqa: E731
    out = []
    for arch, size, kind, way in sorted(by, key=place):
        twice = len({k[2] for k in by if k[:2] == (arch, size)}) > 1           # two builds of one size never share a line
        fixed = not way and (arch, size, kind, True) in by          # nor do two scales: the older way is hollow and dashed
        rs, last = by[arch, size, kind, way], None
        for r in rs:
            r["gain"] = None if r["map50"] is None or last is None else round(round(r["map50"], 2) - round(last, 2), 2)
            last = r["map50"] if r["map50"] is not None else last
        out.append({"arch": arch, "size": size, "name": f"{arch} {size}" + (f" {kind}" if twice else "") + (", fixed scale" if fixed else ""),
                    "color": color(arch, size), "fixed": fixed, "runs": rs,
                    "best": max((r for r in rs if r["map50"] is not None), key=lambda r: r["map50"], default=None)})
    return out


def page(folder: Path, rows: list[dict], kind: str, key: str, score: str, gold: dict | None, jobs: dict[tuple, dict]) -> dict:
    """What the page shows. `rows`: the model list's, newest first, archived ones too; `gold`: the golden set's settings or
    None; `jobs`: (model id, test set) -> its newest scoring job."""
    folder = Path(folder)
    mine = [r for r in rows if r["kind"] == kind and r["status"] not in ("Stopped", "Failed")]
    before = [r for r in _before(folder) if r["type"] in SIZES] if kind == "detector" else []
    truth = _truth(folder, rows, gold)
    have = sets(folder, kind, mine, gold, before, truth)
    at = next((s for s in have if s["key"] == key), None)
    if at is None:                                 # detectors: the golden set, which every one of them shares
        at = next((s for s in have if s["scored"] and (s["key"] != GOLDEN or kind == "detector")), have[0] if have else None)
    got = {"kind": kind, "sets": have, "at": at, "score": score if score in dict(SCORES) else "map50", "groups": [], "cards": [],
           "any": False, "can": [], "failed": [], "cost": 0, "active": False, "n6": False, "names": False, "masks": kind == "instance" and bool(at) and at["key"] != GOLDEN}
    if at is None:
        return got
    ids_ = [] if at["key"] == GOLDEN else runs.set_classes(folder, at["key"]) or []
    shown = [r for r in (_row(folder, r, at, ids_, gold, truth, jobs.get((r["id"], at["key"]))) for r in reversed(mine)) if r.get("done") or not r["archived"]]
    if at["key"] == GOLDEN:
        old = [{"id": "", "code": "–", "name": re.split(r"[ /]m\d+-", str(r.get("id") or ""))[0], "arch": "YOLOX", "size": SIZES[r["type"]], "type": r["type"],
                "date": r["date"][:10], "dataset": "–", **{k: r[k] for k in ("map50", "found", "correct")}, "s": None, "status": "Trained",
                "css": "done", "why": "", "can": False, "done": True} for r in sorted(before, key=lambda r: r["date"])]
        shown = old + shown
    shown.sort(key=lambda r: r["date"])            # stable: a day's runs stay in the order they were made
    groups = _groups(shown)
    n6 = at["key"] == GOLDEN and kind == "detector"
    for g in groups:
        b = g["best"]
        if b:
            s = N6_PICTURE_S.get(SIZES.get(b["type"])) if n6 else b["s"]
            got["cards"].append({**g, "s": s, "where": "N6, full frame" if n6 else "Mac, per still"})
    can = [r for r in shown if r["can"]]
    if can:
        by, tiles = {r["id"]: r for r in mine}, TILES if at["key"] == GOLDEN else 0
        each = [_speed(folder, by[r["id"]], tiles) for r in can]
        known = [s for s in each if s]
        stills = len(gold["truth"]) if at["key"] == GOLDEN else at["stills"] or 0
        got["cost"] = sum(s or sum(known) / len(known) for s in each) * stills + 5 * len(can) if known else 0       # 5 s: loading a model
    failed: dict[str, list[str]] = {}
    for r in shown:
        if r["status"] == "Scoring failed" and r["why"]:
            failed.setdefault(r["why"], []).append(r["code"])
    return {**got, "groups": groups, "failed": [f"{', '.join(codes)} not scored: {why}" for why, codes in failed.items()],
            "names": any(r["name"] for r in shown), "any": any(r["map50"] is not None for r in shown), "can": [r["id"] for r in can],
            "active": any(r.get("scoring") or r["css"] == "runn" for r in shown), "n6": n6 and any(SIZES.get(g["best"]["type"]) for g in groups if g["best"])}


def _mark(kind: str, fill: str, x: float, y: float, title: str = "", hollow: bool = False) -> str:
    """A circle is a detector, a square a segmenter, as on Models' plot."""
    if hollow:
        at = f'fill="#fff" stroke="{fill}" stroke-width="2.5"><title>{title}</title>'
        return (f'<rect x="{x - 5:.1f}" y="{y - 5:.1f}" width="10" height="10" {at}</rect>' if kind == "instance" else
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" {at}</circle>')
    at = f'fill="{fill}" stroke="#fff" stroke-width="2"><title>{title}</title>'
    if kind == "instance":
        return f'<rect x="{x - 6:.1f}" y="{y - 6:.1f}" width="12" height="12" {at}</rect>'
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" {at}</circle>'


def legend(got: dict) -> str:
    """"" for one line, which its own label names."""
    gs = [g for g in got["groups"] if g["best"]]
    return "" if len(gs) < 2 else "".join(f'<span><svg width="16" height="16" viewBox="0 0 16 16">{_mark(got["kind"], g["color"], 8, 8, hollow=g.get("fixed"))}</svg>{g["name"]}</span>' for g in gs)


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


def _list(labels: list[tuple], gap: float = 15) -> list[tuple]:
    """The labels with one x, `gap` apart and in the order of their marks, each as near to its own as that allows."""
    out = []
    for at in sorted({v[0] for v in labels}):
        groups: list[list] = []                    # [labels, the height of the first]
        for v in sorted((v for v in labels if v[0] == at), key=lambda v: v[1]):
            groups.append([[v], v[1]])
            while len(groups) > 1 and groups[-1][1] < groups[-2][1] + gap * len(groups[-2][0]):
                vs = groups[-2][0] + groups.pop()[0]
                groups[-1] = [vs, sum(o[1] - n * gap for n, o in enumerate(vs)) / len(vs)]
        out += [(x, y + n * gap, t, a) for vs, y in groups for n, (x, _, t, a) in enumerate(vs)]
    return out


def _clear(labels: list[tuple], marks: list[tuple], top: float, bottom: float, gap: float = 15) -> list[tuple]:
    """(x, y, text, anchor) labels right of their line's last mark, each at the nearest height that is free of the other
    labels and of every mark; where none is, it stays."""
    out: list[tuple] = []
    for x, y, t, a in sorted(labels, key=lambda v: -v[1]):
        end = x + 7.5 * len(t)
        free = lambda v: (not any(ox < end and x < ox + 7.5 * len(o) and abs(v - oy) < gap for ox, oy, o, _ in out)  # noqa: E731
                          and not any(x - 7 < mx < end + 7 and abs(v - 4 - my) < 12 for mx, my in marks))
        tries = [v for k in range(60) for v in (y - 3 * k, y + 3 * k) if top <= v <= bottom]
        out.append((x, next((v for v in tries if free(v)), y), t, a))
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
            s += _mark("detector", SHADES["YOLOX"][n], x(per[n]), y(v), f"{n}, {what} {fps}: {per[n]:.2f} a second, mAP50 {v:.2f}")
    fast = N6_SPEED[-1][3]
    at = []
    for n, v in acc.items():
        px, faster = x(fast[n]), min((m for m in acc if fast[m] > fast[n]), key=fast.get, default=None)
        if faster and acc[faster] > v:             # the line goes up from here: the name stands clear of it
            at.append((px - 7, y(v) - 9, n, "end") if y(v) + 30 > y(acc[low]) else (px - 1, y(v) + 22, n, "middle"))
        else:
            at.append((px, y(v) - 13, n, "middle") if n == "Nano" else (px + 7, y(v) - 7, n, "start"))
    for lx, ly, t, a in _apart(at):
        s += _text(lx, ly, t, a, True)
    return f'<svg class="c" viewBox="0 0 {w} {h}" role="img" aria-label="Accuracy and speed while recording">{s}</svg>'


def n6_chart(got: dict, w: int, h: int) -> str:
    return speed_chart([{"name": SIZES[g["best"]["type"]], "best": g["best"]} for g in got["groups"] if g["best"] and g["best"]["type"] in SIZES], w, h)


def _columns(groups: list[dict]) -> list[dict]:
    """[{"date", "dataset", "runs": {group's place: run}}], left to right: one column for the runs of a day on one dataset. A
    group's next run always stands to the right of its last."""
    cols: list[dict] = []
    last: dict[int, int] = {}
    todo = sorted(((r["date"], n, k, r) for k, g in enumerate(groups) for n, r in enumerate(g["runs"])), key=lambda x: x[:3])
    for date, _, k, r in todo:
        i = next((i for i, c in enumerate(cols) if i > last.get(k, -1) and (c["date"], c["dataset"]) == (date, r["dataset"])), None)
        if i is None:
            i = len(cols)
            cols.append({"date": date, "dataset": r["dataset"], "runs": {}})
        cols[i]["runs"][k] = r
        last[k] = i
    return cols


def _beside(cols: list[dict[int, float]], gap: float, room: float) -> dict[tuple, float]:
    """(column, group's place) -> px aside, for the marks of one column that would cover each other: they stand side by side."""
    out = {}
    for i, c in enumerate(cols):
        near: list[dict[int, int]] = []            # marks that touch one after the other -> their places, as few as will do
        last = None
        for k in sorted(c, key=lambda k: (c[k], k)):
            if last is None or c[k] - c[last] >= 13:
                near.append({})
            taken = {n for o, n in near[-1].items() if c[k] - c[o] < 13}
            near[-1][k], last = next(n for n in range(len(c)) if n not in taken), k
        for ks in near:
            many = max(ks.values()) + 1
            step = min(14, gap / many, 2 * room / max(1, many - 1))
            out.update({(i, k): (n - (many - 1) / 2) * step for k, n in ks.items()})
    return out


def runs_chart(got: dict, w: int, h: int) -> str:
    """Inline SVG: a line per architecture and size through its runs on the picked test set. A run without a score there keeps
    its column, without a mark."""
    groups, score = got["groups"], got["score"]
    vals = [r[score] for g in groups for r in g["runs"] if r[score] is not None]
    if not vals:
        return ""
    small = w < 500
    groups = [{**g, "runs": [r for r in g["runs"] if r["status"] == "Archived" or r.get("done") or r["status"] in ("Not scored", "Scoring", "Scoring failed")]} for g in groups]
    cols = _columns(groups)
    box = left, right, top, bottom = (42, 64, 30, 46)
    ys = _ticks(vals, (.01, .02, .05, .1, .2))
    if ys[-1] - ys[0] < .2:                        # close together: small differences stay small
        at = max(0, min(6, math.floor(min(vals) * 10 + 1e-9) - 1))
        ys = [round(.1 * k, 1) for k in range(at, at + 5)]
    y = lambda v: top + (ys[-1] - v) / (ys[-1] - ys[0]) * (h - top - bottom)  # noqa: E731
    first, room = left + (26 if small else 70), w - left - right - (44 if small else 110)
    gap = min(room / max(1, len(cols) - 1), 330)
    x = lambda i: first + i * gap  # noqa: E731
    every = next(k for k in range(1, len(cols) + 1) if k * gap >= 42 or k == len(cols))        # names that would touch: every 2nd, 3rd ...
    wide = min(every * gap if len(cols) > 1 else w, 2 * first, 2 * (w - x(len(cols) - 1)))        # px for a dataset's name
    s = _axes(w, h, box, ys, y, ".2f" if round(ys[1] - ys[0], 3) < .1 else ".1f", [], "")
    s += _text(left, top - 14, {"found": "FOUND", "correct": "CORRECT"}.get(score, "MASK MAP50" if got["masks"] else "MAP50, BOXES" if got["kind"] == "instance" else "MAP50"), "start")
    for i, c in enumerate(cols):
        if (len(cols) - 1 - i) % every == 0:
            s += _text(x(i), h - bottom + 18, c["date"][5:])
            if c["dataset"] != "–":
                name = c["dataset"] if 7 * len(c["dataset"]) < wide else re.sub(r"^Dataset (?=\d+$)", "", c["dataset"])
                s += _text(x(i), h - bottom + 33, html.escape(name if 7 * len(name) < wide else name[:max(1, int(wide / 7) - 1)] + "…"))
    labels, marks, lined = [], [], [k for k, g in enumerate(groups) if any(r[score] is not None for r in g["runs"])]
    aside = _beside([{k: y(r[score]) for k, r in c["runs"].items() if r[score] is not None} for c in cols], gap, first - left - 6)
    for k in lined:
        g = groups[k]
        at = [(x(i) + aside.get((i, k), 0), y(c["runs"][k][score]), c["runs"][k]) for i, c in enumerate(cols) if k in c["runs"] and c["runs"][k][score] is not None]
        if len(at) > 1:
            dash = ' stroke-dasharray="5 4"' if g.get("fixed") else ""
            s += f'<polyline fill="none" stroke="{g["color"]}" stroke-width="2"{dash} points="' + " ".join(f"{a:.1f},{b:.1f}" for a, b, _ in at) + '"/>'
        marks += [(a, b) for a, b, _ in at]
        for a, b, r in at:
            s += _mark(got["kind"], g["color"], a, b, f'{html.escape(r["code"] if r["code"] != "–" else r["name"])} {g["name"]}, {r["date"]}: {r[score]:.2f}', g.get("fixed"))
        end = max(i for i, c in enumerate(cols) if k in c["runs"] and c["runs"][k][score] is not None)
        labels.append((x(end) + max(v for (i, _), v in aside.items() if i == end) + 14, at[-1][1] + 4, g["size"], "start"))
    s += "".join(_text(a, b, t, how, True) for a, b, t, how in _clear(_list(labels), marks, top, h - bottom - 4))
    return f'<svg class="c" viewBox="0 0 {w} {h}" role="img" aria-label="Runs">{s}</svg>'
