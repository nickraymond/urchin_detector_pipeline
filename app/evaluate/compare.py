"""Compare models on one test set (S9 bite 5, D92, D93): which evals can be compared, the paired rank rule, the
differences between the models, and the leak check. App side only, no torch; reads files, writes nothing. The page
is app/web/models_pages.py (/p/<name>/compare).

    test set    an eval's key without its "-b<sha>" suffix: version, the test frames' hash (frames and class ids)
                and, for a simulated sensor, "-w<width>" (run.params). Two evals with the same test set scored the
                same frames, so they can be compared frame by frame.
    the eval    of a model on a test set: its newest eval there that scored today's best.pt; when none did, its
                newest one, marked stale (listing.evals, QE PR 121). A model with none: "Evaluate on this test set".
    rank rule   D92: model A ranks above B on a figure of a class only when the paired bootstrap over the same
                frames (metrics.draws: the eval's own draws, seed 0, by site-and-date group from 5 groups) gives a
                95 % interval of A - B that excludes 0, and the class has at least 10 test frames and 30 true
                objects (metrics.RANK_FRAMES, RANK_OBJECTS); otherwise "no difference this test set can show", why.
    differences D93: dataset version, classes and every recipe setting that is not the same for all the models,
                listed above the table, never hidden.
    leak        D93 / spec §7: a model whose training frames (its version's train and valid splits, by file name,
                D61's identity) include a test frame of the set is flagged on every row.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from app.datasets import loaders
from app.evaluate import listing, metrics
from app.evaluate import run as runs
from app.train import models, tiles

# The figures the rank rule judges, and which way is better. count_error_mean (signed) is not ranked: a model that
# over-counts and one that under-counts by as much are equally wrong; its absolute value is ranked instead.
RANKED = {"within_20": "higher", "within_20_strict": "higher", "empty_with_pred": "lower", "precision": "higher",
          "recall": "higher", "ap50": "higher", "small_recall": "higher", "count_error_mean_abs": "lower",
          "largest_pct_error": "lower"}
TRAINED_ON = ("train", "valid")          # the splits whose frames shaped a model's weights (valid picks best.pt)
NOT_COMPARED = ("recorded",)             # recipe keys that differ for every run by nature (times, host)


class CompareError(ValueError):
    """The comparison cannot be made as asked; the message says why."""


def test_set(key: str) -> str:
    return re.sub(r"-b[0-9a-f]{8}$", "", key)


def _json(p: Path) -> dict:
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return {}


def candidates(folder: Path) -> list[dict]:
    """Every model that is not archived and can hold an eval, newest first: {"id", "row"} (listing.row)."""
    return [{"id": r["id"], "row": r} for r in listing.rows(folder) if not r.get("error")
            and r.get("data") != "outside"]


def test_sets(folder: Path, rows: list[dict] | None = None) -> list[dict]:
    """Every test set any listed model has an eval on: {"key", "version", "sensor_width", "models": [ids]},
    the one with most models first, then the newest version."""
    sets: dict[str, dict] = {}
    for c in rows if rows is not None else candidates(folder):
        for e in c["row"]["evals"]:
            if e.get("kind") == "segmenter":       # S10: a segmenter's figures come to Compare in bite 2c
                continue
            k = test_set(e["key"])
            s = sets.setdefault(k, {"key": k, "version": int(k.split("-")[0][1:]), "frames": e["frames"],
                                    "sensor_width": e.get("sensor_width"), "models": []})
            if c["id"] not in s["models"]:
                s["models"].append(c["id"])
    return sorted(sets.values(), key=lambda s: (-len(s["models"]), -s["version"], s["key"]))


def eval_on(row: dict, key: str) -> dict | None:
    """The model's eval on test set `key` (newest first in row["evals"]): fresh first, else the newest, stale."""
    mine = [e for e in row["evals"] if test_set(e["key"]) == key]
    return next((e for e in mine if not e["stale"]), mine[0] if mine else None)


def _flat(d: dict, at: str = "") -> dict:
    out = {}
    for k, v in d.items():
        if k in NOT_COMPARED:
            continue
        if isinstance(v, dict):
            out.update(_flat(v, f"{at}{k}."))
        else:
            out[f"{at}{k}"] = json.dumps(v, sort_keys=True) if isinstance(v, (list, dict)) else v
    return out


def differences(folder: Path, ids: list[str]) -> list[dict]:
    """D93: every recipe setting (arch.* and train.*, dataset version and classes included) that is not the same
    for all the models: [{"setting", "values": {model id: value or "(not set)"}}], sorted by setting."""
    flat = {m: _flat(models.read_recipe(models.model_dir(folder, m))) for m in ids}
    keys = sorted({k for f in flat.values() for k in f})
    out = []
    for k in keys:
        vals = {m: flat[m].get(k, "(not set)") for m in ids}
        if len({json.dumps(v, sort_keys=True, default=str) for v in vals.values()}) > 1:
            out.append({"setting": k, "values": vals})
    partly = {m: _partly_checked(models.read_recipe(models.model_dir(folder, m))) for m in ids}
    if len(set(partly.values())) > 1:            # D94a: a training-data difference, not a setting
        out.append({"setting": "training frames with only some classes checked", "values": partly})
    return out


def _partly_checked(recipe: dict) -> str:
    """What a run did with frames on which only some of its classes are checked (D66; D94a: RF-DETR leaves them out),
    from its newest run record."""
    rec = (recipe.get("train", {}).get("recorded") or [{}])[-1]
    if "frames_left_out_partly_checked" in rec:
        return f"left out ({rec['frames_left_out_partly_checked']})"
    if "train_frames_boxes_only" in rec:
        return f"trained on their boxes ({rec['train_frames_boxes_only']})"
    return "(not recorded)"


def trained_on(folder: Path, model_id: str) -> set[str]:
    """The file names of the frames a model trained or validated on: its version's train and valid splits (D61:
    a frame is known by its file name across versions). Outside data (pre-training) is never a project frame."""
    recipe = models.read_recipe(models.model_dir(folder, model_id))
    t = recipe.get("train", {})
    if t.get("data") == "outside" or not (t.get("dataset") or {}).get("version"):
        return set()
    try:
        manifest, _ = loaders.load(folder, int(t["dataset"]["version"]))
    except loaders.DatasetError:
        return set()
    return {f["file"] for f in manifest["frames"] if f.get("split") in TRAINED_ON}


def _frame_shares(st: dict, idx: np.ndarray) -> dict:
    has = st["n_true"][idx] > 0
    return {"within_20": st["within"][idx][has].mean() if has.any() else None,
            "within_20_strict": st["strict"][idx][has].mean() if has.any() else None,
            "empty_with_pred": st["any_pred"][idx][~has].mean() if (~has).any() else None}


def _all_values(st: dict, idx: np.ndarray) -> dict:
    v = metrics._values(st, idx)
    v.update(_frame_shares(st, idx))
    return {k: v[k] for k in RANKED}


def paired(frames: list[dict], preds: dict[str, dict], class_ids: list[int], factor: dict,
           groups: dict[str, str] | None, threshold: float = runs.THRESHOLD,
           classes_of: dict[str, set] | None = None) -> dict:
    """D92's paired rule on the same frames. preds: model id -> (file -> boxes); factor: model id -> its eval scale
    (a number, or file -> number for a simulated sensor). Returns {"draws": the draws' unit and note, "classes":
    {class id: {"floor": {"ok", "why"}, "pairs": [{"a", "b", "figure", "diff", "interval", "verdict", "why"}]}}}.
    verdict: "a" or "b" (the better one) or None, with why. classes_of: model id -> the class ids it was scored
    on (default: all); a class is compared only between the models scored on it."""
    boot = metrics.draws([f["file"] for f in frames], groups)
    out, everything = {}, np.arange(len(frames))
    for c in class_ids:
        ids = [m for m in preds if classes_of is None or c in classes_of[m]]
        point, draws_of = {}, {}
        st = {}
        for m in ids:
            st[m] = metrics._stats(frames, preds[m], c, factor[m], threshold)
            point[m] = _all_values(st[m], everything)
            draws_of[m] = [_all_values(st[m], idx) for idx in boot["index"]]
        n_true = int(next(iter(st.values()))["n_true"].sum()) if st else 0
        ok = len(frames) >= metrics.RANK_FRAMES and n_true >= metrics.RANK_OBJECTS
        floor = {"ok": ok, "frames": len(frames), "objects": n_true, "why": "" if ok else
                 f"{len(frames)} test frames and {n_true} true objects of this class; ranking needs at least "
                 f"{metrics.RANK_FRAMES} frames and {metrics.RANK_OBJECTS} objects (D92)"}
        pairs = []
        for i, a in enumerate(ids):
            for b in ids[i + 1:]:
                for fig, better in RANKED.items():
                    pairs.append(_pair(a, b, fig, better, point, draws_of, floor))
        out[str(c)] = {"floor": floor, "pairs": pairs}
    return {"draws": {k: v for k, v in boot.items() if k != "index"}, "classes": out}


def _pair(a: str, b: str, fig: str, better: str, point: dict, draws_of: dict, floor: dict) -> dict:
    pa, pb = point[a][fig], point[b][fig]
    row = {"a": a, "b": b, "figure": fig, "better": better, "diff": None, "interval": None, "verdict": None}
    if pa is None or pb is None:
        return {**row, "why": "the figure has no value for one of the models on this test set"}
    row["diff"] = round(float(pa - pb), 6)
    diffs = [da[fig] - db[fig] for da, db in zip(draws_of[a], draws_of[b])
             if da[fig] is not None and db[fig] is not None]
    if len(diffs) < 0.95 * len(draws_of[a]):
        return {**row, "why": f"only {len(diffs)} of {len(draws_of[a])} draws give the figure for both models"}
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    row["interval"] = [round(float(lo), 6), round(float(hi), 6)]
    if not floor["ok"]:
        return {**row, "why": f"no difference this test set can show: {floor['why']}"}
    if lo <= 0 <= hi:
        return {**row, "why": "no difference this test set can show: the 95 % interval of the difference "
                              f"[{lo:.3g}, {hi:.3g}] holds 0"}
    a_better = (lo > 0) == (better == "higher")
    return {**row, "verdict": a if a_better else b,
            "why": f"{a if a_better else b} is better: the 95 % interval of the difference [{lo:.3g}, {hi:.3g}] "
                   "excludes 0"}


def compare(folder: Path, key: str, ids: list[str]) -> dict:
    """The comparison of models `ids` on test set `key`: per model its eval (or None: "Evaluate on this test
    set"), its metrics.json figures and its leak flag; the differences between the models; and the paired rule
    over the models that have an eval there. Refused (CompareError) for fewer than two models or an unknown set."""
    folder = Path(folder)
    rows = {c["id"]: c["row"] for c in candidates(folder)}
    unknown = [m for m in ids if m not in rows]
    if unknown:
        raise CompareError(f"Model(s) {', '.join(unknown)} are not in this project's model list (archived, "
                           "pre-training only, or not there).")
    if len(ids) < 2:
        raise CompareError("Pick at least two models to compare.")
    scored = [(m, eval_on(rows[m], key)) for m in ids]
    have = [(m, e) for m, e in scored if e]
    if not have:
        raise CompareError(f"None of these models has an eval on test set {key}.")
    first = _json(runs.eval_dir(folder, have[0][0], have[0][1]["key"]) / "eval.json")
    version, set_ids = int(first["version"]), [int(c) for c in first["class_ids"]]
    frames = runs.test_frames(folder, version, set_ids)
    if not frames or not key.startswith(f"v{version}-{runs.test_hash(frames, set_ids)}"):
        raise CompareError(f"Version {version}'s test split is no longer the one test set {key} scored (it was "
                           "changed by hand): its evals cannot be compared frame by frame.")
    files = {f["file"] for f in frames}
    per_model, preds, factor = [], {}, {}
    for m, e in scored:
        leak = sorted(trained_on(folder, m) & files)
        entry = {"id": m, "row": rows[m], "eval": e, "leak": leak, "figures": {}}
        if e:
            out = runs.eval_dir(folder, m, e["key"])
            ev, figs = _json(out / "eval.json"), _json(out / "metrics.json")
            entry["figures"] = figs.get("classes") or {}
            entry["eval_json"] = ev
            preds[m] = runs.read_predictions(out, sorted(files))
            width = ev.get("sensor_width")
            factor[m] = ({f["file"]: runs.sensor_factor(f, width) for f in frames} if width
                         else tiles.factors(ev.get("eval_scale") or {}, frames, int(ev.get("canvas") or 0)))
        per_model.append(entry)
    classes_of = {m["id"]: {int(c) for c in m["figures"]} for m in per_model if m["id"] in preds}
    rank = (paired(frames, preds, set_ids, factor, runs.test_groups(folder, version), classes_of=classes_of)
            if len(preds) >= 2 else None)
    return {"key": key, "version": version, "class_ids": set_ids, "frames": len(frames), "models": per_model,
            "differences": differences(folder, ids), "rank": rank,
            "missing": [m for m, e in scored if not e]}


# ---- bite 5c: what the page shows beyond the figures -------------------------------------------------------------

FIGURES = {"within_20": "within ±20 %", "within_20_strict": "within 20 % (strict)",
           "empty_with_pred": "empty frames with a prediction", "precision": "precision", "recall": "recall",
           "ap50": "AP50", "small_recall": "small-object recall", "count_error_mean": "mean count error",
           "count_error_mean_abs": "mean |count error|", "largest_pct_error": "largest box % error (points)"}
SHARES = ("within_20", "within_20_strict", "empty_with_pred", "precision", "recall", "ap50", "small_recall")


def shared_classes(result: dict) -> tuple[list[int], list[int]]:
    """The classes every model with an eval here scored (side by side compares those only, QE PR 175), and the set's
    other classes, left out of it: an eval on another model's test set scores only the set's classes it has."""
    scored = [set(int(c) for c in m["eval_json"].get("scored_class_ids") or m["eval_json"]["class_ids"])
              for m in result["models"] if m["eval"]]
    shared = set.intersection(*scored) if scored else set()
    return ([c for c in result["class_ids"] if int(c) in shared],
            [c for c in result["class_ids"] if int(c) not in shared])


def side_by_side(folder: Path, result: dict) -> list[dict]:
    """The same test frames for every model with an eval: per frame and model, |count error|, missed and false
    boxes at the threshold (bite 3's rows) over the classes all of them scored (shared_classes); the frames where
    the models disagree most first (the spread of their count errors, then their summed missed + false boxes),
    then by file name."""
    from app.evaluate import frames as eval_frames
    shared = {int(c) for c in shared_classes(result)[0]}
    per = {}
    for m in result["models"]:
        if m["eval"]:
            per[m["id"]] = {r["file"]: r for r in eval_frames.rows(eval_frames.load(folder, m["id"], m["eval"]["key"]),
                                                                    classes=shared)}
    if not per:
        return []
    out = []
    for file in next(iter(per.values())):
        cells = {m: {k: rows[file][k] for k in ("count_error", "missed", "false")} for m, rows in per.items()}
        errs = [c["count_error"] for c in cells.values()]
        out.append({"file": file, "models": cells, "spread": max(errs) - min(errs),
                    "wrong": sum(c["missed"] + c["false"] for c in cells.values())})
    return sorted(out, key=lambda r: (-r["spread"], -r["wrong"], r["file"]))


def chart(figure: str, points: list[tuple[str, float | None, list | None]], width: int = 360) -> str:
    """One figure as an inline SVG (no internet assets): a row per model, a dot at its value and a line over its
    95 % interval. Shares on 0-1; the other figures from the smallest to the largest end shown (0 included)."""
    row, left, right = 22, 150, 12
    vals = [v for _, v, iv in points if v is not None] + [x for _, _, iv in points if iv for x in iv]
    if figure in SHARES:
        lo, hi = 0.0, 1.0
    else:
        lo, hi = min([0.0, *vals]), max([0.0, *vals])
        hi = hi if hi > lo else lo + 1.0
    x = lambda v: left + (width - left - right) * (v - lo) / (hi - lo)   # noqa: E731
    h = row * len(points) + 18
    parts = [f'<svg class="chart" width="{width}" height="{h}" viewBox="0 0 {width} {h}" role="img" '
             f'aria-label="{FIGURES.get(figure, figure)}">',
             f'<line x1="{x(lo):.1f}" y1="{h - 16}" x2="{x(hi):.1f}" y2="{h - 16}" stroke="#888"/>',
             f'<text x="{x(lo):.1f}" y="{h - 3}" font-size="10" text-anchor="start">{lo:.3g}</text>',
             f'<text x="{x(hi):.1f}" y="{h - 3}" font-size="10" text-anchor="end">{hi:.3g}</text>']
    if lo < 0 < hi:
        parts.append(f'<line x1="{x(0):.1f}" y1="0" x2="{x(0):.1f}" y2="{h - 16}" stroke="#bbb" stroke-dasharray="2 2"/>')
    for i, (label, v, iv) in enumerate(points):
        y = row * i + row / 2
        parts.append(f'<text x="0" y="{y + 4:.1f}" font-size="11">{_esc(label[:24])}</text>')
        if iv:
            parts.append(f'<line x1="{x(iv[0]):.1f}" y1="{y:.1f}" x2="{x(iv[1]):.1f}" y2="{y:.1f}" '
                         'stroke="#1565c0" stroke-width="2"/>')
        if v is None:
            parts.append(f'<text x="{left}" y="{y + 4:.1f}" font-size="11" fill="#888">no value</text>')
        else:
            parts.append(f'<circle cx="{x(v):.1f}" cy="{y:.1f}" r="4" fill="#1565c0"><title>{v:.4g}'
                         f'{f" [{iv[0]:.4g}, {iv[1]:.4g}]" if iv else ""}</title></circle>')
    return "".join(parts) + "</svg>"


def _esc(s: str) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def frame_image(folder: Path, pairs: list[tuple[str, str]], file: str, width: int = 3200) -> bytes:
    """One test frame with each model's boxes (bite 3's overlay and colours), side by side, each under its model
    id: pairs = [(model id, eval key)]. JPEG bytes for the large viewer."""
    import io

    from PIL import Image, ImageDraw

    from app.evaluate import frames as eval_frames
    each = max(320, width // max(1, len(pairs)))
    ims = [(m, Image.open(io.BytesIO(eval_frames.overlay(eval_frames.load(folder, m, key), file, each))))
           for m, key in pairs]
    band, probe = 22, ImageDraw.Draw(Image.new("RGB", (1, 1)))
    slots = [max(im.width, int(probe.textlength(m)) + 8) for m, im in ims]    # a small frame keeps its label apart
    out = Image.new("RGB", (sum(slots) + 8 * (len(ims) - 1), max(im.height for _, im in ims) + band),
                    (255, 255, 255))
    d, x = ImageDraw.Draw(out), 0
    for (m, im), slot in zip(ims, slots):
        d.text((x + 4, 5), m, fill=(0, 0, 0))
        out.paste(im, (x, band))
        x += slot + 8
    buf = io.BytesIO()
    out.save(buf, "JPEG", quality=85)
    return buf.getvalue()
