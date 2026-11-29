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
from app.train import models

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
    return out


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
                         else (ev.get("eval_scale") or {}).get("factor"))
        per_model.append(entry)
    classes_of = {m["id"]: {int(c) for c in m["figures"]} for m in per_model if m["id"] in preds}
    rank = (paired(frames, preds, set_ids, factor, runs.test_groups(folder, version), classes_of=classes_of)
            if len(preds) >= 2 else None)
    return {"key": key, "version": version, "class_ids": set_ids, "frames": len(frames), "models": per_model,
            "differences": differences(folder, ids), "rank": rank,
            "missing": [m for m, e in scored if not e]}
