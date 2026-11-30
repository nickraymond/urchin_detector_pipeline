"""The combined view (S9 bite 7b; D96, D99): per sensor width x tile size, tiles per frame, ms per frame per board
(tiles per frame x S7's ms per tile) and the count and recall figures, from files only.

    pairs        one per finished eval at a simulated sensor width (bite 7a, key ...-w<W>) of a model that is not
                 archived: the model's tile (its trained canvas) and W; tiles per frame = eval.json's tiles / frames;
                 per class the share of frames within +/-20 % (D91) with its interval, and recall by urchin size
                 (metrics.json `by_size`). No pass or fail: the spec sets no target share (D99 (3)).
    ms per tile  from bench runs (D99 (1)): every folder of `[evaluate] bench_data_dirs` (default: the app's own data
                 folder), its bench/<run>/run.json and card.json; real units only, outcome "done", the run's median
                 (run.summary, which leaves an end window out, D83h). A bench model matches a trained model when its
                 name is the model's arch key without the class count (an untrained model's time does not depend on
                 its classes, D83). Only comparable runs count (D83i: the plain timing script; per stage, free first
                 and the probe are diagnostics, listed apart); the value is the median of those runs' medians, with
                 the run ids behind it.

Reads only; writes nothing. The page is app/web/models_pages.py (`/p/<name>/models/sizes`)."""

from __future__ import annotations

import json
import re
import statistics
from pathlib import Path

from app import sidecars
from app.bench import run as bench_runs
from app.datasets import loaders
from app.evaluate import listing
from app.evaluate import run as eval_runs
from app.modeldefs import ModelDefError, arch_key
from app.train import models

BOARDS = ("pi", "n6", "ae3")          # the page's column order (Nick, 2026-11-27: Pi, N6, AE3)
WIDTH_KEY = re.compile(r"-w(\d+)(?:-b[0-9a-f]{8})?$")


def _read(p: Path) -> dict | None:
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return None


def speed_key(name: str) -> str:
    """An arch key without its class count: yolox-nano-conv-320-c5 -> yolox-nano-conv-320."""
    return re.sub(r"-c\d+$", "", name)


def method(card: dict) -> str:
    """How a run was timed. A camera card says one exec or per stage (one saved before D83f has no `one_exec` and was
    per stage); a Pi card its runtime and threads (D85, D88), which are never mixed in one median."""
    if card.get("board") == "pi":
        return f"{card.get('runtime', 'litert')}, {card.get('threads', 1)} thread{'s' if card.get('threads', 1) != 1 else ''}"
    how = "one exec" if card.get("one_exec") else "per stage"
    if card.get("board") == "ae3":     # QE PR 161: a /flash file and a /rom compile (OSPI) are different files and runs
        how += ", ROMFS0" if card.get("ae3_route") == "romfs0" else ", /flash"   # cards before bite 5b-ii-b: /flash
    return how


def _rank(meth: str) -> tuple:
    """Which comparable runs a board's figure uses; the others get their own value beside it, never mixed in. On the
    Pi (the builder's reading, D99) LiteRT (D85's first runtime) before ONNX Runtime, then the most threads. On the
    AE3 (the builder's reading, QE PR 161) /flash before ROMFS0: a file under the heap check goes to /flash (D82), and
    ROMFS0 is the route for the larger ones; its OSPI compile is its own figure. A camera's comparable runs are all
    one exec (D83i)."""
    if meth.startswith(("one exec", "per stage")):
        return (0 if meth.startswith("one exec") else 1, 1 if meth.endswith("ROMFS0") else 0)
    runtime, threads = meth.split(", ")
    return (0 if runtime == "litert" else 1, -int(threads.split()[0]))


def bench_runs_in(dirs: list[Path]) -> list[dict]:
    """Every finished bench run on a real unit in these data folders: board, method, and per model its median."""
    out = []
    for d in dirs:
        top = Path(d) / "bench"
        for p in sorted(sidecars.real(top.glob("*/run.json"))) if top.is_dir() else []:
            run, card = _read(p) or {}, _read(p.parent / "card.json") or {}
            if run.get("fake") or run.get("outcome") != "done" or not card:
                continue
            summ = bench_runs.summary(p.parent, d)        # d: its meter checks (S7 bite 7b) are in the same folder
            medians = {name: m["median_ms"] for name, m in summ["models"].items() if m.get("median_ms") is not None}
            if medians:
                out.append({"run": p.parent.name, "folder": str(d), "board": run.get("board"), "method": method(card),
                            "medians": medians, "diagnostic": bench_runs.diagnostic(card), "card": run.get("card"),
                            "models": {n: summ["models"][n] for n in medians}})
    return out


def ms_per_tile(runs: list[dict], key: str) -> dict:
    """Per board, ms per tile for the speed key from comparable runs only (D83i: the plain timing script; per stage,
    free first and the probe are diagnostics, listed apart and never in the figure)."""
    out = {}
    for board in BOARDS:
        mine = [(r, ms) for r in runs if r["board"] == board
                for name, ms in r["medians"].items() if speed_key(name) == key]
        found = [f for f in mine if not f[0]["diagnostic"]]
        diag = sorted({f[0]["diagnostic"] for f in mine if f[0]["diagnostic"]})
        if not found:
            if diag:
                out[board] = {"ms": None, "runs": [], "method": None, "others": [],
                              "names": [], "diagnostics": diag}
            continue
        meth = min((r["method"] for r, _ in found), key=_rank)
        best = [f for f in found if f[0]["method"] == meth]
        out[board] = {"ms": statistics.median(ms for _, ms in best), "runs": [r["run"] for r, _ in best],
                      "method": meth, "diagnostics": diag,
                      "others": [{"method": m, "ms": statistics.median(ms for r, ms in found if r["method"] == m),
                                  "runs": [r["run"] for r, _ in found if r["method"] == m]}
                                 for m in sorted({r["method"] for r, _ in found} - {meth}, key=_rank)],
                      "names": sorted({n for r, _ in best for n in r["medians"] if speed_key(n) == key})}
    return out


def pairs(folder: Path, dirs: list[Path]) -> dict:
    """Every (model, sensor width) pair with its tiles, ms per frame per board and figures, and the widths each model
    has no eval at yet (so the page can start them)."""
    runs = bench_runs_in(dirs)
    rows, classes, todo = [], {}, {}
    for r in listing.rows(folder):
        if r.get("error"):
            continue
        mdir = models.root(folder) / r["id"]
        try:
            key = speed_key(arch_key(models.read_recipe(mdir)["arch"]))
        except (models.ModelError, ModelDefError, KeyError, TypeError, ValueError):
            key = speed_key(re.sub(r"^m\d+-", "", r["id"]))      # the id is m<n>-<arch key> (models.create)
        speed = ms_per_tile(runs, key)
        classes.update(r.get("class_names") or {})
        done = set()
        for e in r["evals"]:
            w = WIDTH_KEY.search(e["key"])
            if not w or e["stale"] or not e["own"]:      # QE PR 173: another model's test set is not its own
                continue
            done.add(int(w.group(1)))
            ev = _read(mdir / "eval" / e["key"] / "eval.json") or {}
            m = _read(mdir / "eval" / e["key"] / "metrics.json") or {}
            frames, tiles = ev.get("frames") or 0, ev.get("tiles")
            per_frame = tiles / frames if frames and tiles is not None else None
            rows.append({
                "model": r["id"], "key": e["key"], "width": int(w.group(1)), "tile": r["input"], "speed_key": key,
                "frames": frames, "tiles_per_frame": per_frame,
                "ms_per_frame": {b: {**s, "frame_ms": s["ms"] * per_frame if s["ms"] is not None else None}
                                 for b, s in speed.items() if per_frame is not None},
                "within_20": {c: (fig.get("within_20") or {}) for c, fig in (m.get("classes") or {}).items()},
                "by_size": (m.get("by_size") or {}).get("classes", {})})
        can = widths(folder, mdir)
        todo[r["id"]] = {"missing": [w for w in can if w not in done], "can": can}
    return {"rows": rows, "classes": classes, "boards": BOARDS, "bench_runs": len(runs), "todo": todo}


def widths(folder: Path, mdir: Path) -> list[int]:
    """The simulated widths this model's test set can show (bite 7a's rule); none when it cannot be evaluated."""
    try:
        t = models.read_recipe(mdir).get("train", {})
        if t.get("data") == "outside" or not (mdir / "checkpoints" / "best.pt").is_file():
            return []
        return eval_runs.sensor_widths(eval_runs.test_frames(folder, int(t["dataset"]["version"]),
                                                             list(t["class_ids"])))
    except (models.ModelError, loaders.DatasetError, KeyError, TypeError, ValueError):
        return []


def sorted_for(rows: list[dict], cls: str) -> list[dict]:
    """The pairs for one class, best share within +/-20 % first; ties by the fastest frame on any board."""
    def fastest(r):
        return min((v["frame_ms"] for v in r["ms_per_frame"].values() if v["frame_ms"] is not None),
                   default=float("inf"))
    have = [r for r in rows if (r["within_20"].get(cls) or {}).get("value") is not None]
    return sorted(have, key=lambda r: (-r["within_20"][cls]["value"], fastest(r)))
