"""ms per tile per board, from the bench's real runs (D99; the page that crossed it with sensor width is gone, D213).

    ms per tile  from bench runs (D99 (1)): every folder of `[evaluate] bench_data_dirs` (default: the app's own data
                 folder), its bench/<run>/run.json and card.json; real units only, outcome "done", the run's median
                 (run.summary, which leaves an end window out, D83h). A bench model matches a trained model when its
                 name is the model's arch key without the class count (an untrained model's time does not depend on
                 its classes, D83). Only comparable runs count (D83i: the plain timing script; per stage, free first
                 and the probe are diagnostics, listed apart); the value is the median of those runs' medians, with
                 the run ids behind it.

Reads only; writes nothing. Used by Deploy (app/studio/deploy.py) and Fit (app/fit/measured.py, report.py)."""

from __future__ import annotations

import json
import re
import statistics
from pathlib import Path

from app import sidecars
from app.bench import run as bench_runs

BOARDS = ("pi", "n6", "ae3")          # the page's column order (Nick, 2026-11-27: Pi, N6, AE3)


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
