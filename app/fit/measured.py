"""Measured numbers on "What runs where" (S7 bite 8, with bite 9's input size as a row key): per candidate and board,
the bench's median ms, spread and memory next to the compiler's estimate, each linked to its card and run.

Which runs count is S9 bite 7b's rule, reused (`app/evaluate/combined.py`): the folders of `[evaluate]
bench_data_dirs`, real units, outcome "done", a model's median only from 3 windows with an end window left out
(D83, D83h), and only the plain timing script (D83i): a diagnostic run is listed by its reason, never in a figure.
A bench model belongs to a candidate when its name is the candidate's arch key, any class count (D99 (a)). Runs are
grouped by method ("one exec, /flash", "one exec, ROMFS0", "litert, 4 threads", ...), never mixed; the first method
in combined's ranking is the board's figure, the same value the combined view uses, and the others are shown beside it.

    ms        the median of the runs' medians; spread: the lowest and highest window mean over those runs
    memory    camera: what the load took from the heap (gc.mem_free before minus after load; on /flash that holds the
              file's copy too) and the lowest free memory after a window; Pi: the process's peak (VmHWM)
    estimate  the compiler's, from the candidate's fit.json on that camera (the ROMFS0 method: its /rom compile's);
              its memory figure; the Pi has no compiler and so no estimate
    energy    the median of the runs' gross (and net) mJ per inference where those runs were metered (D86, D86a: a
              window mean, which includes session overhead), "validated" only when every one of them was; else
              "not measured" (S7 bite 7b)

Reads only; writes nothing."""

from __future__ import annotations

import re
import statistics
from pathlib import Path

from app import modeldefs
from app.evaluate import combined
from app.fit import convert


def size_key(key: str) -> tuple[str, int | None]:
    """An arch key's model type and input size: yolox-nano-conv-256-c5 -> ("yolox-nano-conv", 256)."""
    m = re.fullmatch(r"(.+)-(\d+)(?:x\d+)?", combined.speed_key(key))
    return (m.group(1), int(m.group(2))) if m else (combined.speed_key(key), None)


def _link(r: dict, own: Path) -> dict:
    """A run as the page names it: card and run, a link to the card page when the run is in this app's data folder
    (another folder belongs to another app, so it is named, not linked)."""
    here = Path(r["folder"]) == Path(own)
    return {"run": r["run"], "card": r.get("card"), "folder": r["folder"], "here": here,
            "href": f"/bench/cards/{r['card']}#run-{r['run']}" if here and r.get("card") is not None else None}


def _energy(models: list[dict]) -> dict | None:
    """The metered runs' energy for one figure (S7 bite 7b): None when none was measured."""
    got = [m["energy"] for m in models if (m.get("energy") or {}).get("gross_mJ") is not None]
    if not got:
        return None
    net = [e["net_mJ"] for e in got if e.get("net_mJ") is not None]
    return {"gross_mJ": statistics.median(e["gross_mJ"] for e in got), "net_mJ": statistics.median(net) if net else None,
            "runs": len(got), "of": len(models), "validated": all(e.get("validated") for e in got)}


def figures(runs: list[dict], key: str, board: str, own: Path) -> dict | None:
    """One board's measured figures for an arch key: {"figures": [...], "diagnostics": [...]}, or None if no
    finished run on a real unit timed it. figures[0] is the board's figure."""
    mine = [(r, n) for r in runs if r["board"] == board for n in r["models"]
            if combined.speed_key(n) == combined.speed_key(key)]
    if not mine:
        return None
    plain = [(r, n) for r, n in mine if not r["diagnostic"]]
    out = []
    for meth in sorted({r["method"] for r, _ in plain}, key=combined._rank):
        use = [(r, r["models"][n]) for r, n in plain if r["method"] == meth]
        took = [m["mem_load_bytes"] for _, m in use if m.get("mem_load_bytes") is not None]
        low = [m["mem_low"] for _, m in use if m.get("mem_low") is not None]
        peak = [m["vm_hwm"] for _, m in use if m.get("vm_hwm") is not None]
        out.append({"method": meth, "ms": statistics.median(m["median_ms"] for _, m in use),
                    "low_ms": min(m["low_ms"] for _, m in use), "high_ms": max(m["high_ms"] for _, m in use),
                    "load_bytes": max(took) if took else None, "free_low": min(low) if low else None,
                    "peak_bytes": max(peak) if peak else None, "energy": _energy([m for _, m in use]),
                    "runs": [_link(r, own) for r, _ in sorted(use, key=lambda u: u[0]["run"])]})
    diag = {}
    for r, _ in mine:
        if r["diagnostic"]:
            diag.setdefault(r["diagnostic"], []).append(_link(r, own))
    return {"figures": out, "diagnostics": [{"why": k, "runs": v} for k, v in sorted(diag.items())]}


def estimate(fit: dict | None, meth: str | None) -> dict:
    """The compiler's estimate for the figure's method: ms and memory (bytes), or None where there is none."""
    if not fit or not fit.get("converts"):
        return {"ms": None, "memory_bytes": None}
    if meth and meth.endswith("ROMFS0"):
        return {"ms": (fit.get("rom") or {}).get("estimate_ms"), "memory_bytes": fit.get("memory_bytes")}
    return {"ms": fit.get("estimate_ms"), "memory_bytes": fit.get("memory_bytes")}


def cell(runs: list[dict], arch: dict, camera: str, fit: dict | None, own: Path) -> dict | None:
    """A candidate's measured cell on one camera, with the estimate beside each figure; None when not timed."""
    got = figures(runs, modeldefs.arch_key(arch), camera, own)
    if got is None:
        return None
    for f in got["figures"]:
        f["estimate"] = estimate(fit, f["method"])
    return got


def by_size(rows: list[dict], runs: list[dict], own: Path) -> list[dict]:
    """Bite 9's table: one row per (model type, input size) of every model type with at least one timed size; per
    camera the measured cell, else the fit's headline (so a size that does not fit says why) or "not tried"."""
    cands = [(row, c) for row in rows for c in row["cells"][convert.CAMERA_ORDER[0]]["candidates"]]
    timed = {size_key(c["key"])[0] for _, c in cands
             if any(figures(runs, c["key"], cam, own) for cam in convert.CAMERA_ORDER)}
    out = []
    for row, c in cands:
        mtype, px = size_key(c["key"])
        if mtype not in timed:
            continue
        cells = {}
        for cam in convert.CAMERA_ORDER:
            cand = next(x for x in row["cells"][cam]["candidates"] if x["key"] == c["key"])
            cells[cam] = {"measured": cell(runs, cand["arch"], cam, cand["fit"], own), "code": cand["code"],
                          "headline": cand["headline"], "why": cand["why"]}
        out.append({"kind": row["label"], "type": mtype, "input": px, "key": c["key"], "mark": c["mark"],
                    "cells": cells})
    return sorted(out, key=lambda r: (r["kind"], r["type"], r["input"] or 0))


def attach(rows: list[dict], dirs: list[Path], own: Path) -> dict:
    """Add `measured` to every candidate of the table (in place) and give the page's by-size rows and run count."""
    runs = combined.bench_runs_in(dirs)
    for row in rows:
        for cam in convert.CAMERA_ORDER:
            for c in row["cells"][cam]["candidates"]:
                c["measured"] = cell(runs, c["arch"], cam, c["fit"], own)
            timed = [c for c in row["cells"][cam]["candidates"] if c["measured"] and c["measured"]["figures"]]
            row["cells"][cam]["measured"] = [{"key": c["key"], "mark": c["mark"], **c["measured"]["figures"][0]}
                                             for c in sorted(timed, key=lambda c: size_key(c["key"]))]
    return {"by_size": by_size(rows, runs, own), "bench_runs": len(runs), "dirs": [str(d) for d in dirs]}
