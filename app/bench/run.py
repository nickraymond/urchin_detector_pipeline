"""The `bench` job (S7 bite 2b; D83, D84): one reviewed test card -> windows -> <data_dir>/bench/<run id>/.

    card.json       the card and its review, as they were when the run started (saved with the run)
    run.json        unit, board, its info, models and sha256, route, start / end, the outcome
    timing.jsonl    one line per window and model: n, ms mean / min / max, memory readouts (append-only)
    several.jsonl   a several-models card (S7 bite 6): one line per window, loaded together or one after the other

App side only (no board work): params at submit, progress from timing.jsonl, the summary the pages show.
The worker is app/bench/worker.py."""

from __future__ import annotations

import json
import math
import statistics
from datetime import datetime
from pathlib import Path

from app import sidecars
from app.bench import card as cards
from app.bench import meter, units
from app.jobctl import JobError, Kind


def run_dir(data_dir, run_id: str) -> Path:
    return Path(data_dir) / "bench" / run_id


def reserve_run_id(data_dir, number: int, now=None) -> str:
    """`<YYYYmmdd-HHMMSS>-card<n>`, with `-2`, `-3`, ... when that folder exists: the folder is made here, at once
    (mkdir fails if it exists), so two Runs in one second never share a folder (QE PR 105 nit 1)."""
    base = f"{(now or datetime.now()):%Y%m%d-%H%M%S}-card{number}"
    for k in range(1, 1000):
        run_id = base if k == 1 else f"{base}-{k}"
        try:
            run_dir(data_dir, run_id).mkdir(parents=True)
            return run_id
        except FileExistsError:
            continue
    raise JobError(f"no free run folder for card {number} at {base}")


def params(cfg, number: int, fake: dict | None = None, fake_meter: dict | None = None) -> dict:
    """What the page submits. Refused unless the card is reviewed and its unit may be used. `fake` (tests
    only) sets the fake board's timings and failures; it is refused for a real unit."""
    try:
        c = cards.load(cfg.data_dir, number)
    except cards.CardError as e:
        raise JobError(str(e)) from None
    if not c["reviewed"]:
        raise JobError(f"Card {number} cannot be run: " + (
            "it changed after its review; write a new card." if c["review"] else
            "it is not reviewed yet (D84: someone other than its writer reviews it first)."))
    try:
        unit = cfg.bench.unit(c["unit"])
    except units.Refused as e:
        raise JobError(f"Card {number} cannot be run: {e}") from None
    base = unit.n6_base.record() if unit.n6_base and c.get("board") == "n6" else None
    if c.get("board") == "n6" and c.get("n6_base") != base:
        raise JobError(f"Card {number} cannot be run: {unit.name}'s N6 base in [bench] changed since the card was "
                       f"written (the card: {c.get('n6_base') or 'the rig base'}; now: {base or 'the rig base'}); "
                       "write a new card.")
    if not unit.fake and not cards.has_restore_rule(c["stop_rules"]):
        raise JobError(f'Card {number} cannot be run: a card for a real unit keeps the stop rule '
                       f'"{cards.RESTORE_RULE}" (D87); write a new card.')
    if (fake or fake_meter) and not unit.fake:
        raise JobError("fake board settings are for the fake unit only")
    run_id = reserve_run_id(cfg.data_dir, number)
    return {"config": str(cfg.path), "data_dir": str(cfg.data_dir), "card": number,
            "card_sha256": c["sha256"], "run_id": run_id, "fake": fake or {},
            **({"fake_meter": fake_meter} if fake_meter else {})}


def windows_done(folder: Path, name: str = "timing.jsonl") -> list[dict]:
    p = Path(folder) / name
    if not p.is_file():
        return []
    out = []
    for text in p.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(text))
        except ValueError:
            continue        # a line cut by a crash; that window is timed again
    return out


def several_done(folder: Path) -> list[dict]:
    return windows_done(folder, "several.jsonl")


def several_ms(t: dict) -> float:
    """One several-models window: ms for one inference of each model (loads and unloads are apart)."""
    each = t["models"].values() if t["mode"] == "together" else t["steps"]
    return sum(m["ms_mean"] for m in each)


def several_summary(folder: Path) -> dict | None:
    """A several-models run (S7 bite 6): how it ran (loaded together, or one after the other and why), the median and
    spread of one inference of each model (from 3 windows, D83, of the final mode only), per model its median, a
    sequence's load + unload time and one wake-up (their sum), and the peak memory the models took (the most over the windows) with the lowest free memory."""
    every = several_done(folder)
    run = json.loads((Path(folder) / "run.json").read_text()) if (Path(folder) / "run.json").is_file() else {}
    if not every and not run.get("several"):
        return None
    mode = (run.get("several") or {}).get("mode") or (every[-1]["mode"] if every else None)
    # QE 13 (PR 170, D83i): only the windows of the run's final mode are in a figure; a switch after window 1 leaves
    # the earlier windows apart (counted, never in the median), so a run may then have no median (D83)
    ws = [w for w in every if w["mode"] == mode]
    earlier = [w for w in every if w["mode"] != mode]
    mid = lambda xs: statistics.median(xs) if len(xs) >= cards.MIN_WINDOWS else None     # noqa: E731
    per: dict[str, list[float]] = {}
    for w in ws:
        for name, m in (w["models"].items() if w["mode"] == "together" else ((s["model"], s) for s in w["steps"])):
            per.setdefault(name, []).append(m["ms_mean"])
    seq = [sum(s["load_ms"] + s["unload_ms"] for s in w["steps"]) for w in ws if w["mode"] != "together"]
    ms = [several_ms(w) for w in ws]
    # QE 13 nit 3: one wake-up of a sequence = its loads + one inference of each model + its unloads
    wake = [m + q for m, q in zip(ms, seq)] if seq else []
    return {"mode": mode, "why": (run.get("several") or {}).get("why"), "windows": len(ws), "median_ms": mid(ms),
            "earlier": {"mode": earlier[0]["mode"], "windows": len(earlier)} if earlier else None,
            "wake_ms": mid(wake),
            "low_ms": min(ms, default=None), "high_ms": max(ms, default=None),
            "models": {k: mid(v) for k, v in per.items()}, "load_unload_ms": mid(seq),
            "peak_bytes": max((w["peak_bytes"] for w in ws if w.get("peak_bytes") is not None), default=None),
            # the Pi's VmHWM: its process's high-water since it started, never read as these models' peak (QE 13)
            "process_hwm_bytes": max((w["process_hwm_bytes"] for w in ws if w.get("process_hwm_bytes") is not None),
                                     default=None),
            "mem_low": min((w["mem_low"] for w in ws if w.get("mem_low") is not None), default=None)}


def progress(p: dict) -> tuple[int, int]:
    folder = run_dir(p["data_dir"], p["run_id"])
    try:
        c = json.loads((folder / "card.json").read_text()) if (folder / "card.json").is_file() \
            else cards.load(p["data_dir"], p["card"])
    except (cards.CardError, ValueError):
        return 0, 0
    if c.get("several"):
        return len({w.get("window") for w in several_done(folder)}), c["windows"]
    keys = {(w.get("window"), w.get("model")) for w in windows_done(folder)}
    return len(keys), c["windows"] * len(c["models"])


def score_kind() -> Kind:
    """D116 part 2: the laptop's reading of an images run (`app/bench/score.py`), one job per run."""
    return Kind("bench_score", module="app.bench.score", item="image")


def score_params(cfg, number: int, run_id: str) -> dict:
    import re
    if not re.fullmatch(rf"\d{{8}}-\d{{6}}-card{int(number)}(-\d+)?", run_id):
        raise JobError(f"{run_id!r} is not a run of card {number}")
    folder = run_dir(cfg.data_dir, run_id)
    if not (folder / "images.jsonl").is_file():
        raise JobError(f"run {run_id} has no images stage outputs to score")
    return {"folder": str(folder), "data_dir": str(cfg.data_dir), "run_id": run_id,
            # not "python": the job runner starts the worker with a job's "python" (the conversion env lacks the app)
            "laptop_python": str(Path(cfg.tools_dir) / "convert-venv" / "bin" / "python")}


def bench_kind() -> Kind:
    return Kind("bench", module="app.bench.worker", progress=progress, item="window")


def diagnostic(card: dict) -> str | None:
    """D83i (Lead call, lead 2): numbers that are compared come only from the plain timing script. A camera card's
    windows are plain in one exec with no extra stage; a card with "free the model first" (a 7th stage in every
    window), short sessions (the probe), "CSI first" (two stages before ml.Model, D83c) or per-stage timing is a diagnostic: shown, never compared. An end-in-exec
    card's windows are plain (its end stage is only in the end window, kept apart by D83h). The Pi has one script.
    Returns why a run is a diagnostic, or None when its numbers can be compared."""
    if card.get("board") not in ("n6", "ae3") or card.get("meter_check"):    # a known-load check times nothing
        return None
    if not card.get("one_exec"):
        return "per stage"
    if card.get("free_first"):
        return "free the model first"
    if card.get("probe_sessions"):
        return "short sessions (the probe)"
    if card.get("csi_first"):                  # QE PR 161: two stages before ml.Model on the N6 (D83c)
        return "CSI first"
    if card.get("each_inference"):             # lead 6: another last stage, its overhead not measured yet
        return "each inference kept"
    return None


def each_figures(each: list[float]) -> dict:
    """Lead 6 (after QE 13's card 40 checks): a window's inference times as p50, p95 and p99 (nearest rank: the
    value at rank ceil(q × n) of the sorted times) and how many took more than 2 × that window's median."""
    xs = sorted(each)
    rank = lambda q: xs[max(math.ceil(q * len(xs)), 1) - 1]          # noqa: E731
    med = statistics.median(xs)
    return {"p50_ms": rank(0.50), "p95_ms": rank(0.95), "p99_ms": rank(0.99),
            "slow": sum(1 for x in xs if x > 2 * med), "each_n": len(xs)}


def _each(ws: list[dict]) -> dict:
    """Per model, over its windows with each inference kept: the median of the window p50s, the highest p95 and p99,
    and the slow inferences (over 2 × the window's median) out of all the inferences timed."""
    kept = [w for w in ws if w.get("p50_ms") is not None]
    if not kept:
        return {}
    return {"each": {"windows": len(kept), "p50_ms": statistics.median(w["p50_ms"] for w in kept),
                     "p95_ms": max(w["p95_ms"] for w in kept), "p99_ms": max(w["p99_ms"] for w in kept),
                     "slow": sum(w["slow"] for w in kept), "n": sum(w["each_n"] for w in kept)}}


def summary(folder: Path, data_dir=None) -> dict:
    """Per model: windows timed, median of the window means, spread (lowest and highest window mean), lowest
    free memory after load. A model with fewer than 3 windows has no median (D83: never from one window). The end
    window of an end-in-exec card (`end_window`, Lead call) is reported apart (`end_window_ms`), never in the median."""
    folder = Path(folder)
    run = json.loads((folder / "run.json").read_text()) if (folder / "run.json").is_file() else {}
    card = json.loads((folder / "card.json").read_text()) if (folder / "card.json").is_file() else {}
    per: dict[str, list[dict]] = {}
    for w in windows_done(folder):
        per.setdefault(w["model"], []).append(w)
    models = {}
    for name, all_ws in per.items():
        # D83h: a window that carried the end stage is apart, also on a card run before D83h (its line has `end`)
        apart = lambda w: bool(w.get("end_window") or w.get("end"))       # noqa: E731
        ws = [w for w in all_ws if not apart(w)]
        end = [w["ms_mean"] for w in all_ws if apart(w)]
        if not ws:                                       # only the end window so far: nothing for the median yet
            models[name] = {"windows": 0, "median_ms": None, "low_ms": None, "high_ms": None, "mem_after_load": None,
                            "end_window_ms": end[0] if end else None}
            continue
        means = [w["ms_mean"] for w in ws]
        models[name] = {"windows": len(ws), "median_ms": statistics.median(means) if len(ws) >= cards.MIN_WINDOWS else None,
                        "low_ms": min(means), "high_ms": max(means),
                        # None where the board gives no figure (the laptop's agent has no /proc): QE PR 105 nit 4
                        "mem_after_load": min((w["mem_after_load"] for w in ws if w.get("mem_after_load") is not None),
                                              default=None),
                        # S7 bite 8: what the load took (free before minus free after, bytes), the lowest free
                        # memory after a window, and the Pi's peak (its process's VmHWM, bytes)
                        **_memory(ws),
                        **_each(ws),                     # lead 6: each inference kept (p50, p95, p99, slow ones)
                        # S7 bite 7 (D86): gross and net mJ per inference, or "not measured" and why
                        "energy": meter.energy(folder, run, ws, data_dir),
                        **({"end_window_ms": end[0]} if end else {})}
    chart = meter.chart(folder, windows_done(folder)) if run.get("meter") or run.get("meter_check") else None
    return {"run_id": folder.name, "run": run, "models": models, "diagnostic": diagnostic(card) if card else None,
            "power_chart": chart,
            "several": several_summary(folder) if card.get("several") else None,
            "images": images_summary(folder, card)}


def images_summary(folder: Path, card: dict) -> dict | None:
    """D116: how far the images stage got, and the laptop's score (score.json, part 2) when it has been made."""
    if not card.get("images"):
        return None
    done = windows_done(folder, "images.jsonl")
    total = len(card["images"]["images"]) * len(card.get("models") or [])
    scored = None
    if (folder / "score.json").is_file():
        try:
            scored = json.loads((folder / "score.json").read_text())
        except ValueError:
            scored = None
    return {"done": len(done), "total": total, "complete": total > 0 and len(done) >= total, "score": scored}


def _memory(ws: list[dict]) -> dict:
    def most(k, f):
        vals = [w[k] for w in ws if w.get(k) is not None]
        return f(vals) if vals else None
    took = [w["mem_before_load"] - w["mem_after_load"] for w in ws
            if w.get("mem_before_load") is not None and w.get("mem_after_load") is not None]
    return {"mem_load_bytes": max(took) if took else None, "mem_low": most("mem_after", min),
            "vm_hwm": most("vm_hwm", max)}


def runs_for_card(data_dir, number: int) -> list[dict]:
    root = Path(data_dir) / "bench"
    found = []
    for p in sidecars.real(root.glob("*/run.json")) if root.is_dir() else []:
        try:
            if json.loads(p.read_text()).get("card") == number:
                found.append(summary(p.parent, data_dir))
        except ValueError:
            continue
    return sorted(found, key=lambda s: s["run_id"], reverse=True)
