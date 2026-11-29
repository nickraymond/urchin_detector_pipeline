"""The power add-on (S7 bite 7, D86): an optional meter per bench unit. Without one every run works and says
"not measured". Listed only in config.local.toml, never in git:

    [bench.meters.<unit name>]          # a unit from [bench.units], or "fake" for the fake unit
    kind = "fake"                       # one of KINDS; a kind that is not built yet is refused, never guessed
    address = "<the meter's address>"   # what the kind needs to find it (e.g. an I2C address); kept as written
    channels = { n6 = 1, ae3 = 2 }      # the meter channel on each board's supply; a board left out is not measured
    hz = 10                             # samples per second (the earlier power_log.py: 10)

While a metered run times its windows, the meter writes `power.jsonl` in the run folder: one row per sample,
{"ts": laptop epoch s, "board", "ch", "V", "mA", "mW"}, stamped on the same clock as each window's `t0`/`t1` in
timing.jsonl. Energy per inference follows the earlier `power_calc.py` (:70-79): gross = the window's mean mW x the
board's own ms per inference (load x n x ms / n); net subtracts the idle mean of the 10 s ending 1 s before the window,
so a metered run waits IDLE_S + 1 s before each window. The figures say "not validated" until a known-load check for
that unit, kind, address and channel has passed and was saved before the run started (`meter_checks.jsonl`).

A kind is a class with `start(path, board, channel)` and `stop()`; `Polled` kinds give `read(channel) -> (V, mA)`
and the thread here does the rest. Only the fake kind is built: no meter is on the rig yet, and the chip on nereus001's
N6 and its channel are not known here (D86: channels are never guessed)."""

from __future__ import annotations

import json
import random
import statistics
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

IDLE_S, GAP_S = 10.0, 1.0       # power_calc.py --idle-s 10, ending 1 s before the window
KEYS = {"kind", "address", "channels", "hz", "idle_s"}
BOARDS = ("pi", "n6", "ae3")
NOT_MEASURED = "not measured"


@dataclass(frozen=True)
class MeterConfig:
    unit: str
    kind: str
    address: str
    channels: dict = field(default_factory=dict)      # board -> channel
    hz: float = 10.0
    idle_s: float = IDLE_S                            # the fake kind only may shorten it (tests)

    def record(self, board: str) -> dict:
        """What run.json keeps: the meter as it was when the run started."""
        return {"kind": self.kind, "address": self.address, "board": board, "channel": self.channels.get(board),
                "hz": self.hz, "idle_s": self.idle_s}


class Polled:
    """A meter read one sample at a time; a thread writes the rows at `hz` until stop()."""

    def __init__(self, mc: MeterConfig, clock=time.time):
        self.mc, self.clock, self._stop, self._thread = mc, clock, threading.Event(), None

    def read(self, channel) -> tuple[float, float]:
        raise NotImplementedError

    def start(self, path: Path, board: str, channel) -> None:
        f = open(path, "a", encoding="utf-8", buffering=1)      # one row per line, flushed (partial logs stay valid)

        def loop():
            period = 1.0 / self.mc.hz
            with f:
                while not self._stop.is_set():
                    ts = self.clock()
                    v, ma = self.read(channel)
                    f.write(json.dumps({"ts": round(ts, 3), "board": board, "ch": channel, "V": round(v, 3),
                                        "mA": round(ma, 2), "mW": round(v * ma, 2)}) + "\n")
                    self._stop.wait(max(0.0, period - (self.clock() - ts)))

        self._thread = threading.Thread(target=loop, name="meter", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)


class FakeMeter(Polled):
    """The fake unit's meter: `idle_mW` between windows, `load_mW` while the worker marks a window busy."""

    def __init__(self, mc: MeterConfig, idle_mW: float = 500.0, load_mW: float = 900.0, volts: float = 5.0,
                 noise: float = 0.01, seed: int = 0, clock=time.time):
        super().__init__(mc, clock)
        self.idle_mW, self.load_mW, self.volts, self.noise = idle_mW, load_mW, volts, noise
        self.busy, self.rng = False, random.Random(seed)

    def read(self, channel) -> tuple[float, float]:
        mw = (self.load_mW if self.busy else self.idle_mW) * (1 + self.rng.uniform(-self.noise, self.noise))
        return self.volts, mw / self.volts


KINDS = {"fake": FakeMeter}      # a real kind joins here once its chip and channels are known (Nick)


def parse(raw, unit_names, fake_name: str) -> tuple[dict[str, MeterConfig], list[str]]:
    """[bench.meters] -> ({unit: MeterConfig}, problems). A bad entry is left out with why; its unit is then
    not measured, and every run still works."""
    meters, problems = {}, []
    if raw is None:
        return meters, problems
    if not isinstance(raw, dict):
        return meters, ["[bench.meters] must be a table of units; no meter is used."]
    for unit, body in raw.items():
        why = _problem(unit, body, unit_names, fake_name)
        if why:
            problems.append(f"Meter for {unit!r} left out (its runs say \"{NOT_MEASURED}\"): {why}")
            continue
        meters[unit] = MeterConfig(unit, body["kind"], str(body["address"]).strip(), dict(body.get("channels", {})),
                                   float(body.get("hz", 10.0)), float(body.get("idle_s", IDLE_S)))
    return meters, problems


def _problem(unit, body, unit_names, fake_name) -> str:
    if unit != fake_name and unit not in unit_names:
        return "it is not a unit listed under [bench.units] (or \"fake\")."
    if not isinstance(body, dict):
        return "it must be a table with kind, address and channels."
    unknown = sorted(set(body) - KEYS)
    if unknown:
        return f"unknown key(s) {', '.join(unknown)} (known: {', '.join(sorted(KEYS))})."
    kind = body.get("kind")
    if kind not in KINDS:
        return (f"meter kind {kind!r} is not built yet (built: {', '.join(KINDS)}); a kind is added once its chip "
                "is known, never guessed.")
    if (kind == "fake") != (unit == fake_name):
        return "the fake meter goes with the fake unit only, and the fake unit takes the fake meter only."
    if not str(body.get("address", "")).strip():
        return "it has no address."
    chans = body.get("channels", {})
    if not isinstance(chans, dict) or any(b not in BOARDS for b in chans) or \
            any(not isinstance(c, int) or isinstance(c, bool) for c in chans.values()):
        return f"channels must be a table of board = channel number, boards from {', '.join(BOARDS)}."
    if len(set(chans.values())) != len(chans):
        return "two boards share one channel."
    hz = body.get("hz", 10.0)
    if not isinstance(hz, (int, float)) or isinstance(hz, bool) or not 1 <= hz <= 1000:
        return "hz must be a number from 1 to 1000."
    idle = body.get("idle_s", IDLE_S)
    if idle != IDLE_S and kind != "fake":
        return f"idle_s is fixed at {IDLE_S:g} s for a real meter (D86); only the fake meter may shorten it."
    if not isinstance(idle, (int, float)) or isinstance(idle, bool) or idle <= 0:
        return "idle_s must be a positive number."
    return ""


def why_not(mc: MeterConfig | None, unit: str, board: str) -> str | None:
    """None when this unit's board is metered, else why it is not (shown after "not measured")."""
    if mc is None:
        return f"no meter listed for {unit}"
    if board not in mc.channels:
        return f"the meter for {unit} lists no channel for its {board} (channels are never guessed)"
    return None


def open_meter(mc: MeterConfig, **fake):
    return KINDS[mc.kind](mc, **fake) if mc.kind == "fake" else KINDS[mc.kind](mc)


# -- reading the rows back (the summary; no meter needed) --

def rows(folder: Path) -> list[tuple[float, float]]:
    p = Path(folder) / "power.jsonl"
    out = []
    if not p.is_file():
        return out
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
            out.append((float(r["ts"]), float(r["mW"])))
        except (ValueError, KeyError, TypeError):
            continue                     # a line cut by a crash
    return out


def _mean(samples, t0, t1):
    sel = [mw for ts, mw in samples if t0 <= ts <= t1]
    return (sum(sel) / len(sel), len(sel)) if sel else (None, 0)


def window_energy(samples, w: dict, idle_s: float = IDLE_S) -> dict:
    """One window: load and idle mean mW, gross and net mJ per inference (power_calc.py :70-79, with the board's own
    ms per inference as the time per inference). Missing rows give None, never a guess."""
    t0, t1 = w.get("t0"), w.get("t1")
    if t0 is None or t1 is None:
        return {"load_mW": None, "idle_mW": None, "gross_mJ": None, "net_mJ": None, "rows": 0}
    load, n_load = _mean(samples, t0, t1)
    idle, _ = _mean(samples, t0 - GAP_S - idle_s, t0 - GAP_S)
    s = w["ms_mean"] / 1000.0
    return {"load_mW": load, "idle_mW": idle, "rows": n_load,
            "gross_mJ": load * s if load is not None else None,
            "net_mJ": (load - idle) * s if load is not None and idle is not None else None}


def checks(data_dir) -> list[dict]:
    p = Path(data_dir) / "bench" / "meter_checks.jsonl"
    if not p.is_file():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def validated(data_dir, unit: str, meter: dict, started: str | None) -> dict | None:
    """The latest passed known-load check for this unit, kind, address and channel saved before the run started (or in
    the same second: `at` and `started` are both `_now()`, to the second, so a tie counts as before),
    or None ("not validated")."""
    same = [c for c in checks(data_dir) if c.get("passed") and c.get("unit") == unit
            and all(c.get(k) == meter.get(k) for k in ("kind", "address", "channel"))
            and started and str(c.get("at", "")) <= started]
    return max(same, key=lambda c: c["at"]) if same else None


def energy(folder: Path, run: dict, windows: list[dict], data_dir=None) -> dict:
    """A model's energy for the run summary: "not measured" with why, or the median gross and net mJ per inference
    over its windows (from 3 windows, as the ms, D83) and whether the meter was validated."""
    m = run.get("meter")
    if not m:
        return {"state": NOT_MEASURED, "why": run.get("meter_why") or "no meter listed for this unit"}
    samples = rows(folder)
    per = [window_energy(samples, w, m.get("idle_s", IDLE_S)) for w in windows]
    gross = [e["gross_mJ"] for e in per if e["gross_mJ"] is not None]
    net = [e["net_mJ"] for e in per if e["net_mJ"] is not None]
    mid = lambda xs: statistics.median(xs) if len(xs) >= 3 else None      # noqa: E731
    check = validated(data_dir, run.get("unit"), m, run.get("started")) if data_dir else None
    return {"state": "measured" if gross else NOT_MEASURED,
            "why": None if gross else (f"no power rows inside the windows (each window shorter than one sample at "
                                       f"{m.get('hz')} Hz, or the meter wrote nothing: see power.jsonl)"),
            "gross_mJ": mid(gross), "net_mJ": mid(net), "windows": len(gross),
            "load_mW": mid([e["load_mW"] for e in per if e["load_mW"] is not None]),
            "idle_mW": mid([e["idle_mW"] for e in per if e["idle_mW"] is not None]),
            "validated": check is not None, "check": check, "fake": m.get("kind") == "fake"}


# -- the power-over-time chart (bite 7b) --

def chart(folder: Path, windows: list[dict], width: int = 480, height: int = 90, most: int = 600) -> dict | None:
    """Points for an inline SVG of mW over the run (at most `most`, every k-th row), with each window's span; None
    when the run has no rows. Plain numbers in SVG units; the template draws them."""
    samples = rows(folder)
    if not samples:
        return None
    t_lo, t_hi = samples[0][0], samples[-1][0]
    lo, hi = min(mw for _, mw in samples), max(mw for _, mw in samples)
    span_t, span_w = (t_hi - t_lo) or 1.0, (hi - lo) or 1.0
    x = lambda t: round((t - t_lo) / span_t * width, 1)                     # noqa: E731
    y = lambda mw: round(height - (mw - lo) / span_w * height, 1)            # noqa: E731
    step = max(1, -(-len(samples) // most))          # ceiling: never more than `most` points (QE 13/14, PR 177)
    return {"width": width, "height": height, "seconds": round(t_hi - t_lo, 1), "min_mW": lo, "max_mW": hi,
            "points": " ".join(f"{x(t)},{y(mw)}" for t, mw in samples[::step]),
            "windows": [{"x": x(w["t0"]), "w": max(0.5, round(x(w["t1"]) - x(w["t0"]), 1))}
                        for w in windows if w.get("t0") is not None and w.get("t1") is not None]}


# -- the known-load check (bite 7b): a reviewed card, run by the worker, saved in meter_checks.jsonl --

TOLERANCE_PCT = 5.0       # D86b (Lead call): the default; the card's writer may set another, and the review sees it
CHECK_S = 10.0


def known_load(mc: MeterConfig, board: str, expected_mW: float, tolerance_pct: float, seconds: float,
               folder: Path, sleep=time.sleep, **fake) -> dict:
    """Run the meter on `board`'s channel for `seconds` with the known load attached, and compare its mean with the
    expected mW. Rows go to the run's power.jsonl like any run's."""
    m = open_meter(mc, **fake)
    if mc.kind == "fake":                    # QE 14 (PR 177): only the fake meter has this switch
        m.busy = True                        # the fake meter: the known load is on
    t0 = time.time()
    m.start(Path(folder) / "power.jsonl", board, mc.channels[board])
    try:
        sleep(seconds)
    finally:
        m.stop()
    mean, n = _mean(rows(folder), t0, time.time())
    passed = mean is not None and abs(mean - expected_mW) <= expected_mW * tolerance_pct / 100.0
    return {**mc.record(board), "unit": mc.unit, "expected_mW": expected_mW, "tolerance_pct": tolerance_pct,
            "seconds": seconds, "mean_mW": mean, "rows": n, "passed": passed}


def save_check(data_dir, result: dict) -> None:
    p = Path(data_dir) / "bench" / "meter_checks.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(result, sort_keys=True) + "\n")
