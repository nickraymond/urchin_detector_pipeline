"""The firmware label (Nick, 2026-12-07): is a board's firmware marked as working with a model type? It never blocks
an install: the station pages show "Loading onto untested firmware" instead. (D229 does block: an N6 that is not the stock
v5.0.1 build gets nothing written, app/bench/agent/bench_agent.py `only_stock`.)

Two files, read together:
    app/bench/firmware_compat.toml          in git: the measured entries, each with its evidence (docs/BOARD_FIRMWARE.md)
    <data_dir>/bench/firmware_marks.toml    this laptop's marks, added by "Mark firmware as working" after an install
                                            whose checks all passed (its run id is the evidence)
An entry: [[<board>]] openmv, micropython (either matches), models (model types; none = every type), status."""

from __future__ import annotations

import json
import tomllib
from datetime import UTC, datetime
from pathlib import Path

FILE = Path(__file__).resolve().parents[1] / "bench" / "firmware_compat.toml"
MARKS = Path("bench") / "firmware_marks.toml"


def _read(path: Path) -> dict:
    return tomllib.loads(Path(path).read_text()) if Path(path).is_file() else {}


def entries(device: str, data_dir=None, path: Path = FILE) -> list[dict]:
    local = _read(Path(data_dir) / MARKS).get(device, []) if data_dir else []
    return list(_read(path).get(device, [])) + list(local)


def _v(s) -> str:
    return str(s or "").strip().lstrip("vV")


def label(info: dict) -> str:
    openmv, mp = (info or {}).get("openmv"), str((info or {}).get("firmware") or "")
    out = (f"OpenMV v{_v(openmv)}" if openmv else "") + (f" ({mp})" if mp else "")
    return out.strip() or "not reported"


def _same(e: dict, info: dict) -> bool:
    openmv, mp = (info or {}).get("openmv"), str((info or {}).get("firmware") or "")
    return bool((openmv and e.get("openmv") and _v(e["openmv"]) == _v(openmv))
                or (e.get("micropython") and e["micropython"] in mp))


def check(device: str, info: dict, model_type: str = "", data_dir=None, path: Path = FILE) -> dict:
    """{"status": "compatible" | "untested", "label", "entry"}: compatible only when an entry for this firmware says
    so and lists this model type (or no types)."""
    found = [e for e in entries(device, data_dir, path) if _same(e, info)
             and (not e.get("models") or not model_type or model_type in e["models"])]
    best = next((e for e in found if e.get("status") == "compatible"), None)
    return {"status": "compatible" if best else "untested", "label": label(info), "entry": best}


def mark(data_dir, device: str, info: dict, model_type: str, evidence: str) -> Path:
    """Add this laptop's mark: this firmware works with this model type (append-only)."""
    p = Path(data_dir) / MARKS
    p.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"\n[[{device}]]"]
    if (info or {}).get("openmv"):
        lines.append(f"openmv = {json.dumps('v' + _v(info['openmv']))}")
    mp = str((info or {}).get("firmware") or "")
    if "MicroPython " in mp:
        lines.append(f"micropython = {json.dumps(mp.split('MicroPython ', 1)[1].split()[0])}")
    if len(lines) == 1:
        raise ValueError("The board did not report its firmware, so it cannot be marked.")
    lines += [f"models = [{json.dumps(model_type)}]", 'status = "compatible"',
              f"evidence = {json.dumps(evidence)}", f"marked = {json.dumps(datetime.now(UTC).date().isoformat())}"]
    with open(p, "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    _read(p)                                   # still parses, or the error says so now
    return p
