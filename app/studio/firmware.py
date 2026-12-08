"""The firmware label (Nick, 2026-12-07): is a board's firmware marked compatible with our model files? Read from
app/bench/firmware_compat.toml; docs/BOARD_FIRMWARE.md says why each entry is there. Warns, never blocks."""

from __future__ import annotations

import tomllib
from pathlib import Path

FILE = Path(__file__).resolve().parents[1] / "bench" / "firmware_compat.toml"


def entries(device: str, path: Path = FILE) -> list[dict]:
    return list(tomllib.loads(Path(path).read_text()).get(device, []))


def _v(s) -> str:
    return str(s or "").strip().lstrip("vV")


def check(device: str, info: dict, path: Path = FILE) -> dict:
    """{"status": "compatible" | "untested" | "unknown", "label": the board's firmware in words, "entry": the match}."""
    openmv, mp = info.get("openmv"), str(info.get("firmware") or "")
    label = (f"OpenMV v{_v(openmv)}" if openmv else "") + (f" ({mp})" if mp else "")
    for e in entries(device, path):
        if (openmv and _v(e.get("openmv")) == _v(openmv)) or (e.get("micropython") and e["micropython"] in mp):
            return {"status": e.get("status", "untested"), "label": label.strip() or "unknown", "entry": e}
    return {"status": "unknown", "label": label.strip() or "not reported", "entry": None}
