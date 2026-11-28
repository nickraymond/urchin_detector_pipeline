"""AE3 compiler step (S6 bite 3b, D52): Arm Vela 5.0.0, run natively from `<tools_dir>/vela-5.0.0-venv`
with OpenMV's `tools/vela.ini` and the arguments of the earlier `ml/compile_model.sh` (the ones OpenMV
compiles its own shipped models with). Reproduces the earlier container output byte for byte (DESIGN,
Bench results).

Limits (sources): the model area is the board's ROMFS partition 0, `OMV_ROMFS_PART0_LENGTH 0x01800000`
(24 MiB) in `boards/OPENMV_AE3/board_config.h` of the OpenMV tree: the HP core's partition (`#if CORE_M55_HP`), which
is the core Vela's RTSS_HP configuration targets; the HE core's is 1 MiB. Free memory on the board is not a
build-time fact: the earlier work measured 4.09 MB free before a model loads (`STAGE1.md`, 2026-08-23),
kept here as a reference until S7 measures it.

The /rom file (S7 bite 5b, D82): a model in the AE3's ROMFS0 is read in place from the OSPI flash, so OpenMV builds its
own /rom models with another Vela system config, `RTSS_HP_SRAM_OSPI` (`ports/alif/alif.mk`, the HP core's VELA_ARGS;
the earlier work's tiny ran from /rom with it, STAGE1.md 2026-08-24). After the main compile (the /flash file, whose
config is the one the earlier work and OpenMV's `modelc.py` use for a model copied into the heap), the same 8-bit file
is compiled again with ROM_ARGS into `rom/`. That file is what the ROMFS0 route writes; the cell's result stays the
main compile's. A failed /rom compile is recorded (`rom.error`) and changes nothing else.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from app import sidecars
from app.datasets import versions
from app.fit import reports

VELA_ENV = "vela-5.0.0-venv"
ARGS = ["--system-config", "RTSS_HP_DTCM_MRAM", "--accelerator-config", "ethos-u55-256",
        "--memory-mode", "Shared_Sram", "--optimise", "Performance"]
ROM_ARGS = ["--system-config", "RTSS_HP_SRAM_OSPI", "--accelerator-config", "ethos-u55-256",
            "--memory-mode", "Shared_Sram", "--optimise", "Performance"]     # alif.mk (HP) + mkromfs's --optimise
ROM_DIR = "rom"
MODEL_AREA_BYTES = 0x01800000
LIMIT_SOURCE = "OpenMV boards/OPENMV_AE3/board_config.h, OMV_ROMFS_PART0_LENGTH for the HP core (24 MiB model area)"
MEMORY_REFERENCE = {"bytes": 4_090_000, "source": "free memory measured on the AE3 in the earlier work "
                    "(STAGE1.md, 2026-08-23); not re-measured"}


def compile(tflite: Path, out: Path, job: dict) -> dict:
    from app.fit.convert_worker import ToolsMissing
    vela = Path(job["tools_dir"]) / VELA_ENV / "bin" / "vela"
    ini = Path(job["fit"]["openmv_dir"]) / "tools" / "vela.ini"
    for path, what in ((vela, "Arm Vela"), (ini, "OpenMV's vela.ini")):
        if not path.is_file():
            raise ToolsMissing(f"{what} not found: {path}. Fix: set the tools up (DESIGN D52).")
    version = subprocess.run([str(vela), "--version"], capture_output=True, text=True).stdout.strip()
    _clear_rom(out, tflite)                  # QE PR 153 nits 1-2: a failed compile never leaves an older /rom file
    done = subprocess.run([str(vela), *ARGS, "--output-dir", str(out), "--config", str(ini), str(tflite)],
                          capture_output=True, text=True)
    log = done.stdout + done.stderr
    (out / "compile.log").write_text(log)
    result = _main(tflite, out, done.returncode, log, version)
    if result["converts"]:
        result["rom"] = _rom(vela, ini, tflite, out)
    return result


def _clear_rom(out: Path, tflite: Path) -> None:
    """Remove an earlier /rom file and its summaries before any compile, so neither a failed main compile nor a failed
    /rom compile leaves an older /rom file or estimate behind (QE PR 153 nits 1-2)."""
    rom = out / ROM_DIR
    for p in [rom / f"{tflite.stem}_vela.tflite", *rom.glob(f"{tflite.stem}_summary_*.csv")] if rom.is_dir() else []:
        p.unlink()


def _rom(vela: Path, ini: Path, tflite: Path, out: Path) -> dict:
    """The /rom file: the same 8-bit file compiled with ROM_ARGS into out/rom/ (bite 5b)."""
    rom = out / ROM_DIR
    rom.mkdir(exist_ok=True)
    made = rom / f"{tflite.stem}_vela.tflite"
    done = subprocess.run([str(vela), *ROM_ARGS, "--output-dir", str(rom), "--config", str(ini), str(tflite)],
                          capture_output=True, text=True)
    log = done.stdout + done.stderr
    (rom / "compile.log").write_text(log)
    base = {"tool_args": " ".join(ROM_ARGS), "system_config": ROM_ARGS[1],
            "source": "OpenMV ports/alif/alif.mk VELA_ARGS for the HP core (the /rom models' config)"}
    if done.returncode != 0 or not made.is_file():
        return {**base, "converts": False, "error": reports.error_lines(log)}
    summaries = sorted(sidecars.real(rom.glob(f"{tflite.stem}_summary_*.csv")))
    est = reports.vela_summary(summaries[0].read_text())["estimate_ms"] if summaries else None
    return {**base, "converts": True, "file": f"{ROM_DIR}/{made.name}", "file_bytes": made.stat().st_size,
            "sha256": versions.sha256_file(made), "estimate_ms": est}


def _main(tflite: Path, out: Path, returncode: int, log: str, version: str) -> dict:
    base = {"tool": f"Arm Vela {version}", "tool_args": " ".join(ARGS), "limit_bytes": MODEL_AREA_BYTES,
            "limit_source": LIMIT_SOURCE, "memory_reference": MEMORY_REFERENCE}
    made = out / f"{tflite.stem}_vela.tflite"
    summaries = sorted(sidecars.real(out.glob(f"{tflite.stem}_summary_*.csv")))
    if returncode != 0 or not made.is_file() or not summaries:
        return {**base, "converts": False, "error": reports.error_lines(log),
                "failing_layers": reports.vela_log(log)["failing_layers"]}
    summary, placed = reports.vela_summary(summaries[0].read_text()), reports.vela_log(log)
    return {**base, "converts": True, "file": made.name, "file_bytes": made.stat().st_size,
            "memory_bytes": summary["memory_bytes"], "estimate_ms": summary["estimate_ms"],
            "placement": {"npu": placed["npu"], "hybrid": 0, "cpu": placed["cpu"],
                          "total": (placed["npu"] or 0) + (placed["cpu"] or 0), "unit": "operators"},
            "failing_layers": placed["failing_layers"]}
