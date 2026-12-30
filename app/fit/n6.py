"""N6 compiler step (S6 bite 3b, D52): ST Edge AI Core 4.0.0 through OpenMV's `tools/modelc.py`, inside the
`firmware-builder` container, as the earlier `ml/compile_model.sh` did; here the SDK, the OpenMV tree and
the input are mounted read-only. Docker must be running.

One option is added to OpenMV's profile, for both N6 compilers (D217): `--backward-range-estimation`. Without it the
compiler keeps too few bits for the sums inside some convolutions, and the board's scores stop at a ceiling the same
8-bit file does not have on the Mac. OpenMV's own file is not touched: a copy with the option is written beside the
output (`neuralart.json`) and mounted over it.

The output file keeps the name modelc gives it (`model_int8.tflite`), but it is not a TFLite file: it is
ST's relocatable Neural-ART binary for the N6's read-only model area (`compile_model.sh`, header).

Limit (source): `OMV_ROMFS_PART0_LENGTH 0x01800000` (24 MiB) in `boards/OPENMV_N6/board_config.h`. The
whole area is written as one image that must also hold the vendor's models (`ml/build_romfs_n6.sh`); how
much those take is bite 4's "stored together" check. ST Edge AI Core gives no speed estimate.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

from app.fit import reports

MODEL_AREA_BYTES = 0x01800000
LIMIT_SOURCE = "OpenMV boards/OPENMV_N6/board_config.h, OMV_ROMFS_PART0_LENGTH (24 MiB model area)"
PROFILE = "lib/stai/scripts/neuralart.json"       # in OpenMV's tree; modelc.py takes its "default" profile
ACCURACY_OPTION = "--backward-range-estimation"
# /sdk/gcc/bin is needed: ST's relocatable step links with arm-none-eabi-gcc (compile_model.sh)
INSIDE = ("export PATH=/sdk/python/bin:/sdk/stedgeai/Utilities/linux:/sdk/gcc/bin:$PATH; "
          "export PYTHONDONTWRITEBYTECODE=1; cd /omv; stedgeai --version | head -1; "
          'python3 tools/modelc.py --input /in/{name} --build-dir /out --stedge-args "--target stm32n6"')


def write_profile(openmv_dir: str | Path, out: Path) -> Path:
    """OpenMV's compile profile with ACCURACY_OPTION, written into `out`; ToolsMissing when it is not as expected."""
    from app.fit.convert_worker import ToolsMissing
    src = Path(openmv_dir) / PROFILE
    try:
        d = json.loads(src.read_text())
        options = d["Profiles"]["default"]["options"].split()
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        raise ToolsMissing(f"OpenMV's compile profile can't be used: {src} ({type(e).__name__}: {e}). Fix: set [fit] "
                           "openmv_dir in config.local.toml to an OpenMV firmware tree.") from None
    if ACCURACY_OPTION not in options:
        d["Profiles"]["default"]["options"] = " ".join([*options, ACCURACY_OPTION])
    made = out / "neuralart.json"
    made.write_text(json.dumps(d, indent=2))
    return made


def docker_command(tflite: Path, out: Path, fit: dict) -> list[str]:
    # --network none: the compile needs no network (QE PR 77: the output is byte-identical without it)
    return ["docker", "run", "--rm", "--network", "none", "--platform", "linux/amd64",
            "-v", f"{fit['sdk_dir']}:/sdk:ro", "-v", f"{fit['openmv_dir']}:/omv:ro",
            "-v", f"{out / 'neuralart.json'}:/omv/{PROFILE}:ro",
            "-v", f"{tflite.parent}:/in:ro", "-v", f"{out}:/out",
            fit["docker_image"], "bash", "-lc", INSIDE.format(name=tflite.name)]


def compile(tflite: Path, out: Path, job: dict) -> dict:
    from app.fit.convert_worker import ToolsMissing
    fit = job["fit"]
    for key, what in (("sdk_dir", "OpenMV SDK"), ("openmv_dir", "OpenMV firmware tree")):
        if not Path(fit[key]).is_dir():
            raise ToolsMissing(f"{what} not found: {fit[key]}. Fix: set [fit] {key} in config.local.toml.")
    try:
        up = subprocess.run(["docker", "info"], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise ToolsMissing(f"Docker cannot be run ({e}). Fix: install and start Docker Desktop.") from None
    if up.returncode != 0:
        raise ToolsMissing("Docker is not running. Fix: start Docker Desktop, then run this again.")
    write_profile(fit["openmv_dir"], out)
    # an earlier build's output goes first: stedgeai stops with E103 when its workspace is already there (seen on the SSD)
    shutil.rmtree(out / tflite.stem, ignore_errors=True)
    (out / tflite.name).unlink(missing_ok=True)
    done = subprocess.run(docker_command(tflite, out, fit), capture_output=True, text=True)
    log = done.stdout + done.stderr
    (out / "compile.log").write_text(log)
    if "Unable to find image" in log or "No such image" in log:
        raise ToolsMissing(f"Container image {fit['docker_image']} not found. Fix: build it as the earlier "
                           "work did (ADIN_SPI_OpenMV/firmware/openmv_build/), or set [fit] docker_image.")
    version = next((l.strip() for l in log.splitlines() if l.startswith("ST Edge AI Core")), "ST Edge AI Core")
    base = {"tool": version, "tool_args": f"--target stm32n6 --relocatable, OpenMV modelc.py default profile {ACCURACY_OPTION}",
            "limit_bytes": MODEL_AREA_BYTES, "limit_source": LIMIT_SOURCE, "estimate_ms": None}
    made = out / tflite.name
    report = out / tflite.stem / "gen" / "network_generate_report.txt"
    if done.returncode != 0 or not made.is_file() or not report.is_file():
        return {**base, "converts": False, "error": reports.error_lines(log), "failing_layers": []}
    placed, sizes = reports.stedgeai_report(report.read_text(errors="replace")), reports.stedgeai_sizes(log)
    return {**base, "converts": True, "file": made.name, "file_bytes": made.stat().st_size,
            "params_bytes": sizes["params_bytes"], "memory_bytes": sizes["memory_bytes"],
            "placement": {"npu": placed["npu"], "hybrid": placed["hybrid"], "cpu": placed["cpu"],
                          "total": placed["total"], "unit": "epochs"},
            "failing_layers": placed["failing_layers"]}
