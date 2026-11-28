"""S7 bite 5b-i: the AE3 compile step also makes the /rom file (Vela with OpenMV's RTSS_HP_SRAM_OSPI config, as
ports/alif/alif.mk builds the /rom models) into targets/ae3/rom/, beside the /flash file. A fake Vela (no compiler)."""

import json
import sys
from pathlib import Path

from app.fit import ae3

FIX = Path(__file__).parent / "fixtures" / "fit"

FAKE_VELA = f"""#!{sys.executable}
import sys, pathlib
a = sys.argv[1:]
if a == ["--version"]:
    print("5.0.0"); sys.exit(0)
cfg, out, src = a[a.index("--system-config") + 1], pathlib.Path(a[a.index("--output-dir") + 1]), pathlib.Path(a[-1])
log = open(sys.argv[0] + ".calls", "a"); log.write(cfg + "\\n"); log.close()
if cfg in (pathlib.Path(sys.argv[0]).with_name("fail").read_text().split() if pathlib.Path(sys.argv[0]).with_name("fail").exists() else []):
    print("Error: fake failure for " + cfg); sys.exit(1)
(out / (src.stem + "_vela.tflite")).write_bytes(cfg.encode())
(out / (src.stem + "_summary_" + cfg + ".csv")).write_text(open({str(FIX / "vela_yolox_nano_summary.csv")!r}).read())
print(open({str(FIX / "vela_yolox_nano_log.txt")!r}).read())
"""


def setup(tmp_path, fail=""):
    tools, openmv = tmp_path / "tools", tmp_path / "openmv"
    vela = tools / ae3.VELA_ENV / "bin" / "vela"
    vela.parent.mkdir(parents=True)
    vela.write_text(FAKE_VELA)
    vela.chmod(0o755)
    if fail:
        (vela.parent / "fail").write_text(fail)
    (openmv / "tools").mkdir(parents=True)
    (openmv / "tools" / "vela.ini").write_text("[fake]\n")
    src = tmp_path / "int8" / "model_int8.tflite"
    src.parent.mkdir()
    src.write_bytes(b"int8")
    out = tmp_path / "targets" / "ae3"
    out.mkdir(parents=True)
    return src, out, {"tools_dir": str(tools), "fit": {"openmv_dir": str(openmv)}}, vela


def test_the_rom_file_is_compiled_with_the_ospi_config_beside_the_flash_file(tmp_path):
    src, out, job, vela = setup(tmp_path)
    r = ae3.compile(src, out, job)
    assert Path(str(vela) + ".calls").read_text().split() == ["RTSS_HP_DTCM_MRAM", "RTSS_HP_SRAM_OSPI"]
    assert r["converts"] and r["file"] == "model_int8_vela.tflite" and "DTCM_MRAM" in r["tool_args"]
    assert (out / "model_int8_vela.tflite").read_bytes() == b"RTSS_HP_DTCM_MRAM"      # the /flash file is unchanged
    rom = r["rom"]
    assert rom["converts"] and rom["file"] == "rom/model_int8_vela.tflite" and rom["system_config"] == "RTSS_HP_SRAM_OSPI"
    assert (out / rom["file"]).read_bytes() == b"RTSS_HP_SRAM_OSPI" and rom["file_bytes"] == 17
    assert len(rom["sha256"]) == 64 and rom["estimate_ms"] is not None and "alif.mk" in rom["source"]
    assert json.dumps(r)                                                               # fit.json can hold it


def test_a_failed_rom_compile_is_recorded_and_leaves_no_older_file(tmp_path):
    src, out, job, vela = setup(tmp_path)
    ae3.compile(src, out, job)
    (vela.parent / "fail").write_text("RTSS_HP_SRAM_OSPI")
    r = ae3.compile(src, out, job)
    assert r["converts"] and r["rom"]["converts"] is False and "fake failure" in r["rom"]["error"]
    assert not (out / "rom" / "model_int8_vela.tflite").exists()


def test_no_rom_compile_when_the_main_compile_fails(tmp_path):
    src, out, job, vela = setup(tmp_path, fail="RTSS_HP_DTCM_MRAM")
    r = ae3.compile(src, out, job)
    assert r["converts"] is False and "rom" not in r
    assert Path(str(vela) + ".calls").read_text().split() == ["RTSS_HP_DTCM_MRAM"]


def test_a_failed_main_compile_leaves_no_older_rom_file_or_summary(tmp_path):
    """QE PR 153 nits 1-2."""
    src, out, job, vela = setup(tmp_path)
    ae3.compile(src, out, job)
    assert (out / "rom" / "model_int8_vela.tflite").exists()
    (vela.parent / "fail").write_text("RTSS_HP_DTCM_MRAM")
    r = ae3.compile(src, out, job)
    assert r["converts"] is False and "rom" not in r
    assert not list((out / "rom").iterdir()) or [p.name for p in (out / "rom").iterdir()] == ["compile.log"]
