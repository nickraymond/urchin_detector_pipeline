"""S7 bite 5b-ii-a: the AE3's ROMFS0 route (D82) against the fake AE3 (tests/fake_ae3.py: a fake bootloader over a
small ROMFS0), with the real agent as a child process. The image is the backup's entries plus ours at the AE3's model
alignment 16, written to alt 6 only, read back up to its length, booted by a TOC read with -R, /rom checked; every
fault and the card's end put the backup's ROMFS0 back. Nothing here touches a board, ssh or the real tools."""

import hashlib
import json

import pytest

from app.bench import riglog, romfs
from app.bench.ae3_board import AE3Board, rom_file_checked
from app.bench.board import LOAD_FAILED, NOT_LOADED, READBACK, RESTORE_FAILED, BoardError, Model
from app.bench.transport import LocalTransport
from app.bench.units import parse
from tests.test_bench_ae3 import NAME, calls, fault, tool

P = 16384                                      # a small stand-in for the 24 MiB partition
SERIAL = "FAKE0AE3SERIAL"
VENDOR = [romfs.Entry("stage1_v2_256_int8.tflite", bytes(range(256)) * 9, 16),
          romfs.Entry("person_detect.txt", b"person\n", 4)]
ROMNAME = NAME + ".tflite"


@pytest.fixture
def rig(tmp_path):
    state, ports = tmp_path / "ae3", tmp_path / "by-id"
    (state / "flash").mkdir(parents=True)
    ports.mkdir()
    (ports / "usb-OpenMV_OpenMV_Camera_AE3-if00").touch()
    (state / "flash" / "main.py").write_text("print('his')\n")
    image = romfs.encode(VENDOR)
    partition = image + bytes(range(256)) * ((P - len(image)) // 256) + b"\x07" * ((P - len(image)) % 256)
    (state / "romfs0.bin").write_bytes(partition)       # past the image: not erased (old bytes), as on the board
    (state / "partition").write_text(str(P))
    backup = tmp_path / "ae3_ROMFS0.bin"
    backup.write_bytes(partition + b"\x00" * 4)          # dfu-util's 4 bytes of read padding
    data = tmp_path / "data"
    out = data / "fit" / NAME / "targets" / "ae3"
    (out / "rom").mkdir(parents=True)
    model_file = out / "rom" / "model_int8_vela.tflite"
    model_file.write_bytes(b"TFL3" + bytes(range(256)) * 4)
    (out / "fit.json").write_text(json.dumps({"rom": {"converts": True, "sha256": hashlib.sha256(
        model_file.read_bytes()).hexdigest()}}))
    extra = ("--mpremote", tool(tmp_path, state, "mpremote"), "--dfu-util", tool(tmp_path, state, "dfu-util"),
             "--ports", str(ports / "*"), "--back-s", "2", "--settle-s", "1")

    def board(**kw):
        return AE3Board(parse({}).unit("fake"), data, LocalTransport(tmp_path / "agent", extra=extra, timeout_s=30),
                        **{"route": "romfs0", "dfu_serial": SERIAL, "backup": backup,
                           "backup_sha256": hashlib.sha256(backup.read_bytes()).hexdigest(), "partition": P, **kw})
    return {"board": board, "state": state, "data": data, "model": Model(NAME, model_file), "partition": partition,
            "tmp": tmp_path}


def never_boot_or_recovery(state):
    """Only alt 6 was written; alts 0 (BOOT) and 7 (RECOVERY) were never selected; /flash untouched."""
    return (not any((state / f"alt{a}_written").exists() for a in range(8) if a != 6)
            and not (state / "alt0_selected").exists() and not (state / "alt7_selected").exists()
            and sorted(p.name for p in (state / "flash").iterdir()) == ["main.py"])


def test_a_romfs0_load_is_the_backups_entries_plus_ours_timed_from_rom_and_restored(rig):
    b, state = rig["board"](), rig["state"]
    done = b.load(rig["model"])
    written = (state / "romfs0.bin").read_bytes()
    entries, length = romfs.decode(written, romfs.AE3_MODEL_ALIGN)
    assert [e.name for e in entries] == ["stage1_v2_256_int8.tflite", "person_detect.txt", ROMNAME]
    assert entries[:2] == VENDOR and entries[2].data == rig["model"].path.read_bytes() and entries[2].align == 16
    assert romfs.encode(entries) == written[:length]                       # 16-byte alignment, as OpenMV's AE3 image
    assert done["route"] == "ROMFS0 (DFU alt 6)" and set(done["rom"]) == {e.name for e in entries}
    assert written[length:] == rig["partition"][length:]                   # past the image: as it was
    t = b.time(NAME, 20)
    assert t["ms_mean"] == pytest.approx(26.4) and t["input_check"].startswith("sha256")
    model = [c for c in calls(state) if c[0] == "mpremote" and "ml.Model('/rom/" + ROMNAME in c[-1]]
    assert model                                                           # opened in place from /rom
    r = b.restore()
    b.finish()
    b.close()
    assert (state / "romfs0.bin").read_bytes() == rig["partition"] and r["target"] == "the backup"
    assert len(r["rom"]) == 2 and never_boot_or_recovery(state)
    dfu = [c for c in calls(state) if c[0] == "dfu-util" and "-a" in c]
    assert {c[c.index("-a") + 1] for c in dfu} == {"6", "4"} and all("-S" in c for c in dfu)
    assert [c[c.index("-a") + 1] for c in dfu if "-R" in c] == ["4", "4"]  # each boot is a read of TOC with -R
    rows = [r["what"] for r in riglog.read(rig["data"])]
    assert any(w.startswith("write our ROMFS0 image to the AE3 (DFU alt 6") for w in rows)
    assert "restore the AE3's ROMFS0 from the backup (DFU alt 6)" in rows


def test_only_a_rom_compile_is_written(rig):
    b, state = rig["board"](), rig["state"]
    other = rig["model"].path.parent.parent / "model_int8_vela.tflite"      # the /flash compile
    other.write_bytes(b"TFL3 flash")
    for path in (other, rig["model"].path):
        if path == rig["model"].path:
            path.write_bytes(path.read_bytes() + b"changed")                  # its sha256 no longer fit.json's
        with pytest.raises(BoardError) as e:
            b.load(Model(NAME, path))
        assert e.value.stop == LOAD_FAILED and "RTSS_HP_SRAM_OSPI" in str(e.value)
    b.close()
    assert not calls(state)


def test_a_bad_read_back_restores_the_backup(rig):
    b, state = rig["board"](), rig["state"]
    fault(state, corrupt_write=1)
    with pytest.raises(BoardError) as e:
        b.load(rig["model"])
    b.close()
    assert e.value.stop == READBACK and "put back from the backup" in str(e.value)
    assert (state / "romfs0.bin").read_bytes() == rig["partition"] and never_boot_or_recovery(state)


def test_no_dfu_serial_nothing_is_sent(rig):
    b = rig["board"](dfu_serial="")
    with pytest.raises(BoardError) as e:
        b.load(rig["model"])
    b.close()
    assert e.value.stop == LOAD_FAILED and "ae3_dfu_serial" in str(e.value) and not calls(rig["state"])


def test_a_model_already_in_rom_is_timed_with_no_write(rig):
    b, state = rig["board"](), rig["state"]
    b.use_rom(["stage1_v2_256_int8.tflite"])
    t = b.time("stage1_v2_256_int8.tflite", 20)
    assert t["ms_mean"] == pytest.approx(26.4)
    assert b.restore() == {"restored": False, "note": "nothing was written to ROMFS0"}
    b.close()
    assert not [c for c in calls(state) if c[0] == "dfu-util" and "-a" in c]
    assert [r["what"] for r in riglog.read(rig["data"])] == ["copy the bench agent"]   # no ROMFS0 change at all
    with pytest.raises(BoardError) as e:
        rig["board"]().use_rom(["not_there.tflite"])
    assert e.value.stop == NOT_LOADED


def test_a_failed_restore_is_restore_failed(rig):
    b, state = rig["board"](), rig["state"]
    b.load(rig["model"])
    fault(state, write_fails=1)
    with pytest.raises(BoardError) as e:
        b.restore()
    b.close()
    assert e.value.stop == RESTORE_FAILED


def test_the_agent_selects_only_alts_6_and_4_on_the_ae3(tmp_path):
    from app.bench.agent import bench_agent as ag
    a = ag.AE3(str(tmp_path), "mpremote", "dfu-util", "*", lambda done: None)
    a.serial = SERIAL
    assert a.dfu("-a", "6", "-D", "x")[-4:] == ["-a", "6", "-D", "x"] and a.dfu("-a", "4", "-U", "t", "-R")
    for bad in (("-a", "7", "-U", "x"), ("-a", "0", "-U", "x"), ("-a", "4", "-D", "x"), ("-l",)):
        with pytest.raises(ag.Stop, match="refused"):
            a.dfu(*bad)


def test_rom_file_checked_wants_the_rom_folder_and_fit_jsons_sha256(rig):
    assert rom_file_checked(rig["model"].path) == hashlib.sha256(rig["model"].path.read_bytes()).hexdigest()


def test_an_older_fit_json_without_rom_says_run_again_and_never_uses_the_flash_file(rig):
    """QE PR 153 nit 3: a fit.json from before bite 5b-i has no `rom`; nothing is sent and the page's fix is named."""
    fit = rig["model"].path.parent.parent / "fit.json"
    fit.write_text(json.dumps({"converts": True, "file": "model_int8_vela.tflite"}))
    b = rig["board"]()
    with pytest.raises(BoardError) as e:
        b.load(rig["model"])
    b.close()
    assert e.value.stop == LOAD_FAILED and "Run its AE3 cell again" in str(e.value) and not calls(rig["state"])
