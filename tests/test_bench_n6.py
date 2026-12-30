"""S7 bite 4b: the N6 write route (DFU alt 3, read-back, /rom listing, the timing script) and its built-in restore of
ROMFS0 from the backup, against a fake N6 (tests/fake_n6.py: fake mpremote and dfu-util over a 64 KiB partition).
Nothing here touches a board, ssh or the real dfu-util."""

import hashlib
import json
import os
import stat
import sys
import time
from pathlib import Path

import pytest

from app.bench import riglog, romfs
from app.bench.agent import bench_agent
from app.bench.board import INPUT_DIFFERS, LOAD_FAILED, READBACK, RESTORE_FAILED, BoardError, Model, open_board
from app.bench.n6_board import Backup, N6Board, rom_name
from app.bench.transport import LocalTransport
from app.bench.units import Refused, parse

FAKE = Path(__file__).with_name("fake_n6.py")
P = 64 * 1024
VENDOR = [romfs.Entry("vendor_det.tflite", bytes(range(256)) * 12, 32), romfs.Entry("vendor_det.txt", b"urchin\n", 4)]


def tool(tmp, state, name):
    p = tmp / name
    p.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{FAKE}" "{state}" {name} "$@"\n')
    p.chmod(p.stat().st_mode | stat.S_IEXEC)
    return str(p)


@pytest.fixture
def rig(tmp_path):
    """A fake N6 in app mode holding the 'backup' partition, an AE3 port beside it, and the backup file (+4 bytes)."""
    state, ports = tmp_path / "n6", tmp_path / "by-id"
    state.mkdir()
    ports.mkdir()
    (ports / "usb-OpenMV_OpenMV_Camera_AE3-if00").touch()
    (ports / "usb-MicroPython_Pyboard_Virtual_Comm_Port_N6-if00").touch()
    image = romfs.encode(VENDOR)
    partition = image + b"\xff" * (P - len(image))
    (state / "romfs0.bin").write_bytes(partition)
    (state / "backup.bin").write_bytes(partition)
    backup = tmp_path / "n6_ROMFS0.bin"
    backup.write_bytes(partition + b"\x00" * 4)
    data = tmp_path / "data"
    model_file = data / "fit" / "yolox-nano-conv-256-c5" / "n6" / "model_int8.tflite"
    model_file.parent.mkdir(parents=True)
    model_file.write_bytes(b"NBIN" + bytes(3000))
    extra = ("--mpremote", tool(tmp_path, state, "mpremote"), "--dfu-util", tool(tmp_path, state, "dfu-util"),
             "--ports", str(ports / "*"), "--partition", str(P), "--back-s", "2", "--settle-s", "1", "--tool-s", "10",
             "--listen-s", "0.1")
    unit = parse({}).unit("fake")
    board = N6Board(unit, data, LocalTransport(tmp_path / "agent", extra=extra, timeout_s=30), work_dir=tmp_path / "run",
                    backup=backup, backup_sha256=hashlib.sha256(backup.read_bytes()).hexdigest(), partition=P,
                    dfu_serial="FAKE0N6SERIAL")
    return {"board": board, "state": state, "data": data, "partition": partition,
            "model": Model("yolox-nano-conv-256-c5", model_file), "tmp": tmp_path, "extra": extra, "backup": backup}


def calls(state):
    return [json.loads(line) for line in (state / "calls.log").read_text().splitlines()] if (state / "calls.log").exists() else []


def fault(state, **f):
    (state / "faults.json").write_text(json.dumps(f))


def only_alt3_written(state):
    """Every write is alt 3, and every dfu-util call but the listing names the pinned serial (QE PR 123)."""
    dfu = [c for c in calls(state) if c[0] == "dfu-util"]
    writes = [c for c in dfu if "-D" in c]
    return (all(c[c.index("-a") + 1] == "3" for c in writes) and not list(state.glob("alt*_written"))
            and all(c[c.index("-S") + 1] == "FAKE0N6SERIAL" for c in dfu if "-l" not in c))


def ae3_asks(state):
    return [c for c in calls(state) if c[0] == "mpremote" and "OpenMV_Camera" in c[2]]


def test_a_load_writes_the_backups_entries_plus_ours_and_times_it(rig):
    b, state = rig["board"], rig["state"]
    done = b.load(rig["model"])
    try:
        entries, length = romfs.decode((state / "romfs0.bin").read_bytes())
        assert [e.name for e in entries] == ["vendor_det.tflite", "vendor_det.txt", "yolox-nano-conv-256-c5.tflite"]
        assert entries[:2] == VENDOR and entries[2].data == rig["model"].path.read_bytes()      # D82a, byte for byte
        assert done["rom"]["yolox-nano-conv-256-c5.tflite"] == 3004 and done["route"] == "ROMFS0, DFU alt 3"
        assert (state / "mode").read_text() == "app"                                           # booted again
        t = b.time("yolox-nano-conv-256-c5", 300)
        assert t["n"] == 300 and t["warmups"] == 2 and t["ms_mean"] == pytest.approx(10.6) and t["ms_max"] == 10.7
        assert t["mem_before_load"] == 25_000_000 and t["mem_after_load"] == 24_000_000
        info = b.info()
        assert info["kind"] == "n6" and info["board_type"] == "N6" and "yolox-nano-conv-256-c5.tflite" in info["rom"]
    finally:
        b.close()
    assert only_alt3_written(state)
    assert not any(c[0] == "mpremote" and "OpenMV_Camera" in c[2] for c in calls(state))   # the AE3 was not asked
    assert [r["state"] for r in riglog.read(rig["data"]) if r["what"].startswith("load")] == ["done"]


@pytest.mark.parametrize("faults, stop", [({"corrupt_write": 1}, READBACK), ({"write_fails": 1}, LOAD_FAILED),
                                          ({"hide": "yolox-nano-conv-256-c5.tflite"}, LOAD_FAILED)])
def test_a_failed_load_puts_the_backup_back_by_itself(rig, faults, stop):
    b, state = rig["board"], rig["state"]
    fault(state, **faults)                       # "hide": /rom lacks ours, so the listing check fails; the backup's passes
    with pytest.raises(BoardError) as e:
        b.load(rig["model"])
    b.close()
    assert e.value.stop == stop
    assert "put back from the backup: read back identical" in str(e.value)
    assert (state / "romfs0.bin").read_bytes() == rig["partition"] and (state / "mode").read_text() == "app"
    assert only_alt3_written(state)
    rows = riglog.read(rig["data"])
    assert [r["state"] for r in rows if r["what"].startswith("restore ROMFS0")] == ["done"]
    assert [r["state"] for r in rows if r["what"].startswith("load")] == ["failed"]


def test_a_fault_in_a_window_restores_too(rig):
    b, state = rig["board"], rig["state"]
    b.load(rig["model"])
    fault(state, time_fails=True)
    with pytest.raises(BoardError) as e:
        b.time("yolox-nano-conv-256-c5", 10)
    b.close()
    assert e.value.stop == "script_failed" and "Failed to load network" in str(e.value) and "put back" in str(e.value)
    assert "stage 2 (ml.Model) did not answer; the last stage that answered: stage 1 (import)" in str(e.value)
    assert e.value.detail["stage_failed"] == 2 and e.value.detail["last_stage"] == 1
    assert (state / "romfs0.bin").read_bytes() == rig["partition"] and len(b.restores) == 1


def test_a_board_that_does_not_come_back_is_restore_failed(rig):
    """Our image boots into nothing (no serial, no DFU): the restore cannot run, and the job says so loudly."""
    b, state = rig["board"], rig["state"]
    fault(state, dead_unless_backup=True)
    with pytest.raises(BoardError) as e:
        b.load(rig["model"])
    b.close()
    assert e.value.stop == RESTORE_FAILED and "did not verify" in str(e.value)
    assert not any(c[0] == "mpremote" and "OpenMV_Camera" in c[2] for c in calls(state))   # 60 s of waiting: AE3 untouched
    assert [r["state"] for r in riglog.read(rig["data"]) if r["what"].startswith("restore ROMFS0")] == ["failed"]


def test_nothing_reaches_the_rig_when_the_backup_is_not_the_recorded_one(rig):
    b, state = rig["board"], rig["state"]
    b.backup_sha256 = "0" * 64
    with pytest.raises(BoardError, match="not the recorded"):
        b.load(rig["model"])
    b.close()
    assert calls(state) == [] and not b.restores


def test_a_backup_that_does_not_re_encode_is_refused(tmp_path):
    """QE PR 119 nit 1: encode(decode(x)) == x[:length] on the backup before anything is built."""
    odd = romfs.encode([romfs.Entry("label.txt", b"x" * 5, 32)])          # aligned as decode would not guess
    raw = odd + b"\xff" * (P - len(odd)) + b"\x00" * 4
    f = tmp_path / "b.bin"
    f.write_bytes(raw)
    with pytest.raises(BoardError, match="known-good"):
        Backup(f, hashlib.sha256(raw).hexdigest(), P)


def test_the_agent_writes_no_alt_but_3(tmp_path):
    n6 = bench_agent.N6(str(tmp_path), "mpremote", "dfu-util", "", lambda d: None)
    for alt in (0, 1, 2):
        with pytest.raises(bench_agent.Stop, match="only alt 3"):
            n6.write(str(tmp_path / "x"), alt=alt)


def test_rom_names_and_the_real_unit_wiring(tmp_path):
    assert rom_name("yolox-nano-conv-256-c5") == "yolox-nano-conv-256-c5.tflite" and rom_name("a/b.tflite") == "a_b.tflite"
    unpinned = parse({"field_units": ["field-pi"], "units": {"benchpi": {"ssh_host": "benchpi", "cameras": ["n6"]}}})
    with pytest.raises(Refused, match="n6_dfu_serial"):                  # no serial in config: no N6 board at all
        open_board(unpinned.unit("benchpi"), "n6", tmp_path, bench=unpinned)
    bench = parse({"field_units": ["field-pi"], "n6_dfu_serial": "ABCDEF0123456789",
                   "units": {"benchpi": {"ssh_host": "benchpi", "cameras": ["n6"]}}})
    board = open_board(bench.unit("benchpi"), "n6", tmp_path, bench=bench, log_dir=tmp_path / "run")
    assert isinstance(board, N6Board) and board.transport.unit.name == "benchpi"       # built; nothing connected
    assert board.dfu_serial == "ABCDEF0123456789"
    with pytest.raises(Refused, match="lists no ae3"):             # [bench] lists only the N6 on this unit
        open_board(bench.unit("benchpi"), "ae3", tmp_path, bench=bench)
    pi_only = parse({"field_units": ["field-pi"], "units": {"benchpi": {"ssh_host": "benchpi", "cameras": []}}})
    with pytest.raises(Refused, match="lists no n6"):
        open_board(pi_only.unit("benchpi"), "n6", tmp_path, bench=pi_only)


class _Script(LocalTransport):
    def __init__(self, folder, code):
        super().__init__(folder, timeout_s=2)
        self.code = code

    def argv(self):
        return [sys.executable, "-c", self.code]


HELLO = "import sys, json\nfor line in sys.stdin:\n    r = json.loads(line)\n"


def test_a_late_line_from_an_earlier_request_is_dropped(tmp_path):
    """QE PR 119 nit 2: an answer to request 1 arriving during request 2 is not taken for request 2's answer."""
    code = HELLO + ('    if r["id"] > 1: print(json.dumps({"id": r["id"] - 1, "alive": True}))\n'
                    '    print(json.dumps({"id": r["id"], "ok": True, "op": r["op"]}), flush=True)\n')
    t = _Script(tmp_path, code)
    t.start()
    assert t.request("info")["op"] == "info"
    t.close()


def test_an_agent_that_ends_says_so(tmp_path):
    """QE PR 119 nit 3: stdout closed is 'the agent ended', with the log's tail, not 'within 60 s'."""
    code = HELLO + ('    if r["op"] == "hello": print(json.dumps({"id": r["id"], "ok": True}), flush=True)\n'
                    '    else: sys.stderr.write("Traceback: boom\\n"); sys.exit(1)\n')
    t = _Script(tmp_path, code)
    t.start()
    t0 = time.monotonic()
    with pytest.raises(BoardError, match="ended before it answered 'info'.*boom"):
        t.request("info")
    assert time.monotonic() - t0 < 1.5
    t.close()


def test_a_window_on_another_input_is_not_counted_and_restores(rig):
    """D83a: the board's sha256 of its input image must be the laptop's."""
    b, state = rig["board"], rig["state"]
    b.load(rig["model"])
    assert b.time("yolox-nano-conv-256-c5", 5)["input_check"].startswith("sha256")
    fault(state, input_differs=True)
    with pytest.raises(BoardError) as e:
        b.time("yolox-nano-conv-256-c5", 5)
    b.close()
    assert e.value.stop == INPUT_DIFFERS and "put back" in str(e.value)


def test_the_boards_timing_script_makes_the_laptops_image(monkeypatch, capsys):
    """The six STAGES, run in turn by CPython with stand-ins for OpenMV's ml, image, gc and time: the sha256 it prints for its
    input buffer equals the laptop's synthetic_bytes, for RGB565 and grayscale inputs (D83a)."""
    import types

    for shape in ((1, 6, 10, 3), (1, 4, 5, 1)):
        class Img:
            def __init__(self, w, h, fmt):
                self.buf = bytearray(w * h * (1 if fmt == "G" else 2))

            def bytearray(self):
                return self.buf
        model = types.SimpleNamespace(input_shape=[shape], predict=lambda imgs: None)
        mods = {"ml": types.SimpleNamespace(Model=lambda path: model),
                "image": types.SimpleNamespace(Image=Img, GRAYSCALE="G", RGB565="R"),
                "gc": types.SimpleNamespace(collect=lambda: None, mem_free=lambda: 1000),
                "time": types.SimpleNamespace(ticks_us=lambda: 0, ticks_diff=lambda a, b: a - b, sleep_ms=lambda ms: None),
                "csi": types.SimpleNamespace(RGB565="R", QVGA="Q", CSI=lambda: types.SimpleNamespace(
                    reset=lambda: None, pixformat=lambda f: None, framesize=lambda f: None, snapshot=lambda: None))}
        for k, v in mods.items():
            monkeypatch.setitem(sys.modules, k, v)
        fill = {"path": "/rom/x.tflite", "n": 3, "seed": 0, "a": bench_agent.LCG_A, "c": bench_agent.LCG_C,
                "m": bench_agent.LCG_M}
        board, out = {}, {}                                # one namespace: stages 2-6 run with `resume`
        stages = bench_agent.STAGES[:1] + bench_agent.CSI_STAGES + bench_agent.STAGES[1:]     # with D83c's stages
        for k, (name, code) in enumerate(stages, 1):
            exec(compile(code % {**fill, "k": k}, f"stage {k} ({name})", "exec"), board)
            marker = bench_agent.board_json(capsys.readouterr().out)
            assert marker["stage"] == k, name                  # each stage prints its own marker
            out.update(marker)
        h, w, c = shape[1:]
        assert out["input_sha256"] == hashlib.sha256(bench_agent.synthetic_bytes(w, h, c)).hexdigest()
        assert out["input_bytes"] == w * h * (1 if c == 1 else 2) and out["us_total"] == 0


def test_a_restore_only_start_on_a_fresh_agent_copies_the_backup_itself(rig):
    """QE PR 123 ask 1: info() then restore() (the restore-only card), nothing loaded before."""
    b, state = rig["board"], rig["state"]
    bad = bytearray(rig["partition"])
    bad[50] ^= 0xFF
    (state / "romfs0.bin").write_bytes(bytes(bad))
    try:
        assert b.info()["board_type"] == "N6"
        assert b.restore()["restored"] is True
    finally:
        b.close()
    assert (state / "romfs0.bin").read_bytes() == rig["partition"] and only_alt3_written(state) and not ae3_asks(state)
    assert [r["state"] for r in riglog.read(rig["data"]) if r["what"].startswith("restore ROMFS0")] == ["done"]


def test_a_board_left_in_its_bootloader_is_a_normal_start_for_the_restore(rig):
    """QE PR 123 asks 2 and 3: the N6 in DFU with a changed area; info says so, restore puts the backup back and
    boots it, and the AE3's port is never asked (the N6's port was not known when the agent started)."""
    b, state = rig["board"], rig["state"]
    (state / "mode").write_text("dfu")
    bad = bytearray(rig["partition"])
    bad[50] ^= 0xFF
    (state / "romfs0.bin").write_bytes(bytes(bad))
    try:
        assert b.info()["state"] == "bootloader"
        b.restore()
    finally:
        b.close()
    assert (state / "romfs0.bin").read_bytes() == rig["partition"] and (state / "mode").read_text() == "app"
    assert not ae3_asks(state) and only_alt3_written(state)


@pytest.mark.parametrize("setup, why", [({"faults.json": json.dumps({"two_devices": 1})}, "2 N6 bootloaders"),
                                        ({"serial": "ANOTHER_N6"}, r"ending R_N6, not \[bench\] n6_dfu_serial")])
def test_an_unpinned_or_doubtful_bootloader_gets_nothing_written(rig, setup, why):
    """QE PR 123 ask 4: exactly one 37c5:9206 device, with the recorded serial, before any -D."""
    b, state = rig["board"], rig["state"]
    for name, text in setup.items():
        (state / name).write_text(text)
    with pytest.raises(BoardError, match=why) as e:
        b.load(rig["model"])
    b.close()
    assert e.value.stop == LOAD_FAILED and not any("-D" in c for c in calls(state) if c[0] == "dfu-util")
    assert (state / "romfs0.bin").read_bytes() == rig["partition"] and not b.restores


def test_the_card_ends_with_a_hard_reset_of_the_booted_n6_only(rig):
    """Lead 2, after PR 123: `mpremote reset` on the N6's own port, last; never asked of the AE3; refused in DFU."""
    b, state = rig["board"], rig["state"]
    b.load(rig["model"])
    b.restore()
    assert b.finish()["hard_reset"] is True
    last = calls(state)[-1]
    assert last[0] == "mpremote" and last[1] == "connect" and "Pyboard" in last[2] and last[3:] == ["reset"]
    (state / "mode").write_text("dfu")
    b.image_on_board = True                   # ours may be on it: never booted before a restore (QE PR 130 keeps this)
    with pytest.raises(BoardError, match="bootloader"):
        b.finish()
    b.close()
    assert not ae3_asks(state)


def test_a_refused_bootloader_check_says_ours_stays_in_it(rig):
    """QE PR 123 nit: the refusal says our N6 was sent to its bootloader and how it gets out."""
    b, state = rig["board"], rig["state"]
    (state / "faults.json").write_text(json.dumps({"two_devices": 1}))
    with pytest.raises(BoardError, match="stays in it: a restore-only card boots it"):
        b.load(rig["model"])
    b.close()


def test_a_slow_copy_to_the_pi_is_a_stop_rule_with_room_for_the_24_mib_backup(tmp_path):
    """QE PR 123 (after merge): scp had a flat 60 s and its timeout was not a BoardError."""
    import subprocess
    from app.bench.transport import SshTransport, copy_limit
    from app.bench.units import Unit
    assert copy_limit(25_165_824) > 300
    seen = {}

    def run(argv, **kw):
        if argv[:2] == ["ssh", "-G"]:
            return subprocess.CompletedProcess(argv, 0, "hostname benchpi.lan\n", "")
        seen["timeout"] = kw["timeout"]
        raise subprocess.TimeoutExpired(argv, kw["timeout"])
    f = tmp_path / "big.img"
    f.write_bytes(b"x" * 1_000_000)
    with pytest.raises(BoardError, match="within 70 s") as e:
        SshTransport(Unit("benchpi", "benchpi"), frozenset(), run=run).put(f, "big.img")
    assert e.value.stop == "no_answer" and seen["timeout"] == 70.0


def test_a_long_wait_for_the_bootloader_keeps_the_link_alive(rig):
    """QE PR 123 (after merge): the agent sends alive lines while it waits for the bootloader or the boot, so the
    laptop's silence limit does not end a wait the agent itself is still within."""
    b, state = rig["board"], rig["state"]
    fault(state, no_bootloader=True)                         # the bootloader never shows: the agent waits its BACK_S
    t = b.transport
    t.extra = tuple(x for x in t.extra) + ("--alive-s", "0.3")
    t.extra = tuple(("5" if prev == "--back-s" else x) for prev, x in zip(("",) + t.extra[:-1], t.extra))
    t.timeout_s = 3.5
    with pytest.raises(BoardError) as e:
        b.restore()
    b.close()
    assert "did not appear within 5 s" in str(e.value) and "no answer from the bench agent" not in str(e.value)


def test_a_refused_bootloader_is_said_as_it_is_with_the_udev_hint(rig):
    """QE 13's card 37a check: the bootloader appeared but dfu-util got LIBUSB_ERROR_ACCESS (no udev rule on the Pi).
    The stop says so at the first refusal, with the recovery, never "did not appear within 60 s", and writes nothing."""
    b, state = rig["board"], rig["state"]
    fault(state, dfu_access=True)
    with pytest.raises(BoardError) as e:
        b.load(rig["model"])
    b.close()
    words = str(e.value)
    assert e.value.stop == "no_answer" and "did not appear" not in words
    assert "is on the USB, but dfu-util was refused access to it" in words and "(LIBUSB_ERROR_ACCESS)" in words
    assert "a udev rule for 37c5:9206 that gives the agent's user access" in words
    assert "dfu-util wrote nothing in this step" in words and "pi/ae3_flash/99-openmv-dfu.rules" in words
    assert not any("-D" in c for c in calls(state))                       # nothing written


def test_dfu_utils_words_are_in_agent_log_and_the_images_are_stored_once(rig):
    """QE 10's card 5 check: agent.log kept dfu-util's output (it was 0 bytes); Lead call: the 24 MiB images are not
    copied into every run folder, but stored once by sha256, and the load names the path."""
    b = rig["board"]
    done = b.load(rig["model"])
    b.close()
    b2 = N6Board(b.unit, rig["data"], b.transport.__class__(rig["tmp"] / "agent", extra=b.transport.extra, timeout_s=30),
                 work_dir=rig["tmp"] / "run2", backup=b.backup_path, backup_sha256=b.backup_sha256, partition=P,
                 dfu_serial="FAKE0N6SERIAL")
    b2.load(rig["model"])
    b2.close()
    log = (rig["tmp"] / "agent" / "agent.log").read_text()
    assert "-a 3 -D" in log and "Download done." in log and "exit 0" in log
    stored = sorted((rig["data"] / "bench" / "n6_images").glob("*.img"))
    assert len(stored) == 2 and done["image_path"] in map(str, stored)            # backup + ours, once for both runs
    assert hashlib.sha256(Path(done["image_path"]).read_bytes()).hexdigest() == done["image_sha256"]
    assert not list(rig["tmp"].glob("run*/*.img"))


def test_an_n6_board_without_a_serial_sends_and_writes_nothing(rig):
    b, state = rig["board"], rig["state"]
    b.dfu_serial = ""
    for step in (lambda: b.load(rig["model"]), b.restore):
        with pytest.raises(BoardError, match="n6_dfu_serial"):
            step()
    b.close()
    assert not any(c[0] == "dfu-util" for c in calls(state)) and not (rig["tmp"] / "agent" / "models" / "n6_romfs0_ours.img").exists()


@pytest.mark.parametrize("value, ok", [("ABCDEF0123456789", True), ("not hex!", False), (12345, False)])
def test_the_serial_is_read_from_bench_config(value, ok):
    bench = parse({"field_units": [], "n6_dfu_serial": value, "units": {"b": {"ssh_host": "b", "cameras": ["n6"]}}})
    assert bench.n6_dfu_serial == (value if ok else "") and ("b" in bench.units)
    assert ok or any("n6_dfu_serial" in p for p in bench.problems)



def test_no_board_serial_reaches_agent_log_or_an_answer(rig):
    """QE PR 126 nit 1: ours reads <n6_dfu_serial>, another board's only by its last 4 digits."""
    b, state = rig["board"], rig["state"]
    b.load(rig["model"])
    (state / "mode").write_text("dfu")
    assert "dfu_serial" not in b.info()
    b.close()
    (state / "serial").write_text("ANOTHER_N6")
    with pytest.raises(BoardError) as e:
        b.load(rig["model"])
    b.close()
    log = (rig["tmp"] / "agent" / "agent.log").read_text()
    assert "<n6_dfu_serial>" in log and "-a 3 -D" in log
    assert "FAKE0N6SERIAL" not in log and "ANOTHER_N6" not in log and "ANOTHER_N6" not in str(e.value)


def test_a_board_that_resets_mid_stage_is_board_reset_and_names_the_last_stage(rig):
    """Card 6: the board dropped into its bootloader within 2 s of the timing, with no traceback."""
    b, state = rig["board"], rig["state"]
    b.load(rig["model"])
    fault(state, reset_at_stage=4)
    with pytest.raises(BoardError) as e:
        b.time("yolox-nano-conv-256-c5", 5)
    b.close()
    assert e.value.stop == "board_reset" and "the last stage that answered: stage 3 (input_shape)" in str(e.value)
    assert "put back from the backup" in str(e.value) and e.value.detail["stage_failed"] == 4
    assert (state / "romfs0.bin").read_bytes() == rig["partition"] and not ae3_asks(state)
    execs = [c for c in calls(state) if c[0] == "mpremote" and "'stage': " in c[-1]]
    assert [("resume" in c) for c in execs] == [False, True, True, True]           # stage 1 fresh, then resume


def test_a_vendor_model_in_rom_is_timed_with_no_write(rig):
    """Lead call, lead 2 (after card 6): the known-good control: a model already in /rom, nothing written."""
    b, state = rig["board"], rig["state"]
    assert b.use_rom(["vendor_det.tflite"])["route"] == "already in /rom (no write)"
    t = b.time("vendor_det.tflite", 5)
    assert t["n"] == 5 and t["stages"][-1] == "N windows" and t["input_check"].startswith("sha256")
    with pytest.raises(BoardError, match="not in the N6's /rom"):
        b.use_rom(["ours_not_there.tflite"])
    b.close()
    assert not any(c[0] == "dfu-util" and ("-D" in c or "-U" in c) for c in calls(state))      # only `-l` listings
    assert [r["what"] for r in riglog.read(rig["data"])] == ["copy the bench agent"]            # the agent itself only
    assert (state / "romfs0.bin").read_bytes() == rig["partition"]


def test_a_long_tool_output_keeps_its_head_and_its_tail():
    """QE 10, card 6: only the tail was kept, and the board's first lines were lost."""
    text = "BOARD: first line\n" + "x" * 10_000 + "\nmpremote: lost the port"
    kept = bench_agent.head_tail(text, 3000)
    assert kept.startswith("BOARD: first line") and kept.endswith("lost the port") and "characters cut" in kept
    assert bench_agent.head_tail("short", 3000) == "short"


def test_a_window_sends_nothing_between_its_stages(rig):
    """QE PR 130: find() before every stage soft-reset the board (no `resume`), so stage 2 lost stage 1's imports.
    The fake N6 now loses state the same way; a whole window passes, and the stages are back to back."""
    b, state = rig["board"], rig["state"]
    b.use_rom(["vendor_det.tflite"])
    assert b.time("vendor_det.tflite", 5)["n"] == 5
    b.close()
    mp = [c for c in calls(state) if c[0] == "mpremote"]
    first = next(i for i, c in enumerate(mp) if "'stage': 1" in c[-1])
    window = mp[first:first + 6]
    assert [("'stage': %d" % k) in c[-1] for k, c in zip(range(1, 7), window)] == [True] * 6
    assert [("resume" in c) for c in window] == [False] + [True] * 5


def test_the_fake_n6_loses_the_stages_state_on_an_exec_without_resume(rig):
    """The rule the fake models: put a non-resume call back between two stages and stage 2 answers a NameError."""
    import subprocess as sp
    state, port = rig["state"], str(next((rig["tmp"] / "by-id").glob("*Pyboard*")))
    fake = [sys.executable, str(FAKE), str(state), "mpremote", "connect", port]
    one, two = (code % {"path": "/rom/vendor_det.tflite", "n": 1, "seed": 0, "a": 1, "c": 1, "m": 1, "k": k}
                for k, (_, code) in enumerate(bench_agent.STAGES[:2], 1))
    assert sp.run(fake + ["exec", one], capture_output=True, text=True).returncode == 0
    assert sp.run(fake + ["exec", "import omv; print('NB:' + omv.board_type())"], capture_output=True).returncode == 0
    r = sp.run(fake + ["resume", "exec", two], capture_output=True, text=True)
    assert r.returncode == 1 and "NameError: name 'ml'" in r.stdout


def test_a_no_write_card_whose_board_reset_is_booted_at_the_end(rig):
    """QE PR 130: a /rom card's board left in its bootloader is booted by the end step (alt 2 read with -R, no write),
    then hard-reset; with nothing of ours on it no restore is needed."""
    b, state = rig["board"], rig["state"]
    b.use_rom(["vendor_det.tflite"])
    fault(state, reset_at_stage=3)
    with pytest.raises(BoardError) as e:
        b.time("vendor_det.tflite", 5)
    assert e.value.stop == "board_reset" and (state / "mode").read_text() == "dfu"
    assert b.finish()["hard_reset"] is True
    b.close()
    assert (state / "mode").read_text() == "app" and not any("-D" in c for c in calls(state) if c[0] == "dfu-util")
    assert any(c[0] == "dfu-util" and "-R" in c and c[c.index("-a") + 1] == "2" for c in calls(state))


def test_a_board_that_comes_back_by_itself_is_hard_reset_not_called_a_hang(rig):
    """QE 11, card 8: the port dropped, the bootloader showed 0.5 s later and the board came back as its port 2.7 s
    after the drop on its own; the end step looked too early and said no_answer. It now waits SETTLE_S first."""
    b, state = rig["board"], rig["state"]
    t = b.transport
    t.extra = tuple(("3" if prev == "--settle-s" else x) for prev, x in zip(("",) + t.extra[:-1], t.extra))
    b.use_rom(["vendor_det.tflite"])
    fault(state, reset_at_stage=2, self_recovers=[0.3, 1.5])
    with pytest.raises(BoardError) as e:
        b.time("vendor_det.tflite", 5)
    assert e.value.stop == "board_reset" and "its port dropped" in str(e.value)
    assert b.finish()["hard_reset"] is True
    b.close()
    assert (state / "mode").read_text() == "app"
    assert not any(c[0] == "dfu-util" and "-R" in c for c in calls(state))      # it came back by itself: no boot


def test_csi_first_takes_one_snapshot_between_the_imports_and_ml_model(rig):
    """Lead call D83c: the earlier deploy_probe.py's camera lines as their own stage; the input stays seeded."""
    b, state = rig["board"], rig["state"]
    b.csi_first = True
    b.use_rom(["vendor_det.tflite"])
    t = b.time("vendor_det.tflite", 5)
    b.close()
    assert t["stages"] == ["import", "csi start", "csi snapshot", "ml.Model", "input_shape", "seeded image",
                           "one predict", "N windows"]
    assert (state / "kinds").read_text().split() == ["import", "csi", "snap", "model", "shape", "image", "predict", "windows"]
    assert t["input_check"].startswith("sha256")                        # D83a: still the laptop's seeded image


def test_a_reset_in_the_csi_stage_names_it(rig):
    b, state = rig["board"], rig["state"]
    b.csi_first = True
    b.use_rom(["vendor_det.tflite"])
    fault(state, csi_resets=True)
    with pytest.raises(BoardError) as e:
        b.time("vendor_det.tflite", 5)
    b.close()
    assert e.value.stop == "board_reset"
    assert "stage 2 (csi start) did not answer; the last stage that answered: stage 1 (import)" in str(e.value)


def test_a_whole_given_image_is_written_timed_and_the_backup_put_back(rig):
    """D82f (Lead call, lead 2): OpenMV's stock romfs0.img written whole (alt 3, read back, booted, /rom equal to the
    image's own listing), its vendor model timed, then the backup's partition restored."""
    b, state = rig["board"], rig["state"]
    stock = [romfs.Entry("fomo_face_detection.tflite", bytes(range(200)) * 5, 32), romfs.Entry("fomo.txt", b"face\n", 4)]
    img = rig["tmp"] / "romfs0.img"
    img.write_bytes(romfs.encode(stock))
    sha = hashlib.sha256(img.read_bytes()).hexdigest()
    done = b.load_image(img, sha, ["fomo_face_detection.tflite"])
    try:
        assert romfs.decode((state / "romfs0.bin").read_bytes())[0] == stock and done["route"] == "ROMFS0, DFU alt 3"
        assert done["rom"] == {"fomo_face_detection.tflite": 1000, "fomo.txt": 5}
        assert b.time("fomo_face_detection.tflite", 5)["n"] == 5
        b.restore()
        assert (state / "romfs0.bin").read_bytes() == rig["partition"]
    finally:
        b.close()
    assert only_alt3_written(state)
    assert [r["what"] for r in riglog.read(rig["data"]) if r["what"] != "copy the bench agent"] == [
        "restore ROMFS0 from the backup (DFU alt 3)", "write the ROMFS0 image romfs0.img"]          # newest first


@pytest.mark.parametrize("change, why", [("sha", "no longer has the card's sha256"), ("name", "is not in the image"),
                                         ("junk", "not a ROMFS image"), ("big", "more than the model area")])
def test_a_given_image_that_fails_a_check_sends_nothing(rig, change, why):
    b, state = rig["board"], rig["state"]
    img = rig["tmp"] / "romfs0.img"
    img.write_bytes(b"\x00" * (P + 1) if change == "big" else b"junk" * 50 if change == "junk"
                    else romfs.encode([romfs.Entry("a.tflite", b"a" * 64, 32)]))
    sha = "0" * 64 if change == "sha" else hashlib.sha256(img.read_bytes()).hexdigest()
    with pytest.raises(BoardError, match=why):
        b.load_image(img, sha, ["fomo_face_detection.tflite" if change == "name" else "a.tflite"])
    b.close()
    assert calls(state) == [] and riglog.read(rig["data"]) == []



# --- QE 11's card 10 run check (job faults) and D82g (the restore target is the stock image) ---
STOCK_ENTRIES = [romfs.Entry("fomo_face_detection.tflite", bytes(range(200)) * 5, 32), romfs.Entry("README.txt", b"stock\n", 4)]


def stock_board(rig, stock_bytes=None, sha=None):
    from app.bench.n6_board import STOCK
    raw = romfs.encode(STOCK_ENTRIES) if stock_bytes is None else stock_bytes
    path = rig["data"] / STOCK
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    b = rig["board"]
    return N6Board(b.unit, rig["data"], LocalTransport(rig["tmp"] / "agent", extra=rig["extra"], timeout_s=30),
                   work_dir=rig["tmp"] / "run", backup=rig["backup"], backup_sha256=b.backup_sha256, partition=P,
                   dfu_serial="FAKE0N6SERIAL", restore_to="stock",
                   stock_sha256=sha or hashlib.sha256(raw).hexdigest()), raw


def test_d82g_the_end_restore_writes_the_stock_image_and_logs_the_october_way_back(rig):
    b, raw = stock_board(rig)
    state = rig["state"]
    b.load(rig["model"])
    done = b.restore()
    b.close()
    assert done["target"] == "the stock v5.0.1 image" and done["rom"] == {"fomo_face_detection.tflite": 1000,
                                                                          "README.txt": 6}
    assert (state / "romfs0.bin").read_bytes()[:len(raw)] == raw and only_alt3_written(state)
    row = riglog.read(rig["data"])[0]                     # newest first
    assert row["what"] == "restore ROMFS0 from the stock v5.0.1 image (DFU alt 3)" and "October state" in row["undo"]
    restore = [c for c in calls(state) if c[0] == "dfu-util" and "-D" in c][-1]
    assert restore[-1].endswith("n6_romfs0_stock.img")


def test_on_stock_a_load_builds_on_the_stock_entries_and_ends_restored_to_stock(rig):
    """Lead call (lead 2, after P2): on stock, our image is the stock image's entries, byte for byte and in order, then
    ours; /rom lists exactly those; the card's restore puts the stock image back."""
    b, raw = stock_board(rig)
    state = rig["state"]
    done = b.load(rig["model"])
    written = (state / "romfs0.bin").read_bytes()
    entries, _ = romfs.decode(written)
    assert [e.name for e in entries] == ["fomo_face_detection.tflite", "README.txt", "yolox-nano-conv-256-c5.tflite"]
    assert entries[:2] == STOCK_ENTRIES and entries[2].data == rig["model"].path.read_bytes()
    assert set(done["rom"]) == {"fomo_face_detection.tflite", "README.txt", "yolox-nano-conv-256-c5.tflite"}
    t = b.time(rig["model"].name, 20)
    assert t["ms_mean"] > 0
    b.restore()
    b.close()
    assert (state / "romfs0.bin").read_bytes()[:len(raw)] == raw and only_alt3_written(state)


def test_a_backup_card_still_builds_on_the_backups_entries(rig):
    b = rig["board"]
    assert b.restore_to == "backup"
    b.load(rig["model"])
    entries, _ = romfs.decode((rig["state"] / "romfs0.bin").read_bytes())
    backup_entries, _ = romfs.decode(rig["backup"].read_bytes())
    assert entries[:-1] == backup_entries and entries[-1].name == "yolox-nano-conv-256-c5.tflite"
    b.restore()
    b.close()


def test_on_stock_a_name_the_stock_image_has_is_refused(rig):
    b, _ = stock_board(rig)
    from app.bench.board import Model
    clash = rig["tmp"] / "fomo.tflite"
    clash.write_bytes(b"x" * 64)
    with pytest.raises(BoardError) as e:
        b.load(Model("fomo_face_detection", clash))
    b.close()
    assert e.value.stop == LOAD_FAILED and "on the stock v5.0.1 image" in str(e.value) and not calls(rig["state"])


def test_d82g_a_missing_or_changed_stock_image_sends_nothing(rig):
    b, raw = stock_board(rig, sha="0" * 64)
    with pytest.raises(BoardError) as e:
        b.load(rig["model"])
    assert e.value.stop == LOAD_FAILED and "stock ROMFS0 image is not at" in str(e.value)
    with pytest.raises(BoardError) as e:
        b.restore()
    b.close()
    assert e.value.stop == RESTORE_FAILED and not calls(rig["state"])


def test_open_board_gives_a_real_n6_the_stock_restore_target(tmp_path):
    bench = parse({"field_units": ["field-pi"], "n6_dfu_serial": "ABCDEF0123456789",
                   "units": {"benchpi": {"ssh_host": "benchpi", "cameras": ["n6"]}}})
    board = open_board(bench.unit("benchpi"), "n6", tmp_path, bench=bench)
    assert board.restore_to == "stock" and board.stock_path == tmp_path / "bench" / "firmware" / "v5.0.1" / "romfs0.img"


def test_a_stage_that_printed_its_marker_and_then_hung_says_so(rig):
    b, state = rig["board"], rig["state"]
    b.load(rig["model"])
    fault(state, hang_after_marker=2)
    with pytest.raises(BoardError) as e:
        b.time("yolox-nano-conv-256-c5", 10)
    b.close()
    d = e.value.detail
    assert e.value.stop == "no_answer" and d["printed"] is True and d["stage_failed"] == 2 and d["last_stage"] == 1
    assert "stage 2 (ml.Model) printed its marker" in str(e.value) and "mem_after_load" in str(e.value)
    assert "put back from the backup" in str(e.value)


def test_no_by_id_port_name_in_answers_errors_or_agent_log(rig):
    b, state = rig["board"], rig["state"]
    info = b.info()
    assert info["port"] == "<N6 port>"
    b.close()
    log = (rig["tmp"] / "run" / "agent.log")
    text = log.read_text() if log.exists() else ""
    assert "Pyboard_Virtual" not in text and "OpenMV_OpenMV_Camera" not in text
    assert bench_agent.mask_ports("on /dev/serial/by-id/usb-OpenMV_OpenMV_Camera_X1-if00 and usb-Foo_Bar_9-if01") == \
        "on /dev/serial/by-id/<AE3 port> and <by-id port>"


def test_restore_failed_without_a_raw_repl_says_replug():
    from app.bench import worker
    words = worker.hint(RESTORE_FAILED, {"board": "n6", "error": "mpremote: could not enter raw repl"})
    assert "replug" in words and "restore-only card" in words
    assert "raw REPL" not in worker.hint(RESTORE_FAILED, {"board": "n6", "error": "read back differs"})


def test_qe_pr_148_a_restore_only_card_can_put_the_october_backup_back_full_length(rig, tmp_path):
    """SPEC hard constraint 9 ("restores the rig to the backup"): the backup stays a tested route after D82g."""
    from app.bench import card
    from app.bench.worker import board_settings
    bench = parse({"field_units": ["field-pi"], "n6_dfu_serial": "ABCDEF0123456789",
                   "units": {"benchpi": {"ssh_host": "benchpi", "cameras": ["n6"]}}})
    form = {"question": "q", "unit": "benchpi", "board": "n6", "restore_only": "on", "restore_to": "backup",
            "windows": "3", "n": "1", "cost_minutes": "5", "pass_bar": "p", "written_by": "lead",
            "stop_rules": "a rule\n" + card.RESTORE_RULE}
    c = card.build(tmp_path, bench, form)
    assert c["restore_to"] == "backup" and "the rig backup (the October state)" in c["frames"]
    settings = board_settings(c, bench.unit("benchpi"))
    assert settings == {"restore_to": "backup"}
    board = open_board(bench.unit("benchpi"), "n6", tmp_path, bench=bench, **settings)
    assert board.restore_to == "backup"
    assert card.build(tmp_path, bench, {**form, "restore_to": ""})["restore_to"] == "stock"           # D82g's default
    with pytest.raises(card.CardError, match="only a restore-only card can name the backup"):
        card.build(tmp_path, bench, {**form, "restore_only": "", "models": "x"})
    with pytest.raises(card.CardError, match="stock or backup"):
        card.build(tmp_path, bench, {**form, "restore_to": "october"})
    # the backup target writes the backup's whole partition (P bytes) and reads it back identical
    b, state = rig["board"], rig["state"]
    assert b.restore_to == "backup"
    other = romfs.encode(STOCK_ENTRIES)                                  # something else in ROMFS0 before
    (state / "romfs0.bin").write_bytes(other + b"\xff" * (P - len(other)))
    done = b.restore()
    b.close()
    written = [c for c in calls(state) if c[0] == "dfu-util" and "-D" in c][-1][-1]
    assert Path(written).name == "n6_romfs0_backup.img" and os.path.getsize(written) == P
    assert (state / "romfs0.bin").read_bytes() == rig["partition"] and done["target"] == "the backup"
    assert done["readback_sha256"] == hashlib.sha256(rig["partition"]).hexdigest()
    assert [r["state"] for r in riglog.read(rig["data"]) if r["what"] == "restore ROMFS0 from the backup (DFU alt 3)"] == ["done"]


def test_d83e_one_exec_on_the_n6_too(rig):
    """Card 14 (lead 2): the N6 hung after ml.Model as the AE3 did; the one-exec probe must run on the N6."""
    b, state = rig["board"], rig["state"]
    one = N6Board(b.unit, rig["data"], b.transport, work_dir=rig["tmp"] / "run", backup=rig["backup"],
                  backup_sha256=b.backup_sha256, partition=P, dfu_serial="FAKE0N6SERIAL", one_exec=True)
    one.load(rig["model"])
    before = len(calls(state))
    t = one.time("yolox-nano-conv-256-c5", 20)
    timing = [c for c in calls(state)[before:] if c[0] == "mpremote" and "'stage': " in c[-1]]
    assert len(timing) == 1 and "resume" not in timing[0] and t["one_exec"] is True
    assert t["ms_mean"] == pytest.approx(10.6) and t["input_check"].startswith("sha256")
    fault(state, reset_at_stage=2)
    with pytest.raises(BoardError) as e:
        one.time("yolox-nano-conv-256-c5", 20)
    one.close()
    assert e.value.detail["one_exec"] is True and e.value.detail["stage_failed"] == 2
    assert "one exec: stage 2 (ml.Model) did not answer" in str(e.value) and "put back from the backup" in str(e.value)


def test_several_models_in_our_image_together_or_one_after_the_other(rig):
    """S7 bite 6b: both of our /rom models loaded together in one exec; a MemoryError is `no_room` and leaves our image
    on the board (an answer, not a fault: the card goes on one after the other); a bad input still stops (D83a)."""
    from app.bench.board import NO_ROOM
    b, state = rig["board"], rig["state"]
    seg = rig["model"].path.with_name("model_seg.tflite")
    seg.write_bytes(b"NBIN" + bytes(2000))
    names = ["yolox-nano-conv-256-c5", "plainseg-s-256-c6"]
    try:
        b.load_several([rig["model"], Model(names[1], seg)])
        t = b.together(names, 300)
        assert {k: round(v["ms_mean"], 3) for k, v in t["models"].items()} == {names[0]: 10.0, names[1]: 20.0}
        assert t["peak_bytes"] == 2500 and all("input_check" in v for v in t["models"].values())
        image = (state / "romfs0.bin").read_bytes()
        fault(state, model_heap=13_000_000)
        with pytest.raises(BoardError) as e:
            b.together(names, 300)
        assert e.value.stop == NO_ROOM and (state / "romfs0.bin").read_bytes() == image    # nothing put back
        q = b.sequence(names, 300)
        assert [s["model"] for s in q["steps"]] == names and q["peak_bytes"] == 13_000_000
        fault(state, input_differs=1)
        with pytest.raises(BoardError) as e:
            b.together(names, 300)
        assert e.value.stop == INPUT_DIFFERS
    finally:
        b.close()
