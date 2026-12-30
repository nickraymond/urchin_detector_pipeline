"""D230: nothing is written to an N6 that is not positively the stock OpenMV firmware we know. The "BM camera" firmware
keeps its update loader, its firmware backup and its models where our image goes. Fake board only (tests/fake_n6.py)."""

import json
import os
import pty
import subprocess
import sys
import threading
import time

import pytest

from app.bench.agent import bench_agent as ag
from app.bench.board import LOAD_FAILED, NO_ANSWER, NOT_STOCK, RESTORE_FAILED, BoardError
from tests.test_bench_n6 import calls, fault, rig  # noqa: F401  (rig is a fixture)

PORT = "by-id/usb-MicroPython_Pyboard_Virtual_Comm_Port_N6-if00"
BM = "This OpenMV N6 runs the BM camera firmware, so nothing was written to it."
UNKNOWN = "This OpenMV N6 does not run the stock OpenMV v5.0.1 firmware, so nothing was written to it."
SILENT = "This OpenMV N6 did not say which firmware it runs, so nothing was written to it."
TWO = "More than one OpenMV N6 is connected, so nothing was written. Unplug all but one."
BUSY = "Another program is using this OpenMV N6, so it was left alone."


def untouched(r):
    """No write of any kind, and the board was never sent to its bootloader."""
    dfu = [c for c in calls(r["state"]) if c[0] == "dfu-util" and "-D" in c]
    sent = [c for c in calls(r["state"]) if c[0] == "mpremote" and "machine.bootloader()" in c[-1]]
    return not dfu and not sent and (r["state"] / "romfs0.bin").read_bytes() == r["partition"]


def asked(r):
    return [c for c in calls(r["state"]) if c[0] == "mpremote"]


WRITES = {"load": lambda r: r["board"].load(r["model"]), "restore": lambda r: r["board"].restore()}
FIRMWARE = [({"bm": "yes"}, BM), ({"bmcam": True}, BM), ({"bm": "no module named 'csi'"}, SILENT),
            ({"whose_fails": True}, SILENT), ({"whose": {"openmv": "5.0.0"}}, UNKNOWN),
            ({"whose": {"openmv": None}}, UNKNOWN), ({"whose": {"board_type": "H7"}}, UNKNOWN),
            ({"whose": {"build": "v1.28.0-64 on 2026-10-02"}}, UNKNOWN),       # a custom build from the v5.0.1 tag
            ({"whose": {"firmware": "3.4.0; OpenMV v5.0.1-dirty; MicroPython v1.28.0-64"}}, UNKNOWN)]


@pytest.mark.parametrize("how", WRITES)
@pytest.mark.parametrize("faults, why", FIRMWARE)
def test_every_write_is_refused_unless_it_is_the_stock_build(rig, how, faults, why):  # noqa: F811
    fault(rig["state"], **faults)
    with pytest.raises(BoardError) as e:
        WRITES[how](rig)
    rig["board"].close()
    assert e.value.stop == NOT_STOCK and str(e.value) == why and untouched(rig) and not rig["board"].image_on_board
    assert asked(rig)[-1][-1] == "reset"                            # its own program, stopped by the question, runs again


@pytest.mark.parametrize("how", [*WRITES, "info"])
@pytest.mark.parametrize("mode", ["app", "dfu"])
def test_with_two_n6_nothing_is_asked_booted_or_written(rig, how, mode):  # noqa: F811
    """QC of PR 366: the pinned one waits in its bootloader with their firmware, a stock one runs and would answer."""
    (rig["tmp"] / "by-id" / "usb-MicroPython_Pyboard_Virtual_Comm_Port_SECOND-if00").touch()
    (rig["state"] / "mode").write_text(mode)
    with pytest.raises(BoardError) as e:
        rig["board"].info() if how == "info" else WRITES[how](rig)
    rig["board"].close()
    assert e.value.stop == NOT_STOCK and str(e.value) == TWO and untouched(rig) and not asked(rig)
    assert all("-l" in c for c in calls(rig["state"]))              # its bootloader was only listed


def n6_that(monkeypatch, tmp_path, dfu, ports):
    """The agent's N6 with a stock answer; `dfu` and `ports` say what is on the USB at each look (the last one stays)."""
    n6 = ag.N6(str(tmp_path), "mpremote", "dfu-util", "", lambda done: None)
    n6.serial, n6.port, n6.whose = "X", "A", {**ag.STOCK_N6, "firmware": "3.4.0; " + ag.STOCK_N6_VERSION}
    take = lambda seq: seq.pop(0) if len(seq) > 1 else seq[0]                                    # noqa: E731
    monkeypatch.setattr(ag, "BACK_S", 0.3)
    monkeypatch.setattr(n6, "waiting", lambda last: time.sleep(0.05) or last)
    monkeypatch.setattr(n6, "in_dfu", lambda: take(dfu))
    monkeypatch.setattr(n6, "ports", lambda: take(ports))
    monkeypatch.setattr(n6, "find", lambda: "A")
    monkeypatch.setattr(n6, "run", lambda *a, **k: (0, ""))
    return n6


def test_only_the_board_that_answered_and_then_left_its_port_is_written_to(monkeypatch, tmp_path):
    n6 = n6_that(monkeypatch, tmp_path, [False, False, True], [["A"], ["A"], []])
    n6.only_stock()
    assert not n6.may_write                                         # the answer alone is not enough
    n6.enter_dfu()
    assert n6.may_write
    n6 = n6_that(monkeypatch, tmp_path, [False, False, True], [["A"]])      # a bootloader shows, but the one we asked still runs
    n6.only_stock()
    with pytest.raises(ag.Stop) as e:
        n6.enter_dfu()
    assert str(e.value) == TWO and not n6.may_write
    n6 = n6_that(monkeypatch, tmp_path, [True], [[]])                       # a bootloader we did not send it to
    with pytest.raises(ag.Stop):
        n6.enter_dfu()
    assert not n6.may_write
    n6 = n6_that(monkeypatch, tmp_path, [True], [[]])                       # it does not leave its bootloader
    with pytest.raises(ag.Stop):
        n6.only_stock()
    assert not n6.may_write


@pytest.mark.parametrize("how", WRITES)
def test_a_board_in_its_bootloader_is_booted_and_asked_first(rig, how):  # noqa: F811
    (rig["state"] / "mode").write_text("dfu")
    fault(rig["state"], bm="yes")
    with pytest.raises(BoardError) as e:
        WRITES[how](rig)
    rig["board"].close()
    assert e.value.stop == NOT_STOCK and str(e.value) == BM and untouched(rig)


@pytest.mark.parametrize("how", WRITES)
def test_a_board_that_gives_no_answer_gets_nothing_written(rig, how):  # noqa: F811
    (rig["state"] / "mode").write_text("dfu")
    fault(rig["state"], dead_unless_backup=True)
    (rig["state"] / "backup.bin").write_bytes(b"another")          # leaves its bootloader into silence
    with pytest.raises(BoardError) as e:
        WRITES[how](rig)
    rig["board"].close()
    assert e.value.stop == (NO_ANSWER if how == "load" else RESTORE_FAILED) and untouched(rig)


@pytest.mark.parametrize("line", ["[n6] boot 12\n", "tail of a line\n  n6: recording\n"])
def test_a_line_of_theirs_on_the_port_is_enough_and_their_program_is_not_stopped(rig, line):  # noqa: F811
    (rig["tmp"] / PORT).write_text(line)
    for step in (rig["board"].info, lambda: rig["board"].load(rig["model"]), rig["board"].restore):
        with pytest.raises(BoardError) as e:
            step()
        assert e.value.stop == NOT_STOCK and str(e.value) == BM
    rig["board"].close()
    assert untouched(rig) and not asked(rig)


def test_their_board_is_reset_after_the_question_so_its_program_runs_again(rig):  # noqa: F811
    fault(rig["state"], bm="yes")
    with pytest.raises(BoardError, match="BM camera firmware"):
        rig["board"].info()
    assert asked(rig)[-1][-1] == "reset"
    n = len(asked(rig))
    with pytest.raises(BoardError, match="BM camera firmware"):
        rig["board"].load(rig["model"])
    rig["board"].close()
    assert len(asked(rig)) == n and not rig["board"].reached       # not touched again; the card's end has nothing to do


def test_a_port_another_program_holds_is_left_alone(rig):  # noqa: F811
    if not os.path.isdir("/proc/self/fd"):
        pytest.skip("the Pi's way of seeing it (/proc); macOS has none")
    port = rig["tmp"] / PORT
    held = subprocess.Popen([sys.executable, "-c", "import sys; f = open(sys.argv[1]); print(1, flush=True); sys.stdin.read()",
                             str(port)], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        held.stdout.readline()
        with pytest.raises(BoardError) as e:
            rig["board"].load(rig["model"])
    finally:
        held.communicate()
        rig["board"].close()
    assert e.value.stop == NO_ANSWER and str(e.value) == BUSY and untouched(rig) and not asked(rig)


def test_the_stock_board_says_nothing_of_it_and_another_version_is_said_before_install(rig):  # noqa: F811
    assert "write_refused" not in rig["board"].info()
    rig["board"].close()
    rig["board"].hello = None
    fault(rig["state"], whose={"openmv": "5.0.0"})
    assert rig["board"].info()["write_refused"] == UNKNOWN and asked(rig)[-1][-1] == "reset"
    rig["board"].close()


def test_the_one_writing_step_refuses_by_itself(tmp_path):
    n6 = ag.N6(str(tmp_path), "/nonexistent/mpremote", "/nonexistent/dfu-util", "", lambda done: None)
    n6.serial = "X"
    with pytest.raises(ag.Stop) as e:
        n6.write("image")
    assert e.value.stop == NOT_STOCK
    with pytest.raises(ag.Stop) as e:
        ag.AE3(str(tmp_path), "/nonexistent/mpremote", "/nonexistent/dfu-util", "", lambda done: None).write("image", alt=0)
    assert e.value.stop == LOAD_FAILED


def test_listening_hears_a_terminal_and_sends_nothing_back():
    board, port = pty.openpty()
    try:
        threading.Timer(0.2, os.write, (board, b"n6: 3 found\r\n")).start()
        t0 = time.monotonic()
        assert ag.BM_LINE.search(ag.heard(os.ttyname(port), 5)) and time.monotonic() - t0 < 3
        os.set_blocking(board, False)
        with pytest.raises(BlockingIOError):
            os.read(board, 100)                                     # no echo of its own words
    finally:
        os.close(board)
        os.close(port)


def test_the_question_works_in_python(capsys, monkeypatch):
    import types
    monkeypatch.setitem(sys.modules, "omv", types.SimpleNamespace(board_type=lambda: "N6", version_string=lambda: "5.0.1"))
    exec(ag.WHOSE_SCRIPT, {})
    assert json.loads(capsys.readouterr().out[3:])["bm"].lower() == ag.NO_BM[0]
    monkeypatch.setitem(sys.modules, "bm", types.ModuleType("bm"))
    exec(ag.WHOSE_SCRIPT, {})
    assert json.loads(capsys.readouterr().out[3:])["bm"] == "yes"
