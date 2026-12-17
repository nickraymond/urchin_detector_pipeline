"""S7 bite 5a: the AE3's /flash route (D82: heap check, copy, size and sha256 on the board, timing, our file removed)
against a fake AE3 (tests/fake_ae3.py: fake mpremote and dfu-util over a folder standing for /flash), with the real
agent as a child process. Nothing here touches a board, ssh or the real mpremote / dfu-util."""

import json
import stat
import sys
from pathlib import Path

import pytest

from app.bench import riglog
from app.bench.ae3_board import AE3Board, flash_name
from app.bench.board import BOARD_RESET, LOAD_FAILED, READBACK, RESTORE_FAILED, BoardError, Model
from app.bench.transport import LocalTransport
from app.bench.units import parse

FAKE = Path(__file__).with_name("fake_ae3.py")
NAME = "yolox-nano-conv-256-c5"
OURS = "nb_yolox-nano-conv-256-c5.tflite"


def tool(tmp, state, name):
    p = tmp / name
    p.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{FAKE}" "{state}" {name} "$@"\n')
    p.chmod(p.stat().st_mode | stat.S_IEXEC)
    return str(p)


@pytest.fixture
def rig(tmp_path):
    """A fake AE3 in app mode with its /flash (one file of Nick's on it), an N6 port beside it, and a model file."""
    state, ports = tmp_path / "ae3", tmp_path / "by-id"
    (state / "flash").mkdir(parents=True)
    ports.mkdir()
    (ports / "usb-OpenMV_OpenMV_Camera_AE3-if00").touch()
    (ports / "usb-MicroPython_Pyboard_Virtual_Comm_Port_N6-if00").touch()
    (state / "flash" / "main.py").write_text("print('his')\n")
    data = tmp_path / "data"
    model_file = data / "fit" / NAME / "ae3" / "model_vela.tflite"
    model_file.parent.mkdir(parents=True)
    model_file.write_bytes(b"TFL3" + bytes(range(256)) * 12)
    extra = ("--mpremote", tool(tmp_path, state, "mpremote"), "--dfu-util", tool(tmp_path, state, "dfu-util"),
             "--ports", str(ports / "*"), "--back-s", "2", "--settle-s", "1")
    board = AE3Board(parse({}).unit("fake"), data, LocalTransport(tmp_path / "agent", extra=extra, timeout_s=30))
    return {"board": board, "state": state, "data": data, "model": Model(NAME, model_file)}


def calls(state):
    p = state / "calls.log"
    return [json.loads(line) for line in p.read_text().splitlines()] if p.exists() else []


def fault(state, **f):
    (state / "faults.json").write_text(json.dumps(f))


def flash(state):
    return sorted(p.name for p in (state / "flash").iterdir())


def untouched_otherwise(state):
    """Only our nb_ file was ever copied or removed; the N6 was only asked who it is; nothing was written over DFU."""
    mp = [c for c in calls(state) if c[0] == "mpremote"]
    touched = [c[-1] for c in mp if c[3:4] in (["cp"], ["rm"])]
    n6 = [c for c in mp if "Pyboard" in c[2]]
    return (all(t == ":/flash/" + OURS for t in touched) and all("board_type" in c[-1] for c in n6)
            and not (state / "dfu_written").exists() and (state / "flash" / "main.py").read_text() == "print('his')\n")


def test_a_load_copies_to_flash_checks_it_on_the_board_times_it_and_the_end_removes_it(rig):
    b, state = rig["board"], rig["state"]
    assert flash_name(NAME) == OURS and flash_name("a/b.tflite") == "nb_a_b.tflite"
    try:
        info = b.info()
        assert info["kind"] == "ae3" and info["board_type"] == "AE3" and info["flash"] == {"main.py": 13}
        done = b.load(rig["model"])
        assert done["route"] == "/flash" and done["flash"] == {OURS: 3076} and done["heap_free"] == 4_000_000
        assert flash(state) == ["main.py", OURS]
        assert (state / "flash" / OURS).read_bytes() == rig["model"].path.read_bytes()
        t = b.time(NAME, 300)
        assert t["ms_mean"] == pytest.approx(26.4) and t["n"] == 300 and t["input_check"].startswith("sha256")
        assert t["mem_before_load"] == 4_000_000 and t["mem_after_load"] == 4_000_000 - 3076
        assert (state / "model").read_text() == "/flash/" + OURS
        removed = b.restore()
        assert removed["removed"] == [OURS] and removed["flash"] == {"main.py": 13} and flash(state) == ["main.py"]
        assert b.finish()["hard_reset"] is True
    finally:
        b.close()
    assert untouched_otherwise(state)
    log = riglog.read(rig["data"])[::-1]                       # oldest first
    assert [(r["what"], r["state"]) for r in log if r["what"] != "copy the bench agent"] == [
        (f"load {NAME}", "done"), (f"remove {OURS} from the AE3's /flash", "done")]
    assert "nb_*.tflite" in log[-2]["undo"] and "mpremote rm" in log[-2]["undo"]


def test_a_file_over_the_free_heap_is_not_copied(rig):
    b, state = rig["board"], rig["state"]
    (state / "heap").write_text("3000")
    with pytest.raises(BoardError) as e:
        b.load(rig["model"])
    b.close()
    assert e.value.stop == LOAD_FAILED and "free heap of 3,000" in str(e.value) and "ROMFS0 route" in str(e.value)
    assert flash(state) == ["main.py"] and not b.image_on_board and untouched_otherwise(state)
    assert not [c for c in calls(state) if c[3:4] == ["cp"]]


@pytest.mark.parametrize("setup, words", [
    (lambda s: fault(s, flash_free=1000), "of /flash, 1,000 are free"),
    (lambda s: (s / "flash" / OURS).write_bytes(b"older"), "already on the AE3"),
])
def test_no_room_or_a_name_already_there_copies_nothing(rig, setup, words):
    b, state = rig["board"], rig["state"]
    setup(state)
    before = {p.name: p.read_bytes() for p in (state / "flash").iterdir()}
    with pytest.raises(BoardError) as e:
        b.load(rig["model"])
    b.close()
    assert e.value.stop == LOAD_FAILED and words in str(e.value)
    assert {p.name: p.read_bytes() for p in (state / "flash").iterdir()} == before      # an old file is never removed
    assert not [c for c in calls(state) if c[3:4] in (["cp"], ["rm"])]


@pytest.mark.parametrize("faults, stop", [({"cp_fails": 1}, LOAD_FAILED), ({"corrupt_copy": 1}, READBACK)])
def test_a_bad_copy_is_removed_by_itself(rig, faults, stop):
    b, state = rig["board"], rig["state"]
    fault(state, **faults)
    with pytest.raises(BoardError) as e:
        b.load(rig["model"])
    b.close()
    assert e.value.stop == stop and "were then removed from the AE3's /flash" in str(e.value)
    assert flash(state) == ["main.py"] and not b.image_on_board and untouched_otherwise(state)


def test_a_board_that_resets_mid_timing_leaves_our_file_and_says_restore_failed(rig):
    b, state = rig["board"], rig["state"]
    b.load(rig["model"])
    fault(state, reset_at_stage=2)
    with pytest.raises(BoardError) as e:
        b.time(NAME, 10)
    b.close()
    # the AE3 is in its bootloader, so our file cannot be removed: the stop says so, with RESTORE.md's way back
    assert e.value.stop == RESTORE_FAILED and "stage 2 (ml.Model) did not answer" in str(e.value)
    assert "reset itself" in str(e.value) and "usbreset 37c5:96e3" in str(e.value)
    assert OURS in flash(state) and b.image_on_board


def test_a_removal_that_does_not_verify_is_restore_failed(rig):
    b, state = rig["board"], rig["state"]
    b.load(rig["model"])
    fault(state, rm_keeps=1)
    with pytest.raises(BoardError) as e:
        b.restore()
    b.close()
    assert e.value.stop == RESTORE_FAILED and "still on the AE3" in str(e.value)
    assert [r["state"] for r in riglog.read(rig["data"]) if r["what"].startswith("remove")] == ["failed"]


def test_the_agent_refuses_a_name_that_is_not_ours(tmp_path):
    from app.bench.agent import bench_agent as ag
    a = ag.Agent(tmp_path / "agent", "fake", mpremote="/nonexistent/mpremote", dfu_util="/nonexistent/dfu-util")
    for op, body in (("time", {"flash_name": "main.py", "n": 3}), ("remove", {"flash_names": ["boot.py"]})):
        with pytest.raises(ag.Stop, match="not .*ours"):
            a.handle({"op": op, "kind": "ae3", **body})


def test_board_reset_stop_has_the_ae3_hint():
    from app.bench import worker
    assert "removed our file from /flash" in worker.hint(BOARD_RESET, {"board": "ae3"})
    assert "ROMFS0" in worker.hint(BOARD_RESET, {"board": "n6", "restores": [{}]})


def one_exec_board(rig):
    b = rig["board"]
    return AE3Board(b.unit, rig["data"], b.transport, one_exec=True)


def test_one_exec_times_every_stage_in_one_session(rig):
    """The hang probe (Lead call, lead 2): the same stages, one mpremote exec, no `resume` reconnects."""
    state = rig["state"]
    b = one_exec_board(rig)
    b.load(rig["model"])
    before = len(calls(state))
    t = b.time(NAME, 20)
    b.restore()
    b.close()
    timing = [c for c in calls(state)[before:] if c[0] == "mpremote" and "exec" in c and "'stage': " in c[-1]]
    assert len(timing) == 1 and "resume" not in timing[0] and timing[0][-1].count("'stage': ") == 6
    assert t["one_exec"] is True and t["ms_mean"] == pytest.approx(26.4) and t["input_check"].startswith("sha256")


def test_one_exec_calls_a_hang_after_one_stage_allowance_plus_the_windows(tmp_path):
    """QE PR 151: not TOOL_S per stage (about 16 min a window at n = 300), so a hang is called within a card's stop rules."""
    from app.bench.agent import bench_agent as ag
    seen = {}

    class Board:
        def find(self):
            return "/dev/x"

        def one_exec(self, stages, limit_s, port, reset_end=False):
            seen["limit"], seen["stages"] = limit_s, len(stages)
            return {"us_total": 300_000, "us_min": 900, "us_max": 1100, "mem_before_load": 1, "mem_after_load": 1,
                    "mem_after": 1, "input_shape": [1, 320, 320, 3]}

    a = ag.Agent(tmp_path / "agent", "fake", mpremote="/nonexistent/mpremote", dfu_util="/nonexistent/dfu-util")
    a._time(Board(), "/flash/nb_x.tflite", {"n": 300, "one_exec": True})
    assert seen["stages"] == 6 and seen["limit"] == ag.TOOL_S + 2.0 * 301


def test_one_exec_names_the_last_stage_that_answered(rig):
    state = rig["state"]
    b = one_exec_board(rig)
    b.load(rig["model"])
    fault(state, reset_at_stage=5)
    with pytest.raises(BoardError) as e:
        b.time(NAME, 20)
    b.close()
    d = e.value.detail
    assert d["one_exec"] is True and d["stage_failed"] == 5 and d["last_stage"] == 4
    assert "one exec: stage 5 (one predict) did not answer; the last stage that answered: stage 4 (seeded image)" \
        in str(e.value)


def test_one_exec_is_the_camera_cards_default_and_per_stage_an_option(tmp_path):
    """D83f (Lead call, lead 2, after P1 and P2): an N6 or AE3 card times in one exec unless it asks for per stage."""
    from app.bench import card
    from app.bench.worker import board_settings
    bench = parse({"field_units": ["f"], "units": {"b": {"ssh_host": "b", "cameras": ["n6", "ae3"]}}})
    (tmp_path / "m.tflite").write_bytes(b"x")
    form = {"question": "q", "unit": "b", "board": "ae3", "models": "m.tflite", "windows": "3",
            "n": "20", "cost_minutes": "5", "pass_bar": "p", "written_by": "lead", "stop_rules": "r\n" + card.RESTORE_RULE}
    for board in ("ae3", "n6"):
        c = card.build(tmp_path, bench, {**form, "board": board})
        assert c["one_exec"] is True and board_settings(c, bench.unit("b")).get("one_exec") is True
        c = card.build(tmp_path, bench, {**form, "board": board, "per_stage": "on"})
        assert c["one_exec"] is False and "one_exec" not in board_settings(c, bench.unit("b"))
    assert "one_exec" not in card.build(tmp_path, bench, {**form, "board": "pi"})
    with pytest.raises(card.CardError, match="per stage"):
        card.build(tmp_path, bench, {**form, "board": "pi", "per_stage": "on"})
    old = {k: v for k, v in card.build(tmp_path, bench, form).items()      # saved before D83f (and so before D83g)
           if k not in ("one_exec", "end_in_exec", "end_window")}
    assert board_settings(old, bench.unit("b")) == {}                                  # keeps its reviewed meaning


def test_several_models_together_then_one_after_the_other_in_one_exec(rig):
    """S7 bite 6b: two of our /flash files loaded together in one exec (peak memory, each input checked, D83a); a
    MemoryError on the board is `no_room` and puts nothing back; then load, run and unload each, timed as a whole."""
    from app.bench.board import NO_ROOM
    b, state = rig["board"], rig["state"]
    other = rig["model"].path.with_name("model_b.tflite")
    other.write_bytes(b"TFL3" + bytes(1000))
    names = [NAME, "plainseg-s-256-c6"]
    try:
        b.load_several([rig["model"], Model(names[1], other)])
        t = b.together(names, 300)
        assert {k: round(v["ms_mean"], 3) for k, v in t["models"].items()} == {names[0]: 10.0, names[1]: 20.0}
        assert t["one_exec"] and t["peak_bytes"] == 3076 + 1004 + 500 and t["mem_before"] == 4_000_000
        assert all("equal to the laptop's" in v["input_check"] for v in t["models"].values())
        ex = [c for c in calls(state) if c[0] == "mpremote" and "exec" in c][-1][-1]
        assert ex.count("ml.Model(p)") == 1 and "/flash/nb_plainseg-s-256-c6.tflite" in ex     # one exec, both files
        fault(state, model_heap=3_000_000)
        with pytest.raises(BoardError) as e:
            b.together(names, 300)
        assert e.value.stop == NO_ROOM and "1 of 2 loaded, then MemoryError" in str(e.value)
        assert flash(state) == sorted(["main.py", OURS, "nb_plainseg-s-256-c6.tflite"])       # nothing put back
        q = b.sequence(names, 300)
        assert [s["model"] for s in q["steps"]] == names and q["steps"][0]["load_ms"] == 30.0
        assert q["steps"][1]["unload_ms"] == 1.0 and q["peak_bytes"] == 3_000_000
        assert q["ms_total"] == pytest.approx(2 * 31.0 + 302 * 10.0 + 302 * 20.0)
        # QE 13 (PR 174): no input is held from stage 2; each is made after its model's load, outside the whole
        ex = [c for c in calls(state) if c[0] == "mpremote" and "exec" in c][-1][-1]
        third = ex[ex.index("steps = []"):]
        assert "imgs" not in ex and "ins.append(one)" not in ex and third.index("ml.Model(paths[k])") < third.index(
            "img = image.Image(") and "us_all = time.ticks_diff(time.ticks_us(), t_all) - aside" in third
        assert all("equal to the laptop's" in s["input_check"] for s in q["steps"])
        # card 43b: the fault fires only when stage 2 loads models before the sequence, as the old script did; today's
        # stage 2 loads nothing, so the sequence runs (each input made after its own model's load)
        fault(state, prepass_frag=1)
        assert [s["model"] for s in b.sequence(names, 300)["steps"]] == names
        from app.bench.agent.bench_agent import SEQUENCE_STAGES
        assert "ml.Model(" not in SEQUENCE_STAGES[1][1] and "image.Image(" not in SEQUENCE_STAGES[1][1]
        assert flash(state) == sorted(["main.py", OURS, "nb_plainseg-s-256-c6.tflite"])       # nothing put back
        # QE 14 (PR 208 nit, D108): a later model that fails after the others is asked alone in a fresh exec
        fault(state, after_them=1, alone_fails=1)
        with pytest.raises(BoardError, match=r"even one alone does not load \(/flash/nb_plainseg") as e:
            b.sequence(names, 300)
        assert e.value.stop == NO_ROOM and "the sequence: 1 of 2 ran" in str(e.value)
        fault(state, after_them=1)
        with pytest.raises(BoardError, match=r"did not load after them: .*\(it loads alone in a fresh exec\)") as e:
            b.sequence(names, 300)
        assert "alone does not load" not in str(e.value)               # a stall, left out of the headline
        fault(state, model_heap=5_000_000)
        with pytest.raises(BoardError, match="even one alone does not load") as e:
            b.sequence(names, 300)
        assert e.value.stop == NO_ROOM
        fault(state, reset_at_stage=3)
        with pytest.raises(BoardError) as e:
            b.together(names, 300)
        # any other stop runs the way back, as a plain window's does: here the AE3 sits in its bootloader, so (as
        # test_a_board_that_resets_mid_timing...) our files cannot be removed and the stop says so
        assert e.value.stop == RESTORE_FAILED and "stage 3 (time each, all loaded) did not answer" in str(e.value)
    finally:
        b.close()


def test_a_long_model_name_gets_a_short_flash_name_the_agent_accepts():
    from app.bench.agent.bench_agent import FLASH_NAME
    long = "projects/p/models/m12-yoloxproto-nano-conv-256-c1/fit/yoloxproto-nano-conv-256-c1/targets/ae3/" \
           "model_int8_vela_with_a_long_tail"
    a, b = flash_name(long), flash_name(long.replace("m12", "m13"))
    assert FLASH_NAME.match(a) and FLASH_NAME.match(b) and a != b
    assert a.endswith(".tflite") and "long_tail_" in a
    assert flash_name("a/b.tflite") == "nb_a_b.tflite"                 # short names unchanged


def test_clear_ours_removes_a_kept_installs_files_and_nothing_else(rig):
    """D146: an Install leaves nb_* files on /flash; the next station card removes them before it loads."""
    b, state = rig["board"], rig["state"]
    (state / "flash" / OURS).write_bytes(b"left by a kept install")
    try:
        assert b.clear_ours() == {"cleared": [OURS]}
        assert flash(state) == ["main.py"] and (state / "flash" / "main.py").read_text() == "print('his')\n"
        assert b.clear_ours() == {"cleared": []}                       # nothing of ours: no change
    finally:
        b.close()
    log = riglog.read(rig["data"])
    assert [r["what"] for r in log if "kept install" in r["what"]] == [f"remove {OURS} (left by a kept install) from the AE3's /flash"]
