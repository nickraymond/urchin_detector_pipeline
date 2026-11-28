"""The session-hang probe's Q3 (lead 2, QE 12, 2026-11-28): an AE3 /flash card in one exec whose last timing also frees
the model, removes our nb_ file, lists /flash and calls machine.reset() inside the same exec, so no new mpremote session
opens on an AE3 that has run ml.Model since its last boot. On the fake AE3, with the real agent as a child process."""

import pytest

from app.bench import riglog
from app.bench.ae3_board import AE3Board
from app.bench.board import BoardError
from tests.test_bench_ae3 import NAME, OURS, calls, fault, flash, rig  # noqa: F401  (rig is the fixture)


def q3_board(rig):
    b = rig["board"]
    return AE3Board(b.unit, rig["data"], b.transport, one_exec=True, end_in_exec=True)


def test_the_last_timing_removes_our_file_and_resets_inside_its_exec(rig):
    state = rig["state"]
    b = q3_board(rig)
    b.load(rig["model"])
    t1 = b.time(NAME, 20)
    assert "end" not in t1 and flash(state) == ["main.py", OURS]
    t = b.time(NAME, 20, last=True)
    assert t["ms_mean"] == pytest.approx(26.4) and t["stages"][-1] == "end in exec"
    assert t["end"]["removed"] == [OURS] and OURS not in t["end"]["flash"] and flash(state) == ["main.py"]
    assert (state / "resets").read_text() == "1"
    done = b.restore()                                  # the end step: a fresh session lists /flash, removes nothing
    b.finish()
    b.close()
    assert done == {"removed": [], "flash": {"main.py": 13}}
    timing = [c for c in calls(state) if c[0] == "mpremote" and "'stage': " in c[-1]]
    assert "machine.reset()" in timing[-1][-1] and "machine.reset()" not in timing[0][-1]
    rows = [r["what"] for r in riglog.read(rig["data"])]
    assert f"remove {OURS} from the AE3's /flash inside the last timing exec, then machine.reset()" in rows


def test_a_stall_before_the_marker_runs_the_removal_as_before(rig):
    state = rig["state"]
    b = q3_board(rig)
    b.load(rig["model"])
    fault(state, end_stall=1)
    with pytest.raises(BoardError) as e:
        b.time(NAME, 20, last=True)
    b.close()
    assert "removed from the AE3's /flash" in str(e.value) and flash(state) == ["main.py"]


def test_the_end_in_exec_is_only_for_an_ae3_flash_card_in_one_exec(rig, tmp_path):
    b = rig["board"]
    for kw in ({"one_exec": False, "end_in_exec": True}, {"one_exec": True, "end_in_exec": True, "route": "romfs0"}):
        with pytest.raises(ValueError, match="end in exec"):
            AE3Board(b.unit, rig["data"], b.transport, **kw)
    from app.bench.agent import bench_agent as ag
    a = ag.Agent(tmp_path / "agent", "fake", mpremote="/nonexistent/mpremote", dfu_util="/nonexistent/dfu-util")
    for req in ({"one_exec": False, "remove": [OURS]}, {"one_exec": True, "remove": ["main.py"]},
                {"one_exec": True, "remove": []}):
        with pytest.raises(ag.Stop, match="refused"):
            a._time(a.ae3, "/flash/" + OURS, {"n": 3, "end_in_exec": True, **req})


def test_agent_log_has_each_calls_start_time_and_duration(rig):
    b = rig["board"]
    b.info()
    b.close()
    log = (rig["data"].parent / "agent" / "agent.log")
    text = log.read_text() if log.exists() else ""
    import re
    assert re.search(r"exit 0 \(\d+\.\d\d s; started \d\d:\d\d:\d\d\)", text), text[:400]


def test_the_card_offers_the_end_in_exec_on_an_ae3_one_exec_card_only(tmp_path):
    from app.bench import card
    from app.bench.units import parse
    from app.bench.worker import board_settings
    bench = parse({"field_units": ["f"], "units": {"b": {"ssh_host": "b", "cameras": ["n6", "ae3"]}}})
    (tmp_path / "m.tflite").write_bytes(b"x")
    form = {"question": "q", "unit": "b", "board": "ae3", "models": "m.tflite", "windows": "3", "end_in_exec": "on",
            "n": "20", "cost_minutes": "5", "pass_bar": "p", "written_by": "lead", "stop_rules": "r\n" + card.RESTORE_RULE}
    c = card.build(tmp_path, bench, form)
    assert c["end_in_exec"] is True and board_settings(c, bench.unit("b")) == {"one_exec": True, "end_in_exec": True}
    for bad in ({"board": "n6"}, {"per_stage": "on"}, {"board": "pi"}):
        with pytest.raises(card.CardError, match="end inside its last exec"):
            card.build(tmp_path, bench, {**form, **bad})
    assert "end_in_exec" not in card.build(tmp_path, bench, {**form, "end_in_exec": ""})
