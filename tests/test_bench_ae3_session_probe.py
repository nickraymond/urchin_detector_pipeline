"""The session-hang probe's Q0-Q2 (lead 2, QE 12, 2026-11-28): k short soft-resetting sessions before any model work
(Q0) or after the windows (Q1), and each window's exec freeing its model first (Q2). On the fake AE3 with the real
agent; the worker's sessions.jsonl with a stand-in board."""

import json

import pytest

from app.bench.ae3_board import AE3Board
from app.bench.board import NO_ANSWER, BoardError
from tests.test_bench_ae3 import NAME, calls, fault, rig  # noqa: F401  (rig is the fixture)


def board(rig, **kw):
    b = rig["board"]
    return AE3Board(b.unit, rig["data"], b.transport, one_exec=True, **kw)


def board_type_calls(state):
    p = state / "board_type_calls"
    return int(p.read_text()) if p.exists() else 0


def test_short_sessions_each_soft_reset_and_answer(rig):
    state = rig["state"]
    b = board(rig)
    b.load(rig["model"])
    b.time(NAME, 20)
    before = len(calls(state))
    rows = b.sessions(5)
    new = [c for c in calls(state)[before:] if c[0] == "mpremote" and "board_type" in c[-1]]
    b.restore()
    b.close()
    assert [r["i"] for r in rows] == [1, 2, 3, 4, 5] and all(r["ok"] and r["rc"] == 0 for r in rows)
    assert len(new) == 5 and all("resume" not in c for c in new)      # each a new soft-resetting session


def test_a_stall_stops_the_sessions_and_keeps_the_rows(rig):
    state = rig["state"]
    b = board(rig)
    b.load(rig["model"])
    b.time(NAME, 20)
    fault(state, stall_at_call=board_type_calls(state) + 3)    # the 3rd short session stalls
    with pytest.raises(BoardError) as e:
        b.sessions(10)
    b.close()
    rows = e.value.detail["sessions"]
    assert e.value.stop == NO_ANSWER and [r["ok"] for r in rows] == [True, True, False]
    assert "could not enter raw repl" in rows[-1]["words"] and "short session 3 of 10" in str(e.value)


def test_free_first_ends_each_windows_exec_with_del_m(rig):
    state = rig["state"]
    b = board(rig, free_first=True)
    b.load(rig["model"])
    t = b.time(NAME, 20)
    b.restore()
    b.close()
    timing = [c for c in calls(state) if c[0] == "mpremote" and "'stage': " in c[-1]]
    assert t["stages"][-1] == "free the model" and "del m\ngc.collect()" in timing[-1][-1]
    assert (state / "freed").read_text() == "1" and t["ms_mean"] == pytest.approx(26.4)
    with pytest.raises(ValueError, match="Q2"):
        AE3Board(rig["board"].unit, rig["data"], rig["board"].transport, one_exec=False, free_first=True)


def test_the_agent_caps_the_sessions(tmp_path):
    from app.bench.agent import bench_agent as ag
    a = ag.Agent(tmp_path / "agent", "fake", mpremote="/nonexistent/mpremote", dfu_util="/nonexistent/dfu-util")
    for k in (0, 31):
        with pytest.raises(ag.Stop, match="refused"):
            a.ae3_sessions({"k": k})


def test_the_worker_writes_sessions_jsonl_also_on_a_stall(tmp_path):
    from app.bench import worker

    class Board:
        def __init__(self, stall):
            self.stall = stall

        def sessions(self, k):
            rows = [{"i": i, "seconds": 1.0, "rc": 0, "ok": True} for i in range(1, k + 1)]
            if self.stall:
                rows[-1].update(ok=False, rc=1)
                raise BoardError(NO_ANSWER, "short session stalled", {"sessions": rows})
            return rows

    worker._sessions(Board(False), {"probe_sessions": 2}, tmp_path, "before")
    with pytest.raises(BoardError):
        worker._sessions(Board(True), {"probe_sessions": 3}, tmp_path, "after")
    lines = [json.loads(line) for line in (tmp_path / "sessions.jsonl").read_text().splitlines()]
    assert [(r["when"], r["i"], r["ok"]) for r in lines] == [("before", 1, True), ("before", 2, True),
                                                              ("after", 1, True), ("after", 2, True), ("after", 3, False)]


def test_the_card_takes_the_probes_options_on_an_ae3_one_exec_flash_card_only(tmp_path):
    from app.bench import card
    from app.bench.units import parse
    from app.bench.worker import board_settings
    bench = parse({"field_units": ["f"], "units": {"b": {"ssh_host": "b", "cameras": ["n6", "ae3"]}}})
    (tmp_path / "m.tflite").write_bytes(b"x")
    form = {"question": "q", "unit": "b", "board": "ae3", "models": "m.tflite", "windows": "3", "n": "20",
            "cost_minutes": "5", "pass_bar": "p", "written_by": "lead", "stop_rules": "r\n" + card.RESTORE_RULE,
            "probe_sessions": "20", "probe_when": "before", "free_first": "on"}
    c = card.build(tmp_path, bench, form)
    assert (c["probe_sessions"], c["probe_when"], c["free_first"]) == (20, "before", True)
    assert board_settings(c, bench.unit("b")) == {"one_exec": True, "free_first": True}
    for bad, words in (({"board": "n6"}, "AE3 card"), ({"per_stage": "on"}, "AE3 card"),
                       ({"probe_sessions": "31"}, "1 to 30"), ({"probe_when": "later"}, "before or after"),
                       ({"probe_when": "after", "end_in_exec": "on"}, "cannot follow"),
                       ({"end_in_exec": "on"}, "cannot go with an end")):
        with pytest.raises(card.CardError, match=words):
            card.build(tmp_path, bench, {**form, **bad})
