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
    assert t["end"]["asked"] == [OURS] and OURS not in t["end"]["flash"] and flash(state) == ["main.py"]
    assert (state / "resets").read_text() == "1"
    assert b.ended_in_exec and not b.image_on_board
    assert b.end_listing() == {"main.py": 13}           # the end step: a fresh session lists /flash, no rig change
    b.finish()
    b.close()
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
    # lead 2's call: in the last exec is the default; "off" asks for a new session; the end window is one more
    d = card.build(tmp_path, bench, {**form, "end_in_exec": ""})
    assert (d["end_in_exec"], d["end_window"], d["windows"]) == (True, True, 3)
    assert card.build(tmp_path, bench, {**form, "end_in_exec": "off"})["end_in_exec"] is False
    for other in ({"board": "n6"}, {"per_stage": "on"}, {"free_first": "on"},
                  {"probe_sessions": "20", "probe_when": "after"}):
        assert not card.build(tmp_path, bench, {**form, "end_in_exec": "", **other}).get("end_in_exec")
    with pytest.raises(card.CardError, match="on .in the last exec. or off"):
        card.build(tmp_path, bench, {**form, "end_in_exec": "maybe"})


def test_through_the_bench_job_the_end_step_lists_flash_then_resets(rig, tmp_path, monkeypatch):
    """QE PR 156 item 2: the worker's own path. After the end in exec, its end step lists /flash in a fresh session
    (run.json end_listing, no rig-log entry for it) and then hard-resets; nothing else is removed."""
    import json

    from app import config
    from app.bench import card, worker
    from app.bench import run as runs
    from app.bench.board import Model  # noqa: F401
    data = rig["data"]
    p = tmp_path / "config.local.toml"
    p.write_text(f'data_dir = "{data}"\nvideo_roots = []\n[bench]\nfield_units = ["field-pi"]\n')
    cfg = config.load(p)
    rel = rig["model"].path.relative_to(data)
    form = {"question": "q", "unit": "fake", "board": "ae3", "windows": "3", "n": "20", "cost_minutes": "1",
            "models": str(rel), "pass_bar": "p", "stop_rules": "a rule\n" + card.RESTORE_RULE, "written_by": "lead",
            "end_in_exec": "on"}
    n = card.save(data, card.build(data, cfg.bench, form))
    card.review(data, n, "qe")
    job = {**runs.params(cfg, n), "config": str(p)}
    events = []

    class Ctl:
        def pause_requested(self):
            return False

    monkeypatch.setattr(worker.jw, "load_job", lambda: job)
    monkeypatch.setattr(worker.jw, "listen", lambda: Ctl())
    monkeypatch.setattr(worker.jw, "emit", lambda kind, **kw: events.append((kind, kw)))
    monkeypatch.setattr(worker, "open_board", lambda *a, **k: q3_board(rig))
    worker.main()
    run = json.loads((runs.run_dir(data, job["run_id"]) / "run.json").read_text())
    assert run["outcome"] == "done" and run["end_listing"] == {"main.py": 13} and run["finish"]["hard_reset"] is True
    assert [r["in_exec"] for r in run["restores"]] == [True] and flash(rig["state"]) == ["main.py"]
    rows = [r["what"] for r in riglog.read(data)]
    assert not any("nothing" in w for w in rows) and sum("inside the last timing exec" in w for w in rows) == 1
    ws = runs.windows_done(runs.run_dir(data, job["run_id"]))      # the card's 3 + the end window (lead 2's call)
    assert [w["window"] for w in ws] == [1, 2, 3, 4] and [bool(w.get("end_window")) for w in ws] == [False] * 3 + [True]
    assert ws[-1].get("end") and not any(w.get("end") for w in ws[:3])          # the end ran in the 4th's exec only
    s = runs.summary(runs.run_dir(data, job["run_id"]))["models"]
    assert all(v["windows"] == 3 and v["end_window_ms"] is not None for v in s.values()) and events[-1][0] == "done"


def test_a_board_that_does_not_come_back_after_the_in_exec_removal_says_so(rig, monkeypatch):
    """QE PR 156 nit 2: removed inside the exec, then no answer: no removal is tried, the way back is a power cycle."""
    from app.bench.agent import bench_agent as ag  # noqa: F401
    state = rig["state"]
    b = q3_board(rig)
    b.load(rig["model"])
    (state / "faults.json").write_text('{"gone_after_reset": 1}')
    with pytest.raises(BoardError) as e:
        b.time(NAME, 20, last=True)
    b.close()
    assert "Our files are gone" in str(e.value) and "power cycle" in str(e.value) and b.ended_in_exec
    assert not [c for c in calls(state) if c[0] == "mpremote" and c[3:4] == ["rm"]]


def test_the_end_window_is_timed_apart_and_never_in_the_median(tmp_path):
    """Lead call (lead 2; QE 12: the end window ran 0.44 ms faster): a card of 3 windows that ends in exec times 4,
    the 4th marked `end_window`; the summary's median and spread are of the 3, the 4th shown apart."""
    import json

    from app.bench import run as runs
    lines = [{"window": w, "model": "m", "ms_mean": ms, "n": 20} for w, ms in ((1, 25.0), (2, 25.2), (3, 25.1))]
    lines.append({"window": 4, "model": "m", "ms_mean": 24.6, "n": 20, "end_window": True})
    (tmp_path / "timing.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    m = runs.summary(tmp_path)["models"]["m"]
    assert (m["windows"], m["median_ms"], m["low_ms"], m["high_ms"], m["end_window_ms"]) == (3, 25.1, 25.0, 25.2, 24.6)
    (tmp_path / "timing.jsonl").write_text(json.dumps(lines[-1]) + "\n")
    only = runs.summary(tmp_path)["models"]["m"]
    assert (only["windows"], only["median_ms"], only["end_window_ms"]) == (0, None, 24.6)


def test_a_window_that_carried_the_end_stage_before_d83h_is_apart_too(tmp_path):
    """The three Q3 runs (bench_app_2, card 8) were timed before D83h: 3 windows, the 3rd with `end`, no `end_window`.
    That window is apart; the 2 left are under D83's 3, so the run has no median."""
    import json

    from app.bench import run as runs
    lines = [{"window": 1, "model": "m", "ms_mean": 25.584, "n": 300}, {"window": 2, "model": "m", "ms_mean": 25.585,
             "n": 300}, {"window": 3, "model": "m", "ms_mean": 25.154, "n": 300, "end": {"asked": ["nb_m.tflite"]}}]
    (tmp_path / "timing.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    m = runs.summary(tmp_path)["models"]["m"]
    assert (m["windows"], m["median_ms"], m["end_window_ms"], m["high_ms"]) == (2, None, 25.154, 25.585)
