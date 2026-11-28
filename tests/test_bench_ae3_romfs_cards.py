"""S7 bite 5b-ii-b: AE3 cards on the ROMFS0 route (D82). The card's route (/flash or ROMFS0), AE3 /rom models, an AE3
restore-only card (QE 12's must-carry: it exists before the first ROMFS0 card), `[bench] ae3_dfu_serial`, open_board
passing the route and the serial, and the worker's end step on that route. Against the fake AE3 (tests/fake_ae3.py)
and the fake board; nothing here touches a board, ssh or the real tools."""

import json

import pytest

from app import config
from app.bench import card, riglog, romfs, worker
from app.bench import run as runs
from app.bench.board import RESTORE_FAILED, open_board
from app.bench.units import Refused, parse
from tests.test_bench_ae3_romfs import NAME, ROMNAME, VENDOR, rig  # noqa: F401  (rig is a fixture)

HEX = "0A" * 12                    # a made-up serial of the AE3's form (24 hex digits; built, so the git guard passes)


def form(**over):
    return {"question": "q", "unit": "fake", "board": "ae3", "windows": "3", "n": "20", "cost_minutes": "1",
            "pass_bar": "p", "stop_rules": "a rule\n" + card.RESTORE_RULE, "written_by": "lead", **over}


def test_bench_reads_the_ae3_dfu_serial_and_refuses_a_bad_one():
    b = parse({"field_units": [], "ae3_dfu_serial": HEX, "n6_dfu_serial": "ABCDEF0123"})
    assert (b.ae3_dfu_serial, b.n6_dfu_serial, b.problems) == (HEX, "ABCDEF0123", [])
    bad = parse({"field_units": [], "ae3_dfu_serial": "not hex"})
    assert bad.ae3_dfu_serial == "" and "ae3_dfu_serial must be the AE3's DFU serial" in bad.problems[0]
    assert "cameras/ae3/dfu_list.txt" in bad.problems[0]


def test_an_ae3_romfs0_card_takes_only_the_ae3_steps_rom_compile(rig):  # noqa: F811
    data = rig["data"]
    rel = str(rig["model"].path.relative_to(data))
    c = card.build(data, parse({}), form(models=rel, ae3_route="romfs0"))
    assert c["ae3_route"] == "romfs0" and c["one_exec"] is True
    assert worker.board_settings(c, parse({}).unit("fake")) == {}               # the fake unit: a FakeBoard
    flash = data / "plain.tflite"
    flash.write_bytes(b"TFL3")
    with pytest.raises(card.CardError, match="not the AE3 step's /rom compile"):
        card.build(data, parse({}), form(models="plain.tflite", ae3_route="romfs0"))
    assert card.build(data, parse({}), form(models="plain.tflite"))["ae3_route"] == "flash"   # the default
    for bad, words in (({"ae3_route": "rom"}, "flash or romfs0"),
                       ({"board": "n6", "ae3_route": "romfs0"}, "only an AE3 card has a ROMFS0 route"),
                       ({"end_in_exec": "on"}, "can end inside its last exec"),
                       ({"free_first": "on"}, "for an AE3 card that times its /flash file"),
                       ({"probe_sessions": "20"}, "for an AE3 card that times its /flash file")):
        with pytest.raises(card.CardError, match=words):
            card.build(data, parse({}), form(**{"models": rel, "ae3_route": "romfs0", **bad}))


def test_ae3_rom_models_and_restore_only_go_by_romfs0(tmp_path):
    c = card.build(tmp_path, parse({}), form(rom_models="stage1_v2_256_int8.tflite"))
    assert (c["rom_models"], c["ae3_route"], c["models"]) == (["stage1_v2_256_int8.tflite"], "romfs0", [])
    r = card.build(tmp_path, parse({}), form(restore_only="on"))
    assert (r["restore_only"], r["ae3_route"], r["restore_to"]) == (True, "romfs0", "backup")
    assert r["frames"].endswith("the AE3's ROMFS0 goes back to the rig backup") and "one_exec" not in r
    with pytest.raises(card.CardError, match="no stock AE3 image"):
        card.build(tmp_path, parse({}), form(restore_only="on", restore_to="stock"))
    bench = parse({"field_units": [], "units": {"b": {"ssh_host": "b", "cameras": ["ae3"]}}})
    real = card.build(tmp_path, bench, form(unit="b", restore_only="on"))
    assert worker.board_settings(real, bench.unit("b")) == {"ae3_route": "romfs0"}


def test_open_board_refuses_an_unpinned_ae3_romfs0_route_and_passes_the_serial(tmp_path):
    raw = {"field_units": [], "units": {"b": {"ssh_host": "b", "cameras": ["ae3"]}}}
    bench = parse(raw)
    with pytest.raises(Refused, match="ae3_dfu_serial"):
        open_board(bench.unit("b"), "ae3", tmp_path, bench=bench, ae3_route="romfs0")
    assert open_board(bench.unit("b"), "ae3", tmp_path, bench=bench).route == "flash"        # /flash needs no serial
    pinned = parse({**raw, "ae3_dfu_serial": HEX})
    b = open_board(pinned.unit("b"), "ae3", tmp_path, bench=pinned, ae3_route="romfs0", one_exec=True)
    assert (b.route, b.dfu_serial, b.one_exec) == ("romfs0", HEX, True)
    assert open_board(pinned.unit("b"), "ae3", tmp_path, bench=pinned).dfu_serial == ""      # /flash: unused


def test_the_hints_on_the_romfs0_route_name_the_backups_romfs0():
    h = worker.hint(RESTORE_FAILED, {"board": "ae3", "ae3_route": "romfs0"})
    assert "AE3 restore-only card" in h and "power cycle" in h and "/flash" not in h
    assert "/flash" in worker.hint(RESTORE_FAILED, {"board": "ae3", "ae3_route": "flash"})
    assert worker._put_back({"board": "ae3", "restores": [{"target": "the backup"}]}).endswith(
        "ROMFS0 was put back from the backup.")


def _run(rig, tmp_path, monkeypatch, board, **over):  # noqa: F811
    """One card through worker.main() with `board` as the AE3 it opens (as test_bench_ae3_end_in_exec)."""
    data = rig["data"]
    p = tmp_path / "config.local.toml"
    p.write_text(f'data_dir = "{data}"\nvideo_roots = []\n[bench]\nfield_units = ["field-pi"]\n')
    cfg = config.load(p)
    n = card.save(data, card.build(data, cfg.bench, form(**over)))
    card.review(data, n, "qe")
    job = {**runs.params(cfg, n), "config": str(p)}
    events = []

    class Ctl:
        def pause_requested(self):
            return False

    monkeypatch.setattr(worker.jw, "load_job", lambda: job)
    monkeypatch.setattr(worker.jw, "listen", lambda: Ctl())
    monkeypatch.setattr(worker.jw, "emit", lambda kind, **kw: events.append((kind, kw)))
    monkeypatch.setattr(worker, "open_board", lambda *a, **k: board)
    worker.main()
    folder = runs.run_dir(data, job["run_id"])
    return json.loads((folder / "run.json").read_text()), folder, events


def test_through_the_bench_job_a_romfs0_card_times_from_rom_and_ends_on_the_backup(rig, tmp_path,  # noqa: F811
                                                                                     monkeypatch):
    rel = str(rig["model"].path.relative_to(rig["data"]))
    run, folder, events = _run(rig, tmp_path, monkeypatch, rig["board"](one_exec=True), models=rel,
                               ae3_route="romfs0")
    assert run["outcome"] == "done" and run["ae3_route"] == "romfs0" and run["route"] == "ROMFS0 (DFU alt 6)"
    assert len(runs.windows_done(folder)) == 3 and events[-1][0] == "done"
    assert (rig["state"] / "romfs0.bin").read_bytes() == rig["partition"]          # the backup's ROMFS0 back
    assert [r["target"] for r in run["restores"]] == ["the backup"] and run["finish"]["hard_reset"] is True
    rows = [r["what"] for r in riglog.read(rig["data"]) if "ROMFS0" in r["what"]]       # newest first
    assert rows == ["restore the AE3's ROMFS0 from the backup (DFU alt 6)",
                    f"write our ROMFS0 image to the AE3 (DFU alt 6; {ROMNAME})"]


def test_through_the_bench_job_an_ae3_restore_only_card_writes_the_backup_and_times_nothing(rig, tmp_path,  # noqa: F811
                                                                                             monkeypatch):
    state = rig["state"]
    other = romfs.encode(VENDOR[:1])                                       # whatever the board holds now
    (state / "romfs0.bin").write_bytes(other + b"\x00" * (len(rig["partition"]) - len(other)))
    run, folder, events = _run(rig, tmp_path, monkeypatch, rig["board"](), restore_only="on")
    assert run["outcome"] == "done" and runs.windows_done(folder) == []
    assert (state / "romfs0.bin").read_bytes() == rig["partition"]
    assert events[-1][0] == "done" and "ROMFS0 restored from the backup" in events[-1][1]["message"]
    assert sorted(run["restores"][0]["rom"]) == sorted(e.name for e in VENDOR)
    assert [r["what"] for r in riglog.read(rig["data"]) if "ROMFS0" in r["what"]] == [
        "restore the AE3's ROMFS0 from the backup (DFU alt 6)"]
    assert not any((state / f"alt{a}_written").exists() for a in range(8) if a != 6)    # never BOOT or RECOVERY


def test_the_fake_ae3s_restore_only_card_runs_on_the_fake_unit(tmp_path):
    from app.bench.board import FakeBoard
    b = FakeBoard(parse({}).unit("fake"), "ae3", tmp_path)
    done = b.restore_backup()
    assert done["target"] == "the backup" and riglog.read(tmp_path)[-1]["what"].startswith("restore the AE3's ROMFS0")
