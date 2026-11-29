"""S7 bite 7 (D86): the power add-on on the fake meter. No hardware; made-up unit names only."""

import json

import pytest
from fastapi.testclient import TestClient

from app import config
from app.bench import meter, units
from app.bench import run as runs
from app.jobctl import JobControl
from app.web import server
from tests.test_bench_run import new_card, wait

FAKE_METER = '[bench.meters.fake]\nkind = "fake"\naddress = "fake"\nchannels = { n6 = 1, ae3 = 2 }\nhz = 50\nidle_s = 0.3\n'


def bench(meters: str):
    import tomllib
    raw = tomllib.loads('[bench]\nfield_units = ["field-pi"]\n[bench.units.bench-a]\nssh_host = "h"\n'
                        'cameras = ["n6"]\n' + meters)
    return units.parse(raw["bench"])


def test_meter_config_and_refusals():
    b = bench(FAKE_METER)
    assert b.meters["fake"].channels == {"n6": 1, "ae3": 2} and not b.problems
    assert bench("").meters == {}
    cases = {
        '[bench.meters.bench-a]\nkind = "ina3221"\naddress = "0x40"\nchannels = { n6 = 1 }\n': "not built yet",
        '[bench.meters.bench-a]\nkind = "fake"\naddress = "x"\nchannels = { n6 = 1 }\n': "fake unit only",
        '[bench.meters.nope]\nkind = "fake"\naddress = "x"\n': "not a unit listed",
        '[bench.meters.fake]\nkind = "fake"\naddress = "x"\nchannels = { gpu = 1 }\n': "channels must be",
        '[bench.meters.fake]\nkind = "fake"\naddress = "x"\nchannels = { n6 = 1, ae3 = 1 }\n': "share one channel",
        '[bench.meters.fake]\nkind = "fake"\naddress = "x"\nvolts = 5\n': "unknown key",
        '[bench.meters.fake]\nkind = "fake"\naddress = ""\n': "no address",
    }
    for text, why in cases.items():
        b = bench(text)
        assert b.meters == {} and any(why in p for p in b.problems), (text, b.problems)
    # a bad meter never takes the units with it
    assert "bench-a" in bench(next(iter(cases))).units


def test_real_kind_keeps_the_idle_baseline(monkeypatch):
    monkeypatch.setitem(meter.KINDS, "chip", meter.FakeMeter)      # stands in for a kind built later
    b = bench('[bench.meters.bench-a]\nkind = "chip"\naddress = "0x40"\nchannels = { n6 = 1 }\nidle_s = 2\n')
    assert b.meters == {} and any("fixed at 10 s" in p for p in b.problems)
    b = bench('[bench.meters.bench-a]\nkind = "chip"\naddress = "0x40"\nchannels = { n6 = 1 }\n')
    assert b.meters["bench-a"].idle_s == 10.0
    assert meter.why_not(b.meters["bench-a"], "bench-a", "ae3").startswith("the meter for bench-a lists no channel")
    assert meter.why_not(None, "bench-a", "n6") == "no meter listed for bench-a"


def test_window_energy_is_power_calc_formula():
    # idle 500 mW from t=0 to 11, load 900 mW from 11 to 12; 10 ms per inference
    rows = [(t / 10, 500.0) for t in range(0, 110)] + [(11 + t / 10, 900.0) for t in range(0, 11)]
    e = meter.window_energy(rows, {"t0": 11.0, "t1": 12.0, "ms_mean": 10.0})
    assert e["load_mW"] == 900.0 and e["idle_mW"] == 500.0         # idle: the 10 s ending 1 s before t0
    assert e["gross_mJ"] == pytest.approx(9.0) and e["net_mJ"] == pytest.approx(4.0)
    assert meter.window_energy(rows, {"ms_mean": 10.0})["gross_mJ"] is None         # no stamps: no figure
    assert meter.window_energy([], {"t0": 1, "t1": 2, "ms_mean": 10.0})["gross_mJ"] is None


def test_validated_only_by_a_matching_check_saved_before_the_run(tmp_path):
    m = {"kind": "fake", "address": "fake", "channel": 1}
    (tmp_path / "bench").mkdir()
    rows = [{"unit": "fake", **m, "passed": True, "at": "2026-11-29T10:00:00-08:00"},
            {"unit": "fake", **m, "channel": 2, "passed": True, "at": "2026-11-29T09:00:00-08:00"},
            {"unit": "fake", **m, "passed": False, "at": "2026-11-29T09:30:00-08:00"}]
    (tmp_path / "bench" / "meter_checks.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert meter.validated(tmp_path, "fake", m, "2026-11-29T09:45:00-08:00") is None     # the pass came later
    assert meter.validated(tmp_path, "fake", m, "2026-11-29T11:00:00-08:00")["at"].startswith("2026-11-29T10")
    assert meter.validated(tmp_path, "fake", {**m, "address": "other"}, "2026-11-29T11:00:00-08:00") is None


@pytest.fixture
def metered(tmp_path):
    data = tmp_path / "data"
    (data / "fit" / "yolox_nano" / "int8").mkdir(parents=True)
    (data / "fit" / "yolox_nano" / "int8" / "model_int8.tflite").write_bytes(b"nano")
    p = tmp_path / "config.local.toml"
    p.write_text(f'data_dir = "{data}"\nvideo_roots = []\n[bench]\nfield_units = ["field-pi"]\n' + FAKE_METER)
    cfg = config.load(p)
    jc = JobControl(data / "jobs")
    jc.register(runs.bench_kind())
    yield cfg, data, jc, p
    jc.close()


def test_metered_run_writes_power_and_energy(metered):
    cfg, data, jc, path = metered
    n = new_card(data, cfg.bench, models="fit/yolox_nano/int8/model_int8.tflite")
    p = runs.params(cfg, n, fake={"ms": {"yolox_nano": 10.0}, "delay_s": 0.4, "jitter": 0.0},
                    fake_meter={"idle_mW": 500.0, "load_mW": 900.0, "noise": 0.0})
    assert wait(jc, jc.submit("bench", p), "done", "error", timeout=60)["state"] == "done"
    folder = runs.run_dir(data, p["run_id"])
    power = [json.loads(x) for x in (folder / "power.jsonl").read_text().splitlines()]
    assert power and {r["board"] for r in power} == {"n6"} and {r["ch"] for r in power} == {1}
    ws = runs.windows_done(folder)
    assert all(w["t1"] > w["t0"] for w in ws)
    run = json.loads((folder / "run.json").read_text())
    assert run["meter"] == {"kind": "fake", "address": "fake", "board": "n6", "channel": 1, "hz": 50.0, "idle_s": 0.3}
    e = runs.summary(folder, data)["models"]["yolox_nano"]["energy"]
    assert e["state"] == "measured" and e["windows"] == 3 and not e["validated"]
    assert e["gross_mJ"] == pytest.approx(9.0, rel=0.1) and e["net_mJ"] == pytest.approx(4.0, rel=0.25)
    jc.close()                                   # the app opens the jobs folder itself
    page = TestClient(server.create_app(path), base_url="http://127.0.0.1:8000").get(f"/bench/cards/{n}").text
    assert "mJ</b> gross" in page and "window mean, includes session overhead" in page and "not validated" in page and "fake meter" in page


def test_no_meter_says_not_measured(metered, tmp_path):
    cfg, data, jc, path = metered
    path.write_text(path.read_text().split("[bench.meters.fake]")[0])        # the meter taken out
    cfg = config.load(path)
    n = new_card(data, cfg.bench, models="fit/yolox_nano/int8/model_int8.tflite", board="pi")
    p = runs.params(cfg, n, fake={"ms": {"yolox_nano": 10.0}})
    assert wait(jc, jc.submit("bench", p), "done", "error")["state"] == "done"
    folder = runs.run_dir(data, p["run_id"])
    assert not (folder / "power.jsonl").exists() and "t0" not in runs.windows_done(folder)[0]
    e = runs.summary(folder, data)["models"]["yolox_nano"]["energy"]
    assert e == {"state": "not measured", "why": "no meter listed for fake"}
    jc.close()
    assert "not measured: no meter listed for fake" in TestClient(server.create_app(path), base_url="http://127.0.0.1:8000").get(f"/bench/cards/{n}").text


def test_board_without_a_channel_is_not_measured(metered):
    cfg, data, jc, path = metered
    n = new_card(data, cfg.bench, models="fit/yolox_nano/int8/model_int8.tflite", board="pi")
    p = runs.params(cfg, n, fake={"ms": {"yolox_nano": 10.0}})
    assert wait(jc, jc.submit("bench", p), "done", "error")["state"] == "done"
    e = runs.summary(runs.run_dir(data, p["run_id"]), data)["models"]["yolox_nano"]["energy"]
    assert e["state"] == "not measured" and "lists no channel for its pi" in e["why"]


def test_fake_meter_settings_are_for_the_fake_unit_only(metered):
    cfg, data, jc, path = metered
    with pytest.raises(Exception, match="fake unit only"):
        path.write_text(path.read_text() + '[bench.units.bench-a]\nssh_host = "h"\ncameras = ["n6"]\n')
        cfg = config.load(path)
        n = new_card(data, cfg.bench, unit="bench-a", models="fit/yolox_nano/int8/model_int8.tflite")
        runs.params(cfg, n, fake_meter={"idle_mW": 1.0})


def test_resume_with_another_meter_setting_is_refused(metered):
    from app.bench import worker
    cfg, data, jc, path = metered
    folder = data / "bench" / "r1"
    folder.mkdir(parents=True)
    run = {"meter": {**cfg.bench.meters["fake"].record("n6"), "channel": 3}}      # as written before a config change
    with pytest.raises(RuntimeError, match="changed since this run started"):
        worker._start_meter({}, cfg, units.Bench().unit("fake"), {"board": "n6"}, folder, run)
    assert not (folder / "power.jsonl").exists()
