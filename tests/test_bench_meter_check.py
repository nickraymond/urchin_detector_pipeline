"""S7 bite 7b (D86, D86a): the known-load check card, the power-over-time chart and energy on "What runs where".
Fake meter only; made-up unit names."""

import json

import pytest
from fastapi.testclient import TestClient

from app import config
from app.bench import card, meter
from app.bench import run as runs
from app.fit import measured
from app.web import server
from tests.test_bench_meter import metered  # noqa: F401  (the fixture)
from tests.test_bench_run import new_card, wait

CHECK = {"meter_check": "on", "load_what": "a fake 900 mW load", "load_source": "the fake meter's own setting",
         "load_mW": "900", "models": ""}


def test_check_card_needs_a_channel_a_load_and_numbers(metered):  # noqa: F811
    cfg, data, jc, path = metered
    with pytest.raises(card.CardError) as e:
        new_card(data, cfg.bench, board="pi", **{**CHECK, "load_what": "", "load_source": "", "load_mW": "-1",
                                                    "tolerance_pct": "90"})
    msg = str(e.value)
    assert "lists no channel for its pi" in msg and "names its load" in msg
    assert "load_mW must be" in msg and "tolerance_pct must be" in msg and "expected mW comes from" in msg
    with pytest.raises(card.CardError, match="no models"):
        new_card(data, cfg.bench, **{**CHECK, "models": "fit/yolox_nano/int8/model_int8.tflite"})
    c = card.load(data, new_card(data, cfg.bench, **CHECK))
    assert c["meter_check"] == {"load_what": "a fake 900 mW load", "load_source": "the fake meter's own setting",
                                "expected_mW": 900.0, "tolerance_pct": 5.0,
                                "seconds": 10.0, "channel": 1} and c["models"] == [] and "one_exec" not in c


def run_check(cfg, data, jc, expected="900"):
    n = new_card(data, cfg.bench, **{**CHECK, "load_mW": expected, "check_s": "1"})
    p = runs.params(cfg, n, fake_meter={"load_mW": 900.0, "noise": 0.0})
    assert wait(jc, jc.submit("bench", p), "done", "error")["state"] == "done"
    return n, p


def test_pass_is_saved_and_validates_later_runs_fail_does_not(metered):  # noqa: F811
    cfg, data, jc, path = metered
    run_check(cfg, data, jc, expected="2000")                      # 900 mW read against 2000: FAIL, saved
    saved = meter.checks(data)
    assert len(saved) == 1 and saved[0]["passed"] is False and saved[0]["mean_mW"] == pytest.approx(900.0)
    n, _ = run_check(cfg, data, jc)                                  # PASS
    assert meter.checks(data)[-1]["passed"] is True and meter.checks(data)[-1]["channel"] == 1
    t = new_card(data, cfg.bench, models="fit/yolox_nano/int8/model_int8.tflite")
    p = runs.params(cfg, t, fake={"ms": {"yolox_nano": 10.0}, "jitter": 0.0}, fake_meter={"noise": 0.0})
    assert wait(jc, jc.submit("bench", p), "done", "error", timeout=60)["state"] == "done"
    s = runs.summary(runs.run_dir(data, p["run_id"]), data)
    assert s["models"]["yolox_nano"]["energy"]["validated"] is True
    g = s["power_chart"]
    assert g and len(g["windows"]) == 3 and g["points"].count(",") > 10 and g["min_mW"] < g["max_mW"]
    jc.close()
    client = TestClient(server.create_app(path), base_url="http://127.0.0.1:8000")
    page = client.get(f"/bench/cards/{t}").text
    assert "validated by the known-load check of" in page and "<polyline" in page and "shaded: the windows" in page
    check_page = client.get(f"/bench/cards/{n}").text
    assert "known-load check <b>PASS</b>" in check_page and "diagnostic" not in check_page


def test_check_refused_when_the_channel_changed(metered):  # noqa: F811
    cfg, data, jc, path = metered
    n = new_card(data, cfg.bench, **{**CHECK, "check_s": "1"})
    path.write_text(path.read_text().replace("n6 = 1, ae3 = 2", "n6 = 3, ae3 = 2"))
    cfg = config.load(path)
    job = wait(jc, jc.submit("bench", runs.params(cfg, n)), "done", "error")
    assert job["state"] == "error" and "now lists channel 3" in job["message"] and meter.checks(data) == []


def test_fit_energy_is_the_metered_runs_median():
    def m(gross, net, ok):
        return {"energy": {"gross_mJ": gross, "net_mJ": net, "validated": ok}}
    e = measured._energy([m(9.0, 4.0, True), m(11.0, 6.0, False), {"energy": {"state": "not measured"}}])
    assert e == {"gross_mJ": 10.0, "net_mJ": 5.0, "runs": 2, "of": 3, "validated": False}
    assert measured._energy([{"energy": {"state": "not measured", "why": "no meter"}}]) is None


def test_chart_has_no_rows_without_a_meter(tmp_path):
    assert meter.chart(tmp_path, []) is None
    (tmp_path / "power.jsonl").write_text("".join(json.dumps({"ts": t, "mW": 500 + 400 * (t % 2)}) + "\n"
                                                  for t in range(10)))
    g = meter.chart(tmp_path, [{"t0": 2, "t1": 4}])
    assert g["seconds"] == 9 and g["windows"][0]["x"] == pytest.approx(480 * 2 / 9, abs=0.1)


def test_qe_pr177_nits_chart_cap_and_fake_switch(tmp_path, monkeypatch):
    (tmp_path / "power.jsonl").write_text("".join(json.dumps({"ts": t / 10, "mW": 500}) + "\n" for t in range(1199)))
    assert len(meter.chart(tmp_path, [])["points"].split()) <= 600            # ceiling step: 1,199 rows -> 600 points

    class Chip(meter.FakeMeter):                                            # a later real kind that has a `busy` too
        def __init__(self, mc, board=None):                                  # real kinds are given the board
            super().__init__(mc)
    monkeypatch.setitem(meter.KINDS, "chip", Chip)
    mc = meter.MeterConfig("unitx", "chip", "0x40", {"n6": 1}, hz=50)
    seen = []
    monkeypatch.setattr(Chip, "start", lambda self, *a: seen.append(self.busy))
    monkeypatch.setattr(Chip, "stop", lambda self: None)
    meter.known_load(mc, "n6", 900.0, 5.0, 0.0, tmp_path, sleep=lambda s: None)
    assert seen == [False]                                                  # only the fake kind is switched to its load
