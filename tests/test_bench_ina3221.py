"""S7 bite 7 (D86; lead 6: unit 2 has the earlier rig's Adafruit INA3221): the "ina3221" meter kind. The bench agent
runs on the laptop with a fake I2C bus (`--fake-i2c <manufacturer id>`); no hardware, made-up unit names."""

import json
import time
import tomllib

import pytest

from app.bench import meter, units, worker
from app.bench.agent import bench_agent
from app.bench.board import BoardError
from app.bench.transport import LocalTransport


def bench(text: str):
    return units.parse(tomllib.loads('[bench]\nfield_units = ["field-pi"]\n[bench.units.unit-2]\nssh_host = "h"\n'
                                     'cameras = ["n6", "ae3"]\n' + text)["bench"])


INA = '[bench.meters.unit-2]\nkind = "ina3221"\naddress = "0x40"\nchannels = { ae3 = 1, n6 = 2 }\n'


def test_the_ina3221_kind_is_configured_from_the_settings_only():
    b = bench(INA)
    mc = b.meters["unit-2"]
    assert (mc.kind, mc.address, mc.channels, mc.bus, mc.hz, mc.idle_s) == ("ina3221", "0x40", {"ae3": 1, "n6": 2},
                                                                           1, 10.0, 10.0)
    assert meter.why_not(mc, "unit-2", "pi").startswith("the meter for unit-2 lists no channel for its pi")
    for text, why in ((INA.replace('"0x40"', '"0x50"'), "address is one of"),
                      (INA.replace("n6 = 2", "n6 = 4"), "channels are 1, 2 or 3"),
                      (INA + 'bus = "one"\n', "bus must be"),
                      (INA + "idle_s = 2\n", "fixed at 10 s"),
                      ('[bench.meters.fake]\nkind = "ina3221"\naddress = "0x40"\n', "fake unit only")):
        b = bench(text)
        assert b.meters == {} and any(why in p for p in b.problems), (text, b.problems)
    b = bench('[bench.meters.fake]\nkind = "fake"\naddress = "x"\nbus = 1\n')
    assert b.meters == {} and any("I2C meter (ina3221) only" in p for p in b.problems)


@pytest.fixture
def agent(tmp_path):
    def make(manuf="0x5449"):
        t = LocalTransport(tmp_path / f"agent-{manuf}", extra=("--fake-i2c", manuf))
        t.start()
        made.append(t)
        return t
    made = []
    yield make
    for t in made:
        t.close()


def test_the_agent_probes_configures_and_logs_one_channel(agent):
    t = agent()
    got = t.request("power_start", address="0x40", bus=1, channel=2, hz=50)
    assert (got["manuf"], got["config_before"], got["config_after"]) == ("0x5449", "0x7127", "0x7527")
    time.sleep(0.3)
    rows = t.request("power_stop")
    assert rows["error"] is None and len(rows["rows"]) >= 5
    r = rows["rows"][0]
    assert (r["ch"], r["V"]) == (2, 5.0) and r["mW"] == pytest.approx(1000.0, rel=0.01)     # the fake's channel 2
    assert abs(t.request("clock")["time"] - time.time()) < 1.0


def test_no_reading_is_believed_without_ti_s_manufacturer_id_and_channels_are_checked(agent):
    t = agent("0x1234")
    with pytest.raises(BoardError) as e:
        t.request("power_start", address="0x40", bus=1, channel=2, hz=10)
    assert e.value.stop == bench_agent.METER_FAILED and "not an INA3221, so no reading is believed" in str(e.value)
    assert t.request("power_stop")["rows"] == []
    t = agent()
    with pytest.raises(BoardError, match="must be 1, 2 or 3"):
        t.request("power_start", address="0x40", bus=1, channel=4, hz=10)


class Board:
    def __init__(self, transport):
        self.transport = transport


def test_the_laptop_side_writes_power_rows_on_its_own_clock(agent, tmp_path):
    mc = bench(INA).meters["unit-2"]
    m = meter.open_meter(mc, board=Board(agent()))
    out = tmp_path / "run" / "power.jsonl"
    out.parent.mkdir()
    m.start(out, "n6", 2)
    time.sleep(0.3)
    m.stop()
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert rows and {r["board"] for r in rows} == {"n6"} and {r["ch"] for r in rows} == {2}
    assert abs(rows[-1]["ts"] - time.time()) < 2.0
    how = json.loads((out.parent / "power_meter.json").read_text())
    assert how["probe"]["manuf"] == "0x5449" and how["rows"] == len(rows) and how["error"] is None
    assert abs(how["clock"]["offset_used_s"]) < 0.5         # the fake agent runs on this laptop's clock


class ShiftedPi:
    """A Pi whose clock runs 100 s ahead: its rows must come back on the laptop's clock."""
    def request(self, op, **body):
        if op == "clock":
            return {"time": time.time() + 100.0}
        if op == "power_start":
            return {"manuf": "0x5449"}
        return {"rows": [{"ts": time.time() + 100.0, "ch": 2, "V": 5.0, "mA": 200.0, "mW": 1000.0}], "error": None}


def test_rows_from_a_pi_with_another_clock_are_put_on_the_laptops(tmp_path):
    m = meter.open_meter(bench(INA).meters["unit-2"], board=Board(ShiftedPi()))
    m.start(tmp_path / "power.jsonl", "n6", 2)
    m.stop()
    row = json.loads((tmp_path / "power.jsonl").read_text())
    assert abs(row["ts"] - time.time()) < 0.5
    assert json.loads((tmp_path / "power_meter.json").read_text())["clock"]["offset_used_s"] == pytest.approx(100, abs=0.5)


class RefusingPi(ShiftedPi):
    def request(self, op, **body):
        if op == "power_start":
            raise BoardError(bench_agent.METER_FAILED, "it is not an INA3221, so no reading is believed")
        return super().request(op, **body)


def test_a_meter_that_does_not_start_leaves_the_run_not_measured(tmp_path):
    class Cfg:
        bench = bench(INA)
    run = {}
    got = worker._start_meter({}, Cfg, Cfg.bench.unit("unit-2"), {"board": "n6"}, tmp_path, run, Board(RefusingPi()))
    assert got is None and "meter" not in run
    assert run["meter_why"].startswith("the ina3221 meter did not start: ") and "no reading is believed" in run["meter_why"]
    assert json.loads((tmp_path / "run.json").read_text())["meter_why"] == run["meter_why"]


def check_card(seconds="0.6", expected=1000.0):
    return {"board": "n6", "number": 7, "meter_check": {"load_what": "a fake 1 W load", "load_source": "the fake bus",
                                                        "expected_mW": expected, "tolerance_pct": 5.0,
                                                        "seconds": float(seconds), "channel": 2}}


def test_qe14_a_known_load_check_card_reads_the_ina3221_through_the_units_agent(agent, tmp_path, monkeypatch):
    class Cfg:
        bench, data_dir = bench(INA), tmp_path
    opened = []
    monkeypatch.setattr(worker, "_agent_session", lambda cfg, unit, folder: opened.append(Board(agent())) or opened[-1])
    folder = tmp_path / "bench" / "r1"
    folder.mkdir(parents=True)
    run = {"started": "2026-11-29T00:00:00-08:00"}
    worker._meter_check({}, Cfg, Cfg.bench.unit("unit-2"), check_card(), folder, run)
    saved = meter.checks(tmp_path)
    assert len(opened) == 1 and len(saved) == 1 and saved[0]["passed"] is True and saved[0]["kind"] == "ina3221"
    assert saved[0]["mean_mW"] == pytest.approx(1000.0, rel=0.01) and saved[0]["rows"] >= 2
    assert run["outcome"] == "done" and json.loads((folder / "power_meter.json").read_text())["probe"]["manuf"] == "0x5449"


def test_qe14_a_check_card_whose_ina3221_does_not_probe_saves_no_check(agent, tmp_path, monkeypatch):
    class Cfg:
        bench, data_dir = bench(INA), tmp_path
    monkeypatch.setattr(worker, "_agent_session", lambda cfg, unit, folder: Board(agent("0x1234")))
    folder = tmp_path / "bench" / "r2"
    folder.mkdir(parents=True)
    run = {}
    with pytest.raises(RuntimeError, match="did not start: .*no reading is believed"):
        worker._meter_check({}, Cfg, Cfg.bench.unit("unit-2"), check_card(), folder, run)
    assert run["outcome"] == "stopped: meter_failed" and meter.checks(tmp_path) == []
