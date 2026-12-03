"""The rig power cycle (app/bench/power.py) against FakeRig: the UPS checks before anything is done, the two logged
steps, the wait for a newer boot, the checks after; the field-unit refusal before any command; the card and the job."""

import json
import subprocess

import pytest

from app.bench import card, power, riglog
from app.bench import run as runs
from app.bench.board import NO_ANSWER, BoardError
from app.bench.units import Refused, parse
from tests.test_bench_run import jc, new_card, site, wait  # noqa: F401  (fixtures)

UNIT = parse({}).unit("fake")


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


def cycle(tmp_path, rig, **kw):
    c = Clock()
    return power.power_cycle(rig, tmp_path / "data", UNIT, tmp_path / "run", sleep=c.sleep, clock=c, **kw)


def test_a_cycle_sets_the_wake_time_shuts_down_waits_for_a_new_boot_and_checks(tmp_path):
    rig = power.FakeRig(back_after=3)
    r = cycle(tmp_path, rig)
    assert r["problems"] == [] and r["tries"] == 3 and r["back_s"] == 180 and r["wake_time"] == "0"
    assert r["boot_after"] != r["boot_before"] and r["cameras"] == {"names": 2, "ae3": 1, "n6": 1}
    assert set(r["services"]) == set(power.SERVICES) and set(r["services"].values()) == {"active"}
    assert "Pyboard" not in json.dumps(r) and "OpenMV_Camera" not in json.dumps(r)     # names are saved, not shown
    assert "Pyboard" in (tmp_path / "run" / "by_id_after.txt").read_text()
    assert {p.name for p in (tmp_path / "run").iterdir()} >= {"power_before.txt", "power_after.txt", "power_wait.txt",
                                                               "journal_k_b.txt"}
    sent = [c for c in rig.calls if c.startswith(("lifepo4wered-cli set", "sudo"))]
    assert sent == ["lifepo4wered-cli set wake_time 2", "sudo shutdown -h now"]        # never cfg_write
    assert [(r["what"], r["state"]) for r in riglog.read(tmp_path / "data")[::-1]] == [
        ("set LiFePO4wered wake_time 2 (not saved)", "done"), ("shutdown -h for a power cycle", "done")]


@pytest.mark.parametrize("state, words", [({"AUTO_BOOT": 1}, "AUTO_BOOT is 1"), ({"VIN": 4000}, "VIN 4000 mV"),
                                          ({"VBAT": 3000}, "VBAT 3000 mV"), ({"PI_RUNNING": 0}, "PI_RUNNING is 0")])
def test_a_ups_state_that_does_not_allow_a_cycle_does_nothing(tmp_path, state, words):
    rig = power.FakeRig(state=state)
    with pytest.raises(BoardError) as e:
        cycle(tmp_path, rig)
    assert e.value.stop == power.POWER_REFUSED and words in str(e.value) and "nothing was done" in str(e.value)
    assert not [c for c in rig.calls if c.startswith(("lifepo4wered-cli set", "sudo"))]
    assert riglog.read(tmp_path / "data") == []


def test_a_pi_that_does_not_come_back_says_what_next(tmp_path):
    rig = power.FakeRig(back_after=None)
    with pytest.raises(BoardError) as e:
        cycle(tmp_path, rig)
    assert e.value.stop == NO_ANSWER and ".local" in str(e.value) and "Tailscale" not in str(e.value) and "button" in str(e.value)
    assert len((tmp_path / "run" / "power_wait.txt").read_text().splitlines()) == 10       # once a minute, 10 min


class OneCamera(power.FakeRig):
    """After the boot only the N6 is on by-id."""
    def __call__(self, command, timeout=30.0):
        rc, out = super().__call__(command, timeout)
        if command == "ls /dev/serial/by-id" and self.tries:
            return rc, "usb-MicroPython_Pyboard_FAKE-if00\n"
        return rc, out


def test_problems_after_the_boot_are_reported(tmp_path):
    r = cycle(tmp_path, OneCamera())
    assert r["problems"] == ["cameras on by-id: 0 AE3, 1 N6 (want 1 each)"]


def test_the_ssh_link_refuses_a_field_unit_before_any_command(tmp_path):
    bench = parse({"field_units": ["field-pi"], "units": {"benchpi": {"ssh_host": "benchpi-alias", "cameras": []}}})
    sent = []

    def run(argv, **kw):
        sent.append(argv)
        if argv[:2] == ["ssh", "-G"]:
            return subprocess.CompletedProcess(argv, 0, "hostname field-pi\n", "")
        raise AssertionError(f"a command reached the rig: {argv}")
    ssh = power.Ssh(bench.unit("benchpi"), bench.field_units, run=run)
    with pytest.raises(Refused, match="field unit"):
        power.power_cycle(ssh, tmp_path / "data", bench.unit("benchpi"), tmp_path / "run")
    assert sent == [["ssh", "-G", "benchpi-alias"]]


def test_a_power_cycle_card_is_a_pi_card_with_nothing_else(site):
    cfg, data = site
    with pytest.raises(card.CardError, match="power-cycle card is a Pi card"):
        new_card(data, cfg.bench, board="n6", models="", power_cycle="on")
    with pytest.raises(card.CardError, match="power-cycle card is a Pi card"):
        new_card(data, cfg.bench, board="pi", power_cycle="on")                  # it lists model files
    n = new_card(data, cfg.bench, board="pi", models="", power_cycle="on")
    c = card.load(data, n)
    assert c["power_cycle"] is True and c["models"] == [] and "power-cycles the rig" in c["frames"]


def test_a_power_cycle_card_runs_on_the_fake_unit(site, jc):
    cfg, data = site
    n = new_card(data, cfg.bench, board="pi", models="", power_cycle="on")
    p = runs.params(cfg, n)
    job = wait(jc, jc.submit("bench", p), "done", "error")
    assert job["state"] == "done", job
    assert "back 0 min" in job["message"] and "1 AE3, 1 N6" in job["message"]
    run = json.loads((runs.run_dir(data, p["run_id"]) / "run.json").read_text())
    assert run["outcome"] == "done" and run["power"]["services"]["workbench"] == "active"
    assert [r["what"] for r in riglog.read(data)] == ["shutdown -h for a power cycle",
                                                      "set LiFePO4wered wake_time 2 (not saved)"]
