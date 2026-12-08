"""D126 (Lead call, Build 2 lead 8): when an mpremote call reads b'' ("could not enter raw repl") from a board whose port
is still there, the agent resets that board's USB device only (USBDEVFS_RESET, no sudo), logs it, runs the step once more,
and stops loudly if that fails too. A fake USB layer and a fake mpremote; nothing here touches a board or the real USB."""

import os
import stat
import sys

import pytest

from app.bench.agent import bench_agent as ag

WEDGE_OUT = ("b''\nTraceback (most recent call last):\n  File \"mpremote/transport_serial.py\", line 210, in "
             "enter_raw_repl\nmpremote.transport.TransportError: could not enter raw repl")   # card 59c's agent.log


class FakeUsb:
    """Devices by port; reset() records the node, may refuse (EACCES) or leave the port gone."""
    def __init__(self, devices, refuse=False, gone_after=False):
        self.devices, self.refuse, self.gone_after, self.resets = devices, refuse, gone_after, []

    def device(self, port):
        return self.devices.get(port) if os.path.exists(port) else None

    def reset(self, node):
        if self.refuse:
            raise PermissionError(13, "Permission denied", node)
        self.resets.append(node)
        if self.gone_after:
            for port, d in self.devices.items():
                if d["node"] == node:
                    os.remove(port)


@pytest.fixture
def rig(tmp_path, monkeypatch):
    """An AE3 port and an N6 port, each its own USB device; a fake mpremote that answers b'' for the first `wedges`
    calls (a count in a file), then the board's answer."""
    ports = tmp_path / "by-id"
    ports.mkdir()
    ae3, n6 = ports / "usb-OpenMV_OpenMV_Camera_AE3-if00", ports / "usb-MicroPython_Pyboard_Virtual_Comm_Port_N6-if00"
    ae3.touch()
    n6.touch()
    state = tmp_path / "state"
    state.mkdir()
    (state / "wedges").write_text("0")
    mp = tmp_path / "mpremote"
    mp.write_text(f'''#!{sys.executable}
import sys, pathlib, json
s = pathlib.Path({str(state)!r})
with open(s / "calls.log", "a") as f:
    f.write(json.dumps(sys.argv[1:]) + "\\n")
n = int((s / "wedges").read_text())
if n > 0:
    (s / "wedges").write_text(str(n - 1))
    print({WEDGE_OUT!r})
    sys.exit(1)
print("NB:AE3")
''')
    mp.chmod(mp.stat().st_mode | stat.S_IEXEC)
    usb = FakeUsb({str(ae3): {"sys": "3-1", "bus": 3, "dev": 10, "node": "/dev/bus/usb/003/010"},
                   str(n6): {"sys": "1-1.2", "bus": 1, "dev": 4, "node": "/dev/bus/usb/001/004"}})
    monkeypatch.setattr(ag, "USB", usb)
    monkeypatch.setattr(ag, "RESET_SETTLE_S", (0, 0))
    monkeypatch.setattr(ag, "REENUM_S", 0.5)
    board = ag.AE3(str(tmp_path / "agent"), str(mp), "/nonexistent/dfu-util", str(ports / "*"), lambda n: None)
    os.makedirs(tmp_path / "agent", exist_ok=True)
    calls = lambda: (state / "calls.log").read_text().splitlines() if (state / "calls.log").exists() else []
    return {"board": board, "usb": usb, "state": state, "ae3": str(ae3), "n6": str(n6), "calls": calls}


def test_wedge_signature_is_card_59cs():
    assert ag.wedged(WEDGE_OUT)
    assert not ag.wedged("mpremote: could not enter raw repl")          # without b'': another fault, not this wedge
    assert not ag.wedged("b''\nNB:AE3")
    assert ag.USBDEVFS_RESET == 0x5514                                  # _IO('U', 20), linux/usbdevice_fs.h


def test_reset_then_retry_passes(rig, capfd):
    (rig["state"] / "wedges").write_text("1")
    assert rig["board"].find() == rig["ae3"]                            # the step answered on its second run
    assert rig["usb"].resets == ["/dev/bus/usb/003/010"] and len(rig["calls"]()) == 2
    log = capfd.readouterr().err
    assert "D126: the AE3 on /" in log and "<AE3 port>" in log and "OpenMV_Camera_AE3" not in log   # masked, as D84
    assert "USB reset of its device 3-1 (/dev/bus/usb/003/010) only" in log and "the step runs once more" in log


def test_retry_fails_stops_loudly_after_one_reset(rig):
    (rig["state"] / "wedges").write_text("5")
    with pytest.raises(ag.Stop) as e:
        rig["board"].find()
    assert e.value.stop == ag.NO_ANSWER and "after one USB reset" in str(e.value) and "power-cycle" in str(e.value)
    assert rig["usb"].resets == ["/dev/bus/usb/003/010"] and len(rig["calls"]()) == 2    # one reset, one retry: no loop


def test_board_not_enumerated_is_not_reset(rig):
    (rig["state"] / "wedges").write_text("1")
    os.remove(rig["ae3"])                                                # its port is gone: not on the USB
    rc, out = rig["board"].exec(rig["ae3"], "print(1)")
    assert rc == 1 and ag.wedged(out) and rig["usb"].resets == [] and len(rig["calls"]()) == 1


def test_reset_hits_only_the_target(rig):
    (rig["state"] / "wedges").write_text("1")
    rig["board"].exec(rig["ae3"], "print(1)")
    assert rig["usb"].resets == ["/dev/bus/usb/003/010"]                # never the N6's 001/004, never a hub
    assert all(rig["n6"] not in c for c in rig["calls"]())


def test_refused_reset_and_a_port_that_does_not_come_back_stop(rig):
    (rig["state"] / "wedges").write_text("1")
    rig["usb"].refuse = True
    with pytest.raises(ag.Stop) as e:
        rig["board"].exec(rig["ae3"], "print(1)")
    assert "was refused" in str(e.value) and "plugdev" in str(e.value) and len(rig["calls"]()) == 1
    rig["usb"].refuse, rig["usb"].gone_after = False, True
    (rig["state"] / "wedges").write_text("1")
    with pytest.raises(ag.Stop) as e:
        rig["board"].exec(rig["ae3"], "print(1)")
    assert "did not come back" in str(e.value) and len(rig["calls"]()) == 2


def test_only_mpremote_calls_are_judged(rig):
    """A dfu-util listing (or any other tool) is never taken for the CDC wedge."""
    rc, out = rig["board"].run([sys.executable, "-c", f"print({WEDGE_OUT!r})"], 10)
    assert ag.wedged(out) and rig["usb"].resets == []


def test_usb_layer_maps_the_port_to_its_own_device(tmp_path):
    """The real UsbLayer on a folder standing for /sys: by-id link -> ttyACM1 -> its interface -> the USB device 3-1."""
    dev = tmp_path / "sys" / "devices" / "platform" / "usb3" / "3-1"
    (dev / "3-1:1.0").mkdir(parents=True)
    (dev / "busnum").write_text("3\n")
    (dev / "devnum").write_text("10\n")
    (tmp_path / "sys" / "class" / "tty" / "ttyACM1").mkdir(parents=True)
    os.symlink(dev / "3-1:1.0", tmp_path / "sys" / "class" / "tty" / "ttyACM1" / "device")
    (tmp_path / "dev").mkdir()
    (tmp_path / "dev" / "ttyACM1").touch()
    link = tmp_path / "usb-OpenMV_OpenMV_Camera_AE3-if00"
    os.symlink(tmp_path / "dev" / "ttyACM1", link)
    got = ag.UsbLayer(str(tmp_path)).device(str(link))
    assert got == {"sys": "3-1", "bus": 3, "dev": 10, "node": "/dev/bus/usb/003/010"}
    assert ag.UsbLayer(str(tmp_path)).device(str(tmp_path / "missing")) is None


def test_the_steps_answer_says_usb_reset(rig, tmp_path):
    """QE 14 on PR 270: the answer of the step that needed the reset carries usb_reset (timing.jsonl keeps a time
    answer whole), once; the next step's answer does not."""
    (rig["state"] / "wedges").write_text("1")
    rig["board"].find()
    agent = type("A", (), {"n6": ag.N6(str(tmp_path), "m", "d", "", lambda n: None), "ae3": rig["board"]})()
    got = ag.usb_resets(agent)
    assert got["usb_reset"] is True and got["usb_resets"][0]["board"] == "AE3" and got["usb_resets"][0]["device"] == "3-1"
    assert ag.usb_resets(agent) == {}


def _stalling_mpremote(tmp_path, answer):
    """A fake mpremote that stalls on every second session (the Pi 5 station, 2026-12-08): the first session after a
    USB reset ends; the next one prints `answer` (or nothing) and never ends. A reset clears the count."""
    state = tmp_path / "stall"
    state.mkdir()
    (state / "n").write_text("0")
    mp = tmp_path / "mpremote-stall"
    mp.write_text(f'''#!{sys.executable}
import sys, pathlib, time
s = pathlib.Path({str(state)!r})
n = int((s / "n").read_text())
(s / "n").write_text(str(n + 1))
if (s / "reset").exists():
    (s / "reset").unlink()
    (s / "n").write_text("1")
    print("NB:" + {answer or '{}'!r})
    sys.exit(0)
if n % 2 == 1:
    print({answer!r} and "NB:" + {answer or '{}'!r}, flush=True)
    time.sleep(30)
print("NB:" + {answer or '{}'!r})
''')
    mp.chmod(mp.stat().st_mode | stat.S_IEXEC)
    return mp, state


class ResetUsb(FakeUsb):
    def __init__(self, devices, state):
        super().__init__(devices)
        self.state = state

    def reset(self, node):
        super().reset(node)
        (self.state / "reset").write_text("1")


@pytest.mark.parametrize("answer", ['{"board_type": "AE3"}', ""])
def test_a_session_that_stalls_is_ended_its_board_reset_and_the_answer_kept(rig, tmp_path, monkeypatch, answer):
    """D140: an exec that printed its answer and then hangs ends ANSWERED_QUIET_S later, keeps its answer and resets
    the board's USB; one that hangs before any answer is reset and run once more."""
    mp, state = _stalling_mpremote(tmp_path, answer)
    usb = ResetUsb(rig["usb"].devices, state)
    monkeypatch.setattr(ag, "USB", usb)
    monkeypatch.setattr(ag, "ANSWERED_QUIET_S", 0.5)
    b = rig["board"]
    b.mpremote = str(mp)
    t0 = __import__("time").monotonic()
    for _ in range(4):
        rc, out = b.exec(rig["ae3"], "print(1)", limit_s=3)
        assert rc == 0 and ag.board_json(out) is not None, out
    assert __import__("time").monotonic() - t0 < 12                    # stalls cost seconds, not the 60 s limit
    assert usb.resets and set(usb.resets) == {"/dev/bus/usb/003/010"}   # only the AE3's own device
