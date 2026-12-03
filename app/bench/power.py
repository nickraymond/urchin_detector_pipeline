"""The rig power cycle (S7; Nick, 2026-11-28, in Build 2 lead 2's chat: "Use that as a tool for future sessions so
others can power cycle the rig when needed"). The steps are the rig-power-cycle skill's and card 12's (run 2026-11-28:
the Pi was back 2 min 20 s after the shutdown).

The bench Pi runs on a LiFePO4wered/Pi+ UPS. Under AUTO_BOOT 2 (VBAT_SMART) it stays off after a software shutdown,
unless its wake timer (minutes) is set; the cameras take their power from the Pi's USB, so a cycle cuts them too.

    before   `lifepo4wered-cli get`: AUTO_BOOT 2, VIN above VIN_THRESHOLD, VBAT above VBAT_BOOT, PI_RUNNING 1; else
             nothing is done. The boot time (`uptime -s`) and the by-id listing are kept.
    step 1   `lifepo4wered-cli set wake_time 2`, then `get wake_time` reads 2 (never cfg_write: nothing is saved to
             the UPS's flash). A rig-log change.
    step 2   `sudo shutdown -h now`. A rig-log change.
    wait     ssh tried read-only once a minute, up to 10 minutes, until `uptime -s` names a newer boot.
    after    `get wake_time` 0, `get pi_running` 1, the daemon and the three services active, both cameras on
             /dev/serial/by-id (counted by kind; the names hold serials and are only saved, never shown), the kernel
             log of the boot saved. The cameras are asked nothing.

Every file goes to the run folder. A card with "power cycle" runs this (one job at a time on the app, so never beside
a bench job). On the fake unit it runs against `FakeRig` (no hardware, no ssh).
"""

from __future__ import annotations

import re
import subprocess
import time
from pathlib import Path

from app.bench import riglog
from app.bench.board import NO_ANSWER, BoardError
from app.bench.units import Unit

WAKE_MIN = 2                    # minutes; never less (the skill: it covers "from the write" and "from power-off")
WAIT_S, EVERY_S = 600.0, 60.0   # ssh tried once a minute for up to 10 minutes
SERVICES = ("lifepo4wered-daemon", "field-power-log", "video-review", "workbench")
CLI = "lifepo4wered-cli"
POWER_REFUSED = "power_refused"     # a stop rule: the UPS's state does not allow a cycle; nothing was done
NOT_BACK = ("the Pi did not answer ssh (plain LAN ssh to its nereusNNN.local name) within 10 minutes. First check that "
            "the laptop is on the rig's network and that the .local name resolves (then the Pi may be up: the lead "
            "checks the network). Otherwise only the LiFePO4wered's button brings it back (Nick). Laptop jobs are not "
            "affected")


def parse_get(text: str) -> dict:
    """`lifepo4wered-cli get` -> {KEY: int}."""
    return {k: int(v) for k, v in re.findall(r"^\s*([A-Z_]+)\s*=\s*(-?\d+)\s*$", text, re.M)}


def cameras(by_id: str) -> dict:
    """How many by-id names each camera has (the names themselves hold serials and are never shown)."""
    names = [n for n in by_id.split() if n.startswith("usb-")]
    return {"names": len(names), "ae3": sum("OpenMV_Camera" in n for n in names),
            "n6": sum("Pyboard" in n for n in names)}


class Ssh:
    """One read or command on the bench Pi over ssh, for a listed bench unit only (the field-unit check first)."""

    def __init__(self, unit: Unit, field_units: frozenset, run=subprocess.run):
        from app.bench.transport import SshTransport
        self.t = SshTransport(unit, field_units, run=run)
        self.run = run

    def check(self) -> None:
        self.t.check()

    def __call__(self, command: str, timeout: float = 30.0) -> tuple[int | None, str]:
        try:
            done = self.run(self.t.ssh(command), capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return None, "timed out"
        return done.returncode, (done.stdout or "") + (done.stderr or "")


class FakeRig:
    """The fake unit's rig: answers the commands above as card 12's Pi did. `back_after` tries before ssh answers
    again (None: never); `state` overrides `get` values (e.g. {"AUTO_BOOT": 1})."""

    def __init__(self, back_after: int | None = 1, state: dict | None = None):
        self.get = {"VIN": 4954, "VBAT": 3611, "VBAT_BOOT": 3150, "VIN_THRESHOLD": 4498, "AUTO_BOOT": 2,
                    "WAKE_TIME": 0, "PI_RUNNING": 1, "CFG_WRITE": 0, **(state or {})}
        self.boot, self.down, self.tries, self.back_after, self.calls = "2026-11-27 10:35:00", False, 0, back_after, []

    def check(self) -> None:
        pass

    def __call__(self, command: str, timeout: float = 30.0) -> tuple[int | None, str]:
        self.calls.append(command)
        if self.down:
            self.tries += 1
            if self.back_after is None or self.tries < self.back_after:
                return 255, "ssh: connect to host port 22: Operation timed out"
            self.down, self.boot, self.get["WAKE_TIME"] = False, "2026-11-28 12:15:12", 0
        if command == f"{CLI} get":
            return 0, "".join(f"{k} = {v}\n" for k, v in self.get.items())
        if command == f"{CLI} set wake_time {WAKE_MIN}":
            self.get["WAKE_TIME"] = WAKE_MIN
            return 0, ""
        if command == f"{CLI} get wake_time":
            return 0, f"{self.get['WAKE_TIME']}\n"
        if command == f"{CLI} get pi_running":
            return 0, f"{self.get['PI_RUNNING']}\n"
        if command == "uptime -s":
            return 0, self.boot + "\n"
        if command == "sudo shutdown -h now":
            self.down = True
            return 255, "Connection closed by remote host"
        if command.startswith("systemctl is-active"):
            return 0, "active\n" * len(SERVICES)
        if command == "ls /dev/serial/by-id":
            return 0, "usb-MicroPython_Pyboard_FAKE-if00\nusb-OpenMV_OpenMV_Camera_FAKE-if00\n"
        if command == "journalctl -k -b --no-pager":
            return 0, "fake kernel log\n"
        return 1, f"fake rig: unknown command {command!r}"


def _need(ok: bool, why: str) -> None:
    if not ok:
        raise BoardError(POWER_REFUSED, f"{why}: nothing was done (no wake time set, no shutdown)")


def power_cycle(ssh, data_dir, unit: Unit, folder: Path, sleep=time.sleep, clock=time.monotonic,
                emit=lambda msg: None, wait_s: float = WAIT_S, every_s: float = EVERY_S) -> dict:
    """The whole cycle; returns what the run records. Raises BoardError (power_refused before anything is done,
    no_answer when the Pi is not back) with what to do next."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    ssh.check()                                          # the field-unit check before any command

    def read(command: str, what: str) -> str:
        rc, out = ssh(command)
        if rc != 0:
            raise BoardError(NO_ANSWER, f"{what}: `{command}` failed on the Pi (exit {rc}): {out.strip()[-300:]}")
        return out

    got = read(f"{CLI} get", "before the cycle")
    boot_before = read("uptime -s", "before the cycle").strip()
    by_id_before = read("ls /dev/serial/by-id", "before the cycle")
    (folder / "power_before.txt").write_text(got + f"boot {boot_before}\n")
    (folder / "by_id_before.txt").write_text(by_id_before)      # names hold serials: kept here, never shown
    v = parse_get(got)
    _need(v.get("AUTO_BOOT") == 2, f"AUTO_BOOT is {v.get('AUTO_BOOT')}, not 2 (VBAT_SMART)")
    _need(v.get("VIN", 0) > v.get("VIN_THRESHOLD", 10 ** 9), f"VIN {v.get('VIN')} mV is not above VIN_THRESHOLD "
                                                             f"{v.get('VIN_THRESHOLD')} (no mains power)")
    _need(v.get("VBAT", 0) > v.get("VBAT_BOOT", 10 ** 9), f"VBAT {v.get('VBAT')} mV is not above VBAT_BOOT "
                                                          f"{v.get('VBAT_BOOT')}")
    _need(v.get("PI_RUNNING") == 1, f"PI_RUNNING is {v.get('PI_RUNNING')}, not 1")
    with riglog.change(data_dir, unit.name, "pi", f"set LiFePO4wered wake_time {WAKE_MIN} (not saved)",
                       "none needed: wake_time is not written to the UPS's flash (no cfg_write) and reads 0 after "
                       "the wake", fake=unit.fake):
        read(f"{CLI} set wake_time {WAKE_MIN}", "step 1")
        wake = read(f"{CLI} get wake_time", "step 1").strip()
        if wake != str(WAKE_MIN):
            raise BoardError(POWER_REFUSED, f"wake_time reads {wake!r} after the set, not {WAKE_MIN}: no shutdown "
                                            "was sent (the wake time may stay set until the UPS clears it)")
    emit(f"wake_time {WAKE_MIN} set; shutting the Pi down")
    with riglog.change(data_dir, unit.name, "pi", "shutdown -h for a power cycle",
                       "none needed: the Pi boots its own unchanged card; if it does not come back, the "
                       "LiFePO4wered's button (Nick)", fake=unit.fake):
        ssh("sudo shutdown -h now")                      # the link drops as it goes down: any exit is normal
        down_at = clock()
    tries, boot_after = [], None
    while clock() - down_at < wait_s:
        sleep(every_s)
        rc, out = ssh("uptime -s", timeout=20)
        tries.append({"after_s": round(clock() - down_at), "exit": rc})
        if rc == 0 and out.strip() and out.strip() != boot_before:
            boot_after = out.strip()
            break
        emit(f"waiting for the Pi: try {len(tries)}")
    (folder / "power_wait.txt").write_text("".join(f"try {i + 1} at {t['after_s']} s: exit {t['exit']}\n"
                                                   for i, t in enumerate(tries)))
    if boot_after is None:
        raise BoardError(NO_ANSWER, NOT_BACK)
    back_s = round(clock() - down_at)
    after = {"wake_time": read(f"{CLI} get wake_time", "after the cycle").strip(),
             "pi_running": read(f"{CLI} get pi_running", "after the cycle").strip()}
    rc, active = ssh("systemctl is-active " + " ".join(SERVICES))
    services = dict(zip(SERVICES, active.split()))
    by_id = read("ls /dev/serial/by-id", "after the cycle")
    (folder / "by_id_after.txt").write_text(by_id)
    (folder / "journal_k_b.txt").write_text(ssh("journalctl -k -b --no-pager")[1])
    (folder / "power_after.txt").write_text(f"boot {boot_after}\n" + "".join(f"{k} {v}\n" for k, v in after.items())
                                            + "".join(f"{k} {v}\n" for k, v in services.items()))
    cams = cameras(by_id)
    problems = ([f"wake_time reads {after['wake_time']}, not 0"] if after["wake_time"] != "0" else []) + \
               ([f"pi_running reads {after['pi_running']}, not 1"] if after["pi_running"] != "1" else []) + \
               [f"{s} is {services.get(s, 'not reported')}" for s in SERVICES if services.get(s) != "active"] + \
               ([f"cameras on by-id: {cams['ae3']} AE3, {cams['n6']} N6 (want 1 each)"]
                if (cams["ae3"], cams["n6"]) != (1, 1) else [])
    return {"boot_before": boot_before, "boot_after": boot_after, "back_s": back_s, "tries": len(tries),
            **after, "services": services, "cameras": cams, "problems": problems}
