"""Bench units (D81, SPEC constraint 9). They are listed only in config.local.toml, never in git:

    [bench]
    field_units = ["<a field unit's name>"]     # refused by name, always
    [bench.units.<unit name>]
    ssh_host = "<alias in ~/.ssh/config>"
    cameras = ["n6", "ae3"]                     # which camera kinds hang on that Pi's USB
    [bench.units.<unit name>.n6_base]           # optional: this unit's own N6 ROMFS0 base (else the rig's)
    path = "<its alt 3 read-back>"; sha256 = "<64 hex>"; firmware = "<e.g. v5.0.0>"

With no [bench] table only the fake board exists. A unit that is not listed, or whose name or ssh host
is a field unit (compared case-blind, without user@ or :port), is refused with a reason. A [bench] table with
no field_units or a mistyped key uses no unit at all. Nothing here ever opens a connection."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

FAKE = "fake"                      # the one unit that always exists: FakeBoard, for builders and QE
CAMERA_KINDS = ("n6", "ae3")
NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


class Refused(Exception):
    """A unit the app must not touch. The message says why and what to change."""


@dataclass(frozen=True)
class N6Base:
    """A unit's own N6 ROMFS0 base (S7, card 37; Lead call, lead 6): the dfu-util read-back of its alt 3 (the
    partition plus dfu-util's 4 padding bytes), its sha256 and the firmware it goes with. The N6 route builds our image
    on its entries and its end step writes exactly it back. A unit without one keeps the rig's base (n6_board.BACKUP,
    and OpenMV v5.0.1's stock image at the end, D82g)."""
    path: str
    sha256: str
    firmware: str

    def record(self) -> dict:
        return {"path": self.path, "sha256": self.sha256, "firmware": self.firmware}


@dataclass(frozen=True)
class Unit:
    name: str
    ssh_host: str = ""
    cameras: tuple[str, ...] = ()
    n6_base: N6Base | None = None

    @property
    def fake(self) -> bool:
        return self.name == FAKE

    @property
    def kinds(self) -> tuple[str, ...]:
        """The boards on this unit: the Pi itself, then its cameras."""
        return ("pi", *self.cameras)


@dataclass
class Bench:
    units: dict[str, Unit] = field(default_factory=dict)
    field_units: frozenset[str] = frozenset()   # the refusal set: each entry in its full and short form
    field_count: int = 0                         # entries as written (QE PR 98 nit 1)
    problems: list[str] = field(default_factory=list)   # shown on the page; a bad entry is left out
    n6_dfu_serial: str = ""                     # the bench N6's bootloader serial (SPEC: never in git); "" = no N6 writes
    ae3_dfu_serial: str = ""                    # the bench AE3's (bite 5b-ii-b); "" = no AE3 ROMFS0 writes
    meters: dict = field(default_factory=dict)  # unit name -> meter.MeterConfig (S7 bite 7, D86); none = not measured

    def unit(self, name: str) -> Unit:
        """The unit to run on, or Refused. The fake unit always exists and touches nothing."""
        if name == FAKE:
            return Unit(FAKE, cameras=CAMERA_KINDS)
        if _is_field(name, self.field_units):
            raise Refused(f"{name} is a field unit: the app never touches field units (SPEC constraint 9).")
        if name not in self.units:
            listed = ", ".join(sorted(self.units)) or "none"
            raise Refused(f"{name} is not a bench unit listed under [bench] in config.local.toml "
                          f"(listed: {listed}). Only the fake board can be used until a unit is listed.")
        return self.units[name]

    def names(self) -> list[str]:
        return [FAKE, *sorted(self.units)]


BENCH_KEYS = {"field_units", "units", "n6_dfu_serial", "ae3_dfu_serial", "meters"}
SERIAL = re.compile(r"^[0-9A-Fa-f]{8,64}$")
UNIT_KEYS = {"ssh_host", "cameras", "n6_base"}
BASE_KEYS = {"path", "sha256", "firmware"}
SHA256 = re.compile(r"^[0-9a-f]{64}$")


def _key(name: str) -> str:
    """How names are compared with field_units: case-blind, no user@, no :port, and the first label of a
    dotted host name also counts ("pi@Field-Pi.local:22" is checked as "field-pi.local" and "field-pi")."""
    host = name.strip().rsplit("@", 1)[-1].split(":", 1)[0].strip().lower()
    return host


def _is_field(name: str, field_units: frozenset[str]) -> bool:
    k = _key(name)
    return k in field_units or k.split(".", 1)[0] in field_units


def parse(raw) -> Bench:
    """The [bench] table as read from config.local.toml (None when absent). When it is present, anything
    that could weaken the field-unit refusal (no field_units, a mistyped key) leaves every unit out."""
    bench = Bench()
    if raw is None:
        return bench
    if not isinstance(raw, dict):
        bench.problems.append("[bench] in config.local.toml must be a table; no bench unit is used.")
        return bench
    unknown = sorted(set(raw) - BENCH_KEYS)
    if unknown:
        bench.problems.append(f"[bench] has unknown key(s) {', '.join(unknown)} (known: field_units, units, "
                              "n6_dfu_serial, ae3_dfu_serial, meters); "
                              "no bench unit is used until it is fixed.")
        return bench
    if "field_units" not in raw:
        bench.problems.append('[bench] has no field_units list; no bench unit is used until it has one '
                              '(write field_units = [] only if there is no field unit at all).')
        return bench
    fields = raw["field_units"]
    if not isinstance(fields, list) or not all(isinstance(f, str) for f in fields):
        # Without a trustworthy refusal list no real unit is safe to use.
        bench.problems.append("[bench] field_units must be a list of names; no bench unit is used until it is fixed.")
        return bench
    # Each entry counts by its full form and by its first label, so "field-pi.local" also refuses "field-pi".
    bench.field_units = frozenset(k for f in fields if f.strip() for k in (_key(f), _key(f).split(".", 1)[0]))
    bench.field_count = len({_key(f) for f in fields if f.strip()})
    for cam, what in (("n6", "the N6 route"), ("ae3", "the AE3's ROMFS0 route")):
        serial = raw.get(f"{cam}_dfu_serial", "")
        if isinstance(serial, str) and SERIAL.match(serial.strip()):
            setattr(bench, f"{cam}_dfu_serial", serial.strip())
        elif serial != "":
            bench.problems.append(f"[bench] {cam}_dfu_serial must be the {cam.upper()}'s DFU serial (hex digits, from "
                                  f"the rig backup's cameras/{cam}/dfu_list.txt); {what} writes nothing until it is "
                                  "fixed.")
    units = raw.get("units", {})
    if not isinstance(units, dict):
        bench.problems.append("[bench.units] must be a table of units; none is used.")
        return bench
    for name, body in units.items():
        why = _problem(name, body, bench.field_units)
        if why:
            bench.problems.append(f"Bench unit {name!r} left out: {why}")
            continue
        base = body.get("n6_base")
        bench.units[name] = Unit(name, body["ssh_host"].strip(), tuple(body.get("cameras", [])),
                                 N6Base(str(Path(base["path"].strip()).expanduser()), base["sha256"].strip(),
                                        base["firmware"].strip()) if base else None)
    from app.bench import meter                 # S7 bite 7 (D86): optional, per unit; a bad entry is left out
    bench.meters, problems = meter.parse(raw.get("meters"), set(bench.units), FAKE)
    bench.problems.extend(problems)
    return bench


def _problem(name, body, field_units) -> str:
    if name.lower() == FAKE:
        return f'"{FAKE}" is the fake board\'s name; pick another.'
    if not NAME.match(name):
        return "a name is letters, digits, '.', '_' or '-'."
    if not isinstance(body, dict):
        return "it must be a table with ssh_host and cameras."
    unknown = sorted(set(body) - UNIT_KEYS)
    if unknown:
        return f"unknown key(s) {', '.join(unknown)} (known: ssh_host, cameras, n6_base)."
    host = body.get("ssh_host")
    if not isinstance(host, str) or not host.strip():
        return "it has no ssh_host (an alias from ~/.ssh/config)."
    if _is_field(name, field_units) or _is_field(host, field_units):
        return "it is listed in field_units; the app never touches field units."
    cams = body.get("cameras", [])
    if not isinstance(cams, list) or any(c not in CAMERA_KINDS for c in cams) or len(set(cams)) != len(cams):
        return f"cameras must be a list of {', '.join(CAMERA_KINDS)}, each at most once."
    if "n6_base" in body:
        base = body["n6_base"]
        if "n6" not in cams:
            return "n6_base is for a unit with an N6 in its cameras."
        if not isinstance(base, dict) or set(base) != BASE_KEYS or not all(isinstance(v, str) and v.strip()
                                                                           for v in base.values()):
            return ("n6_base must be a table with path (the N6's ROMFS0 read-back), sha256 (its 64 lowercase hex "
                    "digits) and firmware (e.g. \"v5.0.0\"), each given.")
        if not SHA256.match(base["sha256"].strip()):
            return "n6_base sha256 must be 64 lowercase hex digits (the read-back file's, as recorded with it)."
        repo = Path(__file__).resolve().parents[2]                 # QE 14 nit: never a 24 MiB read-back in git
        if Path(base["path"].strip()).expanduser().resolve().is_relative_to(repo):
            return f"n6_base path must be outside the repository ({repo}): the read-back stays in the data folders."
    return ""
