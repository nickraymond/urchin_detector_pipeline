"""Station setup on the Deploy page (Nick, 2026-12-08: "yes please" to finding the Pi 5 station and its boards so he
never edits config.local.toml).

Find: the hosts to look at are the bench units already listed and this computer's online Linux Tailscale peers, each
as "pi@<name>" (the user the rig uses). A field unit is never looked at: a name or ssh target in [bench] field_units
is left out before any connection, and without a field_units list nothing is looked at (SPEC constraint 9). A look is
read only: one ssh command that prints the Pi's model and the names in /dev/serial/by-id, counted as boards (an N6's
name holds "Pyboard", an AE3's "OpenMV_Camera", bench_agent.py); the names hold serials and are never shown or kept.

Use: writes the station into config.local.toml as [bench.units.<name>] (ssh_host, cameras), first among the units so
it is the station (D139), after a copy of the file is kept as config.local.toml.bak. The file is read back and
checked before the page says so; a check that fails puts the copy back.

URCHIN_FAKE_STATIONS=1 in the environment (review copies and tests only) answers Find with one made-up station and
connects to nothing."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from app.bench import units

TAILSCALE = ("/Applications/Tailscale.app/Contents/MacOS/Tailscale", "tailscale")
N6_NAME, AE3_NAME = "Pyboard", "OpenMV_Camera"
FAKE_ROW = {"host": "pi@station-demo", "board": "Raspberry Pi 5", "n6": 1, "ae3": 1, "error": ""}
LOOK = "tr -d '\\0' < /proc/device-tree/model; echo; ls /dev/serial/by-id 2>/dev/null"


class SetupError(RuntimeError):
    pass


def fake() -> bool:
    return os.environ.get("URCHIN_FAKE_STATIONS") == "1"


def _raw(cfg) -> dict:
    try:
        with open(cfg.path, "rb") as f:
            return tomllib.load(f)
    except (OSError, tomllib.TOMLDecodeError):
        return {}


def has_field_list(cfg) -> bool:
    bench = _raw(cfg).get("bench")
    return isinstance(bench, dict) and isinstance(bench.get("field_units"), list)


def _first(host: str) -> str:
    return units._key(host).split(".", 1)[0]


def peers(run=subprocess.run) -> list[str]:
    """Online Linux peers of this computer's tailnet, by host name; [] when Tailscale is not there."""
    for exe in TAILSCALE:
        try:
            done = run([exe, "status", "--json"], capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.SubprocessError):
            continue
        if done.returncode == 0:
            try:
                data = json.loads(done.stdout)
            except ValueError:
                return []
            return sorted({p.get("HostName", "") for p in (data.get("Peer") or {}).values()
                           if p.get("Online") and str(p.get("OS", "")).lower() == "linux" and p.get("HostName")})
    return []


def candidates(cfg, run=subprocess.run) -> list[str]:
    """ssh targets to look at: the listed units' first, then tailnet peers as pi@<name>; never a field unit."""
    seen, out = set(), []
    for u in cfg.bench.units.values():
        seen.add(_first(u.ssh_host))
        out.append(u.ssh_host)
    for name in peers(run):
        host = f"pi@{name}"
        if _first(host) not in seen and not units._is_field(host, cfg.bench.field_units):
            seen.add(_first(host))
            out.append(host)
    return [h for h in out if not units._is_field(h, cfg.bench.field_units)]


def parse_look(text: str) -> dict:
    lines = [ln.strip() for ln in text.splitlines()]
    model = lines[0] if lines else ""
    names = {re.sub(r"-if\d\d.*$", "", n) for n in lines[1:] if n}
    return {"board": model.replace(" Model B", "").split(" Rev ")[0] or "unknown",
            "n6": sum(N6_NAME in n for n in names), "ae3": sum(AE3_NAME in n for n in names)}


def look(cfg, host: str, run=subprocess.run) -> dict:
    """One read-only look at a host: {"host", "board", "n6", "ae3", "error"}."""
    row = {"host": host, "board": "", "n6": 0, "ae3": 0, "error": ""}
    try:
        target = units.Unit(_first(host) or "station", host)
        from app.bench.transport import resolved_host
        real = resolved_host(host, run)
        if units._is_field(host, cfg.bench.field_units) or units._is_field(real, cfg.bench.field_units):
            row["error"] = "field unit"
            return row
        done = run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", target.ssh_host, LOOK],
                   capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError, units.Refused) as e:
        row["error"] = "no answer" if isinstance(e, subprocess.TimeoutExpired) else "cannot reach"
        return row
    if done.returncode not in (0, 2) or not done.stdout.strip():   # ls exits 2 when no board is plugged in
        row["error"] = "no answer"
        return row
    row.update(parse_look(done.stdout))
    return row


def find(cfg, run=subprocess.run) -> list[dict]:
    """Every candidate's look, the ones with a board first. Raises SetupError when it must not look."""
    if fake():
        return [dict(FAKE_ROW)]
    if not has_field_list(cfg):
        raise SetupError("Add the field-unit list to the settings first: no station is looked for without it.")
    hosts = candidates(cfg, run)
    with ThreadPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(lambda h: look(cfg, h, run), hosts))
    return sorted(rows, key=lambda r: (bool(r["error"]), -(r["n6"] + r["ae3"])))


def _blocks(text: str) -> tuple[str, list[tuple[str, str]], str]:
    """(text before the first [bench.units.*] table, [(unit name, its text with sub-tables)], text after them)."""
    lines = text.splitlines(keepends=True)
    head = re.compile(r"^\s*\[bench\.units\.([A-Za-z0-9_.-]+?)(\.n6_base)?\]\s*$")
    other = re.compile(r"^\s*\[")
    before, blocks, after, cur = [], [], [], None
    for ln in lines:
        m = head.match(ln)
        if m and not m[2]:
            cur = [m[1], [ln]]
            blocks.append(cur)
        elif m and cur is not None and m[1] == cur[0]:
            cur[1].append(ln)
        elif other.match(ln) and cur is not None:
            cur = None
            after.append(ln)
        elif cur is not None:
            cur[1].append(ln)
        elif blocks:
            after.append(ln)
        else:
            before.append(ln)
    return "".join(before), [(n, "".join(b)) for n, b in blocks], "".join(after)


def save(cfg, host: str, cameras: list[str]) -> str:
    """Write host as the station with these cameras; returns the unit's name."""
    host = (host or "").strip()
    cams = [c for c in units.CAMERA_KINDS if c in cameras]
    if not host or not re.match(r"^[A-Za-z0-9_.@:-]+$", host):
        raise SetupError("Pick a station.")
    if not cams:
        raise SetupError("No OpenMV board answers on that station.")
    if not fake() and not has_field_list(cfg):
        raise SetupError("Add the field-unit list to the settings first: no station is saved without it.")
    if units._is_field(host, cfg.bench.field_units):
        raise SetupError(f"{host} is a field unit.")
    text = Path(cfg.path).read_text(encoding="utf-8")
    if "[bench]" not in text:
        if not fake():
            raise SetupError("Add the field-unit list to the settings first: no station is saved without it.")
        text = text.rstrip("\n") + "\n\n[bench]\nfield_units = []\n"
    before, blocks, after = _blocks(text)
    name = next((n for n, _ in blocks if _first(cfg.bench.units[n].ssh_host if n in cfg.bench.units else "")
                 == _first(host)), "")
    if name:
        body = next(b for n, b in blocks if n == name)
        line = f"cameras = {json.dumps(cams)}\n"
        body = re.sub(r"(?m)^cameras\s*=.*\n?", line, body, count=1) if re.search(r"(?m)^cameras\s*=", body) \
            else body.replace("\n", "\n" + line, 1)
        blocks = [(name, body)] + [(n, b) for n, b in blocks if n != name]
    else:
        base = re.sub(r"[^A-Za-z0-9_.-]", "-", _first(host)) or "station"
        name, k = base, 2
        while any(n == name for n, _ in blocks) or name == units.FAKE:
            name, k = f"{base}-{k}", k + 1
        body = f"[bench.units.{name}]\nssh_host = {json.dumps(host)}\ncameras = {json.dumps(cams)}\n\n"
        blocks = [(name, body)] + blocks
    if before and not before.endswith("\n"):
        before += "\n"
    new = before + "".join(b if b.endswith("\n") else b + "\n" for _, b in blocks) + after
    path = Path(cfg.path)
    shutil.copy2(path, path.with_name(path.name + ".bak"))
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".config-", suffix=".toml")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(new)
    os.replace(tmp, path)
    try:                                       # read it back: the unit is there, first, with these cameras
        with open(path, "rb") as f:
            bench = units.parse(tomllib.load(f).get("bench"))
        u = bench.units[name]
        assert list(bench.units)[0] == name and list(u.cameras) == cams and u.ssh_host == host
    except Exception as e:                     # noqa: BLE001 - put the copy back, whatever went wrong
        shutil.copy2(path.with_name(path.name + ".bak"), path)
        raise SetupError(f"The settings could not be saved ({type(e).__name__}); they are as they were.") from None
    return name
