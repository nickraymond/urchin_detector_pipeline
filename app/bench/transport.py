"""How the laptop reaches the bench agent (S7 bite 3, D81): a child process that speaks JSON lines.

    LocalTransport   the agent as a child process on the laptop, in a scratch folder: the "fake transport" every
                     test, builder and QE uses. Nothing leaves the laptop.
    SshTransport     `ssh <alias> python3 <folder>/bench_agent.py <folder>` and `scp` for files, for a bench unit
                     listed under [bench]. Builders and QE never open one (SPEC constraint 9); only the rig test
                     session does, through the app, after QE has reviewed its card.

Before an SshTransport starts, the host that `ssh -G <alias>` resolves the alias to is checked against field_units
too (QE PR 98 nit 5): an alias that names a bench unit but points at a field unit is refused. `ssh -G` only prints
ssh's configuration; it opens no connection.

A request after which the agent is silent for `timeout_s` (60 s, D84) is the "no_answer" stop rule. A long timing
window is not silence: the agent writes an "alive" line every few seconds, and each one restarts the 60 s.
"""

from __future__ import annotations

import copy
import itertools
import json
import queue
import tempfile
import shutil
import subprocess
import sys
import threading
from pathlib import Path

from app.bench.agent.bench_agent import INSTALLS, file_name, sha256
from app.bench.board import BAD_ANSWER, NO_ANSWER, BoardError
from app.bench.units import Refused, Unit, _is_field

AGENT = Path(__file__).resolve().parent / "agent" / "bench_agent.py"
AGENT_FILES = [AGENT, *(AGENT.parent / s["requirements"] for s in INSTALLS.values())]   # what goes in the agent's folder
REMOTE_FOLDER = "urchin_bench"            # the agent's folder in the bench Pi's home directory
TIMEOUT_S = 60.0


class Transport:
    """One agent process. request() sends one op and returns its answer; a refusal comes back as BoardError."""

    proc: subprocess.Popen | None = None
    timeout_s = TIMEOUT_S
    log: Path | None = None           # the agent's stderr goes here (agent.log in the run folder), never a pipe

    def argv(self) -> list[str]:
        raise NotImplementedError

    def put(self, local: Path, name: str) -> None:
        """Copy a file into the agent's models/ folder."""
        raise NotImplementedError

    system_python = "python3"

    def with_python(self, python: str) -> "Transport":
        """The same link, starting the agent with another Python (the system's for an install, a runtime's venv)."""
        other = copy.copy(self)
        other.python, other.proc = python, None
        return other

    def venv_python(self, venv: str) -> str:
        raise NotImplementedError

    def agent_current(self) -> bool:
        """True when the agent's folder already holds this laptop's agent and pin files."""
        raise NotImplementedError

    def start(self) -> dict:
        self.log = Path(self.log or Path(tempfile.mkdtemp(prefix="bench-agent-")) / "agent.log")   # never the checkout
        self.log.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log, "a", encoding="utf-8") as err:    # a runtime that warns a lot cannot fill a pipe and block
            self.proc = subprocess.Popen(self.argv(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=err, text=True, bufsize=1)
        self._ids = itertools.count(1)
        # One reader thread owns stdout and hands over whole lines: waiting on the pipe and then reading a buffered
        # stream lost an answer that arrived in the same chunk as an alive line (QE PR 119).
        self._lines: queue.Queue = queue.Queue()
        threading.Thread(target=self._read_lines, args=(self.proc.stdout, self._lines), daemon=True).start()
        return self.request("hello")

    @staticmethod
    def _read_lines(stream, lines: queue.Queue) -> None:
        for line in stream:
            lines.put(line)
        lines.put(None)                                    # the agent's stdout closed

    def request(self, op: str, **body) -> dict:
        if self.proc is None or self.proc.poll() is not None:
            raise BoardError(NO_ANSWER, f"the bench agent is not running ({self.where()}); start it again")
        rid = next(self._ids)
        self.proc.stdin.write(json.dumps({"id": rid, "op": op, **body}) + "\n")
        self.proc.stdin.flush()
        while True:
            line = self._readline()
            if line is None:                          # QE PR 119 nit 3: the agent ended; say so, with its log
                err = self.log_tail().strip()
                raise BoardError(NO_ANSWER, f"the bench agent ended before it answered {op!r} ({self.where()})"
                                            f"{': ' + err[-300:] if err else ''}")
            if not line:
                raise BoardError(NO_ANSWER, f"no answer from the bench agent to {op!r} within {self.timeout_s:g} s "
                                            f"({self.where()})")
            try:
                answer = json.loads(line)
                if not isinstance(answer, dict):
                    raise ValueError
            except ValueError:
                raise BoardError(BAD_ANSWER, f"the bench agent printed a line that is not its answer to {op!r}: "
                                             f"{line.strip()[:200]!r} ({self.where()})") from None
            if isinstance(answer.get("id"), int) and answer["id"] < rid:
                continue                              # QE PR 119 nit 2: a late line from an earlier request
            if not (answer.get("alive") and answer.get("id") == rid):
                break                                 # an "alive" line restarts the wait; anything else is the answer
        if answer.get("id") != rid:
            raise BoardError(NO_ANSWER, f"the bench agent answered request {answer.get('id')}, not {rid}")
        if answer.get("usb_resets"):                  # D126 (card 62): kept until the step's record takes them
            self.__dict__.setdefault("_usb_resets", []).extend(answer["usb_resets"])
        if not answer.get("ok"):
            raise BoardError(answer.get("stop") or NO_ANSWER, answer.get("error") or "the agent refused",
                             detail={k: v for k, v in answer.items() if k not in ("id", "ok", "stop", "error")})
        return {k: v for k, v in answer.items() if k not in ("id", "ok")}

    def take_usb_resets(self) -> list:
        """D126: the board USB resets the agent reported since the last call (each once), for the step's own record
        (lead 8, card 62: an image step's reset reached only agent.log)."""
        return self.__dict__.pop("_usb_resets", [])

    def _readline(self) -> str | None:
        """The next whole line; "" after timeout_s of silence; None when the agent's stdout has closed."""
        try:
            line = self._lines.get(timeout=self.timeout_s)
        except queue.Empty:
            return ""
        if line is None:
            self._lines.put(None)                          # stays closed for any later read
        return line

    def close(self) -> None:
        if self.proc and self.proc.poll() is None:
            try:
                self.request("bye")
            except BoardError:
                pass
            try:
                self.proc.wait(5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None

    def log_tail(self) -> str:
        try:
            return Path(self.log).read_text(errors="replace")[-300:]
        except (OSError, TypeError):
            return ""

    def where(self) -> str:
        raise NotImplementedError


class LocalTransport(Transport):
    """The agent on the laptop, in `folder`, with `python` (any Python 3; the app's own by default)."""

    def __init__(self, folder: Path, runtime: str = "fake", python: str = sys.executable, timeout_s: float = TIMEOUT_S,
                 extra: tuple[str, ...] = (), log: Path | None = None):
        """extra: more agent options (tests: --alive-s, --fake-ms; the fake N6's --mpremote, --dfu-util, --ports)."""
        self.folder, self.runtime, self.python, self.timeout_s = Path(folder), runtime, python, timeout_s
        self.log = Path(log) if log else self.folder / "agent.log"
        self.extra = tuple(extra)                     # tests: --alive-s, --fake-ms

    def argv(self) -> list[str]:
        return [self.python, str(AGENT), str(self.folder), "--runtime", self.runtime, *self.extra]

    def put(self, local: Path, name: str) -> None:
        (self.folder / "models").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(local, self.folder / "models" / file_name(name))

    @property
    def system_python(self) -> str:
        return sys.executable

    def install(self) -> None:
        """The pin files into the local folder (the agent itself runs from the repository)."""
        (self.folder / "models").mkdir(parents=True, exist_ok=True)
        for f in AGENT_FILES[1:]:
            shutil.copyfile(f, self.folder / f.name)

    def agent_current(self) -> bool:
        return all((self.folder / f.name).is_file() and sha256(self.folder / f.name) == sha256(f) for f in AGENT_FILES[1:])

    def venv_python(self, venv: str) -> str:
        return str(self.folder / venv / "bin" / "python")

    def where(self) -> str:
        return f"local agent in {self.folder}"


def resolved_host(alias: str, run=subprocess.run) -> str:
    """The hostname ssh would connect to for `alias` (`ssh -G` prints the configuration; no connection)."""
    done = run(["ssh", "-G", alias], capture_output=True, text=True, timeout=10)
    if done.returncode != 0:
        raise Refused(f"ssh could not read its configuration for {alias!r}: {done.stderr.strip()[-200:]}. "
                      "Fix: check the alias in ~/.ssh/config.")
    for line in done.stdout.splitlines():
        key, _, value = line.partition(" ")
        if key.lower() == "hostname" and value.strip():
            return value.strip()
    raise Refused(f"ssh -G {alias} names no hostname; the unit is not used.")


COPY_BYTES_PER_S = 100_000            # the slowest copy allowed to the bench Pi (its Wi-Fi); a 24 MiB image: about 5 min


def copy_limit(size: int) -> float:
    """How long one scp may take: the usual 60 s plus the file at COPY_BYTES_PER_S (QE PR 123: 60 s flat was too short
    for the N6's 24 MiB backup)."""
    return TIMEOUT_S + size / COPY_BYTES_PER_S


class SshTransport(Transport):
    """The agent on a bench Pi, for a listed unit (a `Unit` from `Bench.unit`, never a bare alias: QE PR 108).
    `check()` must pass before anything runs; start(), install() and put() call it."""

    def __init__(self, unit: Unit, field_units: frozenset[str], runtime: str = "litert", run=subprocess.run,
                 timeout_s: float = TIMEOUT_S, log: Path | None = None, python: str = "python3"):
        if not isinstance(unit, Unit) or unit.fake or not unit.ssh_host:
            raise Refused("an ssh link is made only for a bench unit listed under [bench]")
        self.unit, self.alias, self.field_units, self.runtime, self.run, self.timeout_s = (
            unit, unit.ssh_host, field_units, runtime, run, timeout_s)
        self.log = Path(log) if log else None
        self.python = python

    def check(self) -> str:
        host = resolved_host(self.alias, self.run)
        if _is_field(self.unit.name, self.field_units) or _is_field(self.alias, self.field_units) or \
                _is_field(host, self.field_units):
            raise Refused(f"the ssh alias {self.alias!r} resolves to {host!r}, a field unit: the app never touches "
                          "field units (SPEC constraint 9). Fix: point the alias at the bench Pi.")
        return host

    def ssh(self, *command: str) -> list[str]:
        return ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", self.alias, *command]

    def argv(self) -> list[str]:
        return self.ssh(self.python, f"{REMOTE_FOLDER}/bench_agent.py", REMOTE_FOLDER, "--runtime", self.runtime)

    def start(self) -> dict:
        self.check()
        return super().start()

    def install(self) -> None:
        """Copy the agent into its folder on the Pi (a rig change: PiBoard logs it)."""
        self.check()
        self._run(self.ssh("mkdir", "-p", f"{REMOTE_FOLDER}/models"), "make the agent's folder")
        for f in AGENT_FILES:
            self._run(["scp", "-q", "-o", "BatchMode=yes", str(f), f"{self.alias}:{REMOTE_FOLDER}/{f.name}"],
                      f"copy {f.name}")

    def agent_current(self) -> bool:
        """`sha256sum` of the agent's files on the Pi against this laptop's (reads only)."""
        self.check()
        done = self.run(self.ssh("sha256sum", *(f"{REMOTE_FOLDER}/{f.name}" for f in AGENT_FILES)),
                        capture_output=True, text=True, timeout=self.timeout_s)
        have = {Path(line.split()[-1]).name: line.split()[0] for line in done.stdout.splitlines() if line.strip()}
        return all(have.get(f.name) == sha256(f) for f in AGENT_FILES)

    def venv_python(self, venv: str) -> str:
        return f"{REMOTE_FOLDER}/{venv}/bin/python"

    def put(self, local: Path, name: str) -> None:
        self.check()
        self._run(["scp", "-q", "-o", "BatchMode=yes", str(local), f"{self.alias}:{REMOTE_FOLDER}/models/{file_name(name)}"],
                  f"copy {file_name(name)}", copy_limit(Path(local).stat().st_size))

    def _run(self, argv: list[str], what: str, limit_s: float | None = None) -> None:
        limit_s = limit_s or self.timeout_s
        try:
            done = self.run(argv, capture_output=True, text=True, timeout=limit_s)
        except subprocess.TimeoutExpired:          # QE PR 123: a slow copy is a stop rule, not a crash
            raise BoardError(NO_ANSWER, f"could not {what} on {self.alias} within {limit_s:g} s: check the Pi's "
                                        "network, then run the card again") from None
        if done.returncode != 0:
            raise BoardError(NO_ANSWER, f"could not {what} on {self.alias}: {done.stderr.strip()[-300:]}")

    def where(self) -> str:
        return f"{self.alias}:~/{REMOTE_FOLDER}"
