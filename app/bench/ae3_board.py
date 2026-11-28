"""The `ae3` board (S7 bite 5a; D82, D83, D84): the AE3 on the bench Pi's USB, through the bench agent, by the /flash
route. ROMFS0 (for files over the heap check) is bite 5b.

A load copies each model file to the agent's folder, then the agent copies it to the AE3's /flash as `nb_<name>.tflite`
only when the file is under the AE3's free heap (`gc.mem_free()` before the copy: `ml.Model` copies a /flash file into
the heap) and fits /flash; then its size and sha256 are computed on the board (a truncated file hangs the AE3), before
`ml.Model` ever opens it. Nothing else on /flash is written; a name already there is refused.

The way back is built in, as the N6's (D82c): any stop rule after a copy may have started, and the card's end, run
`restore()`: our files removed from /flash and checked gone (its own rig-log change), so /flash is as in the rig backup
(cameras/ae3/flash_pass1). Then `finish()` hard-resets the AE3 so its own main.py runs again (as D82d). A removal that
does not verify is the `restore_failed` stop rule.

Builders and QE run this against the fake AE3 (tests/fake_ae3.py): a fake mpremote over a folder that stands for /flash.
"""

from __future__ import annotations

from pathlib import Path

from app.bench import riglog
from app.bench.board import LOAD_FAILED, NOT_LOADED, RESTORE_FAILED, BoardError, Model
from app.bench.n6_board import check_input, rom_name
from app.bench.pi_board import PiBoard
from app.bench.transport import Transport
from app.bench.units import Unit

REMOVE_UNDO = "none needed: this removes our own nb_*.tflite files; /flash is then as in the rig backup"


def flash_name(name: str) -> str:
    """Our file's name on the AE3's /flash: nb_ and the card's model name made safe, ending in .tflite. The prefix keeps
    it apart from every file the board already has (the backup's /flash holds 26)."""
    return "nb_" + rom_name(name)


class AE3Board(PiBoard):
    kind = "ae3"

    def __init__(self, unit: Unit, data_dir, transport: Transport, one_exec: bool = False):
        super().__init__(unit, data_dir, transport, install=None)
        self.one_exec = one_exec                     # the hang probe (Lead call): every stage in one exec
        self.flash_names: dict[str, str] = {}        # model name -> its file on /flash
        self.image_on_board = False      # (the worker's name for it) True from a copy's start until removal verifies
        self.reached = False             # the AE3 answered: only then the card ends with a reset
        self.restores: list[dict] = []

    def connect(self) -> dict:
        if self.hello is None:
            if not self.transport.agent_current():
                self.install_agent()
            self.hello = self.transport.start()
        return self.hello

    def info(self) -> dict:
        self.connect()
        info = self.transport.request("info", kind="ae3")
        self.reached = True
        return {**info, "agent": self.hello}

    def _load(self, models: list[Model], files: dict) -> dict:
        names = {m.name: flash_name(m.name) for m in models}
        if len(set(names.values())) != len(names):
            raise BoardError(LOAD_FAILED, f"two models get the same /flash name ({names}): nothing was sent")
        self.connect()
        done = []
        for m in models:
            self.transport.put(Path(m.path), m.name)
            try:
                got = self.transport.request("load", kind="ae3", file=m.name, sha256=files[m.name],
                                             flash_name=names[m.name])
            except BoardError as e:
                if e.detail.get("written", True):        # unknown (the agent ended, a timeout): remove anyway
                    self.flash_names[m.name] = names[m.name]
                    self.image_on_board = True
                self._restore_after(e)
                raise
            self.flash_names[m.name] = names[m.name]
            self.image_on_board = self.reached = True
            done.append(got)
        return {"loaded": sorted(names), "route": "/flash", "flash": {d["flash_name"]: d["bytes"] for d in done},
                "heap_free": done[0].get("heap_free") if done else None,
                "board_sha256": {d["flash_name"]: d["board_sha256"] for d in done}}

    def time(self, name: str, n: int) -> dict:
        self.connect()
        if name not in self.flash_names:
            raise BoardError(NOT_LOADED, f"{name} is not on the AE3's /flash: load it first")
        try:
            t = self.transport.request("time", kind="ae3", flash_name=self.flash_names[name], n=n,
                                       one_exec=self.one_exec)
            check_input(t)                               # D83a on every camera
            return t
        except BoardError as e:
            self._restore_after(e)
            raise

    def reset(self) -> None:
        self.connect()
        try:
            self.transport.request("reset", kind="ae3")
        except BoardError as e:
            self._restore_after(e)
            raise

    def _restore_after(self, e: BoardError) -> None:
        if not self.image_on_board:
            return
        try:
            done = self.restore()
        except BoardError as r:
            e.stop = RESTORE_FAILED
            e.args = (f"{e} — and then removing our files from the AE3's /flash did not verify: {r}",)
            return
        e.args = (f"{e} — our files were then removed from the AE3's /flash ({', '.join(done['removed'])})",)

    def restore(self) -> dict:
        """Our files off /flash, each checked gone (a rig change)."""
        names = sorted(set(self.flash_names.values()))
        with riglog.change(self.data_dir, self.unit.name, self.kind,
                           f"remove {', '.join(names) or 'nothing'} from the AE3's /flash", REMOVE_UNDO,
                           fake=self.unit.fake):
            try:
                if self.transport.proc is None or self.transport.proc.poll() is not None:
                    self.hello = None                    # the agent ended (a fault): start it for the removal
                    self.connect()
                done = self.transport.request("remove", kind="ae3", flash_names=names)
            except BoardError as r:
                raise BoardError(RESTORE_FAILED, str(r)) from None
        self.image_on_board, self.flash_names, self.reached = False, {}, True
        self.restores.append(done)
        return done

    def finish(self) -> dict:
        """The card's last step, after the removal: a hard reset so the AE3's own main.py runs again (as D82d)."""
        self.connect()
        done = self.transport.request("hard_reset", kind="ae3")
        self.finished = done
        return done

