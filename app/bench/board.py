"""The `Board` interface (D81) and the fake board every test, builder and QE uses (SPEC constraint 9).

A board is one of three kinds: `pi` (the bench Pi itself), `n6`, `ae3`. Its five operations:

    info()                      kind, firmware, free memory, model area size
    load(model)                 put one model file on the board (a rig change: logged before and after)
    load_several(models)        put several on the board together (one model area image / one process)
    time(name, n)               one timing window (D83): 2 warm-ups, then n inferences; returns at least n,
                                warmups, ms_mean, ms_min, ms_max, mem_before_load, mem_after_load, mem_after
                                (free memory in bytes; the bench job reads these, QE PR 108)
    reset()                     back to a known state (a soft reset; no rig change)

Several models on one camera (S7 bite 6; spec "More than one model at once"), on models already loaded (stored):
    together(names, n)          one script: every named model in memory at once, each timed n times; the peak memory
                                taken; `no_room` when they do not fit together (not a fault: the card goes on below)
    sequence(names, n)          one script: each model in turn loaded, run n times and unloaded, the whole sequence
                                timed on the board; `no_room` when even one alone does not fit
The real boards' scripts are S7 bite 6b (the agent's `op_together` / `op_sequence` on the Pi; TOGETHER_STAGES and
SEQUENCE_STAGES in one exec on the N6 and the AE3). A board that has neither answers `not_built`.

A failure is a BoardError whose `stop` names the test card's stop rule (D84). The real kinds come with
bites 3 (pi, `pi_board.py`), 4 (n6, `n6_board.py`) and 5 (ae3, `ae3_board.py`: /flash in 5a, ROMFS0 in 5b).
"""

from __future__ import annotations

import hashlib
import random
import time
from dataclasses import dataclass
from pathlib import Path

from app.bench import riglog
from app.bench.units import Refused, Unit

KINDS = ("pi", "n6", "ae3")
WARMUPS = 2                               # D83
NO_ANSWER, READBACK, LOAD_FAILED, NOT_LOADED = "no_answer", "readback_differs", "load_failed", "not_loaded"
# from the bench agent (S7 bite 3b): a line that is not JSON, free memory under the floor, a route not built yet
BAD_ANSWER, LOW_MEMORY, NOT_BUILT = "bad_answer", "low_memory", "not_built"
NO_ROOM = "no_room"                       # S7 bite 6: the models do not fit in memory together (an answer, not a fault)


# the N6 (S7 bite 4b): the built-in restore of ROMFS0 from the backup did not verify
RESTORE_FAILED = "restore_failed"
NOT_STOCK = "not_stock"                   # D229: an N6 that is not positively the stock firmware: nothing was written
INPUT_DIFFERS = "input_differs"           # D83a: the N6's input image is not the laptop's
# the N6's timing in stages (after card 6): the board reset itself mid-stage; a board-side statement failed
BOARD_RESET, SCRIPT_FAILED = "board_reset", "script_failed"


class BoardError(Exception):

    def __init__(self, stop: str, message: str, detail: dict | None = None):
        super().__init__(message)
        self.stop, self.detail = stop, dict(detail or {})


@dataclass(frozen=True)
class Model:
    name: str
    path: Path

    def sha256(self) -> str:
        return hashlib.sha256(Path(self.path).read_bytes()).hexdigest()


class Board:
    """What the bench job calls. Subclasses do the board work; this class writes the rig log."""

    kind: str
    unit: Unit
    data_dir: Path
    each_inference = False      # lead 6: each inference's time kept and returned (`ms_each`); set by open_board

    def info(self) -> dict:
        raise NotImplementedError

    def load(self, model: Model) -> dict:
        return self.load_several([model])

    def load_several(self, models: list[Model]) -> dict:
        names = ", ".join(m.name for m in models)
        files = {m.name: m.sha256() for m in models}
        with riglog.change(self.data_dir, self.unit.name, self.kind, f"load {names}",
                           self._undo(), fake=self.unit.fake, sha256=files):
            return self._load(models, files)

    def clear_ours(self) -> dict:
        """D146: our own files an earlier kept install left on the board, removed before a load. The N6 needs none: a
        load writes the whole model area from the base."""
        return {"cleared": []}

    def time(self, name: str, n: int) -> dict:
        raise NotImplementedError

    def reset(self) -> None:
        raise NotImplementedError

    def together(self, names: list[str], n: int) -> dict:
        raise BoardError(NOT_BUILT, f"this {self.kind} board has no script for several models together")

    def sequence(self, names: list[str], n: int) -> dict:
        raise BoardError(NOT_BUILT, f"this {self.kind} board has no script for several models one after the other")

    def infer(self, name: str, tile) -> list:
        """D116: one prepared tile (canvas x canvas x 3 uint8 RGB) through a loaded model; the raw output tensors as
        the board returns them (numpy arrays). Each board's route comes with its own bite."""
        raise BoardError(NOT_BUILT, f"this {self.kind} board cannot run real images yet (D116)")

    def infer_tiles(self, name: str, tiles: list) -> list[list]:
        """D116: every tile of one image, in order (the images stage calls this). One `infer` per tile here; a camera
        runs all of an image's tiles in one exec (D116a)."""
        return [self.infer(name, t) for t in tiles]

    def _undo(self) -> str:
        return {"pi": "delete the model files from the agent's folder on the Pi",
                "n6": "write the backup's ROMFS0 partition back (DFU alt 3: the job's own restore, or RESTORE.md "
                      "\"N6: restore a partition\"), then delete n6_*.img from ~/urchin_bench/models on the Pi",
                "ae3": "remove our nb_*.tflite files from the AE3's /flash (the job's own end step, or `mpremote rm "
                       ":/flash/<name>` on the Pi); nothing else on /flash is written (the ROMFS0 route is bite 5b)"}[self.kind]

    def _load(self, models: list[Model], files: dict) -> dict:
        raise NotImplementedError


class FakeBoard(Board):
    """No hardware. Timings are seeded and repeatable; memory and failures are set by the test.

    ms:      base ms per inference per model name (default 10.0); windows vary by up to `jitter` of it
    fail:    {"load" | "time" | "info" | "reset": stop} to raise BoardError with that stop rule
    fail_at: the time() call number (1, 2, ...) at which "time" fails, when set; earlier calls work
    delay_s: seconds each time() call takes (tests of Pause and Cancel)
    heap:    bytes of memory the models may take (S7 bite 6); None: any number fit together
    no_room_at: the together() call number (1, 2, ...) from which they no longer fit together, when set (QE 13)
    load_ms, unload_ms: what one model's load and unload take in a sequence (S7 bite 6)
    slow:    {every: k, ms: x}: every k-th inference of a window takes x ms (QE 13's card 40: a few slow inferences)
    """

    def __init__(self, unit: Unit, kind: str, data_dir, ms: dict | None = None, jitter: float = 0.05,
                 mem_free: int = 4_090_000, model_bytes: int = 1_000_000, fail: dict | None = None, seed: int = 0,
                 fail_at: int = 0, delay_s: float = 0.0, heap: int | None = None, load_ms: float = 40.0,
                 unload_ms: float = 2.0, no_room_at: int = 0, slow: dict | None = None, outputs=None):
        if not unit.fake:
            raise ValueError("FakeBoard runs only on the fake unit")
        if kind not in unit.kinds:
            raise ValueError(f"no {kind} board on unit {unit.name}")
        self.unit, self.kind, self.data_dir = unit, kind, Path(data_dir)
        self.ms, self.jitter, self.mem_free, self.model_bytes = ms or {}, jitter, mem_free, model_bytes
        self.fail, self.rng = dict(fail or {}), random.Random(seed)
        self.fail_at, self.delay_s, self.timed = fail_at, delay_s, 0
        self.heap, self.load_ms, self.unload_ms, self.no_room_at, self.togethers = heap, load_ms, unload_ms, no_room_at, 0
        self.loaded: dict[str, str] = {}
        self.slow = dict(slow or {})
        self.calls: list[str] = []
        self.image_on_board, self.restores = False, []    # the N6's model area (bite 4b), pretended
        self.reached = False                               # the board answered once (as N6Board)
        # D116: infer() gives `outputs(name, tile)` when a test sets it (e.g. a laptop interpreter), else seeded arrays
        self.outputs = outputs

    def _maybe_fail(self, op: str) -> None:
        self.calls.append(op)
        if op == "time":
            self.timed += 1
            if self.fail_at and self.timed < self.fail_at:
                return
        if op in self.fail and self.fail[op] == "plain_error":     # tests: a fault that is not a BoardError
            raise RuntimeError(f"fake {self.kind} board: {op} raised a plain error as asked")
        if op in self.fail:
            stage = ({"stage_failed": 4, "stage_name": "ml.Model", "last_stage": 3}     # as N6Board's stages say it
                     if self.fail[op] == BOARD_RESET else {})
            raise BoardError(self.fail[op], f"fake {self.kind} board: {op} failed ({self.fail[op]}) as asked", stage)

    def info(self) -> dict:
        self._maybe_fail("info")
        self.reached = True
        return {"kind": self.kind, "firmware": "fake 1.0", "mem_free": self.mem_free,
                "model_area_bytes": 0 if self.kind == "pi" else 0x01800000, "fake": True}

    def infer(self, name: str, tile) -> list:
        import hashlib

        import numpy as np
        self._maybe_fail("infer")
        if name not in self.loaded:
            raise BoardError(NOT_LOADED, f"fake {self.kind} board: {name} is not loaded")
        if self.outputs:
            return [np.asarray(o) for o in self.outputs(name, tile)]
        seed = int.from_bytes(hashlib.sha256(np.ascontiguousarray(tile).tobytes()).digest()[:8], "little")
        return [np.random.default_rng(seed).integers(-128, 128, (1, 6, 32, 32), dtype=np.int8)]

    tiles_dir, run_tag = None, ""

    def infer_tiles(self, name: str, tiles: list) -> list[list]:
        """As a camera (D116a): the run's RAM tile folder is made once, logged as the real one, before the tiles."""
        if self.kind in ("n6", "ae3") and not self.tiles_dir:
            with riglog.change(self.data_dir, self.unit.name, "pi", f"make the RAM tile folder urchin_tiles_{self.run_tag}"
                               " (D116a)", "delete it from the Pi's /dev/shm (or /tmp); a reboot clears it too", fake=True):
                self.tiles_dir = f"/dev/shm/urchin_tiles_{self.run_tag}"
        return [self.infer(name, t) for t in tiles]

    def clear_tiles(self) -> dict | None:
        """The fake camera's tile folder removed, logged as the real one (fail={"clear_tiles": ...} to make it fail)."""
        if not self.tiles_dir:
            return None
        with riglog.change(self.data_dir, self.unit.name, "pi", f"remove the RAM tile folder urchin_tiles_{self.run_tag}"
                           " (D116a)", "none needed: this removes the card's own tile folder", fake=True):
            self._maybe_fail("clear_tiles")
            done, self.tiles_dir = {"dir": self.tiles_dir, "removed": True, "left": False, "fake": True}, None
        return done

    def _load(self, models, files) -> dict:
        self._maybe_fail("load")
        self.loaded = dict(files)
        self.image_on_board = self.kind in ("n6", "ae3")       # the AE3: our files on /flash (bite 5a)
        return {"loaded": sorted(files), "route": "fake", "mem_free": self.mem_free - self.model_bytes * len(files)}

    def time(self, name: str, n: int) -> dict:
        self._maybe_fail("time")
        if name not in self.loaded:
            raise BoardError(NOT_LOADED, f"{name} is not loaded on the fake {self.kind} board")
        if n < 1:
            raise ValueError("a window needs at least one inference")
        if self.delay_s:
            time.sleep(self.delay_s)
        base = float(self.ms.get(name, 10.0))
        each = [base * (1 + self.rng.uniform(-self.jitter, self.jitter)) for _ in range(n)]
        if self.slow:
            each = [float(self.slow["ms"]) if (i + 1) % int(self.slow["every"]) == 0 else x for i, x in enumerate(each)]
        after_load = self.mem_free - self.model_bytes * len(self.loaded)
        return {"n": n, "warmups": WARMUPS, "ms_mean": sum(each) / n, "ms_min": min(each), "ms_max": max(each),
                "mem_before_load": self.mem_free, "mem_after_load": after_load, "mem_after": after_load,
                **({"ms_each": each} if self.each_inference else {})}

    def reset(self) -> None:
        self._maybe_fail("reset")
        self.loaded = {}

    def _window(self, name: str, n: int) -> dict:
        if name not in self.loaded:
            raise BoardError(NOT_LOADED, f"{name} is not loaded on the fake {self.kind} board")
        base = float(self.ms.get(name, 10.0))
        each = [base * (1 + self.rng.uniform(-self.jitter, self.jitter)) for _ in range(n)]
        return {"ms_mean": sum(each) / n, "ms_min": min(each), "ms_max": max(each)}

    def _room(self, k: int, what: str) -> None:
        if self.heap is not None and self.model_bytes * k > self.heap:
            raise BoardError(NO_ROOM, f"fake {self.kind} board: {what} take {self.model_bytes * k} B, "
                                      f"{self.heap} B free for models")

    def together(self, names: list[str], n: int) -> dict:
        self._maybe_fail("together")
        self.togethers += 1
        if self.no_room_at and self.togethers >= self.no_room_at:
            raise BoardError(NO_ROOM, f"fake {self.kind} board: no room together from call {self.no_room_at} on")
        self._room(len(names), f"{len(names)} models together")
        taken = self.model_bytes * len(names)
        return {"n": n, "warmups": WARMUPS, "models": {m: self._window(m, n) for m in names},
                "mem_before": self.mem_free, "mem_low": self.mem_free - taken, "peak_bytes": taken}

    def sequence(self, names: list[str], n: int) -> dict:
        self._maybe_fail("sequence")
        self._room(1, "one model alone")
        steps = [{"model": m, "load_ms": self.load_ms, **self._window(m, n), "unload_ms": self.unload_ms}
                 for m in names]
        total = sum(s["load_ms"] + (WARMUPS + n) * s["ms_mean"] + s["unload_ms"] for s in steps)
        return {"n": n, "warmups": WARMUPS, "ms_total": total, "steps": steps, "mem_before": self.mem_free,
                "mem_low": self.mem_free - self.model_bytes, "peak_bytes": self.model_bytes}

    def finish(self) -> dict:
        """The fake camera's end-of-card hard reset (fail={"finish": ...} to make it fail)."""
        if self.kind not in ("n6", "ae3"):
            raise ValueError("only a camera ends a card with a hard reset")
        self._maybe_fail("finish")
        return {"hard_reset": True, "fake": True}

    def use_rom(self, names: list[str]) -> dict:
        """The fake N6's models already in /rom: timed with no write (fail={"load": ...} as for a load)."""
        self._maybe_fail("load")
        self.reached = True
        self.loaded = {n: "rom" for n in names}
        return {"loaded": sorted(names), "route": "already in /rom (no write)", "fake": True}

    def load_image(self, path, sha256: str, names: list[str]) -> dict:
        """The fake N6's whole-image write (D82f; fail={"load": ...} as for a load), logged as the real one."""
        if self.kind != "n6":
            raise ValueError("only the N6 takes a whole ROMFS0 image")
        with riglog.change(self.data_dir, self.unit.name, self.kind, f"write the ROMFS0 image {Path(path).name}",
                           self._undo(), fake=True, sha256={Path(path).name: sha256}):
            self._maybe_fail("load")
            self.reached, self.image_on_board = True, True
            self.loaded = {n: "image" for n in names}
        return {"loaded": sorted(names), "route": "fake", "readback_sha256": sha256, "rom": {n: 1 for n in names},
                "fake": True}

    def restore(self) -> dict:
        """The fake N6's "ROMFS0 back from the backup", or the fake AE3's "our files off /flash" (fail={"restore": ...}
        to make it fail), logged as the real ones."""
        if self.kind not in ("n6", "ae3"):
            raise ValueError("only a camera has something to put back")
        what, undo = (("restore ROMFS0 from the backup (DFU alt 3)", "none needed: this writes the backup's own ROMFS0 back")
                      if self.kind == "n6" else ("remove our files from the AE3's /flash",
                                                 "none needed: this removes our own nb_*.tflite files"))
        with riglog.change(self.data_dir, self.unit.name, self.kind, what, undo, fake=True):
            try:
                self._maybe_fail("restore")
            except BoardError as e:                    # as N6Board.restore: any failure is restore_failed
                raise BoardError(RESTORE_FAILED, str(e)) from None
        done = ({"restored": True, "readback_sha256": "f" * 64, "rom": {"fake.tflite": 1}, "fake": True}
                if self.kind == "n6" else {"removed": sorted(self.loaded), "flash": {}, "fake": True})
        self.image_on_board, self.loaded = False, {}
        self.restores.append(done)
        return done

    def restore_backup(self) -> dict:
        """The fake AE3's restore-only card (bite 5b-ii-b): "the backup's ROMFS0 back", logged as the real one."""
        if self.kind != "ae3":
            raise ValueError("restore_backup is the AE3's restore-only card")
        with riglog.change(self.data_dir, self.unit.name, self.kind, "restore the AE3's ROMFS0 from the backup "
                           "(DFU alt 6)", "none needed: this writes the backup's own ROMFS0 back", fake=True):
            try:
                self._maybe_fail("restore")
            except BoardError as e:
                raise BoardError(RESTORE_FAILED, str(e)) from None
        done = {"restored": True, "readback_sha256": "f" * 64, "rom": {"fake.tflite": 1}, "fake": True,
                "target": "the backup"}
        self.image_on_board, self.loaded = False, {}
        self.restores.append(done)
        return done


def open_board(unit: Unit, kind: str, data_dir, bench=None, log_dir=None, each_inference: bool = False, **options) -> Board:
    """The board to run on (`_open_board`), set to keep each inference's time when the card asks (lead 6)."""
    board = _open_board(unit, kind, data_dir, bench=bench, log_dir=log_dir, **options)
    board.each_inference = bool(each_inference)
    return board


def _open_board(unit: Unit, kind: str, data_dir, bench=None, log_dir=None, threads: int = 1, runtime: str = "litert",
               csi_first: bool = False, restore_to: str = "stock", one_exec: bool = False, end_in_exec: bool = False,
               free_first: bool = False, ae3_route: str = "flash",
               **fake) -> Board:
    """The board to run on. The fake unit gets a FakeBoard. A real unit's Pi gets a PiBoard over ssh (S7 bite 3b),
    built only from a unit `bench.unit()` returns again here; so are its cameras (the N6, bite 4b; the AE3, bite 5a)."""
    if kind not in KINDS:
        raise ValueError(f"unknown board kind {kind!r}; kinds are {', '.join(KINDS)}")
    if unit.fake:
        return FakeBoard(unit, kind, data_dir, **fake)
    if fake:
        raise Refused("fake settings are for the fake unit only")
    if kind in ("pi", "n6", "ae3"):
        if bench is None or bench.unit(unit.name) != unit:
            raise Refused(f"{unit.name} was not given by [bench]; a real unit is only used as [bench] lists it")
        if kind not in unit.kinds:
            raise Refused(f"[bench] lists no {kind} on unit {unit.name}")
        from app.bench.transport import SshTransport
        log = Path(log_dir or data_dir) / "agent.log"
        if kind == "ae3":                 # S7 bite 5a: the /flash route; bite 5b-ii-b: ROMFS0, pinned by its DFU serial
            from app.bench.ae3_board import AE3Board
            if ae3_route == "romfs0" and not bench.ae3_dfu_serial:
                raise Refused("the AE3's ROMFS0 route needs the bench AE3's DFU serial: set [bench] ae3_dfu_serial in "
                              "config.local.toml (the rig backup's cameras/ae3/dfu_list.txt); nothing is written to an "
                              "unpinned AE3")
            return AE3Board(unit, data_dir, SshTransport(unit, bench.field_units, log=log), one_exec=one_exec,
                            route=ae3_route, dfu_serial=bench.ae3_dfu_serial if ae3_route == "romfs0" else "",
                            end_in_exec=end_in_exec, free_first=free_first)
        if kind == "n6":                  # S7 bite 4b: the agent runs with the system python3 (no runtime needed)
            from app.bench.n6_board import N6Board
            if not bench.n6_dfu_serial:
                raise Refused("the N6 route needs the bench N6's DFU serial: set [bench] n6_dfu_serial in "
                              "config.local.toml (the rig backup's cameras/n6/dfu_list.txt); nothing is written to an "
                              "unpinned N6")
            # S7 (card 37; Lead call, lead 6): a unit with its own N6 base builds on it and ends on exactly it;
            # without one, the rig's base and D82g's stock end as before
            base = unit.n6_base
            own = {"backup": Path(base.path), "backup_sha256": base.sha256, "restore_to": "backup",
                   "base_label": f"{unit.name}'s own N6 base ({base.firmware}, {Path(base.path).name})",
                   "base_firmware": base.firmware} if base else {
                "restore_to": restore_to}   # D82g: stock by default; a restore-only card may name the backup
            return N6Board(unit, data_dir, SshTransport(unit, bench.field_units, log=log), work_dir=log_dir or data_dir,
                           dfu_serial=bench.n6_dfu_serial, csi_first=csi_first, one_exec=one_exec, **own)
        from app.bench.pi_board import PiBoard
        return PiBoard(unit, data_dir, SshTransport(unit, bench.field_units, runtime=runtime, log=log), threads=threads,
                       install=runtime)                   # the runtime's own environment (D89; ONNX Runtime: bite 3)
