"""The `ae3` board (S7 bite 5a; D82, D83, D84): the AE3 on the bench Pi's USB, through the bench agent, by the /flash
route; ROMFS0 (for files over the heap check) is bite 5b.

A load copies each model file to the agent's folder, then the agent copies it to the AE3's /flash as `nb_<name>.tflite`
only when the file is under the AE3's free heap (`gc.mem_free()` before the copy: `ml.Model` copies a /flash file into
the heap) and fits /flash; then its size and sha256 are computed on the board (a truncated file hangs the AE3), before
`ml.Model` ever opens it. Nothing else on /flash is written; a name already there is refused.

The way back is built in, as the N6's (D82c): any stop rule after a copy may have started, and the card's end, run
`restore()`: our files removed from /flash and checked gone (its own rig-log change), so /flash is as in the rig backup
(cameras/ae3/flash_pass1). Then `finish()` hard-resets the AE3 so its own main.py runs again (as D82d). A removal that
does not verify is the `restore_failed` stop rule.

The ROMFS0 route (S7 bite 5b, D82), `route="romfs0"`, for files the heap cannot take (a /rom model is memory-mapped,
not copied into the heap). As the N6's: one image built on the laptop, the AE3 backup's ROMFS0 entries (22, byte for
byte and in their order, at the AE3's model alignment 16) then ours, written with `dfu-util -a 6 -D` (alt 6 only:
never BOOT, never RECOVERY), read back (compared up to the image's length: the partition past it is not erased),
booted by a read of TOC (alt 4) with -R, `/rom` listed and checked. Only /rom files are written: each model must be
the AE3 step's /rom compile (bite 5b-i, `targets/ae3/rom/`, its sha256 in fit.json's `rom`). Any stop rule after the
write may have started, and the card's end, put the backup's ROMFS0 back (the backup file's first 25,165,824 bytes),
read back whole, booted, /rom equal to the backup's 22 entries: its own rig-log change. `use_rom` times models already
in /rom (the earlier work's stage1 files) with no write. Every dfu-util call is pinned by the AE3's DFU serial.

Builders and QE run this against the fake AE3 (tests/fake_ae3.py): a fake mpremote over a folder that stands for /flash,
and (bite 5b) a fake bootloader over a small ROMFS0.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from app.bench import riglog, romfs
from app.bench.board import LOAD_FAILED, NOT_LOADED, RESTORE_FAILED, BoardError, Model
from app.bench.n6_board import Backup, camera_infer, camera_several, check_input, clear_tiles, image_entries, rom_name
from app.bench.pi_board import PiBoard
from app.bench.transport import Transport
from app.bench.units import Unit

REMOVE_UNDO = "none needed: this removes our own nb_*.tflite files; /flash is then as in the rig backup"
# S7 bite 5b: the AE3's model area. OMV_ROMFS_PART0_LENGTH for the HP core (boards/OPENMV_AE3/board_config.h :141).
PARTITION = 0x01800000
# The rig backup of 2026-11-27 (never in git): the AE3's ROMFS0 read twice on the Pi, identical
# (cameras/SHA256SUMS_partitions.txt: 25,165,828 bytes, sha256 2f1af043…).
BACKUP = Path("~/NereusData/urchin_detector_pipeline/rig_backup/2026-11-27/cameras/ae3/dfu/ae3_ROMFS0.bin").expanduser()
BACKUP_SHA256 = "2f1af0437d71234b4210834b4d0914aad9b684e796b2d81c9d7a02b405ced57c"
IMAGE_NAME, BACKUP_NAME = "ae3_romfs0_ours.img", "ae3_romfs0_backup.img"     # in the agent's models/ folder
RESTORE_UNDO = "none needed: this writes the backup's own ROMFS0 back to the AE3 (the state before the bench work)"
WRITE_UNDO = ("write the backup's ROMFS0 back to the AE3 (the job's own restore, or RESTORE.md \"AE3: restore a "
              "partition\", alt ROMFS0), then delete ae3_*.img from the agent's models/")


def rom_file_checked(path: Path) -> str:
    """A model for the AE3's ROMFS0 must be the AE3 step's /rom compile (bite 5b-i): `targets/ae3/rom/<file>`, its sha256
    the one fit.json's `rom` records. Returns the sha256, or LOAD_FAILED saying why (nothing is sent)."""
    path = Path(path)
    fit = path.parent.parent / "fit.json"
    try:
        rec = json.loads(fit.read_text()).get("rom") or {}
    except (OSError, ValueError):
        rec = {}
    have = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
    if path.parent.name != "rom" or not rec.get("converts") or rec.get("sha256") != have:
        raise BoardError(LOAD_FAILED, f"{path} is not the AE3 step's /rom compile (targets/ae3/rom/, its sha256 in "
                                      "fit.json's rom): a /rom model is compiled with Vela's RTSS_HP_SRAM_OSPI config "
                                      "(bite 5b-i). Run its AE3 cell again on What runs where. Nothing was sent")
    return have


FLASH_STEM_MAX = 120          # the agent's FLASH_NAME: nb_ + 1 to 120 characters + .tflite


def flash_name(name: str) -> str:
    """Our file's name on the AE3's /flash: nb_ and the card's model name made safe, ending in .tflite. The prefix keeps
    it apart from every file the board already has (the backup's /flash holds 26). A name longer than the agent's
    120 characters (a model under a project's fit folder) keeps its last characters and a short hash of the whole name,
    so it stays unique and readable (S13: the deploy station's card names its file by its whole path)."""
    stem = rom_name(name)[:-len(".tflite")]
    if len(stem) > FLASH_STEM_MAX:
        tag = hashlib.sha256(name.encode()).hexdigest()[:8]
        stem = stem[-(FLASH_STEM_MAX - len(tag) - 1):].lstrip("._-") + "_" + tag
    return "nb_" + stem + ".tflite"


class AE3Board(PiBoard):
    kind = "ae3"

    def __init__(self, unit: Unit, data_dir, transport: Transport, one_exec: bool = False, route: str = "flash",
                 end_in_exec: bool = False, free_first: bool = False,
                 dfu_serial: str = "", backup: Path = BACKUP, backup_sha256: str = BACKUP_SHA256,
                 partition: int = PARTITION):
        super().__init__(unit, data_dir, transport, install=None)
        if route not in ("flash", "romfs0"):
            raise ValueError(f"the AE3's route is flash or romfs0, not {route!r}")
        self.route, self.dfu_serial = route, dfu_serial
        if end_in_exec and (route != "flash" or not one_exec):
            raise ValueError("the end in exec (the probe's Q3) is for an AE3 /flash card in one exec")
        self.end_in_exec = end_in_exec               # Q3: the last timing removes our files and resets, in its exec
        self.ended_in_exec = False                   # True once that removal is shown by the end stage's listing
        if free_first and (route != "flash" or not one_exec):
            raise ValueError("freeing the model first (the probe's Q2) is for an AE3 /flash card in one exec")
        self.free_first = free_first                 # Q2: each window's exec ends with del m; gc.collect()
        self.backup_path, self.backup_sha256, self.partition = Path(backup), backup_sha256, partition
        self.rom_names: dict[str, str] = {}          # bite 5b: model name -> its file in /rom
        self.romfs_on_board = False                  # True from the moment a ROMFS0 write may have started
        self.one_exec = one_exec                     # the hang probe (Lead call): every stage in one exec
        self.flash_names: dict[str, str] = {}        # model name -> its file on /flash
        self.image_io: dict = {}                     # D116a: each model path's tensors, asked once
        self.tiles_dir, self.run_tag = None, ""      # D116a: the run's RAM tile folder on the Pi, once made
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
        if self.route == "romfs0":
            return self._load_romfs(models)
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

    def _pinned(self, stop: str) -> None:
        if not self.dfu_serial:
            raise BoardError(stop, "no DFU serial for the bench AE3: set [bench] ae3_dfu_serial in config.local.toml "
                                   "(the rig backup's cameras/ae3/dfu_list.txt). Nothing was sent or written")

    def _backup(self) -> Backup:
        return Backup(self.backup_path, self.backup_sha256, self.partition, board="AE3",
                      model_align=romfs.AE3_MODEL_ALIGN)

    def _load_romfs(self, models: list[Model]) -> dict:
        """Our image (the backup's entries + ours, at 16) into ROMFS0 by the agent; a fault restores the backup."""
        self._pinned(LOAD_FAILED)
        for m in models:
            rom_file_checked(Path(m.path))
        backup = self._backup()
        ours = [romfs.Entry(rom_name(m.name), Path(m.path).read_bytes(), romfs.AE3_MODEL_ALIGN) for m in models]
        try:
            image = romfs.with_ours(backup.entries, ours, self.partition)
        except romfs.RomfsError as e:
            raise BoardError(LOAD_FAILED, f"the AE3's ROMFS0 image cannot be built: {e}. Nothing was sent") from None
        image_entries(image, self.partition, romfs.AE3_MODEL_ALIGN)       # decodes and re-encodes to itself
        rom = {**backup.rom, **{e.name: len(e.data) for e in ours}}
        local = self._stored(image)
        self.connect()
        self._backup_on_pi(backup)                   # the way back is on the Pi before the first write
        self.transport.put(local, IMAGE_NAME)
        sha = hashlib.sha256(image).hexdigest()
        names = {m.name: rom_name(m.name) for m in models}
        with riglog.change(self.data_dir, self.unit.name, self.kind,
                           f"write our ROMFS0 image to the AE3 (DFU alt 6; {', '.join(sorted(names.values()))})",
                           WRITE_UNDO, fake=self.unit.fake, sha256={IMAGE_NAME: sha}):
            try:
                done = self.transport.request("load", kind="ae3", route="romfs0", dfu_serial=self.dfu_serial,
                                              image=IMAGE_NAME, image_sha256=sha, image_len=len(image),
                                              backup=BACKUP_NAME, backup_sha256=backup.sha256, rom=rom,
                                              ours=sorted(names.values()))
            except BoardError as e:
                if e.detail.get("written", True):        # unknown (the agent ended, a timeout): restore anyway
                    self.romfs_on_board = self.image_on_board = True
                    self._restore_after(e)
                raise
        self.rom_names, self.romfs_on_board, self.image_on_board, self.reached = names, True, True, True
        return {**done, "route": "ROMFS0 (DFU alt 6)", "image_sha256": sha, "image_bytes": len(image),
                "image_path": str(local), "rom_names": names}

    def use_rom(self, names: list[str]) -> dict:
        """Time models already in the AE3's /rom (the earlier work's stage1 files), with no write: not a rig change."""
        info = self.info()
        rom = info.get("rom") or {}
        missing = [n for n in names if n not in rom]
        if missing:
            raise BoardError(NOT_LOADED, f"{', '.join(missing)} is not in the AE3's /rom (it lists {len(rom)}: "
                                         f"{', '.join(sorted(rom)) or 'nothing'}); nothing was written")
        self.rom_names = {n: n for n in names}
        return {"loaded": sorted(names), "route": "already in /rom (no write)", "rom": rom}

    def _backup_on_pi(self, backup: Backup) -> None:
        if self.transport.request("file_sha256", name=BACKUP_NAME)["sha256"] != backup.sha256:
            self.transport.put(self._stored(backup.partition), BACKUP_NAME)

    def _stored(self, data: bytes) -> Path:
        """One copy of each image in <data_dir>/bench/ae3_images/<sha256>.img (as D82e for the N6's)."""
        d = Path(self.data_dir) / "bench" / "ae3_images"
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"{hashlib.sha256(data).hexdigest()}.img"
        if not p.is_file() or p.stat().st_size != len(data):
            tmp = p.with_suffix(".tmp")
            tmp.write_bytes(data)
            os.replace(tmp, p)
        return p

    def sessions(self, k: int) -> list[dict]:
        """Q0/Q1: k short soft-resetting sessions (omv.board_type()), each with its seconds and exit code; a stall is
        NO_ANSWER with the rows so far in its detail (`sessions`). Not a rig change: nothing is written."""
        self.connect()
        try:
            return self.transport.request("sessions", kind="ae3", k=int(k))["sessions"]
        except BoardError as e:
            self._restore_after(e)
            raise

    def _time_and_end(self, name: str, n: int) -> dict:
        """Q3 (the session-hang probe): the card's last timing also removes our files and resets the AE3 inside its
        one exec (its own rig-log change); then the AE3 is asked again by a new session on a freshly booted board."""
        names = sorted(set(self.flash_names.values()))
        with riglog.change(self.data_dir, self.unit.name, self.kind,
                           f"remove {', '.join(names)} from the AE3's /flash inside the last timing exec, then "
                           "machine.reset()", REMOVE_UNDO, fake=self.unit.fake):
            try:
                t = self.transport.request("time", kind="ae3", flash_name=self.flash_names[name], n=n,
                                           one_exec=True, end_in_exec=True, remove=names, **({"each": True} if self.each_inference else {}))
                check_input(t)
            except BoardError as e:
                gone = e.detail.get("removed_in_exec") and not set(names) & set(e.detail.get("flash") or {})
                if gone:                                 # QE PR 156 nit 2: removed, then the board did not come back
                    self.flash_names, self.image_on_board, self.ended_in_exec = {}, False, True
                    self.restores.append({"removed": names, "flash": e.detail.get("flash"), "in_exec": True})
                    raise BoardError(e.stop, f"{e} Our files are gone (the end stage's listing); the way back is "
                                             "RESTORE.md's power cycle, no removal card", e.detail) from None
                self._restore_after(e)                   # the file may still be there: the removal as before
                raise
            listing = (t.get("end") or {}).get("flash", {})
            left = sorted(set(names) & set(listing))
            if left:
                raise BoardError(RESTORE_FAILED, f"the end in exec listed {', '.join(left)} still on the AE3's /flash")
        self.flash_names, self.image_on_board, self.reached, self.ended_in_exec = {}, False, True, True
        self.restores.append({"removed": names, "flash": listing, "in_exec": True})   # removed: asked, none left
        return t

    def clear_ours(self) -> dict:
        """D146: the nb_* files an earlier kept install left on /flash, listed in a fresh call and removed (a rig change,
        logged), so a new install or test starts from the rig backup's /flash. Nothing listed: no change."""
        if self.route == "romfs0":
            return {"cleared": []}
        self.connect()
        listed = self.transport.request("remove", kind="ae3", flash_names=[])
        left = sorted(n for n in listed["flash"] if n.startswith("nb_"))
        if not left:
            return {"cleared": []}
        with riglog.change(self.data_dir, self.unit.name, self.kind, f"remove {', '.join(left)} (left by a kept install) "
                           "from the AE3's /flash", REMOVE_UNDO, fake=self.unit.fake):
            done = self.transport.request("remove", kind="ae3", flash_names=left)
        still = sorted(n for n in done["flash"] if n in left)
        if still:
            raise BoardError(LOAD_FAILED, f"{', '.join(still)} could not be removed from the AE3's /flash: nothing loaded")
        return {"cleared": left}

    def end_listing(self) -> dict:
        """QE PR 156: after an end in exec, the card's end step lists /flash in a new session on the freshly booted AE3
        (Q3's check that it answers). A listing, not a change: no rig-log entry. Our files must not be in it."""
        self.connect()
        done = self.transport.request("remove", kind="ae3", flash_names=[])
        left = sorted(n for n in done["flash"] if n.startswith("nb_"))
        if left:
            raise BoardError(RESTORE_FAILED, f"the end step's listing still shows {', '.join(left)} on the AE3's /flash")
        return done["flash"]

    def _paths(self, names: list[str]) -> dict:
        """Each model's file on the AE3: in /rom (ours in ROMFS0, bite 5b), else ours on /flash."""
        missing = [k for k in names if k not in self.rom_names and k not in self.flash_names]
        if missing:
            raise BoardError(NOT_LOADED, f"{', '.join(missing)} not on the AE3: load them first")
        return {k: "/rom/" + self.rom_names[k] if k in self.rom_names else "/flash/" + self.flash_names[k]
                for k in names}

    def together(self, names: list[str], n: int) -> dict:
        return camera_several(self, "together", self._paths(names), n)

    def infer(self, name: str, tile) -> list:
        return camera_infer(self, name, [tile])[0]

    def infer_tiles(self, name: str, tiles: list) -> list[list]:
        return camera_infer(self, name, tiles)

    def clear_tiles(self) -> dict | None:
        return clear_tiles(self)

    def sequence(self, names: list[str], n: int) -> dict:
        return camera_several(self, "sequence", self._paths(names), n)

    def time(self, name: str, n: int, last: bool = False) -> dict:
        self.connect()
        if name in self.rom_names:                       # bite 5b: from /rom (ours in ROMFS0, or already there)
            try:
                t = self.transport.request("time", kind="ae3", rom_name=self.rom_names[name], n=n,
                                           one_exec=self.one_exec, **({"each": True} if self.each_inference else {}))
                check_input(t)
                return t
            except BoardError as e:
                self._restore_after(e)
                raise
        if name not in self.flash_names:
            raise BoardError(NOT_LOADED, f"{name} is not on the AE3's /flash: load it first")
        if last and self.end_in_exec:
            return self._time_and_end(name, n)
        try:
            t = self.transport.request("time", kind="ae3", flash_name=self.flash_names[name], n=n,
                                       one_exec=self.one_exec, **({"free_first": True} if self.free_first else {}),
                                       **({"each": True} if self.each_inference else {}))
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
            way = ("putting the backup's ROMFS0 back" if self.route == "romfs0"
                   else "removing our files from the AE3's /flash")
            e.args = (f"{e} — and then {way} did not verify: {r}",)
            return
        e.args = ((f"{e} — the AE3's ROMFS0 was then put back from the backup: read back identical "
                   f"({done['readback_sha256'][:16]}…), /rom lists its {len(done['rom'])} entries")
                  if self.route == "romfs0" else
                  f"{e} — our files were then removed from the AE3's /flash ({', '.join(done['removed'])})",)

    def restore(self) -> dict:
        """Our files off /flash, each checked gone (a rig change); on the ROMFS0 route the backup's ROMFS0 back."""
        if self.route == "romfs0":
            if not self.romfs_on_board:              # nothing was written (e.g. models already in /rom): no rig change
                self.rom_names, self.reached = {}, True
                return {"restored": False, "note": "nothing was written to ROMFS0"}
            return self._restore_romfs()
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

    def restore_backup(self) -> dict:
        """An AE3 restore-only card (bite 5b-ii-b; QE 12's must-carry before the first ROMFS0 card): the backup's ROMFS0
        written to alt 6, read back, booted, /rom listed, whatever the board holds now. Its own rig-log change."""
        if self.route != "romfs0":
            raise ValueError("an AE3 restore-only card goes by the ROMFS0 route")
        return self._restore_romfs()

    def _restore_romfs(self) -> dict:
        """The backup's ROMFS0 written to alt 6, read back whole, booted, /rom equal to its 22 entries (a rig change)."""
        self._pinned(RESTORE_FAILED)
        try:
            backup = self._backup()
        except BoardError as e:
            raise BoardError(RESTORE_FAILED, str(e)) from None
        with riglog.change(self.data_dir, self.unit.name, self.kind, "restore the AE3's ROMFS0 from the backup "
                           "(DFU alt 6)", RESTORE_UNDO, fake=self.unit.fake, sha256={BACKUP_NAME: backup.sha256}):
            try:
                if self.transport.proc is None or self.transport.proc.poll() is not None:
                    self.hello = None                    # never started, or ended (a fault): start it for the restore
                    self.connect()
                self._backup_on_pi(backup)
                done = self.transport.request("restore", kind="ae3", dfu_serial=self.dfu_serial, backup=BACKUP_NAME,
                                              backup_sha256=backup.sha256, rom=backup.rom, length=len(backup.partition))
            except BoardError as r:
                raise BoardError(RESTORE_FAILED, str(r)) from None
        done = {**done, "target": "the backup", "target_sha256": backup.sha256}
        self.romfs_on_board = self.image_on_board = False
        self.rom_names, self.reached = {}, True
        self.restores.append(done)
        return done

    def finish(self) -> dict:
        """The card's last step, after the removal: a hard reset so the AE3's own main.py runs again (as D82d)."""
        self.connect()
        done = self.transport.request("hard_reset", kind="ae3")
        self.finished = done
        return done

