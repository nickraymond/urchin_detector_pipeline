"""The `n6` board (S7 bite 4b; D82, D82a, D83, D84): the N6 on the bench Pi's USB, through the bench agent.

The N6 loads models only from its model area, ROMFS0 (24 MiB), and an image replaces the whole partition. So a load
builds one image on the laptop: the entries of the image the card ends with, byte for byte and in their order, then
ours (D82a, `romfs.with_ours`): OpenMV v5.0.1's stock image for a card that ends on stock (D82g, a real unit's
default; Lead call, lead 2, after P2), the rig backup's for one that ends on the backup. The agent writes it with `dfu-util -a 3 -D` (alt 3 only; alt 0 is never written),
reads it back (compare capped at the image's length), boots the board and checks the `/rom` listing.

The way back is built in: any stop rule from a load that had started writing, from a timing window or from a reset
runs `restore()` before the error reaches the job: the backup's partition (the backup file's first 25,165,824 bytes;
its last 4 are dfu-util's read padding) written to alt 3, read back whole, booted, `/rom` equal to the backup's 10
entries. The restore is its own rig-log change. A restore that does not verify is the `restore_failed` stop rule.

Builders and QE run this against the fake N6 (tests/fake_n6.py): fake mpremote and dfu-util over a small partition.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

from app.bench import riglog, romfs
from app.bench.agent.bench_agent import SEED, file_name, synthetic_bytes
from app.bench.board import INPUT_DIFFERS, LOAD_FAILED, NO_ROOM, NOT_LOADED, NOT_STOCK, RESTORE_FAILED, BoardError, Model
from app.bench.pi_board import PiBoard
from app.bench.transport import Transport
from app.bench.units import Unit

PARTITION = 0x01800000            # OMV_ROMFS_PART0_LENGTH (boards/OPENMV_N6/board_config.h), 25,165,824 bytes
DFU_PAD = 4                       # dfu-util 0.11's read appends 4 bytes past the partition (RESTORE.md, gap 4)
# The rig backup of 2026-11-27 (never in git): its ROMFS0 file, read twice on the Pi and identical
# (cameras/n6/dfu/n6_dfu_run.log: 25,165,828 bytes, sha256 dbffa6d2…).
BACKUP = Path("~/NereusData/urchin_detector_pipeline/rig_backup/2026-11-27/cameras/n6/dfu/n6_ROMFS0.bin").expanduser()
BACKUP_SHA256 = "dbffa6d2ee0474c7229c6e65e0af0339dd9da5d756abda995805b5551f7268d3"
# The bench N6's bootloader serial pins every dfu-util call. It is a unit's serial, so it lives only in
# config.local.toml ([bench] n6_dfu_serial, from the backup's cameras/n6/dfu_list.txt), never in git (SPEC).
IMAGE_NAME, BACKUP_NAME = "n6_romfs0_ours.img", "n6_romfs0_backup.img"     # in the agent's models/ folder
STOCK_NAME = "n6_romfs0_stock.img"
RESTORE_UNDO = "none needed: this writes the backup's own ROMFS0 back (the state before the bench work)"
# D82g (Lead call, lead 2, 2026-11-28: Nick wants the N6 on stock): every N6 card ends with OpenMV v5.0.1's own
# romfs0.img in ROMFS0 (firmware_v5.0.1.zip, OPENMV_N6/romfs0.img; 12,577,076 bytes, 17 entries), from the data folder.
# The rig backup's ROMFS0 (the October state) stays the way back to before the bench work.
STOCK = Path("bench/firmware/v5.0.1/romfs0.img")          # under the data folder
STOCK_SHA256 = "16a4e3bc86dbd1f45faa199d65d59d4a12af7260ff66939e7e14871ecc6985f1"
STOCK_UNDO = ("the rig backup's ROMFS0 (the October state, cameras/n6/dfu/n6_ROMFS0.bin) is the way back to before: "
              "RESTORE.md \"N6: restore a partition\"")


def rom_name(name: str) -> str:
    """Our file's name in /rom: the card's model name (S6's `<arch key>`) made safe, ending in .tflite (as
    OpenMV's own models do, so `default_align` gives it 32)."""
    base = file_name(name)
    return base if base.endswith(".tflite") else base + ".tflite"


def image_entries(raw: bytes, partition: int = PARTITION, model_align: int = romfs.N6_MODEL_ALIGN) -> list:
    """A whole ROMFS0 image's entries, or LOAD_FAILED: it must fit the model area and re-encode to itself (D82f,
    as D82a's known-good check for the backup)."""
    if len(raw) > partition:
        raise BoardError(LOAD_FAILED, f"the image is {len(raw):,} bytes, more than the model area's {partition:,}: "
                                      "nothing was sent")
    try:
        entries, length = romfs.decode(raw, model_align)
    except romfs.RomfsError as e:
        raise BoardError(LOAD_FAILED, f"the image is not a ROMFS image ({e}): nothing was sent") from None
    if not entries or romfs.encode(entries) != raw[:length]:
        raise BoardError(LOAD_FAILED, "re-encoding the image's entries does not give the image back byte for byte: "
                                      "nothing was sent")
    return entries


def check_input(t: dict) -> None:
    """D83a (Lead call, lead 2): the window counts only if the board's input image is the laptop's, byte for byte."""
    try:
        h, w, c = (int(v) for v in t["input_shape"][-3:])
    except (KeyError, TypeError, ValueError):
        raise BoardError(INPUT_DIFFERS, f"the N6's answer names no input shape ({t.get('input_shape')!r}): the window "
                                        "is not counted") from None
    want = hashlib.sha256(synthetic_bytes(w, h, c, SEED)).hexdigest()
    if t.get("input_sha256") != want:
        raise BoardError(INPUT_DIFFERS, f"the N6's input image ({h}x{w}x{c}, {t.get('input_bytes')} bytes) has sha256 "
                                        f"{str(t.get('input_sha256'))[:16]}…, the laptop's from seed {SEED} "
                                        f"{want[:16]}…: the window is not counted")
    t["input_check"] = f"sha256 {want[:16]}… equal to the laptop's (seed {SEED})"


def camera_several(board, how: str, paths: dict, n: int) -> dict:
    """S7 bite 6b, the N6 and the AE3: one window of several models (`together` or `sequence`) in one exec on the board;
    each model's input checked as D83a. `no_room` is an answer: nothing is put back for it. Any other stop rule runs
    the board's built-in way back first, as a plain window's does."""
    board.connect()
    try:
        t = board.transport.request(how, kind=board.kind, models=paths, n=n,
                                    **({"dfu_serial": board.dfu_serial} if board.dfu_serial else {}))
        for m in (t["models"].values() if how == "together" else t["steps"]):
            check_input(m)
        return t
    except BoardError as e:
        if e.stop != NO_ROOM:
            board._restore_after(e)
        raise


# D116a: OpenMV's dtype letters (py_ml.c) as numpy dtypes
OMV_NP = {"b": "int8", "B": "uint8", "h": "int16", "H": "uint16", "f": "float32"}


def camera_infer(board, name: str, tiles: list) -> list[list]:
    """D116a (Lead call, lead 6): one image's tiles through one model on a camera, in one exec. The model's input and
    output tensors are asked once (ml.Model's own shape, dtype, scale and zero point); each tile becomes that input's
    bytes on the laptop with the Pi's `tile_input`; the tiles go to the Pi as one file and are read by the board from
    the Pi's mounted folder; each tile's sha256 is checked on the board (input_differs); the raw outputs come back. A
    failure runs the board's built-in way back first, as a window's does."""
    import base64

    import numpy as np

    from app.bench.agent.bench_agent import tile_input
    board.connect()
    path = board._paths([name])[name]
    serial = {"dfu_serial": board.dfu_serial} if board.dfu_serial else {}
    try:
        info = board.image_io.get(path)
        if info is None:
            info = board.image_io[path] = board.transport.request("image_info", kind=board.kind, path=path, **serial)
        shape, dtype = info["input_shape"][0], OMV_NP.get(info["input_dtype"][0])
        if dtype is None or len(info["input_shape"]) != 1:
            raise BoardError(LOAD_FAILED, f"{name} on the {board.kind}: one input of a known dtype is needed, it has "
                                          f"{info['input_shape']} {info['input_dtype']}")
        blobs = [tile_input(np, np.ascontiguousarray(t, np.uint8), shape, dtype,
                            (info["input_scale"][0], info["input_zero_point"][0])).tobytes() for t in tiles]
        name = tiles_dir_name(board)
        if not board.tiles_dir:
            with riglog.change(board.data_dir, board.unit.name, "pi", f"make the RAM tile folder {name} (D116a)",
                               f"delete {name} from the Pi's /dev/shm (or /tmp); a reboot clears it too",
                               fake=board.unit.fake):
                board.tiles_dir = board.transport.request("tiles_dir", dir=name)["dir"]
        shas = [hashlib.sha256(b).hexdigest() for b in blobs]
        for k, (b, sha) in enumerate(zip(blobs, shas)):          # only the card's (Urchinbot) tiles go in it
            board.transport.request("tile_put", dir=name, k=k, sha256=sha, b64=base64.b64encode(b).decode("ascii"))
        got = board.transport.request(
            "images", kind=board.kind, path=path, dir=name, tiles=len(blobs), tile_bytes=len(blobs[0]),
            tile_sha256=shas, output_shape=info["output_shape"], output_dtype=info["output_dtype"], **serial)
    except BoardError as e:
        board._restore_after(e)
        raise
    return [[np.frombuffer(base64.b64decode(o["b64"]), o["dtype"]).reshape(o["shape"]) for o in row]
            for row in got["tiles"]]


def tiles_dir_name(board) -> str:
    """The run's RAM tile folder on the Pi (lead 6): urchin_tiles_<run folder name>."""
    import re
    return "urchin_tiles_" + re.sub(r"[^A-Za-z0-9_-]", "_", board.run_tag or "run")[:80]


def clear_tiles(board) -> dict | None:
    """The card's end step (lead 6): the run's RAM tile folder removed, logged as a rig change. None when none was made."""
    if not board.tiles_dir:
        return None
    name = tiles_dir_name(board)
    with riglog.change(board.data_dir, board.unit.name, "pi", f"remove the RAM tile folder {name} (D116a)",
                       "none needed: this removes the card's own tile folder", fake=board.unit.fake):
        done = board.transport.request("tiles_clear", dir=name)
    if done["left"]:
        raise BoardError(RESTORE_FAILED, f"the RAM tile folder {done['dir']} is still on the Pi after its removal")
    board.tiles_dir = None
    return done


class Backup:
    """The backup's partition, checked before anything is built or sent (the N6's; the AE3's with `board` "AE3" and
    its model alignment 16, S7 bite 5b)."""

    def __init__(self, path: Path, sha256: str, partition: int, board: str = "N6",
                 model_align: int = romfs.N6_MODEL_ALIGN):
        raw = Path(path).read_bytes() if Path(path).is_file() else b""
        if not raw:
            raise BoardError(LOAD_FAILED, f"the {board}'s ROMFS0 backup is not at {path}: nothing was sent to the rig")
        if len(raw) != partition + DFU_PAD or hashlib.sha256(raw).hexdigest() != sha256:
            raise BoardError(LOAD_FAILED, f"the {board}'s ROMFS0 backup at {path} is {len(raw):,} bytes with sha256 "
                                          f"{hashlib.sha256(raw).hexdigest()[:16]}…, not the recorded "
                                          f"{partition + DFU_PAD:,} bytes and {sha256[:16]}…: nothing was sent")
        self.partition = raw[:partition]
        self.entries, self.length = romfs.decode(self.partition, model_align)
        if romfs.encode(self.entries) != self.partition[:self.length]:     # QE PR 119 nit 1, before anything is built
            raise BoardError(LOAD_FAILED, "re-encoding the backup's ROMFS0 entries does not give the backup's image "
                                          "back byte for byte (D82a's known-good check): nothing was sent")
        self.sha256 = hashlib.sha256(self.partition).hexdigest()
        self.rom = {e.name: len(e.data) for e in self.entries}


class Target:
    """What an N6 card's restore writes (D82c, D82g): the bytes, their sha256, the /rom listing they give, and where
    they go on the Pi. `stock`: OpenMV v5.0.1's romfs0.img from the data folder (the default for a real unit, D82g);
    `backup`: the rig backup's partition (the October state)."""

    def __init__(self, kind: str, data: bytes, rom: dict, name: str, label: str, undo: str):
        self.kind, self.data, self.rom, self.name, self.label, self.undo = kind, data, rom, name, label, undo
        self.sha256 = hashlib.sha256(data).hexdigest()

    @classmethod
    def stock(cls, path: Path, sha256: str, partition: int) -> "Target":
        raw = Path(path).read_bytes() if Path(path).is_file() else b""
        if not raw or hashlib.sha256(raw).hexdigest() != sha256:
            raise BoardError(RESTORE_FAILED, f"the stock ROMFS0 image is not at {path} with sha256 {sha256[:16]}… "
                                             "(D82g: extract OPENMV_N6/romfs0.img from firmware_v5.0.1.zip there): "
                                             "nothing was sent")
        entries = image_entries(raw, partition)
        return cls("stock", raw, {e.name: len(e.data) for e in entries}, STOCK_NAME,
                   "the stock v5.0.1 image", STOCK_UNDO)

    @classmethod
    def backup(cls, backup: "Backup", label: str = "the backup", undo: str = RESTORE_UNDO) -> "Target":
        return cls("backup", backup.partition, backup.rom, BACKUP_NAME, label, undo)


class N6Board(PiBoard):
    kind = "n6"

    def __init__(self, unit: Unit, data_dir, transport: Transport, work_dir=None, backup: Path = BACKUP,
                 backup_sha256: str = BACKUP_SHA256, partition: int = PARTITION, dfu_serial: str = "",
                 csi_first: bool = False, restore_to: str = "backup", stock: Path | None = None,
                 stock_sha256: str = STOCK_SHA256, one_exec: bool = False, base_label: str = "the backup",
                 base_firmware: str = ""):
        super().__init__(unit, data_dir, transport, install=None)
        self.dfu_serial, self.csi_first = dfu_serial, csi_first         # D83c: the CSI snapshot before ml.Model
        self.one_exec = one_exec                     # the hang probe (Lead call): every stage in one exec
        self.work_dir = Path(work_dir or data_dir)
        self.image_io: dict = {}                  # D116a: each model path's tensors, asked once
        self.tiles_dir, self.run_tag = None, ""   # D116a: the run's RAM tile folder on the Pi, once made
        self.backup_path, self.backup_sha256, self.partition = Path(backup), backup_sha256, partition
        self.base_label = base_label             # a unit's own base (n6_base): its name and firmware in every message
        self.base_firmware = base_firmware       # set only for a unit's own base (D82i): the undo texts then name it
        if restore_to not in ("backup", "stock"):
            raise ValueError(f"restore_to is backup or stock, not {restore_to!r}")
        self.restore_to, self.stock_sha256 = restore_to, stock_sha256        # D82g: open_board gives "stock"
        self.stock_path = Path(stock) if stock else Path(data_dir) / STOCK
        self.rom_names: dict[str, str] = {}
        self.image_on_board = False      # True from the moment a write may have started until a restore verifies
        self.reached = False             # the N6 answered (info, load or restore): only then the card ends with a reset
        self.restores: list[dict] = []

    def connect(self) -> dict:
        if self.hello is None:
            if not self.transport.agent_current():
                self.install_agent()                 # its own rig change (D88); the agent needs no runtime here
            self.hello = self.transport.start()
        return self.hello

    def info(self) -> dict:
        self.connect()
        info = self.transport.request("info", kind="n6", dfu_serial=self.dfu_serial)
        self.reached = True
        return {**info, "agent": self.hello}

    def _pinned(self, stop: str) -> None:
        if not self.dfu_serial:
            raise BoardError(stop, "no DFU serial for the bench N6: set [bench] n6_dfu_serial in config.local.toml "
                                   "(the rig backup's cameras/n6/dfu_list.txt). Nothing was sent or written")

    def base(self) -> tuple[list, dict, str]:
        """The entries our image is built on: those of the image the card ends with (Lead call, lead 2, 2026-11-28,
        after P2: on stock, a load is the stock image's entries plus ours, and ends restored to stock; D82a's base
        stays the backup's entries for a card that ends on the backup). Checked before anything is sent."""
        if self.restore_to == "stock":
            try:
                t = Target.stock(self.stock_path, self.stock_sha256, self.partition)
            except BoardError as e:
                raise BoardError(LOAD_FAILED, str(e)) from None
            return image_entries(t.data, self.partition), t.rom, t.label
        backup = Backup(self.backup_path, self.backup_sha256, self.partition)
        return backup.entries, backup.rom, self.base_label

    def _load(self, models: list[Model], files: dict) -> dict:
        self._pinned(LOAD_FAILED)
        entries, base_rom, label = self.base()
        ours = [romfs.Entry(rom_name(m.name), Path(m.path).read_bytes(), 32) for m in models]
        try:
            image = romfs.with_ours(entries, ours, self.partition)
        except romfs.RomfsError as e:
            raise BoardError(LOAD_FAILED, f"our ROMFS0 image cannot be built on {label}: {e}. Nothing was "
                                          "sent") from None
        rom = {**base_rom, **{e.name: len(e.data) for e in ours}}
        return self._write_image(image, rom, {m.name: rom_name(m.name) for m in models})

    def load_image(self, path, sha256: str, names: list[str]) -> dict:
        """D82f (Lead call, lead 2): write a whole given ROMFS0 image (OpenMV's own stock `romfs0.img`) instead of
        building one, then time models in its /rom. Checked before anything is sent: the file's sha256 is the card's,
        it decodes and re-encodes to itself, it fits the model area, and it holds every model the card names. The
        card still ends with the backup's ROMFS0 restored (D82c): the board is left as found."""
        self._pinned(LOAD_FAILED)
        p = Path(path)
        raw = p.read_bytes() if p.is_file() else b""
        if not raw or hashlib.sha256(raw).hexdigest() != sha256:
            raise BoardError(LOAD_FAILED, f"the ROMFS0 image {p} is missing or no longer has the card's sha256 "
                                          f"{sha256[:16]}…: nothing was sent")
        entries = image_entries(raw, self.partition)
        rom = {e.name: len(e.data) for e in entries}
        missing = [n for n in names if n not in rom]
        if missing:
            raise BoardError(NOT_LOADED, f"{', '.join(missing)} is not in the image {p.name} (it holds "
                                         f"{', '.join(rom)}): nothing was sent")
        with riglog.change(self.data_dir, self.unit.name, self.kind, f"write the ROMFS0 image {p.name}",
                           self._undo(), fake=self.unit.fake, sha256={p.name: sha256}):
            return self._write_image(raw, rom, {n: n for n in names})

    def _write_image(self, image: bytes, rom: dict, rom_names: dict) -> dict:
        """The image into ROMFS0 by the agent (alt 3, read-back, boot, /rom equal to `rom`); a fault restores."""
        local_image = self._stored(image)
        try:
            way_back = self.target()                          # D82g; checked before anything is sent
        except BoardError as e:
            raise BoardError(LOAD_FAILED, str(e)) from None
        self.connect()
        self._target_on_pi(way_back)                          # the way back is on the Pi before the first write
        self.transport.put(local_image, IMAGE_NAME)
        self.rom_names = rom_names
        try:
            done = self.transport.request("load", kind="n6", dfu_serial=self.dfu_serial, image=IMAGE_NAME,
                                          image_sha256=hashlib.sha256(image).hexdigest(), image_len=len(image),
                                          backup=way_back.name, backup_sha256=way_back.sha256, rom=rom,
                                          ours=sorted(self.rom_names))
        except BoardError as e:
            if e.detail.get("written", True):               # unknown (the agent ended, a timeout): restore anyway
                self.image_on_board = True
                self._restore_after(e)
            raise
        self.image_on_board = self.reached = True
        return {**done, "image_sha256": hashlib.sha256(image).hexdigest(), "image_bytes": len(image),
                "image_path": str(local_image), "rom_names": self.rom_names}

    def use_rom(self, names: list[str]) -> dict:
        """Time models already in the board's /rom (a vendor's), with no write at all (Lead call, lead 2, after card 6):
        each must be in /rom now. Not a rig change: nothing is copied or written."""
        info = self.info()
        rom = info.get("rom") or {}
        missing = [n for n in names if n not in rom]
        if missing:
            raise BoardError(NOT_LOADED, f"{', '.join(missing)} is not in the N6's /rom (it lists {len(rom)}: "
                                         f"{', '.join(sorted(rom)) or 'nothing'}); nothing was written")
        self.rom_names = {n: n for n in names}
        return {"loaded": sorted(names), "route": "already in /rom (no write)", "rom": rom}

    def time(self, name: str, n: int) -> dict:
        self.connect()
        if name not in self.rom_names:
            raise BoardError(NOT_LOADED, f"{name} is not in the N6's model area: load it first")
        try:
            t = self.transport.request("time", kind="n6", rom_name=self.rom_names[name], n=n, csi_first=self.csi_first,
                                       one_exec=self.one_exec, **({"each": True} if self.each_inference else {}))
            check_input(t)
            return t
        except BoardError as e:
            self._restore_after(e)
            raise

    def _paths(self, names: list[str]) -> dict:
        missing = [k for k in names if k not in self.rom_names]
        if missing:
            raise BoardError(NOT_LOADED, f"{', '.join(missing)} not in the N6's model area: load them first")
        return {k: "/rom/" + self.rom_names[k] for k in names}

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

    def reset(self) -> None:
        self.connect()
        try:
            self.transport.request("reset", kind="n6")
        except BoardError as e:
            self._restore_after(e)
            raise

    def _restore_after(self, e: BoardError) -> None:
        """Run the restore for a stop rule; the error then carries its result (or becomes restore_failed)."""
        if not self.image_on_board:
            return
        try:
            done = self.restore()
        except BoardError as r:
            e.stop = RESTORE_FAILED
            e.args = (f"{e} — and then the built-in restore of ROMFS0 did not verify: {r}",)
            return
        e.args = (f"{e} — ROMFS0 was then put back from {done.get('target', 'the backup')}: read back identical "
                  f"({done['readback_sha256'][:16]}…), /rom lists its {len(done['rom'])} entries",)

    def finish(self) -> dict:
        """The card's last step, after the end-of-card restore (lead 2, after PR 123): a hard reset of the booted N6
        so its own main.py runs again. Not a rig-log change: nothing stored on the board changes."""
        self.connect()
        done = self.transport.request("hard_reset", kind="n6", dfu_serial=self.dfu_serial,
                                      boot_if_in_bootloader=not self.image_on_board)
        self.finished = done
        return done

    def target(self) -> Target:
        """What the restore writes (D82g), checked before anything is sent."""
        if self.restore_to == "stock":
            return Target.stock(self.stock_path, self.stock_sha256, self.partition)
        return Target.backup(Backup(self.backup_path, self.backup_sha256, self.partition), self.base_label,
                             self._own_base_undo("none needed: this writes ") or RESTORE_UNDO)

    def _own_base(self) -> str:
        return (f"{self.unit.name}'s own N6 base ({self.backup_path}, sha256 {self.backup_sha256[:16]}…, firmware "
                f"{self.base_firmware})")

    def _own_base_undo(self, lead: str) -> str:
        """QE 14 (PR 180): on a unit with its own base the way back is that base, never RESTORE.md's rig backup."""
        if not self.base_firmware:
            return ""
        return (f"{lead}{self._own_base()} back: the state before the bench work on this unit (not RESTORE.md's rig "
                "backup, which is another unit's)")

    def _undo(self) -> str:
        own = self._own_base_undo("write ")
        if own:
            return (own.replace(" back:", " back (DFU alt 3: the job's own restore, or that file):", 1)
                    + "; then delete n6_*.img from ~/urchin_bench/models on the Pi")
        return super()._undo()

    def _target_on_pi(self, t: Target) -> None:
        """The restore's bytes into the agent's models/ unless the same bytes are there already."""
        if self.transport.request("file_sha256", name=t.name)["sha256"] == t.sha256:
            return
        self.transport.put(self._stored(t.data), t.name)

    def _stored(self, data: bytes) -> Path:
        """One copy of each image in <data_dir>/bench/n6_images/<sha256>.img, written once and named by its sha256
        (Lead call, lead 2: not 24 MiB more in every run folder; run.json records the path and sha256)."""
        d = Path(self.data_dir) / "bench" / "n6_images"
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"{hashlib.sha256(data).hexdigest()}.img"
        if not p.is_file() or p.stat().st_size != len(data):
            tmp = p.with_suffix(".tmp")
            tmp.write_bytes(data)
            os.replace(tmp, p)
        return p

    def restore(self) -> dict:
        """ROMFS0 put back to the target (D82c; D82g: the stock image for a real unit), verified by read-back and the
        /rom listing (a rig change)."""
        self._pinned(RESTORE_FAILED)
        t = self.target()
        with riglog.change(self.data_dir, self.unit.name, self.kind, f"restore ROMFS0 from {t.label} (DFU alt 3)",
                           t.undo, fake=self.unit.fake, sha256={t.name: t.sha256}):
            try:
                if self.transport.proc is None or self.transport.proc.poll() is not None:
                    self.hello = None                        # never started, or ended (a fault): start it for the restore
                    self.connect()
                self._target_on_pi(t)                    # a restore-only card starts here (QE PR 123)
                done = self.transport.request("restore", kind="n6", dfu_serial=self.dfu_serial, backup=t.name,
                                              backup_sha256=t.sha256, rom=t.rom, length=len(t.data))
            except BoardError as r:
                if r.stop == NOT_STOCK and not self.image_on_board:      # D230: nothing of ours is on it, nothing written
                    raise
                raise BoardError(RESTORE_FAILED, str(r)) from None
        done = {**done, "target": t.label, "target_sha256": t.sha256}
        self.image_on_board, self.rom_names, self.reached = False, {}, True
        self.restores.append(done)
        return done
