"""The BM camera's side of Deploy (D238; pictures approved by Nick, 2026-12-30). The camera takes its model over the
dashboard and not over a station's USB: a person picks one run of Optimize, downloads one package (the model and
camera_settings.json, docs/CAMERA_SETTINGS.md) and uploads it there. Nothing here writes to a board.

What is the camera's own is in one place: what fits, what it runs, where a package is uploaded, and `pack`."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import zipfile
from pathlib import Path

from app.optimize import handoff, runs
from app.studio import deploy, station
from app.train import models

KEY = "bm"                              # the page's name for it; the model file is the OpenMV N6's (`BOARD`)
NAME = "BM camera N6"
BOARD = "n6"
KINDS = ("detector",)                   # the camera's program reads boxes, no outlines (N6 project, 2026-12-30)
LIMIT_BYTES = 12_582_912                # what the camera and the dashboard take (2026-12-31), its packer's MODEL_LARGE (a test compares them)
SLOT_BYTES = 1_327_104                  # its MODEL_SLOT: a package over this installs only with the two versions below (D249)
NEEDS = (("Pi module software", "1.0.9"),   # the Raspberry Pi that hands packages to the camera
         ("camera firmware", "a110000a"))   # the first with the large model area; `fw=` in the camera's heartbeat
CODE = 6                                # characters of the code in a name: 4 would clash about once in 340 for 20 projects
PARTS_MAX = 80                          # files of one model the dashboard takes, LIMIT_BYTES together
NAME_MAX = 23                           # characters of a name the camera's messages and the dashboard show
DASHBOARD = "https://staging.nereus-vision.com/staff/models"        # "Upload a model"; only staging has it so far
_packing = threading.Lock()              # one package at a time: the number and the files of a name are never shared
PACKER = Path(__file__).parents[1] / "fit" / "n6_packer" / "firmware" / "bm_n6c" / "fwup" / "pack.py"


class PackError(RuntimeError):
    pass


def space() -> str:
    return f"{LIMIT_BYTES / 1048576:g} MB"


def rows(folder: Path, number: int = 0) -> dict:
    """{"run", "moving", "rows"} as handoff.listed: the runs ticked on Optimize that the camera can run, of run `number`
    or else of the newest finished one."""
    if not number:
        number = (handoff.opened(folder) or {}).get("run") or 0
    if not number:
        return {"run": 0, "moving": None, "rows": []}
    got = handoff.listed(folder, number, handoff.ticked(folder, number))
    return {"run": number, "moving": got["moving"], "rows": [r for r in got["rows"] if r["type"] in KINDS]}


def too_big(size: dict) -> bool:
    return (size.get("bytes") or 0) > LIMIT_BYTES


def needs(size: dict) -> tuple:
    """What a model's package needs on the module and the camera (`NEEDS`), nothing for a small one. The settings and the parts' headers come on top of the
    model file (about 10 KB with small settings, the settings are 16 KB at most), so it says so from 32 KB below."""
    return NEEDS if (size.get("bytes") or 0) > SLOT_BYTES - 32_768 else ()


def pick(rows_: list[dict], key: str) -> dict | None:
    """The chosen run: `key`, else the first live one, else the first (Nick, 2026-12-30: Live is chosen at first). A model
    that does not fit is never it."""
    fit = [r for r in rows_ if not r["too_big"]]
    return next((r for r in fit if r["id"] == key), None) or next((r for r in fit if r["use"] == "live"), None) or \
        (fit[0] if fit else None)


# ---- the package

def _home(folder: Path, model_id: str) -> Path:
    return models.root(folder) / model_id / "camera"


def _sha(model: bytes, settings: dict) -> str:
    """The model file and what the camera does with it: not when or from which run the settings were written, nor how they
    scored (QC on PR 372)."""
    said = {k: v for k, v in settings.items() if k not in ("written", "optimize_run", "dataset")}
    said["setups"] = [{k: v for k, v in s.items() if k not in ("best", "speed", "validate")} for s in settings["setups"]]
    return hashlib.sha256(hashlib.sha256(model).digest() + json.dumps(said, sort_keys=True).encode()).hexdigest()


def name_of(folder: Path, model_id: str, settings: dict, model: bytes | None) -> tuple[str, int]:
    """("d-012-s1-7f3a2b", 1): the camera tells packages apart by name. The number goes up with another model file or other
    settings; the code at the end is made from both, as every project has its own d-001. Before the model is built the code
    is not known yet: "d-012-s1". A number is taken when a package is made."""
    made = runs.read(_home(folder, model_id) / "made.json") or {}
    sha = _sha(model, settings) if model is not None else ""
    n = made.get(sha) or max(made.values(), default=0) + 1
    name = f'{settings["code"]}-s{n}' + (f"-{sha[:CODE]}" if sha else "")
    if len(name) > NAME_MAX:
        raise PackError(f"The name {name} is too long for the camera ({NAME_MAX} characters at most).")
    return name, n


def pack(model_file: Path, settings_file: Path, name: str, out: Path) -> Path:
    """`<out>/<name>.zip`: the camera's package. Its packer (app/fit/n6_packer, the N6 project's own) checks the settings and
    writes one or more parts of 160 KiB; all of them have to be uploaded, so they come in one file."""
    if model_file.read_bytes()[4:8] == b"TFL3":                      # the packer can't tell, and the camera can't run it
        raise PackError("This model file is not built for the N6. Build it again.")
    ids = json.loads(settings_file.read_text())["class_ids"]
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        done = subprocess.run([sys.executable, "-I", "-B", str(PACKER), "model", "--tflite", str(model_file), "--name", name,
                               "--classes", ",".join(map(str, ids)), "--family", "yolox", "--settings", str(settings_file),
                               "--out", tmp, "--file", name], capture_output=True, text=True, timeout=120)
        parts = sorted(Path(tmp).glob(f"{name}_[0-9]*.bin"), key=lambda p: int(p.stem.rsplit("_", 1)[1]))
        if done.returncode or not parts or not all(p.stat().st_size for p in parts):
            why = (done.stderr.strip().splitlines() or ["no file was written"])[-1]
            raise PackError(f"The package could not be made. {why}")
        total = sum(p.stat().st_size for p in parts)
        if len(parts) > PARTS_MAX or total > LIMIT_BYTES:            # with its settings and the parts' headers
            raise PackError(f"Too big for the {NAME}: {len(parts)} files and {total:,} bytes, the dashboard takes {PARTS_MAX} and {LIMIT_BYTES:,}.")
        half = Path(tmp) / "package.zip"
        with zipfile.ZipFile(half, "w") as z:                        # not compressed: a model hardly gets smaller
            for p in parts:
                z.write(p, p.name)
        os.replace(half, out / f"{name}.zip")
    return out / f"{name}.zip"


def built(folder: Path, model_id: str) -> Path | None:
    """The model's N6 file, or None before its build."""
    try:
        return station.board_file(folder, model_id, BOARD)
    except station.StationError:
        return None


def state(jc, folder: Path, model_id: str) -> dict:
    """The build a package needs: {"ready", "busy", "step", "left" (seconds or None), "error"}."""
    b = deploy.building(jc, folder, model_id, [BOARD])[0]
    job = next((j for j in jc.list() if j["id"] == b["job"]), None) if b["active"] else None
    step = f'{b["step"]} {b["done"] + 1} of {b["of"]}' if b["step"] in deploy.STEPS else b["step"]
    return {"ready": b["step"] == "Built", "busy": b["active"], "step": step if b["active"] else "",
            "left": deploy.time_left(job, deploy.typical_seconds(jc, BOARD)) if job else None,
            "error": b["why"] if b["step"] == "Failed" else ""}


def order(jc, cfg, folder: Path, number: int, key: str) -> dict:
    """Download pressed: the package's file name when the model is built, else its build is queued; `state` plus "file"."""
    settings = handoff.one(folder, number, key)
    if settings["type"] not in KINDS:
        raise PackError(f"The {NAME} runs object detection only.")
    mid = settings["model"]
    f = built(folder, mid)
    if f is None:
        if not state(jc, folder, mid)["busy"]:
            deploy.submit(jc, cfg, folder, mid, [BOARD])
        return {**state(jc, folder, mid), "error": "", "file": ""}
    model = f.read_bytes()
    if len(model) > LIMIT_BYTES:
        raise PackError(f"Too big for the {NAME}: {len(model) / 1048576:.1f} MB of {space()}.")
    home = _home(folder, mid)
    with _packing:
        name, n = name_of(folder, mid, settings, model)
        p = home / name / f"{name}.zip"
        if not p.is_file():                                          # a name's package never changes once it is made
            home.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=home) as tmp:       # the very bytes the name is made from
                (Path(tmp) / "model.tflite").write_bytes(model)
                runs.write(Path(tmp) / handoff.FILE, settings)
                half = pack(Path(tmp) / "model.tflite", Path(tmp) / handoff.FILE, name, Path(tmp))
                p.parent.mkdir(exist_ok=True)
                os.replace(Path(tmp) / handoff.FILE, p.parent / handoff.FILE)
                os.replace(half, p)
            made = runs.read(home / "made.json") or {}
            runs.write(home / "made.json", {**made, _sha(model, settings): n})
    return {**state(jc, folder, mid), "name": name, "file": f"{name}/{p.name}"}


def package(folder: Path, model_id: str, file: str) -> Path | None:
    """A made package by the name `order` gave."""
    m = re.fullmatch(r"([\w-]+)/([\w.-]+)", file)
    if not m or model_id not in models.list_ids(folder) or m[2] != f"{m[1]}.zip":
        return None
    p = _home(folder, model_id) / m[1] / m[2]
    return p if p.is_file() else None

