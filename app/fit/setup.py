"""Setting Build 2's tools up as a job (S6 bite 3d, D51): the tool environments under `tools_dir` and the
pinned model-code checkout, made from `app/fit/toolchain/` with `uv` and `git`. The page shows what is
there and one button queues the job; nothing here needs the terminal (SPEC constraint 7).

Not set up by this job, because they are Nick's earlier installs and not ours to change: the OpenMV SDK,
the OpenMV firmware tree and the `firmware-builder` container image for the N6 compiler ([fit] settings).
status() only says whether they are there.
"""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import time
from functools import lru_cache
from pathlib import Path

from app.fit import convert
from app.jobctl import Kind
from app.modeldefs import yolox
from app.train import starting

TOOLCHAIN = Path(__file__).parent / "toolchain"
# name, Python, requirements file (or one pinned package), what it is for
ENVS = [
    ("convert-venv", "3.11", "requirements-convert.txt", "PyTorch → ONNX → 8-bit; LiteRT (the Pi step)"),
    ("vela-5.0.0-venv", "3.12", "ethos-u-vela==5.0.0", "Arm Vela, the AE3 compiler"),
    # bite 2e: RF-DETR's own export needs Python 3.12 (its `tflite` extra). The two environments of the route
    # before it (rfdetr-venv, rfdetr-plus-venv; their requirements files are kept as the record) are no longer
    # made or used; nothing removes them from a laptop that has them.
    ("rfdetr-tflite-venv", "3.12", "requirements-rfdetr-tflite.txt", "RF-DETR Nano and RF-DETR-Seg Nano"),
    ("rfdetr-plus-tflite-venv", "3.12", "requirements-rfdetr-plus-tflite.txt",
     "RF-DETR Atto / Femto / Pico: Roboflow licence, evaluation only"),
    ("rfdetr-train-venv", "3.12", "requirements-rfdetr-train.txt", "Training and scoring RF-DETR (D255, D259)"),
    ("mmdet-venv", "3.11", "requirements-mmdet.txt", "RTMDet-Ins-tiny (mmdetection)"),
]
# Files an environment must not hold after its install, relative to its site-packages (Lead call with D72):
# `mmcv-lite` ships mmcv's operator folder as source, and 13 files in it (5 Python, 8 C++ / CUDA) carry NVIDIA
# licence headers that forbid use without an agreement with NVIDIA. The app never loads `mmcv.ops` (rtmdetins.py
# answers that import itself), so the whole folder is removed after the install and the environment is "not
# ready" while it is there.
REMOVE = {"mmdet-venv": ["mmcv/ops"]}
CHECKOUTS = [(yolox.CHECKOUT, yolox.CODE["repo"], yolox.CODE["commit"], "YOLOX model code")]
MARK = ".setup_ok"
DOCKER_CHECK_SECONDS = 60     # /fit reloads every 10 s while cells wait; ask Docker at most once a minute (QE PR 82)
_docker_seen: dict[str, tuple[float, bool]] = {}


def want(spec: str) -> str:
    """What an environment should hold: the requirements files' text (with what they include), hashed."""
    path = TOOLCHAIN / spec
    if not path.is_file():
        return hashlib.sha256(spec.encode()).hexdigest()
    text = path.read_text()
    for line in text.splitlines():
        if line.startswith("-r "):
            text += (TOOLCHAIN / line[3:].strip()).read_text()
    return hashlib.sha256(text.encode()).hexdigest()


def leftovers(env: Path, name: str) -> list[Path]:
    """What REMOVE names for this environment and is still on disk."""
    return [p for rel in REMOVE.get(name, []) for p in Path(env).glob(f"lib/python*/site-packages/{rel}")]


@lru_cache(maxsize=8)
def _sha(path: str, _stamp: int) -> str:
    """A file is read once; the page then only looks at its time."""
    with open(path, "rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def items(tools_dir: Path, data_dir: Path | None = None, weights: list[str] | None = None) -> list[dict]:
    """Every tool this job makes, or the published `weights` it downloads into `data_dir` (D259: a job before a training),
    with ok True / False and a reason when it is not."""
    tools_dir, out = Path(tools_dir), []
    if weights is not None:
        return [_weights_item(Path(data_dir), starting.PUBLISHED[n]) for n in weights]
    for name, python, spec, what in ENVS:
        env = tools_dir / name
        mark = env / MARK
        if not (env / "bin" / "python").is_file():
            ok, why = False, "not there"
        elif not mark.is_file():
            ok, why = False, "not finished, or made by hand: run the set-up once to record it"
        elif mark.read_text().strip() != want(spec):
            ok, why = False, "its requirements have changed since it was made"
        elif leftovers(env, name):
            ok, why = False, "it holds files that must not stay installed (" + ", ".join(REMOVE[name]) + ")"
        else:
            ok, why = True, ""
        out.append({"kind": "env", "name": name, "python": python, "spec": spec, "what": what,
                    "path": str(env), "ok": ok, "why": why})
    for name, repo, commit, what in CHECKOUTS:
        path = tools_dir / "third_party" / name
        try:
            head = (path / ".git" / "HEAD").read_text().strip()
        except OSError:
            head = ""
        out.append({"kind": "checkout", "name": f"third_party/{name}", "repo": repo, "commit": commit,
                    "what": what, "path": str(path), "ok": head == commit,
                    "why": "" if head == commit else ("not there" if not head else f"at {head[:12]}, not {commit[:12]}")})
    return out


def _weights_item(data_dir: Path, pub: dict) -> dict:
    path = starting.folder(data_dir) / pub["file"]
    there = path.is_file()
    ok = there and path.stat().st_size == pub["bytes"] and _sha(str(path), path.stat().st_mtime_ns) == pub["sha256"]
    return {"kind": "weights", "name": pub["file"], "what": pub["label"], "path": str(path), "url": pub["url"],
            "sha256": pub["sha256"], "ok": ok,
            "why": "" if ok else "not the file listed: move it away, then train again" if there else "not there"}


def outside(fit: dict | None) -> list[dict]:
    """The N6 compiler's pieces from Nick's earlier work: only checked, never changed."""
    s = convert.fit_settings(fit)
    out = [{"name": "OpenMV SDK (ST Edge AI Core 4.0.0)", "path": s["sdk_dir"], "ok": Path(s["sdk_dir"]).is_dir()},
           {"name": "OpenMV firmware tree (modelc.py, vela.ini)", "path": s["openmv_dir"],
            "ok": (Path(s["openmv_dir"]) / "tools" / "modelc.py").is_file()}]
    docker = shutil.which("docker")
    seen = _docker_seen.get(s["docker_image"])
    if seen and time.monotonic() - seen[0] < DOCKER_CHECK_SECONDS:
        up = seen[1]
    else:
        try:
            up = bool(docker) and subprocess.run([docker, "image", "inspect", s["docker_image"]],
                                                 capture_output=True, timeout=20).returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            up = False
        _docker_seen[s["docker_image"]] = (time.monotonic(), up)
    out.append({"name": f"Docker with the image {s['docker_image']}", "path": docker or "docker not found",
                "ok": up})
    return out


def build_job(p: dict) -> dict:
    uv = p.get("uv") or shutil.which("uv") or str(Path.home() / ".local" / "bin" / "uv")
    return {**p, "uv": uv, "git": p.get("git") or shutil.which("git") or "git"}


def progress(p: dict) -> tuple[int, int]:
    all_items = items(Path(p["tools_dir"]), p.get("data_dir"), p.get("weights"))
    return sum(i["ok"] for i in all_items), len(all_items)


def setup_kind() -> Kind:
    return Kind("tools_setup", module="app.fit.setup_worker", prepare=build_job, progress=progress,
                item="tool", pausable=False)
