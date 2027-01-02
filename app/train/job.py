"""The app side of the "train" job kind (S8 bite 4a): which trainers exist, the job file,
and progress counted from the model's own files."""

from __future__ import annotations

import json
from pathlib import Path

from app.datasets import loaders, outside
from app.modeldefs.rfdetr import TRAINED as rfdetr_sizes
from app.train import models, samples, starting

# name -> "module:Class". Only names listed here can run: the job file never carries a module
# path that came from a web form. Tests add their fake trainer here.
TRAINERS: dict[str, str] = {}


# trainer name -> the tool environment (D51) its worker runs in, for a library the app's own environment does not
# have (S9 bite 6: RF-DETR needs `transformers`); the runner starts the worker on that environment's python
TOOL_ENVS: dict[str, str] = {"rfdetr": "rfdetr-tflite-venv", "rfdetr-det": "rfdetr-train-venv",
                             "rfdetr-seg": "rfdetr-train-venv"}


def job_params(cfg, model_dir: Path, recipe: dict) -> dict:
    """What every page puts in a "train" job. The outside data folder goes in only for a run that reads it; the tools
    folder always (a trainer in a tool environment runs on its python, S9 bite 6)."""
    train = recipe["train"]
    return {"model_dir": str(model_dir), "trainer": train["trainer"], "tools_dir": str(cfg.tools_dir),
            **({"outside_dir": str(cfg.outside_data_dir)} if train.get("data") == "outside" else {})}


def submit_weights(jc, cfg, recipes: list[dict]) -> int | None:
    """D259: the published weights these runs start from that are not in the data folder yet, downloaded by a job of its
    own; call it before the runs are submitted (jobs run one at a time). None = nothing to download."""
    names = dict.fromkeys(r["train"]["start"]["name"] for r in recipes if (r["train"].get("start") or {}).get("kind") == "published")
    need = [n for n in names if starting.PUBLISHED[n].get("auto") and not (starting.folder(cfg.data_dir) / starting.PUBLISHED[n]["file"]).is_file()]
    if not need:
        return None
    return jc.submit("tools_setup", {"tools_dir": str(cfg.tools_dir), "data_dir": str(cfg.data_dir), "weights": need})


def tool_python(name: str, tools_dir) -> str | None:
    """The python a trainer's worker runs on: None = the app's own; refused when its environment is not set up."""
    env = TOOL_ENVS.get(name)
    if env is None:
        return None
    python = Path(tools_dir or "") / env / "bin" / "python"
    if not tools_dir or not python.is_file():
        raise ValueError(f"The {name} trainer runs in the tool environment {env}, which is not set up "
                         f"({python} is missing). Fix: Set up the tools on the Fit page, then start again.")
    return str(python)


def prepare(params: dict) -> dict:
    name = params.get("trainer")
    if name not in TRAINERS:
        raise ValueError(f"No trainer {name!r}. Known: {', '.join(sorted(TRAINERS)) or 'none'}.")
    python = tool_python(name, params.get("tools_dir"))
    return {**params, "trainer": TRAINERS[name], **({"python": python} if python else {})}


ESTIMATE_STEPS = 5               # training steps an Estimate times, after 1 warm-up step
ESTIMATE_DIR = ".estimate"       # models/.estimate/: the recipe being estimated + estimate.json


def estimate_dir(folder: Path) -> Path:
    return models.root(folder) / ESTIMATE_DIR


def read_estimate(folder: Path) -> dict | None:
    """The last Estimate of this project (app/train/worker.py `estimate`), or None."""
    try:
        return json.loads((estimate_dir(folder) / "estimate.json").read_text())
    except (OSError, ValueError):
        return None


def progress(params: dict) -> tuple[int, int]:
    """(epochs with a metrics line, epochs asked for), from the model folder."""
    if params.get("estimate"):
        return 0, 1
    mdir = Path(params["model_dir"])
    return len(models.read_metrics(mdir)), int(models.read_recipe(mdir)["train"]["epochs"])


UNDER_WAY = ("scheduled", "queued", "running", "pausing")


def under_way(jobs: list[dict], folder: Path) -> list[dict]:
    """The project's trainings that wait or run. A paused or interrupted one isn't: it uses no GPU, keeps its checkpoint, and
    waits its turn in the queue when it is resumed (D271)."""
    return [j for j in jobs if j["kind"] == "train" and j.get("project") == str(folder) and j["state"] in UNDER_WAY]


def at_work(jc, folder: Path) -> dict | None:
    """The training the page shows, and its Pause acts on: the one that trains now, else the newest (D272)."""
    now = [j for j in under_way(jc.list(), folder) if j["state"] in ("running", "pausing")]
    return now[0] if now else jc.latest("train", str(folder))


def waiting_twin(jobs: list[dict], folder: Path, recipe: dict) -> str:
    """The model of a training under way with these very settings (Run pressed twice), or ""."""
    def key(r: dict) -> tuple:
        t = r["train"]
        return r["arch"], t["dataset"]["version"], {k: t.get(k) for k in (
            "model_type", "data", "class_ids", "tile", "epochs", "augment", "seed", "start", "val_every", "mosaic")}
    for j in under_way(jobs, folder):
        mdir = Path((j.get("params") or {}).get("model_dir", ""))
        try:
            if not j["params"].get("estimate") and key(models.read_recipe(mdir)) == key(recipe):
                return mdir.name
        except (models.ModelError, KeyError):
            continue
    return ""


def train_kind():
    from app.jobctl import Kind
    return Kind("train", module="app.train.worker", prepare=prepare, progress=progress,
                item="epoch")


# ---- model types the Train page offers (bite 5); bite 4b adds YOLOX here ----
# key -> {"name", "kind", "trainer" (a key of TRAINERS), "family", "size", "variant" (str),
#         "inputs": [px, ...], "presets": [augmentation presets], "defaults": {"epochs", "input",
#         "augment", "seed"}, "why": {field: one short sentence}, "licence"}
MODEL_TYPES: dict[str, dict] = {}

# YOLOX (bite 4b): S6's definition (app/modeldefs/yolox.py), trained by app/train/yolox.py.
# Defaults are the earlier work's known-good recipe (ADIN_SPI_OpenMV ml/yolox_urchin/STAGE1.md).
TRAINERS["yolox"] = "app.train.yolox:Trainer"
_YOLOX_WHY = {
    "input": "256 px is the size that compiled for both camera chips and was timed on them; "
             "training tiles are cut so urchins are 24-64 px, as the cameras see them.",
    "epochs": "The earlier Nano run kept improving to 120 epochs (mAP50 0.44 at epoch 20, 0.65 "
              "at 120, on public urchin data).",
    "val_every": "Validation scores whole frames in tiles (a 4K frame can be hundreds of tiles), so it can "
                 "take as long as an epoch; the last epoch is always validated, and best.pt is picked "
                 "from validated epochs only (Lead call, D90). 1 = every epoch.",
    "augment": "Blur and haze stand in for turbid water; haze is new and not yet measured "
               "(the earlier work found it hurt Nano), so compare a run without it.",
    "mosaic": "Four frames quilted into one tile, as the earlier v2 recipe did (0.75 there, off for its last 10 "
              "epochs, part of +0.081 mAP50 over v1 with its schedule and EMA). Not measured here yet, so off "
              "(0) by default."}
MOSAIC_OFF_LAST = 10        # epochs at the end with mosaic off (the earlier v2 recipe; YOLOX's own no-aug tail)
for _size, _note in (("nano", "smallest; 10.6 ms on the N6 and 26.4 ms on the AE3 in the earlier "
                              "work."),
                     ("tiny", "more accurate in the earlier work (mAP50 0.73 against 0.65), about "
                              "3x slower on the N6; on the AE3 it runs from the model area only."),
                     ("s", "D210: most accurate here (mAP50 0.877 on the fixed test labels, from COCO); 50.6 ms per "
                           "tile on the N6 (8.8 MB); too big for the AE3's 4.09 MB heap.")):
    MODEL_TYPES[f"yolox-{_size}-conv"] = {
        "name": f"YOLOX-{_size.capitalize()} (plain first layer)", "kind": "detector",
        "trainer": "yolox", "modeldef": "app.modeldefs.yolox", "family": "yolox", "size": _size,
        "variant": "conv", "inputs": [256] if _size == "s" else [256, 320],   # D210: S proven at 256 only
        "presets": ["standard + blur + haze", "standard", "none"],
        "defaults": {"epochs": 120, "input": 256, "augment": "standard + blur + haze", "seed": 0,
                     "val_every": 5, "mosaic": 0.0},
        "starts": ("scratch", "pretrained", "published"), "outside": True, "mosaic": True,   # D209: COCO
        "why": {"type": _note, **_YOLOX_WHY}, "licence": "Apache-2.0"}


# D118 (Lead call, lead 6): YOLOX-Nano with ReLU6 in place of SiLU, for full-int8 board files (m1's min/max int8 lost
# nearly all its AP50); same trainer and recipe, its arch carries variant act "relu6"
MODEL_TYPES["yolox-nano-relu6-conv"] = {
    **MODEL_TYPES["yolox-nano-conv"], "name": "YOLOX-Nano, ReLU6 (plain first layer)", "arch_kw": {"act": "relu6"},
    "why": {**MODEL_TYPES["yolox-nano-conv"]["why"],
            "type": "Nano with ReLU6 in place of SiLU: a bounded activation for 8-bit activations on the cameras (D118). "
                    "SiLU Nano's activations reached 30-50x their usual size on a few tiles, and 8-bit ranges set by "
                    "them left too few steps for the rest."}}


# RF-DETR Nano (S9 bite 6, D94): a laptop reference only (it runs on no camera, S6), trained by app/train/rfdetr.py in
# its own tool environment, on the CPU (the Apple GPU crashes inside RF-DETR, measured 2026-11-29)
TRAINERS["rfdetr"] = "app.train.rfdetr:Trainer"
MODEL_TYPES["rfdetr-nano"] = {
    "name": "RF-DETR Nano (laptop reference)", "kind": "detector", "trainer": "rfdetr",
    "modeldef": "app.modeldefs.rfdetr", "family": "rfdetr", "size": "nano", "variant": "", "inputs": [256, 384],
    "presets": ["standard + blur + haze", "standard", "none"],
    "defaults": {"epochs": 50, "input": 256, "augment": "standard + blur + haze", "seed": 0, "val_every": 5},
    "starts": ("scratch",), "outside": False, "licence": "Apache-2.0",
    "why": {"type": "Runs on no camera (it does not compile for the N6 and is too large for the AE3): it shows how "
                    "good a larger model gets on the same frames, for the Compare page (D94). Trains on the CPU.",
            "input": "256 px matches YOLOX's tiles; 384 px is RF-DETR Nano's own size.",
            "epochs": "RF-DETR's own default is 100; on the CPU an epoch is slow, so 50 to start.",
            "val_every": _YOLOX_WHY["val_every"], "augment": _YOLOX_WHY["augment"]}}


# RF-DETR for a computer (D255, D259; Nick, 2026-12-31 and 2027-01-01): every Apache-2.0 size, from Roboflow's published
# weights, trained in its own tool environment on the Mac's GPU: boxes by app/train/rfdetr_det.py, masks by rfdetr_seg.py
TRAINERS["rfdetr-det"] = "app.train.rfdetr_det:Trainer"
TRAINERS["rfdetr-seg"] = "app.train.rfdetr_seg:Trainer"
for _size, (_, _px, _, _) in rfdetr_sizes.items():
    _part, _name = _size.split("-")
    _name = _name.capitalize() if "x" not in _name else _name.removesuffix("large").upper() + "L"       # XL, 2XL
    MODEL_TYPES[f"rfdetr-{_size}"] = {
        "name": f"RF-DETR {_name}{' + masks' if _part == 'seg' else ''} (computer only)",
        "kind": "instance" if _part == "seg" else "detector", "trainer": f"rfdetr-{_part}",
        "modeldef": "app.modeldefs.rfdetr", "family": "rfdetr", "size": _size, "variant": "", "inputs": [_px],
        "presets": ["standard + blur + haze", "standard", "none"],
        "defaults": {"epochs": 100, "input": _px, "augment": "standard + blur + haze", "seed": 0, "val_every": 5,
                     "patience": 4},          # 20 epochs without a better score end the run
        "starts": ("scratch", "pretrained", "published"), "outside": False, "licence": "Apache-2.0",
        "own_epochs": True, "needs_weights": True,         # Train new: these epochs, and never from scratch
        "why": {"type": "For footage processed on a computer: runs on no camera.",
                "input": f"{_px} px is the size its published weights were trained at.",
                "epochs": "RF-DETR's own default.",
                "val_every": _YOLOX_WHY["val_every"], "augment": _YOLOX_WHY["augment"]}}


# The per-pixel segmenter (S10 bite 1): our plain conv net (app/modeldefs/plainseg.py), the one segmenter that placed on
# both NPUs in S6's table; trained by app/train/segmenter.py from the version's seg_masks/, "other" plus the run's classes
TRAINERS["plainseg"] = "app.train.segmenter:Trainer"
for _size, _note in (("s", "the smaller (S6: 2.3 ms on the AE3's NPU by Vela's estimate)"),
                     ("m", "wider (S6: 3.7 ms on the AE3's NPU by Vela's estimate)")):
    MODEL_TYPES[f"plainseg-{_size}"] = {
        "name": f"Plain segmenter {_size.upper()} (% cover)", "kind": "segmenter", "trainer": "plainseg",
        "modeldef": "app.modeldefs.plainseg", "family": "plainseg", "size": _size, "variant": "", "inputs": [256],
        "presets": ["flip + brightness"],
        "defaults": {"epochs": 100, "input": 256, "augment": "flip + brightness", "seed": 0, "val_every": 5},
        "starts": ("scratch",), "outside": False, "licence": "own code",
        "why": {"type": f"A class for every pixel, for % cover: {_note}. Our own untrained design (D57).",
                "input": "The whole frame is shrunk to 256 px on its longer side: cover needs no finer grid.",
                "epochs": "A first guess for a small model trained from scratch.",
                "val_every": _YOLOX_WHY["val_every"],
                "augment": "Left-right flips and brightness only; the detector's crops would change the cover."}}


# The instance segmenter (S10): our own yoloxproto (app/modeldefs/yoloxproto.py, D58), YOLOX plus a prototype-mask
# branch, trained by app/train/instance.py from the version's COCO outlines; its frames are a detector's (D66)
TRAINERS["yoloxproto"] = "app.train.instance:Trainer"
for _size, _note in (("nano", "S6: placed whole on both NPUs (N6 126 + 3 of 129 steps in hardware; AE3 32.6 ms by "
                              "Vela's estimate)"),
                     ("tiny", "S6: placed whole on both NPUs, slower (AE3 49.7 ms by Vela's estimate)"),
                     ("s", "D219: the largest; for the N6, too big for the AE3")):
    MODEL_TYPES[f"yoloxproto-{_size}-conv"] = {
        "name": f"YOLOX-{_size.capitalize()} + masks (instance segmenter)", "kind": "instance",
        "trainer": "yoloxproto", "modeldef": "app.modeldefs.yoloxproto", "family": "yoloxproto", "size": _size,
        "variant": "conv", "inputs": [256] if _size == "s" else [256, 320], "presets": ["standard + blur + haze", "standard", "none"],
        "defaults": {"epochs": 120, "input": 256, "augment": "standard + blur + haze", "seed": 0, "val_every": 5,
                     "mosaic": 0.0},
        # D124: it may start from a YOLOX detector pre-trained here of the same size and first layer (SiLU): the
        # backbone, neck and box head carry over, the mask branch starts fresh
        "starts": ("scratch", "pretrained", "published"), "start_families": ("yolox", "yoloxproto"),
        "outside": False, "mosaic": True, "licence": "Apache-2.0 (YOLOX) + own code",
        "why": {"type": f"A box and an outline for each animal: {_note}. Our own design, trained here first (D58).",
                **{k: _YOLOX_WHY[k] for k in ("input", "val_every", "augment", "mosaic")},
                "epochs": "YOLOX's own 120 to start; the mask branch is new and not measured yet."}}


usable = loaders.usable      # the one frame rule of a detector run (app/datasets/loaders.py)


def arch_key(mtype: dict, input_px: int, n_classes: int) -> str:
    """D53: <family>-<size>[-<variant>]-<input px>-c<classes>, e.g. yolox-nano-conv-256-c5."""
    parts = [mtype["family"], mtype["size"]] + ([mtype["variant"]] if mtype.get("variant") else [])
    return "-".join(parts + [str(input_px), f"c{n_classes}"])


def build_recipe(mtype_key: str, form: dict, manifest: dict, class_ids: list[int],
                 start: dict) -> tuple[str, dict]:
    """(arch key, recipe.json) for a new model (D54) from the Train page's form. Raises
    ValueError with a message for the page when a value is not allowed."""
    mtype = MODEL_TYPES.get(mtype_key)
    if mtype is None:
        raise ValueError("Pick a model type.")
    if start.get("kind") not in mtype.get("starts", ("scratch",)):
        raise ValueError(f"{mtype['name']} can only start from scratch for now: its trainer does "
                         "not load starting weights yet.")
    data = form.get("data") or "project"
    if data not in ("project", "outside"):
        raise ValueError("Train on: this project's frames, or the version's outside data.")
    if data == "outside":
        # pre-training (spec stage 7): the version's public sources only, one class, "urchin"
        if not mtype.get("outside"):
            raise ValueError(f"{mtype['name']} cannot be trained on outside data yet.")
        if not manifest.get("outside"):
            raise ValueError(f"Version {manifest['number']} holds no outside data: add a source "
                             "on the Datasets page and freeze a new version.")
        class_ids = []
    d = mtype["defaults"]
    try:
        epochs = int(form.get("epochs") or d["epochs"])
        input_px = int(form.get("input") or d["input"])
        seed = int(form.get("seed") or d["seed"])
        val_every = int(form.get("val_every") or d.get("val_every", 1))
    except ValueError:
        raise ValueError("Epochs, input size, seed and \"validate every\" must be whole numbers.") from None
    if not 1 <= val_every <= 1000:
        raise ValueError("Validate every: between 1 and 1000 epochs.")
    augment = form.get("augment") or d["augment"]
    try:
        mosaic = float(form.get("mosaic") or d.get("mosaic", 0.0))
    except ValueError:
        raise ValueError("Mosaic is a chance from 0 to 1.") from None
    if not 0.0 <= mosaic <= 1.0:
        raise ValueError("Mosaic is a chance from 0 to 1.")
    if mosaic and not mtype.get("mosaic"):
        raise ValueError(f"{mtype['name']} has no mosaic option.")
    if mosaic and augment == "none":
        raise ValueError("Mosaic needs an augmentation preset with geometry (not \"none\").")
    if not 1 <= epochs <= 1000:
        raise ValueError("Epochs must be between 1 and 1000.")
    if input_px not in mtype["inputs"]:
        raise ValueError(f"Input size must be one of {mtype['inputs']} for {mtype['name']}.")
    if augment not in mtype["presets"]:
        raise ValueError(f"Unknown augmentation preset {augment!r}.")
    names = {c["id"]: c["name"] for c in manifest["classes"]}
    class_names = [outside.CLASS_NAME] if data == "outside" else [names[i] for i in class_ids]
    if mtype.get("modeldef"):                 # a real model type: S6's arch and arch key (D53, D54)
        import importlib

        from app import modeldefs
        mod = importlib.import_module(mtype["modeldef"])
        arch = getattr(mod, "train_arch", mod.arch)(mtype["size"], input_px, class_names, **mtype.get("arch_kw", {}))
        key = modeldefs.arch_key(arch)
    else:
        arch = {"kind": mtype["kind"], "family": mtype["family"], "size": mtype["size"],
                "variant": mtype.get("variant") or "", "input": [input_px, input_px],
                "classes": class_names, "licence": mtype.get("licence", "")}
        key = arch_key(mtype, input_px, len(class_names))
    train = {"model_type": mtype_key, "trainer": mtype["trainer"], "data": data,
             # "outside" = what the version holds; what a run really trained on is in
             # recorded[].outside_used, written by the trainer
             "dataset": {"version": manifest["number"], "hash": manifest["hash"],
                         "outside": [{"key": o["key"], "licence": o["licence"]}
                                     for o in manifest.get("outside", [])]},
             "class_ids": class_ids, "tile": input_px, "epochs": epochs, "augment": augment,
             "augment_key": samples.PRESET_KEYS.get(augment, augment),     # QE PR 71: a stable key beside the name
             "seed": seed, "start": start, "val_every": val_every,
             **({"patience": d["patience"]} if d.get("patience") else {}),
             **({"mosaic": mosaic, "mosaic_off_last": MOSAIC_OFF_LAST} if mtype.get("mosaic") else {})}
    return key, {"arch": arch, "train": train}
