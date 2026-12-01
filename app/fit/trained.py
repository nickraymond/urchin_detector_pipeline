"""A trained model through S6's convert job (S11's first item): the model's own `checkpoints/best.pt` exported at one
input size, calibrated on tiles from the model's own training split instead of D55's seeded noise.

    <project>/models/<model id>/fit/<arch key at that size>/
        recipe.json         arch at the export size; weights (file, sha256, trained size); train (eval factor, the
                            export size as the tile, the overlap at that tile): what the bench's images stage reads
        int8/calibration.npy   the calibration tiles, N x px x px x 3 uint8 RGB (kept: the Pi's QDQ step reads them)
        int8/calibration.json  where each tile came from (image file and size in bytes, tile origin) and the file's sha256
        int8/..., targets/<camera>/fit.json   as for any candidate (app/fit/convert.py)

YOLOX is fully convolutional, so one set of weights exports at any multiple of 32; the training size is recorded beside
the export size. The tiles are cut as the evaluate job cuts a frame (D90: the model's eval factor, then tiles of the
export size), so they show the model urchins at the scale it learned. A model trained on outside data is calibrated on
the outside training images (D117); one trained on Nick's frames on its version's own train split, on the laptop (Lead
call D122, lead 8). Any family whose model definition has build_model and export_module (YOLOX today; yoloxproto once
it has them)."""

from __future__ import annotations

import copy
import hashlib
import json
import random
from pathlib import Path

from app import modeldefs
from app.fit import convert
from app.jobctl import JobError

SIZES = (192, 256, 320, 416)        # px; the tile-size sweep's sizes (D96)
CALIB_TILES, CALIB_SEED = 100, 0    # Lead call (builder 9, for lead 6): one tile from each of 100 training images
CALIB_FILE, CALIB_RECORD = "calibration.npy", "calibration.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fit_folder(mdir: Path, arch: dict) -> Path:
    return Path(mdir) / "fit" / modeldefs.arch_key(arch)


def arch_at(recipe: dict, px: int) -> dict:
    """The model's arch at another square input size; refused for what cannot be exported that way."""
    import importlib
    arch = copy.deepcopy(recipe.get("arch") or {})
    mod = modeldefs.FAMILIES.get(arch.get("family"))
    fam = importlib.import_module(mod) if mod else None
    if fam is None or not (hasattr(fam, "build_model") and hasattr(fam, "export_module")):
        raise JobError(f"Model family {arch.get('family')!r} has no trained export yet (its model definition needs "
                       "build_model and export_module), so it cannot be fitted to the cameras from trained weights.")
    arch["input"] = [int(px), int(px)]
    problems = modeldefs.check(arch)
    if problems:
        raise JobError(f"Cannot export this model at {px} px: " + "; ".join(problems) + ".")
    return arch


def params(project_folder: Path, model_id: str, px: int, camera: str, tools_dir: Path, outside_dir,
           redo: bool = False, fit: dict | None = None) -> dict:
    """The convert job's params for one trained model x one size x one camera."""
    from app.train import models
    mdir = models.root(project_folder) / model_id
    recipe = models.read_recipe(mdir)
    best = mdir / "checkpoints" / "best.pt"
    if not best.is_file():
        raise JobError(f"{model_id} has no checkpoints/best.pt (no validated epoch yet): nothing to convert.")
    t = recipe.get("train") or {}
    if not (t.get("eval_scale") or {}).get("factor") or not t.get("tile"):
        raise JobError(f"{model_id}'s recipe has no eval factor or tile size, so its calibration tiles cannot be cut "
                       "as the evaluate job cuts frames (D90).")
    if t.get("data") == "outside" and not outside_dir:
        raise JobError("outside_data_dir is not set in config.local.toml: the calibration tiles need it.")
    arch = arch_at(recipe, px)
    p = convert.params(arch, camera, project_folder, tools_dir, redo=redo, fit=fit)
    p["folder"] = str(fit_folder(mdir, arch))
    p["trained"] = {"project": str(project_folder), "model": model_id, "weights": str(best),
                    "sha256": sha256_file(best), "trained_px": int(t["tile"]), "outside_dir": str(outside_dir) if outside_dir else None,
                    "tiles": CALIB_TILES, "seed": CALIB_SEED}
    return p


def _pick(train: list[dict], factor: float, px: int, overlap: int, n: int, seed: int):
    """n tiles from n training images (seeded), one tile each, cut as the evaluate job cuts a frame."""
    import numpy as np
    from app.evaluate.worker import cut
    rng = random.Random(seed)
    chosen = rng.sample(range(len(train)), min(n, len(train)))
    tiles, where = [], []
    for i in chosen:
        _, _, cuts = cut(train[i], factor, px, overlap)
        ox, oy, tile = cuts[rng.randrange(len(cuts))]
        tiles.append(tile)
        where.append({"file": train[i]["file"], "bytes": train[i].get("bytes"), "origin": [ox, oy]})
    return np.stack(tiles).astype(np.uint8), where


def prepare(job: dict, folder: Path) -> dict:
    """Before the 8-bit step: recipe.json and the calibration tiles. Returns the calibration record."""
    import numpy as np
    from app.train import tiles as ttiles
    from app.train import yolox as trainer
    from app.train import models
    tr = job["trained"]
    project = Path(tr["project"])
    recipe = models.read_recipe(models.root(project) / tr["model"])
    t, arch = recipe["train"], job["arch"]
    px = int(arch["input"][0])
    if sha256_file(Path(tr["weights"])) != tr["sha256"]:
        raise RuntimeError(f"{tr['weights']} changed since this job was queued (the run went on?): queue it again.")
    version = int(t["dataset"]["version"])
    if t.get("data") == "outside":
        got, used = trainer.outside_samples(project, version, tr["outside_dir"])
    else:            # D117 lifted (Lead call, lead 8): the version's own train split of Nick's frames, on the laptop
        from app.datasets import loaders
        ids = [int(i) for i in t.get("class_ids") or []]
        full, boxes_only = loaders.run_frames(loaders.detector_samples(project, version, "train", ids)["samples"], ids)
        got, used = {"train": full + boxes_only}, []
        if not got["train"]:
            raise RuntimeError(f"Dataset version {version} has no training frame for {tr['model']}'s classes.")
    factor = t["eval_scale"]["factor"]
    overlap = ttiles.overlap(got["train"], factor, px)
    calib, where = _pick(got["train"], factor, px, overlap, int(tr["tiles"]), int(tr["seed"]))
    record = {"source": "the model's own training split", "data": t["data"], "dataset_version": t["dataset"]["version"],
              "dataset_hash": t["dataset"].get("hash"), "outside": used, "split": "train",
              "images": len(where), "tiles": int(calib.shape[0]), "seed": int(tr["seed"]),
              "prepared_as": "the evaluate job's tiles (D90): eval factor, then tiles of the export size",
              "factor": factor, "tile_px": px, "overlap": overlap, "pixels": "RGB 0-255, as in training",
              "from": where}
    out = Path(folder) / "int8"
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / (CALIB_FILE + ".part.npy")
    np.save(tmp, calib)
    tmp.replace(out / CALIB_FILE)
    record["sha256"] = sha256_file(out / CALIB_FILE)
    (out / CALIB_RECORD).write_text(json.dumps(record, indent=1))
    weights = {"kind": "trained", "model": tr["model"], "file": tr["weights"], "sha256": tr["sha256"],
               "trained_px": tr["trained_px"], "export_px": px}
    fit_train = {k: t[k] for k in ("model_type", "trainer", "data", "dataset", "eval_scale", "seed") if k in t}
    fit_train.update({"tile": px, "trained_tile": tr["trained_px"], "eval_overlap": overlap,
                      "eval_overlap_capped": overlap < ttiles.wanted_overlap(got["train"], factor)})
    models.write_json(Path(folder) / "recipe.json", {"arch": arch, "weights": weights, "train": fit_train})
    return record
