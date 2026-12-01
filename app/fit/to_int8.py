"""PyTorch -> ONNX -> 8-bit TFLite for one recipe. Runs INSIDE a tool environment (D51), started by the
convert worker as `<tools_dir>/<env>/bin/python -m app.fit.to_int8 <recipe.json> <int8 dir>` with the repo
on PYTHONPATH. Imports only `app.modeldefs`, `app.sidecars` and `app.fit.fold_clamp` from this repo.

The route is the earlier work's (`ADIN_SPI_OpenMV/ml/yolox_urchin/export.py`): classic ONNX exporter,
then `onnx2tf -oiqt` with a calibration file. Changes: seeded weights and seeded noise calibration for
untrained models (D55), a trained model's best.pt and tiles of its training split (S11); an optional onnxsim pass (D56); every step leaves its file, and int8.json says
how the result was made. A failure exits non-zero after printing the reason; the worker turns that into
a fit report ("does not convert"), not a job error.

Leaves in <int8 dir>: model.onnx (and model_sim.onnx), model_int8.tflite, int8.json; the calibration files and
onnx2tf's other outputs are removed; onnx2tf's own log goes to
this process's output (the worker saves it as convert.log).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

from app import sidecars

CALIB_IMAGES = 20
SEED = 0
TILES_FILE, TILES_RECORD = "calibration.npy", "calibration.json"     # a trained model's (app/fit/trained.py)
CLAMP_PCT, CLAMP_FILE = 99.9, "clamp.json"      # D118 (Lead call, lead 6): a trained model's activation clamp


def quantised_files(tf_dir: Path) -> list[Path]:
    """onnx2tf's full-integer files in `tf_dir`, without macOS "._" sidecars (exFAT data disk)."""
    return sorted(sidecars.real(tf_dir.glob("*_full_integer_quant.tflite")))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def repo_version(repo: Path | None = None) -> dict:
    """This repository's own commit and whether files differ from it: the version of `app/modeldefs/` and
    of this converter (spec stage 8: every run records its code version; QE PR 76)."""
    repo = repo or Path(__file__).resolve().parents[2]
    if not (repo / ".git").exists():                 # a copy of the code that is not a git checkout
        return {"commit": None, "dirty": None}
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True,
                                check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=repo,
                                    capture_output=True, text=True, check=True).stdout.strip())
        return {"commit": commit, "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def write_licence(arch: dict, folder: Path) -> Path | None:
    """A recipe with a licence mark (Roboflow's PML 1.0, evaluation only) gets the licence's full text next to
    everything made from it: PML section 7 asks for the text "with all copies or substantial portions of the
    Software" (QE PR 78). Copied from the installed package, so it is the text of the version that was used."""
    want = arch["code"]["commit"]
    if not arch.get("licence_mark") or not want.startswith("pip:"):
        return None
    name = want[4:].partition("==")[0]
    texts = [f for f in (metadata.files(name) or []) if Path(str(f)).name.upper().startswith(("LICENSE", "LICENCE"))]
    if not texts:
        raise SystemExit(f"{name} is marked \"{arch['licence_mark']}\" but its package holds no licence text to "
                         "keep with the results. Fix: set the tools up again.")
    out = Path(folder) / f"LICENSE-{arch['licence']}.txt"
    out.write_text(texts[0].read_text())
    return out


def code_version(arch: dict) -> str:
    """What model code is really on this machine, checked against the recipe's `code.commit`."""
    from app import modeldefs
    want = arch["code"]["commit"]
    if want.startswith("pip:"):
        name, _, pin = want[4:].partition("==")
        have = metadata.version(name)
        if pin and have != pin:
            raise SystemExit(f"{name} {have} is installed in this tool environment, the recipe asks for {pin}. "
                             "Fix: set the tools up again.")
        return f"pip:{name}=={have}"
    family = sys.modules.get(modeldefs.FAMILIES[arch["family"]])
    checkout = getattr(family, "CHECKOUT", None)
    if not checkout:
        return want                                   # this repository's own code
    head = (modeldefs.tools_dir() / "third_party" / checkout / ".git" / "HEAD").read_text().strip()
    if head != want:
        raise SystemExit(f"The {checkout} checkout is at {head[:12]}, the recipe asks for {want[:12]}. "
                         "Fix: set the tools up again.")
    return head


def load_trained(arch: dict, weights: dict):
    """A trained model's best.pt (the EMA validation kept) in the family's full model, exported as its raw maps; the
    file is checked against the sha256 the job was queued with. YOLOX only (app/fit/trained.py refuses others)."""
    import importlib
    import torch
    from app import modeldefs
    path = Path(weights["file"])
    if sha256(path) != weights["sha256"]:
        raise SystemExit(f"{path} is not the file this job was queued with (sha256 differs): queue it again.")
    family = importlib.import_module(modeldefs.FAMILIES[arch["family"]])
    model = family.build_model(arch)
    state = torch.load(path, map_location="cpu", weights_only=True)["model"]
    mine = model.state_dict()
    model.load_state_dict({k: v.to(mine[k].dtype) for k, v in state.items()})
    return family.export_module(model.eval())


def main(argv: list[str]) -> None:
    recipe = json.loads(Path(argv[1]).read_text())
    out = Path(argv[2])
    out.mkdir(parents=True, exist_ok=True)
    arch = recipe["arch"]
    t0 = time.time()
    write_licence(arch, out.parent)                  # before anything is made, so a failed step has it too

    import numpy as np
    import torch
    from app import modeldefs

    settings = modeldefs.export_settings(arch)
    torch.manual_seed(SEED)
    weights = recipe.get("weights")                   # a trained model's best.pt (S11, app/fit/trained.py); none in S6
    model = load_trained(arch, weights) if weights else modeldefs.build(arch)
    version = code_version(arch)
    h, w = arch["input"]
    names = arch["outputs"]["names"]
    clamp = None
    if weights:                  # D118: full int8 with a clamp per conv block at CLAMP_PCT of the training tiles
        import importlib
        tiles = np.load(out / TILES_FILE)
        from app.modeldefs import yolox as ydef
        fam = importlib.import_module(modeldefs.FAMILIES[arch["family"]])
        # YOLOX's clamp works on any model built from YOLOX's BaseConv blocks (yoloxproto included)
        bounds = getattr(fam, "clamp_activations", ydef.clamp_activations)(model, tiles, CLAMP_PCT)
        (out / CLAMP_FILE).write_text(json.dumps(bounds, indent=1))
        b = [x["bound"] for x in bounds]
        clamp = {"percentile": CLAMP_PCT, "where": "after each conv block (conv, BN, activation)",
                 "from": f"the calibration tiles (int8/{TILES_FILE}, the training split)", "layers": len(b),
                 "bound_median": float(np.median(b)), "bound_max": max(b), "file": f"int8/{CLAMP_FILE}",
                 "why": "D118: 8-bit ranges set by a few outlier tiles left ordinary tiles one or two steps"}
        print(f"[to_int8] clamp at p{CLAMP_PCT} after {len(b)} conv blocks", flush=True)

    onnx_path = out / "model.onnx"
    print(f"[to_int8] ONNX export, opset {settings['opset']}", flush=True)
    torch.onnx.export(model, torch.randn(1, 3, h, w), str(onnx_path), opset_version=settings["opset"],
                      dynamo=False, input_names=["images"], output_names=names)
    source = onnx_path
    if settings["simplify"]:
        import onnx
        import onnxsim                                 # its command line crashes printing a summary (DESIGN)
        print("[to_int8] onnxsim", flush=True)
        simplified, ok = onnxsim.simplify(onnx.load(str(onnx_path)))
        if not ok:
            raise SystemExit("onnxsim could not check its simplified model against the original.")
        source = out / "model_sim.onnx"
        onnx.save(simplified, str(source))

    # Calibration: a trained model's tiles from its training split (S11; prepared by the convert worker), else D55's
    # seeded noise. Raw 0-255 RGB either way, as in the earlier work (training used unnormalised pixels).
    calib_record = None
    if weights:
        calib = np.load(out / TILES_FILE).astype(np.float32)
        if calib.ndim != 4 or calib.shape[1:] != (h, w, 3):
            raise SystemExit(f"{TILES_FILE} holds tiles of shape {calib.shape[1:]}, the model takes {(h, w, 3)}.")
        calib_record = json.loads((out / TILES_RECORD).read_text())
        calib_record.pop("from", None)                # the per-tile list stays in its own file
        calib_record["file"] = f"int8/{TILES_FILE}"
    else:
        calib = np.random.default_rng(SEED).uniform(0, 255, (CALIB_IMAGES, h, w, 3)).astype(np.float32)
    np.save(out / "calib.npy", calib)
    # onnx2tf fetches a sample-data file from the internet unless it finds it in its working folder
    # (`ml/compile_gate_report.md`, "potholes"); nothing is downloaded here.
    np.save(out / "calibration_image_sample_data_20x128x128x3_float32.npy", calib[:CALIB_IMAGES, :128, :128] / 255.0)

    tf_dir = out / "tf"
    cmd = [str(Path(sys.executable).parent / "onnx2tf"), "-i", str(source), "-o", str(tf_dir), "-oiqt",
           "--non_verbose", "-cind", "images", str(out / "calib.npy"),
           "[[[[0.0,0.0,0.0]]]]", "[[[[1.0,1.0,1.0]]]]"]
    print("[to_int8] " + " ".join(cmd), flush=True)
    done = subprocess.run(cmd, cwd=out, stdout=sys.stdout, stderr=subprocess.STDOUT)
    quant = quantised_files(tf_dir)
    if done.returncode != 0 or len(quant) != 1:
        raise SystemExit(f"onnx2tf did not produce an 8-bit model (exit code {done.returncode}, "
                         f"{len(quant)} file(s)); its last lines are above.")
    # The 8-bit file's final name is what tells the job this step is done (D33), so it appears last and
    # whole: int8.json first, then the file under a temporary name, then one rename. A kill at any point
    # (Cancel ends the whole process group) leaves no model_int8.tflite, and the step runs again (QE PR 76).
    tflite = out / "model_int8.tflite"
    part = out / "model_int8.tflite.part"
    if clamp:                    # D118: the clamps become the int8 ranges of the tensors they clamp (app/fit/fold_clamp.py)
        from app.fit import fold_clamp
        clamp.update(fold_clamp.fold(str(quant[0]), str(part)))
        print(f"[to_int8] clamps folded into the int8 ranges: {clamp['folded']} ({clamp['left_in_place']} left)", flush=True)
    else:
        part.write_bytes(quant[0].read_bytes())
    (out / "int8.json").write_text(json.dumps({
        "arch_key": modeldefs.arch_key(arch), "input": [h, w], "outputs": names,
        "weights": "trained" if weights else "untrained, seeded", "seed": None if weights else SEED,
        "model": weights or None, "clamp": clamp,
        "calibration": calib_record or f"{CALIB_IMAGES} seeded noise images, 0-255 RGB (D55)",
        "export": settings, "code": version, "repo": repo_version(),
        "onnx_bytes": onnx_path.stat().st_size, "tflite_bytes": part.stat().st_size,
        "tflite_sha256": sha256(part),
        "versions": {name: metadata.version(name) for name in ("torch", "onnx", "onnx2tf", "tensorflow")},
        "seconds": round(time.time() - t0, 1),
    }, indent=1))
    os.replace(part, tflite)
    for name in ("calib.npy", "calibration_image_sample_data_20x128x128x3_float32.npy"):
        (out / name).unlink(missing_ok=True)         # seeded noise: the same files come back from SEED
    shutil.rmtree(tf_dir, ignore_errors=True)        # float and half-quantised copies: several times the model
    print(f"[to_int8] done: {tflite.name}, {tflite.stat().st_size} bytes", flush=True)


if __name__ == "__main__":
    main(sys.argv)
