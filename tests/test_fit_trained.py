"""S11's first item: a trained model through S6's convert job at each export size, calibrated on tiles of its own
training split (app/fit/trained.py). Synthetic outside images (tests/test_outside_data.make_outside), a fake 8-bit
step and a fake compiler; the weights loader of the real step on the YOLOX checkout when it is set up."""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from app import config, modeldefs
from app.datasets import versions
from app.evaluate import listing
from app.fit import convert, trained
from app.jobctl import JobControl, JobError
from app.modeldefs import yolox
from tests.dataset_fixtures import dive, fake_export
from tests.test_app_skeleton import client_for
from tests.test_outside_data import make_outside

MID = "m1-yolox-nano-conv-256-c1"


def make_model(folder: Path, outside: Path, data="outside", best=True) -> Path:
    """A project with a version holding Urchinbot and a model trained on it (recipe as the trainer writes it)."""
    fake_export(folder, dive("reef", 1, 6) + dive("cove", 2, 2) + dive("wall", 3, 1))
    number = versions.freeze(folder, outside_keys=["urchinbot"], outside_dir=outside)["number"]
    mdir = folder / "models" / MID
    (mdir / "checkpoints").mkdir(parents=True)
    if best:
        (mdir / "checkpoints" / "best.pt").write_bytes(b"trained weights")
    (mdir / "recipe.json").write_text(json.dumps({"arch": yolox.arch("nano", 256, ["urchin"]), "train": {
        "model_type": "yolox-nano-conv", "trainer": "yolox", "data": data, "tile": 256, "seed": 0,
        "dataset": {"version": number, "hash": "h", "outside": [{"key": "urchinbot", "licence": "CC-BY-4.0"}]},
        "eval_scale": {"raw": 2.0, "factor": 1.5}, "eval_overlap": 128}}))
    return mdir


@pytest.fixture
def site(tmp_path):
    outside = make_outside(tmp_path / "outside")
    folder = tmp_path / "data" / "projects" / "p"
    return folder, outside, make_model(folder, outside)


@pytest.fixture
def jc(tmp_path):
    c = JobControl(tmp_path / "jobs")
    c.register(convert.convert_kind())
    yield c
    c.close()


def fake(p: dict) -> dict:
    return {**p, "compiler": "tests.fake_compiler", "tool_python": sys.executable, "int8_module": "tests.fake_int8"}


def wait_done(jc, jid, timeout=30.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        s = jc.status(jid)
        if s["state"] in ("done", "error"):
            return s
        time.sleep(0.05)
    raise AssertionError(f"timed out in state {jc.status(jid)['state']}")


def test_params_put_each_size_in_the_models_own_fit_folder_with_its_weights(site, tmp_path):
    folder, outside, mdir = site
    p = trained.params(folder, MID, 192, "pi", tmp_path / "tools", outside)
    assert Path(p["folder"]) == mdir / "fit" / "yolox-nano-conv-192-c1" and p["arch"]["input"] == [192, 192]
    t = p["trained"]
    assert t["model"] == MID and t["trained_px"] == 256 and t["sha256"] == trained.sha256_file(mdir / "checkpoints" / "best.pt")
    assert (t["tiles"], t["seed"]) == (trained.CALIB_TILES, trained.CALIB_SEED)
    assert json.loads((mdir / "recipe.json").read_text())["arch"]["input"] == [256, 256]   # the model's own untouched


@pytest.mark.parametrize("change, why", [
    ({"best": False}, "no checkpoints/best.pt"),
    ({"outside": None}, "outside_data_dir is not set"),
    ({"px": 200}, "multiples of 32"),
])
def test_what_cannot_be_converted_is_refused_with_the_reason(tmp_path, change, why):
    outside = make_outside(tmp_path / "outside")
    folder = tmp_path / "data" / "projects" / "p"
    make_model(folder, outside, data=change.get("data", "outside"), best=change.get("best", True))
    with pytest.raises(JobError, match=why):
        trained.params(folder, MID, change.get("px", 256), "pi", tmp_path / "tools",
                       None if "outside" in change else outside)


def test_a_family_without_a_trained_export_is_refused():
    with pytest.raises(JobError, match="has no trained export yet"):
        trained.arch_at({"arch": {"family": "plainseg", "kind": "segmenter"}}, 256)


def test_the_job_calibrates_on_training_tiles_and_fit_json_names_weights_and_calibration(site, jc, tmp_path):
    folder, outside, mdir = site
    p = trained.params(folder, MID, 192, "fakecam", tmp_path / "tools", outside)
    assert wait_done(jc, jc.submit("convert", fake(p)))["state"] == "done"
    fdir = Path(p["folder"])
    rec = json.loads((fdir / "recipe.json").read_text())
    assert rec["arch"]["input"] == [192, 192] and rec["weights"]["kind"] == "trained"
    assert rec["weights"]["sha256"] == p["trained"]["sha256"] and rec["weights"]["trained_px"] == 256
    # what the bench's images stage reads (D116): the export size as the tile, the model's eval factor
    assert rec["train"]["tile"] == 192 and rec["train"]["trained_tile"] == 256 and rec["train"]["eval_scale"]["factor"] == 1.5
    tiles = np.load(fdir / "int8" / trained.CALIB_FILE)
    assert tiles.dtype == np.uint8 and tiles.shape == (2, 192, 192, 3)      # Urchinbot's 2 training images, 1 tile each
    cal = json.loads((fdir / "int8" / trained.CALIB_RECORD).read_text())
    assert cal["split"] == "train" and cal["images"] == 2 and cal["sha256"] == trained.sha256_file(fdir / "int8" / trained.CALIB_FILE)
    assert sorted(f["file"] for f in cal["from"]) == ["images/im0.JPG", "images/im1.JPG"]   # never valid or test
    assert cal["outside"][0]["key"] == "urchinbot" and cal["outside"][0]["attribution"]
    fit = convert.read_fit(fdir, "fakecam")
    assert fit["converts"] and fit["weights"] == "trained" and fit["model"]["sha256"] == p["trained"]["sha256"]
    assert fit["calibration"]["tiles"] == 2 and fit["calibration"]["split"] == "train"
    assert fit["clamp"]["percentile"] == 99.9                     # D118: carried from int8.json to the top of fit.json
    # the same seed picks the same tiles again
    again = trained.prepare({**p, "trained": p["trained"]}, tmp_path / "again")
    assert again["from"] == cal["from"] and again["sha256"] == cal["sha256"]


def test_changed_weights_after_queueing_stop_the_job(site, jc, tmp_path):
    folder, outside, mdir = site
    p = trained.params(folder, MID, 256, "fakecam", tmp_path / "tools", outside)
    (mdir / "checkpoints" / "best.pt").write_bytes(b"newer weights")
    s = wait_done(jc, jc.submit("convert", fake(p)))
    assert s["state"] == "error", s
    assert "changed since this job was queued" in json.dumps(s), s


def test_the_model_list_offers_fit_to_cameras_and_queues_every_size_and_camera(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    outside = make_outside(tmp_path / "outside")
    cfg = tmp_path / "config.local.toml"
    cfg.write_text(f'data_dir = "{data}"\nvideo_roots = []\noutside_data_dir = "{outside}"\n')
    client = client_for(cfg)
    client.post("/projects", data={"name": "p"})
    folder = data / "projects" / "p"
    mdir = make_model(folder, outside)
    real = trained.params
    monkeypatch.setattr(trained, "params", lambda *a, **k: fake(real(*a, **k)))
    try:
        assert "Fit to cameras" in client.get("/p/p/models").text
        html = client.post(f"/p/p/models/{MID}/fit").text
        assert "12 conversions queued" in html
        assert "is already waiting" in client.post(f"/p/p/models/{MID}/fit").text      # nothing queued twice
        jcl = client.app.state.jobctl(config.load(cfg))
        end = time.monotonic() + 60
        while time.monotonic() < end and not all(j["state"] in ("done", "error") for j in jcl.list()):
            time.sleep(0.1)
        assert [j["state"] for j in jcl.list()] == ["done"] * 12
        fits = listing.fitted(mdir)
        assert [(f["px"], f["camera"]) for f in fits] == [(px, c) for px in trained.SIZES for c in ("pi", "n6", "ae3")]
        html = client.get("/p/p/models").text
        assert "8-bit files, trained at 256 px" in html and "416 px · AE3: converts" in html
        assert listing.row(folder, MID)["status"] == "converted"
    finally:
        client.app.state.close_jobs()


@pytest.mark.skipif(not (modeldefs.tools_dir() / "third_party" / "YOLOX" / "yolox" / "__init__.py").is_file(),
                    reason="YOLOX checkout not found under tools_dir/third_party (set the tools up)")
def test_the_real_step_loads_best_pt_into_the_export_at_another_size(tmp_path):
    import torch
    from app.fit import to_int8
    arch = yolox.arch("nano", 256, ["urchin"])
    model = yolox.build_model(arch)
    torch.manual_seed(3)
    with torch.no_grad():
        for v in model.parameters():            # weights only: a random running variance would go negative
            v.add_(torch.randn_like(v) * 0.05)
    torch.save({"model": model.state_dict()}, tmp_path / "best.pt")
    w = {"file": str(tmp_path / "best.pt"), "sha256": trained.sha256_file(tmp_path / "best.pt")}
    loaded = to_int8.load_trained({**arch, "input": [192, 192]}, w)
    x = torch.rand(1, 3, 192, 192) * 255
    with torch.no_grad():
        want = yolox.export_module(model.eval())(x)
        got = loaded(x)
    assert all(torch.allclose(a, b) for a, b in zip(want, got)) and got[0].shape[-2:] == (24, 24)
    with pytest.raises(SystemExit, match="sha256 differs"):
        to_int8.load_trained(arch, {**w, "sha256": "0" * 64})


@pytest.mark.skipif(not (modeldefs.tools_dir() / "third_party" / "YOLOX" / "yolox" / "__init__.py").is_file(),
                    reason="YOLOX checkout not found under tools_dir/third_party (set the tools up)")
def test_d118_clamps_each_conv_block_at_its_percentile_and_the_export_carries_them():
    import torch
    from app.fit import to_int8
    a = yolox.arch("nano", 64, ["urchin"])
    tiles = np.random.default_rng(1).integers(0, 255, (4, 64, 64, 3)).astype(np.uint8)
    x = torch.from_numpy(tiles[:1].astype(np.float32).transpose(0, 3, 1, 2).copy())
    plain = yolox.build(a)
    with torch.no_grad():
        want = plain(x)
    full = yolox.clamp_activations(plain, tiles, 100.0)           # at the 100th percentile nothing seen is cut
    with torch.no_grad():
        assert all(torch.allclose(p, q) for p, q in zip(want, plain(x)))
    model = yolox.build(a)
    model.load_state_dict(plain.state_dict())
    bounds = yolox.clamp_activations(model, tiles, 50.0)
    assert len(bounds) == len(full) > 50 and all(b["bound"] <= f["bound"] for b, f in zip(bounds, full))
    with torch.no_grad():
        cut = model(x)
    assert any(not torch.allclose(p, q) for p, q in zip(want, cut))   # a median clamp changes the outputs
    assert to_int8.CLAMP_PCT == 99.9


CONVERT_PY = modeldefs.tools_dir() / "convert-venv" / "bin" / "python"
FOLD_CHECK = r"""
import json, sys, numpy as np, tensorflow as tf
from app.fit.fold_clamp import fold
rng = np.random.default_rng(0)
w1 = tf.constant(rng.normal(0, 1, (3, 3, 3, 4)).astype(np.float32))
w2 = tf.constant(rng.normal(0, 1, (1, 1, 4, 2)).astype(np.float32))
@tf.function(input_signature=[tf.TensorSpec((1, 8, 8, 3), tf.float32)])
def f(x):
    y = tf.nn.conv2d(x, w1, 1, "SAME")
    y = tf.minimum(y, 0.5)                               # the clamp
    return tf.nn.conv2d(y, w2, 1, "VALID")
def rep():
    for _ in range(20): yield [rng.uniform(0, 1, (1, 8, 8, 3)).astype(np.float32)]
c = tf.lite.TFLiteConverter.from_concrete_functions([f.get_concrete_function()], f)
c.optimizations = [tf.lite.Optimize.DEFAULT]; c.representative_dataset = rep
c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
c.inference_input_type = c.inference_output_type = tf.int8
d = sys.argv[1]
open(d + "/a.tflite", "wb").write(c.convert())
res = fold(d + "/a.tflite", d + "/b.tflite")
def ops(p):
    from tensorflow.lite.tools import flatbuffer_utils as fu
    md = fu.read_model(p)
    return sorted({max(md.operatorCodes[o.opcodeIndex].builtinCode, md.operatorCodes[o.opcodeIndex].deprecatedBuiltinCode) for o in md.subgraphs[0].operators})
def run(p, x):
    it = tf.lite.Interpreter(p); it.allocate_tensors()
    i, o = it.get_input_details()[0], it.get_output_details()[0]
    it.set_tensor(i["index"], x); it.invoke(); return it.get_tensor(o["index"]).astype(int)
x = rng.integers(-128, 127, (1, 8, 8, 3)).astype(np.int8)
from tensorflow.lite.python import schema_py_generated as schema
MIN = schema.BuiltinOperator.MINIMUM
print(json.dumps({**res, "min_before": MIN in ops(d + "/a.tflite"), "min_after": MIN in ops(d + "/b.tflite"),
                  "max_step_diff": int(np.abs(run(d + "/a.tflite", x) - run(d + "/b.tflite", x)).max())}))
"""


@pytest.mark.skipif(not CONVERT_PY.is_file(), reason="the conversion environment is not set up")
def test_d118_folds_each_clamp_into_the_int8_range_of_the_tensor_it_clamps(tmp_path):
    import subprocess
    repo = Path(__file__).resolve().parents[1]
    done = subprocess.run([str(CONVERT_PY), "-c", FOLD_CHECK, str(tmp_path)], capture_output=True, text=True,
                          env={"PYTHONPATH": str(repo), "PATH": "/usr/bin:/bin"}, cwd=tmp_path, timeout=300)
    got = json.loads(done.stdout.strip().splitlines()[-1])
    assert got["folded"] == 1 and got["left_in_place"] == 0
    assert got["min_before"] and not got["min_after"]          # the MINIMUM op is gone
    assert got["max_step_diff"] <= 1                           # same outputs to within one int8 step


def test_d122_a_model_of_nicks_frames_is_calibrated_on_its_versions_train_split(tmp_path, jc):
    """D122 (Lead call, lead 8): no outside data needed; the tiles come from the version's own train split."""
    folder = tmp_path / "data" / "projects" / "p"
    fake_export(folder, dive("reef", 1, 6) + dive("cove", 2, 2) + dive("wall", 3, 1))
    number = versions.freeze(folder)["number"]
    from app.datasets import loaders
    train = loaders.run_frames(loaders.detector_samples(folder, number, "train", [1, 3])["samples"], [1, 3])
    train_files = {s["file"] for part in train for s in part}
    mdir = folder / "models" / "m1-yolox-nano-conv-256-c2"
    (mdir / "checkpoints").mkdir(parents=True)
    (mdir / "checkpoints" / "best.pt").write_bytes(b"trained on Nick's frames")
    (mdir / "recipe.json").write_text(json.dumps({"arch": yolox.arch("nano", 256, ["purple urchin", "sea star"]), "train": {
        "model_type": "yolox-nano-conv", "trainer": "yolox", "data": "project", "tile": 256, "seed": 0,
        "class_ids": [1, 3], "dataset": {"version": number, "hash": "h"},
        "eval_scale": {"raw": 1.0, "factor": 1.0}, "eval_overlap": 32}}))
    p = trained.params(folder, mdir.name, 192, "fakecam", tmp_path / "tools", None)    # no outside_data_dir needed
    assert wait_done(jc, jc.submit("convert", fake(p)))["state"] == "done"
    cal = json.loads((Path(p["folder"]) / "int8" / trained.CALIB_RECORD).read_text())
    assert cal["data"] == "project" and cal["outside"] == [] and cal["images"] == len(train_files) > 0
    assert {f["file"] for f in cal["from"]} <= train_files                  # never a valid or test frame
    assert convert.read_fit(Path(p["folder"]), "fakecam")["converts"]


@pytest.mark.skipif(not (modeldefs.tools_dir() / "third_party" / "YOLOX" / "yolox" / "__init__.py").is_file(),
                    reason="YOLOX checkout not found under tools_dir/third_party (set the tools up)")
def test_d122_a_trained_yoloxproto_loads_into_its_export_with_the_clamp(tmp_path):
    import torch
    from app.fit import to_int8
    from app.modeldefs import yoloxproto
    a = yoloxproto.arch("nano", 256, ["urchin"])
    assert trained.arch_at({"arch": a}, 192)["input"] == [192, 192]          # now offered (not "no trained export")
    model = yoloxproto.build(a)
    torch.save({"model": model.state_dict()}, tmp_path / "best.pt")
    w = {"file": str(tmp_path / "best.pt"), "sha256": trained.sha256_file(tmp_path / "best.pt")}
    loaded = to_int8.load_trained(a, w)
    x = torch.rand(1, 3, 256, 256) * 255
    with torch.no_grad():
        want, got = model(x), loaded(x)
    assert len(got) == len(yoloxproto.OUTPUT_NAMES) == 4 and all(torch.allclose(p, q) for p, q in zip(want, got))
    bounds = yolox.clamp_activations(loaded, (np.random.default_rng(0).random((2, 256, 256, 3)) * 255).astype(np.uint8), 99.9)
    assert len(bounds) > 100                                               # the YOLOX blocks and the proto head
