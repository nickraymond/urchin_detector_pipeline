"""D123 (Lead call, lead 8): a bench card's images may be a project's own dataset version's test split ("<project>
v<n>"), frozen with their labels and outlines; an instance segmenter's board outputs (yoloxproto) are decoded into
masks, scored as the evaluate job scores them, and drawn as app/evaluate/overlays.py draws them. Synthetic frames."""

import json

import numpy as np
import pytest
import torch

from app import config
from app.bench import card, score
from app.datasets import versions
from tests.dataset_fixtures import dive, fake_export
from tests.test_bench_images import form

MODEL = "projects/p/models/m1-yoloxproto-nano-conv-64-c1/fit/yoloxproto-nano-conv-64-c1"


@pytest.fixture
def proj(tmp_path):
    data = tmp_path / "data"
    folder = data / "projects" / "p"
    fake_export(folder, dive("reef", 1, 6) + dive("cove", 2, 4) + dive("wall", 3, 4))
    (folder / "project.json").write_text(json.dumps({"name": "p"}))
    number = versions.freeze(folder)["number"]
    fdir = data / MODEL
    (fdir / "int8").mkdir(parents=True)
    (fdir / "int8" / "model_int8.tflite").write_bytes(b"int8 model")
    (fdir / "recipe.json").write_text(json.dumps({"arch": {"family": "yoloxproto", "classes": ["urchin"]}, "train": {
        "tile": 64, "eval_scale": {"factor": 0.5}, "eval_overlap": 8, "class_ids": [1]}}))
    p = tmp_path / "config.local.toml"
    p.write_text(f'data_dir = "{data}"\nvideo_roots = []\n[bench]\nfield_units = ["f"]\n')
    return config.load(p), data, folder, number


def test_a_card_takes_a_project_versions_test_split_with_labels_and_outlines(proj):
    cfg, data, folder, number = proj
    c = card.build(data, cfg.bench, form(models=f"{MODEL}/int8/model_int8.tflite", images_source=f"p v{number}",
                                         images_split="test", images_n="3"))
    im = c["images"]
    assert im["project"] == "p" and im["version"] == number and im["class_ids"] == [1] and 1 <= im["n"] <= 3
    first = im["images"][0]
    assert first["path"].startswith(str((folder / "datasets" / "images").resolve())) and first["labels"]
    assert first["polygons"] is not None and len(first["sha256"]) == 64
    assert score.label(im) == f"p v{number} test split (your own frames)"
    for over, why in (({"images_split": "train"}, "test split only"), ({"images_source": "nope v1"}, "no project 'nope'")):
        with pytest.raises(card.CardError, match=why):
            card.build(data, cfg.bench, form(models=f"{MODEL}/int8/model_int8.tflite",
                                             **{"images_source": f"p v{number}", "images_split": "test", **over}))


def fake_outputs(rng, k=4):
    """One 64 px tile's yoloxproto outputs, as float: three maps (4 + 1 + 1 + K), NHWC, and the K prototypes (16 x 16)."""
    maps = []
    for g in (8, 4, 2):
        m = rng.normal(0, 0.3, (1, g, g, 6 + k)).astype(np.float32)
        m[..., 2:4] = np.log(2.0)                          # boxes 2 cells wide
        m[..., 4:6] = 0.05
        maps.append(m)
    maps[0][0, 3, 3, 4:6] = 0.95                           # one confident object in the stride-8 map
    protos = rng.normal(0, 1, (1, 16, 16, k)).astype(np.float32)
    return maps, protos


def test_board_outputs_decode_into_the_same_masks_as_the_evaluate_jobs_decode():
    from app.evaluate import instance
    rng = np.random.default_rng(0)
    maps, protos = fake_outputs(rng)
    arch = {"family": "yoloxproto", "classes": ["urchin"], "outputs": {"protos": 4, "strides": [8, 16, 32]}}
    scale = 0.01
    q = [np.round(x / scale).astype(np.int32) for x in [protos, *maps[::-1]]]      # any order, integer with a scale
    det, masks = score.decode_instance_tile(q, [(scale, 0)] * 4, arch)
    want_det, want_masks = instance.decode([torch.from_numpy(np.round(m / scale) * scale).permute(0, 3, 1, 2)
                                            for m in maps],
                                           torch.from_numpy(np.round(protos / scale) * scale).permute(0, 3, 1, 2),
                                           1, [8, 16, 32], 0.01, 0.45, 100)[0]
    assert np.allclose(det, want_det) and len(masks) == len(want_masks) >= 1
    assert all(np.array_equal(a[2], b[2]) for a, b in zip(masks, want_masks))
    nchw = [np.transpose(x, (0, 3, 1, 2)) for x in q]                          # the ONNX layout reads the same
    assert np.allclose(score.decode_instance_tile(nchw, [(scale, 0)] * 4, arch)[0], det)
    with pytest.raises(score.ScoreError, match="neither a map"):
        score.decode_instance_tile([np.zeros((1, 8, 8, 7))], [None], arch)


def test_an_images_mask_line_and_its_overlay(tmp_path):
    from PIL import Image
    rng = np.random.default_rng(1)
    img = tmp_path / "f.png"
    Image.fromarray(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)).save(img)
    sample = {"file": "f.png", "image": str(img), "width": 64, "height": 64, "boxes": [[1, 20, 20, 12, 12]],
              "polygons": [[[20, 20, 32, 20, 32, 32, 20, 32]]], "ignore": []}
    maps, protos = fake_outputs(rng)
    arch = {"family": "yoloxproto", "classes": ["urchin"], "outputs": {"protos": 4, "strides": [8, 16, 32]}}
    dets = [score.decode_instance_tile([*maps, protos], [None] * 4, arch)]
    line, pic = score.image_instances(sample, {"factor": 1.0, "canvas": 64, "overlap": 8}, dets, [1])
    assert line["boxes"] and all(b[0] == 1 for b in line["boxes"]) and "mask_iou" in line
    out = tmp_path / "overlays" / "m" / "f.png"
    score.overlay(out, sample, line, pic)
    assert Image.open(out).size[0] > 0


def test_a_recipe_without_class_ids_is_labelled_by_its_class_names(proj):
    """Lead call, lead 8 (cards 53, 54): build_recipe can leave train.class_ids empty; arch.classes names them."""
    cfg, data, folder, number = proj
    rec = data / MODEL / "recipe.json"
    r = json.loads(rec.read_text())
    r["train"]["class_ids"] = []
    manifest = json.loads((folder / "datasets" / f"v{number}" / "manifest.json").read_text())
    obj = next(c for c in manifest["classes"] if c["kind"] == "object")
    name, cid = obj["name"], obj["id"]
    r["arch"]["classes"] = [name]
    rec.write_text(json.dumps(r))
    f = form(models=f"{MODEL}/int8/model_int8.tflite", images_source=f"p v{number}", images_split="test", images_n="2")
    assert card.build(data, cfg.bench, f)["images"]["class_ids"] == [cid]
    r["arch"]["classes"] = ["kraken"]
    rec.write_text(json.dumps(r))
    with pytest.raises(card.CardError, match="classes kraken are not classes of p v"):
        card.build(data, cfg.bench, f)


def test_a_project_image_card_runs_and_is_scored_end_to_end(tmp_path):
    """Lead 8 (card 53a stopped with KeyError 'boxes'): a project-image card through the worker's images stage and the
    scorer, on the laptop's own board (LiteRT agent, conversion environment), a YOLOX-shaped int8 file."""
    import subprocess
    from app.bench import run as runs, worker
    from app.bench.board import Model
    from app.bench.pi_board import PiBoard
    from app.bench.transport import LocalTransport
    from app.bench.units import Bench
    from tests.test_bench_images import _Ctl
    from tests.test_bench_onnxruntime import CONVERT_PY
    from tests.test_bench_score import YOLOX_LIKE, emitted
    if not CONVERT_PY.is_file():
        pytest.skip("no conversion environment (LiteRT, TensorFlow)")
    data = tmp_path / "data"
    folder = data / "projects" / "p"
    fake_export(folder, dive("reef", 1, 6) + dive("cove", 2, 4) + dive("wall", 3, 4))
    (folder / "project.json").write_text(json.dumps({"name": "p"}))
    number = versions.freeze(folder)["number"]
    rel = "projects/p/models/m1-yolox-nano-conv-64-c1/fit/yolox-nano-conv-64-c1"
    (data / rel / "int8").mkdir(parents=True)
    subprocess.run([str(CONVERT_PY), "-c", YOLOX_LIKE, str(data / rel / "int8" / "model_int8.tflite")], check=True,
                   capture_output=True)
    manifest = json.loads((folder / "datasets" / f"v{number}" / "manifest.json").read_text())
    obj = next(c for c in manifest["classes"] if c["kind"] == "object")
    (data / rel / "recipe.json").write_text(json.dumps({"arch": {"family": "yolox", "classes": [obj["name"]]}, "train": {
        "tile": 64, "eval_scale": {"factor": 0.5}, "eval_overlap": 8, "class_ids": []}}))       # ids by name (D123a)
    p = tmp_path / "config.local.toml"
    p.write_text(f'data_dir = "{data}"\nvideo_roots = []\n[bench]\nfield_units = ["f"]\n')
    cfg = config.load(p)
    name = f"{rel}/int8/model_int8"
    c = card.build(data, cfg.bench, form(models=f"{rel}/int8/model_int8.tflite", images_source=f"p v{number}",
                                         images_split="test", images_n="2"))
    c["number"] = 1
    run_folder = runs.run_dir(data, runs.reserve_run_id(data, 1))
    (run_folder / "card.json").write_text(json.dumps(c))
    board = PiBoard(Bench().unit("fake"), tmp_path / "pi", LocalTransport(tmp_path / "agent", runtime="litert",
                                                                          python=str(CONVERT_PY)))
    try:
        board.load(Model(name, data / rel / "int8" / "model_int8.tflite"))
        assert worker._images_stage(board, c, run_folder, _Ctl(after=99)) is False      # no KeyError 'boxes'
    finally:
        board.close()
    job = {"folder": str(run_folder), "data_dir": str(data), "laptop_python": str(CONVERT_PY)}
    score.run(job, _Ctl(after=999), emitted()[1])
    got = json.loads((run_folder / score.SCORE_NAME).read_text())
    m = got["models"][name]
    assert got["label"] == f"p v{number} test split (your own frames)" and m["images"] == c["images"]["n"]
    assert all(o["max_abs_diff"] == 0 for o in m["agreement"]["outputs"])   # the same tiles on both sides
    assert str(obj["id"]) in m["figures"]["board"]["classes"]
