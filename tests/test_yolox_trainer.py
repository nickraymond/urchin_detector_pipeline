"""S8 bite 4b: the YOLOX trainer (app/train/yolox.py) on the CPU with synthetic frames. Needs
Megvii's YOLOX checkout under tools_dir (D51); skipped where it is not there. Small on purpose:
YOLOX-Nano, 96 px canvases, 8 frames, 2 epochs."""

import numpy as np
import pytest
from PIL import Image

from app import modeldefs
from app.modeldefs import yolox as ydef

pytestmark = pytest.mark.skipif(
    not (modeldefs.tools_dir() / "third_party" / "YOLOX" / "yolox" / "__init__.py").is_file(),
    reason="YOLOX checkout not found under tools_dir/third_party (set the tools up)")


def frames(folder, n, split):
    out = []
    for i in range(n):
        rng = np.random.default_rng(100 * (split == "valid") + i)
        a = np.full((240, 320, 3), (20, 60, 120), np.uint8)
        boxes = []
        for k in range(3):
            x, y = int(rng.integers(10, 250)), int(rng.integers(10, 170))
            a[y:y + 50, x:x + 50] = (230, 200, 60) if k < 2 else (200, 60, 200)
            boxes.append([1 if k < 2 else 3, x, y, 50, 50])
        p = folder / f"{split}_{i}.png"
        Image.fromarray(a).save(p)
        out.append({"file": p.name, "image": str(p), "sha256": "", "width": 320, "height": 240,
                    "boxes": boxes, "checked": [1, 3], "ignore": [[0, 0, 30, 30]] if i == 0 else []})
    return out


@pytest.fixture
def run(tmp_path, monkeypatch):
    from app.datasets import loaders
    from app.train import models
    data = {s: frames(tmp_path, n, s) for s, n in (("train", 8), ("valid", 4))}
    monkeypatch.setattr(loaders, "detector_samples",
                        lambda folder, version, split, ids=None: {"samples": data[split], "left_out": []})
    monkeypatch.setattr(loaders, "verify_image", lambda s: None)
    recipe = {"arch": ydef.arch("nano", 96, ["purple urchin", "sea star"]),
              "train": {"dataset": {"version": 1, "hash": "x"}, "class_ids": [1, 3], "tile": 96,
                        "epochs": 2, "augment": "standard + blur + haze", "seed": 4, "batch": 4}}

    def make(name):
        mdir = models.create(tmp_path / name, modeldefs.arch_key(recipe["arch"]), recipe)
        return mdir, recipe
    return make


def trainer(mdir, recipe):
    from app.train.yolox import Trainer
    return Trainer(mdir, recipe, {"limits": {"device": "cpu", "threads": 2}})


def finish(t, mdir, epoch, step, stop=lambda: False):
    """The worker's loop in short: line first, then the checkpoint."""
    from app.train import worker
    rows = [r for r in __import__("app.train.models", fromlist=["x"]).read_metrics(mdir)]
    while epoch < 2:
        res = t.run_epoch(epoch, step, stop)
        if not res["done"]:
            t.save(epoch, res["step"])
            return rows
        rows.append({"epoch": epoch, **res["metrics"]})
        worker.write_metrics(mdir, rows)
        t.save(epoch + 1, 0)
        epoch, step = epoch + 1, 0
    return rows


def test_two_epochs_write_metrics_checkpoints_and_validation_frames(run):
    mdir, recipe = run("a")
    t = trainer(mdir, recipe)
    assert t.load() == (0, 0) and t.steps == 2
    d = t.describe()
    assert d["device"] == "cpu" and d["libraries"]["yolox"] == ydef.CODE["commit"] and d["train_frames"] == 8
    assert d["outside_used"] == [] and d["start_used"] == "scratch"
    assert d["frames_left_out_not_fully_checked"] == {"train": 0, "valid": 0}
    rows = finish(t, mdir, 0, 0)
    assert [r["epoch"] for r in rows] == [0, 1]
    for r in rows:
        assert np.isfinite(r["loss"]) and r["loss"] > 0 and r["val_objects"] > 0
        assert 0 <= r["val_recall"] <= 1 and 0 <= r["val_precision"] <= 1 and r["lr"] > 0
        assert {"iou_loss", "conf_loss", "cls_loss"} <= set(r)
    ck = mdir / "checkpoints"
    assert (ck / "last.pt").is_file() and (ck / "best.pt").is_file() and not list(ck.glob(".*.tmp"))
    assert (mdir / "val_frames" / "val_0.png").is_file()
    assert (mdir / "val_frames" / "epoch.txt").read_text().strip() == "2"
    with Image.open(mdir / "val_frames" / "val_0.png") as im:
        assert im.size == (282, 211)          # D90: the whole 320 x 240 frame at the eval factor 44 / 50
    assert d["eval_scale"]["factor"] == 0.88 and d["eval_overlap"] == 48   # 44 + 5, capped at half the 96 px canvas
    assert d["eval_overlap_capped"] is True
    assert rows[0]["val_tiles"] == 4 * 20     # 5 x 4 tiles of 96 px per frame
    t.unload()
    assert trainer(mdir, recipe).load() == (2, 0)          # where a Resume would continue


def test_a_run_paused_mid_epoch_ends_with_the_same_weights(run):
    """Pause after the first step, save, start a new trainer, finish: the same weights as a run
    that was never paused (same seed, CPU). No step repeated or skipped, same samples."""
    import torch
    a_dir, recipe = run("a")
    a = trainer(a_dir, recipe)
    a.load()
    finish(a, a_dir, 0, 0)
    b_dir, _ = run("b")
    b = trainer(b_dir, recipe)
    b.load()
    calls = iter([False, True])
    finish(b, b_dir, 0, 0, stop=lambda: next(calls))
    assert not (b_dir / "train.jsonl").exists()            # no epoch finished before the pause
    b.unload()
    b2 = trainer(b_dir, recipe)
    assert b2.load() == (0, 1)
    rows_b = finish(b2, b_dir, 0, 1)
    rows_a = __import__("app.train.models", fromlist=["x"]).read_metrics(a_dir)
    assert rows_b[0]["loss"] == pytest.approx(rows_a[0]["loss"], abs=2e-4)   # the whole epoch's mean
    assert rows_b[0]["cls_loss"] == pytest.approx(rows_a[0]["cls_loss"], abs=2e-4)
    wa = torch.load(a_dir / "checkpoints" / "last.pt", weights_only=True)
    wb = torch.load(b_dir / "checkpoints" / "last.pt", weights_only=True)
    assert wa["ema_updates"] == wb["ema_updates"] == 4
    for k, v in wa["model"].items():
        assert torch.allclose(v.float(), wb["model"][k].float(), atol=1e-6), k


def test_a_box_of_a_class_not_fully_checked_is_painted_over(run):
    mdir, recipe = run("a")
    t = trainer(mdir, recipe)
    sample = {**t.train[0], "boxes": [], "ignore": [[100, 60, 120, 120]]}
    img, boxes, _ = t._example(sample, 0, 0, train=False)
    from app.train import samples
    got = samples.make(sample, 96, 4, 0, 0, "crop only")
    (cx, cy, w, h), = got["ignore"]
    assert boxes == [] and (img[int(cy), int(cx)] == samples.GREY).all()


def test_yolox_is_offered_with_defaults_and_whys():
    from app.train import job as train_job
    assert train_job.TRAINERS["yolox"] == "app.train.yolox:Trainer"
    nano = train_job.MODEL_TYPES["yolox-nano-conv"]
    assert nano["defaults"]["input"] == 256 and nano["defaults"]["augment"] in nano["presets"]
    assert all(nano["why"][k] for k in ("type", "input", "epochs", "augment"))
    manifest = {"number": 3, "hash": "h", "classes": [{"id": 1, "name": "purple urchin"},
                                                      {"id": 3, "name": "sea star"}]}
    key, recipe = train_job.build_recipe("yolox-nano-conv", {}, manifest, [1, 3],
                                         {"kind": "scratch", "licences": []})
    assert key == "yolox-nano-conv-256-c2" and recipe["arch"]["variant"] == {"stem": "conv"}
    assert recipe["arch"]["code"]["commit"] == ydef.CODE["commit"] and recipe["train"]["epochs"] == 120
    assert recipe["train"]["val_every"] == 5 and nano["why"]["val_every"]               # D90 cadence
    assert train_job.build_recipe("yolox-nano-conv", {"val_every": "1"}, manifest, [1, 3],
                                  {"kind": "scratch"})[1]["train"]["val_every"] == 1
    for bad in ("0", "x", "1001"):
        with pytest.raises(ValueError, match="alidate every"):
            train_job.build_recipe("yolox-nano-conv", {"val_every": bad}, manifest, [1, 3], {"kind": "scratch"})
    assert modeldefs.check(recipe["arch"]) == []


def test_a_loss_that_is_not_a_number_stops_the_run(run, monkeypatch):
    import torch
    mdir, recipe = run("a")
    t = trainer(mdir, recipe)
    t.load()
    real = t.model.forward
    monkeypatch.setattr(t.model, "forward", lambda *a, **k: {
        **real(*a, **k), "total_loss": torch.tensor(float("nan"), requires_grad=True)})
    with pytest.raises(RuntimeError, match="stopped being a number at epoch 1, step 1"):
        t.run_epoch(0, 0, lambda: False)
    assert not (mdir / "train.jsonl").exists()


def test_the_batch_is_contiguous_nchw(run):
    """D65: a channels-last batch is what gave wrong gradients on the Apple GPU."""
    from concurrent.futures import ThreadPoolExecutor
    mdir, recipe = run("a")
    t = trainer(mdir, recipe)
    with ThreadPoolExecutor(2) as pool:
        imgs, targets, made = t._batch([0, 1, 2], pool, 0, t.train, True)
    assert imgs.shape == (3, 3, 96, 96) and imgs.is_contiguous()
    assert np.array_equal(imgs[1].permute(1, 2, 0).numpy(), made[1][0].astype(np.float32))


def _mps() -> bool:
    import torch
    return torch.backends.mps.is_available()


@pytest.mark.skipif(not _mps(), reason="needs the Apple GPU")
def test_the_apple_gpu_is_used_when_its_gradients_match_the_cpu(run):
    from app.train.yolox import GPU_CHECK_LIMIT, Trainer
    mdir, recipe = run("a")
    t = Trainer(mdir, recipe, {"limits": {"device": "auto", "threads": 2}})
    t.load()
    d = t.describe()
    assert d["device"] == "mps" and d["warning"] == ""
    assert d["gpu_check"]["worst_relative_difference"] < GPU_CHECK_LIMIT / 2
    assert d["gpu_check"]["frames"] == [f"train_{i}.png" for i in range(8)]   # which frames it used
    assert "more" not in d["gpu_check"]                                       # one batch is enough when it agrees
    res = t.run_epoch(0, 0, lambda: False)
    assert res["done"] and np.isfinite(res["metrics"]["loss"])


@pytest.mark.skipif(not _mps(), reason="needs the Apple GPU")
def test_d65a_a_relu6_model_whose_gradients_swing_with_rounding_still_trains_on_the_apple_gpu(run):
    """m3 (D118's ReLU6 Nano) fell back to the CPU under the old fixed limit, although the Apple GPU was closer to an
    exact float64 pass than the CPU's own float32 (builder 9, 2026-11-30). D65a measures both against float64."""
    from app.train.yolox import Trainer
    mdir, recipe = run("a")
    recipe = {**recipe, "arch": ydef.arch("nano", 96, ["purple urchin", "sea star"], act="relu6")}
    t = Trainer(mdir, recipe, {"limits": {"device": "auto", "threads": 2}})
    t.load()
    d = t.describe()
    g = d["gpu_check"]
    assert d["device"] == "mps" and d["warning"] == "", g
    assert g["gpu_vs_float64"] <= g["limit"] == round(2 * g["cpu_vs_float64"] + 0.05, 5) and "D65a" in g["rule"]


@pytest.mark.skipif(not _mps(), reason="needs the Apple GPU")
def test_wrong_apple_gpu_gradients_send_the_run_to_the_cpu_with_a_warning(run, monkeypatch):
    """The fault of PR 72, brought back on purpose: a channels-last batch. load() must see it."""
    from app.train.yolox import Trainer
    mdir, recipe = run("a")
    t = Trainer(mdir, recipe, {"limits": {"device": "mps", "threads": 2}})
    real = t._batch

    def channels_last(*a, **k):
        imgs, targets, made = real(*a, **k)
        return imgs.cpu().permute(0, 2, 3, 1).contiguous().permute(0, 3, 1, 2).to(imgs.device), targets, made
    monkeypatch.setattr(t, "_batch", channels_last)
    t.load()
    d = t.describe()
    assert d["device"] == "cpu" and "trains on the CPU" in d["warning"]
    assert d["gpu_check"]["worst_relative_difference"] > 1


@pytest.mark.skipif(not _mps(), reason="needs the Apple GPU")
@pytest.mark.parametrize("wrong, by, tried, device", [((0,), .309, 5, "mps"), ((0, 1), .309, 2, "cpu"), ((0, 4), .309, 5, "cpu"),
                                                      ((0,), 10.1, 1, "cpu"), ((0,), 1e30, 1, "cpu"), ((0,), float("nan"), 1, "cpu")])
def test_d246_one_batch_whose_rounding_decides_a_tie_does_not_send_the_run_to_the_cpu(run, monkeypatch, wrong, by, tried, device):
    """Tiny on d-003 and d-004: two cells of the max-pooling 0.00001 apart gave 0.309 in the check's batch, and at most
    0.0004 in 13 others; the run took 5.4 hours on the CPU."""
    from app.train.yolox import Trainer
    mdir, recipe = run("a")
    t = Trainer(mdir, recipe, {"limits": {"device": "mps", "threads": 2}})
    real, asked = t._gpu_gradients_differ_by, []

    def differ(model, k=0):
        asked.append(k)
        return {**real(model, k), **({"gpu_vs_float64": by} if k in wrong else {})}
    monkeypatch.setattr(t, "_gpu_gradients_differ_by", differ)
    t.load()
    d = t.describe()
    assert asked == list(range(tried)) and d["device"] == device and bool(d["warning"]) == (device == "cpu")
    assert len(d["gpu_check"].get("more", [])) == tried - 1 and bool(d["note"]) == (device == "mps")
    assert ("another batch too" in d["warning"]) == (device == "cpu" and tried > 1)


@pytest.mark.skipif(not _mps(), reason="needs the Apple GPU")
def test_a_gradient_that_is_no_number_in_a_later_layer_sends_the_run_to_the_cpu(run, monkeypatch):
    """Python's max() passes over a NaN that is not the first value."""
    import torch
    from app.train.yolox import Trainer
    mdir, recipe = run("a")
    t = Trainer(mdir, recipe, {"limits": {"device": "mps", "threads": 2}})
    build = t._build_model

    def broken():
        m = build()
        *_, last = m.parameters()
        last.register_hook(lambda g: g * float("nan") if g.device.type == "mps" else g)
        return m
    monkeypatch.setattr(t, "_build_model", broken)
    copied = torch.nn.Parameter.__deepcopy__                       # the check copies the model; a copy has no hooks

    def deep(self, memo):
        new = copied(self, memo)
        for h in (self._backward_hooks or {}).values():
            new.register_hook(h)
        return new
    monkeypatch.setattr(torch.nn.Parameter, "__deepcopy__", deep)
    t.load()
    d = t.describe()
    assert d["device"] == "cpu" and d["gpu_check"]["gpu_vs_float64"] == 1e30 and d["warning"]


@pytest.mark.skipif(not _mps(), reason="needs the Apple GPU")
def test_on_the_apple_gpu_simota_runs_on_the_cpu_with_the_same_loss_and_gradients(run):
    """TRACKER S8 "pre-training's pace": the label assignment runs on the CPU for a batch on the Apple GPU
    (app/train/yolox_mps.py); YOLOX's own assignment on the GPU gives the same loss and gradients."""
    import torch
    from concurrent.futures import ThreadPoolExecutor
    from app.train.yolox import Trainer
    mdir, recipe = run("a")
    t = Trainer(mdir, recipe, {"limits": {"device": "mps", "threads": 2}})
    t.load()
    t.load()                                              # apply() twice: wrapped once, not twice
    from yolox.models.yolo_head import YOLOXHead          # importable once a model is built (QE PR 188 nit)
    assert YOLOXHead.get_assignments is not YOLOXHead._gpu_get_assignments
    with ThreadPoolExecutor(2) as pool:
        imgs, targets, made = t._batch([0, 1, 2, 3], pool, 0, t.train, True)
    got = {}
    for tag in ("cpu", "gpu"):
        wrapped = YOLOXHead.get_assignments
        if tag == "gpu":
            YOLOXHead.get_assignments = YOLOXHead._gpu_get_assignments
        try:
            t.model.zero_grad(set_to_none=True)
            t.model.head.bcewithlog_loss.begin(torch.ones(4, dtype=torch.bool, device=t.device), 0)
            out = t.model(imgs, targets)
            out["total_loss"].backward()
            got[tag] = (float(out["total_loss"]), [p.grad.cpu().clone() for p in t.model.parameters()
                                                    if p.grad is not None])
        finally:
            YOLOXHead.get_assignments = wrapped
    assert got["cpu"][0] == pytest.approx(got["gpu"][0], rel=1e-6)
    assert all(torch.allclose(a, b, rtol=1e-4, atol=1e-7) for a, b in zip(got["cpu"][1], got["gpu"][1]))


def test_validation_keeps_at_most_100_boxes_per_canvas():
    """An untrained head can score thousands of cells above the cut-off; decode caps them."""
    import torch
    from app.train import yolox
    maps = [torch.cat([torch.rand(1, 4, n, n), torch.ones(1, 3, n, n)], 1) for n in (32, 16, 8)]
    (det,) = yolox.decode(maps)
    assert det.shape == (yolox.MAX_DETECTIONS, 6) and (det[:, 4] >= yolox.VAL_SCORE).all()


def test_partly_checked_frames_train_on_their_boxes_only(run, monkeypatch):
    """D66: a training frame where only some of the run's classes are fully checked is used for
    its labeled boxes and never as "nothing here"; validation uses fully checked frames only."""
    import torch
    from app.datasets import loaders
    from app.train import job as train_job
    mdir, recipe = run("a")
    data = {s: loaders.detector_samples(None, 1, s)["samples"] for s in ("train", "valid")}
    data["train"][0]["checked"] = [1]
    data["train"][1]["checked"] = [3]
    data["valid"][0]["checked"] = [1]
    t = trainer(mdir, recipe)
    assert len(t.train) == 8 and [bool(s.get("boxes_only")) for s in t.train] == [False] * 6 + [True] * 2
    assert len(t.valid) == 3 and all(s["checked"] == [1, 3] for s in t.valid)
    d = t.describe()
    assert d["train_frames"] == 8 and d["train_frames_boxes_only"] == 2
    assert d["frames_left_out_not_fully_checked"] == {"train": 0, "valid": 1}
    one = [dict(s, checked=[c for c in s["checked"] if c == 1]) for s in data["train"]]
    assert train_job.usable(one, [1]) == ([s for s in one if s["checked"] == [1]], 1)
    # the loss: images without any target. Fully checked: every anchor is taught "nothing here".
    # Boxes-only: no lesson at all. A mixed batch: only the fully checked images count.
    t.load()
    bce = t.model.head.bcewithlog_loss
    imgs, none = torch.rand(4, 3, 96, 96) * 255, torch.zeros(4, 120, 5)

    anchors = 12 * 12 + 6 * 6 + 3 * 3                   # 96 px at strides 8, 16, 32

    def conf(flags):
        bce.begin(None if flags is None else torch.tensor(flags), anchors)
        return float(t.model(imgs, none)["conf_loss"])
    plain = conf(None)
    assert plain > 0 and conf([True] * 4) == pytest.approx(plain)
    assert conf([False] * 4) == 0.0
    assert 0 < conf([True, False, True, False]) < plain
    # a boxes-only image with a labeled box still learns "object here" on it (and box + class)
    boxed = none.clone()
    boxed[:, 0] = torch.tensor([1.0, 48.0, 48.0, 30.0, 30.0])
    bce.begin(torch.tensor([False] * 4), anchors)
    out = t.model(imgs, boxed)
    assert float(out["conf_loss"]) > 0 and float(out["iou_loss"]) > 0 and float(out["cls_loss"]) > 0
    # one real step with the two boxes-only frames in the batch
    assert t.run_epoch(0, 0, lambda: False)["done"]


def test_runs_without_background_warn_and_runs_without_validation_frames_are_refused(run, monkeypatch):
    """QE PR 93 and the lead's calls on it: every training frame boxes-only = a detector never
    shown "no object": allowed, with a warning on the job and in the run record. No fully
    checked validation frame = a run that cannot be checked: refused with what to do. A
    pre-training source without validation images is not refused: the run says so and keeps the
    last epoch as best.pt."""
    import torch
    from app.datasets import loaders
    mdir, recipe = run("a")
    data = {s: loaders.detector_samples(None, 1, s)["samples"] for s in ("train", "valid")}
    for f in data["valid"]:
        f["checked"] = [1]
    with pytest.raises(RuntimeError, match="No validation frame has every picked class fully checked"):
        trainer(mdir, recipe)
    for f in data["valid"]:
        f["checked"] = [1, 3]
    for f in data["train"]:
        f["checked"] = [3]
    warned = trainer(mdir, recipe)
    assert warned.describe()["train_frames_boxes_only"] == 8 == len(warned.train)
    assert 'No frame teaches "no object" here: none of the 8 training frames' in warned.describe()["warning"]
    warned.load()
    assert warned.run_epoch(0, 0, lambda: False)["done"]         # it trains, on labeled boxes only
    for f in data["train"]:
        f["checked"] = [1, 3]
    assert trainer(mdir, recipe).describe()["warning"] == ""
    # no validation at all (the outside-data case, made here by emptying the list after the checks)
    t = trainer(mdir, recipe)
    t.valid, t.no_valid = [], "No validation images in this version's outside data: ..."
    assert "No validation images" in t.describe()["warning"]
    t.load()
    rows = finish(t, mdir, 0, 0)
    assert "val_recall" not in rows[-1] and "loss" in rows[-1]
    best = torch.load(mdir / "checkpoints" / "best.pt", weights_only=True)
    assert best["epoch"] == 2 and best["score"] is None and "last epoch" in best["kept_as"]


def test_the_boxes_only_loss_knows_which_call_is_objectness():
    import torch
    from app.train.yolox import BoxesOnlyBCE
    bce, anchors = BoxesOnlyBCE(), 5
    pred = torch.zeros(2 * anchors, 1)                 # 2 images; loss of a 0 logit = ln 2
    target = torch.zeros(2 * anchors, 1)
    target[7] = 1.0                                    # one object, on the second image
    bce.begin(torch.tensor([True, False]), anchors)
    first = bce(pred, target)
    assert (first[:anchors] > 0).all()                 # fully checked image: all anchors count
    assert [i for i in range(anchors, 2 * anchors) if first[i] > 0] == [7]   # boxes-only: its object only
    cls = bce(torch.zeros(3, 2), torch.zeros(3, 2))    # the second call (class scores): untouched
    assert (cls > 0).all()
    bce.begin(torch.tensor([True, False]), anchors)
    with pytest.raises(RuntimeError, match="no longer computes the objectness loss first"):
        bce(torch.zeros(3, 2), torch.zeros(3, 2))
    # a one-class model's class call also has one column: only images x anchors rows is objectness
    bce.begin(torch.tensor([True, False]), anchors)
    with pytest.raises(RuntimeError, match="2 images of 5 anchors"):
        bce(torch.zeros(4, 1), torch.zeros(4, 1))


def test_recipes_for_outside_data_and_pretrained_starts():
    from app.train import job as train_job
    manifest = {"number": 3, "hash": "h", "classes": [{"id": 1, "name": "purple urchin"}],
                "outside": [{"key": "urchinbot", "licence": "CC-BY-4.0"}]}
    scratch = {"kind": "scratch", "licences": []}
    key, rec = train_job.build_recipe("yolox-nano-conv", {}, manifest, [1], scratch)
    assert rec["train"]["data"] == "project" and key == "yolox-nano-conv-256-c1"
    assert rec["train"]["dataset"]["outside"] == [{"key": "urchinbot", "licence": "CC-BY-4.0"}]
    # a pre-training run: one class "urchin", whatever classes the form ticked
    key, rec = train_job.build_recipe("yolox-nano-conv", {"data": "outside"}, manifest, [1], scratch)
    assert rec["arch"]["classes"] == ["urchin"] and rec["train"]["class_ids"] == []
    assert rec["train"]["data"] == "outside" and key == "yolox-nano-conv-256-c1"
    with pytest.raises(ValueError, match="holds no outside data"):
        train_job.build_recipe("yolox-nano-conv", {"data": "outside"}, {**manifest, "outside": []}, [1], scratch)
    with pytest.raises(ValueError, match="Train on"):
        train_job.build_recipe("yolox-nano-conv", {"data": "the moon"}, manifest, [1], scratch)
    # YOLOX may now start from a model pre-trained here or from published weights (D209); RF-DETR from scratch only
    _, rec = train_job.build_recipe("yolox-nano-conv", {}, manifest, [1],
                                    {"kind": "pretrained", "model": "m1-x", "licences": ["CC-BY-4.0"]})
    assert rec["train"]["start"]["model"] == "m1-x"
    with pytest.raises(ValueError, match="can only start from scratch for now"):
        train_job.build_recipe("rfdetr-nano", {}, manifest, [1], {"kind": "published"})


def test_a_run_on_outside_data_and_a_run_that_starts_from_it(run, tmp_path, monkeypatch):
    """Spec stage 7: outside data is for pre-training only, one class; a later run starts from
    that model. The run record says what was really used and what was loaded."""
    import torch
    from app.datasets import loaders, outside
    from app.train import models
    from app.train import yolox
    from app.train.yolox import Trainer
    assert yolox.outside_cache(tmp_path / "data" / "projects" / "p") == tmp_path / "data" / "cache" / "outside_images"
    monkeypatch.setattr(yolox, "outside_cache", lambda folder: tmp_path / "cache")   # keep copies in this test's folder
    mdir, recipe = run("a")                                   # the project run, made first
    assert trainer(mdir, recipe).describe()["outside_used"] == []
    rows = {s: [{"file": f["file"], "image": f["image"], "bytes": __import__("os").path.getsize(f["image"]),
                 "width": 320, "height": 240, "boxes": [b[1:] for b in f["boxes"]]}
                for f in frames(tmp_path, n, s)] for s, n in (("train", 8), ("valid", 4))}
    from app.datasets import versions
    rows_file = versions.root(tmp_path / "a") / "v1" / "outside" / "urchinbot.jsonl"
    rows_file.parent.mkdir(parents=True)
    rows_file.write_text("frozen rows\n")
    entry = {"key": "urchinbot", "licence": "CC-BY-4.0", "folder": "urchinbot", "rows": "urchinbot.jsonl",
             "sha256": versions.sha256_file(rows_file)}
    monkeypatch.setattr(loaders, "load", lambda folder, number: ({"number": 1, "outside": [entry]}, {}))
    monkeypatch.setattr(outside, "samples", lambda root, vdir, e, split: rows[split])
    pre_recipe = {"arch": ydef.arch("nano", 96, ["urchin"]),
                  "train": {**recipe["train"], "data": "outside", "class_ids": []}}
    pre_dir = models.create(tmp_path / "a", "yolox-nano-conv-96-c1", pre_recipe)
    with pytest.raises(RuntimeError, match="outside_data_dir is not set"):
        Trainer(pre_dir, pre_recipe, {"limits": {"device": "cpu", "threads": 2}})
    job = {"limits": {"device": "cpu", "threads": 2}, "outside_dir": str(tmp_path)}
    pre = Trainer(pre_dir, pre_recipe, job)
    d = pre.describe()
    assert d["outside_used"] == [{"key": "urchinbot", "licence": "CC-BY-4.0",          # QE PR 90
                                  "attribution": outside.BY_KEY["urchinbot"]["attribution"]}]
    assert d["train_frames"] == 8 and d["valid_frames"] == 4 and d["start_used"] == "scratch"
    pre.load()
    finish(pre, pre_dir, 0, 0)
    best = torch.load(pre_dir / "checkpoints" / "best.pt", weights_only=True)["model"]
    rows["train"][0]["bytes"] += 1                             # the folder changed since the freeze
    with pytest.raises(RuntimeError, match="no longer the size the version froze"):
        Trainer(pre_dir, pre_recipe, job)
    rows["train"][0]["bytes"] -= 1
    rows_file.write_text("edited by hand\n")                  # the version's own rows file changed
    with pytest.raises(RuntimeError, match="no longer matches the hash in the version's manifest"):
        Trainer(pre_dir, pre_recipe, job)
    rows_file.write_text("frozen rows\n")
    # the project run (2 classes) starts from it: everything but the class-score layers is loaded
    start = {**recipe, "train": {**recipe["train"], "start": {"kind": "pretrained", "model": pre_dir.name}}}
    t = trainer(mdir, start)
    t.load()
    assert t.describe()["start_used"] == "pretrained"
    used = t.describe()["start_loaded"]
    assert used["kind"] == "pretrained" and used["model"] == pre_dir.name
    assert used["tensors_fresh"] == 6 and all(k.startswith("head.cls_preds.") for k in used["fresh"])
    assert used["its_classes"] == ["urchin"]
    got = t.model.state_dict()
    assert torch.equal(got["backbone.backbone.stem.conv.weight"], best["backbone.backbone.stem.conv.weight"])
    assert got["head.cls_preds.0.weight"].shape[0] == 2 and best["head.cls_preds.0.weight"].shape[0] == 1
    assert torch.equal(t.ema["head.reg_preds.0.weight"], best["head.reg_preds.0.weight"])   # EMA starts there too
    t.save(0, 1)
    again = trainer(mdir, start)
    assert again.load() == (0, 1) and again.describe()["start_loaded"]["note"] == "loaded at the run's first start"
    # D122 (Lead call, lead 8): a start from another project of the same data folder reads that project's model
    import shutil
    other = tmp_path / "other" / "models" / pre_dir.name
    shutil.copytree(pre_dir, other)
    marked = {k: (v + 1 if k == "backbone.backbone.stem.conv.weight" else v) for k, v in best.items()}
    torch.save({"model": marked}, other / "checkpoints" / "best.pt")
    cross = {**recipe, "train": {**recipe["train"], "start": {"kind": "pretrained", "project": "other",
                                                              "model": pre_dir.name}}}
    t2 = trainer(models.create(tmp_path / "a", modeldefs.arch_key(recipe["arch"]), cross), cross)
    t2.load()
    assert torch.equal(t2.model.state_dict()["backbone.backbone.stem.conv.weight"], marked["backbone.backbone.stem.conv.weight"])
    # one class to one class, but another class: the class scores are not taken over (QE PR 90)
    star = {"arch": ydef.arch("nano", 96, ["sea star"]),
            "train": {**recipe["train"], "class_ids": [3], "start": {"kind": "pretrained", "model": pre_dir.name}}}
    star_dir = models.create(tmp_path / "a", "yolox-nano-conv-96-c1", star)
    monkeypatch.undo()                                         # the project's own loader again ...
    monkeypatch.setattr(loaders, "detector_samples", lambda folder, version, split, ids=None: {
        "samples": [{**f, "boxes": [b for b in f["boxes"] if b[0] in ids], "checked": list(ids)}
                    for f in frames(tmp_path, 8 if split == "train" else 4, split)], "left_out": []})
    monkeypatch.setattr(loaders, "verify_image", lambda s: None)
    t3 = trainer(star_dir, star)
    t3.load()
    assert t3.describe()["start_loaded"]["tensors_fresh"] == 6
    assert not torch.equal(t3.model.state_dict()["head.cls_preds.0.weight"], best["head.cls_preds.0.weight"])
    same = {"arch": ydef.arch("nano", 96, ["urchin"]), "train": star["train"]}
    same_dir = models.create(tmp_path / "a", "yolox-nano-conv-96-c1", same)
    t4 = trainer(same_dir, same)
    t4.load()
    assert t4.describe()["start_loaded"]["tensors_fresh"] == 0     # the same class list: all of it
    # missing weights and other kinds of start stop the run with the reason
    gone = {**recipe, "train": {**recipe["train"], "start": {"kind": "pretrained", "model": "m9-none"}}}
    other, _ = run("b")
    with pytest.raises(RuntimeError, match="starting model's weights are missing"):
        trainer(other, gone).load()
    with pytest.raises(RuntimeError, match="cannot start from magic weights"):
        trainer(other, {**recipe, "train": {**recipe["train"], "start": {"kind": "magic"}}})


def test_estimate_times_steps_and_validation_and_saves_nothing(run):
    """Bite 5 part 2: Estimate = a few timed steps after one warm-up step + one validation pass."""
    mdir, recipe = run("a")
    t = trainer(mdir, recipe)
    t.load()
    got = t.estimate(2)
    assert got["steps_timed"] == 2 and got["seconds_per_step"] > 0 and got["validation_seconds"] > 0
    assert t.ema_updates == 3                               # 1 warm-up + 2 timed steps ran
    assert not list((mdir / "checkpoints").iterdir()) and not (mdir / "train.jsonl").exists()


def test_validation_scores_whole_frames_in_tiles_with_nms_across_seams(run, tmp_path, monkeypatch):
    """S8 Fixes 2 (D90). A stand-in detector that finds the painted squares lying whole in a tile: every
    object is found in at least one tile and duplicates from overlapping tiles are merged, so recall and
    precision are exactly 1. Offsets, the tile plan and the seam NMS are what is under test."""
    import torch
    from scipy import ndimage
    from app.train import yolox
    colours = {(230, 200, 60): 0, (200, 60, 200): 1}

    def find(imgs):
        out = []
        for img in imgs.permute(0, 2, 3, 1).numpy().astype(np.uint8):
            rows = []
            for colour, cls in colours.items():
                lab, n = ndimage.label(np.all(np.abs(img.astype(int) - colour) < 12, axis=-1))
                for sl in ndimage.find_objects(lab):
                    y, x = sl
                    if x.start == 0 or y.start == 0 or x.stop == img.shape[1] or y.stop == img.shape[0]:
                        continue                          # cut by the tile edge: another tile has it whole
                    rows.append([(x.start + x.stop) / 2, (y.start + y.stop) / 2, x.stop - x.start,
                                 y.stop - y.start, 0.9, cls])
            out.append(np.array(rows, np.float32).reshape(-1, 6))
        return out
    monkeypatch.setattr(ydef, "export_module", lambda model: (lambda imgs: imgs.cpu()))
    monkeypatch.setattr(yolox, "decode", find)
    mdir, recipe = run("a")
    t = trainer(mdir, recipe)
    t.load()
    a = np.full((240, 320, 3), (20, 60, 120), np.uint8)
    boxes = []
    for k, (x, y) in enumerate([(10, 10), (40, 120), (130, 60), (160, 160), (250, 20), (255, 170)]):
        a[y:y + 50, x:x + 50] = (230, 200, 60) if k % 2 else (200, 60, 200)
        boxes.append([1 if k % 2 else 3, x, y, 50, 50])
    Image.fromarray(a).save(tmp_path / "seams.png")
    t.valid = [{"file": "seams.png", "image": str(tmp_path / "seams.png"), "width": 320, "height": 240,
                "boxes": boxes, "checked": [1, 3], "ignore": []}]
    with __import__("concurrent.futures").futures.ThreadPoolExecutor(2) as pool:
        got = t._validate(0, pool)
    assert got == {"val_recall": 1.0, "val_precision": 1.0, "val_objects": 6, "val_tiles": 20}
    assert torch.is_grad_enabled()


def test_a_resumed_run_keeps_the_eval_factor_of_its_first_start(run):
    mdir, recipe = run("a")
    stored = {**recipe, "train": {**recipe["train"], "eval_scale": {"raw": 0.5, "factor": 0.5,
                                                                    "median_side_px": 88, "boxes": 1},
                                  "eval_overlap": 20}}
    t = trainer(mdir, stored)
    assert t.eval_scale["factor"] == 0.5 and t.eval_overlap == 20


def test_validation_every_n_epochs_and_the_last_and_best_only_from_validated(run):
    """Lead call (D90): val_every = 5 on a 2-epoch run validates epoch 2 only (the last); after epoch 1
    there is no best.pt yet, because it is picked from validated epochs only."""
    mdir, recipe = run("a")
    rec = {**recipe, "train": {**recipe["train"], "val_every": 5}}
    t = trainer(mdir, rec)
    assert [t.validates(e) for e in range(2)] == [False, True]
    t.epochs = 12
    assert [e + 1 for e in range(12) if t.validates(e)] == [5, 10, 12]
    t.epochs = 2
    t.load()
    from app.train import worker
    res = t.run_epoch(0, 0, lambda: False)
    assert "val_recall" not in res["metrics"]
    worker.write_metrics(mdir, [{"epoch": 0, **res["metrics"]}])
    t.save(1, 0)
    assert not (mdir / "checkpoints" / "best.pt").exists()
    res2 = t.run_epoch(1, 0, lambda: False)
    assert "val_recall" in res2["metrics"]
    worker.write_metrics(mdir, [{"epoch": 0, **res["metrics"]}, {"epoch": 1, **res2["metrics"]}])
    t.save(2, 0)
    import torch
    assert torch.load(mdir / "checkpoints" / "best.pt", weights_only=True)["epoch"] == 2


def test_a_run_that_starts_from_published_weights(run, tmp_path, monkeypatch):
    """D209: published YOLOX weights (COCO, 80 classes) go into every tensor of the same name and shape except the
    score layer; the file must be in the data folder's weights/published/ and match its sha256; all of it is recorded."""
    import hashlib
    import torch
    from app.train import starting
    coco = ydef.build_model(ydef.arch("nano", 96, [f"c{i}" for i in range(80)])).state_dict()
    f = tmp_path / "weights" / "published" / "fake_nano.pth"
    f.parent.mkdir(parents=True)
    torch.save({"model": coco, "start_epoch": 300}, f)
    sha = hashlib.sha256(f.read_bytes()).hexdigest()
    monkeypatch.setitem(starting.PUBLISHED, "fake-nano-coco", {
        **starting.PUBLISHED["yolox-nano-coco"], "file": "fake_nano.pth", "sha256": sha, "bytes": f.stat().st_size})
    mdir, recipe = run("projects/p")                     # data folder = tmp_path, as in the app's layout
    start = starting.record({"kind": "published", "model": "fake-nano-coco"})
    pub = {**recipe, "train": {**recipe["train"], "start": start}}
    t = trainer(mdir, pub)
    t.load()
    got = t.describe()["start_loaded"]
    assert got["kind"] == "published" and got["name"] == "fake-nano-coco" and got["sha256"] == sha
    assert got["tensors_fresh"] == 6 and all(k.startswith("head.cls_preds.") for k in got["fresh"])
    mine = t.model.state_dict()
    assert torch.equal(mine["backbone.backbone.stem.conv.weight"], coco["backbone.backbone.stem.conv.weight"])
    assert mine["head.cls_preds.0.weight"].shape[0] == 2
    # a file that is not the one listed, a missing file and another size stop the run before any work
    f.write_bytes(b"not weights")
    with pytest.raises(RuntimeError, match="is not the file listed"):
        trainer(mdir, pub)
    f.unlink()
    with pytest.raises(RuntimeError, match="not in the data folder"):
        trainer(mdir, pub)
    tiny = {**recipe, "train": {**recipe["train"], "start": starting.record({"kind": "published", "model": "yolox-tiny-coco"})}}
    with pytest.raises(RuntimeError, match="are tiny weights; this run is nano"):
        trainer(mdir, tiny)
