"""S10: the instance segmenter trainer (app/train/instance.py, our own yoloxproto, D58) on the CPU with SYNTHETIC
frames: round yellow "urchins" (id 1) and magenta squares (id 3) on blue water, each with its outline as a COCO
polygon. Needs Megvii's YOLOX checkout under tools_dir (D51) for the trainer tests; the outline and loss parts run
without it."""

import copy
import json
import math

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw

from app import modeldefs
from app.datasets import loaders, versions
from app.modeldefs import yoloxproto
from app.train import instance, models, samples
from app.train import job as train_job
from tests.dataset_fixtures import dive, fake_export
from tests.test_eval_compare import SITES

HAVE_YOLOX = (modeldefs.tools_dir() / "third_party" / "YOLOX" / "yolox" / "__init__.py").is_file()
needs_yolox = pytest.mark.skipif(not HAVE_YOLOX, reason="YOLOX checkout not found under tools_dir/third_party")


def disc(cx, cy, r, n=24):
    return [v for k in range(n) for v in (cx + r * math.cos(2 * math.pi * k / n), cy + r * math.sin(2 * math.pi * k / n))]


def frames(folder, n, split, size=(160, 128)):
    out = []
    for i in range(n):
        rng = np.random.default_rng(100 * (split == "valid") + i)
        im = Image.new("RGB", size, (20, 60, 120))
        d = ImageDraw.Draw(im)
        boxes, polys = [], []
        for k in range(3):
            r = int(rng.integers(9, 14))
            cx, cy = int(rng.integers(r + 2, size[0] - r - 2)), int(rng.integers(r + 2, size[1] - r - 2))
            if k < 2:
                poly = disc(cx, cy, r)
                d.polygon(poly, fill=(230, 200, 60))
                boxes.append([1, cx - r, cy - r, 2 * r, 2 * r])
            else:
                poly = [cx - r, cy - r, cx + r, cy - r, cx + r, cy + r, cx - r, cy + r]
                d.polygon(poly, fill=(200, 60, 200))
                boxes.append([3, cx - r, cy - r, 2 * r, 2 * r])
            polys.append([poly])
        p = folder / f"{split}_{i}.png"
        im.save(p)
        out.append({"file": p.name, "image": str(p), "sha256": "", "width": size[0], "height": size[1],
                    "boxes": boxes, "polygons": polys, "checked": [1, 3], "ignore": []})
    return out


# ---- outlines through the sample geometry (no YOLOX needed) ----

def test_outlines_move_with_their_boxes_and_change_no_canvas(tmp_path):
    s = frames(tmp_path, 1, "train")[0]
    for epoch in range(6):
        with_ = samples.make(s, 64, 3, epoch, 0, "standard")
        without = samples.make({k: v for k, v in s.items() if k != "polygons"}, 64, 3, epoch, 0, "standard")
        assert np.array_equal(with_["image"], without["image"])                  # no random draw depends on them
        assert [b[1:] for b in with_["boxes"]] == [b[1:] for b in without["boxes"]]
        assert [b[0][0] for b in with_["boxes"]] == [b[0] for b in without["boxes"]]
        for (c, key), cx, cy, w, h in with_["boxes"]:
            p = np.concatenate(with_["polys"][key])
            x0, x1 = max(0, p[:, 0].min()), min(64, p[:, 0].max())       # the box is the outline's, clipped to the canvas
            y0, y1 = max(0, p[:, 1].min()), min(64, p[:, 1].max())
            assert abs((x0 + x1) / 2 - cx) < 1.5 and abs((x1 - x0) - w) < 2.5
            assert abs((y0 + y1) / 2 - cy) < 1.5 and abs((y1 - y0) - h) < 2.5


def test_outlines_survive_a_mosaic(tmp_path):
    pool = frames(tmp_path, 4, "train")
    got = next(g for e in range(20) if (g := samples.make(pool[0], 64, 1, e, 0, "standard", mosaic=1.0,
                                                         pool=pool))["boxes"])
    assert got["mosaic"] and all(b[0][1] in got["polys"] for b in got["boxes"])


def test_the_outline_on_the_prototype_grid_and_the_box_crop():
    m = instance.outline_mask([np.array([[8, 8], [24, 8], [24, 24], [8, 24]], np.float32)], 32)
    assert m.shape == (8, 8) and m[3, 3] == 1.0 and m[0, 0] == 0.0 and 0 < m[2, 2] <= 1.0
    crop = instance.box_crop(torch.tensor([[16.0, 16.0, 16.0, 16.0]]), 8, 8)
    assert crop.shape == (1, 8, 8) and int(crop.sum()) == 16 and crop[0, 2:6, 2:6].all()


def test_the_mask_loss_is_small_for_the_right_mask_and_counts_only_the_box():
    protos = torch.zeros(1, 2, 8, 8)
    protos[0, 0, 2:6, 2:6] = 1.0                                         # prototype 0: the object
    protos[0, 1] = 1.0                                                   # prototype 1: everywhere
    target = torch.zeros(1, 1, 8, 8)
    target[0, 0, 2:6, 2:6] = 1.0
    boxes = torch.tensor([[[0, 16.0, 16.0, 16.0, 16.0]]])
    matched = {0: (torch.tensor([True]), torch.tensor([0]))}
    good = instance.mask_loss(torch.tensor([[[20.0], [-10.0]]]), protos, matched, boxes, target)
    bad = instance.mask_loss(torch.tensor([[[-20.0], [0.0]]]), protos, matched, boxes, target)
    assert float(good) < 1e-3 < 1.0 < float(bad)
    # outside the box nothing counts: a mask that also fires everywhere else costs the same as the right one
    loose = instance.mask_loss(torch.tensor([[[20.0], [20.0]]]), protos, matched, boxes, target)
    assert float(loose) < 1e-3
    assert float(instance.mask_loss(torch.zeros(1, 2, 1), protos, {}, boxes, target)) == 0.0


def test_the_versions_detector_frames_bring_their_outlines(tmp_path):
    folder = tmp_path / "projects" / "p"
    folder.mkdir(parents=True)
    fake_export(folder, [f for k, s in enumerate(SITES) for f in dive(s, k + 1, 4, urchins=2, stars=1)])
    assert versions.freeze(folder)["new"]
    plain = loaders.detector_samples(folder, 1, "train", [1, 3])["samples"]
    got = loaders.detector_samples(folder, 1, "train", [1, 3], outlines=True)["samples"]
    assert plain and "polygons" not in plain[0]
    assert all(len(s["polygons"]) == len(s["boxes"]) == 3 for s in got)
    assert got[0]["polygons"][0] == [[4, 4, 9, 4, 9, 9, 4, 9]]


def test_the_instance_segmenter_is_offered():
    manifest = {"number": 1, "hash": "h", "classes": [{"id": 1, "name": "purple urchin"}, {"id": 3, "name": "sea star"}]}
    t = train_job.MODEL_TYPES["yoloxproto-nano-conv"]
    assert t["kind"] == "instance" and train_job.TRAINERS[t["trainer"]] == "app.train.instance:Trainer"
    key, r = train_job.build_recipe("yoloxproto-nano-conv", {}, manifest, [1, 3], {"kind": "scratch"})
    assert key == "yoloxproto-nano-conv-256-c2" and r["arch"]["family"] == "yoloxproto"
    assert r["arch"]["note"] == yoloxproto.TRAINED_NOTE and "untrained" in yoloxproto.arch("nano", 256, ["a"])["note"]
    with pytest.raises(ValueError):                                       # outside data has boxes, no outlines
        train_job.build_recipe("yoloxproto-nano-conv", {"data": "outside"}, {**manifest, "outside": [{"key": "x"}]},
                               [1, 3], {"kind": "scratch"})


def _two_urchins(second):
    """A canvas with two matched urchins, both drawn full by the model; `second`: the second one's target."""
    protos = torch.ones(1, 1, 8, 8)
    boxes = torch.tensor([[[0, 8.0, 8.0, 16.0, 16.0], [0, 24.0, 24.0, 16.0, 16.0]]])
    target = torch.zeros(1, 2, 8, 8)
    target[0, 0, :4, :4] = 1.0
    target[0, 1] = torch.from_numpy(second)
    coefs = torch.tensor([[[2.0, 2.0]]], requires_grad=True)
    matched = {0: (torch.tensor([True, True]), torch.tensor([0, 1]))}
    return coefs, instance.mask_loss(coefs, protos, matched, boxes, target)


def test_a_urchin_without_an_outline_is_left_out_of_the_mask_loss():
    """D227: imported boxes have no outline. An empty one as their target taught the model to draw nothing."""
    none = instance.no_outline(32)
    coefs, loss = _two_urchins(none)                                     # one with an outline, one without
    loss.backward()
    alone = torch.nn.functional.softplus(torch.tensor(-2.0))
    assert float(loss.detach()) == pytest.approx(float(alone))           # the average is over the outlined one only
    assert coefs.grad[0, 0, 0] != 0 and coefs.grad[0, 0, 1] == 0
    _, empty = _two_urchins(np.zeros((8, 8), np.float32))                # what it was: a target of nothing
    assert float(empty.detach()) > 5 * float(alone)


def test_a_batch_where_no_urchin_has_an_outline_gives_a_zero_that_trains():
    protos = torch.ones(1, 1, 8, 8, requires_grad=True)
    boxes = torch.tensor([[[0, 16.0, 16.0, 16.0, 16.0]]])
    target = torch.from_numpy(instance.no_outline(32))[None, None]
    loss = instance.mask_loss(torch.tensor([[[2.0]]]), protos, {0: (torch.tensor([True]), torch.tensor([0]))}, boxes, target)
    loss.backward()
    assert float(loss.detach()) == 0.0 and torch.isfinite(protos.grad).all() and not protos.grad.any()


# ---- the trainer (YOLOX needed) ----

@pytest.fixture
def run(tmp_path, monkeypatch, request):
    size = getattr(request, "param", (160, 128))
    data = {s: frames(tmp_path, n, s, size) for s, n in (("train", 8), ("valid", 3))}
    monkeypatch.setattr(loaders, "detector_samples",
                        lambda folder, version, split, ids=None, outlines=False: {
                            "samples": [s if outlines else {k: v for k, v in s.items() if k != "polygons"}
                                        for s in data[split]], "left_out": []})
    monkeypatch.setattr(loaders, "verify_image", lambda s: None)

    def make(name, epochs=2, **train):
        recipe = {"arch": yoloxproto.arch("nano", 64, ["purple urchin", "sea star"]),
                  "train": {"dataset": {"version": 1, "hash": "x"}, "class_ids": [1, 3], "tile": 64,
                            "epochs": epochs, "augment": "standard", "seed": 2, "batch": 4, "val_every": 1, **train}}
        recipe["arch"]["family"] = "yoloxproto"
        return models.create(tmp_path / name, modeldefs.arch_key(recipe["arch"]), recipe), recipe
    return make, data


def trainer(mdir, recipe):
    return instance.Trainer(mdir, recipe, {"limits": {"device": "cpu", "threads": 2}})


def epochs(t, mdir, n):
    from app.train import worker
    rows = []
    for e in range(n):
        res = t.run_epoch(e, 0, lambda: False)
        rows.append({"epoch": e, **res["metrics"]})
        worker.write_metrics(mdir, rows)
        t.save(e + 1, 0)
    return rows


@needs_yolox
def test_two_epochs_with_a_mask_loss_and_weights_the_export_loads(run):
    make, _ = run
    mdir, recipe = make("a")
    t = trainer(mdir, recipe)
    assert t.load() == (0, 0)
    d = t.describe()
    assert d["libraries"]["yoloxproto"]["prototypes"] == 16 and "per object" in d["partly_checked"]
    rows = epochs(t, mdir, 2)
    assert all(math.isfinite(r["mask_loss"]) and r["mask_loss"] > 0 for r in rows)
    assert "val_recall" in rows[-1]
    best = torch.load(mdir / "checkpoints" / "best.pt", weights_only=True)["model"]
    net = yoloxproto.build(recipe["arch"])
    net.load_state_dict({k: v.to(net.state_dict()[k].dtype) for k, v in best.items()})   # the same keys
    outs = net(torch.zeros(1, 3, 64, 64))
    assert outs[-1].shape == (1, 16, 16, 16) and outs[0].shape[1] == 4 + 1 + 2 + 16


@needs_yolox
def test_a_copy_of_the_network_trains_on_itself(run):
    """The Apple GPU check deep-copies the network: the copy's hooks and SimOTA wrapper must be its own."""
    make, _ = run
    mdir, recipe = make("b")
    t = trainer(mdir, recipe)
    t.load()
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(2) as pool:
        imgs, targets, _ = t._batch([0, 1], pool, 0, t.train, True)
    twin = copy.deepcopy(t.model)
    out = twin(imgs, targets)
    assert float(out["mask_loss"]) > 0 and not t.model._feats and not twin._feats
    out["total_loss"].backward()
    assert twin.coef[0].weight.grad is not None and t.model.coef[0].weight.grad is None


@needs_yolox
def test_partly_checked_frames_teach_their_checked_objects_only(run):
    make, data = run
    for s in data["train"][:4]:
        s["checked"] = [1]                                                 # sea stars not fully checked here
        star = [b for b in s["boxes"] if b[0] == 3]
        s["ignore"] = [b[1:] for b in star]
        keep = [k for k, b in enumerate(s["boxes"]) if b[0] == 1]
        s["boxes"], s["polygons"] = [s["boxes"][k] for k in keep], [s["polygons"][k] for k in keep]
    mdir, recipe = make("c")
    t = trainer(mdir, recipe)
    assert t.boxes_only == 4 and len(t.train) == 8
    img, boxes, teaches_nothing_here, masks = t._example(next(s for s in t.train if s.get("boxes_only")), 0, 0, True)
    assert not teaches_nothing_here and all(b[0] == 0 for b in boxes) and len(masks) == len(boxes)


@needs_yolox
@pytest.mark.parametrize("run", [(64, 64)], indirect=True)              # frames at the canvas's size: 4-7 cells per urchin
def test_the_masks_are_learned(run):
    """100 epochs on 8 frames: a matched anchor's mask covers its own outline (IoU on the prototype grid; measured
    0.63 after 60 epochs, 0.66 after 100, 0.81 after 150; the mask loss 0.71 -> 0.44 over 100)."""
    make, data = run
    mdir, recipe = make("d", epochs=100, augment="none", val_every=100)
    t = trainer(mdir, recipe)
    t.load()
    rows = epochs(t, mdir, 100)
    t.model.load_state_dict({k: v.to(t.model.state_dict()[k].dtype) for k, v in t.ema.items()})
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(2) as pool:
        imgs, targets, _ = t._batch(list(range(4)), pool, 0, t.train, False)
    net = t.model.train()
    with torch.no_grad():
        net._record = True
        fpn = net.backbone(imgs)
        net.head(fpn, targets[..., :5], imgs)
        feats, matched = net._feats, net._matched
        net._feats, net._matched, net._record = [], {}, False
        coefs = torch.cat([c(f).flatten(2) for c, f in zip(net.coef, feats)], 2)
        protos = net.proto(fpn[0])
    ious = []
    for b, (fg, gt) in matched.items():
        pred = instance.mask_logits(coefs[b][:, fg].t(), protos[b]) > 0
        truth = targets[b, gt, 5:].reshape(len(gt), 16, 16) >= 0.5
        crop = instance.box_crop(targets[b, gt, 1:5], 16, 16) > 0
        for p, tr, c in zip(pred & crop, truth, crop):
            ious.append(float((p & tr).sum()) / max(1.0, float((p | tr).sum())))
    assert rows[-1]["mask_loss"] < 0.75 * rows[0]["mask_loss"]
    assert ious and np.mean(ious) > 0.6, np.mean(ious)          # seeded, CPU: 0.66 measured


@needs_yolox
@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no Apple GPU here")
def test_the_apple_gpu_gives_the_cpus_gradients_with_the_mask_branch(run):
    """Picking matched anchors from a permuted copy of the coefficients gave gradients thousands of times off on the
    Apple GPU (seen in the self-test: 4.3e3, the run fell back to the CPU); indexed in YOLOX's own layout they agree."""
    make, _ = run
    mdir, recipe = make("e")
    t = instance.Trainer(mdir, recipe, {"limits": {"device": "mps", "threads": 2}})
    t.load()
    d = t.describe()
    assert d["device"] == "mps" and not d["warning"]
    assert d["gpu_check"]["worst_relative_difference"] <= d["gpu_check"]["limit"]


def _detector(tmp_path, variant=None):
    """A YOLOX-Nano detector 'pre-trained here' in another project of the data folder, with best.pt."""
    from app.modeldefs import yolox as ydef
    other = tmp_path / "projects" / "pre"
    a = ydef.arch("nano", 64, ["purple urchin", "sea star"])
    if variant:
        a["variant"] = variant
    mdir = models.create(other, modeldefs.arch_key(a), {"arch": a, "train": {"epochs": 1}})
    torch.manual_seed(5)
    torch.save({"model": ydef.build_model(a).state_dict()}, mdir / "checkpoints" / "best.pt")
    return mdir


@needs_yolox
def test_a_start_from_a_yolox_detector_loads_its_backbone_and_box_head_and_leaves_the_masks_fresh(run, tmp_path):
    make, _ = run
    src = _detector(tmp_path)
    mdir, recipe = make("projects/p", start={"kind": "pretrained", "project": "pre", "model": src.name})
    t = trainer(mdir, recipe)
    t.load()
    used = t.describe()["start_loaded"]
    assert used["family"] == "yolox" and used["not_used"] == []
    assert used["fresh"] and all(k.startswith(("proto.", "coef.")) for k in used["fresh"])
    assert any(k.startswith("backbone.") for k in used["loaded"]) and "head.cls_preds.0.weight" in used["loaded"]
    want = torch.load(src / "checkpoints" / "best.pt", weights_only=True)["model"]
    k = "backbone.backbone.stem.conv.weight"
    assert torch.equal(t.model.state_dict()[k].cpu(), want[k])


@needs_yolox
def test_a_relu6_detector_cannot_start_it(run, tmp_path):
    make, _ = run
    src = _detector(tmp_path, {"stem": "conv", "act": "relu6"})
    mdir, recipe = make("projects/p", start={"kind": "pretrained", "project": "pre", "model": src.name})
    with pytest.raises(RuntimeError, match="D124"):
        trainer(mdir, recipe).load()


def test_the_instance_segmenter_may_start_from_a_yolox_detector():
    t = train_job.MODEL_TYPES["yoloxproto-nano-conv"]
    assert "pretrained" in t["starts"] and t["start_families"] == ("yolox", "yoloxproto")


@needs_yolox
def test_stills_with_some_and_with_no_outlines_train(run):
    make, data = run
    for i, s in enumerate(data["train"]):                                # every second still: none; the others: some
        s["polygons"] = [[]] * 3 if i % 2 else [[], *s["polygons"][1:]]
    mdir, recipe = make("part")
    t = trainer(mdir, recipe)
    t.load()
    seen = {True: 0, False: 0}
    for i, s in enumerate(t.train):
        img, boxes, _, masks = t._example(s, 0, i, True)
        got = samples.make(s, t.canvas, recipe["train"]["seed"], 0, i, "standard")
        for m, ((_, key), *_) in zip(masks, got["boxes"]):
            has = bool(got.get("polys", {}).get(key))
            assert (m >= 0).all() if has else (m == -1).all()
            seen[has] += 1
    assert seen[True] and seen[False]
    rows = epochs(t, mdir, 2)
    assert all(math.isfinite(r["mask_loss"]) and r["mask_loss"] > 0 for r in rows)
    for s in data["train"]:
        s["polygons"] = [[]] * 3                                         # none at all in the run: boxes only
    mdir, recipe = make("none")
    t = trainer(mdir, recipe)
    t.load()
    assert all(r["mask_loss"] == 0 and math.isfinite(r["iou_loss"]) for r in epochs(t, mdir, 1))


@needs_yolox
def test_a_dataset_tested_at_another_height_is_scaled_by_each_stills_height(run, tmp_path):
    """D270: the trainer reads the dataset's heights; validation runs at that scale, and a resume keeps it."""
    import json
    make, _ = run
    mdir, recipe = make("a", epochs=1)
    at = mdir.parents[1] / "datasets" / "v1"
    at.mkdir(parents=True)

    def heights(test, ok="yes"):
        (at / "manifest.json").write_text(json.dumps({"number": 1, "frames": [
            {"split": "train", "height": 128}, {"split": "valid", "height": 128}, {"split": "test", "height": test, "split_ok": ok}]}))
        return trainer(mdir, recipe)
    assert "per_height" not in heights(128).eval_scale and "per_height" not in heights(64, "no").eval_scale
    t = heights(64)
    t.load()
    scale = t.describe()["eval_scale"]
    assert scale["per_height"] and epochs(t, mdir, 1)[0]["val_objects"] > 0
    recipe["train"]["eval_scale"] = scale
    assert heights(128).eval_scale == scale
