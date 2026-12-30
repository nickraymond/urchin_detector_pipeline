"""S10, instance bite 2: masks out of yoloxproto's outputs, scored against the true outlines (app/evaluate/instance.py),
in the trainer's validation and through the evaluate job. Synthetic only."""

import json
import math

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw

from app.datasets import versions
from app.evaluate import instance as ev
from app.evaluate import metrics
from app.jobctl import JobControl
from app.train import instance, models
from app.train import job as train_job
from tests.dataset_fixtures import dive, fake_export
from tests.test_eval_compare import SITES
from tests.test_evaluate import wait
from tests.test_instance_trainer import disc, needs_yolox


def test_mask_iou_of_masks_at_different_places():
    a = (2, 3, np.ones((4, 4), bool))
    assert ev.mask_iou(a, a) == 1.0
    assert ev.mask_iou(a, (4, 3, np.ones((4, 4), bool))) == pytest.approx(8 / 24)
    assert ev.mask_iou(a, (20, 20, np.ones((2, 2), bool))) == 0.0


def test_decode_builds_each_mask_from_its_coefficients_and_cuts_it_to_its_box():
    n_cls, K, C = 1, 2, 32
    maps = []
    for stride in (8, 16, 32):
        g = C // stride
        m = torch.zeros(1, 4 + 1 + n_cls + K, g, g)
        m[:, 2:4] = math.log(16 / stride)                      # 16 px boxes
        if stride == 8:
            m[0, 4, 1, 1], m[0, 5, 1, 1] = 0.9, 0.9                # one confident box at cell (1, 1): centre (8, 8)
            m[0, 6, 1, 1], m[0, 7, 1, 1] = 10.0, -10.0             # mask = prototype 0
        maps.append(m)
    protos = torch.full((1, K, C // 4, C // 4), -1.0)
    protos[0, 0, 0:2, 0:2] = 1.0                                   # prototype 0: the top-left 8 x 8 px
    [(det, masks)] = ev.decode(maps, protos, n_cls, (8, 16, 32), 0.1, 0.45, 100)
    assert len(det) == 1 and det[0, :4].tolist() == pytest.approx([8, 8, 16, 16]) and det[0, 4] == pytest.approx(0.81)
    x0, y0, m = masks[0]
    assert (x0, y0, m.shape) == (0, 0, (16, 16)) and m[:7, :7].all() and not m[10:, :].any()


def test_mask_ap50_and_iou_per_object_on_a_hand_made_case():
    frames = [{"file": "a", "boxes": [[1, 0, 0, 10, 10], [1, 20, 0, 10, 10]]},
              {"file": "b", "boxes": [[1, 0, 0, 10, 10]]}]
    lines = {"a": {"boxes": [[1, 0, 0, 10, 10, 0.9], [1, 20, 0, 10, 10, 0.8], [1, 40, 0, 9, 9, 0.7]],
                   "mask_iou": [[0, 0, 0.8], [1, 1, 0.4]]},          # the second box's mask misses (IoU 0.4)
             "b": {"boxes": [[1, 0, 0, 10, 10, 0.2]], "mask_iou": [[0, 0, 0.9]]}}   # under the 0.3 threshold
    figs = ev.figures(frames, lines, [1], 0.3)["classes"]["1"]
    # hits in score order: 0.9 yes, 0.8 no, 0.7 no, 0.2 yes (3 true objects)
    assert figs["mask_ap50"]["value"] == pytest.approx(metrics.ap50([(0.9, 1), (0.8, 0), (0.7, 0), (0.2, 1)], 3))
    assert figs["mask_iou_mean"]["value"] == pytest.approx((0.8 + 0.4 + 0.0) / 3)   # b's only box is under threshold
    assert figs["mask_iou_50"]["value"] == pytest.approx(1 / 3) and figs["mask_iou_50"]["objects"] == 3
    assert figs["mask_ap50"]["interval"] is not None
    assert ev.figures(frames, lines, [1], 0.3, n_draws=0)["classes"]["1"]["mask_ap50"]["interval"] is None


def outline_less(n, without, preds):
    """n true urchins of 10 x 10 in one frame, those in `without` with a box only, and the predictions' (score, truth,
    IoU of the masks) as an evaluation's line."""
    square = lambda x: [[x, 0, x + 10, 0, x + 10, 10, x, 10]]                                  # noqa: E731
    f = {"file": "a", "width": 200, "height": 50, "boxes": [[1, 20 * k, 0, 10, 10] for k in range(n)],
         "polygons": [[] if k in without else square(20 * k) for k in range(n)]}
    return f, {"a": {"boxes": [[1, 20 * t, 0, 10, 10, s] for s, t, _ in preds],
                     "mask_iou": [[i, t, v] for i, (_, t, v) in enumerate(preds) if v]}}


def test_an_urchin_without_an_outline_is_left_out_of_the_mask_figures():
    """QC of PR 363: it had an empty outline, so a model that drew every urchin perfectly scored 0.36 instead of 1."""
    perfect = [(0.9 - k / 100, k, 0.0 if k % 2 else 1.0) for k in range(6)]
    f, lines = outline_less(6, {1, 3, 5}, perfect)
    got = ev.figures([f], lines, [1], 0.3)["classes"]["1"]
    assert (got["mask_ap50"]["value"], got["mask_iou_mean"]["value"], got["mask_iou_50"]["value"]) == (1.0, 1.0, 1.0)
    assert got["mask_ap50"]["objects"] == 3 and got["mask_ap50"]["interval"] == [1.0, 1.0]
    box = metrics.figures([f], {"a": lines["a"]["boxes"]}, [1], 1.0, 0.3)["classes"]["1"]
    assert box["ap50"]["value"] == 1.0 and box["recall"]["objects"] == 6                       # normal for boxes
    # wrong ones still count: a second box on the same urchin, one on nothing, and a missed urchin that has an outline
    f, lines = outline_less(4, {1, 3}, [(0.95, 1, 0), (0.9, 1, 0), (0.8, 7, 0), (0.7, 0, 0.9)])
    got = ev.figures([f], lines, [1], 0.3, n_draws=0)["classes"]["1"]
    assert got["mask_ap50"]["value"] == pytest.approx(metrics.ap50([(0.9, 0), (0.8, 0), (0.7, 1)], 2))
    assert got["mask_iou_mean"]["value"] == pytest.approx(0.45)
    # an outline is matched first, whatever lies under it
    f, lines = outline_less(2, {1}, [(0.9, 0, 0.8)])
    f["boxes"][1] = list(f["boxes"][0])
    assert ev.figures([f], lines, [1], 0.3, n_draws=0)["classes"]["1"]["mask_ap50"]["value"] == 1.0


def test_no_outline_at_all_gives_no_mask_score():
    f, lines = outline_less(3, {0, 1, 2}, [(0.9, 0, 0), (0.8, 9, 0)])
    got = ev.figures([f], lines, [1], 0.3)["classes"]["1"]
    assert [got[k]["value"] for k in ("mask_ap50", "mask_iou_mean", "mask_iou_50")] == [None] * 3
    assert got["mask_ap50"]["interval"] is None and got["frames_with_class"] == 0


class Exact:
    """A predictor that finds every true object of the frame (given in canvas pixels of one tile) with its mask."""
    batch = 4

    def __init__(self, objects):
        self.objects = objects                                   # [(cx, cy, r)] in resized-frame pixels

    def predict(self, tiles_):
        out = []
        for _ in tiles_:
            det, masks = [], []
            for cx, cy, r in self.objects:
                det.append([cx, cy, 2 * r, 2 * r, 0.9, 0])
                im = Image.new("1", (2 * r, 2 * r), 0)
                ImageDraw.Draw(im).polygon([(x - cx + r, y - cy + r) for x, y in
                                            zip(disc(cx, cy, r)[::2], disc(cx, cy, r)[1::2])], fill=1)
                masks.append((cx - r, cy - r, np.asarray(im, bool)))
            out.append((np.asarray(det, np.float32), masks))
        return out


def test_a_frame_scores_an_exact_mask_near_1(tmp_path):
    p = tmp_path / "f.png"
    Image.new("RGB", (64, 64)).save(p)
    sample = {"file": "f.png", "image": str(p), "width": 64, "height": 64, "ignore": [],
              "boxes": [[1, 12, 12, 20, 20]], "polygons": [[disc(22, 22, 10)]]}
    boxes, ious, n = ev.frame(sample, 1.0, 64, 0, Exact([(22, 22, 10)]), 0.45)
    assert n == 1 and len(boxes) == 1 and boxes[0][1:5] == [12, 12, 20, 20]
    assert ious[0][:2] == [0, 0] and ious[0][2] > 0.9


# ---- through the trainer and the evaluate job (YOLOX needed) ----

def paint(out):
    """Every export frame: blue water with the fixture's urchins drawn as discs (r 8) and their outlines in the COCO."""
    coco = json.loads((out / "detector_coco.json").read_text())
    by = {}
    for a in coco["annotations"]:
        by.setdefault(a["image_id"], []).append(a)
    for img in coco["images"]:
        im = Image.new("RGB", (64, 48), (20, 60, 120))
        d = ImageDraw.Draw(im)
        for k, a in enumerate(by.get(img["id"], [])):
            cx, cy = 12 + 20 * (k % 3), 14 + 20 * (k // 3)
            poly = disc(cx, cy, 8)
            d.polygon(poly, fill=(150, 40, 190) if a["category_id"] == 1 else (230, 120, 30))
            a["bbox"], a["segmentation"] = [cx - 8, cy - 8, 16, 16], [[round(v, 2) for v in poly]]
        im.save(out / "images" / img["file_name"])
    (out / "detector_coco.json").write_text(json.dumps(coco))


@pytest.fixture
def proj(tmp_path):
    folder = tmp_path / "projects" / "p"
    folder.mkdir(parents=True)
    paint(fake_export(folder, [f for k, s in enumerate(SITES) for f in dive(s, k + 1, 6, urchins=2)]))
    assert versions.freeze(folder)["new"]
    return folder


@needs_yolox
def test_validation_and_the_evaluate_job_score_the_masks(proj, tmp_path):
    from app.evaluate import run as runs
    from app.train import worker
    manifest = {"number": 1, "hash": "h", "classes": [{"id": 1, "name": "purple urchin"}]}
    key, r = train_job.build_recipe("yoloxproto-nano-conv", {"epochs": "2", "val_every": "1", "augment": "none"},
                                    manifest, [1], {"kind": "scratch"})
    r["train"].update(tile=64, batch=8)
    r["arch"]["input"] = [64, 64]
    mdir = models.create(proj, key, r)
    t = instance.Trainer(mdir, r, {"limits": {"device": "cpu", "threads": 2}})
    t.load()
    rows = []
    for e in range(2):
        rows.append({"epoch": e, **t.run_epoch(e, 0, lambda: False)["metrics"]})
        worker.write_metrics(mdir, rows)
        t.save(e + 1, 0)
    assert "val_mask_ap50" in rows[-1] and "val_mask_iou_mean" in rows[-1]
    p = runs.params(proj, mdir.name)
    assert p["kind"] == "instance" and p["predictor"] == "app.evaluate.instance:Predictor"
    with pytest.raises(runs.JobError, match="instance segmenter"):
        runs.params(proj, mdir.name, sensor_width=32)
    jc = JobControl(tmp_path / "jobs")
    jc.register(runs.evaluate_kind())
    try:
        job = wait(jc, jc.submit("evaluate", p), "done", "error", timeout=300)
        assert job["state"] == "done", (tmp_path / "jobs" / "1.log").read_text()[-2000:]
    finally:
        jc.close()
    out = runs.eval_dir(proj, mdir.name, p["key"])
    figs = json.loads((out / "metrics.json").read_text())
    masks = figs["masks"]["classes"]["1"]
    assert set(masks) >= {"mask_ap50", "mask_iou_mean", "mask_iou_50"} and masks["mask_ap50"]["objects"] > 0
    assert "recall" in figs["classes"]["1"]                              # the box figures stay the detector's
    assert json.loads((out / "eval.json").read_text())["kind"] == "instance"
    lines = [json.loads(x) for x in (out / "predictions.jsonl").read_text().splitlines()]
    assert len(lines) == p["frames"] and all("mask_iou" in x for x in lines)


def test_a_mask_made_from_the_cells_around_its_box_equals_the_whole_grid_upsampled():
    rng = np.random.default_rng(3)
    protos, canvas = torch.from_numpy(rng.normal(size=(16, 16, 16)).astype(np.float32)), 64
    for _ in range(40):
        coef = torch.from_numpy(rng.normal(size=16).astype(np.float32))
        cx, cy, w, h = rng.uniform(0, 64), rng.uniform(0, 64), rng.uniform(1, 60), rng.uniform(1, 60)
        x0, y0, m = ev._mask(coef, protos, (cx, cy, w, h), canvas)
        full = torch.nn.functional.interpolate((coef @ protos.flatten(1)).view(1, 1, 16, 16), size=(64, 64),
                                               mode="bilinear", align_corners=False)[0, 0].numpy() > 0
        assert np.array_equal(m, full[y0:y0 + m.shape[0], x0:x0 + m.shape[1]])
