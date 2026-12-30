"""S10 bite 1: the per-pixel segmenter (app/train/segmenter.py) on SYNTHETIC frames: purple squares are urchins
(id 1), a green band is kelp (id 9), the rest is unknown (id 0). The label rules ("other", partly checked frames),
the version's segmenter frames, the model type, a few epochs with a pause mid-epoch, and one run through the train
job."""

import json

import numpy as np
import pytest
from PIL import Image

from app import modeldefs
from app.datasets import loaders, versions
from app.jobctl import JobControl
from app.train import job as train_job
from app.train import models, segmenter
from app.train import worker
from tests.dataset_fixtures import dive, fake_export
from tests.test_eval_compare import SITES
from tests.test_evaluate import wait

URCHIN, STAR, KELP = 1, 3, 9


def paint(out):
    """Every export image and mask: blue water (unknown), a kelp band at the bottom, the fixture's urchins."""
    coco = json.loads((out / "detector_coco.json").read_text())
    boxes = {}
    for a in coco["annotations"]:
        name = next(i["file_name"] for i in coco["images"] if i["id"] == a["image_id"])
        boxes.setdefault(name, []).append(a)
    for p in (out / "images").iterdir():
        img = np.full((48, 64, 3), (20, 60, 120), np.uint8)
        mask = np.zeros((48, 64), np.uint8)
        img[32:, :] = (30, 140, 40)
        mask[32:, :] = KELP
        for a in boxes.get(p.name, []):
            x, y, w, h = (int(v) for v in a["bbox"])
            img[y:y + h + 4, x:x + w + 1] = (150, 40, 190)
            mask[y:y + h + 4, x:x + w + 1] = URCHIN
        Image.fromarray(img).save(p)
        Image.fromarray(mask, mode="L").save(out / "seg_masks" / (p.stem + ".png"))


@pytest.fixture
def proj(tmp_path):
    folder = tmp_path / "projects" / "p"
    folder.mkdir(parents=True)
    frames = [f for k, s in enumerate(SITES) for f in dive(s, k + 1, 6, urchins=3, checked=(1, 3, 9))]
    frames[0]["checked"] = [URCHIN]                               # kelp not fully checked here
    frames[1]["split_ok"] = "no"                                  # cover only: still a segmenter frame
    frames[2]["checked"] = [STAR]                                 # none of the run's classes checked
    paint(fake_export(folder, frames))
    assert versions.freeze(folder)["new"]
    return folder, frames


def recipe(epochs=2, **train):
    manifest = {"number": 1, "hash": "h", "classes": [{"id": 0, "name": "unknown"}, {"id": 1, "name": "purple urchin"},
                                                     {"id": 9, "name": "kelp"}]}
    key, r = train_job.build_recipe("plainseg-s", {"epochs": str(epochs), "val_every": "1"}, manifest, [URCHIN, KELP],
                                    {"kind": "scratch"})
    r["train"].update(tile=64, batch=8, **train)
    r["arch"]["input"] = [64, 64]
    return key, r


def test_other_is_index_0_and_partly_checked_frames_teach_only_their_checked_classes():
    full = segmenter.label_lut([URCHIN, KELP], [URCHIN, KELP])
    assert (full[0], full[URCHIN], full[KELP], full[STAR], full[255]) == (0, 1, 2, 0, segmenter.IGNORE)
    part = segmenter.label_lut([URCHIN, KELP], [URCHIN])          # kelp not checked: kelp and "other" left out
    assert (part[0], part[URCHIN], part[KELP], part[STAR]) == (segmenter.IGNORE, 1, segmenter.IGNORE, segmenter.IGNORE)


def test_the_versions_segmenter_frames(proj):
    folder, frames = proj
    got = {s: loaders.segmenter_samples(folder, 1, s, [URCHIN, KELP]) for s in ("train", "valid", "test")}
    files = {s["file"]: s for g in got.values() for s in g["samples"]}
    assert frames[1]["file"] in files                             # split check "no": counts for cover (D41)
    assert files[frames[0]["file"]]["checked"] == [URCHIN] and not files[frames[0]["file"]]["full"]
    assert frames[2]["file"] in {x["file"] for g in got.values() for x in g["left_out"]}
    with pytest.raises(loaders.DatasetError, match="unknown, id 0, is the \"other\" class"):
        loaders.segmenter_samples(folder, 1, "train", [0, URCHIN])
    img, lab = segmenter.frame(files[frames[3]["file"]], [URCHIN, KELP], 64)
    assert img.shape == (64, 64, 3) and set(np.unique(lab)) == {0, 1, 2, segmenter.IGNORE}   # padding ignored
    assert (lab[48:] == segmenter.IGNORE).all() and (lab[:48] != segmenter.IGNORE).all()


def test_the_model_type_and_its_recipe():
    t = train_job.MODEL_TYPES["plainseg-s"]
    assert t["kind"] == "segmenter" and t["trainer"] == "plainseg" and t["starts"] == ("scratch",)
    key, r = recipe()
    assert key == "plainseg-s-256-c3" and r["arch"]["classes"] == ["other", "purple urchin", "kelp"]
    assert r["arch"]["kind"] == "segmenter" and r["train"]["class_ids"] == [URCHIN, KELP]


def _epochs(t, mdir, stop_at=None):
    rows = []
    epoch, step = t.load()
    while epoch < t.epochs:
        res = t.run_epoch(epoch, step, stop_at or (lambda: False))
        if not res["done"]:
            t.save(epoch, res["step"])
            return rows, res
        rows.append({"epoch": epoch, **res["metrics"]})
        worker.write_metrics(mdir, rows)
        t.save(epoch + 1, 0)
        epoch, step = epoch + 1, 0
    return rows, None


def test_three_epochs_learn_the_classes_and_a_pause_resumes_where_it_stopped(proj):
    folder, _ = proj
    key, r = recipe(epochs=3)
    mdir = models.create(folder, key, r)
    t = segmenter.Trainer(mdir, r, {"limits": {"device": "cpu", "threads": 2}})
    calls = iter([False, True])
    rows, paused = _epochs(t, mdir, lambda: next(calls, True))            # pause after epoch 0's first step
    assert rows == [] and paused == {"done": False, "step": 1}
    t2 = segmenter.Trainer(mdir, r, {"limits": {"device": "cpu", "threads": 2}})
    assert t2.load() == (0, 1)
    rows, _ = _epochs(t2, mdir)
    d = t2.describe()
    assert d["train_frames_partly_checked"] >= 0 and d["partly_checked"] == "ignore other"
    assert d["other_holds"] == ["unknown", "sea star"]            # D114: what "other" holds, for the pages
    assert [x["epoch"] for x in rows] == [0, 1, 2] and rows[-1]["loss"] < rows[0]["loss"]
    last = rows[-1]
    assert 0 <= last["val_miou"] <= 1 and {"val_iou_other", "val_iou_kelp", "val_cover_within_10_kelp"} <= set(last)
    assert (mdir / "checkpoints" / "best.pt").is_file() and (mdir / "checkpoints" / "last.pt").is_file()


def test_one_epoch_through_the_train_job(proj, tmp_path):
    folder, _ = proj
    key, r = recipe(epochs=1)
    mdir = models.create(folder, key, r)
    jc = JobControl(tmp_path / "jobs")
    jc.register(train_job.train_kind())
    try:
        jid = jc.submit("train", {"model_dir": str(mdir), "trainer": "plainseg", "tools_dir": str(modeldefs.tools_dir())})
        job = wait(jc, jid, "done", "error", timeout=300)
        assert job["state"] == "done", (tmp_path / "jobs" / f"{jid}.log").read_text()[-2000:]
    finally:
        jc.close()
    rows = models.read_metrics(mdir)
    assert len(rows) == 1 and "val_miou" in rows[0]
    rec = json.loads((mdir / "recipe.json").read_text())["train"]["recorded"][-1]
    assert rec["libraries"]["plainseg"] == "app/modeldefs/plainseg.py" and rec["start_used"] == "scratch"


@pytest.mark.skipif(not __import__("torch").backends.mps.is_available(), reason="needs the Apple GPU")
def test_the_apple_gpu_is_used_when_its_gradients_match_the_cpu(proj):
    folder, _ = proj
    key, r = recipe(epochs=1)
    t = segmenter.Trainer(models.create(folder, key, r), r, {"limits": {"device": "auto", "threads": 2}})
    t.load()
    d = t.describe()
    assert d["device"] == "mps" and d["warning"] == "" and d["gpu_check"]["worst_relative_difference"] < 0.01


def test_the_train_page_offers_area_classes_to_a_segmenter_and_says_what_other_holds(tmp_path):
    """S10 bite 2a: kelp (an area class) is on the form, greyed out for a detector; a segmenter run takes it; the
    model line says what its "other" holds (D114)."""
    from tests.test_preview import make_project
    client, folder = make_project(tmp_path, 1)
    paint(fake_export(folder, [f for k, s in enumerate(SITES) for f in dive(s, k + 1, 6, urchins=3, checked=(1, 3, 9))]))
    assert versions.freeze(folder)["new"]
    html = client.get("/p/p/train").text
    kelp = html.split('value="9"')[1].split(">")[0]
    assert 'data-kind="area"' in kelp and "disabled" in kelp and "(area: segmenter only)" in html
    counts = client.get("/p/p/train/counts?version=1&classes=1&classes=9&model_type=plainseg-s").text
    assert "a segmenter, D114" in counts and "validation frames" in counts
    form = {"version": 1, "model_type": "plainseg-s", "classes": ["1", "9"], "epochs": "1", "input": "256",
            "augment": "flip + brightness", "seed": "0", "val_every": "1", "start_kind": "scratch"}
    where = client.post("/p/p/train/run", data=form, follow_redirects=False).headers["location"]
    assert "error" not in where, where
    mid = where.split("model=")[1]
    rec = models.read_recipe(models.root(folder) / mid)
    assert rec["arch"]["classes"] == ["other", "purple urchin", "kelp"] and rec["train"]["class_ids"] == [URCHIN, KELP]
    bad = client.post("/p/p/train/run", data={**form, "model_type": next(k for k, t in train_job.MODEL_TYPES.items()
                                                                          if t["kind"] == "detector")},
                      follow_redirects=False).headers["location"]
    assert "error=" in bad                                             # a detector refuses an area class
    rec["train"]["recorded"] = [{"other_holds": ["unknown", "sea star"], "train_frames_partly_checked": 2}]
    models.write_json(models.root(folder) / mid / "recipe.json", rec)
    line = client.get(f"/p/p/train?model={mid}").text
    assert '"other" holds: unknown, sea star (D114).' in line and "2 training frames with only some" in line


def test_a_trained_segmenter_is_evaluated_through_the_job_with_its_figures(proj, tmp_path):
    """S10 bite 2b: the evaluate job scores a segmenter on its version's fully checked test frames: IoU, cover error
    and cover within 10 points per class with intervals, and the largest object's % error; the model list shows it."""
    from app.evaluate import listing, segment
    from app.evaluate import run as runs
    folder, frames = proj
    key, r = recipe(epochs=30)
    r["train"]["val_every"] = 30
    mdir = models.create(folder, key, r)
    _epochs(segmenter.Trainer(mdir, r, {"limits": {"device": "auto", "threads": 2}}), mdir)
    p = runs.params(folder, mdir.name)
    assert p["kind"] == "segmenter" and p["frames"] == len(segment.test_frames(folder, 1, [URCHIN, KELP]))
    det_key = f"v1-{runs.test_hash(segment.test_frames(folder, 1, [URCHIN, KELP]), [URCHIN, KELP])}"
    assert p["key"] != det_key                                         # never taken for a detector's test set
    with pytest.raises(runs.JobError, match="sensor widths and another model's test set"):
        runs.params(folder, mdir.name, sensor_width=32)
    jc = JobControl(tmp_path / "jobs")
    jc.register(runs.evaluate_kind())
    try:
        job = wait(jc, jc.submit("evaluate", p), "done", "error", timeout=300)
        assert job["state"] == "done", (tmp_path / "jobs" / "1.log").read_text()[-2000:]
    finally:
        jc.close()
    out = runs.eval_dir(folder, mdir.name, p["key"])
    figs = json.loads((out / "metrics.json").read_text())
    assert set(figs["classes"]) == {"other", "purple urchin", "kelp"} and figs["frames"] == p["frames"]
    kelp = figs["classes"]["kelp"]
    assert kelp["iou"]["value"] > 0.5 and kelp["iou"]["interval"] and 0 <= kelp["cover_within_10"]["value"] <= 1
    assert figs["largest_object_error_mean_abs"]["value"] is not None
    ev = json.loads((out / "eval.json").read_text())
    assert ev["kind"] == "segmenter" and ev["other_holds"] == ["unknown", "sea star"]
    assert len((out / "frames.jsonl").read_text().splitlines()) == p["frames"]
    row = listing.row(folder, mdir.name)
    assert row["status"] == "evaluated" and set(row["evals"][0]["scores"]["kelp"]) == set(listing.SEG_SCORES)
    from app.evaluate import compare
    assert compare.test_sets(folder) == []                             # Compare takes segmenters in bite 2c


def test_a_place_with_an_animal_nobody_approved_is_not_other(tmp_path):
    """D214, QC PR 351: its pixels were "other", so the model learned the animal as background."""
    import numpy as np
    from PIL import Image
    from app.train import segmenter
    Image.new("RGB", (40, 20), (9, 9, 9)).save(tmp_path / "a.png")
    m = np.zeros((20, 40), np.uint8)
    m[2:6, 2:6] = 3
    Image.fromarray(m).save(tmp_path / "m.png")
    s = {"file": "a.png", "image": str(tmp_path / "a.png"), "mask": str(tmp_path / "m.png"), "checked": [3],
         "ignore": [[4, 4, 10, 10]]}
    lab = segmenter.frame(s, [3], 40)[1]
    assert (lab[2:6, 2:6] == 1).all() and (lab[6:14, 4:14] == segmenter.IGNORE).all() and lab[1, 1] == 0 and lab[8, 20] == 0
