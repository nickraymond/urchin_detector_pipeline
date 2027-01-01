"""D258: the RF-DETR run trained outside the app becomes a frozen dataset and a model of the project."""

import json
import pickle
import sqlite3
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw

from app.datasets import breakdown, loaders, versions
from app.evaluate import listing
from app.evaluate import run as eval_runs
from app.jobctl.store import Store
from app.studio import models as studio_models
from app.train import bring_in, models, starting, tiles
from tests.test_preview import make_project

DIVES = {"Reef-24-07-14": "train", "Wall-25-08-29": "train", "Cove-22-10-15": "valid", "Point-21-07-30": "test"}
CLASSES = [{"model_output": 1, "name": "sea star", "app_class_id": 3}, {"model_output": 2, "name": "fish", "app_class_id": 6}]
ROUND = {"round": 1, "seconds": 9, "at": "x", "val/ema_segm_mAP_50": 0.4, "val/ema_segm_mAP_50_95": 0.2, "train/loss": 3.0}


def ended(run, stage, checkpoint):
    (run / "result.json").write_text(json.dumps({"stage": stage, "checkpoint": checkpoint,
                                                 "sha256": versions.sha256_file(run / checkpoint), "validate": {"mask_ap50": 0.5}}))


def second_stage(run):
    """stage2/ as the training leaves it: started from stage 1's averaged weights, two rounds, its set a link to stage 1's."""
    two = run / "stage2"
    (two / "run").mkdir(parents=True)
    (run / "set").mkdir()
    (two / "set").symlink_to(run / "set")
    start = run / "run" / "checkpoint_best_ema.pth"
    (two / "run" / "checkpoint_best_total.pth").write_bytes(b"two")
    (two / "settings.json").write_text(json.dumps({"input": 504, "weights_from": str(start), "weights_sha256": versions.sha256_file(start),
                                                   "stage1_rounds": 1, "train": {"lr": 1e-5}}))
    (two / "rounds.jsonl").write_text("".join(json.dumps({**ROUND, "round": n, "val/ema_segm_mAP_50": round(0.4 + n / 10, 2)}) + "\n" for n in (1, 2)))


@pytest.fixture
def brought(tmp_path, monkeypatch):
    _, folder = make_project(tmp_path, 1)
    conn, stills, rows = sqlite3.connect(folder / "state.sqlite"), [], []
    for n, (dive, split) in enumerate(DIVES.items()):
        for j in range(2):
            f = f"{dive}-0900-GX01_abc{n}_{j}.jpg"
            im = Image.new("RGB", (360, 180), (30, 80, 95))
            ImageDraw.Draw(im).rectangle([20, 20, 59, 59], fill=(220, 120, 50))
            im.save(folder / "frames" / f)
            conn.execute("INSERT INTO frames (file, video, timestamp_ms, status) VALUES (?, ?, ?, 'kept')", (f, f"/v/{dive}-0900-GX01.MP4", j))
            box = lambda x: [[x, 20, x + 40, 20, x + 40, 60, x, 60]]
            animals = [{"name": "sea star", "box": [20, 20, 60, 60], "poly": box(20)}, {"name": "fish", "box": [100, 20, 140, 60], "poly": box(100)},
                       {"name": "kelp", "box": [200, 20, 240, 60], "poly": box(200)}]
            stills.append({"file": f, "dive": dive, "animals": animals, "paint": [[300, 100, 400, 170]], "wh": [360, 180]})
            rows.append({"file": f, "sha256": versions.sha256_file(folder / "frames" / f), "dive": dive, "split": split, "used": not (n == 0 and j),
                         "approved": {"sea star": 1, "fish": 1, "kelp": 1}})
    conn.commit()
    run = tmp_path / "run1"
    (run / "dataset").mkdir(parents=True)
    (run / "run").mkdir()
    (run / "run" / "checkpoint_best_ema.pth").write_bytes(b"ema")
    (run / "dataset" / "gathered.pkl").write_bytes(pickle.dumps(stills))
    (run / "dataset" / "manifest.json").write_text(json.dumps({
        "name": "first set", "frozen_at": "2026-12-31T23:00:00", "hash": "h1", "classes": CLASSES, "stills": rows,
        "tiling": {"tile": "still height / 1.8", "overlap": 0.2}}))
    (run / "rounds.jsonl").write_text(json.dumps(ROUND) + "\n")
    (run / "settings.json").write_text(json.dumps({"input": 504, "train": {"seed": 1, "early_stopping_patience": 10}}))
    (run / "run_info.json").write_text(json.dumps({"weights_sha256": starting.PUBLISHED["rfdetr-seg-large-coco"]["sha256"]}))
    ended(run, 1, "run/checkpoint_best_ema.pth")
    monkeypatch.setattr(bring_in.train_job, "tool_python", lambda *a: "python")
    asked = []

    def convert(cmd, **kw):
        asked.append(cmd)
        open(cmd[4], "wb").write(b"weights")
        return SimpleNamespace(returncode=0, stderr="", stdout="a note\n" + ("regular" if "regular" in cmd[3] else "ema") + "\n")
    monkeypatch.setattr(bring_in.subprocess, "run", convert)
    return folder, run, asked


def test_the_run_becomes_a_dataset_with_its_own_split_and_a_model(brought):
    folder, run, asked = brought
    (folder / "export").mkdir()
    (folder / "export" / "mine.txt").write_text("keep")
    before = {p: p.read_bytes() for p in run.rglob("*") if p.is_file()}
    made, mdir = bring_in.bring(run, folder, folder)
    b = breakdown.of(folder, made["number"])
    assert {s: v["stills"] for s, v in b["splits"].items()} == {"train": 3, "valid": 2, "test": 2}
    assert [v["dives"] for v in b["splits"].values()] == [2, 1, 1] and b["splits"]["train"]["no_answer"] == 3
    assert {c["name"]: c["train"]["masks"] for c in b["classes"]} == {"sea star": 3, "fish": 3}       # kelp was not trained
    got = loaders.detector_samples(folder, made["number"], "valid", [3, 6], outlines=True)["samples"]
    assert len(got) == 2 and got[0]["ignore"] == [[300, 100, 60, 70]] and len(got[0]["polygons"]) == 2
    rec = models.read_recipe(mdir)
    assert rec["arch"]["classes"] == ["sea star", "fish"] and rec["train"]["class_ids"] == [3, 6]
    assert rec["train"]["dataset"]["breakdown"] == b and rec["train"]["brought_in"]["finished"] is True
    assert eval_runs.scale_for(folder, rec["train"])["eval_scale"]["factor"] == pytest.approx(504 * 1.8 / 180)
    assert models.read_metrics(mdir)[0] == {"epoch": 0, "seconds": 9, "val_mask_ap50": 0.4, "val_mask_ap50_95": 0.2, "loss": 3.0}
    assert (mdir / "checkpoints" / "best.pt").read_bytes() == b"weights" and asked[0][3].endswith("checkpoint_best_ema.pth")
    assert {p: p.read_bytes() for p in run.rglob("*") if p.is_file()} == before
    assert [p.name for p in (folder / "export").iterdir()] == ["mine.txt"] and not list(folder.glob("export.*"))
    with pytest.raises(bring_in.BringInError, match="in the project already: " + mdir.name):
        bring_in.bring(run, folder, folder)


def test_a_changed_still_or_a_pickle_with_code_makes_nothing(brought):
    folder, run, _ = brought
    f = next((folder / "frames").glob("Cove*"))
    Image.fromarray(np.zeros((180, 360, 3), np.uint8)).save(f)
    with pytest.raises(bring_in.BringInError, match="is not the picture this run learned from"):
        bring_in.bring(run, folder, folder)
    assert not versions.list_versions(folder) and not models.list_ids(folder) and not list(folder.glob("export*"))
    (run / "dataset" / "gathered.pkl").write_bytes(pickle.dumps([print]))
    with pytest.raises(bring_in.BringInError, match="not plain data"):
        bring_in.bring(run, folder, folder)


@pytest.mark.parametrize("state", ["queued", "running", "pausing"])
def test_nothing_goes_in_while_a_job_runs(brought, state):
    folder, run, _ = brought
    jobs = folder.parents[1] / "jobs"                       # where app/jobctl keeps it
    jobs.mkdir(exist_ok=True)
    store = Store(jobs / "jobs.sqlite")
    job = store.add("export", {}, state=state)
    with pytest.raises(bring_in.BringInError, match="A job is running or waiting"):
        bring_in.bring(run, folder, folder)
    assert not versions.list_versions(folder)
    store.update(job, state="done")
    bring_in.bring(run, folder, folder)
    store.close()


def test_a_run_that_has_not_ended_needs_the_flag_and_the_ended_one_still_goes_in(brought):
    folder, run, _ = brought
    (run / "result.json").unlink()
    (run / "DONE").write_text("x")                          # stage 1's: stage 2 may still be running
    with pytest.raises(bring_in.BringInError, match="has not ended"):
        bring_in.bring(run, folder, folder)
    one, early = bring_in.bring(run, folder, folder, unfinished=True)
    assert models.read_recipe(early)["train"]["brought_in"]["finished"] is False
    (run / "run" / "checkpoint_best_total.pth").write_bytes(b"total")
    ended(run, 1, "run/checkpoint_best_total.pth")
    two, late = bring_in.bring(run, folder, folder)
    assert late != early and two["number"] == one["number"] and len(versions.list_versions(folder)) == 1


def test_two_stages_become_one_model_when_the_second_won(brought):
    folder, run, asked = brought
    second_stage(run)
    ended(run, 2, "stage2/run/checkpoint_best_total.pth")
    _, mdir = bring_in.bring(run, folder, folder)
    rec = models.read_recipe(mdir)["train"]
    assert [(r["epoch"], r["val_mask_ap50"]) for r in models.read_metrics(mdir)] == [(0, 0.4), (1, 0.5), (2, 0.6)]
    assert rec["epochs"] == 3 and rec["brought_in"]["stage2"]["settings"]["train"] == {"lr": 1e-5}
    assert rec["brought_in"]["result"]["validate"] == {"mask_ap50": 0.5}
    assert asked[0][3].endswith("stage2/run/checkpoint_best_total.pth")


def test_a_stage_won_by_plain_weights_shows_their_scores(brought):
    """The run of 2026-12-31: stage 1's best were averaged weights, stage 2's the plain ones."""
    folder, run, asked = brought
    second_stage(run)
    two = run / "stage2"
    (two / "rounds.jsonl").write_text("".join(json.dumps({**ROUND, "round": n, "val/segm_mAP_50": 0.8, "val/segm_mAP_50_95": 0.6 + n / 100,
                                                          "val/mAP_50": 0.9, "val/ema_mAP_50": 0.1}) + "\n" for n in (1, 2)))
    (two / "run" / "checkpoint_best_regular.pth").write_bytes(b"plain")
    ended(run, 2, str(two / "run" / "checkpoint_best_regular.pth"))
    _, mdir = bring_in.bring(run, folder, folder)
    assert [(r["val_mask_ap50"], r["val_mask_ap50_95"], r.get("val_box_ap50")) for r in models.read_metrics(mdir)] == [
        (0.4, 0.2, None), (0.8, 0.61, 0.9), (0.8, 0.62, 0.9)]
    assert models.read_recipe(mdir)["train"]["brought_in"]["weights_kind"] == "regular"
    assert asked[0][3].endswith("stage2/run/checkpoint_best_regular.pth")


def test_every_still_is_cut_by_its_own_height_as_in_the_run(brought):
    folder, run, _ = brought
    _, mdir = bring_in.bring(run, folder, folder)
    new = models.read_recipe(mdir)["train"]["eval_scale"]
    first = {"factor": 0.945, "rule": "tiles of a still's height / 1.8, as in training"}       # the model brought in before this
    for scale in (new, first):
        assert [tiles.factor_of(scale, {"height": h}, 504) * h for h in (960, 2160, 2988)] == pytest.approx([907.2] * 3, abs=.01)
    assert tiles.factors(first, [{"file": "a", "height": 960}, {"file": "b", "height": 2160}], 504) == {"a": 0.945, "b": 0.42}
    for own in ({"factor": 0.3}, {"factor": None}, {}):
        assert tiles.factor_of(own, {"height": 2160}, 504) == tiles.factors(own, [], 504) == own.get("factor")


def test_models_shows_the_day_the_training_ended(brought):
    folder, run, _ = brought
    (run / "rounds.jsonl").write_text("".join(json.dumps({**ROUND, "round": n, "at": at}) + "\n" for n, at in (
        (1, "2026-12-31T23:10:00"), (2, "2027-01-01T10:20:30"))))
    _, mdir = bring_in.bring(run, folder, folder)
    assert listing.row(folder, mdir.name)["date"] == "2027-01-01 10:20"
    assert [r["date"] for r in studio_models.rows(folder)] == ["2027-01-01"]
    (mdir / "rounds.jsonl").unlink()
    assert listing.row(folder, mdir.name)["date"] == ""


def test_when_the_first_stage_won_the_second_is_a_note(brought):
    folder, run, asked = brought
    second_stage(run)
    _, mdir = bring_in.bring(run, folder, folder)
    rec = models.read_recipe(mdir)["train"]
    assert len(models.read_metrics(mdir)) == 1 and len(rec["brought_in"]["stage2"]["rounds"]) == 2
    assert asked[0][3].endswith("run1/run/checkpoint_best_ema.pth")


@pytest.mark.parametrize("change, says", [
    (lambda run: (run / "stage2" / "run" / "checkpoint_best_total.pth").write_bytes(b"later"), "is not the file that result.json names"),
    (lambda run: (run / "run" / "checkpoint_best_ema.pth").write_bytes(b"other"), "did not start from stage 1"),
    (lambda run: ended(run, 2, "run/checkpoint_best_ema.pth"), "not in stage2/"),
    (lambda run: ended(run, 1, "stage2/run/checkpoint_best_total.pth"), "do not belong together"),
    (lambda run: ended(run, 2, "../outside.pth"), "not a file of this run")])
def test_stages_that_do_not_fit_together_make_nothing(brought, change, says):
    folder, run, _ = brought
    second_stage(run)
    (run.parent / "outside.pth").write_bytes(b"x")
    ended(run, 2, "stage2/run/checkpoint_best_total.pth")
    change(run)
    with pytest.raises(bring_in.BringInError, match=says):
        bring_in.bring(run, folder, folder)
    assert not versions.list_versions(folder) and not models.list_ids(folder)


def test_a_failed_weights_step_leaves_no_export_and_the_next_try_keeps_the_dataset_id(brought, monkeypatch):
    folder, run, _ = brought
    good = bring_in.subprocess.run
    monkeypatch.setattr(bring_in.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=1, stderr="no fit"))
    with pytest.raises(bring_in.BringInError, match="no fit"):
        bring_in.bring(run, folder, folder)
    assert not list(folder.glob("export*")) and not models.list_ids(folder)
    monkeypatch.setattr(bring_in.subprocess, "run", good)
    made, _ = bring_in.bring(run, folder, folder)
    assert made["manifest"]["dataset_id"] == "s-001" and not list(folder.glob("export*"))


@pytest.mark.parametrize("name", ["rounds.jsonl", "dataset/gathered.pkl"])
def test_a_file_cut_short_says_so(brought, name):
    folder, run, _ = brought
    (run / name).write_bytes((run / name).read_bytes()[:-9])
    with pytest.raises(bring_in.BringInError, match="cut short or damaged"):
        bring_in.bring(run, folder, folder)
