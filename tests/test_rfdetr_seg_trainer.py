"""D255: RF-DETR-Seg Large as a normal model type: its recipe, tool environment, published weights and scoring, and the
trainer itself in its tool environment on synthetic frames (skipped where that is not set up)."""

import json
import subprocess
from pathlib import Path

import pytest

from app import modeldefs
from app.evaluate import run as eval_runs
from app.modeldefs import rfdetr as rdef
from app.studio import models as studio_models
from app.studio import score as studio_score
from app.studio import train as studio_train
from app.train import job as train_job
from app.train import starting, worker

REPO = Path(__file__).resolve().parents[1]
TOOL_PYTHON = modeldefs.tools_dir() / train_job.TOOL_ENVS["rfdetr-seg"] / "bin" / "python"
MANIFEST = {"number": 1, "hash": "h", "classes": [{"id": 1, "name": "purple urchin"}]}
WEIGHTS = "rfdetr-seg-large-coco"


def test_the_recipe_is_an_instance_segmenter_from_the_published_weights():
    began = starting.record({"kind": "published", "name": WEIGHTS})
    key, recipe = train_job.build_recipe("rfdetr-seg-large", {}, MANIFEST, [1], began)
    a, t = recipe["arch"], recipe["train"]
    assert key == "rfdetr-seg-large-504-c1" and a["kind"] == "instance" and a["outputs"]["names"] == ["dets", "labels", "masks"]
    assert not modeldefs.check(a) and "rfdetr==1.9.4" in a["code"]["commit"] and "export" not in a
    assert (t["trainer"], t["epochs"], t["val_every"], t["patience"]) == ("rfdetr-seg", 100, 5, 4)
    assert t["start"]["sha256"] == starting.PUBLISHED[WEIGHTS]["sha256"] and "Apache-2.0" in t["start"]["licences"][0]
    assert "patience" not in train_job.build_recipe("yolox-nano-conv", {}, MANIFEST, [1], {"kind": "scratch"})[1]["train"]
    with pytest.raises(ValueError, match="Input size"):
        train_job.build_recipe("rfdetr-seg-large", {"input": "256"}, MANIFEST, [1], began)


def test_it_is_no_camera_candidate_and_its_input_is_a_multiple_of_24():
    assert all(a["size"] != "seg-large" for a in modeldefs.candidates())
    assert "multiple of 24" in modeldefs.check(rdef.trained_arch("seg-large", 500, ["u"]))[0]
    assert modeldefs.check({**rdef.trained_arch("seg-large", 504, ["u"]), "kind": "detector"})


def test_training_and_scoring_run_in_its_own_tool_environment(tmp_path):
    with pytest.raises(ValueError, match="rfdetr-train-venv, which is not set up.*Set up the tools"):
        train_job.tool_python("rfdetr-seg", tmp_path)
    python = tmp_path / "rfdetr-train-venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text("")
    job = train_job.prepare({"trainer": "rfdetr-seg", "tools_dir": str(tmp_path), "model_dir": "m"})
    assert (job["python"], job["trainer"]) == (str(python), "app.train.rfdetr_seg:Trainer")
    ev = eval_runs.prepare({"trainer": "rfdetr-seg", "tools_dir": str(tmp_path), "predictor": eval_runs.PREDICTORS["rfdetr-seg"]})
    assert ev["python"] == str(python)


def test_train_new_never_starts_it_from_scratch_and_missing_weights_say_what_to_do(tmp_path):
    folder = tmp_path / "projects" / "p"
    folder.mkdir(parents=True)
    _, recipe = train_job.build_recipe("rfdetr-seg-large", {}, MANIFEST, [1], {"kind": "scratch"})
    assert studio_train._start(folder, recipe, "rfdetr-seg-large") == WEIGHTS
    assert "downloads them first" in starting.published_path(tmp_path, WEIGHTS)[1]
    _, small = train_job.build_recipe("yolox-nano-conv", {}, MANIFEST, [1], {"kind": "scratch"})
    assert studio_train._start(folder, small, "yolox-nano-conv") == ""          # its file is not there either
    assert studio_train.epochs_of("rfdetr-seg-large") == 100 and studio_train.epochs_of("yolox-nano-conv") == studio_train.EPOCHS


def test_a_finished_one_is_listed_and_scored_by_itself_but_never_offered_on_deploy(tmp_path, monkeypatch):
    row = {"id": "m1", "kind": "instance", "type": "rfdetr-seg-large", "size": "seg-large", "status": "trained", "evals": []}
    monkeypatch.setattr(studio_models.listing, "rows", lambda folder, data_dir=None, show_archived=False: [row])
    got = studio_models.rows(tmp_path)[0]
    assert (got["arch"], got["arch_size"], got["status"]) == ("RF-DETR", "Large", "Trained")
    assert got["computer"] and not got["deployable"]

    class Jobs:
        sent = []

        def list(self):
            return []

        def submit(self, kind, params, project=None):
            self.sent.append((kind, params["model_id"]))
    cfg = type("C", (), {"outside_data_dir": None, "tools_dir": tmp_path})
    monkeypatch.setattr(studio_score.eval_runs, "params", lambda folder, mid, outside_dir=None: {"model_id": mid})
    monkeypatch.setattr(studio_score.eval_runs, "prepare", lambda p: p)
    assert studio_score.queue(cfg, Jobs(), tmp_path, [got]) == "m1" and Jobs.sent == [("evaluate", "m1")]


def test_a_run_ends_when_its_checks_stop_getting_better():
    rows = [{"epoch": e, **({"val_recall": r, "val_precision": 0.5} if r is not None else {})}
            for e, r in enumerate([0.1, None, 0.6, None, 0.5, None, 0.6])]
    assert worker.stalled(rows, 2) and not worker.stalled(rows, 3)
    assert not worker.stalled(rows, 0) and not worker.stalled([], 2)
    assert not worker.stalled([*rows, {"epoch": 7, "val_recall": 0.7, "val_precision": 0.5}], 2)


@pytest.mark.skipif(not TOOL_PYTHON.is_file(), reason="RF-DETR-Seg Large's tool environment is not set up")
def test_it_trains_pauses_resumes_validates_masks_and_predicts():
    got = subprocess.run([str(TOOL_PYTHON), "-m", "tests.rfdetr_seg_in_env"], cwd=REPO, capture_output=True, text=True,
                         timeout=900, env={"PATH": "/usr/bin:/bin", "PYTHONPATH": str(REPO)})
    assert got.returncode == 0, got.stderr[-3000:]
    out = json.loads(got.stdout.strip().splitlines()[-1])
    start = out["start"]
    assert start["kind"] == "published" and start["tensors_fresh"] == 0 and start["first_rows_only"] == 30
    assert out["query"] == 0.25 and out["left_out"] == 1 and out["at_once"] == 1           # the file's rows; the partly checked frame sat out
    assert out["seen"][0] == out["seen"][1] and out["scale"]["per_height"] > 0           # D266: a larger picture of the same is shown the same
    assert out["same_device"][0] > 200 and out["same_device"][1] == 0
    t = out["targets"]
    assert 0 < t["outlined"] < t["objects"] and t["empty"] == 0 and t["grid"] == [48, 48]
    assert out["matched_kept"] == [[2, 0]]                         # the object without an outline is out of the mask loss
    assert out["paused"] == {"done": False, "step": 1} and out["resumed_at"] == [1, 1]
    assert out["resumed_start"]["note"] == "loaded at the run's first start"
    for r in out["rows"]:
        assert all(r[k] > 0 for k in ("loss_ce", "loss_bbox", "loss_giou", "loss_mask_ce", "loss_mask_dice", "val_objects"))
        assert 0 <= r["val_mask_ap50"] <= 1 and r["network_attempts"] == 0
    assert out["files"] == ["best.pt", "last.pt"] and out["network_attempts"] == 0
    assert out["predicted"][0] == out["predicted"][1] and out["predicted"][2] == [6]
    assert out["cut_out"] == [[3, 2], [3, 5], [0, 0]]
    assert out["pretrained"]["tensors_fresh"] == 0 and out["pretrained"]["model"].startswith("m1-")
    assert out["by_name"][0] > 2 and out["by_name"][1] and not out["new_class"]          # D268: each class kept its scores; the new one starts fresh
    b = out["boxes"]
    assert b["takes"] == [v[1] for v in rdef.TRAINED.values()]
    assert all(b["row"][k] > 0 for k in ("loss_ce", "loss_bbox", "loss_giou", "val_objects")) and b["predicted"] == [6]
