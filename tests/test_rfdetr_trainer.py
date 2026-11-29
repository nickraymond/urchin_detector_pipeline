"""S9 bite 6a: RF-DETR Nano as a laptop reference (D94): the model type, the tool-environment python of its train
job, and one real epoch through the train job in RF-DETR's tool environment on synthetic frames (skipped where
that environment is not set up). Small on purpose: 128 px canvases, the fixture's 15 frames, 1 epoch."""

import json

import pytest

from app import modeldefs
from app.datasets import versions
from app.jobctl import JobControl
from app.modeldefs import rfdetr as rdef
from app.train import job as train_job
from app.train import models
from tests.dataset_fixtures import dive, fake_export
from tests.test_evaluate import wait

TOOL_PYTHON = modeldefs.tools_dir() / train_job.TOOL_ENVS["rfdetr"] / "bin" / "python"


def test_rfdetr_nano_is_offered_from_scratch_with_its_whys():
    t = train_job.MODEL_TYPES["rfdetr-nano"]
    assert t["trainer"] == "rfdetr" and t["starts"] == ("scratch",) and t["licence"] == "Apache-2.0"
    assert set(t["why"]) >= {"type", "input", "epochs", "val_every", "augment"} and "no camera" in t["why"]["type"]
    manifest = {"number": 1, "hash": "h", "classes": [{"id": 1, "name": "purple urchin"}]}
    key, recipe = train_job.build_recipe("rfdetr-nano", {}, manifest, [1], {"kind": "scratch"})
    assert key == "rfdetr-nano-256-c1" and recipe["arch"]["family"] == "rfdetr"
    assert recipe["train"]["trainer"] == "rfdetr" and recipe["arch"]["licence"] == "Apache-2.0"
    with pytest.raises(ValueError, match="only start from scratch"):
        train_job.build_recipe("rfdetr-nano", {}, manifest, [1], {"kind": "pretrained", "model": "m1"})


def test_its_worker_runs_on_the_tool_environment_and_a_missing_one_is_refused(tmp_path):
    assert train_job.tool_python("yolox", tmp_path) is None             # the app's own python
    with pytest.raises(ValueError, match="rfdetr-tflite-venv, which is not set up.*Set up the tools"):
        train_job.tool_python("rfdetr", tmp_path)
    env = tmp_path / "rfdetr-tflite-venv" / "bin"
    env.mkdir(parents=True)
    (env / "python").write_text("")
    job = train_job.prepare({"trainer": "rfdetr", "tools_dir": str(tmp_path), "model_dir": "m"})
    assert job["python"] == str(env / "python") and job["trainer"] == "app.train.rfdetr:Trainer"
    assert "python" not in train_job.prepare({"trainer": "yolox", "tools_dir": str(tmp_path)})


@pytest.mark.skipif(not TOOL_PYTHON.is_file(), reason="RF-DETR's tool environment is not set up")
def test_one_epoch_through_the_train_job_in_the_tool_environment(tmp_path):
    folder = tmp_path / "projects" / "p"
    folder.mkdir(parents=True)
    fake_export(folder, dive("reef", 1, 8) + dive("cove", 2, 4) + dive("wall", 3, 3))
    assert versions.freeze(folder)["new"]
    recipe = {"arch": rdef.arch(128, ["purple urchin"]),
              "train": {"trainer": "rfdetr", "data": "project", "dataset": {"version": 1, "hash": "h"},
                        "class_ids": [1], "tile": 128, "epochs": 1, "augment": "none", "seed": 0, "val_every": 1,
                        "start": {"kind": "scratch"}}}
    mdir = models.create(folder, modeldefs.arch_key(recipe["arch"]), recipe)
    jc = JobControl(tmp_path / "jobs")
    jc.register(train_job.train_kind())
    try:
        jid = jc.submit("train", {"model_dir": str(mdir), "trainer": "rfdetr", "tools_dir": str(modeldefs.tools_dir())})
        job = wait(jc, jid, "done", "error", timeout=600)
        assert job["state"] == "done", (job, (tmp_path / "jobs" / f"{jid}.log").read_text()[-3000:])
    finally:
        jc.close()
    rows = models.read_metrics(mdir)
    assert len(rows) == 1 and {"loss", "loss_ce", "loss_bbox", "loss_giou", "val_recall", "val_precision"} <= set(rows[0])
    assert rows[0]["loss"] > 0 and rows[0]["lr"] == 1e-4
    assert (mdir / "checkpoints" / "best.pt").is_file() and (mdir / "val_frames" / "val_0.png").is_file()
    rec = json.loads((mdir / "recipe.json").read_text())["train"]["recorded"][-1]
    assert rec["device"] == "cpu" and rec["libraries"]["rfdetr"] == rdef.PINNED.split("==")[1]
    assert "eval_scale" in rec and rec["frames_left_out_partly_checked"] == 0 and rec["network_attempts"] == 0


@pytest.mark.skipif(not TOOL_PYTHON.is_file(), reason="RF-DETR's tool environment is not set up")
def test_two_epochs_with_boxes_learn_and_a_pause_mid_epoch_resumes_where_it_stopped():
    """The job test's synthetic frames have 5 px urchins, too small for a box to land in a 128 px crop; this runs
    the trainer itself in the tool environment on 50 px boxes (tests/rfdetr_in_env.py)."""
    import subprocess
    from pathlib import Path
    repo = Path(__file__).resolve().parents[1]
    got = subprocess.run([str(TOOL_PYTHON), "-m", "tests.rfdetr_in_env"], cwd=repo, capture_output=True, text=True,
                         timeout=900, env={"PATH": "/usr/bin:/bin", "HF_HUB_OFFLINE": "0", "PYTHONPATH": str(repo)})
    assert got.returncode == 0, got.stderr[-3000:]
    out = json.loads(got.stdout.strip().splitlines()[-1])
    assert out["load"] == [0, 0] and out["steps"] == 2 and out["describe"]["device"] == "cpu"
    assert out["boxes_in_batch"] > 0
    assert out["paused"] == {"done": False, "step": 1} and out["resumed_at"] == [1, 1]
    for r in out["rows"]:
        assert r["loss_bbox"] > 0 and r["loss_giou"] > 0 and r["loss_ce"] > 0 and r["val_objects"] > 0
        assert 0 <= r["val_recall"] <= 1 and 0 <= r["val_precision"] <= 1
    assert out["files"] == ["best.pt", "last.pt"]
    # QE PR 181: real frames go through rfdetr only with the network refused, and nothing was attempted
    assert out["network_attempts"] == 0 and all(r["network_attempts"] == 0 for r in out["rows"])
    assert out["offline"] == ["1", "1"] and "network refused" in out["probe"]


def test_compare_names_frames_rfdetr_left_out_as_a_training_data_difference(tmp_path):
    """D94a (Lead call, lead 6): RF-DETR leaves out frames with only some classes checked; YOLOX trains on their
    boxes. The Compare page's differences say so."""
    from app.evaluate import compare
    folder = tmp_path / "p"
    ids = []
    for hint, rec in (("y", {"train_frames_boxes_only": 3}), ("r", {"train_frames_boxes_only": 0,
                                                                   "frames_left_out_partly_checked": 3})):
        mdir = models.create(folder, f"fake-{hint}-32-c1", {"arch": {"kind": "detector", "family": "fake", "classes": ["u"]},
                                                           "train": {"class_ids": [1], "recorded": [rec]}})
        ids.append(mdir.name)
    diff = {d["setting"]: d["values"] for d in compare.differences(folder, ids)}
    assert diff["training frames with only some classes checked"] == {
        ids[0]: "trained on their boxes (3)", ids[1]: "left out (3)"}
