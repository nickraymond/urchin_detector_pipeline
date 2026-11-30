"""S9 bite 6b: an RF-DETR Nano model is evaluated like any other (D91 figures, the Compare page), in RF-DETR's tool
environment: the evaluate job's python, a missing environment refused, and one real evaluation of a model trained
1 epoch on synthetic frames (skipped where that environment is not set up)."""

import json

import pytest

from app import modeldefs
from app.datasets import versions
from app.evaluate import run as runs
from app.jobctl import JobControl
from app.modeldefs import rfdetr as rdef
from app.train import job as train_job
from app.train import models
from tests.dataset_fixtures import dive, fake_export
from tests.test_evaluate import FAKE, wait
from tests.test_rfdetr_trainer import TOOL_PYTHON


def test_the_evaluate_job_runs_an_rfdetr_model_on_its_tool_environment(tmp_path):
    p = {"trainer": "rfdetr", "predictor": runs.PREDICTORS["rfdetr"], "tools_dir": str(tmp_path)}
    with pytest.raises(ValueError, match="rfdetr-tflite-venv, which is not set up"):
        runs.prepare(p)
    env = tmp_path / "rfdetr-tflite-venv" / "bin"
    env.mkdir(parents=True)
    (env / "python").write_text("")
    assert runs.prepare(p)["python"] == str(env / "python")
    assert "python" not in runs.prepare({**p, "trainer": "yolox", "predictor": runs.PREDICTORS["yolox"]})
    assert "python" not in runs.prepare({**p, "predictor": FAKE})        # a test's fake predictor: the app's own


@pytest.mark.skipif(not TOOL_PYTHON.is_file(), reason="RF-DETR's tool environment is not set up")
def test_a_trained_rfdetr_model_is_evaluated_through_the_job(tmp_path):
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
    jc.register(runs.evaluate_kind())
    tools = str(modeldefs.tools_dir())
    try:
        jid = jc.submit("train", {"model_dir": str(mdir), "trainer": "rfdetr", "tools_dir": tools})
        assert wait(jc, jid, "done", "error", timeout=600)["state"] == "done"
        p = runs.params(folder, mdir.name)
        assert p["predictor"] == "app.evaluate.rfdetr:Predictor" and p["trainer"] == "rfdetr"
        jid = jc.submit("evaluate", {**p, "tools_dir": tools})
        job = wait(jc, jid, "done", "error", timeout=600)
        assert job["state"] == "done", (tmp_path / "jobs" / f"{jid}.log").read_text()[-3000:]
    finally:
        jc.close()
    out = runs.eval_dir(folder, mdir.name, p["key"])
    ev = json.loads((out / "eval.json").read_text())
    assert ev["device"] == "cpu" and ev["frames"] == p["frames"] and ev["network_attempts"] == 0
    assert len((out / "predictions.jsonl").read_text().splitlines()) == p["frames"]
    figs = json.loads((out / "metrics.json").read_text())["classes"]["1"]
    assert {"recall", "precision", "ap50", "within_20"} <= set(figs)
