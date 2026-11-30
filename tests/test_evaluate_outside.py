"""D115 (Lead call, lead 6; Nick, in lead 6's chat, 2026-11-29: "Yes, you can test split Urchinbot."): a model trained
on outside data is evaluated on its source's own test split, labeled "Urchinbot test split, not your frames"
everywhere, and never among a dataset version's test figures. Synthetic outside images; the fake predictor."""

import json

import pytest

from app.evaluate import listing
from app.evaluate import run as runs
from app.evaluate import frames as eval_frames
from app.jobctl import JobError
from tests.test_evaluate import FAKE, jc, model, project, wait  # noqa: F401  (fixtures)
from tests.test_outside_data import make_outside


def outside_model(project, **over):
    train = {"data": "outside", "class_ids": [], "dataset": {"version": 1, "hash": "h",
             "outside": [{"key": "urchinbot", "licence": "CC-BY-4.0"}]}, "eval_scale": {"factor": 1.0},
             "eval_overlap": 8, **over}
    return model(project, "o", **train)


def test_an_outside_model_is_scored_on_its_sources_test_split(project, jc, tmp_path):
    out = make_outside(tmp_path / "outside")
    mdir = outside_model(project)
    with pytest.raises(JobError, match="outside_data_dir is not set"):
        runs.params(project, mdir.name, predictor=FAKE)
    with pytest.raises(JobError, match="its source's own test split only"):
        runs.params(project, mdir.name, predictor=FAKE, sensor_width=20, outside_dir=out)
    p = runs.params(project, mdir.name, predictor=FAKE, outside_dir=out)
    assert p["key"].startswith("o-urchinbot-test-") and p["version"] is None and p["class_ids"] == [0]
    assert p["frames"] == 1 and p["outside"]["label"] == "Urchinbot test split, not your frames"
    job = wait(jc, jc.submit("evaluate", p), "done", "error")
    assert job["state"] == "done", job
    ev = json.loads((runs.eval_dir(project, mdir.name, p["key"]) / "eval.json").read_text())
    assert ev["outside"]["label"] == "Urchinbot test split, not your frames" and ev["version"] is None
    m = json.loads((runs.eval_dir(project, mdir.name, p["key"]) / "metrics.json").read_text())
    assert list(m["classes"]) == ["0"] and m["frames"] == 1
    with pytest.raises(JobError, match="already evaluated"):
        runs.params(project, mdir.name, predictor=FAKE, outside_dir=out)
    e, = listing.evals(mdir, ev["weights_sha256"], 1)
    assert e["outside"] == "Urchinbot test split, not your frames" and e["own"] is False    # never a version's
    data = eval_frames.load(project, mdir.name, p["key"])
    assert [f["file"] for f in data["frames"]] == ["images/im3.JPG"] and data["names"] == {0: "urchin"}


def test_a_model_of_two_outside_sources_is_refused(project, tmp_path):
    mdir = outside_model(project, dataset={"version": 1, "hash": "h", "outside": [{"key": "urchinbot"},
                                                                                {"key": "rf100_underwater"}]})
    with pytest.raises(JobError, match="trained on 2 outside sources"):
        runs.params(project, mdir.name, predictor=FAKE, outside_dir=make_outside(tmp_path / "outside"))


def test_the_frames_page_shows_the_label_and_serves_an_image_in_a_subfolder(tmp_path):
    """Self-test find: Urchinbot's files are images/<name>, so the frame route takes a path."""
    from tests.test_preview import make_project
    client, folder = make_project(tmp_path, 1)
    out = make_outside(tmp_path / "outside")
    mdir = outside_model(folder)
    frames = runs.outside_frames(out, "urchinbot")
    key = runs.outside_key("urchinbot", frames)
    d = runs.eval_dir(folder, mdir.name, key)
    d.mkdir(parents=True)
    (d / "predictions.jsonl").write_text("".join(json.dumps({"file": f["file"], "boxes": [[0, 2, 2, 5, 6, 0.9]]}) + "\n"
                                                 for f in frames))
    label = runs.outside_label("urchinbot")
    (d / "eval.json").write_text(json.dumps({"version": None, "class_ids": [0], "threshold": 0.3, "frames": 1,
                                             "outside": {"key": "urchinbot", "split": "test", "label": label,
                                                         "dir": str(out)}}))
    html = client.get(f"/p/p/models/{mdir.name}/eval/{key}").text
    assert label in html and "scored apart from any dataset version" in html
    r = client.get(f"/p/p/models/{mdir.name}/eval/{key}/frame/images/im3.JPG")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    assert client.get(f"/p/p/models/{mdir.name}/eval/{key}/frame/images/im0.JPG").status_code == 404   # not a test image
