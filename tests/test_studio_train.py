"""S12 bite 2 (D134): Train new (training set + Boxes / Outlines, fixed recipe) and Training progress, with fake
model types standing in for YOLOX and yoloxproto (no torch)."""

import json

import pytest

from app.studio import train as studio_train
from app.train import job as train_job
from app.train import models
from tests.test_clips import wait_for
from tests.test_dataset_loaders import frozen
from tests.test_preview import make_project
from tests.test_train_page import FAKE_TYPE

BOXES = {**FAKE_TYPE, "name": "Fake boxes", "inputs": [256], "defaults": {**FAKE_TYPE["defaults"], "input": 256}}
OUTLINES = {**BOXES, "name": "Fake outlines", "kind": "instance", "family": "fakeproto", "start_families": ("fake", "fakeproto"),
            "starts": ("scratch", "pretrained")}


@pytest.fixture
def page(tmp_path, monkeypatch):
    monkeypatch.setitem(train_job.TRAINERS, "fake", "tests.fake_trainer:FakeTrainer")
    monkeypatch.setattr(train_job, "MODEL_TYPES", {"yolox-nano-relu6-conv": BOXES, "yoloxproto-nano-conv": OUTLINES})
    monkeypatch.setattr(studio_train, "EPOCHS", 2)
    client, folder = make_project(tmp_path, 1)
    return client, folder


def test_train_new_asks_two_questions_and_trains_both_one_after_the_other(page):
    client, folder = page
    assert "No training set yet." in client.get("/p/p/studio/new").text
    frozen(folder)
    html = client.get("/p/p/studio/new").text
    assert "Dataset 001 · " in html and " frames" in html and "From scratch" not in html     # round 4: no facts block
    assert html.index("1 · Model type") < html.index("2 · Training set") < html.index("3 · Classes")
    assert 'value="boxes" checked' in html and 'value="outlines" checked' in html and "Train 2 models" in html
    r = client.post("/p/p/studio/new", data={"version": 1, "types": ["boxes", "outlines"]}, follow_redirects=False)
    where = r.headers["location"]
    assert where == "/p/p/studio/models"           # UI review 1: training shows on the Models list
    ids = models.list_ids(folder)
    assert len(ids) == 2
    recs = [json.loads((models.root(folder) / m / "recipe.json").read_text()) for m in ids]
    assert [r["train"]["model_type"] for r in recs] == ["yolox-nano-relu6-conv", "yoloxproto-nano-conv"]
    assert all(r["train"]["epochs"] == 2 and r["train"]["class_ids"] == [1, 3] for r in recs)
    assert all(r["train"]["start"]["kind"] == "scratch" for r in recs)     # no outside-data model to start from
    html = client.get(where).text
    assert "d-001" in html and "s-001" in html and "<progress" in html and ">Cancel<" in html
    assert wait_for(lambda: all(len(models.read_metrics(models.root(folder) / m)) == 2 for m in ids), 60)
    assert wait_for(lambda: ">Cancel<" not in client.get(where).text, 30)
    assert client.get("/p/p/studio/training", follow_redirects=False).headers["location"] == "/p/p/studio/models"
    for m in ids:                       # the fake trainer writes no weights; a real one writes best.pt
        (models.root(folder) / m / "checkpoints" / "best.pt").write_bytes(b"w")
    models_html = client.get("/p/p/studio/models").text
    assert 'href="/p/p/studio/new"' in models_html and models_html.count(">Deploy</a>") == 1   # the rail only (round 4)
    assert models_html.count(">Trained<") == 2


def test_train_new_refuses_with_a_reason_and_makes_no_model(page):
    client, folder = page
    frozen(folder)
    for data, msg in (({"version": 1}, "Pick+object+detection"), ({"version": 9, "types": ["boxes"]}, "cannot+be+read")):
        where = client.post("/p/p/studio/new", data=data, follow_redirects=False).headers["location"]
        assert msg in where, (data, where)
    assert not models.list_ids(folder)


def test_one_type_and_cancel_on_the_models_list(page, monkeypatch):
    client, folder = page
    frozen(folder)
    monkeypatch.setattr(studio_train, "EPOCHS", 500)
    where = client.post("/p/p/studio/new", data={"version": 1, "types": ["outlines"]},
                        follow_redirects=False).headers["location"]
    assert models.list_ids(folder) == ["m1-" + models.list_ids(folder)[0].split("-", 1)[1]]
    assert "busy" not in where and ">Cancel<" in client.get(where).text and ">Pause<" in client.get(where).text
    assert "still+training" in client.post("/p/p/studio/new", data={"version": 1, "types": ["boxes"]},
                                           follow_redirects=False).headers["location"]
    html = client.get(where).text
    jid = html.split('action="/jobs/')[1].split("/")[0]
    client.post(f"/jobs/{jid}/cancel", data={"back": "/p/p/studio/models"})
    assert wait_for(lambda: ">Cancel<" not in client.get(where).text, 30)


def test_start_is_the_newest_fitting_outside_data_model(page, monkeypatch):
    _, folder = page
    frozen(folder)
    recs = {"m1-a": {"outside": [{"key": "k"}], "arch": {"family": "fake", "size": "tiny", "variant": ""}},
            "m2-b": {"outside": [], "arch": {"family": "fake", "size": "tiny", "variant": ""}},
            "m12-c": {"outside": [{"key": "k"}], "arch": {"family": "fake", "size": "tiny", "variant": ""}},
            "m13-d": {"outside": [{"key": "k"}], "arch": {"family": "other", "size": "tiny", "variant": ""}}}
    monkeypatch.setattr(studio_train.train_pages, "start_records", lambda f: recs)
    recipe = {"arch": {"family": "fakeproto", "size": "tiny", "variant": ""}}
    assert studio_train._start(folder, recipe, "yoloxproto-nano-conv") == "m12-c"
    assert studio_train._start(folder, {"arch": {"family": "fake", "size": "tiny", "variant": ""}},
                               "yolox-nano-relu6-conv") == ""            # BOXES has no pretrained start here


def test_a_set_with_a_plain_urchin_class_counts_its_urchins(tmp_path, monkeypatch):
    from app.studio import train
    m = {"number": 1, "classes": [{"id": 0, "name": "unknown", "kind": "area"}, {"id": 1, "name": "urchin", "kind": "object"}],
         "counts": {"frames": {"train": 95, "valid": 28, "test": 13},
                    "classes": [{"id": 1, "name": "urchin", "objects": {"train": 2415, "valid": 357, "test": 238}}]}}
    monkeypatch.setattr(train.versions, "list_versions", lambda folder: [m])
    monkeypatch.setattr(train.loaders, "detector_samples",
                        lambda *a, **k: {"samples": [{"boxes": [[1, 0, 0, 1, 1]] * 2415}]})
    (s,) = train.sets(tmp_path)
    assert s["label"] == "Dataset 001 · 136 frames"
    assert s["classes"] == [{"id": 1, "name": "urchin", "objects": 2415}] and s["default"] == [1]


def test_step_3_lists_labelled_classes_and_trains_on_the_picked_ones(page, monkeypatch):
    """UI review 2, round 4 (Nick, 2026-12-08): step 3 lists only the classes with labels in the set's train split,
    and the run trains on the ones ticked."""
    client, folder = page
    frozen(folder)
    html = client.get("/p/p/studio/new").text
    # the fixture's sea stars (2 boxes in train) are on no frame where sea star is fully checked (D66): not offered
    assert 'name="classes" value="1" checked' in html and 'value="3"' not in html and "sea star" not in html
    assert "kelp" not in html                                           # an area class, not trainable here
    where = client.post("/p/p/studio/new", data={"version": 1, "types": ["boxes"], "classes_shown": "1"},
                        follow_redirects=False).headers["location"]
    assert "Pick+at+least+one+class" in where and not models.list_ids(folder)
    where = client.post("/p/p/studio/new", data={"version": 1, "types": ["boxes"], "classes_shown": "1",
                                                  "classes": ["1"]}, follow_redirects=False).headers["location"]
    assert where == "/p/p/studio/models", where
    (mid,) = models.list_ids(folder)
    assert json.loads((models.root(folder) / mid / "recipe.json").read_text())["train"]["class_ids"] == [1]
