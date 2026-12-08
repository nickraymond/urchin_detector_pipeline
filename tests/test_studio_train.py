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
    assert "Version 1 · " in html and " frames · " in html and "urchins" in html
    assert 'value="boxes" checked' in html and 'value="outlines" checked' in html and "Train 2 models" in html
    r = client.post("/p/p/studio/new", data={"version": 1, "types": ["boxes", "outlines"]}, follow_redirects=False)
    where = r.headers["location"]
    assert where.startswith("/p/p/studio/training?ids=m1-") and "%2Cm2-" in where
    ids = models.list_ids(folder)
    assert len(ids) == 2
    recs = [json.loads((models.root(folder) / m / "recipe.json").read_text()) for m in ids]
    assert [r["train"]["model_type"] for r in recs] == ["yolox-nano-relu6-conv", "yoloxproto-nano-conv"]
    assert all(r["train"]["epochs"] == 2 and r["train"]["class_ids"] == [1, 3] for r in recs)
    assert all(r["train"]["start"]["kind"] == "scratch" for r in recs)     # no outside-data model to start from
    html = client.get(where).text
    assert "Boxes 1" in html and "Outlines 1" in html and "epoch " in html and " of 2" in html
    assert wait_for(lambda: all(len(models.read_metrics(models.root(folder) / m)) == 2 for m in ids), 60)
    assert wait_for(lambda: client.get(where).text.count(">Done<") == 2, 30)
    assert "Stop" not in client.get(where).text
    for m in ids:                       # the fake trainer writes no weights; a real one writes best.pt
        (models.root(folder) / m / "checkpoints" / "best.pt").write_bytes(b"w")
    models_html = client.get("/p/p/studio/models").text
    assert 'href="/p/p/studio/new"' in models_html and models_html.count(">Deploy</a>") == 2 + 1   # + the rail


def test_train_new_refuses_with_a_reason_and_makes_no_model(page):
    client, folder = page
    frozen(folder)
    for data, msg in (({"version": 1}, "Pick+Boxes"), ({"version": 9, "types": ["boxes"]}, "cannot+be+read")):
        where = client.post("/p/p/studio/new", data=data, follow_redirects=False).headers["location"]
        assert msg in where, (data, where)
    assert not models.list_ids(folder)


def test_one_type_and_stop(page, monkeypatch):
    client, folder = page
    frozen(folder)
    monkeypatch.setattr(studio_train, "EPOCHS", 500)
    where = client.post("/p/p/studio/new", data={"version": 1, "types": ["outlines"]},
                        follow_redirects=False).headers["location"]
    assert models.list_ids(folder) == ["m1-" + models.list_ids(folder)[0].split("-", 1)[1]]
    assert "busy" not in where and "Stop" in client.get(where).text
    assert "still+training" in client.post("/p/p/studio/new", data={"version": 1, "types": ["boxes"]},
                                           follow_redirects=False).headers["location"]
    assert "Outlines 1" in client.get("/p/p/studio/training").text      # no list: what is training now
    client.post("/p/p/studio/training/stop", data={"ids": models.list_ids(folder)[0]})
    assert wait_for(lambda: "Stopped" in client.get(where).text, 30)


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
    assert train.sets(tmp_path)[0]["label"] == "Version 1 · 136 frames · 3,010 urchins"
