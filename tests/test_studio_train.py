"""S12 bite 2 (D134): Train new (training set + Boxes / Outlines, fixed recipe) and Training progress, with fake
model types standing in for YOLOX and yoloxproto (no torch)."""

import json
from pathlib import Path

import pytest

from app.datasets import breakdown
from app.studio import models as studio_models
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

PHONE = {"x-urchin-mobile": "1", "x-urchin-base": "/a/testtoken1234"}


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
    assert 'name="tab" value="boxes" checked' in html and 'name="tab" value="outlines">' in html      # D259: tabs
    assert 'id="train-go" disabled>Train<' in html and 'name="models" value="yolox-nano-relu6-conv"' in html
    r = client.post("/p/p/studio/new", data={"version": 1, "models": ["yolox-nano-relu6-conv", "yoloxproto-nano-conv"]}, follow_redirects=False)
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
    for data, msg in (({"version": 1}, "Pick+at+least+one+size"), ({"version": 9, "models": ["yolox-nano-relu6-conv"]}, "cannot+be+read")):
        where = client.post("/p/p/studio/new", data=data, follow_redirects=False).headers["location"]
        assert msg in where, (data, where)
    assert not models.list_ids(folder)


def test_one_type_and_cancel_on_the_models_list(page, monkeypatch):
    client, folder = page
    frozen(folder)
    monkeypatch.setattr(studio_train, "EPOCHS", 500)
    where = client.post("/p/p/studio/new", data={"version": 1, "models": ["yoloxproto-nano-conv"]},
                        follow_redirects=False).headers["location"]
    assert models.list_ids(folder) == ["m1-" + models.list_ids(folder)[0].split("-", 1)[1]]
    assert "busy" not in where and ">Cancel<" in client.get(where).text and ">Pause<" in client.get(where).text
    assert "still+training" in client.post("/p/p/studio/new", data={"version": 1, "models": ["yolox-nano-relu6-conv"]},
                                           follow_redirects=False).headers["location"]
    html = client.get(where).text
    jid = html.split('action="/jobs/')[1].split("/")[0]
    client.post(f"/jobs/{jid}/cancel", data={"back": "/p/p/studio/models"})
    assert wait_for(lambda: ">Cancel<" not in client.get(where).text, 30)
    # QE on 0dd0165: Restart trains the stopped run's own classes, not the set's defaults ([1, 3] here)
    (old_id,) = models.list_ids(folder)
    rp = models.root(folder) / old_id / "recipe.json"
    rec = json.loads(rp.read_text())
    rec["train"]["class_ids"] = [1]
    rp.write_text(json.dumps(rec))
    r = client.post("/p/p/studio/restart", data={"model": old_id}, follow_redirects=False)
    assert "error" not in r.headers["location"], r.headers["location"]
    new_id = [m for m in models.list_ids(folder) if m != old_id][0]
    assert json.loads((models.root(folder) / new_id / "recipe.json").read_text())["train"]["class_ids"] == [1]
    jid = client.get(where).text.split('action="/jobs/')[1].split("/")[0]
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
    recipe = {"arch": {"family": "fakeproto", "size": "tiny", "variant": ""}, "train": {"dataset": {"version": 1}}}
    monkeypatch.setattr(studio_train.clean, "clean", lambda *a: True)        # these records have no recipe on disk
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
    assert s["classes"] == [{"id": 1, "name": "urchin", "objects": 2415, "outlines": 0}] and s["default"] == [1]


def test_step_3_lists_labelled_classes_and_trains_on_the_picked_ones(page, monkeypatch):
    """UI review 2, round 4 (Nick, 2026-12-08): step 3 lists only the classes with labels in the set's train split,
    and the run trains on the ones ticked."""
    client, folder = page
    frozen(folder)
    html = client.get("/p/p/studio/new").text
    # the fixture's sea stars (2 boxes in train) are on no frame where sea star is fully checked (D66): not offered
    assert 'name="classes" value="1" checked' in html and 'value="3"' not in html and "sea star" not in html
    assert "kelp" not in html                                           # an area class, not trainable here
    where = client.post("/p/p/studio/new", data={"version": 1, "models": ["yolox-nano-relu6-conv"], "classes_shown": "1"},
                        follow_redirects=False).headers["location"]
    assert "Pick+at+least+one+class" in where and not models.list_ids(folder)
    where = client.post("/p/p/studio/new", data={"version": 1, "models": ["yolox-nano-relu6-conv"], "classes_shown": "1",
                                                  "classes": ["1"]}, follow_redirects=False).headers["location"]
    assert where == "/p/p/studio/models", where
    (mid,) = models.list_ids(folder)
    assert json.loads((models.root(folder) / mid / "recipe.json").read_text())["train"]["class_ids"] == [1]


def test_the_start_is_the_best_own_model_of_the_type_then_urchinbot_then_scratch(monkeypatch):
    """Nick, 2026-12-08: no start question; the best valid weights of the type, his best earlier model first."""
    arch = {"family": "yolox", "size": "nano", "variant": "conv"}
    recs = {"m1-a": {"arch": arch, "outside": []}, "m2-b": {"arch": arch, "outside": []},
            "m3-seg": {"arch": {**arch, "family": "yoloxproto"}, "outside": []},
            "urchinbot_pretrain/m4-u": {"arch": arch, "outside": [{"key": "urchinbot"}]}}
    monkeypatch.setattr(studio_train.train_pages, "start_records", lambda folder: recs)
    monkeypatch.setitem(train_job.MODEL_TYPES, "t", {"starts": ("scratch", "pretrained")})
    r = {"arch": arch, "train": {"dataset": {"version": 1}}}
    seen = set()
    monkeypatch.setattr(studio_train.clean, "clean", lambda folder, version, mid: version == 1 and mid not in seen)
    assert studio_train._start("f", r, "t", {"m1-a": 0.8, "m2-b": 0.6, "m3-seg": 0.9}) == "m1-a"
    assert studio_train._start("f", r, "t", {"m1-a": None}) == "urchinbot_pretrain/m4-u"
    # D229: a model that has seen what the set scores with is passed over, for the next best and then for Urchinbot
    seen.add("m1-a")
    assert studio_train._start("f", r, "t", {"m1-a": 0.8, "m2-b": 0.6}) == "m2-b"
    seen.add("m2-b")
    assert studio_train._start("f", r, "t", {"m1-a": 0.8, "m2-b": 0.6}) == "urchinbot_pretrain/m4-u"
    seen.add("urchinbot_pretrain/m4-u")
    assert studio_train._start("f", r, "t", {"m1-a": 0.8, "m2-b": 0.6}) == ""
    recs.pop("urchinbot_pretrain/m4-u")
    assert studio_train._start("f", r, "t", {}) == ""


def test_a_size_without_an_urchinbot_model_starts_from_its_coco_file(tmp_path, monkeypatch):
    """D211 (Nick, 2026-12-29: "start them off on pretrained weights if we can"): COCO only when its file is there."""
    folder = tmp_path / "projects" / "p"
    folder.mkdir(parents=True)
    r = {"arch": {"family": "yolox", "size": "s", "variant": "conv"}, "train": {"dataset": {"version": 1}}}
    monkeypatch.setattr(studio_train.train_pages, "start_records", lambda f: {})
    assert studio_train._start(folder, r, "yolox-s-conv") == ""
    files = tmp_path / "weights" / "published"
    files.mkdir(parents=True)
    (files / "yolox_tiny.pth").write_bytes(b"x")
    assert studio_train._start(folder, r, "yolox-s-conv") == ""                    # another size's file does not count
    (files / "yolox_s.pth").write_bytes(b"x")
    assert studio_train._start(folder, r, "yolox-s-conv") == "yolox-s-coco"
    seen = []
    monkeypatch.setattr(studio_train.train_pages, "plan", lambda f, v, form, mt, kind, start, out: seen.append(
        (kind, start, form["start_published"])))
    for start in ("", "yolox-s-coco", "m1-a"):
        studio_train._planned(folder, 1, [1], "yolox-s-conv", start, None)
    assert [k for k, _, _ in seen] == ["scratch", "published", "pretrained"] and seen[1][2] == "yolox-s-coco"
    monkeypatch.setitem(studio_train.train_job.MODEL_TYPES, "old", {"starts": ("scratch", "pretrained")})
    assert studio_train._start(folder, r, "old") == ""


def test_restart_keeps_the_stopped_runs_size(page, monkeypatch):
    """Restart on a stopped Tiny made a Nano before D211's sizes were on the page."""
    client, folder = page
    monkeypatch.setattr(train_job, "MODEL_TYPES", {**train_job.MODEL_TYPES, "yolox-tiny-conv": {**BOXES, "name": "Fake tiny"}})
    monkeypatch.setattr(studio_train, "EPOCHS", 500)            # still running when it is cancelled
    frozen(folder)
    client.post("/p/p/studio/new", data={"version": 1, "models": ["yolox-tiny-conv"]})
    (old,) = models.list_ids(folder)
    jid = client.get("/p/p/studio/models").text.split('action="/jobs/')[1].split("/")[0]
    client.post(f"/jobs/{jid}/cancel", data={"back": "/p/p/studio/models"})
    assert wait_for(lambda: ">Cancel<" not in client.get("/p/p/studio/models").text, 60)
    r = client.post("/p/p/studio/restart", data={"model": old}, follow_redirects=False)
    assert "error" not in r.headers["location"], r.headers["location"]
    new = [m for m in models.list_ids(folder) if m != old][0]
    assert json.loads((models.root(folder) / new / "recipe.json").read_text())["train"]["model_type"] == "yolox-tiny-conv"
    jid = client.get("/p/p/studio/models").text.split('action="/jobs/')[1].split("/")[0]
    client.post(f"/jobs/{jid}/cancel", data={"back": "/p/p/studio/models"})
    assert wait_for(lambda: ">Cancel<" not in client.get("/p/p/studio/models").text, 60)


def test_restart_keeps_a_type_train_new_does_not_offer(page, monkeypatch):
    """QC on PR 347: a stopped RF-DETR Nano restarted as a YOLOX Nano. Its own type and epochs are kept."""
    _, folder = page
    monkeypatch.setitem(studio_train.train_job.MODEL_TYPES, "rfdetr-nano", {**BOXES, "name": "Fake RF-DETR", "starts": ("scratch",),
                                                                             "inputs": [256, 384]})
    frozen(folder)
    rec = {"train": {"model_type": "rfdetr-nano", "dataset": {"version": 1}, "class_ids": [1], "epochs": 7, "tile": 384,
                     "augment": "none", "seed": 3, "val_every": 2}}
    ((_, recipe),) = studio_train.again(folder, rec)
    assert {k: recipe["train"][k] for k in rec["train"] if k != "dataset"} == \
        {k: v for k, v in rec["train"].items() if k != "dataset"}                 # its own input size and settings
    assert recipe["train"]["start"]["kind"] == "scratch"
    with pytest.raises(ValueError, match="gone-type cannot be trained here"):
        studio_train.again(folder, {"train": {**rec["train"], "model_type": "gone-type"}})


def test_urchinbot_runs_and_their_restart_reach_the_trainer_with_the_folder(page, monkeypatch, tmp_path):
    """QC on PR 348: the plan was right but the job had no outside_dir, so the run died in seconds, from Train new
    as from Restart. Runs both on the fake trainer and reads their jobs."""
    from app.datasets import versions
    from tests.dataset_fixtures import dive, fake_export
    from tests.test_outside_data import make_outside
    client, folder = page
    monkeypatch.setattr(train_job, "MODEL_TYPES", {"yolox-nano-relu6-conv": {**BOXES, "outside": True,
                        "defaults": {**BOXES["defaults"], "epochs": 500}}})      # still running when it is cancelled
    root = make_outside(tmp_path / "outside")
    fake_export(folder, dive("reef", 1, 6) + dive("cove", 2, 2) + dive("wall", 3, 1))
    versions.freeze(folder, outside_keys=["urchinbot"], outside_dir=root)
    cfg = next(tmp_path.glob("*.toml"))
    cfg.write_text(cfg.read_text() + f'\noutside_data_dir = "{root}"\n')

    def job_folder(mid):                          # the fake trainer runs without the folder: read the submitted job
        found = [json.loads(p.read_text()) for p in (folder.parents[1] / "jobs").glob("*.json")]
        (job,) = [j for j in found if Path(j.get("model_dir", "")).name == mid]
        return job.get("outside_dir")

    def idle():
        return wait_for(lambda: ">Cancel<" not in client.get("/p/p/studio/models").text, 60)

    r = client.post("/p/p/studio/new", data={"version": f"outside:{folder.name}:1", "models": ["yolox-nano-relu6-conv"]}, follow_redirects=False)
    assert "error" not in r.headers["location"], r.headers["location"]
    (old,) = models.list_ids(folder)
    assert wait_for(lambda: models.read_metrics(models.root(folder) / old), 60)
    assert job_folder(old) == str(root)
    jid = client.get("/p/p/studio/models").text.split('action="/jobs/')[1].split("/")[0]
    client.post(f"/jobs/{jid}/cancel", data={"back": "/p/p/studio/models"})
    assert idle()
    rp = models.root(folder) / old / "recipe.json"
    rec = json.loads(rp.read_text())
    rec["train"]["epochs"] = 2                                       # the stopped run's own epochs, not the default 500
    rp.write_text(json.dumps(rec))
    r = client.post("/p/p/studio/restart", data={"model": old}, follow_redirects=False)
    assert "error" not in r.headers["location"], r.headers["location"]
    (new,) = [m for m in models.list_ids(folder) if m != old]
    assert wait_for(lambda: len(models.read_metrics(models.root(folder) / new)) == 2, 60) and idle()
    assert job_folder(new) == str(root)


def test_restart_of_an_urchinbot_run_learns_from_urchinbot_again(monkeypatch):
    """QC on PR 347: it was planned on the project's own classes and refused. A COCO start is kept."""
    seen, began = [], []
    monkeypatch.setitem(studio_train.train_job.MODEL_TYPES, "yolox-tiny-conv", BOXES)
    monkeypatch.setattr(studio_train.train_pages, "plan", lambda f, v, form, mt, kind, start, out: seen.append(
        (v, form["data"], mt, kind, form["start_published"], form["epochs"])) or began.append(start))
    rec = {"train": {"model_type": "yolox-tiny-conv", "data": "outside", "dataset": {"version": 2}, "class_ids": [], "epochs": 9}}
    studio_train.again("f", rec)
    studio_train.again("f", {"train": {**rec["train"], "start": {"kind": "published", "name": "yolox-tiny-coco"}}})
    assert seen == [(2, "outside", "yolox-tiny-conv", "scratch", "", "9"),
                    (2, "outside", "yolox-tiny-conv", "published", "yolox-tiny-coco", "9")]
    # QC on PR 348: a start of another project keeps its project, or a model here with the same ID could be taken
    for start in ({"kind": "pretrained", "model": "m1-a", "project": "other"}, {"kind": "pretrained", "model": "m1-a"}):
        studio_train.again("f", {"train": {**rec["train"], "start": start}})
    assert began[2:] == ["other/m1-a", "m1-a"]


def test_urchinbot_is_a_training_set_for_object_detection_only(tmp_path, monkeypatch):
    here, there = tmp_path / "p", tmp_path / "urchinbot_pretrain"
    for f in (here, there):
        f.mkdir()
        (f / "project.json").write_text("{}")
    held = {"number": 2, "classes": [], "counts": {},
            "outside": [{"key": "urchinbot", "name": "Urchinbot (U. Auckland)",
                         "counts": {"train": {"images": 7913, "boxes": 35548}}}]}
    monkeypatch.setattr(studio_train.versions, "list_versions", lambda f: [held] if f.name == "urchinbot_pretrain" else [])
    (u,) = studio_train.sets(here)
    assert u["value"] == "outside:urchinbot_pretrain:2" and u["label"] == "Urchinbot · 7,913 images"
    assert u["classes"] == [{"id": 0, "name": "urchin", "objects": 35548, "outlines": 0}] and u["folder"] == there
    with pytest.raises(ValueError, match="Instance segmentation cannot learn from Urchinbot"):
        studio_train.plan_set(here, u["value"], ["yolox-nano-relu6-conv", "yoloxproto-nano-conv"])
    with pytest.raises(ValueError, match="not in any training set"):
        studio_train.plan_set(here, "outside:elsewhere:1", ["yolox-nano-relu6-conv"])
    with pytest.raises(ValueError, match="Pick a training set"):
        studio_train.plan_set(here, "", ["yolox-nano-relu6-conv"])
    seen = {}
    monkeypatch.setattr(studio_train.train_pages, "plan",
                        lambda folder, version, form, mtype, kind, start, cfg: seen.update(
                            folder=folder, version=version, data=form["data"], kind=kind) or ("k", {}))
    where, planned = studio_train.plan_set(here, u["value"], ["yolox-nano-relu6-conv"])
    assert where == there and planned == [("k", {})]
    assert seen == {"folder": there, "version": 2, "data": "outside", "kind": "scratch"}


def test_step_3_counts_outlines_for_instance_segmentation(monkeypatch):
    """QE on 0dd0165: a segmenter learns from outlines, so step 3 counts them beside the boxes."""
    m = {"number": 1, "classes": [{"id": 1, "name": "urchin", "kind": "object"}]}
    monkeypatch.setattr(studio_train.loaders, "detector_samples", lambda *a, **k: {"samples": [
        {"boxes": [[1, 0, 0, 1, 1]] * 3, "polygons": [[[0, 0, 1, 0, 1, 1]], [], [[0, 0, 1, 1, 0, 1]]]}]})
    assert studio_train.trainable("f", m) == [{"id": 1, "name": "urchin", "objects": 3, "outlines": 2}]


def test_the_page_syncs_step_3_on_load(page):
    client, folder = page
    frozen(folder)
    html = client.get("/p/p/studio/new").text
    assert "show(); sum();" in html
    assert 'data-boxes="22" data-outlines="22"' in html


def test_train_new_ticks_every_class_with_labels_whatever_its_name(tmp_path):
    """D145 ee (walk-through 2026-12-08): a set without urchin types ticks every class that has labels to learn
    from: a class of Nick's own ("boat") is ticked too. With urchin types the Reef Check defaults stand."""
    from app.datasets import versions
    from tests.dataset_fixtures import dive, fake_export
    fake_export(tmp_path, dive("reef", 1, 8, stars=2) + dive("cove", 2, 3) + dive("wall", 3, 2))
    versions.freeze(tmp_path)
    mf = versions.root(tmp_path) / "v1" / "manifest.json"
    m = json.loads(mf.read_text())
    for c in m["classes"]:
        if c["id"] == 3:
            c["name"] = "boat"
        elif c["kind"] == "object" and "urchin" in c["name"]:
            c["name"] = "urchin"
    mf.write_text(json.dumps(m))
    (s,) = [x for x in studio_train.sets(tmp_path) if not x["outside"]]
    assert {c["name"] for c in s["classes"]} >= {"boat"}
    assert s["default"] == [c["id"] for c in s["classes"]] and 3 in s["default"]
    from app.studio.train import default_classes
    full = {"classes": [{"id": 1, "name": "purple urchin", "kind": "object"}, {"id": 3, "name": "sea star", "kind": "object"},
                        {"id": 21, "name": "fish", "kind": "object"}]}
    assert default_classes(full, [{"id": 1}, {"id": 3}, {"id": 21}]) == [1, 3, 21]  # Nick 4:52 PM: every class


def test_a_model_shows_what_its_dataset_holds(page):
    """D257 (Nick, 2026-12-31: "capture the training split so we document the data set and its breakdown")."""
    client, folder = page
    frozen(folder)
    client.post("/p/p/studio/new", data={"version": 1, "models": ["yolox-nano-relu6-conv", "yoloxproto-nano-conv"]})
    assert wait_for(lambda: ">Cancel<" not in client.get("/p/p/studio/models").text, 60)
    want = breakdown.of(folder, 1)
    for head in ({}, PHONE):                        # D261: once above the models, not once per model
        html = client.get("/p/p/studio/models", headers=head).text
        assert html.count('class="fold held"') == 1 and html.index('class="fold held" data-k="set-Dataset 001" open') < html.index('id="models"')
        part = html.split('class="fold held"')[1].split("</table>")[0]
        for s in ("train", "valid", "test"):
            assert f"<td>{want['splits'][s]['stills']}</td>" in part and f"<td>{want['classes'][0][s]['masks']}</td>" in part
    row = {"version": 1, "outside": False, "classes": ["purple urchin"], "breakdown": None, "dataset": "Dataset 001", "dataset_name": ""}
    sets = lambda *rows: studio_models.datasets(folder, [{**row, **x} for x in rows])
    (one,) = sets({}, {"classes": ["no such class"]})
    assert [c["name"] for c in one["classes"]] == ["purple urchin"] and one["count"] == "masks"
    assert sets({"outside": True}) == sets({"version": None}) == sets({"version": 9}) == []
    kept = {**want, "splits": {k: {**v, "stills": 7} for k, v in want["splits"].items()}}       # a run's own record, newest set first
    assert [d["stills"] for d in sets({}, {"version": 9, "breakdown": kept})] == [21, one["stills"]]


def _all_types(monkeypatch):
    """Every model type the page offers, as fakes: the real list of the page, without torch."""
    fakes = {t: {**(BOXES if c == "boxes" else OUTLINES), "name": f"Fake {t}"} for t, c in studio_train.OFFERED.items()}
    fakes["yolox-nano-relu6-conv"] = {**BOXES, "outside": True}
    monkeypatch.setattr(train_job, "MODEL_TYPES", fakes)


def test_the_page_offers_the_types_the_trainer_has():
    """The page's own list against the real model types: nothing it shows is unknown to the trainer."""
    assert [t for t in studio_train.OFFERED if t not in train_job.MODEL_TYPES] == []
    assert len([t for t in studio_train.OFFERED if t.startswith("rfdetr-")]) == 10


def test_a_tab_per_type_and_a_row_per_architecture(page, monkeypatch):
    """D259 (Nick, 2027-01-01): each tab lists its architectures, a column per size; the sizes that are not Apache 2.0 are not there."""
    client, folder = page
    _all_types(monkeypatch)
    frozen(folder)
    for head in ({}, PHONE):
        html = client.get("/p/p/studio/new", headers=head).text
        boxes, outlines = html.split('class="arch-pick"')[1:3]
        outlines = outlines.split("Dataset</div>" if head else "</table>")[0]
        for part, prefix, n in ((boxes, "rfdetr-det", 4), (outlines, "rfdetr-seg", 6)):
            assert part.count('<th scope="row">') == 2 and part.count("Larger models, good for labeling") == 1
            assert part.count(f'value="{prefix}-') == n and part.count(">XL<") == part.count(">2XL<") == (n == 6)
        assert 'data-tab="outlines" hidden' in html and " checked" not in boxes + outlines
        assert html.count('value="boxes"') == html.count('value="outlines"') == 1


def test_ticks_of_both_tabs_train_in_the_pages_order(page, monkeypatch):
    client, folder = page
    _all_types(monkeypatch)
    frozen(folder)
    for models_, msg in (([], "Pick+at+least+one+size"), (["rfdetr-det-xlarge"], "Not+a+model+this+page+trains")):
        where = client.post("/p/p/studio/new", data={"version": 1, "models": models_}, follow_redirects=False).headers["location"]
        assert msg in where and models.list_ids(folder) == []
    ticked = ["rfdetr-seg-large", "yolox-s-conv", "rfdetr-det-medium", "yoloxproto-tiny-conv"]
    r = client.post("/p/p/studio/new", data={"version": 1, "models": ticked}, follow_redirects=False)
    assert r.headers["location"] == "/p/p/studio/models"
    made = [json.loads((models.root(folder) / m / "recipe.json").read_text())["train"]["model_type"] for m in models.list_ids(folder)]
    assert made == ["yolox-s-conv", "rfdetr-det-medium", "yoloxproto-tiny-conv", "rfdetr-seg-large"]
    assert wait_for(lambda: ">Cancel<" not in client.get("/p/p/studio/models").text, 60)


def test_missing_published_weights_are_downloaded_by_a_job_before_the_runs(tmp_path):
    """D259: the first run of a size fetches its weights; a file that is there, and one got by hand, is not fetched."""
    from types import SimpleNamespace
    sent = []
    jc = SimpleNamespace(submit=lambda kind, params: sent.append((kind, params)) or 7)
    cfg = SimpleNamespace(data_dir=tmp_path, tools_dir=tmp_path / "tools")
    run = lambda name: {"train": {"start": {"kind": "published", "name": name}}}
    runs = [run("rfdetr-det-nano-coco"), run("rfdetr-seg-large-coco"), run("rfdetr-det-nano-coco"), run("yolox-s-coco"),
            {"train": {"start": {"kind": "scratch"}}}]
    there = train_job.starting.folder(tmp_path)
    there.mkdir(parents=True)
    (there / train_job.starting.PUBLISHED["rfdetr-seg-large-coco"]["file"]).write_bytes(b"x")
    assert train_job.submit_weights(jc, cfg, runs) == 7
    ((kind, params),) = sent
    assert kind == "tools_setup" and params["weights"] == ["rfdetr-det-nano-coco"] and params["data_dir"] == str(tmp_path)
    assert train_job.submit_weights(jc, cfg, runs[1:2] + runs[3:]) is None and len(sent) == 1


def test_only_the_time_is_under_train_and_only_when_it_is_known(page, monkeypatch):
    """Nick, 2027-01-01: "Keep the time estimate for how long everything will take to train, keep that below the button. Nothing else"."""
    client, folder = page
    _all_types(monkeypatch)
    monkeypatch.setattr(studio_train, "estimate_one", lambda f, t: 3600 if t == "yolox-tiny-conv" else 0)
    frozen(folder)
    for head, est in (({}, 'id="train-est"></span></div>'), (PHONE, 'id="est"></span></div>')):
        html = client.get("/p/p/studio/new", headers=head).text
        assert 'aria-label="YOLOX Tiny" data-secs="3600"' in html and 'aria-label="RF-DETR Large" data-secs="0"' in html
        assert "disabled>Train</button>" in html and est in html and "on this computer" not in html and "scratch" not in html
