"""S9 bite 5b: "Evaluate on this test set" (D93): a model scored on a test set another model was evaluated on (of
its own or another dataset version), on the set's classes it has, keyed by the set's key so Compare lines it up.
Fake predictor, synthetic exports (no torch, no real frames)."""

import json

import pytest

from app.datasets import versions
from app.evaluate import compare
from app.evaluate import frames as ef
from app.evaluate import run as runs
from app.jobctl import JobError
from app.train import models
from tests.dataset_fixtures import dive, fake_export
from tests.test_evaluate import FAKE, jc, model, project, wait  # noqa: F401 (fixtures)


def two_class_model(folder, hint, **train):
    recipe = {"arch": {"kind": "detector", "family": "fake", "classes": ["purple urchin", "sea star"]},
              "train": {"trainer": "fake", "dataset": {"version": 1, "hash": "h"}, "class_ids": [1, 3], "tile": 32,
                        "epochs": 3, "val_every": 1, **train}}
    mdir = models.create(folder, f"fake-{hint}-32-c2", recipe)
    (mdir / "checkpoints").mkdir(exist_ok=True)
    (mdir / "checkpoints" / "best.pt").write_bytes(b"weights " + hint.encode())
    return mdir


def evaluate(jc, folder, mid, **kw):
    p = runs.params(folder, mid, predictor=FAKE, **kw)
    job = wait(jc, jc.submit("evaluate", p), "done", "error")
    assert job["state"] == "done", job
    return p


def test_a_model_with_more_classes_is_scored_on_the_sets_classes_and_lines_up(project, jc):
    a, b = model(project, "a"), two_class_model(project, "b")
    key = evaluate(jc, project, a.name)["key"]
    assert runs.params(project, b.name, predictor=FAKE)["key"] != key      # its own test set holds sea stars too
    p = evaluate(jc, project, b.name, test_set=key)
    assert p["key"] == key and p["test_class_ids"] == [1] and p["scored_class_ids"] == [1]
    assert p["frames"] == len(runs.test_frames(project, 1, [1]))
    out = runs.eval_dir(project, b.name, key)
    ev = json.loads((out / "eval.json").read_text())
    assert ev["class_ids"] == [1] and ev["model_class_ids"] == [1, 3] and ev["scored_class_ids"] == [1]
    assert list(json.loads((out / "metrics.json").read_text())["classes"]) == ["1"]
    got = compare.compare(project, key, [a.name, b.name])
    assert got["missing"] == [] and set(got["rank"]["classes"]["1"]["floor"]) >= {"ok", "why"}
    assert all({c["name"] for c in r["classes"]} <= {"purple urchin"} for r in ef.rows(ef.load(project, b.name, key)))
    with pytest.raises(JobError, match="already evaluated on this test set"):
        runs.params(project, b.name, predictor=FAKE, test_set=key)


def test_a_model_of_a_newer_version_is_scored_on_the_older_versions_test_set(project, jc):
    a = model(project, "a")
    key = evaluate(jc, project, a.name)["key"]
    fake_export(project, dive("reef", 1, 8) + dive("cove", 2, 4) + dive("wall", 3, 3) + dive("bay", 4, 5))
    assert versions.freeze(project)["number"] == 2
    b = model(project, "b", dataset={"version": 2, "hash": "h2"})
    own = runs.params(project, b.name, predictor=FAKE)["key"]
    assert own.startswith("v2-")
    p = evaluate(jc, project, b.name, test_set=key)
    assert p["key"] == key and p["version"] == 1 and "test_class_ids" not in p     # same classes: a plain eval
    assert json.loads((runs.eval_dir(project, b.name, key) / "eval.json").read_text())["version"] == 1
    assert [s["key"] for s in compare.test_sets(project)] == [key]


def test_refusals_say_why(project, jc):
    a = model(project, "a")
    key = evaluate(jc, project, a.name)["key"]
    stars = models.create(project, "fake-s-32-c1", {
        "arch": {"kind": "detector", "family": "fake", "classes": ["sea star"]},
        "train": {"trainer": "fake", "dataset": {"version": 1, "hash": "h"}, "class_ids": [3], "tile": 32}})
    (stars / "checkpoints").mkdir(exist_ok=True)
    (stars / "checkpoints" / "best.pt").write_bytes(b"w")
    with pytest.raises(JobError, match="has none of test set"):
        runs.params(project, stars.name, predictor=FAKE, test_set=key)
    with pytest.raises(JobError, match="is not a test set of this app"):
        runs.params(project, a.name, predictor=FAKE, test_set="../x")
    with pytest.raises(JobError, match="No model has an eval on test set"):
        runs.params(project, a.name, predictor=FAKE, test_set="v1-0123456789ab")
    hand = json.loads((versions.root(project) / "v1" / "manifest.json").read_text())   # the split changed by hand
    gone = next(f for f in hand["frames"] if f["split"] == "test")
    gone["split"] = "train"
    (versions.root(project) / "v1" / "manifest.json").write_text(json.dumps(hand))
    with pytest.raises(JobError, match="no longer the one test set"):
        runs.params(project, a.name, predictor=FAKE, test_set=key)


def test_an_eval_on_another_models_test_set_is_never_read_as_the_models_own_score(project, jc):
    """QE PR 173: the model list's headline, its stale line and the combined view take own-set evals only."""
    import shutil

    from app.evaluate import combined, listing
    a = model(project, "a")
    on = evaluate(jc, project, a.name)["key"]
    fake_export(project, dive("reef", 1, 8) + dive("cove", 2, 4) + dive("wall", 3, 3) + dive("bay", 4, 5))
    assert versions.freeze(project)["number"] == 2
    b = model(project, "b", dataset={"version": 2, "hash": "h2"})
    own = evaluate(jc, project, b.name)["key"]
    with pytest.raises(JobError, match="its width is part of the set"):    # QE nit: never silently replaced
        runs.params(project, b.name, predictor=FAKE, test_set=on, sensor_width=640)
    evaluate(jc, project, b.name, test_set=on)                           # v1's test set: not b's own
    on_w = f"{on}-w640"                                                  # as if v1's set at a sensor width
    shutil.copytree(runs.eval_dir(project, b.name, on), runs.eval_dir(project, b.name, on_w))
    row = listing.row(project, b.name)
    assert {e["key"]: e["own"] for e in row["evals"]} == {own: True, on: False, on_w: False}
    assert [e["key"] for e in row["evals"] if e["own"] and not e["sensor_width"]] == [own]   # the headline's
    assert combined.pairs(project, [])["rows"] == []
    (b / "checkpoints" / "best.pt").write_bytes(b"weights resumed")       # every eval of b is stale now
    assert listing.row(project, b.name)["stale"] == [own]                  # another set's is re-run from Compare


def test_side_by_side_counts_only_the_classes_every_model_scored(project, jc):
    """QE PR 175 nit: a one-class model scored on a two-class set has no sea-star count, so the side by side
    compares purple urchins only and says sea stars were left out."""
    b, a = two_class_model(project, "b"), model(project, "a")
    key = evaluate(jc, project, b.name)["key"]
    assert evaluate(jc, project, a.name, test_set=key)["scored_class_ids"] == [1]
    preds = runs.eval_dir(project, b.name, key) / "predictions.jsonl"      # b sees a sea star in every frame
    lines = [json.loads(x) for x in preds.read_text().splitlines()]       # (the frames hold none)
    preds.write_text("".join(json.dumps({**x, "boxes": x["boxes"] + [[3, 40, 30, 6, 6, 0.9]]}) + "\n"
                             for x in lines))
    result = compare.compare(project, key, [b.name, a.name])
    assert compare.shared_classes(result) == ([1], [3])
    side = {r["file"]: r["models"] for r in compare.side_by_side(project, result)}
    own = {r["file"]: r for r in ef.rows(ef.load(project, b.name, key), classes={1})}
    every = {r["file"]: r for r in ef.rows(ef.load(project, b.name, key))}
    assert all(side[f][b.name]["count_error"] == own[f]["count_error"] for f in side)
    assert any(own[f]["count_error"] != every[f]["count_error"] for f in side)   # sea stars would have counted
