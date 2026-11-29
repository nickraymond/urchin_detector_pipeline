"""S9 bite 5a: comparing models on one test set (D92, D93): the test sets, a model's eval on one (fresh before
stale), the paired rank rule with its floor, the differences between the models and the leak flag. Evals are
written by hand from synthetic boxes (no torch, no real frames)."""

import json
import shutil

import pytest

from app.datasets import versions
from app.evaluate import compare, metrics
from app.evaluate import run as runs
from tests.dataset_fixtures import dive, fake_export
from tests.test_evaluate import model

SITES = ("reef", "cove", "wall", "bay", "cape", "arch", "kelp", "sand", "rock", "pier")


def boxes(n_found: int, false: int = 0) -> list:
    """The fixture's 4 urchins per frame are at x = 4, 10, 16, 22 (5 x 5 px): find the first n_found."""
    return ([[1, 4 + 6 * j, 4, 5, 5, 0.9] for j in range(n_found)]
            + [[1, 40, 30 + 3 * j, 6, 6, 0.8] for j in range(false)])


def write_eval(folder, mdir, frames, per_frame, key=None, sha=None):
    key = key or f"v1-{runs.test_hash(frames, [1])}"
    out = runs.eval_dir(folder, mdir.name, key)
    out.mkdir(parents=True)
    preds = {f["file"]: per_frame(i) for i, f in enumerate(frames)}
    (out / "predictions.jsonl").write_text("".join(json.dumps({"file": f, "boxes": b}) + "\n"
                                                  for f, b in preds.items()))
    figs = metrics.figures(frames, preds, [1], 1.0, runs.THRESHOLD, runs.test_groups(folder, 1))
    (out / "metrics.json").write_text(json.dumps(figs))
    (out / "eval.json").write_text(json.dumps({
        "version": 1, "class_ids": [1], "threshold": 0.3, "frames": len(frames), "ended": "2026-11-29T10:00",
        "eval_scale": {"factor": 1.0},
        "weights_sha256": sha or versions.sha256_file(mdir / "checkpoints" / "best.pt")}))
    return key


@pytest.fixture
def proj(tmp_path):
    folder = tmp_path / "projects" / "p"
    folder.mkdir(parents=True)
    fake_export(folder, [f for k, s in enumerate(SITES) for f in dive(s, k + 1, 12, urchins=4)])
    assert versions.freeze(folder)["new"]
    test = runs.test_frames(folder, 1, [1])
    assert len(test) >= metrics.RANK_FRAMES and 4 * len(test) >= metrics.RANK_OBJECTS
    return folder, test


def test_test_sets_and_a_models_eval_on_one_fresh_before_stale(proj):
    folder, test = proj
    a, b = model(folder, "a"), model(folder, "b")
    model(folder, "c", data="outside")                                  # pre-training: never a candidate
    key = write_eval(folder, a, test, lambda i: boxes(4))
    write_eval(folder, b, test, lambda i: boxes(2), sha="0" * 64)        # scored other weights: stale
    sets = compare.test_sets(folder)
    assert [s["key"] for s in sets] == [key] and sorted(sets[0]["models"]) == sorted([a.name, b.name])
    assert sorted(c["id"] for c in compare.candidates(folder)) == sorted([a.name, b.name])
    rows = {c["id"]: c["row"] for c in compare.candidates(folder)}
    assert compare.eval_on(rows[b.name], key)["stale"] is True             # only a stale one: shown, marked
    fresh = write_eval(folder, b, test, lambda i: boxes(3), key=f"{key}-b12345678")
    rows = {c["id"]: c["row"] for c in compare.candidates(folder)}
    assert compare.test_set(fresh) == key and compare.eval_on(rows[b.name], key)["key"] == fresh


def test_the_paired_rule_ranks_only_a_difference_the_test_set_shows(proj):
    folder, test = proj
    a, b = model(folder, "a"), model(folder, "b", epochs=9)
    key = write_eval(folder, a, test, lambda i: boxes(4))
    write_eval(folder, b, test, lambda i: boxes(2))                      # finds half the urchins, no false box
    out = compare.compare(folder, key, [a.name, b.name])
    assert out["frames"] == len(test) and out["missing"] == []
    pairs = {p["figure"]: p for p in out["rank"]["classes"]["1"]["pairs"]}
    assert out["rank"]["classes"]["1"]["floor"]["ok"]
    assert pairs["recall"]["verdict"] == a.name and pairs["recall"]["diff"] == 0.5
    assert pairs["recall"]["interval"][0] > 0 and "excludes 0" in pairs["recall"]["why"]
    assert pairs["count_error_mean_abs"]["verdict"] == a.name                  # lower is better
    assert pairs["precision"]["verdict"] is None and "holds 0" in pairs["precision"]["why"]   # both 1.0
    assert out["models"][0]["figures"]["1"]["recall"]["value"] == 1.0
    assert out["models"][1]["figures"]["1"]["recall"]["value"] == 0.5
    # D93: what differs between the models is listed; the run's times are not a setting
    diff = {d["setting"]: d["values"] for d in out["differences"]}
    assert diff == {"train.epochs": {a.name: 3, b.name: 9}}


def test_below_the_rank_floor_nothing_is_ranked_and_the_page_says_why(proj):
    folder, test = proj
    few = test[:metrics.RANK_FRAMES - 1]
    preds = {"a": {f["file"]: boxes(4) for f in few}, "b": {f["file"]: boxes(1) for f in few}}
    out = compare.paired(few, preds, [1], {"a": 1.0, "b": 1.0}, None)
    floor = out["classes"]["1"]["floor"]
    assert not floor["ok"] and f"{len(few)} test frames" in floor["why"]
    rec = next(p for p in out["classes"]["1"]["pairs"] if p["figure"] == "recall")
    assert rec["verdict"] is None and rec["interval"][0] > 0 and "no difference this test set can show" in rec["why"]
    assert out["draws"]["unit"] == "frames" and "speak for these dives only" in out["draws"]["note"]


def test_a_class_is_compared_only_between_models_scored_on_it(proj):
    folder, test = proj
    preds = {m: {f["file"]: boxes(4) for f in test} for m in ("a", "b", "c")}
    out = compare.paired(test, preds, [1], dict.fromkeys(preds, 1.0), None, classes_of={"a": {1}, "b": {1}, "c": set()})
    assert {(p["a"], p["b"]) for p in out["classes"]["1"]["pairs"]} == {("a", "b")}


def test_a_model_that_trained_on_a_test_frame_is_flagged(proj):
    folder, test = proj
    a = model(folder, "a")
    v2 = versions.root(folder) / "v2"                                    # a version changed by hand: one test
    shutil.copytree(versions.root(folder) / "v1", v2)                    # frame of v1 is a training frame here
    manifest = json.loads((v2 / "manifest.json").read_text())
    manifest["number"] = 2
    leaked = test[0]["file"]
    for f in manifest["frames"]:
        if f["file"] == leaked:
            f["split"] = "train"
    (v2 / "manifest.json").write_text(json.dumps(manifest))
    b = model(folder, "b", dataset={"version": 2, "hash": "h2"})
    key = write_eval(folder, a, test, lambda i: boxes(4))
    out = compare.compare(folder, key, [a.name, b.name])
    leak = {m["id"]: m["leak"] for m in out["models"]}
    assert leak == {a.name: [], b.name: [leaked]}
    assert out["missing"] == [b.name] and out["rank"] is None            # b: "Evaluate on this test set"
    assert {d["setting"] for d in out["differences"]} == {"train.dataset.version", "train.dataset.hash"}


def test_refusals_say_why(proj):
    folder, test = proj
    a, b = model(folder, "a"), model(folder, "b")
    key = write_eval(folder, a, test, lambda i: boxes(4))
    with pytest.raises(compare.CompareError, match="at least two"):
        compare.compare(folder, key, [a.name])
    with pytest.raises(compare.CompareError, match="not in this project's model list"):
        compare.compare(folder, key, [a.name, "m9-nope"])
    with pytest.raises(compare.CompareError, match="has an eval on test set"):
        compare.compare(folder, "v1-000000000000", [a.name, b.name])
