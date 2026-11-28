"""S9 bite 7 (D96): the evaluate job at simulated sensor widths, and recall by urchin size in pixels. Fake
predictor, synthetic frames (64 x 48 px), so the widths are made small for the tests. No torch."""

import json

import pytest

from app.evaluate import metrics
from app.evaluate import run as runs
from app.jobctl import JobError
from app.train import tiles
from tests.test_evaluate import FAKE, jc, model, project, wait  # noqa: F401  (fixtures)


def test_the_widths_a_test_set_can_show():
    w = lambda *ws: [{"width": x} for x in ws]        # noqa: E731
    assert runs.sensor_widths(w(4000, 3000)) == [1280, 1920, 2560, 3840, 4000]   # the source, when wider
    assert runs.sensor_widths(w(5312)) == [1280, 1920, 2560, 3840, 5312]
    assert runs.sensor_widths(w(2000)) == [1280, 1920]                        # never upsampled
    assert runs.sensor_widths(w(3840)) == [1280, 1920, 2560, 3840]
    assert runs.sensor_widths([]) == []
    assert runs.sensor_factor({"width": 4000}, 1920) == 0.48 and runs.sensor_factor({"width": 1000}, 1920) == 1.0


def test_a_sensor_eval_runs_beside_the_plain_one(project, jc, monkeypatch):
    monkeypatch.setattr(runs, "SENSOR_WIDTHS", (32, 48, 96))
    mdir = model(project)
    with pytest.raises(JobError, match="96 px is not one this test set can show.*32, 48"):
        runs.params(project, mdir.name, predictor=FAKE, sensor_width=96)
    plain = runs.params(project, mdir.name, predictor=FAKE)
    p = runs.params(project, mdir.name, predictor=FAKE, sensor_width=32)
    assert p["key"] == plain["key"] + "-w32" and p["sensor_width"] == 32 and "D96" in p["source"]
    assert p["eval_scale"]["factor"] is None and 0 < p["eval_overlap"] <= 16
    for q in (plain, p):
        job = wait(jc, jc.submit("evaluate", q), "done", "error")
        assert job["state"] == "done", job.get("message")
    out = runs.eval_dir(project, mdir.name, p["key"])
    ev = json.loads((out / "eval.json").read_text())
    assert ev["sensor_width"] == 32 and ev["frames_at_native"] == 0 and ev["test_set"] == p["key"]
    lines = [json.loads(l) for l in (out / "predictions.jsonl").read_text().splitlines()]
    # 64 x 48 frames at 32 px across are 32 x 24: tiled at those native pixels on the 32 px canvas
    assert {l["tiles"] for l in lines} == {len(tiles.plan(32, 24, 32, p["eval_overlap"]))}
    assert ev["tiles"] == sum(l["tiles"] for l in lines)
    for l in lines:                      # boxes come back in the source frame's pixels
        assert all(0 <= b[1] and b[1] + b[3] <= 64.01 and 0 <= b[2] and b[2] + b[4] <= 48.01 for b in l["boxes"])
    m = json.loads((out / "metrics.json").read_text())
    bins = m["by_size"]["classes"]["1"]
    assert bins and sum(b["objects"] for b in bins) == m["classes"]["1"]["recall"]["objects"]
    assert sum(b["found"] for b in bins) / sum(b["objects"] for b in bins) == pytest.approx(
        m["classes"]["1"]["recall"]["value"], abs=1e-6)
    assert "by_size" not in json.loads((runs.eval_dir(project, mdir.name, plain["key"]) / "metrics.json").read_text())
    with pytest.raises(JobError, match="already evaluated"):
        runs.params(project, mdir.name, predictor=FAKE, sensor_width=32)
    runs.params(project, mdir.name, predictor=FAKE, sensor_width=48)          # another width is its own eval


def _frame(name, sides, width=200):
    return {"file": name, "width": width, "height": width,
            "boxes": [[1, 10 * i, 10, s, s] for i, s in enumerate(sides)]}


def test_recall_by_size_bins_the_classes_own_boxes_at_the_sensors_pixels():
    frames = [_frame("a", [8, 16, 24, 32]), _frame("b", [40, 48, 56, 64])]
    found = {"a": [8, 32], "b": [48, 56, 64]}              # the true boxes a prediction lands on
    preds = {f["file"]: [[1, 10 * i, 10, s, s, 0.9] for i, s in enumerate(sides) if s in found[f["file"]]]
             for f, sides in zip(frames, ([8, 16, 24, 32], [40, 48, 56, 64]))}
    preds["b"].append([1, 150, 150, 20, 20, 0.2])          # under the threshold: not counted
    got = metrics.recall_by_size(frames, preds, [1], {"a": 0.5, "b": 0.5}, 0.3)
    bins = got["classes"]["1"]
    assert [b["objects"] for b in bins] == [2, 2, 2, 2]
    assert [b["px"] for b in bins] == [[4, 8], [12, 16], [20, 24], [28, 32]]     # shorter side x 0.5
    assert [b["found"] for b in bins] == [1, 1, 1, 2]
    assert bins[3]["value"] == 1.0 and bins[3]["interval"] == metrics.wilson(2, 2)
    one = metrics.recall_by_size(frames[:1], preds, [1], 1.0, 0.3)["classes"]["1"]
    assert len(one) == 1 and one[0]["objects"] == 4 and one[0]["px"] == [8, 32]   # under 8 objects: one bin
    assert metrics.recall_by_size(frames, preds, [3], 1.0, 0.3)["classes"]["3"] == []


def test_small_objects_use_each_frames_own_sensor_factor():
    frames = [_frame("a", [40], width=4000), _frame("b", [40], width=1000)]
    preds = {"a": [], "b": []}
    m = metrics.figures(frames, preds, [1], {"a": 0.25, "b": 1.0}, 0.3)    # 40 px -> 10 px and 40 px
    assert m["classes"]["1"]["small_recall"]["objects"] == 1
    assert metrics.figures(frames, preds, [1], 1.0, 0.3)["classes"]["1"]["small_recall"]["objects"] == 0
