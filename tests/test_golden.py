"""D218: the golden set scorer, on a painted still with a stand-in detector. No torch."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from app.evaluate import golden
from app.studio import score as studio_score
from app.train import models


class Squares:
    """Finds the white square in each tile (its box, score 0.9)."""
    batch, calls = 4, 0

    def predict(self, tiles):
        Squares.calls += 1
        out = []
        for t in tiles:
            ys, xs = np.nonzero(t[:, :, 0] > 200)
            out.append(np.array([[(xs.min() + xs.max() + 1) / 2, (ys.min() + ys.max() + 1) / 2, np.ptp(xs) + 1,
                                  np.ptp(ys) + 1, .9, 0]]) if len(xs) else np.zeros((0, 6)))
        return out


def make(tmp_path, truth, classes=("urchin",), trainer="yolox"):
    g = tmp_path / "gold"
    (g / "frames").mkdir(parents=True)
    im = np.zeros((1080, 1920, 3), np.uint8)
    im[300:360, 300:360] = 255
    Image.fromarray(im).save(g / "frames" / "a.png")
    (g / "truth.json").write_text(json.dumps({"a.png": truth}))
    data = tmp_path / "data"
    folder = data / "projects" / "p"
    mdir = models.create(folder, "yolox-nano-256-c1", {
        "arch": {"kind": "detector", "family": "yolox", "classes": list(classes)},
        "train": {"trainer": trainer, "model_type": "yolox-nano-relu6-conv", "class_ids": [1], "tile": 256}})
    (mdir / "checkpoints").mkdir(exist_ok=True)
    (mdir / "checkpoints" / "best.pt").write_bytes(b"one")
    (data / "golden.json").write_text(json.dumps({"name": "G", "folder": str(g), "class": "urchin"}))
    return data, folder, mdir


def test_a_found_urchin_scores_and_the_same_weights_are_not_scored_twice(tmp_path):
    data, folder, mdir = make(tmp_path, {"urchin": [[300, 300, 360, 360], [900, 900, 960, 960]]})
    got = golden.score_model(data, folder, mdir.name, Squares())
    assert (got["found"], got["correct"], got["urchins"], got["stills"]) == (.5, 1.0, 2, 1)
    assert got["map50"] == pytest.approx(.5, abs=.01) and golden.result(mdir) == got
    n = Squares.calls
    golden.score_model(data, folder, mdir.name, Squares())
    assert Squares.calls == n
    (mdir / "checkpoints" / "best.pt").write_bytes(b"two")
    golden.score_model(data, folder, mdir.name, Squares())
    assert Squares.calls > n


def test_a_box_on_a_left_out_area_counts_neither_way(tmp_path):
    data, folder, mdir = make(tmp_path, {"urchin": [[900, 900, 960, 960]], "ignore": [[280, 280, 380, 380]]})
    got = golden.score_model(data, folder, mdir.name, Squares())
    assert got["found"] == 0 and got["correct"] is None


@pytest.mark.parametrize("kw", [{"classes": ("ship",)}, {"classes": ("urchin", "star")}, {"trainer": "yoloxproto"}])
def test_other_models_are_not_scored(tmp_path, kw):
    data, folder, mdir = make(tmp_path, {"urchin": []}, **kw)
    assert golden.score_model(data, folder, mdir.name, Squares()) is None and golden.result(mdir) is None


def test_no_golden_set_no_score(tmp_path):
    data, folder, mdir = make(tmp_path, {"urchin": []})
    (data / "golden.json").unlink()
    assert golden.score_model(data, folder, mdir.name, Squares()) is None


def test_a_set_that_is_not_there_says_so_and_the_score_can_come_later(tmp_path):
    data, folder, mdir = make(tmp_path, {"urchin": [[300, 300, 360, 360]]})
    gold = tmp_path / "gold"
    gold.rename(tmp_path / "away")
    with pytest.raises(golden.GoldenError, match="not found"):
        golden.score_model(data, folder, mdir.name, Squares())
    (tmp_path / "away").rename(gold)
    assert golden.due(mdir, golden.settings(data))
    golden.score_model(data, folder, mdir.name, Squares())
    assert not golden.due(mdir, golden.settings(data))
    (gold / "frames" / "a.png").unlink()
    with pytest.raises(golden.GoldenError, match="lacks 1 of its 1"):
        golden.settings(data)
    (data / "golden.json").write_text("{")
    with pytest.raises(golden.GoldenError, match="could not be read"):
        golden.settings(data)


class Jobs:
    """The job module as Compare uses it: newest first."""

    def __init__(self, *jobs):
        self.jobs = list(jobs)

    def list(self):
        return self.jobs

    def submit(self, kind, params, project):
        self.jobs.insert(0, {"kind": kind, "params": params, "project": project, "state": "queued"})


def test_compare_queues_the_missing_score_once_and_a_failed_one_only_when_asked(tmp_path):
    data, folder, mdir = make(tmp_path, {"urchin": []})
    cfg, jc = SimpleNamespace(data_dir=data), Jobs()
    rows = [{"id": mdir.name, "name": "d-001", "status": "Trained"}]
    ask = lambda **kw: studio_score.queue_golden(cfg, jc, folder, rows, **kw)  # noqa: E731
    assert ask() == {"note": "Scoring d-001", "again": False} and [j["kind"] for j in jc.jobs] == ["golden"]
    assert ask()["note"] == "Scoring d-001" and len(jc.jobs) == 1
    jc.jobs[0].update(state="error", error="no room")
    assert ask() == {"note": "d-001 was not scored: no room", "again": True} and len(jc.jobs) == 1
    ask(again=True)
    assert len(jc.jobs) == 2
    jc.jobs[0]["state"] = "done"
    golden.score_model(data, folder, mdir.name, Squares())
    assert ask() == {"note": "", "again": False} and len(jc.jobs) == 2
    (tmp_path / "gold" / "truth.json").unlink()
    assert "not found" in ask()["note"]
