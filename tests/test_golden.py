"""D218: the golden set scorer, on a painted still with a stand-in detector. No torch."""

import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from app.evaluate import golden
from app.jobctl import JobControl
from app.studio import models as studio_models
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


@pytest.mark.parametrize("kw", [{"classes": ("ship",)}, {"classes": ("urchin", "star")}, {"trainer": "rfdetr-seg"}])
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


@pytest.fixture
def jobs(tmp_path):
    """The real job module, its queue never started."""
    (tmp_path / "data").mkdir(exist_ok=True)
    jc = JobControl(tmp_path / "data" / "jobs", start=False, awake_cmd=["true"])
    jc.register(golden.golden_kind())
    yield jc
    jc.close()


def test_compare_offers_an_unscored_model_and_score_queues_one_job(tmp_path, jobs):
    data, folder, mdir = make(tmp_path, {"urchin": []})
    cfg, rows = SimpleNamespace(data_dir=data, tools_dir=data), studio_models.rows(folder)
    look = lambda: studio_score.compare_page(cfg, jobs, folder, rows, "detector", "")  # noqa: E731
    one = lambda: look()["groups"][0]["runs"][0]  # noqa: E731
    press = lambda: studio_score.score_all(cfg, jobs, folder, rows, "detector", "golden")[0]  # noqa: E731
    assert look()["can"] == [mdir.name] and one()["status"] == "Not scored" and jobs.list() == []
    with ThreadPoolExecutor(8) as ex:
        assert sum(ex.map(lambda _: press(), range(8))) == 1
    assert one()["status"] == "Scoring" and look()["active"] and len(jobs.list()) == 1
    jobs.store.update(jobs.list()[0]["id"], state="paused")     # a paused job is resumed, never doubled
    assert one()["status"] == "Scoring paused" and not press()
    jobs.store.update(jobs.list()[0]["id"], state="cancelled")
    assert one()["status"] == "Not scored"
    jobs.store.update(jobs.list()[0]["id"], state="error", message="No room on the disk", stop_reason="error")
    assert (one()["status"], one()["why"]) == ("Scoring failed", "No room on the disk")
    assert press() and one()["status"] == "Scoring"
    golden.score_model(data, folder, mdir.name, Squares())
    assert one()["done"] and not press()
    (tmp_path / "gold" / "truth.json").unlink()
    assert "not found" in look()["note"] and one()["done"]      # its score stays


@pytest.mark.parametrize("name,said", [("purple urchin", 'Its class is "purple urchin"'), ("Urchin", 'Its class is "Urchin"'), ("ship", 'find "urchin" only')])
def test_a_model_left_out_for_its_class_name_says_so(tmp_path, jobs, name, said):
    data, folder, mdir = make(tmp_path, {"urchin": []}, classes=(name,))
    (folder / "golden_before.json").write_text('[{"type": "yolox-s-conv", "id": "x", "date": "2026-12-01", "map50": 0.8}]')
    cfg, rows = SimpleNamespace(data_dir=data, tools_dir=data), studio_models.rows(folder)
    got = studio_score.compare_page(cfg, jobs, folder, rows, "detector", "golden")
    run = next(r for g in got["groups"] for r in g["runs"] if r["id"])
    assert run["status"] == "Not scored here" and said in run["why"] and got["can"] == []


def test_a_segmenter_is_scored_by_its_boxes(tmp_path):
    class WithMasks(Squares):
        def predict(self, tiles):
            return [(d, [None] * len(d)) for d in super().predict(tiles)]
    data, folder, mdir = make(tmp_path, {"urchin": [[300, 300, 360, 360]]}, trainer="yoloxproto")
    assert golden.score_model(data, folder, mdir.name, WithMasks())["map50"] == pytest.approx(1)
