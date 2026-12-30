"""D218: the golden set scorer, on a painted still with a stand-in detector. No torch."""

import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from app.evaluate import golden
from app.jobctl import JobControl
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


@pytest.fixture
def jobs(tmp_path):
    """The real job module, its queue never started."""
    (tmp_path / "data").mkdir(exist_ok=True)
    jc = JobControl(tmp_path / "data" / "jobs", start=False, awake_cmd=["true"])
    jc.register(golden.golden_kind())
    yield jc
    jc.close()


def test_compare_names_an_unscored_model_and_score_queues_one_job(tmp_path, jobs):
    data, folder, mdir = make(tmp_path, {"urchin": []})
    cfg, rows = SimpleNamespace(data_dir=data), [{"id": mdir.name, "name": "d-001", "status": "Trained"}]
    look = lambda: studio_score.unscored(cfg, jobs, folder, rows)["unscored"]  # noqa: E731
    press = lambda: studio_score.score_golden(cfg, jobs, folder, rows, mdir.name)  # noqa: E731
    assert look() == [{"id": mdir.name, "name": "d-001", "scoring": False, "can": True, "why": ""}] and jobs.list() == []
    with ThreadPoolExecutor(8) as ex:
        assert sum(ex.map(lambda _: press(), range(8))) == 1
    assert look()[0]["scoring"] and len(jobs.list()) == 1
    for state in ("interrupted", "paused", "cancelled"):       # after a restart, a pause or a cancel: the button is back
        jobs.store.update(jobs.list()[0]["id"], state=state)
        assert not look()[0]["scoring"]
    jobs.store.update(jobs.list()[0]["id"], state="error", message="No room on the disk", stop_reason="error")
    assert look()[0]["why"] == "No room on the disk"
    assert press() and look()[0]["scoring"] and not studio_score.score_golden(cfg, jobs, folder, rows, "m9-none")
    golden.score_model(data, folder, mdir.name, Squares())
    assert look() == [] and not press()
    (tmp_path / "gold" / "truth.json").unlink()
    assert "not found" in studio_score.unscored(cfg, jobs, folder, rows)["note"]


@pytest.mark.parametrize("name,said", [("purple urchin", True), ("Urchin", True), ("ship", False)])
def test_a_model_left_out_for_its_class_name_says_so(tmp_path, jobs, name, said):
    data, folder, mdir = make(tmp_path, {"urchin": []}, classes=(name,))
    cfg, rows = SimpleNamespace(data_dir=data), [{"id": mdir.name, "name": "d-001", "status": "Trained"}]
    got = studio_score.unscored(cfg, jobs, folder, rows)["unscored"]
    assert [u["why"] for u in got] == ([f'not scored: its class is "{name}", the golden set\'s is "urchin"'] if said else [])
    assert not studio_score.score_golden(cfg, jobs, folder, rows, mdir.name)
