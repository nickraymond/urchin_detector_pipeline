"""D218: Compare at /p/<name>/studio/compare, from the models' golden.json files."""

import json

from app.studio import compare
from app.train import models
from app.web import mobile
from tests.test_preview import make_project


def scored(folder, hint, kind, map50, at):
    mdir = models.create(folder, f"{hint}-256-c1", {
        "arch": {"kind": "detector", "family": "yolox", "classes": ["urchin"]},
        "train": {"trainer": "yolox", "model_type": kind, "dataset": {"version": 1, "hash": "h"}, "class_ids": [1],
                  "tile": 256, "epochs": 3, "val_every": 1, "recorded": [{"at": at}]}})
    (mdir / "golden.json").write_text(json.dumps({"map50": map50, "found": .8, "correct": .7}))
    return mdir


def test_empty_then_best_version_gain_and_both_charts(tmp_path):
    client, folder = make_project(tmp_path, 1)
    url = "/p/p/studio/compare"
    assert "No model scored yet." in client.get(url).text and "<svg class" not in client.get(url).text
    (folder / "golden_before.json").write_text(json.dumps(
        [{"type": "yolox-nano-relu6-conv", "id": "old", "date": "2026-12-01 10:00", "map50": .70, "found": .5, "correct": .5}]))
    scored(folder, "a", "yolox-nano-relu6-conv", .88, "2026-12-10T10:00:00")
    scored(folder, "b", "yolox-nano-relu6-conv", .85, "2026-12-11T10:00:00")
    scored(folder, "c", "yolox-s-conv", .93, "2026-12-11T12:00:00")
    page = compare.page(folder, "map50")
    nano, tiny, small = page["cards"]
    assert (nano["best"]["v"], nano["best"]["map50"], round(nano["gain"], 2)) == ("v2", .88, .18)
    assert tiny["best"] is None and small["gain"] is None
    html = client.get(url).text
    assert html.count('<svg class="c"') == 2 and "+0.18" in html and "Nano v3: 0.85" in html and "<table" not in html
    assert "Nano v3: 0.70" in client.get(url + "?score=correct").text
    assert "No model scored yet." in client.get(url + "?kind=segmentation").text
    assert client.get(url + "?score=nonsense").status_code == 200


def test_linked_from_models_and_open_on_the_phone(tmp_path):
    client, _ = make_project(tmp_path, 1)
    assert 'href="/p/p/studio/compare"' in client.get("/p/p/studio/models").text
    assert mobile.allowed("p/p/studio/compare")


def test_one_score_draws(tmp_path):
    got = {"Nano": [{"v": "v1", "map50": .9, "found": .9, "correct": None}], "Tiny": [], "Small": []}
    assert "Nano v1" in compare.version_chart(got, "map50", 358, 220) and compare.version_chart(got, "correct", 358, 220) == ""
