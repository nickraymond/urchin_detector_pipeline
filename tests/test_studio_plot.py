"""The Models page's accuracy and speed plot (D262)."""

import json
import re

import pytest

from app.studio import models as studio_models
from app.studio import plot
from tests.test_preview import make_project
from tests.test_studio_models import model

PHONE = {"x-urchin-mobile": "1", "x-urchin-base": "/a/testtoken1234"}


def scored(folder, hint, ap, seconds, kind="detector", family="yolox", size="nano", key="v2-aaaaaaaaaaaa", device="mps"):
    """A trained model with an evaluation of today's weights: its box mAP50 and one time per still."""
    from app.datasets import versions
    mdir = model(folder, hint, kind=kind, family=family, size=size)
    at = mdir / "eval" / key
    at.mkdir(parents=True)
    fig = {"ap50": {"value": ap}, "precision": {"value": ap}, "recall": {"value": ap}}
    (at / "metrics.json").write_text(json.dumps({"frames": len(seconds), "classes": {"1": fig}}))
    (at / "predictions.jsonl").write_text("".join(json.dumps({"file": f"{i}.jpg", "boxes": [], "seconds": s}) + "\n" for i, s in enumerate(seconds)))
    (at / "eval.json").write_text(json.dumps({"model": mdir.name, "version": 2, "test_set": key, "class_ids": [1], "device": device,
                                              "weights_sha256": versions.sha256_file(mdir / "checkpoints" / "best.pt")}))
    return mdir


def points(folder):
    return {(p["arch"], p["size"], p["kind"]): p for p in plot.points(folder, studio_models.rows(folder))}


def test_the_newest_of_each_size_on_the_newest_test_set(tmp_path):
    _, folder = make_project(tmp_path, 1)
    scored(folder, "old", .5, [.1], key="v2-bbbbbbbbbbbb")                 # another test set: not comparable
    scored(folder, "a", .6, [.1, .1])
    scored(folder, "b", .7, [9.0, .2, .2])                                  # the same size again; its slow first still doesn't count
    scored(folder, "cpu", .9, [5], size="s", device="cpu")                  # timed on another device
    scored(folder, "c", .8, [.4], kind="instance", family="yoloxproto")
    model(folder, "d")                                                      # not scored yet
    got = points(folder)
    assert set(got) == {("YOLOX", "Nano", "detector"), ("YOLOX", "Nano", "instance")}
    assert got["YOLOX", "Nano", "detector"]["map50"] == .7 and got["YOLOX", "Nano", "detector"]["s"] == .2


def test_scored_again_with_new_weights_is_the_same_test_set(tmp_path):
    _, folder = make_project(tmp_path, 1)
    scored(folder, "a", .6, [.1])
    scored(folder, "b", .7, [.3], size="s", key="v2-aaaaaaaaaaaa-b01234567")
    assert len(points(folder)) == 2


@pytest.mark.parametrize("vals", [[(1.0, .2)], [(0.0, .001)], [(.8, .2), (.8, .2)], [(.2, .02), (.95, 30)]])
def test_the_chart_stays_inside_its_box(vals):
    ps = [{"code": f"d-{i}", "arch": "YOLOX", "size": f"S{i}", "kind": "detector", "map50": v, "s": s} for i, (v, s) in enumerate(vals)]
    svg = plot.chart(ps, 358, 300)
    assert "nan" not in svg and svg.count("<circle") == len(vals)
    for cx, cy in re.findall(r'<circle cx="([\d.-]+)" cy="([\d.-]+)"', svg):
        assert 42 <= float(cx) <= 292 and 30 <= float(cy) <= 254
    ticks = svg.split("MAP50, BOXES")[0]
    assert ticks.count('text-anchor="middle"') >= 1                          # the time axis always has a number


def test_on_the_page_once_something_is_scored(tmp_path):
    client, folder = make_project(tmp_path, 1)
    model(folder, "a")
    for head in ({}, PHONE):
        assert "Accuracy and speed" not in client.get("/p/p/studio/models", headers=head).text
    scored(folder, "b", .7, [.2], size="s")
    for head in ({}, PHONE):
        html = client.get("/p/p/studio/models", headers=head).text
        assert "Accuracy and speed" in html and "YOLOX detection" in html and "RF-DETR" not in html.split('id="model-plot"')[1].split("</svg></div>")[0]


def test_labels_never_cover_each_other_and_line_ends_come_first():
    crowd = [(100 + 6 * i, 100 - 2 * i, f"S{i}", i == 9) for i in range(10)]
    got = plot._labels(crowd, 358)
    assert got[0][1] == "S9" and len(got) < 10
    assert len(plot._labels([(60, 50, "Nano", False), (200, 40, "Small", True)], 358)) == 2


def test_a_label_never_covers_a_number_of_the_time_axis():
    """QC on PR 390: a point on the bottom line put its size over the 0.1."""
    assert plot._labels([(90, 254, "Nano", False)], 358)[0][0] == (101, 268)
    assert plot._labels([(90, 254, "Nano", False)], 358, [(110, 272)]) == [((81, 247), "Nano", "end")]
