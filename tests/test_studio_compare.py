"""D218: Compare at /p/<name>/studio/compare, from the models' golden.json files."""

import json
import re

import pytest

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


def test_a_broken_file_is_skipped_never_an_error(tmp_path):
    client, folder = make_project(tmp_path, 1)
    good = scored(folder, "a", "yolox-tiny-conv", .9, "2026-12-10T10:00:00")
    for body in ("{", "3", "[3]", '[{"type": "yolox-tiny-conv"}]', '[{"type": "yolox-tiny-conv", "date": null, "map50": 0.8}]',
                 '[{"type": "yolox-tiny-conv", "date": "2026-12-01", "map50": NaN}]', '[{"type": ["a"], "date": "1", "map50": 0.8}]'):
        (folder / "golden_before.json").write_text(body)
        assert "Tiny v1: 0.90" in client.get("/p/p/studio/compare").text
    for body in ("{", "[]", "{}", '{"map50": null}'):
        (good / "golden.json").write_text(body)
        r = client.get("/p/p/studio/compare")
        assert r.status_code == 200 and "No model scored yet." in r.text


@pytest.mark.parametrize("w,h", [(358, 330), (1004, 380)])
@pytest.mark.parametrize("acc", [{"Tiny": .9}, {"Small": .9}, {"Nano": .9}, {"Tiny": .91, "Small": .93}, {"Tiny": .93, "Small": .91},
                                 {"Nano": .95, "Tiny": .91, "Small": .93}, {"Nano": .88, "Tiny": .92, "Small": .93},
                                 {"Nano": .92, "Tiny": .92, "Small": .92}, {"Nano": .3, "Tiny": .92, "Small": .93}])
def test_no_label_prints_over_another(acc, w, h):
    svg = compare.speed_chart([{"name": n, "best": {"map50": acc[n]} if n in acc else None} for n in ("Nano", "Tiny", "Small")], w, h)
    boxes = []
    for x, y, how, text in re.findall(r'<text[^>]*? x="([\d.]+)" y="([\d.]+)"(?: text-anchor="(\w+)")?>(.*?)</text>', svg):
        text = re.sub("<.*?>", "", text)
        wide, x, y = 6.7 * len(text), float(x), float(y)
        left = x - {"middle": wide / 2, "end": wide}.get(how, 0)
        assert left >= 0 and left + wide <= w and 0 < y <= h, text
        boxes.append((left, y - 10, left + wide, y + 1, text))
    for i, a in enumerate(boxes):
        for b in boxes[:i]:
            assert a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1], (a[4], b[4])


@pytest.mark.parametrize("bad", ['"high"', "NaN", "true", "[1]", "7"])
def test_found_or_correct_that_is_no_share_is_left_out(tmp_path, bad):
    client, folder = make_project(tmp_path, 1)
    (folder / "golden_before.json").write_text(
        '[{"type": "yolox-tiny-conv", "id": "x", "date": "2026-12-01", "map50": 0.8, "found": %s, "correct": %s}]' % (bad, bad))
    for score in ("map50", "found", "correct"):
        r = client.get(f"/p/p/studio/compare?score={score}")
        assert r.status_code == 200 and ("Tiny v1: 0.80" in r.text) == (score == "map50")


@pytest.mark.parametrize("n", [1, 2, 9, 10, 14, 40])
def test_version_names_never_touch_on_the_phone(n):
    rows = [{"map50": .9, "found": .9, "correct": .9}] * n
    svg = compare.version_chart({"Nano": rows, "Tiny": [], "Small": []}, "map50", 358, 220)
    xs = [float(x) for x in re.findall(r'x="([\d.]+)" y="[\d.]+" text-anchor="middle">v\d+<', svg)]
    assert f">v{n}<" in svg and all(b - a >= 33 for a, b in zip(xs, xs[1:]))
