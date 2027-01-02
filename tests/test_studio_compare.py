"""Compare at /p/<name>/studio/compare (D218, D269): the models' runs on one test set at a time."""

import json
import os
import re
import time

import pytest

from app import config
from app.datasets import versions
from app.evaluate import listing
from app.evaluate import run as runs
from app.studio import compare
from app.studio import models as studio_models
from app.studio import score
from app.train import models
from app.web import mobile
from tests.dataset_fixtures import dive, fake_export
from tests.test_preview import make_project

URL = "/p/p/studio/compare"
PHONE = {"x-urchin-mobile": "1", "x-urchin-base": "/a/testtoken1234"}


def scored(folder, hint, kind, map50, at):
    """A detector with a golden score."""
    mdir = models.create(folder, f"{hint}-256-c1", {
        "arch": {"kind": "detector", "family": "yolox", "size": {"yolox-s-conv": "s", "yolox-tiny-conv": "tiny"}.get(kind, "nano"), "classes": ["urchin"]},
        "train": {"trainer": "yolox", "model_type": kind, "dataset": {"version": 1, "hash": "h"}, "class_ids": [1],
                  "tile": 256, "epochs": 3, "val_every": 1, "recorded": [{"at": at}]}})
    best(mdir)
    (mdir / "golden.json").write_text(json.dumps({"map50": map50, "found": .8, "correct": .7}))
    return mdir


def best(mdir):
    (mdir / "checkpoints").mkdir(exist_ok=True)
    (mdir / "checkpoints" / "best.pt").write_bytes(mdir.name.encode())


def look(folder, kind="detector", key="", score="map50", jobs=None, gold=None):
    return compare.page(folder, studio_models.rows(folder, None, True), kind, key, score, gold, jobs or {})


def groups(got):
    return {g["name"]: g for g in got["groups"]}


# ---- the golden set ----

def test_empty_then_the_runs_their_gains_and_both_charts(tmp_path):
    client, folder = make_project(tmp_path, 1)
    assert "No model scored yet." in client.get(URL).text and '<svg class="c"' not in client.get(URL).text
    (folder / "golden_before.json").write_text(json.dumps(
        [{"type": "yolox-nano-relu6-conv", "id": "reefcheck_r1 m2-yolox-nano", "date": "2026-12-01 10:00", "map50": .70, "found": .5, "correct": .5}]))
    scored(folder, "a", "yolox-nano-relu6-conv", .88, "2026-12-10T10:00:00")
    b = scored(folder, "b", "yolox-nano-relu6-conv", .85, "2026-12-11T10:00:00")
    scored(folder, "c", "yolox-s-conv", .93, "2026-12-11T12:00:00")
    got = look(folder)
    nano = groups(got)["YOLOX Nano"]
    assert [(r["code"], r["map50"], r["gain"]) for r in nano["runs"]] == [("–", .70, None), ("d-001", .88, .18), ("d-002", .85, -.03)]
    assert nano["best"]["code"] == "d-001" and nano["runs"][0]["name"] == "reefcheck_r1"
    assert [(c["name"], c["s"], c["where"]) for c in got["cards"]] == [("YOLOX Nano", .61, "N6, full frame"), ("YOLOX Small", 2.0, "N6, full frame")]
    html = client.get(URL).text
    assert html.count('<svg class="c"') == 2 and "+0.18" in html and "-0.03" in html and "d-002 YOLOX Nano, 2026-12-11: 0.85" in html
    assert "d-002 YOLOX Nano, 2026-12-11: 0.70" in client.get(URL + "?score=correct").text
    assert "No model scored yet." in client.get(URL + "?kind=segmentation").text
    assert client.get(URL + "?score=nonsense&test=nonsense").status_code == 200
    listing.set_archived(b, True)                  # an archived run keeps its place, by name
    assert [r["status"] for r in groups(look(folder))["YOLOX Nano"]["runs"]] == ["Trained", "Trained", "Archived"]
    (b / "golden.json").unlink()                   # and without a score it is not there
    assert len(groups(look(folder))["YOLOX Nano"]["runs"]) == 2
    phone = client.get(URL, headers=PHONE).text
    assert "YOLOX Nano" in phone and "N6, while recording" in phone and 'name="test"' in phone


def test_two_versions_of_the_golden_set_never_share_a_line(tmp_path):
    """QC on PR 398: also while the set can't be read, when only the records say which version each score is of."""
    _, folder = make_project(tmp_path, 1)
    for n, (hint, truth, v) in enumerate((("a", "old", .90), ("b", "old", .92), ("c", "new", .70))):
        mdir = scored(folder, hint, "yolox-nano-relu6-conv", v, f"2026-12-1{n}T10:00:00")
        (mdir / "golden.json").write_text(json.dumps({"map50": v, "found": .8, "correct": .7, "truth_sha256": truth}))
        os.utime(mdir / "golden.json", (1000 + n, 1000 + n))
    rs = groups(look(folder))["YOLOX Nano"]["runs"]
    assert [(r["map50"], r["gain"], r["status"]) for r in rs] == [(None, None, "Not scored"), (None, None, "Not scored"), (.70, None, "Trained")]
    os.utime(next((folder / "models").glob("*-b-*")) / "golden.json", (2000, 2000))         # the newest score says which version
    assert [(r["map50"], r["gain"]) for r in groups(look(folder))["YOLOX Nano"]["runs"]] == [(.90, None), (.92, .02), (None, None)]


def test_linked_from_models_and_open_on_the_phone(tmp_path):
    client, _ = make_project(tmp_path, 1)
    assert 'href="/p/p/studio/compare"' in client.get("/p/p/studio/models").text
    assert mobile.allowed("p/p/studio/compare") and mobile.allowed("p/p/studio/compare/score")


def test_a_broken_file_is_skipped_never_an_error(tmp_path):
    client, folder = make_project(tmp_path, 1)
    good = scored(folder, "a", "yolox-tiny-conv", .9, "2026-12-10T10:00:00")
    for body in ("{", "3", "[3]", '[{"type": "yolox-tiny-conv"}]', '[{"type": "yolox-tiny-conv", "date": null, "map50": 0.8}]',
                 '[{"type": "yolox-tiny-conv", "date": "2026-12-01", "map50": NaN}]', '[{"type": ["a"], "date": "1", "map50": 0.8}]'):
        (folder / "golden_before.json").write_text(body)
        assert "YOLOX Tiny, 2026-12-10: 0.90" in client.get(URL).text
    (folder / "golden_before.json").unlink()
    for body in ("{", "[]", "{}", '{"map50": null}'):
        (good / "golden.json").write_text(body)
        r = client.get(URL)
        assert r.status_code == 200 and "No model scored yet." in r.text


@pytest.mark.parametrize("bad", ['"high"', "NaN", "true", "[1]", "7"])
def test_found_or_correct_that_is_no_share_is_left_out(tmp_path, bad):
    client, folder = make_project(tmp_path, 1)
    (folder / "golden_before.json").write_text(
        '[{"type": "yolox-tiny-conv", "id": "x", "date": "2026-12-01", "map50": 0.8, "found": %s, "correct": %s}]' % (bad, bad))
    for score in ("map50", "found", "correct"):
        r = client.get(f"{URL}?score={score}")
        assert r.status_code == 200 and ("x YOLOX Tiny, 2026-12-01: 0.80" in r.text) == (score == "map50")


# ---- a dataset's Test ----

@pytest.fixture
def two(tmp_path, monkeypatch):
    """Two datasets, the second with more dives, each with a nano segmenter scored on its own Test by the real job."""
    client, folder = make_project(tmp_path, 1)
    monkeypatch.setitem(runs.PREDICTORS, "yoloxproto", "tests.fake_predictor:FakeSegmenter")
    monkeypatch.setitem(runs.PREDICTORS, "yolox", "tests.fake_predictor:FakePredictor")
    first = dive("reef", 1, 8) + dive("cove", 2, 4) + dive("wall", 3, 3)
    fake_export(folder, first)
    one = versions.freeze(folder)
    fake_export(folder, first + dive("bay", 4, 6) + dive("cape", 5, 6) + dive("arch", 6, 9))
    return client, folder, one, versions.freeze(folder)


def run(folder, hint, frozen, at, kind="instance", ids=(1,), **train):
    family = "yoloxproto" if kind == "instance" else "yolox"
    mdir = models.create(folder, f"{hint}-32-c1", {
        "arch": {"kind": kind, "family": family, "size": "nano", "classes": [f"c{i}" for i in ids]},
        "train": {"trainer": family, "model_type": f"{family}-nano-conv", "dataset": {"version": frozen["number"], "hash": frozen["manifest"]["hash"]},
                  "class_ids": list(ids), "tile": 32, "epochs": 3, "val_every": 1, "recorded": [{"at": at}], "start": {"kind": "scratch"}, **train}})
    best(mdir)
    return mdir


def score_own(client, folder):
    """The Models page queues each model's own evaluation, one at a time."""
    until(lambda: client.get("/p/p/studio/models") and all(r["scores"] for r in studio_models.rows(folder)))


def until(ok, s=60):
    end = time.monotonic() + s
    while not ok():
        assert time.monotonic() < end
        time.sleep(.2)


def test_runs_on_other_tests_are_kept_apart_and_scored_with_one_press(two):
    client, folder, one, second = two
    a, b = run(folder, "a", one, "2026-12-18T10:00:00"), run(folder, "b", second, "2026-12-22T10:00:00")
    score_own(client, folder)
    before = studio_models.rows(folder)
    got = look(folder, "instance")
    assert [s["name"].split(" ·")[0] for s in got["sets"]] == ["Dataset 002 Test", "Dataset 001 Test"]
    new, old = groups(got)["YOLOX Nano"]["runs"][::-1]
    assert (new["id"], new["status"], new["gain"]) == (b.name, "Trained", None) and new["map50"] is not None
    assert (old["id"], old["status"], old["map50"]) == (a.name, "Not scored", None) and got["can"] == [a.name] and got["cost"] > 0
    page = client.get(URL + "?kind=segmentation").text
    assert "Score 1 run<" in page and "MASK MAP50" in page and page.count("<polyline") == 0
    bad = {(a.name, got["at"]["key"]): {"state": "error", "message": "No room on the disk"}}
    assert look(folder, "instance", jobs=bad)["failed"] == ["s-001 not scored: No room on the disk"] and look(folder, "instance", jobs=bad)["can"]
    form = {"kind": "segmentation", "test": got["at"]["key"]}
    assert "Score 1 run<" in client.get(URL + "?kind=segmentation", headers=PHONE).text
    r = client.post(URL + "/score", data=form, follow_redirects=False)
    assert r.status_code == 303 and "kind=segmentation" in r.headers["location"] and got["at"]["key"] in r.headers["location"]
    client.post(URL + "/score", data=form)         # a second press queues nothing
    until(lambda: not (now := look(folder, "instance"))["can"] and now["groups"][0]["runs"][0]["map50"] is not None)
    assert len(list((folder / "models" / a.name / "eval").iterdir())) == 2
    page = client.get(URL + "?kind=segmentation").text
    assert page.count("<polyline") == 1 and "Score 1 run" not in page and "Not scored" not in page
    assert [r["scores"] for r in studio_models.rows(folder)] == [r["scores"] for r in before]        # Models keeps each one's own


def test_waiting_compare_jobs_never_hold_back_a_models_own_score(two):
    """QC on PR 398: with one paused, a model trained after it was never scored."""
    client, folder, one, second = two
    a, b = run(folder, "a", one, "2026-12-18T10:00:00"), run(folder, "b", second, "2026-12-22T10:00:00")
    score_own(client, folder)
    c = run(folder, "c", second, "2026-12-23T10:00:00")
    sent = []

    class Jobs:
        def list(self):
            return [{"kind": "evaluate", "project": str(folder), "state": "paused", "params": {"model_id": m.name, "key": "x", "for_compare": True}} for m in (a, c)]

        def submit(self, kind, p, project):
            sent.append(p)
    cfg, rows = config.load(folder.parents[2] / "config.local.toml"), studio_models.rows(folder, None, True)
    assert score.scoring(Jobs(), folder) == set()
    assert score.queue(cfg, Jobs(), folder, rows) == c.name and "for_compare" not in sent[0]
    key = look(folder, "instance")["at"]["key"]    # Compare's own press: c's own Test is its own score, a's is not
    assert score.score_all(cfg, type("None_", (Jobs,), {"list": lambda self: []})(), folder, rows, "instance", key)[0] == 2
    assert {p["model_id"]: p.get("for_compare") for p in sent[1:]} == {a.name: True, c.name: None}


def test_it_opens_on_the_type_that_has_scored_runs(two):
    """Nick's RF-DETR project has segmenters only: Compare opened on an empty Detection page."""
    client, folder, one, second = two
    a = run(folder, "a", second, "2026-12-22T10:00:00")
    assert 'href="?kind=segmentation" class="on"' in client.get(URL).text        # runs, none scored yet
    score_own(client, folder)
    for headers in ({}, PHONE):
        page = client.get(URL, headers=headers).text
        assert "s-001" in page and "MASK MAP50" in page and "No model scored yet." not in page
        assert "No model scored yet." in client.get(URL + "?kind=detection", headers=headers).text and 'href="?kind=detection"' in page
    assert "<th>Name</th>" not in client.get(URL).text
    client.post("/p/p/studio/name", data={"model": a.name, "name": "My reef"})
    assert "<th>Name</th>" in client.get(URL).text and "My reef" in client.get(URL).text
    r = client.get(URL + "?score=found", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == URL + "?kind=segmentation&score=found"         # an open page keeps its type
    d = scored(folder, "d", "yolox-nano-relu6-conv", .88, "2026-12-10T10:00:00")
    assert "d-001" in client.get(URL).text         # both have scores: detection first
    d2 = run(folder, "e", second, "2026-12-23T10:00:00", kind="detector")
    score_own(client, folder)
    (d / "golden.json").write_text(json.dumps({"map50": .88, "truth_sha256": "old"}))
    gold = {"name": "Golden set v2", "folder": folder, "class": "urchin", "truth": {}, "truth_sha256": "new"}
    got = look(folder, gold=gold)                  # a score on an old version of the golden set is none: the Test with scores opens
    assert got["at"]["key"] != "golden" and got["any"] and any(r["id"] == d2.name for g in got["groups"] for r in g["runs"])


def test_a_run_that_learned_from_the_test_is_not_scored_on_it(two):
    client, folder, one, second = two
    test = next(f for f in second["manifest"]["frames"] if f["split"] == "test")
    vdir = versions.root(folder) / "v1"            # the first dataset trained on a still of the second's Test
    m = json.loads((vdir / "manifest.json").read_text())
    for f in m["frames"]:
        f["split"] = "train" if f["split"] != "test" else "valid"
    hit = [f for f in m["frames"] if f["group"] == test["group"]]
    a, b = run(folder, "a", one, "2026-12-18T10:00:00"), run(folder, "b", second, "2026-12-22T10:00:00")
    c = run(folder, "c", second, "2026-12-23T10:00:00", start={"kind": "pretrained", "model": a.name})     # and hands it on
    score_own(client, folder)
    assert hit, "the two datasets share their Test dive"
    (vdir / "manifest.json").write_text(json.dumps(m))
    rows = {r["id"]: r for r in groups(look(folder, "instance"))["YOLOX Nano"]["runs"]}
    assert rows[a.name]["status"] == rows[c.name]["status"] == "Learned from it" and rows[c.name]["map50"] is None
    assert rows[b.name]["status"] == "Trained" and not look(folder, "instance")["can"]
    m["hash"] = "changed"                          # what it learned from can't be told any more: its own score stays, others don't
    (vdir / "manifest.json").write_text(json.dumps(m))
    rows = {r["id"]: r for r in groups(look(folder, "instance"))["YOLOX Nano"]["runs"]}
    assert rows[a.name]["status"] == "Not scored here" and rows[c.name]["map50"] is not None


def test_runs_scaled_by_height_and_by_one_factor_never_share_a_line(two):
    """D270, D272: the same size scored at another scale is no gain and no loss."""
    client, folder, one, second = two
    one_factor, by_height = {"factor": 1.0}, {"factor": 1.0, "per_height": 32.0}
    runs_ = [run(folder, hint, second, f"2026-12-2{n}T10:00:00", eval_overlap=0, eval_scale=scale)
             for n, (hint, scale) in enumerate((("a", one_factor), ("b", one_factor), ("c", by_height), ("d", by_height)))]
    score_own(client, folder)
    got = look(folder, "instance")
    assert {g["name"]: [r["id"] for r in g["runs"]] for g in got["groups"]} == {
        "YOLOX Nano": [m.name for m in runs_[2:]], "YOLOX Nano, fixed scale": [m.name for m in runs_[:2]]}
    assert all(g["runs"][0]["gain"] is None and g["runs"][1]["gain"] is not None for g in got["groups"])
    assert [g["fixed"] for g in got["groups"]] == [False, True] and compare.runs_chart(got, 358, 260).count("stroke-dasharray") == 1
    for headers in ({}, PHONE):
        assert "YOLOX Nano, fixed scale" in client.get(URL, headers=headers).text
    recipe = json.loads((runs_[3] / "recipe.json").read_text())        # as it was scored, whatever its recipe says later
    recipe["train"]["eval_scale"] = one_factor
    (runs_[3] / "recipe.json").write_text(json.dumps(recipe))
    assert len(groups(look(folder, "instance"))["YOLOX Nano"]["runs"]) == 2
    rows = studio_models.rows(folder, None, True)   # not started yet: it stands with the newest, in no line of its own
    new = run(folder, "e", second, "2026-12-25T10:00:00")
    rows.insert(0, {**rows[0], "id": new.name, "code": "s-005", "status": "Training 0 %", "scores": {}, "evals": []})
    assert new.name in [r["id"] for r in groups(compare.page(folder, rows, "instance", "", "map50", None, {}))["YOLOX Nano"]["runs"]]


def test_a_run_without_a_class_of_the_set_is_not_scored_on_it(two):
    client, folder, one, second = two
    a, b = run(folder, "a", one, "2026-12-18T10:00:00"), run(folder, "b", second, "2026-12-22T10:00:00", ids=(1, 3))
    d = run(folder, "d", second, "2026-12-22T10:00:00", kind="detector")
    score_own(client, folder)
    got = look(folder, "instance")
    assert groups(got)["YOLOX Nano"]["runs"][0]["status"] == "Not scored here" and got["can"] == []
    other = next(s["key"] for s in got["sets"] if s["version"] == 1)
    got = look(folder, "instance", other)
    assert got["can"] == [b.name]                  # it knows more classes: scored on the set's
    client.post(URL + "/score", data={"kind": "segmentation", "test": other})
    until(lambda: not (now := look(folder, "instance", other))["can"] and now["groups"][0]["runs"][1]["map50"] is not None)
    assert [g["runs"][0]["id"] for g in look(folder)["groups"]] == [d.name]        # detection apart


def test_a_paused_run_says_so_and_has_no_mark(tmp_path, two):
    client, folder, one, second = two
    run(folder, "a", second, "2026-12-22T10:00:00")
    score_own(client, folder)
    rows = studio_models.rows(folder, None, True)
    rows.insert(0, {**rows[0], "id": "m9-x", "code": "s-009", "status": "Paused 5 %", "css": "", "scores": {}, "evals": []})
    got = compare.page(folder, rows, "instance", "", "map50", None, {})
    assert [r["status"] for r in got["groups"][0]["runs"]] == ["Trained", "Paused 5 %"] and got["can"] == []
    assert compare.runs_chart(got, 358, 260).count("<title>") == 1


# ---- the charts ----

@pytest.mark.parametrize("w,h", [(358, 330), (1004, 380)])
@pytest.mark.parametrize("acc", [{"Tiny": .9}, {"Small": .9}, {"Nano": .9}, {"Tiny": .91, "Small": .93}, {"Tiny": .93, "Small": .91},
                                 {"Nano": .95, "Tiny": .91, "Small": .93}, {"Nano": .88, "Tiny": .92, "Small": .93},
                                 {"Nano": .92, "Tiny": .92, "Small": .92}, {"Nano": .3, "Tiny": .92, "Small": .93},
                                 {"Nano": .8763, "Tiny": .9342, "Small": .9301}, {"Nano": .899, "Tiny": .905, "Small": .9}, {"Nano": .95, "Tiny": .9, "Small": .85}])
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


def made(*runs_):
    """A page's numbers from (size, date, dataset, score)."""
    by = {}
    for n, (size, date, ds, v) in enumerate(runs_):
        by.setdefault(size, []).append({"code": f"s-{n:03d}", "name": "", "date": date, "dataset": ds, "map50": v, "found": v, "correct": v,
                                        "status": "Trained" if v is not None else "Not scored", "done": v is not None})
    return {"kind": "instance", "masks": True, "score": "map50", "groups": [
        {"arch": "YOLOX", "size": s, "name": f"YOLOX {s}", "color": "#000", "runs": r, "best": r[0]} for s, r in by.items()]}


@pytest.mark.parametrize("w,h", [(358, 260), (1004, 320)])
@pytest.mark.parametrize("n", [1, 2, 6, 9, 14, 40])
@pytest.mark.parametrize("dataset", ["Dataset 001", "All the dives of the north coast"])
def test_names_under_the_runs_never_touch(n, w, h, dataset):
    svg = compare.runs_chart(made(*[("Nano", f"2026-12-{i % 28 + 1:02d}", dataset, .5 + i / 100) for i in range(n)]), w, h)
    assert svg.count("<rect") == n
    at = [(float(x), float(y), t) for x, y, t in re.findall(r'x="([\d.]+)" y="([\d.]+)" text-anchor="middle">([^<]+)<', svg)]
    for y in {y for _, y, _ in at}:
        line = sorted((x - 3.3 * len(t), x + 3.3 * len(t)) for x, yy, t in at if yy == y)
        assert all(a[1] <= b[0] for a, b in zip(line, line[1:])) and line[0][0] >= 0 and line[-1][1] <= w


def test_a_line_never_runs_backwards_and_an_unscored_run_keeps_its_place():
    got = made(("Nano", "2026-12-30", "Dataset 003", .6), ("Nano", "2026-12-30", "Dataset 005", None), ("Small", "2026-12-30", "Dataset 005", .7),
               ("Small", "2026-12-30", "Dataset 003", .8), ("Nano", "2026-12-31", "Dataset 005", .9))
    svg = compare.runs_chart(got, 1004, 320)
    assert svg.count("<rect") == 4
    for line in re.findall(r'points="([^"]+)"', svg):
        xs = [float(p.split(",")[0]) for p in line.split()]
        assert xs == sorted(set(xs))


@pytest.mark.parametrize("vals", [(0.0,), (1.0,), (0.0, 1.0), (.93, .934), (.5, .5)])
def test_every_mark_is_inside_the_chart(vals):
    svg = compare.runs_chart(made(*[("Nano", f"2026-12-0{i + 1}", "Dataset 001", v) for i, v in enumerate(vals)]), 358, 260)
    for y in re.findall(r'<rect x="[\d.]+" y="([\d.-]+)"', svg):
        assert 24 <= float(y) + .01 and float(y) + 6 <= 260 - 46 + .1


@pytest.mark.parametrize("w,h", [(358, 260), (1004, 320)])
def test_size_names_stand_clear_of_marks_and_each_other(w, h):
    sizes = ("Nano", "Tiny", "Small", "Medium", "Base", "Large", "XL", "2XL", "Other")
    svg = compare.runs_chart(made(*[(s, f"2026-12-{10 + d + n % 3}", "Dataset 001", .5 + n * .02 + d * .01) for n, s in enumerate(sizes) for d in (0, 3)]), w, h)
    marks = [(float(x) + 6, float(y) + 6) for x, y in re.findall(r'<rect x="([\d.]+)" y="([\d.]+)"', svg)]
    names = [(float(x), float(y), t) for x, y, t in re.findall(r'class=d x="([\d.]+)" y="([\d.]+)" text-anchor="start">(\w+)<', svg)]
    assert len(names) == 9 and len(marks) == 18
    for i, (x, y, t) in enumerate(names):
        assert not [m for m in marks if x - 5 < m[0] < x + 7 * len(t) + 5 and y - 15 < m[1] < y + 6], t
        assert not [o for o in names[:i] if abs(o[1] - y) < 12 and o[0] < x + 7 * len(t) and x < o[0] + 7 * len(o[2])], t


@pytest.mark.parametrize("w,h", [(358, 260), (1004, 320)])
@pytest.mark.parametrize("vals", [(.93, .92), (.9, .9, .9), (.90, .91, .92, .93)])
def test_close_marks_of_one_day_never_cover_each_other(vals, w, h):
    """On the phone Tiny's 0.92 was hidden under Small's 0.93."""
    sizes = ("Nano", "Tiny", "Small", "Medium")
    svg = compare.runs_chart(made(*[(s, "2026-12-10", "Dataset 001", v) for s, v in zip(sizes, vals)], ("Nano", "2026-12-12", "Dataset 001", .5)), w, h)
    marks = [(float(x), float(y)) for x, y in re.findall(r'<rect x="([\d.]+)" y="([\d.]+)"', svg)]
    assert len(marks) == len(vals) + 1 and min(x for x, _ in marks) >= 42
    for i, a in enumerate(marks):
        assert all(abs(a[0] - b[0]) >= 11.9 or abs(a[1] - b[1]) >= 11.9 for b in marks[:i])


def test_size_names_keep_the_order_of_their_marks():
    vals = {"Nano": .90, "Tiny": .91, "Small": .92, "Medium": .93, "Base": .94, "Large": .95}
    svg = compare.runs_chart(made(*[(s, "2026-12-10", "Dataset 001", v) for s, v in vals.items()]), 1004, 320)
    at = {t: float(y) for y, t in re.findall(r'class=d x="[\d.]+" y="([\d.]+)" text-anchor="start">(\w+)<', svg)}
    assert sorted(at, key=at.get, reverse=True) == list(vals)
