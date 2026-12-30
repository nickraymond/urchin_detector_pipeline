"""D237: each size's best few settings are counted on the video around the checked stills: found, wrong and counted twice."""

import json

import numpy as np
import pytest

from app import config
from app.annotate import phone_server
from app.count import animals, track
from app.optimize import around, handoff, runs
from app.optimize import settings as st
from tests import count_fixtures as sea
from tests import optimize_fixtures as made
from tests.test_app_skeleton import client_for
from tests.test_optimize import HOOK, URL, ask, done


@pytest.fixture
def make(tmp_path, monkeypatch):
    """make(**filmed's arguments) -> (client, project folder) with a filmed dataset and two sizes trained on it."""
    monkeypatch.setattr(phone_server, "START", False)
    monkeypatch.setattr(runs, "PREDICTOR_HOOK", HOOK)
    data, cfg = tmp_path / "data", tmp_path / "config.local.toml"
    data.mkdir()
    cfg.write_text(f'video_roots = {json.dumps([str(tmp_path)])}\ndata_dir = "{data}"\n')
    client = client_for(cfg)
    client.post("/projects", data={"name": "p"})
    folder = data / "projects" / "p"

    def go(**kw):
        number = made.filmed(folder, tmp_path / "dives", **kw)
        for size in ("nano", "tiny"):
            made.model(folder, "detector", size, number)
        return client, folder
    return go


def run(client, *sizes, **more):
    asked = {**ask(detector=sizes), **more}
    asked["types"]["detector"]["factors"] = ["Shrink size", "Windows"]                            # fewer settings: quicker
    assert client.post(URL + "/run", json=asked).json()["state"] == "run"
    v = done(client)
    assert not v["error"] and v["state"] == "done"
    return v["results"]["detector"]


def test_the_best_few_are_counted_around_the_stills(make):
    client, folder = make()
    v = client.get(URL + "/state").json()["groups"][0]
    assert v["versions"][0]["films"] == 11 and v["looks"] == around.LOOKS == 26
    got = run(client, "Nano", "Tiny")
    assert got["counted"] and got["used"] == 11 and got["test_used"] == 11 and got["test_videos"] == 1
    there = {c: sum(1 for s in runs.filmed(folder, 1, (1, 3), "valid") for b in s["boxes"] if b[0] == int(c)) for c in ("1", "3")}
    for k, use in enumerate(("live", "after")):
        counted = [use in r["count"] for r in (got["rows"][i] for i in got[use])]
        assert sum(counted) == 2 * st.FEW and counted == sorted(counted, reverse=True)       # a size's best few, on top
        assert sorted(got[use]) == list(range(len(got["rows"])))
        for i in got[use][:2 * st.FEW]:
            r = got["rows"][i]
            for c, (n, found, wrong, twice) in r["count"][use].items():
                assert n == there[c] and 0 <= found <= n and wrong >= 0 and twice >= 0
            each = [r["count"][use][c] for c in there]
            rank = np.mean([(f - w) / n for n, f, w, _ in each]) if k else np.mean([st.f1(f / n, w / (f + w)) if f else 0 for n, f, w, _ in each])
            assert r["rank"][k] == pytest.approx(rank, abs=1e-3)
        best = got["rows"][got[use][0]]
        assert best["count"][use]["1"][1] >= .7 * there["1"] and best["count"][use]["1"][2] > 0      # and what only looks like one
        assert set(got["test"][use]) == {"1", "3"} and len(got["test"][use]["1"]) == 4
    # Deploy and the camera's file say what the table says
    key = f'detector/after/{best["size"]}/{best["key"]}'
    n, found, wrong, _ = best["count"]["after"]["1"]
    said = handoff.one(folder, 1, key)["setups"][0]["validate"]["purple urchin"]
    assert said == {"found": round(found / n, 4), "wrong": round(wrong / (found + wrong), 4)}
    row = handoff.listed(folder, 1, [key])["rows"][0]
    assert row["found"] == pytest.approx(np.mean([v[1] / v[0] for v in best["count"]["after"].values()]), abs=1e-3)


def test_a_pause_and_a_second_run_count_no_still_again(make):
    client, folder = make()
    run(client, "Nano")
    d = runs.rdir(folder, 1)
    f = next(d.glob("*_film.jsonl"))
    had = f.read_text()
    t = json.loads((d / "run.json").read_text())["types"][0]
    assert runs.progress_items({"folder": str(folder), "run": 1}) == (t["stills"] + t["films"],) * 2 == (22, 22)
    f.write_text("".join(had.splitlines(True)[:5]) + '{"file": "cut sh')                 # a crash while the sixth was written
    assert runs.progress(d, json.loads((d / "run.json").read_text()), runs.speeds(folder.parents[1]))[0][0]["pct"] < 100
    f.write_text(had)
    run(client, "Nano")
    assert (runs.rdir(folder, 2) / f.name).read_text() == had                            # carried along
    assert run(client, "Nano", moving=False)["counted"]
    assert (runs.rdir(folder, 3) / f.name).read_text() != had                            # another camera: counted again


def test_where_the_motion_cannot_be_followed_the_stills_decide(make):
    client, folder = make(near=True)
    got = run(client, "Nano")
    assert not got["counted"] and got["used"] == 0 and "count" not in got["rows"][0]
    assert isinstance(got["test"]["live"]["1"][0], float)
    assert len(runs.lines(runs.rdir(folder, 1), "m1-yolox-nano-relu6-conv-256-c2_film")) == 11      # tried, none used


def test_without_the_videos_the_stills_decide(make):
    client, _ = make(only=())
    assert client.get(URL + "/state").json()["groups"][0]["versions"][0]["films"] == 0
    got = run(client, "Nano")
    assert not got["counted"] and got["test"]


def test_too_few_usable_stills_leave_all_to_the_stills(tmp_path, monkeypatch):
    rows = [{"key": "a", "count": {}}]
    assert around.together([], "live", "a") == {} and rows
    made.filmed(tmp_path / "p", tmp_path / "v")
    monkeypatch.setattr(runs, "FEWEST_STILLS", 12)
    assert runs.filmed(tmp_path / "p", 1, (1, 3), "valid") == [] and len(runs.filmed(tmp_path / "p", 1, (1, 3), "test")) == 11


def test_a_video_that_is_not_the_stills_own_is_not_used(tmp_path):
    made.filmed(tmp_path / "p", tmp_path / "v", only=("cove",))
    s = next(s for part in ("valid", "test") for s in around.filmed(tmp_path / "p", 1, runs.stills(tmp_path / "p", 1, (1, 3), part)["samples"]))
    assert around.read(s, {360}, lambda: None)["size"] == (640, 360)
    assert around.read({**s, "width": 360, "height": 640}, {360}, lambda: None) is None          # turned since
    with pytest.raises(animals.ClipError):
        around.read({**s, "at": 60.0}, {360}, lambda: None)


def test_only_what_the_still_shows_is_judged():
    """An ID that comes into view later was never checked; one that is there and on nothing is wrong, also when it is gone at the
    still's own moment."""
    at = [np.array([[1, 0, 10.0 * (2 - i)], [0, 1, 0], [0, 0, 1]]) for i in range(5)]             # the picture moves 10 px left a frame
    box = np.array([50.0, 50, 70, 70])
    shown = {i: [[1, *track.moved(box, at[i][:2])],                                              # on the animal
                 [2, 95 + 1, 10, 99 + 1, 20],                                                    # at the right edge: new ground after the still
                 *([[3, 20, 20, 30, 30]] if i == 0 else [])] for i in range(5)}
    size, reach = (100, 100), (0, 4)
    assert around.judge({i: shown[i] for i in (3, 4)}, {"a": box}, {}, at, size, reach) == [1, 1, 0, 0]
    assert around.judge(shown, {"a": box}, {}, at, size, reach) == [1, 1, 2, 0]                   # 2 was in the still's picture before it
    assert around.judge(shown, {}, {"x": box}, at, size, reach) == [0, 0, 2, 0]                   # nobody could name it
    assert around.judge(shown, {"a": box}, {}, at, size, (1, 4)) == [1, 1, 1, 0]                  # 3 was before the motion could be followed


def test_a_disk_that_goes_away_leaves_the_stills_to_decide(make, monkeypatch):
    client, folder = make()
    for s in runs.filmed(folder, 1, (1, 3), "valid"):
        open(s["video"], "wb").close()                                                           # there, but nothing in it
    got = run(client, "Nano")
    assert not got["counted"] and got["test"]


def test_stepping_through_the_looks_alone_gives_the_same_ids():
    boxes = {i: np.array(b, float).reshape(-1, 5) for i, b in sea.detections(sea.scatter(), 120, 6).items()}
    from tests.test_count import MOTION

    def motion(i, last):
        m = np.eye(3)
        for k in range(last + 1, i + 1):
            m = np.vstack([MOTION[k], [0, 0, 1]]) @ m
        return m[:2]
    for moving in (True, False):
        a = around.follow(track.Tracker(moving), sorted(boxes), sea.SIZE, boxes, motion, 120)
        b = track.run(track.Tracker(moving), 120, sea.SIZE, boxes, motion)
        assert a.keys() == b.keys() and any(a.values())
        for i in a:                                                                              # the same but for the last digits
            assert np.array(a[i]) == pytest.approx(np.array(b[i]), abs=1e-6)
