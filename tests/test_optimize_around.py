"""D237: each size's best few settings are counted on the video around the checked stills: found, wrong and counted twice."""

import json

import cv2
import numpy as np
import pytest

from app import config
from app.annotate import phone_server
from app.count import animals, track
from app.optimize import around, handoff, runs, worker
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
    assert got["counted"] and got["used"] == got["stills"] == 11 and got["test_used"] == got["test_stills"] == 11 and got["test_videos"] == 1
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


def test_a_pause_and_a_second_run_count_no_still_again(make, tmp_path, monkeypatch):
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
    run_, t = runs.read(runs.rdir(folder, 2) / "run.json"), runs.read(runs.rdir(folder, 2) / "run.json")["types"][0]
    assert run_["method"] == around.METHOD
    with monkeypatch.context() as later:                                                  # counted another way since (D240)
        later.setattr(around, "METHOD", around.METHOD + 1)
        runs._carry(folder, tmp_path / "next", t, t["models"][0], run_["moving"])
    assert (tmp_path / "next" / f.name.replace("_film", "")).is_file() and not (tmp_path / "next" / f.name).exists()
    assert run(client, "Nano", moving=False)["counted"]
    assert (runs.rdir(folder, 3) / f.name).read_text() != had                            # another camera: counted again


def test_a_run_that_goes_on_after_an_update_counts_again(tmp_path):
    run_ = {"types": [{"type": "detector", "films": 11, "models": [{"id": "m1"}]}, {"type": "instance", "films": 0, "models": []}]}
    for method, there in ((around.METHOD, True), (around.METHOD - 1, False), (None, False)):
        for f in ("m1.jsonl", "m1_film.jsonl"):
            runs.add(tmp_path, f[:-6], {"file": "a.png"})
        for t in ("detector", "instance"):
            runs.write(tmp_path / f"results_{t}.json", {})
        runs.count_afresh(tmp_path, {**run_, "method": method})
        assert (tmp_path / "m1_film.jsonl").exists() is there and (tmp_path / "m1.jsonl").exists()
        assert (tmp_path / "results_detector.json").exists() is there and (tmp_path / "results_instance.json").exists()
    assert runs.read(tmp_path / "run.json")["method"] == around.METHOD


def test_where_the_motion_cannot_be_followed_the_stills_decide(make):
    client, folder = make(murky=True)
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
    pic = worker.picture(s)
    assert around.read(s, pic, {360}, lambda: None)["size"] == (640, 360)
    assert around.read({**s, "width": 360, "height": 640}, pic, {360}, lambda: None) is None     # turned since
    assert around.read(s, pic[::-1, ::-1], {360}, lambda: None) is None                          # another video with the old one's name
    with pytest.raises(animals.ClipError):
        around.read({**s, "at": 60.0}, pic, {360}, lambda: None)


def test_only_what_the_still_shows_is_judged():
    """An ID that comes into view later was never checked; one that is there and on nothing is wrong, also when it is gone at the
    still's own moment."""
    at = [np.array([[1, 0, 10.0 * (2 - i)], [0, 1, 0], [0, 0, 1]]) for i in range(5)]             # the picture moves 10 px left a frame
    box = np.array([50.0, 50, 70, 70])
    shown = {i: [[1, *track.moved(box, at[i][:2])],                                              # on the animal
                 [2, 95 + 1, 10, 99 + 1, 20],                                                    # at the right edge: new ground after the still
                 *([[3, 20, 20, 30, 30]] if i == 0 else [])] for i in range(5)}
    size, reach = (100, 100), (0, 4)

    class Moves:
        lost = ()

        def carry(self, i, n):
            return track.moved(box, at[i][:2]), i not in self.lost

        def back(self, i, x, y):
            return np.linalg.inv(at[i]) @ [x, y, 1]
    moves = Moves()
    assert around.judge({i: shown[i] for i in (3, 4)}, [0], [], moves, size, reach) == [1, 1, 0, 0]
    assert around.judge(shown, [0], [], moves, size, reach) == [1, 1, 2, 0]                   # 2 was in the still's picture before it
    assert around.judge(shown, [], [0], moves, size, reach) == [0, 0, 2, 0]                   # nobody could name it
    assert around.judge(shown, [0], [], moves, size, (1, 4)) == [1, 1, 1, 0]                  # 3 was before the motion could be followed
    moves.lost = (0, 1, 2, 3, 4)
    assert around.judge({i: [[1, *track.moved(box, at[i][:2])]] for i in range(5)}, [0], [], moves, size, reach) == [1, 0, 0, 0]   # next to a lost one


def test_a_large_area_left_out_counts_neither_way():
    """D243: an area too dark to label holds many IDs, each far smaller than the area, and often can't be followed itself."""
    animal, dark = np.array([10.0, 60, 20, 70]), np.array([0.0, 0, 100, 50])

    class Still:
        def carry(self, i, n):
            return (animal, True) if n == 0 else (dark, False)

        def back(self, i, x, y):
            return np.array([x, y])
    shown = {i: [[1, 10, 60, 20, 70], [2, 30, 10, 40, 20], [3, 60, 20, 70, 30], [4, 80, 80, 90, 90]] for i in range(5)}
    assert around.judge(shown, [0], [1], Still(), (100, 100), (0, 4), [dark]) == [1, 1, 1, 0]                    # only 4 is wrong
    assert around.judge(shown, [0], [1], Still(), (100, 100), (0, 4), [np.array([0.0, 0, 100, 100])]) == [1, 1, 0, 0]  # an animal in it is found


def test_a_disk_that_goes_away_leaves_the_stills_to_decide_until_it_is_back(make):
    client, folder = make()
    videos = {s["video"] for s in runs.filmed(folder, 1, (1, 3), "valid")}
    had = {v: open(v, "rb").read() for v in videos}
    for v in videos:
        open(v, "wb").close()                                                                    # there, but nothing in it
    got = run(client, "Nano")
    assert not got["counted"] and got["test"]
    for v in videos:
        open(v, "wb").write(had[v])
    got = run(client, "Nano")                                                                    # QC on PR 371: not given up for good
    assert got["counted"] and got["used"] == 11


def test_an_animal_that_moves_past_faster_than_the_rest_is_followed():
    """A near stone with an animal on it passes at 3 times the speed of the bottom, as when a diver swims forward."""
    rng = np.random.default_rng(3)

    def noise(h, w):
        return cv2.GaussianBlur(rng.integers(0, 255, (h, w), np.uint8), (0, 0), 2.5) * 2
    far, stone = noise(540, 1400), noise(200, 260)
    grays = []
    for i in range(61):
        g = far[:, 100 + 2 * i:1060 + 2 * i].copy()
        x = 640 - 6 * i
        g[150:350, x:x + 260] = stone
        grays.append(g)
    there, bottom = np.array([540.0, 200, 640, 300]), np.array([100.0, 400, 160, 460])             # on the stone, on the bottom
    f = around.Field(grays, 30, .5, [there * 2, bottom * 2])                                      # frames shown at half the video's size
    assert f.follow(1, 25, {50}) == 55 and f.follow(-1, 25, {10}) == 5
    for i in (10, 50):
        for n, (box, speed) in enumerate(((there, 6), (bottom, 2))):
            got, ok = f.carry(i, n)
            assert ok and got == pytest.approx((box - [speed * (i - 30), 0] * 2) * 2, abs=6)
            assert f.back(i, *((got[:2] + got[2:]) / 2)) == pytest.approx((box[:2] + box[2:]), abs=6)


def test_the_time_ends_when_the_animals_no_longer_look_like_themselves():
    """The motion can still be followed, but what is in the box is something else: not to be trusted (real dives, 2026-12-30)."""
    rng = np.random.default_rng(4)
    a, b = (cv2.GaussianBlur(rng.integers(0, 255, (360, 640), np.uint8), (0, 0), 3) for _ in range(2))
    grays = [cv2.addWeighted(a, 1 - k, b, k, 0) for k in np.clip((np.arange(61) - 30) / 30, 0, 1)]     # one picture turns into another
    boxes = [np.array([x, 150.0, x + 60, 210]) for x in (100, 300, 500)]
    f = around.Field(grays, 30, 1, boxes)
    assert f.follow(-1, 30, set()) == 0 and 33 <= f.follow(1, 30, set()) < 57
    empty = around.Field(grays, 30, 1, [], [boxes[0]])                                             # a still without animals: nine places
    assert empty.follow(-1, 30, {0}) == 0 and empty.carry(0, 0)[1]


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
