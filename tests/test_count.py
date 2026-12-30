"""D223: counting animals in a clip: the tracker, following animals, the scores."""

import itertools
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.count import animals, score, track
from tests import count_fixtures as made

OLD = json.loads((Path(__file__).parent / "fixtures/tracker_dd4d105.json").read_text())
LOOKS = {int(i): v for i, v in OLD["looks"].items()}
MOTION = [np.array(m) for m in OLD["motion"]]
SEA = made.scatter()


@pytest.mark.parametrize("mode", ["plain", "camera"])
def test_the_tracker_gives_the_prototypes_ids_and_boxes(mode):
    t = track.Tracker(mode == "camera")
    for i, m in enumerate(MOTION):
        shown = t.step(i, made.SIZE, m, LOOKS.get(i))
        if str(i) in OLD[mode]["shown"]:
            want = OLD[mode]["shown"][str(i)]
            assert [k.id for k in shown] == [w[0] for w in want]
            assert np.allclose([k.box for k in shown], [w[1:] for w in want], atol=.01) if want else not shown
    assert t.count == OLD[mode]["count"]


def test_the_camera_measures_the_pictures_motion():
    ground, cam = made.floor(SEA), track.Camera()
    at = np.eye(3)
    for i in range(0, 60):
        at = np.vstack([cam.step(made.frame(ground, i)), [0, 0, 1]]) @ at
    want = np.vstack([made.camera(59), [0, 0, 1]]) @ np.linalg.inv(np.vstack([made.camera(0), [0, 0, 1]]))
    for p in ([100, 100, 1], [500, 300, 1]):
        assert np.hypot(*((at - want) @ p)[:2]) < 6                      # of the ~175 px it moved
    assert cam.lost == 0
    blank = track.Camera()
    blank.step(np.zeros((360, 640, 3), np.uint8))
    assert np.array_equal(blank.step(np.zeros((360, 640, 3), np.uint8)), track.STILL) and blank.lost == 1


def test_the_shift_between_two_looks():
    big = made.floor(SEA)
    a, b = big[100:460, 300:940], big[96:456, 310:950]                                   # the picture moved -10, +4
    m = track.shift(track.square(b), track.square(a)) * 360 / track.SQUARE
    assert m[0, 2] == pytest.approx(-10, abs=2) and m[1, 2] == pytest.approx(4, abs=2)
    blank = np.zeros((64, 64), np.float32)
    assert np.array_equal(track.shift(blank, blank), track.STILL)


def test_the_cameras_pace_decides_the_looks():
    assert track.looks_at(30, 3) == [0, 10, 20] and track.looks_at(31, 2, 30, 3) == [0, 15, 30]
    assert track.looks_at(5, 100) == [0, 1, 2, 3, 4]                                     # never a frame twice


def test_motion_once_per_look():
    truth = {i: made.truth(SEA, i) for i in range(150)}
    at = track.looks_at(150, 3)
    looks = {i: [[*b, .9] for b in truth[i].values()] for i in at}

    def motion(i, last):
        m = track.STILL.copy()
        m[:, 2] = np.sum([x[:, 2] for x in MOTION[last + 1:i + 1]], axis=0)
        return m
    on = track.run(track.Tracker(True), 150, made.SIZE, looks, motion)
    assert list(on) == at
    got = score.score(truth, on)
    assert got["wrong"] == 0 and got["found"] >= 15 and got["twice"] == 0


def _ids(tracker, looks, motion=MOTION):
    return {i: [[k.id, *k.box] for k in tracker.step(i, made.SIZE, m, looks.get(i))] for i, m in enumerate(motion)}


def test_a_perfect_detector_counts_every_animal_once():
    truth = {i: made.truth(SEA, i) for i in range(len(MOTION))}
    looks = {i: [[*b, .9] for b in truth[i].values()] for i in range(0, len(MOTION), 6)}
    got = score.score(truth, _ids(track.Tracker(True), looks))
    assert got["wrong"] == got["twice"] == 0 and got["found"] >= got["animals"] - 2      # one that shows for under 3 looks


def test_found_wrong_and_twice_by_hand():
    a, b, far, other = [0, 0, 10, 10], [50, 0, 60, 10], [200, 200, 210, 210], [100, 0, 110, 10]
    truth = {i: {"a": a, "b": b, "c": [300, 0, 310, 10]} for i in range(10)}
    ids = {i: [[1 if i < 5 else 2, *a], [3, *b], [4, *far], [5, *other]] for i in range(10)}
    got = score.score(truth, ids, {i: {"?": other} for i in range(10)})
    assert (got["animals"], got["found"], got["wrong"], got["twice"]) == (3, 2, 1, 1)
    assert got["missed"] == ["c"] and got["wrong_ids"] == [4]                            # 5 is on what nobody could name
    assert score.score(truth, ids)["wrong"] == 2
    # on it for 4 of 10 frames is on it; for 3 it is something else
    for on, wrong in ((4, 0), (3, 1)):
        assert score.score(truth, {i: [[1, *(a if i < on else far)]] for i in range(10)})["wrong"] == wrong
    assert score.total([got, got]) == {"animals": 6, "found": 4, "wrong": 2, "twice": 2}
    assert score.score({}, {}) == {"animals": 0, "found": 0, "wrong": 0, "twice": 0, "missed": [], "wrong_ids": []}


def test_animals_are_followed_from_stills_a_second_apart():
    """Label's stills are seconds apart, so the camera's motion has to link them."""
    truth = {i: made.truth(SEA, i) for i in range(len(MOTION))}
    looks = {i: [[*b, .5, 1] for b in truth[i].values()] for i in range(0, len(MOTION), 30)}
    seen = {n for i in looks for n in truth[i]}
    got = animals.follow(looks, MOTION, made.SIZE)
    assert len(got) == len(seen)                                                         # each once
    boxes = animals.through(dict(enumerate(got)), MOTION, made.SIZE)
    on = [max(track.overlaps(np.array(b), np.array(list(truth[i].values())))[0]) for i in range(0, 120) for b in boxes[i].values()]
    assert np.median(on) > .8 and np.mean(np.array(on) > .5) > .95
    two = {0: [[10, 10, 40, 40, .5, 1], [10, 10, 40, 40, .5, 2]]}
    assert [a["class"] for a in animals.follow(two, [track.STILL] * 3, made.SIZE)] == [1, 2]      # classes never mix


def test_a_persons_answers_make_the_truth():
    box = lambda x: [x, 50, x + 30, 80]                                                  # noqa: E731
    all_ = [{"class": 1, "score": .9, "marks": {0: box(10)}}, {"class": 1, "score": .5, "marks": {0: box(99), 5: box(12)}},
            {"class": 1, "score": .4, "marks": {0: box(200)}}, {"class": 1, "score": .3, "marks": {0: box(300)}},
            {"class": 1, "score": .3, "marks": {0: box(400)}}, {"class": 1, "score": .3, "marks": {0: box(500)}}]
    keep, leave = animals.settle(all_, {0: "yes", 1: {"same": 0}, 2: "no", 3: "leave", 5: {"same": 1}})
    assert set(keep) == {0} and set(leave) == {3, 4}                                      # 4 has no answer yet
    assert keep[0]["marks"] == {0: box(10), 5: box(12)}
    assert set(animals.settle(all_[:2], {0: {"same": 1}, 1: {"same": 0}})[0]) == {0}      # a circle is one animal
    assert not animals.settle(all_[:2], {0: "no", 1: {"same": 0}})[0]
    assert set(animals.settle(all_[:4], {0: "yes", 1: {"same": 2}, 2: {"same": 3}, 3: {"same": 2}})[0]) == {0, 2}
    for said in itertools.product(*[["yes", *({"same": k} for k in range(4) if k != n)] for n in range(4)]):
        group = {n: {n} for n in range(4)}                                               # every way to answer: linked
        for n, x in enumerate(said):                                                     # animals are counted once
            if isinstance(x, dict):
                one = group[n] | group[x["same"]]
                group.update(dict.fromkeys(one, one))
        assert len(animals.settle(all_[:4], dict(enumerate(said)))[0]) == len({min(g) for g in group.values()})
    still = [track.STILL] * 6
    assert animals.nearest(all_, 0, still, made.SIZE) == [1, 2, 3]
    new = animals.tapped((320, 200), 2, 1, all_, made.SIZE)
    assert new["marks"][2] == [305, 185, 335, 215]
    assert set(animals.through({"new": new}, still, made.SIZE)[5]) == {"new"}


def test_the_stretch_with_the_most_animals():
    seen = [(t, 5 if 60 <= t <= 80 else 1) for t in range(0, 120, 4)]
    assert animals.stretch(seen, 120) == 60
    assert animals.stretch(seen, 15) == 0 and animals.stretch([], 500) == 0
    assert animals.stretch([(118, 9), (5, 1)], 120) == 100                               # never past the end


def test_frames_of_a_stretch(tmp_path):
    p, ground = tmp_path / "v.mp4", made.floor(SEA)
    w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 10, made.SIZE)
    for i in range(40):
        w.write(made.frame(ground, i))
    w.release()
    got = list(animals.frames(p, 1, 2, 320))
    assert len(got) == 20 and got[0][0] == pytest.approx(1, abs=.06) and got[0][1].shape == (180, 320, 3)
    assert len(animals.motion(f for _, f in got)) == 20
    with pytest.raises(animals.ClipError):
        list(animals.frames(tmp_path / "none.mp4", 0))
    with pytest.raises(animals.ClipError):
        list(animals.frames(p, 60))
