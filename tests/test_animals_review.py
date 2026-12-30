"""D231: Animals in video: the clips, the animals of a clip, the answers, and the pages on the laptop and the phone."""

import json
import re

import numpy as np
import pytest

from app import db
from app.annotate import phone_server, usefor
from app.count import animals, review
from app.review import state
from tests import animals_project
from tests import count_fixtures as made
from tests.test_annotate_media import text_of
from tests.test_app_skeleton import client_for
from tests.test_clips import wait_for
from tests.test_count import MOTION

AT = "/p/p/annotate/cleanup/animals"
CLASSES = [{"id": 1, "name": "purple urchin", "kind": "object", "prompts": ["urchin"]},
           {"id": 2, "name": "red urchin", "kind": "object", "prompts": ["red urchin"]}]


def test_every_frames_boxes_at_once_are_the_same_as_one_by_one():
    looks = {i: [[*b, .5, 1] for b in made.truth(animals_project.SEA, i).values()] for i in range(0, len(MOTION), 20)}
    got = dict(enumerate(animals.follow(looks, MOTION, made.SIZE)))
    at, fast = animals.places(MOTION), animals.through(got, MOTION, made.SIZE)
    assert len(got) > 10 and list(fast) == list(range(len(MOTION)))
    for i in fast:
        slow = {n: b for n, a in got.items() if (b := animals._box(a["marks"], i, at, made.SIZE))}
        assert slow.keys() == fast[i].keys()
        for n in slow:
            assert fast[i][n] == pytest.approx(slow[n], abs=1e-6)
    assert animals.through(got, [], made.SIZE) == {}


@pytest.fixture
def sea(tmp_path, monkeypatch):
    """(client, project folder, {video name: path}): one dive each to validate, test and train."""
    monkeypatch.setattr(phone_server, "START", False)
    data, cfg = tmp_path / "data", tmp_path / "config.local.toml"
    data.mkdir()
    cfg.write_text(f'video_roots = {json.dumps([str(tmp_path)])}\ndata_dir = "{data}"\n')
    client = client_for(cfg)
    client.post("/projects", data={"name": "p"})
    folder = data / "projects" / "p"
    videos = animals_project.fill(folder, tmp_path / "dives", {"A_2026-10-01": "valid", "B_2026-10-02": "test", "C_2026-10-03": "train"},
                                  {"purple urchin": 1, "red urchin": 2})
    return client, folder, videos


def made_clips(client, folder):
    client.post(f"{AT}/start")
    assert wait_for(lambda: len(review.clips(folder)) == 2 and "Animals in 2 videos Review" in text_of(client.get("/p/p/annotate/cleanup").text), 60)


def data_of(page: str) -> dict:
    return json.loads(re.search(r"var D = (\{.*?\}), AT = ", page, re.S)[1])


def test_the_row_makes_the_clips_then_opens_them(sea):
    client, folder, _ = sea
    words = text_of(client.get("/p/p/annotate/cleanup").text)
    assert "– Animals in 2 videos Review" in words and not (folder / "animals").exists()          # looking makes nothing
    made_clips(client, folder)
    got = review.clips(folder)
    assert sorted(c["part"] for c in got) == ["test", "valid"] and all(c["frames"] == 80 and c["size"] == [640, 360] for c in got)
    for c in got:
        assert len(np.load(folder / "animals" / f"{c['id']}.npy")) == 80
        assert sum(1 for _ in animals.frames(folder / "animals" / f"{c['id']}.mp4", 0)) == 80      # the page's copy: the same frames
    n = int(re.search(r"(\d+) Animals in 2 videos", text_of(client.get("/p/p/annotate/cleanup").text))[1])
    assert n == sum(len(data_of(client.get(f"{AT}?c={c['id']}").text)["animals"]) for c in got) > 20
    r = client.get(f"{AT}/clip/{got[0]['id']}.mp4", headers={"Range": "bytes=0-99"})
    assert r.status_code == 206 and len(r.content) == 100 and client.get(f"{AT}/clip/..%2Fx.mp4").status_code == 404


def test_every_animal_is_asked_once_and_then_what_is_missing(sea):
    client, folder, videos = sea
    before = {p: p.read_bytes() for p in (*(folder / "sam_raw").iterdir(), usefor.path(folder))}
    made_clips(client, folder)
    d = data_of(client.get(AT).text)
    assert d["name"].startswith("A_") and d["todo"] == list(range(len(d["animals"]))) and [c["name"] for c in d["classes"]] == ["purple urchin", "red urchin"]
    a = d["animals"][0]
    assert a["shapes"] and len(a["boxes"]) > 20 and str(a["best"]) in a["boxes"]
    f, m = a["key"].split(":")[1], a["key"].split(":")[0]
    assert client.get(f"/p/p/annotate/cleanup/crop/{f}/{m}.jpg?s=720&c=purple+urchin").headers["content-type"] == "image/jpeg"
    say = lambda path, **k: client.post(f"{AT}/{path}", data={"c": d["clip"], **k})                                  # noqa: E731
    near = client.get(f"{AT}/near", params={"c": d["clip"], "key": a["key"]}).json()["near"]
    assert 1 <= len(near) <= 3 and a["key"] not in near
    assert say("answer", key=a["key"], what="same", **{"as": near[0]}).status_code == 200
    assert say("answer", key=a["key"], what="same", **{"as": a["key"]}).status_code == 409
    assert say("answer", key="1:nothing.jpg", what="yes").status_code == 409 and say("answer", key=a["key"], what="maybe").status_code == 409
    for x, what in zip(d["animals"][1:], ["no", "partial", "cant", "merged", *["yes"] * 99]):
        assert say("answer", key=x["key"], what=what).status_code == 200
    d2 = data_of(client.get(AT).text)
    assert d2["clip"] == d["clip"] and not d2["todo"] and [x["what"] for x in d2["animals"][:5]] == ["same", "no", "partial", "cant", "merged"]
    x = say("missed", cls="purple urchin", frame=40, x=320, y=180).json()
    assert x["name"] == "purple urchin" and "40" in x["boxes"] and len(x["boxes"]) > 20
    y = say("missed", cls="purple urchin", frame=40, x=100, y=100).json()
    say("missed", drop=y["id"])
    assert say("missed", cls="crab", frame=40, x=1, y=1).status_code == 409 and say("missed", cls="purple urchin", frame=999, x=1, y=1).status_code == 409
    assert [q["id"] for q in data_of(client.get(f"{AT}?c={d['clip']}").text)["added"]] == [x["id"]]
    say("done", cls="purple urchin")
    assert data_of(client.get(AT).text)["clip"] == d["clip"]                                       # red ones are still asked
    say("done", cls="red urchin")
    assert data_of(client.get(AT).text)["name"].startswith("B_")                                   # the next video
    back = client.post(f"{AT}/undo").json()
    assert back["what"] == "done" and data_of(client.get(AT).text)["clip"] == d["clip"]
    assert {p: p.read_bytes() for p in before} == before                                           # no mask and no part changed
    kept, left = animals.settle(found := _found(folder, d["clip"]), review.settled(found, review.answers(folder)))
    assert 1 not in kept and 1 not in left and 2 in kept and {3, 4} <= set(left)


def _keys(folder, clip_id, key):
    return next(x["keys"].values() for x in _found(folder, clip_id) if key in x["keys"].values())


def _found(folder, clip_id):
    conn = db.connect(folder / "state.sqlite")
    try:
        files = [r[0] for r in conn.execute("SELECT file FROM frames ORDER BY file")]
        clip = next(c for c in review.clips(folder) if c["id"] == clip_id)
        return review.load(folder, conn, clip, review.needs(folder, conn, files, CLASSES)[1], CLASSES)["animals"]
    finally:
        conn.close()


def test_an_answer_stays_with_its_animal_when_masks_go_and_the_clip_stays_the_videos(sea):
    client, folder, videos = sea
    made_clips(client, folder)
    d = data_of(client.get(AT).text)
    n = next(k for k, a in enumerate(d["animals"]) if len(a["shapes"]) > 1)
    a = d["animals"][n]
    client.post(f"{AT}/answer", data={"c": d["clip"], "key": a["key"], "what": "no"})
    conn = db.connect(folder / "state.sqlite")                          # Clean up takes off this animal's mask on another still
    k = next(k for k in _keys(folder, d["clip"], a["key"]) if k != a["key"])
    state.delete(conn, folder, k.split(":")[1], [int(k.split(":")[0])])
    conn.close()
    e = data_of(client.get(AT).text)
    assert [x["key"] for x in e["animals"] if x["what"] == "no"] == [a["key"]]
    marks = json.loads(usefor.path(folder).read_text())
    marks["videos"][videos["A_2026-10-01"]] = {"use": "train", "hand": True}
    usefor.path(folder).write_text(json.dumps(marks))
    assert "Animals in 1 video Review" in text_of(client.get("/p/p/annotate/cleanup").text)
    assert data_of(client.get(AT).text)["name"].startswith("B_")
    marks["videos"][videos["A_2026-10-01"]] = {"use": "test", "hand": True}                         # back, in another part
    usefor.path(folder).write_text(json.dumps(marks))
    assert data_of(client.get(AT).text)["clip"] == d["clip"]


def test_which_stretch_a_part_gets():
    cut = {"use": "cut", "cut": [[0, 30, "train"], [30, 50, "valid"], [50, 90, "test"], [90, 200, "valid"]]}
    assert review.spans(cut, 120) == {"valid": [(30, 50), (90, 120)], "test": [(50, 90)]}
    assert review.spans({"use": "test"}, 9) == {"test": [(0.0, 9)]} and review.spans({"use": "train"}, 9) == {}


def test_a_video_that_is_gone_says_so_and_the_others_are_made(sea):
    from pathlib import Path
    client, folder, videos = sea
    Path(videos["A_2026-10-01"]).rename(Path(videos["A_2026-10-01"]).with_suffix(".gone"))
    client.post(f"{AT}/start")
    assert wait_for(lambda: "cannot be read. Is its disk connected?" in client.get("/p/p/annotate/cleanup").text, 60)
    assert [c["part"] for c in review.clips(folder)] == ["test"]
    words = text_of(client.get("/p/p/annotate/cleanup").text)
    assert "– Animals in 2 videos Review" in words and data_of(client.get(AT).text)["name"].startswith("B_")


def test_no_row_without_a_video_that_validates_or_tests(sea):
    client, folder, _ = sea
    usefor.path(folder).unlink()
    assert "Animals in" not in text_of(client.get("/p/p/annotate/cleanup").text)
    assert client.get(AT, follow_redirects=False).headers["location"].endswith("/annotate/cleanup")


# QC of PR 368: answers after the masks changed -------------------------------------------------------------------------

def _delete(folder, *keys):
    conn = db.connect(folder / "state.sqlite")
    for k in keys:
        state.delete(conn, folder, k.split(":", 1)[1], [int(k.split(":")[0])])
    conn.close()


def _put(path, text):
    """As the app writes SAM's files: whole, by a rename."""
    path.with_suffix(".tmp").write_text(text)
    path.with_suffix(".tmp").replace(path)


def _truth(folder, clip_id):
    conn = db.connect(folder / "state.sqlite")
    try:
        files = [r[0] for r in conn.execute("SELECT file FROM frames ORDER BY file")]
        clip = next(c for c in review.clips(folder) if c["id"] == clip_id)
        got = review.load(folder, conn, clip, review.needs(folder, conn, files, CLASSES)[1], CLASSES)
        return review.truth(clip, got, review.answers(folder))
    finally:
        conn.close()


def test_same_as_another_holds_while_either_has_a_mask_left(sea):
    client, folder, _ = sea
    made_clips(client, folder)
    d = data_of(client.get(AT).text)
    f = _found(folder, d["clip"])
    b = next(i for i, a in enumerate(f) if len(a["keys"]) > 1)
    a = next(i for i, x in enumerate(f) if i != b and x["class"] == f[b]["class"])
    ak, bk = (f[n]["keys"][f[n]["best"]] for n in (a, b))
    say = lambda **k: client.post(f"{AT}/answer", data={"c": d["clip"], **k}).status_code                             # noqa: E731
    assert say(key=ak, what="same", **{"as": bk}) == say(key=bk, what="yes") == 200
    assert len(_truth(folder, d["clip"])[0]) == 1
    _delete(folder, bk)                                                 # the mask the answer was given on
    e = data_of(client.get(AT).text)
    assert len(e["todo"]) == len(e["animals"]) - 2 and len(_truth(folder, d["clip"])[0]) == 1
    _delete(folder, *set(f[b]["keys"].values()) - {bk})                 # all of it: the other one is asked again
    e = data_of(client.get(AT).text)
    assert len(e["todo"]) == len(e["animals"]) and not _truth(folder, d["clip"])[0]


def test_one_answer_stays_one_animal_when_it_is_no_longer_followed_as_one():
    whole = [{"class": 0, "keys": {0: "1:a", 20: "2:b", 40: "3:c"}}, {"class": 0, "keys": {0: "9:a"}}]
    yes, same = review.answer(whole, "x", "2:b", "yes"), review.answer(whole, "x", "9:a", "same", "2:b")
    split = [{"class": 0, "keys": {0: "1:a"}}, {"class": 0, "keys": {0: "9:a"}}, {"class": 0, "keys": {40: "3:c"}}]
    lines = [{"id": "1", **yes}, {"id": "2", **same}]
    assert review.settled(split, lines) == {0: "yes", 2: {"same": 0}, 1: {"same": 0}}
    assert review.settled(split, [*lines, {"id": "3", **review.answer(split, "x", "3:c", "no")}]) == {0: "yes", 2: "no", 1: {"same": 0}}
    one = [{"class": 0, "keys": {0: "9:a", 40: "3:c"}}]                 # both one by now: the other one's answer holds
    assert review.settled(one, [{"id": "1", **review.answer(whole, "x", "2:b", "no")}, lines[1]]) == {0: "no"}
    for bad in (("5:a", "yes", ""), ("1:a", "maybe", ""), ("1:a", "same", "3:c"), ("1:a", "same", "5:a")):
        with pytest.raises(ValueError):
            review.answer(whole, "x", *bad)


def test_a_missed_animal_that_gets_a_mask_is_counted_once_and_a_class_without_masks_keeps_its_missed_ones(sea):
    client, folder, _ = sea
    made_clips(client, folder)
    d = data_of(client.get(AT).text)
    f = _found(folder, d["clip"])
    n = next(i for i, a in enumerate(f) if a["name"] == "purple urchin" and 40 in a["marks"])
    gone, box = f[n]["keys"].values(), f[n]["marks"][40]
    hidden = {p: p.read_text() for p in (folder / "sam_raw").iterdir()}
    for p, t in hidden.items():                                         # SAM did not see it at first
        r = json.loads(t)
        for u in r["units"].values():
            u["masks"] = [m for m in u["masks"] if f"{m['mask_id']}:{p.name[:-5]}" not in gone]
        _put(p, json.dumps(r))
    d = data_of(client.get(AT).text)
    for a in d["animals"]:
        client.post(f"{AT}/answer", data={"c": d["clip"], "key": a["key"], "what": "yes"})
    client.post(f"{AT}/missed", data={"c": d["clip"], "cls": "purple urchin", "frame": 40, "x": (box[0] + box[2]) / 2, "y": (box[1] + box[3]) / 2})
    before = len(_truth(folder, d["clip"])[0])
    assert before == len(d["animals"]) + 1
    for p, t in hidden.items():
        _put(p, t)
    e = data_of(client.get(f"{AT}?c={d['clip']}").text)
    assert not e["todo"] and not e["added"] and len(e["animals"]) == before == len(_truth(folder, d["clip"])[0])
    client.post(f"{AT}/missed", data={"c": d["clip"], "cls": "red urchin", "frame": 40, "x": 5, "y": 5})
    client.post(f"{AT}/done", data={"c": d["clip"], "cls": "red urchin"})
    _delete(folder, *[k for a in _found(folder, d["clip"]) if a["name"] == "red urchin" for k in a["keys"].values()])
    e = data_of(client.get(f"{AT}?c={d['clip']}").text)
    assert {"red urchin": True}.items() <= {c["name"]: c["done"] for c in e["classes"]}.items() and [a["name"] for a in e["added"]] == ["red urchin"]


def test_a_save_cut_short_loses_that_answer_alone(sea):
    client, folder, _ = sea
    made_clips(client, folder)
    d = data_of(client.get(AT).text)
    say = lambda n: client.post(f"{AT}/answer", data={"c": d["clip"], "key": d["animals"][n]["key"], "what": "yes"})  # noqa: E731
    say(0)
    log = folder / "animals" / review.LOG
    for cut in ('{"id": "ab', "\x00\x00\x00", "7\n", '{"id": "x"}\n'):
        with open(log, "a") as f:
            f.write(cut)
        assert client.get("/p/p/annotate/cleanup").status_code == 200
        assert len(data_of(client.get(AT).text)["todo"]) == len(d["animals"]) - 1
    say(1)
    assert len(data_of(client.get(AT).text)["todo"]) == len(d["animals"]) - 2
    motion = folder / "animals" / f"{d['clip']}.npy"
    motion.write_bytes(motion.read_bytes()[:100])                       # a clip's own files: made again, the answers stay
    assert "– Animals in 2 videos" in text_of(client.get("/p/p/annotate/cleanup").text)
    made_clips(client, folder)
    assert len(data_of(client.get(AT).text)["todo"]) == len(d["animals"]) - 2


def test_a_still_finds_its_own_frame_in_a_video_with_uneven_frame_times():
    times = [round(.1 * i if i < 40 else 4 + .15 * (i - 40), 4) for i in range(80)]
    clip = {"times": times, "fps": 7.9, "start": 0.0, "frames": 80}
    assert [review.frame_at(clip, t) for t in times] == list(range(80))
    assert review.frame_at(clip, 4.07) == 40 and review.frame_at(clip, 4.08) == 41 and review.frame_at(clip, 99) == 79
    assert review.end(clip) == pytest.approx(times[-1] + 1 / 7.9)
