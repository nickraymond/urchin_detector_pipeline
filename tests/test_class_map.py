"""The class map (D251; Nick, 2026-12-31): a dot per mask on Clean up and Dataset, tap = the mask, Edit = the review's answers."""

import json
import re

import numpy as np
import pytest

from app.annotate import class_map, look, phone, spotcheck
from app.review import state
from tests.test_annotate_cleanup import cu, database, idle, labeled  # noqa: F401  (cu: the fixture)
from tests.test_annotate_media import text_of
from tests.test_clips import wait_for
from tests.test_look import CL, HOOK, ids, project, review


def lay(folder):
    e = look.store(folder).e
    class_map._path(folder).write_bytes(np.arange(2 * len(e), dtype="<f4").tobytes())


def kinds(folder, conn, fs):
    return {(m["file"], m["mask"]): (m["name"], m["kind"]) for m in spotcheck.masks(folder, conn, fs, CL)[0]}


def test_masks_that_look_alike_lie_together_and_the_map_is_the_same_every_time():
    rng = np.random.default_rng(0)
    e = np.concatenate([rng.normal(0, .05, (60, 32)) + 3 * np.eye(32)[k] for k in range(3)]).astype(np.float32)
    xy = class_map.layout(e, 2)
    assert xy.shape == (180, 2) and xy.min() >= 0 and xy.max() <= class_map.SPAN and np.array_equal(xy, class_map.layout(e, 2))
    d = ((xy[:, None] - xy[None]) ** 2).sum(2) + np.eye(180) * 1e12
    assert (d.argmin(1) // 60 == np.arange(180) // 60).mean() > .98
    for few in (1, 4, 7, 12):                                             # a small project gets a map too
        assert np.isfinite(class_map.layout(e[:few])).all() and len(class_map.layout(e[:few])) == few
    assert np.isfinite(class_map.layout(np.zeros((40, 8), np.float32))).all()


def test_the_dots_are_the_masks_by_their_class_now(tmp_path):
    folder = tmp_path / "p"
    fs = project(folder, [[("urchin", "urchin"), ("fish", "fish")]] * 3)
    conn = database(folder)
    assert class_map.points(folder, conn, fs, CL)["off"] == 6             # no map yet
    lay(folder)
    state.set_class(conn, folder, fs[0], [1], 2, CL)
    state.delete(conn, folder, fs[1], [2])
    got = class_map.points(folder, conn, fs, CL)
    dots = {(got["files"][f], m): (got["classes"][c]["name"], ok, x) for x, _, c, ok, f, m in got["p"]}
    assert dots[(fs[0], 1)] == ("anemone", 1, 0) and dots[(fs[0], 2)] == ("fish", 0, 2) and (fs[1], 2) not in dots and len(dots) == 5
    assert [c["name"] for c in got["classes"]] == ["urchin", "anemone", "fish"] and got["off"] == 0
    assert [p[5] for p in class_map.points(folder, conn, fs, CL, approved=True)["p"]] == [1]
    look.append(folder, "s009.jpg", [1], [[1, 1, 9, 9]], np.ones((1, look.DIM)))
    assert not class_map.fresh(folder) and len(class_map.points(folder, conn, fs, CL)["p"]) == 5      # new masks: the old map holds
    conn.close()


def test_edit_changes_one_mask_whatever_it_was_and_undo_takes_it_back(tmp_path):
    folder = tmp_path / "p"
    fs = project(folder, [[("urchin", "urchin"), ("fish", "fish")]] * 2)
    conn = database(folder)
    f, box = fs[0], lambda m=1: class_map.one(folder, conn, fs, CL, fs[0], m)
    assert (box()["kind"], box()["was"], box()["undo"], box(2)["status"]) == ("to_check", "", False, "to check")
    phone.edit(conn, folder, f, 1, "yes:2")
    assert kinds(folder, conn, fs)[(f, 1)] == ("anemone", "approved") and (box()["was"], box()["undo"]) == ("yes:2", True)
    phone.edit(conn, folder, f, 1, "partial:2")
    assert phone.to_fix(folder, conn) == {f: [1]} and box()["was"] == "partial:2" and box()["status"] == "partly covered · to fix"
    phone.edit(conn, folder, f, 1, "merged")
    assert (f, 1) not in kinds(folder, conn, fs) and list(phone.unclear(folder, conn)) == [f] and box()["was"] == "merged"
    phone.edit(conn, folder, f, 1, "yes:1")                               # taken off by mistake: it comes back
    assert kinds(folder, conn, fs)[(f, 1)] == ("urchin", "approved")
    assert not phone.to_fix(folder, conn) and not phone.unclear(folder, conn)
    for want in (("merged", "removed"), ("partial:2", "approved"), ("yes:2", "approved"), ("", "to_check")):
        assert phone.undo(conn, folder) and (box()["was"], box()["kind"]) == want
    assert not phone.undo(conn, folder) and kinds(folder, conn, fs)[(f, 1)] == ("urchin", "to_check")
    for bad in ("yes", "yes:9", "other", "", "one"):
        with pytest.raises(ValueError):
            phone.edit(conn, folder, f, 1, bad)
    with pytest.raises(ValueError):
        phone.edit(conn, folder, f, 77, "no")
    assert not phone._lines(folder)[-1].get("answer") and class_map.one(folder, conn, fs, CL, f, 77) is None
    conn.close()


def test_a_mask_to_fix_takes_its_accepted_still_back_and_undo_accepts_it_again(tmp_path):
    folder = tmp_path / "p"
    fs = project(folder, [[("urchin", "urchin")]])
    conn = database(folder)
    state.keep(conn, folder, fs[0], [1])
    state.accept(conn, folder, fs[0], CL)
    phone.edit(conn, folder, fs[0], 1, "yes:3")
    assert state.frame_state(conn, fs[0])["accepted"]
    phone.edit(conn, folder, fs[0], 1, "partial:3")
    assert not state.frame_state(conn, fs[0])["accepted"] and phone.to_fix(folder, conn) == {fs[0]: [1]}
    assert phone.undo(conn, folder) and state.frame_state(conn, fs[0])["accepted"] and not phone.to_fix(folder, conn)
    conn.close()


def test_review_group_asks_about_that_group_first(tmp_path):
    folder = tmp_path / "p"
    fs = project(folder, [[("urchin", "urchin"), ("fish", "fish")]] * 30)
    conn = database(folder)
    first = review(folder, conn, fs)["coming"]
    last = ids(first[-1]["masks"])
    assert class_map.one(folder, conn, fs, CL, *last[0])["alike"] == len(last)
    look.put_first(folder, ("nowhere.jpg", 1))
    assert ids(review(folder, conn, fs)["card"]["masks"]) == ids(first[0]["masks"])
    look.put_first(folder, last[1])
    r = review(folder, conn, fs)
    assert ids(r["card"]["masks"]) == last and r["card"]["guess"]
    phone.act(conn, folder, r["left"], r["ask"]["yes"]["value"], last, last)
    assert ids(review(folder, conn, fs)["card"]["masks"]) == ids(first[0]["masks"])
    conn.close()


def test_label_makes_the_map_and_both_pages_show_it(tmp_path, monkeypatch):
    monkeypatch.setattr(look, "MODEL_HOOK", HOOK)
    client, folder = labeled(tmp_path, monkeypatch)
    assert wait_for(lambda: class_map.read(folder) is not None, 60) and wait_for(lambda: idle(client), 20)
    for page, approved in (("cleanup", 0), ("dataset?view=map", 1)):
        html = client.get(f"/p/p/annotate/{page}").text
        assert f'data-src="/p/p/annotate/cleanup/map" data-approved="{approved}"' in html and "<canvas" in html
    assert 'id="cm"' not in client.get("/p/p/annotate/dataset").text and "?view=map" in client.get("/p/p/annotate/dataset").text
    got = client.get("/p/p/annotate/cleanup/map").json()
    assert len(got["p"]) == 2 and got["off"] == 0 and client.get("/p/p/annotate/cleanup/map?approved=1").json()["p"] == []
    f, m = got["files"][got["p"][0][4]], got["p"][0][5]
    page = client.post("/p/p/annotate/cleanup/map/mask", data={"f": f, "m": m, "what": "no"}).text
    assert 'data-kind="removed"' in page and "None of these · taken off" in page and 'value="undo"' in page
    src = re.search(r'<img src="([^"]+)"', page)[1].replace("&amp;", "&")
    assert client.get(src).headers["content-type"] == "image/jpeg"
    assert 'data-kind="to_check"' in client.post("/p/p/annotate/cleanup/map/mask", data={"f": f, "m": m, "what": "undo"}).text
    assert "Nothing was undone" in client.post("/p/p/annotate/cleanup/map/mask", data={"f": f, "m": m, "what": "undo"}).text
    for q in ({"f": f, "m": 99}, {"f": "../x.jpg", "m": 1}):
        assert client.get("/p/p/annotate/cleanup/map/mask", params=q).status_code == 404
        assert client.post("/p/p/annotate/cleanup/map/mask", data={**q, "what": "no"}).status_code == 404


def test_make_map_for_a_project_labeled_before(cu, monkeypatch):  # noqa: F811
    client, folder = cu
    assert 'id="cm"' not in client.get("/p/p/annotate/cleanup").text
    assert "the look-alike model is not on this Mac" in client.get("/p/p/annotate/dataset?view=map").text
    monkeypatch.setattr(look, "MODEL_HOOK", HOOK)
    assert "Make map" in client.get("/p/p/annotate/cleanup").text and not (folder / "look").exists()      # a page view starts nothing
    r = client.post("/p/p/annotate/cleanup/map/make", data={"back": "dataset"}, follow_redirects=False)
    assert r.headers["location"].endswith("/annotate/dataset?view=map")
    assert "Making the map" in client.get("/p/p/annotate/cleanup").text or class_map.read(folder) is not None
    assert wait_for(lambda: class_map.fresh(folder) and idle(client), 60)
    assert json.dumps(client.get("/p/p/annotate/cleanup/map").json()["off"]) == "0"
