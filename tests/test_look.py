"""Look-alike groups (D250; Nick, 2026-12-31: approved pictures of the groups; every review screen has the same answers)."""

import json
import re

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.annotate import class_map, look, phone, phone_server, spotcheck
from app.export import writers
from app.review import state
from app.sam import classes, results
from app.web import mobile
from tests.test_annotate_cleanup import cu, database, files, idle, labeled  # noqa: F401  (cu: the fixture)
from tests.test_annotate_media import text_of
from tests.test_clips import wait_for

HOOK = "tests.fake_look:FakeLook"
CL = [{"id": 1, "name": "urchin", "kind": "object", "prompts": ["urchin"]},
      {"id": 2, "name": "anemone", "kind": "object", "prompts": ["anemone"]},
      {"id": 3, "name": "fish", "kind": "object", "prompts": ["fish"]}]
AT = {"urchin": 0, "anemone": 1, "fish": 2}
BOX = [10, 10, 50, 50]
RLE = results.encode({"box": BOX, "mask": [[1] * 40] * 40}, 320, 240)


def project(folder, stills: list[list[tuple[str, str]]], vectors: bool = True) -> list[str]:
    """A project folder with stills of masks (SAM's label, what it looks like), numbered from 1 on each still."""
    from app import db
    (folder / "sam_raw").mkdir(parents=True)
    (folder / "frames").mkdir()
    (folder / classes.FILE_NAME).write_text(json.dumps({"settings": classes.parse(classes.DEFAULT_FILE.read_text())["settings"], "classes": CL}))
    db.connect(folder / "state.sqlite", create=True).close()
    rng, out = np.random.default_rng(0), []
    for i, ms in enumerate(stills):
        f, units = f"s{i:03d}.jpg", {}
        out.append(f)
        Image.new("RGB", (320, 240), (90, 110, 100)).save(folder / "frames" / f)
        for n, (label, _) in enumerate(ms, 1):
            u = units.setdefault(label, {"kind": "object", "settings": {}, "classes": {}, "masks": []})
            u["masks"].append({"mask_id": n, "class_id": AT[label] + 1, "score": .9, "box": BOX, "area": 1600, "source": "text",
                               "rle": RLE})
        results.raw_path(folder, f).write_text(json.dumps({"format": 1, "frame": f, "width": 320, "height": 240, "units": units,
                                                           "next_mask_id": len(ms) + 1}))
        if vectors and ms:
            look.repair(folder)
            v = rng.normal(0, .02, (len(ms), look.DIM))
            for n, (_, like) in enumerate(ms):
                v[n, AT[like]] += 1
            look.append(folder, f, list(range(1, len(ms) + 1)), [BOX] * len(ms), v)
    return out


def ids(masks):
    return [(x["file"], x["mask"]) for x in masks]


def review(folder, conn, fs):
    return phone.review(folder, conn, fs, CL)


# --- the groups ---------------------------------------------------------------------------------------------------

def test_split_holds_every_mask_once_in_groups_that_look_alike():
    rng = np.random.default_rng(1)
    e = np.concatenate([rng.normal(0, .02, (n, 8)) + np.eye(8)[k] for k, n in enumerate((47, 33, 2))])
    got = look.split(e)
    assert sorted(i for g in got for i in g) == list(range(82)) and max(map(len, got)) <= look.SIZE
    kinds = [{0 if i < 47 else 1 if i < 80 else 2 for i in g} for g in got]
    assert all(len(k - {2}) <= 1 for k in kinds) and min(map(len, got)) >= look.TINY       # the two odd ones joined a group
    assert [len(g) for g in look.split(np.ones((45, 4)))] and look.split(np.zeros((0, 4))) == []      # all the same


def test_groups_follow_the_look_not_the_label_and_the_odd_ones_come_right_back_together(tmp_path):
    """"I bet we'll find lots of anenomies that way" (Nick): masks SAM called urchin that look like the approved anemones."""
    folder = tmp_path / "p"
    done = [[("urchin", "urchin"), ("anemone", "anemone")]] * 12
    fs = project(folder, done + [[("urchin", "anemone"), ("urchin", "urchin")]] * 12)
    conn = database(folder)
    for f in fs[:12]:
        state.keep(conn, folder, f, [1, 2])
    r = review(folder, conn, fs)
    assert len(r["left"]) == 24 and (r["done"], r["total"]) == (0, 2)
    seen = {}
    card = r["card"]
    assert card["guess"] == "anemone" or card["guess"] == "urchin"
    for _ in range(2):
        r = review(folder, conn, fs)
        seen[r["card"]["guess"]] = ids(r["card"]["masks"])
        odd = seen[r["card"]["guess"]][:2] if not r["card"]["again"] and len(seen) == 1 else []
        first = r["card"]["guess"] if len(seen) == 1 else first       # noqa: F821
        keep = [x for x in ids(r["card"]["masks"]) if x not in odd]
        phone.act(conn, folder, r["left"], r["ask"]["yes"]["value"], ids(r["card"]["masks"]), keep, r["card"]["again"])
        if odd:
            back = review(folder, conn, fs)
            assert ids(back["card"]["masks"]) == odd and back["card"]["again"]
            assert back["card"]["guess"] != first                      # never the answer they were just refused
            assert (back["done"], back["total"]) == (0, 2)             # their group is not done yet
            phone.act(conn, folder, back["left"], "one", odd, odd, True)
            assert [ids(c["masks"]) for c in review(folder, conn, fs)["coming"][:2]] == [[odd[0]], [odd[1]]]
            for x in odd:
                q = review(folder, conn, fs)["left"]
                phone.act(conn, folder, q, f"yes:{AT[first] + 1}", [x], [x], True)
            assert review(folder, conn, fs)["done"] == 1
    assert {m for _, m in seen["anemone"]} == {1} and {m for _, m in seen["urchin"]} == {2}
    assert review(folder, conn, fs)["card"] is None
    assert [m["name"] for m in spotcheck.masks(folder, conn, fs, CL)[0] if m["file"] >= "s012" and m["mask"] == 1] == ["anemone"] * 12
    conn.close()


def test_with_no_example_yet_a_group_asks_about_its_most_common_label(tmp_path):
    folder = tmp_path / "p"
    fs = project(folder, [[("fish", "fish")]] * 7 + [[("urchin", "fish")]] * 3)
    conn = database(folder)
    r = review(folder, conn, fs)
    assert [r["card"]["guess"]] == ["fish"] and r["ask"]["yes"] == {"value": "yes:3", "name": "fish"}
    # a few answers of one class do not turn every other class into it
    f2 = project(tmp_path / "q", [[("urchin", "urchin")]] * 6 + [[("fish", "fish")]] * 6)
    c2 = database(tmp_path / "q")
    for f in f2[:6]:
        state.keep(c2, tmp_path / "q", f, [1])
    assert review(tmp_path / "q", c2, f2)["card"]["guess"] == "fish"
    conn.close(), c2.close()


def test_groups_hold_still_and_new_masks_join_after_them(tmp_path):
    folder = tmp_path / "p"
    fs = project(folder, [[("urchin", "urchin")]] * 45)
    conn = database(folder)
    r = review(folder, conn, fs[:40])
    before = look.saved(folder)
    phone.act(conn, folder, r["left"], "no", ids(r["card"]["masks"]), ids(r["card"]["masks"]))
    r2 = review(folder, conn, fs)
    assert look.saved(folder)[:len(before)] == before and r2["done"] == 1 and r2["total"] == len(before) + 1
    assert phone.undo(conn, folder) and review(folder, conn, fs)["done"] == 0
    conn.close()


def test_a_drawn_again_mask_and_a_half_written_file_never_give_a_wrong_vector(tmp_path):
    folder = tmp_path / "p"
    project(folder, [[("urchin", "urchin")], [("fish", "fish")]])
    vec, rows = look._paths(folder)
    st = look.store(folder)
    assert st.row("s000.jpg", 1, BOX) == 0 and st.row("s000.jpg", 1, [0, 0, 9, 9]) is None and st.row("x", 1, BOX) is None
    with vec.open("ab") as fh:
        fh.write(b"12345")                       # killed while writing
    with rows.open("a") as fh:
        fh.write('{"file": "s0')
    assert len(look.store(folder).e) == 2
    look.repair(folder)
    assert vec.stat().st_size == 2 * 4 * look.DIM and len(rows.read_text().splitlines()) == 2
    look.append(folder, "s002.jpg", [1], [BOX], np.ones((1, look.DIM)))
    assert look.store(folder).row("s002.jpg", 1, BOX) == 2
    with pytest.raises(ValueError):
        look.append(folder, "s003.jpg", [1], [BOX], np.full((1, look.DIM), np.nan))


def test_cant_tell_and_several_merged_are_never_guessed(tmp_path):
    """Measured on the Mac, 2026-12-31: 0 of 24 such guesses were right."""
    folder = tmp_path / "p"
    fs = project(folder, [[("urchin", "fish"), ("urchin", "urchin")]] * 24)
    conn = database(folder)
    for what, want in (("merged", "urchin"), ("cant", "urchin"), ("no", "no")):
        q = phone.queue(folder, conn, fs)
        odd = [x for x in ids(q) if x[1] == 1][:20]
        phone.act(conn, folder, q, what, odd, odd)
        v = look.Voter(folder, conn, fs, CL)
        assert v.ask([look.store(folder).at[(fs[-1], 1)]], ["urchin"])[0] == want, what
        phone.undo(conn, folder)
    conn.close()


# --- suggested masks ----------------------------------------------------------------------------------------------

def test_a_suggested_mask_that_looks_like_another_class_goes_to_to_check_once(tmp_path):
    folder = tmp_path / "p"
    known = [[("urchin", "urchin"), ("anemone", "anemone")]] * look.KNOWN
    fs = project(folder, known + [[("urchin", "anemone"), ("urchin", "urchin")]] * 3)
    conn = database(folder)
    for f in fs[-3:]:
        state.auto_sort(conn, folder, f, [], [1, 2])
        from app.annotate import cleanup
        cleanup.write(folder, f, {}, [1, 2], True)
    assert look.move(folder, conn, fs, CL) == 0                       # nothing approved to compare with
    for f in fs[:-3]:
        state.keep(conn, folder, f, [1, 2])
    state.accept(conn, folder, fs[-1], CL, action="dataset")           # a dataset took it, nobody looked
    assert look.move(folder, conn, fs, CL) == 3
    kinds = {(m["file"], m["mask"]): m["kind"] for m in spotcheck.masks(folder, conn, fs, CL)[0]}
    assert [kinds[(f, m)] for f in fs[-3:] for m in (1, 2)] == ["to_check", "suggested"] * 3
    assert {x["file"] for x in phone.queue(folder, conn, fs)} == set(fs[-3:])           # the review has them
    assert state.undo(conn, fs[-3]) and look.move(folder, conn, fs, CL) == 0            # put back: it stays
    assert not conn.in_transaction
    conn.close()


def group_answered_then_moved(tmp_path):
    """Six stills with a group answered on mask 3 while masks 1 and 2 are suggested; mask 1 looks like an anemone."""
    from app.annotate import cleanup
    folder, n = tmp_path / "p", 6
    fs = project(folder, [[("urchin", "urchin"), ("anemone", "anemone")]] * look.KNOWN
                 + [[("urchin", "anemone"), ("urchin", "urchin"), ("urchin", "anemone")]] * n)
    conn = database(folder)
    for f in fs[:-n]:
        state.keep(conn, folder, f, [1, 2])
    for f in fs[-n:]:
        state.auto_sort(conn, folder, f, [], [1, 2])
        cleanup.write(folder, f, {}, [1, 2], True)
    rows = lambda: {f: state.mask_rows(conn, f) for f in fs}      # noqa: E731
    before, r = rows(), review(folder, conn, fs)
    q = ids(r["card"]["masks"])
    assert len(q) == n
    phone.act(conn, folder, r["left"], r["ask"]["yes"]["value"], q, q)
    return folder, conn, fs, q, before, rows


@pytest.mark.parametrize("moved", ["every still", "one still"])
def test_undo_takes_the_whole_group_back_after_review_moved_a_mask_on_its_stills(tmp_path, moved):
    """QC of PR 384: the move is the still's newest action, so Undo took back nothing, or half of the group."""
    folder, conn, fs, q, before, rows = group_answered_then_moved(tmp_path)
    if moved == "every still":
        assert look.move(folder, conn, fs, CL) == 6
    else:
        conn.execute("BEGIN")
        state.unsuggest(conn, {q[2][0]: [1]})
    off = {(f, 1) for f, _ in (q if moved == "every still" else q[2:3])}
    assert phone.answered(folder) == 6 and phone.undo(conn, folder) and phone.answered(folder) == 0
    want = {f: {i: r for i, r in ms.items() if (f, i) not in off} for f, ms in before.items()}
    assert rows() == want                                    # the answers are gone, the moved masks stay to check
    assert state.undo(conn, q[2][0]) and rows()[q[2][0]] == before[q[2][0]]      # Z on the label page still undoes the move
    conn.close()


def test_undo_of_a_single_answer_looks_past_a_move_too(tmp_path):
    folder, conn, fs, q, before, rows = group_answered_then_moved(tmp_path)
    assert phone.undo(conn, folder)
    phone.answer(conn, folder, *q[0], "no")
    assert look.move(folder, conn, fs, CL) == 6 and phone.undo(conn, folder) and q[0][1] not in rows()[q[0][0]]
    state.keep(conn, folder, q[0][0], [3])                   # the laptop acted since: not the phone's to take back
    assert not phone.undo(conn, folder)
    conn.close()


# --- the screens --------------------------------------------------------------------------------------------------

SCREENS = ("group", "odd ones", "one", "place", "place alone", "map")


@pytest.mark.parametrize("where", ["phone", "laptop"])
@pytest.mark.parametrize("screen", SCREENS)
def test_every_review_screen_has_the_same_answers(cu, tmp_path, where, screen):  # noqa: F811
    """Nick, 2026-12-31: the classes in their colors, then Partly covered, Several merged, Can't tell and None of these. A
    screen that leaves one out fails here."""
    import shutil
    client, folder = cu
    data = tmp_path / "mine"
    n = 1 if screen == "place alone" else 8
    project(data, [[("urchin", "urchin")]] * n, vectors="place" not in screen)
    for sub in ("sam_raw", "frames", "look"):
        shutil.rmtree(folder / sub, ignore_errors=True)
        if (data / sub).exists():
            shutil.copytree(data / sub, folder / sub)
    shutil.copy(data / classes.FILE_NAME, folder / classes.FILE_NAME)
    conn = database(folder)
    conn.execute("DELETE FROM frames")
    conn.executemany("INSERT INTO frames (file, video, status) VALUES (?, '', 'kept')", [(f"s{i:03d}.jpg",) for i in range(n)])
    conn.commit()
    every = [f"1:s{i:03d}.jpg" for i in range(n)]
    m, tok = TestClient(phone_server.make_app(folder.parent.parent)), phone.token(folder)
    send = {"odd ones": dict(what="yes:1", every=every, m=every[2:]), "one": dict(what="one", every=every, m=every)}.get(screen)
    if screen == "map":                 # Edit on a dot of the class map (D251)
        client.get("/p/p/annotate/cleanup/groups")                  # makes the groups
        head = {mobile.MOBILE: "1", mobile.BASE: "/a/" + "x" * 20} if where == "phone" else {}
        page = client.get("/p/p/annotate/cleanup/map/mask", params={"f": "s000.jpg", "m": 1}, headers=head).text
        assert (f'action="/m/{tok}/look"' in page) == (where == "phone")
    elif where == "phone":
        if send:
            m.post(f"/m/{tok}/card", data=send)
        page = m.get(f"/m/{tok}").text
    else:
        if send:
            client.post("/p/p/annotate/cleanup/groups", data=send)
        page = client.get("/p/p/annotate/cleanup/groups").text
    got = dict(re.findall(r'<button name="what" value="([^"]+)"[^>]*>(.*?)</button>', page, re.S))
    got = {k.split(":")[0] if k.startswith("partial") else k: v for k, v in got.items()}
    for key, name in phone.STANDARD:
        assert key in got and name.replace("'", "&#39;") in got[key], (key, got)
    for c in CL:
        assert f"yes:{c['id']}" in got and c["name"] in got[f"yes:{c['id']}"].lower(), c
        big = 'class="rv-yes' in page.split(f'value="yes:{c["id"]}"')[1][:60]
        assert big or f'class="cls" style="--c: {classes.colour(c["id"], CL)}' in page.split(f'value="yes:{c["id"]}"')[1][:60], c
    if screen == "map":
        page = client.post("/p/p/annotate/cleanup/map/mask", data={"f": "s000.jpg", "m": 1, "what": "yes:3"}, headers=head).text
        assert page.count('class="cls on"') == 1 and 'value="yes:3" class="cls on"' in page and "&amp;o=1" in page
        conn.close()
        return
    squares = {"odd ones": 2, "one": 1, "place alone": 1}.get(screen, 8)
    assert page.count('name="m"') == squares and ("Tap the odd ones" in page or "tap the odd ones" in page) == (squares > 1)
    if send:            # Undo shows the card again with what was chosen filled in (Nick, 2026-12-31)
        pick = {"every": every[:1], "m": every[:1], "what": "yes:3", "again": "1"}
        if where == "phone":
            m.post(f"/m/{tok}/card", data=pick)
            page = m.post(f"/m/{tok}/undo").text
        else:
            client.post("/p/p/annotate/cleanup/groups", data=pick)
            page = client.post("/p/p/annotate/cleanup/groups/undo").text
        assert page.count('class="cls on"') == 1 and 'value="yes:3" class="cls on"' in page
    assert "&amp;o=1" in page                              # the outline only: the tint hides the color
    conn.close()


def test_the_answers_do_what_they_say_from_the_laptop_and_undo_takes_them_back(tmp_path):
    folder = tmp_path / "p"
    fs = project(folder, [[("urchin", "urchin")]] * 6)
    conn = database(folder)
    for what, want in (("yes:1", (None, 0)), ("yes:3", (3, 0)), ("partial:1", (None, 0)), ("merged", (None, 1)), ("cant", (None, 1)),
                       ("no", (None, 1))):
        q = review(folder, conn, fs)["left"]
        phone.act(conn, folder, q, what, ids(q), ids(q))
        rows = [state.mask_rows(conn, f)[1] for f in fs]
        assert [(r["class_id"], r["deleted"]) for r in rows] == [want] * 6, what
        assert len(phone.to_fix(folder, conn)) == (6 if what.startswith("partial") else 0)
        assert len(phone.unclear(folder, conn)) == (6 if what in ("merged", "cant") else 0)
        assert phone.undo(conn, folder) and len(review(folder, conn, fs)["left"]) == 6
    conn.close()


def test_what_nobody_could_tell_teaches_no_empty_background(tmp_path):
    """From the Mac's look at the data: a mask answered Can't tell is off, so its place was trained on as background."""
    folder = tmp_path / "p"
    fs = project(folder, [[("urchin", "urchin"), ("urchin", "fish"), ("fish", "fish")]])
    conn = database(folder)
    q = phone.queue(folder, conn, fs)
    phone.act(conn, folder, q, "cant", [(fs[0], 2)], [(fs[0], 2)], True)
    phone.act(conn, folder, q, "no", [(fs[0], 3)], [(fs[0], 3)], True)
    phone.act(conn, folder, q, "yes:1", [(fs[0], 1)], [(fs[0], 1)], True)
    from app.annotate import missing
    assert missing.unlabeled(folder, conn) == {fs[0]: [BOX]} and writers
    conn.close()


def test_label_makes_the_vectors_and_review_opens_in_groups(tmp_path, monkeypatch):
    monkeypatch.setattr(look, "MODEL_HOOK", HOOK)
    client, folder = labeled(tmp_path, monkeypatch)
    assert wait_for(lambda: look.saved(folder), 40) and wait_for(lambda: idle(client), 20)
    words = text_of(client.get("/p/p/annotate/cleanup").text)
    assert "2 To check 1 group Review" in words
    r = client.post("/p/p/annotate/cleanup/look", data={"go": "review"}, follow_redirects=False)
    assert r.headers["location"].endswith("/annotate/cleanup/groups")
    page = client.get("/p/p/annotate/cleanup/groups").text
    assert "Review 0 / 1 · 2 masks left On phone urchin? 2 alike · tap the odd ones" in text_of(page)
    src = re.search(r'<img src="(/p/p/annotate/cleanup/crop/[^"]+)"', page)[1].replace("&amp;", "&")
    assert client.get(src).headers["content-type"] == "image/jpeg"
    before = (folder / "look_calls.txt").read_text()
    client.post("/p/p/annotate/label/run", data={"mode": "all", "i": "0", "sam": "1"})
    assert wait_for(lambda: "data-running" not in client.get("/p/p/annotate/label").text and idle(client), 60)
    assert (folder / "look_calls.txt").read_text() == before            # nothing new: the model is not even loaded


@pytest.mark.parametrize("hook", [HOOK, "tests.fake_look:Broken"])
def test_review_makes_the_vectors_of_a_project_labeled_before(cu, monkeypatch, hook):  # noqa: F811
    client, folder = cu
    monkeypatch.setattr(look, "MANY", 3)
    go = lambda: client.post("/p/p/annotate/cleanup/look", data={"go": "review"}, follow_redirects=False).headers["location"]  # noqa: E731
    assert go().endswith("/cleanup/groups")                              # no model on this laptop: by place, as before
    monkeypatch.setattr(look, "MODEL_HOOK", hook)
    client.get("/p/p/annotate/cleanup")
    client.get("/p/p/annotate/cleanup/groups")
    assert not (folder / "look").exists()                                # opening a page starts nothing
    m = TestClient(phone_server.make_app(folder.parent.parent))
    assert go().endswith("/cleanup")
    row = {"kind": "look", "state": "running", "project": str(folder), "eta_s": 232.0, "params": {"files": []}, "id": 99}
    with monkeypatch.context() as c:            # the first one takes minutes: said next to Review, on both screens
        c.setattr(look, "waits", lambda *a: row)
        for head in ({}, {mobile.MOBILE: "1", mobile.BASE: "/a/" + "x" * 20}):
            page = client.get("/p/p/annotate/cleanup", headers=head).text
            assert "To check Making look-alike groups first · ~4 min Review" in text_of(page) and "disabled>Review</button>" in page
    assert wait_for(lambda: idle(client), 40)
    assert go().endswith("/cleanup/groups")                              # also after it failed: never a loop
    assert bool(look.saved(folder)) == (hook == HOOK)
    page = text_of(m.get(f"/m/{phone.token(folder)}").text)
    assert ("alike" in page) == (hook == HOOK), page


def test_review_never_waits_behind_another_job(cu, monkeypatch):  # noqa: F811
    """QC, PR 385: jobs run one at a time in all projects, so a training run kept Review off for hours."""
    client, folder = cu
    monkeypatch.setattr(look, "MANY", 3)
    monkeypatch.setattr(look, "MODEL_HOOK", HOOK)
    rows = [{"id": 1, "kind": "train", "state": "running", "project": "/other", "params": {}}]

    class Jobs:
        def list(self):
            return rows[::-1]

        def submit(self, kind, params, project=None, **k):
            rows.append({"id": len(rows) + 1, "kind": kind, "state": "queued", "project": project, "params": params, "eta_s": None})
    jobs, conn = Jobs(), database(folder)
    fs = files(folder)
    go = lambda: look.start(folder, conn, fs, CL, jobs, review=True)  # noqa: E731
    assert go() is False and [r["kind"] for r in rows] == ["train", "look", "class_map"]      # queued, and Review goes on
    assert go() is False and len(rows) == 3                                                   # queued once
    assert class_map.behind(jobs, rows[2])
    rows[0]["state"] = "done"                                                                 # its turn: now it is quick
    assert go() is True and look.waits(jobs, folder) is rows[1] and not class_map.behind(jobs, rows[2])
    rows[1]["state"] = "running"
    assert go() is True
    rows[1]["state"] = "paused"
    assert go() is False and len(rows) == 3 and class_map.behind(jobs, rows[2])
    with monkeypatch.context() as c:
        c.setattr(look, "active", lambda *a: rows[1])
        for head in ({}, {mobile.MOBILE: "1", mobile.BASE: "/a/" + "x" * 20}):
            page = client.get("/p/p/annotate/cleanup", headers=head).text
            assert "Making look-alike" not in page and "disabled>Review</button>" not in page
    conn.close()


def test_undo_of_an_edit_on_the_map_fills_no_button_of_another_card(tmp_path, monkeypatch):
    client, folder = labeled(tmp_path, monkeypatch)
    m, tok = TestClient(phone_server.make_app(folder.parent.parent)), phone.token(folder)
    conn = database(folder)
    shown = {(x["file"], x["mask"]) for x in review(folder, conn, files(folder))["card"]["masks"]}
    key = next((f, i) for f in files(folder) for i in state.mask_rows(conn, f) if (f, i) not in shown)
    for undo in (lambda: client.post("/p/p/annotate/cleanup/groups/undo"), lambda: m.post(f"/m/{tok}/undo")):
        phone.edit(conn, folder, *key, "no")
        page = undo().text
        answers = re.findall(r'<button name="what"[^>]*>', page)
        assert len(answers) >= 5 and not [b for b in answers if ' on"' in b or '"on"' in b]
    conn.close()


def test_review_on_the_phone_goes_through_the_same_step(cu, monkeypatch):  # noqa: F811
    client, folder = cu
    m, tok = TestClient(phone_server.make_app(folder.parent.parent)), phone.token(folder)
    page = f"/a/{'x' * 20}/p/p/annotate/cleanup"
    r = m.post(f"/m/{tok}/look", data={"back": page}, follow_redirects=False)
    assert r.headers["location"] == f"/m/{tok}" and m.post("/m/wrong-token-000/look").status_code == 404
    monkeypatch.setattr(look, "start", lambda *a, **k: True)
    assert m.post(f"/m/{tok}/look", data={"back": page}, follow_redirects=False).headers["location"] == page
    for bad in ("https://example.com/", "//example.com/p/p/annotate/cleanup", ""):
        assert m.post(f"/m/{tok}/look", data={"back": bad}, follow_redirects=False).headers["location"] == f"/m/{tok}"
