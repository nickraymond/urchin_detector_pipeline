"""Annotate, Clean up (sprint AN, D184): the rules (always, seconds) and the opt-in Pre-check, built to Nick's approved
mockup of 2026-12-15 with his Pre-check change of the same day; the page, Spot check and Blank scenes to his approved
pictures of 2026-12-29 (D215)."""

import json
import re
import sqlite3

import pytest
from PIL import Image

from app.annotate import cleanup, dataset, owl_stills, phone, phone_server, spotcheck
from app.review import state
from app.stages import label
from tests.test_annotate_label import files
from tests.test_annotate_media import text_of
from tests.test_app_skeleton import client_for
from tests.test_clips import wait_for

OWL = "tests.fake_owl:FakeOwlBoxes"
SAM = "tests.fake_sam:FakeBoxPredictor"
URCHIN = (200, 30, 200)


def yes(img, m, name):          # Pre-check's stand-in (cleanup.JUDGE_HOOK)
    return "yes"


def slow_yes(img, m, name):
    import time
    time.sleep(1.5)
    return "yes"


def mask(i, box, source="text"):
    return {"mask_id": i, "box": box, "source": source, "rle": {}}


def raw(**units):
    return {"width": 640, "height": 480,
            "units": {k: {"kind": "object", "masks": v} for k, v in units.items()}}


def test_the_rules_in_order():
    r = raw(urchin=[mask(1, [10, 10, 60, 60]), mask(2, [100, 100, 104, 140]), mask(3, [200, 10, 260, 60], "box")],
            anemone=[mask(4, [11, 11, 61, 61], "both"), mask(5, [300, 300, 360, 360], "box")],
            fish=[mask(6, [400, 10, 480, 60], "text"), mask(7, [400, 100, 480, 160], "box"),
                  mask(8, [400, 200, 480, 260], "box")],
            **{"sea star": [mask(9, [10, 300, 60, 350], "both")], "kelp": [mask(10, [500, 300, 560, 360], "box")]})
    mins = {"fish": (0.6, ["fish"])}
    boxes = [["fish", 0.7, [400 / 640, 100 / 480, 480 / 640, 160 / 480]],
             ["fish", 0.4, [400 / 640, 200 / 480, 480 / 640, 260 / 480]]]
    got = cleanup.sort_still(r, mins, boxes, {}, precheck=False)
    act = {i: (v["action"], v.get("rule")) for i, v in got.items()}
    assert act == {1: ("review", None), 2: ("reject", "tiny"), 3: ("review", None), 4: ("reject", "same_spot"),
                   5: ("reject", "anemone|box"), 6: ("reject", "fish|text"), 7: ("review", None),
                   8: ("reject", "gate|fish"), 9: ("accept", None), 10: ("review", None)}
    assert got[1]["why"] == "Pre-check off"
    on = cleanup.sort_still(r, mins, boxes, {}, precheck=True)
    assert on[1]["action"] == "pending" and on[3]["action"] == "review"
    assert cleanup.sort_still(r, mins, boxes, {1: "yes"}, True)[1]["action"] == "accept"
    assert cleanup.sort_still(r, mins, boxes, {1: "no"}, True)[1]["action"] == "review"
    assert cleanup.sort_still(r, mins, None, {}, False)[8]["action"] == "review"      # no OWL on the still: no gate
    names = {k: cleanup.rule_name(k, mins) for k in ("same_spot", "tiny", "fish|text", "gate|fish")}
    assert names == {"same_spot": "Anemone on urchin (same spot)", "tiny": "Tiny or edge-clipped masks",
                     "fish|text": "Bad fish groups", "gate|fish": "Fish below OWL 0.60"}


def test_pre_check_stays_on_this_laptop():
    with pytest.raises(ValueError, match="images never leave it"):
        cleanup.check_local("http://10.0.0.5:8080/v1")
    assert cleanup.parse_verdict('ok {"verdict": "YES"}') == "yes"


def labeled(tmp_path, monkeypatch):
    """(client, project folder) after Label's own run on two stills."""
    monkeypatch.setattr(phone_server, "START", False)
    monkeypatch.setattr(owl_stills, "MODEL_HOOK", OWL)
    monkeypatch.setattr(label, "PREDICTOR", SAM)
    data = tmp_path / "data"
    data.mkdir()
    cfg = tmp_path / "config.local.toml"
    cfg.write_text(f'video_roots = {json.dumps([str(tmp_path)])}\ndata_dir = "{data}"\n')
    client = client_for(cfg)
    client.post("/projects", data={"name": "p"})
    (tmp_path / "transect").mkdir()
    for i in range(2):
        im = Image.new("RGB", (320, 240), (90, 110, 100))
        im.paste(Image.new("RGB", (40, 40), URCHIN), (40 + 60 * i, 60))
        im.paste(Image.new("RGB", (6, 100), URCHIN), (250, 100))   # tiny: 6 px wide (600 px, over SAM's 500)
        im.save(tmp_path / "transect" / f"s{i}.jpg", quality=100, subsampling=0)
    client.post("/p/p/annotate/media/local/add", data={"path": str(tmp_path / "transect")})
    folder = data / "projects" / "p"
    client.post("/p/p/annotate/label/run", data={"mode": "all", "i": "0", "sam": "1"})
    assert wait_for(lambda: len(label.labeled_frames(folder, files(folder))) == 2, 90)
    assert wait_for(lambda: "data-running" not in client.get("/p/p/annotate/label").text, 30)
    return client, folder


@pytest.fixture
def cs(tmp_path, monkeypatch):
    return labeled(tmp_path, monkeypatch)


@pytest.fixture
def cu(tmp_path, monkeypatch):
    """The project before any sorting (four masks to check): Label's own sorting is taken back."""
    client, folder = labeled(tmp_path, monkeypatch)
    conn = database(folder)
    for f in files(folder):
        assert state.undo(conn, f)
        cleanup.path(folder, f).unlink()
    conn.close()
    return client, folder


def idle(client) -> bool:
    page = client.get("/p/p/annotate/cleanup").text
    return 'id="an-cu-note"' not in page and "Making look-alike groups" not in page


def database(folder):
    conn = sqlite3.connect(folder / "state.sqlite")
    conn.row_factory = sqlite3.Row
    return conn


def test_label_sorts_its_masks_and_clean_up_shows_what_is_left(cs):
    """D215: nothing to press. Label's own run took the two tiny masks off; the page counts the rest."""
    client, folder = cs
    words = text_of(client.get("/p/p/annotate/cleanup").text)
    assert words.startswith("Annotate 2 masks ✓ 01 Add media 2 stills")
    assert words.endswith("04 Clean up 2 to check 05 Dataset not made 2 Masks 0 Approved 0 Suggested 2 To check Review 0 Blank scenes "
                          "Class Masks Approved Suggested To check urchin 2 0 0 2 Total 2 0 0 2 ← Label Dataset →")
    conn = database(folder)
    f = files(folder)[0]
    assert [r["deleted"] for r in state.mask_rows(conn, f).values()] == [1]
    assert state.undo(conn, f)           # Undo on the label review page takes the clean-up back
    conn.close()
    assert "3 Masks 0 Approved 0 Suggested 3 To check" in text_of(client.get("/p/p/annotate/cleanup").text)


def test_opening_pages_or_labeling_again_never_sorts_a_still_twice(cs):
    client, folder = cs
    before = {f: cleanup.path(folder, f).stat().st_mtime_ns for f in files(folder)}
    log = database(folder).execute("SELECT count(*) FROM label_review_log").fetchone()[0]
    client.post("/p/p/annotate/label/run", data={"mode": "all", "i": "0", "sam": "1"})
    assert wait_for(lambda: "data-running" not in client.get("/p/p/annotate/label").text, 60)
    assert {f: cleanup.path(folder, f).stat().st_mtime_ns for f in files(folder)} == before
    assert database(folder).execute("SELECT count(*) FROM label_review_log").fetchone()[0] == log


def test_pre_check_is_on_advanced_and_its_yes_is_suggested(cs, monkeypatch):
    client, folder = cs
    monkeypatch.setattr(cleanup, "JUDGE_HOOK", "tests.test_annotate_cleanup:yes")
    page = client.get("/p/p/advanced").text
    assert 'action="/p/p/annotate/cleanup/run"' in page and "Pre-check" in page
    client.post("/p/p/annotate/cleanup/run", data={"precheck": "1"})
    assert wait_for(lambda: all((cleanup.read(folder, f) or {}).get("precheck") for f in files(folder)), 30)
    assert wait_for(lambda: idle(client), 30)
    words = text_of(client.get("/p/p/annotate/cleanup").text)
    assert "2 Masks 0 Approved 2 Suggested Spot check 0 To check 0 Blank scenes" in words
    assert "urchin 2 0 2 0" in words and "✓ 04" not in words      # the step being shown is not ticked


def put(folder, n: int, name: str = "urchin", cid: int = 1) -> list[str]:
    """A project folder of `n` stills with one suggested mask each, and one blank still."""
    from app import db
    (folder / "sam_raw").mkdir(parents=True)
    conn = db.connect(folder / "state.sqlite", create=True)
    out = []
    for i in range(n + 1):
        f = f"s{i:03d}.jpg"
        ms = [{"mask_id": 1, "class_id": cid, "score": .9, "box": [0, 0, 9, 9], "area": 81, "source": "text"}] if i < n else []
        (folder / "sam_raw" / f"{f}.json").write_text(json.dumps(
            {"format": 1, "frame": f, "width": 10, "height": 10, "units": {name: {"kind": "object", "masks": ms}}}))
        out.append(f)
    conn.close()
    return out


CL = [{"id": 1, "name": "urchin", "kind": "object", "prompts": ["urchin"]}]


def suggest(folder, conn, fs):
    """Clean up accepts mask 1 of every still, as a Pre-check yes does."""
    for f in fs:
        state.auto_sort(conn, folder, f, [], [1])
        cleanup.write(folder, f, {}, [1], True)


@pytest.mark.parametrize("n_wrong", [0, 1, 2])
def test_a_spot_check_approves_the_class_or_sends_the_rest_to_check(tmp_path, n_wrong):
    folder = tmp_path / "p"
    fs = put(folder, 120)
    conn = database(folder)
    suggest(folder, conn, fs[:-1])
    kinds = lambda: {k: spotcheck.summary(folder, conn, fs, CL)[k] for k in ("masks", *spotcheck.KINDS)}   # noqa: E731
    assert kinds() == {"masks": 120, "approved": 0, "suggested": 120, "to_check": 0}
    of = spotcheck.suggested(spotcheck.masks(folder, conn, fs, CL)[0])["urchin"]
    shown = spotcheck.sample("urchin", of)
    assert len(set(shown)) == 50 and shown == spotcheck.sample("urchin", of[::-1])        # the same after a reload
    with pytest.raises(state.ReviewError):
        spotcheck.finish(conn, folder, fs, CL, "urchin", shown[1:], [])     # not what the page has now: nothing changes
    assert kinds()["suggested"] == 120
    got = spotcheck.finish(conn, folder, fs, CL, "urchin", shown, shown[:n_wrong])
    assert got == {"passed": n_wrong < 2, "wrong": n_wrong, "rest": 70}
    rest = {"approved": 120 - n_wrong, "to_check": 0} if n_wrong < 2 else {"approved": 48, "to_check": 70}
    assert kinds() == {"masks": 120 - n_wrong, "suggested": 0, **rest}
    other = next(x for x in of if x not in shown)
    assert state.undo(conn, other[0])                               # one still at a time, as anywhere else
    assert kinds()["suggested"] == 1
    conn.close()


def test_a_dataset_does_not_approve_what_nobody_looked_at(tmp_path):
    folder = tmp_path / "p"
    fs = put(folder, 2)
    conn = database(folder)
    suggest(folder, conn, fs[:-1])
    state.accept(conn, folder, fs[0], CL, action="dataset")
    state.accept(conn, folder, fs[1], CL)
    assert [m["kind"] for m in spotcheck.masks(folder, conn, fs, CL)[0]] == ["suggested", "approved"]
    conn.close()


def test_a_failed_spot_check_reopens_stills_only_a_dataset_accepted(tmp_path):
    """QC PR 350: they were To check on the page but in no review, and went into the next dataset unchecked."""
    folder = tmp_path / "p"
    fs = put(folder, 120)
    conn = database(folder)
    conn.executemany("INSERT INTO frames (file, video, status) VALUES (?, '', 'kept')", [(f,) for f in fs])
    conn.commit()
    suggest(folder, conn, fs[:-1])
    for f in fs[:-1]:
        state.accept(conn, folder, f, CL, action="dataset")
    of = spotcheck.suggested(spotcheck.masks(folder, conn, fs, CL)[0])["urchin"]
    shown = spotcheck.sample("urchin", of)
    entered = next(f for f, _ in of if (f, 1) not in shown)
    state.set_all_checked(conn, entered, CL)                        # Enter on it: a person's answer
    assert spotcheck.summary(folder, conn, fs, CL)["approved"] == 1
    of = spotcheck.suggested(spotcheck.masks(folder, conn, fs, CL)[0])["urchin"]
    shown = spotcheck.sample("urchin", of)
    got = spotcheck.finish(conn, folder, fs, CL, "urchin", shown, shown[:2])
    assert got == {"passed": False, "wrong": 2, "rest": 69} and (entered, 1) not in shown
    back = {f for f, m in of if (f, m) not in shown}
    assert {m["file"] for m in spotcheck.masks(folder, conn, fs, CL)[0] if m["kind"] == "to_check"} == back
    assert {q["file"] for q in phone.queue(folder, conn, fs)} == back              # the review has them
    assert not back & set(dataset.included(folder, conn, fs, CL)) and entered in dataset.included(folder, conn, fs, CL)
    f = sorted(back)[0]
    state.undo(conn, f)                                             # Undo gives the accept back with the mask
    assert state.frame_state(conn, f)["accepted"] and spotcheck.summary(folder, conn, fs, CL)["suggested"] == 1
    conn.close()


def test_an_answer_given_while_a_spot_check_is_working_is_never_lost(tmp_path, monkeypatch):
    """QC PR 350: the masks were read before the write lock, so a class changed in between was erased."""
    folder = tmp_path / "p"
    fs = put(folder, 60)
    conn, other = database(folder), database(folder)
    other.execute("PRAGMA busy_timeout = 0")
    suggest(folder, conn, fs[:-1])
    of = spotcheck.suggested(spotcheck.masks(folder, conn, fs, CL)[0])["urchin"]
    shown, real, tried = spotcheck.sample("urchin", of), spotcheck.masks, []
    target = next(x for x in of if x not in shown)

    def read_then_answer(*a):
        got = real(*a)
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            state.keep(other, folder, target[0], [1])
        other.rollback()
        tried.append(1)
        return got
    monkeypatch.setattr(spotcheck, "masks", read_then_answer)
    spotcheck.finish(conn, folder, fs, CL, "urchin", shown, shown[:2])
    monkeypatch.setattr(spotcheck, "masks", real)
    assert tried and not conn.in_transaction
    state.keep(other, folder, target[0], [1])                       # it waited, then counts
    assert spotcheck.summary(folder, conn, fs, CL)["approved"] == 49
    with pytest.raises(state.ReviewError):
        spotcheck.finish(conn, folder, fs, CL, "urchin", shown, [])
    assert not conn.in_transaction                                  # a refused one lets go of the lock
    conn.close()
    other.close()


@pytest.mark.parametrize("action", ["dataset", "accept"])
def test_an_animal_on_an_accepted_blank_still_goes_to_fix(tmp_path, action):
    """QC PR 350: it was not under Fix and stayed in the dataset as blank. "accept" is also what Create dataset logged
    before D215."""
    folder = tmp_path / "p"
    fs = put(folder, 1)
    conn = database(folder)
    conn.executemany("INSERT INTO frames (file, video, status) VALUES (?, '', 'kept')", [(f,) for f in fs])
    conn.commit()
    state.accept(conn, folder, fs[1], CL, action=action)
    assert fs[1] in dataset.included(folder, conn, fs, CL)
    spotcheck.finish_blank(folder, conn, fs, CL, [fs[1]], [fs[1]])
    assert spotcheck.to_fix(folder, conn, fs) == [fs[1]] and fs[1] not in dataset.included(folder, conn, fs, CL)
    conn.close()


def test_blank_scenes_are_looked_through_once_and_an_animal_goes_to_fix(tmp_path):
    folder = tmp_path / "p"
    fs = put(folder, 2)
    conn = database(folder)
    state.delete(conn, folder, fs[0], [1])                          # its only mask was wrong: blank too
    s = spotcheck.summary(folder, conn, fs, CL)
    assert (s["blank"], s["blank_left"], s["to_check"]) == (2, 2, 1)
    spotcheck.finish_blank(folder, conn, fs, CL, [fs[0], fs[1], fs[2]], [fs[2]])        # fs[1] has a mask: ignored
    s = spotcheck.summary(folder, conn, fs, CL)
    assert (s["blank"], s["blank_left"]) == (1, 0) and spotcheck.to_fix(folder, conn, fs) == [fs[2]]
    assert spotcheck.read_blank(folder) == {"blank": {fs[0]}, "not_blank": {fs[2]}}
    from app.sam import add
    raw = json.loads((folder / "sam_raw" / f"{fs[2]}.json").read_text())
    raw["units"]["added"] = {"kind": "object", "added_by_hand": True, "masks": [
        {"mask_id": 9, "class_id": 1, "added_by_hand": True, "score": 1, "box": [0, 0, 5, 5]}]}
    (folder / "sam_raw" / f"{fs[2]}.json").write_text(json.dumps(raw))
    assert add and spotcheck.to_fix(folder, conn, fs) == []         # drawn: done, and it counts as approved
    assert spotcheck.summary(folder, conn, fs, CL)["approved"] == 1
    conn.close()


def test_the_spot_check_and_blank_pages_on_the_laptop_and_the_phone(cs, monkeypatch):
    client, folder = cs
    monkeypatch.setattr(cleanup, "JUDGE_HOOK", "tests.test_annotate_cleanup:yes")
    client.post("/p/p/annotate/cleanup/run", data={"precheck": "1"})
    assert wait_for(lambda: all((cleanup.read(folder, f) or {}).get("precheck") for f in files(folder)), 30)
    assert wait_for(lambda: idle(client), 30)
    page = client.get("/p/p/annotate/cleanup/spot").text
    assert "Spot check 2 of 2 urchin Tap the wrong ones ← Clean up 0 wrong Done" in text_of(page)
    shown = re.findall(r'name="shown" value="([^"]+)"', page)
    src = re.search(r'src="(/p/p/annotate/cleanup/crop/[^"]+)"', page)[1]
    assert client.get(src).headers["content-type"] == "image/jpeg"
    r = client.post("/p/p/annotate/cleanup/spot", data={"c": "urchin", "shown": shown[:1]}, follow_redirects=False)
    assert "error=" in r.headers["location"]
    r = client.post("/p/p/annotate/cleanup/spot", data={"c": "urchin", "shown": shown, "wrong": shown[:1]})
    words = text_of(r.text)
    assert "urchin: 1 wrong of 2. The rest approved. 1 Masks 1 Approved 0 Suggested 0 To check 1 Blank scenes Look through" in words
    page = client.get("/p/p/annotate/cleanup/blank").text
    assert "Blank scenes 1 Tap any with an animal ← Clean up 0 not blank Rest are blank" in text_of(page)
    f = re.search(r'name="shown" value="([^"]+)"', page)[1]
    client.post("/p/p/annotate/cleanup/blank", data={"shown": f, "wrong": f})
    assert "0 Blank scenes Class" in text_of(client.get("/p/p/annotate/cleanup").text)
    review = client.get("/p/p/annotate/cleanup/review").text
    assert "1 to fix Fix" in text_of(review)
    assert f'data-file="{f}"' in client.get("/p/p/labels?fix=1").text
    assert "Spot check" not in text_of(client.get("/p/p/annotate/cleanup/spot").text)       # none left: back to the page


def test_pre_check_refused_when_its_model_is_not_running(cu, monkeypatch):
    client, folder = cu
    monkeypatch.setattr(cleanup, "ENDPOINT", "http://127.0.0.1:9/v1")
    r = client.post("/p/p/annotate/cleanup/run", data={"precheck": "1"}, follow_redirects=False)
    assert "Gemma" in r.headers["location"] and "untick" in r.headers["location"]
    assert not any(cleanup.read(folder, f) for f in files(folder))


def test_an_undone_clean_up_stays_undone(cu):
    client, folder = cu
    client.post("/p/p/annotate/cleanup/run", data={})
    assert wait_for(lambda: idle(client), 30)
    conn = sqlite3.connect(folder / "state.sqlite")
    conn.row_factory = sqlite3.Row
    f = files(folder)[0]
    assert state.undo(conn, f)
    conn.close()
    client.post("/p/p/annotate/cleanup/run", data={})
    assert wait_for(lambda: idle(client), 30)
    conn = sqlite3.connect(folder / "state.sqlite")
    conn.row_factory = sqlite3.Row
    assert state.mask_rows(conn, f) == {}          # the person's to decide, not removed again
    conn.close()
    assert "3 To check" in text_of(client.get("/p/p/annotate/cleanup").text)


def test_an_anemone_on_any_urchin_is_the_same_spot():
    r = raw(urchin=[mask(1, [10, 10, 60, 60])],
            anemone=[mask(2, [11, 11, 61, 61], "both"), mask(3, [10, 10, 60, 61], "both")])
    got = cleanup.sort_still(r, {}, None, {}, False)
    assert got[2]["rule"] == got[3]["rule"] == "same_spot"


def test_while_pre_check_runs_the_page_shows_its_time_left(cu, monkeypatch):
    client, folder = cu
    monkeypatch.setattr(cleanup, "JUDGE_HOOK", "tests.test_annotate_cleanup:slow_yes")
    client.post("/p/p/annotate/cleanup/run", data={"precheck": "1"})
    assert wait_for(lambda: re.search(r"\d of 2 · ~\d+ s", text_of(client.get("/p/p/annotate/cleanup").text)), 20)
    assert wait_for(lambda: idle(client), 30)


def test_the_phone_block_and_the_phone_review(cu):
    from fastapi.testclient import TestClient
    client, folder = cu
    page = client.get("/p/p/annotate/cleanup/review").text
    tok = phone.token(folder)
    assert len(tok) >= 12 and f":{phone_server.PORT}/m/{tok}" in page and "<svg" in page
    words = text_of(page)
    assert re.search(r"Review on phone http://[\d.]+:8941/m/\S+ Review Copy link Review here instead", words)
    assert "Review 4 to check" in words
    data_dir = folder.parent.parent
    m = TestClient(phone_server.make_app(data_dir))
    assert m.get("/m/wrong-token-000").status_code == 404
    assert m.get("/p/p/annotate/cleanup").status_code == 404          # the phone server serves nothing else
    q = phone.queue(folder, None or __import__("app.db", fromlist=["db"]).connect(folder / "state.sqlite"), files(folder))
    assert len(q) == 4
    first = text_of(m.get(f"/m/{tok}").text)
    assert first.startswith("p 0 / 4 urchin? SAM 0.") and "Partly covered Several merged Can't tell None of these ← Clean up Undo" in first
    r = m.get(f"/m/{tok}/crop/{q[0]['file']}/{q[0]['mask']}.jpg?c=%23e0218a")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    m.post(f"/m/{tok}/answer", data={"file": q[0]["file"], "mask": q[0]["mask"], "what": "yes"})
    m.post(f"/m/{tok}/answer", data={"file": q[1]["file"], "mask": q[1]["mask"], "what": "no"})
    assert text_of(m.get(f"/m/{tok}").text).startswith("p 2 / 4")
    conn = sqlite3.connect(folder / "state.sqlite")
    conn.row_factory = sqlite3.Row
    assert state.mask_rows(conn, q[0]["file"])[q[0]["mask"]]["deleted"] == 0
    assert state.mask_rows(conn, q[1]["file"])[q[1]["mask"]]["deleted"] == 1
    conn.close()
    m.post(f"/m/{tok}/undo")
    assert text_of(m.get(f"/m/{tok}").text).startswith("p 1 / 4")
    words = text_of(client.get("/p/p/annotate/cleanup").text)
    assert "4 Masks 1 Approved 0 Suggested 3 To check" in words and "urchin 4 1 0 3" in words


def test_new_link_and_phone_undo_only_its_own_answer(cu):
    from fastapi.testclient import TestClient
    client, folder = cu
    client.get("/p/p/annotate/cleanup")
    old = phone.token(folder)
    client.post("/p/p/annotate/cleanup/run", data={})      # each clean-up gives a new link
    tok = phone.token(folder)
    assert tok != old and tok in client.get("/p/p/annotate/cleanup/review").text
    assert wait_for(lambda: idle(client), 30)
    m = TestClient(phone_server.make_app(folder.parent.parent))
    assert m.get(f"/m/{old}").status_code == 404
    conn = sqlite3.connect(folder / "state.sqlite")
    conn.row_factory = sqlite3.Row
    q = phone.queue(folder, conn, files(folder))
    m.post(f"/m/{tok}/answer", data={"file": q[0]["file"], "mask": q[0]["mask"], "what": "yes"})
    other = [x for x in q if x["file"] == q[0]["file"] and x["mask"] != q[0]["mask"]]
    if other:                                          # the laptop acts on the same still after the phone
        state.delete(conn, folder, other[0]["file"], [other[0]["mask"]])
        assert phone.undo(conn, folder) is False       # the phone's Undo leaves the laptop's action alone
    conn.close()


def test_a_missing_still_file_is_not_a_500(cu):
    client, folder = cu
    from app.stages import extract
    for f in files(folder):
        extract.find_file(folder, f).unlink()
    assert client.get("/p/p/annotate/label").status_code == 200


def test_listen_addresses_are_home_and_tailscale_only():
    for a in phone.listen_addresses():
        assert a != "0.0.0.0"


def test_the_phone_server_leaves_the_app_log_alone():
    import logging

    import uvicorn
    uvicorn.Config(lambda *a: None, log_level="info").configure_logging()       # the main server, as it starts
    access = logging.getLogger("uvicorn.access")
    before = (access.level, list(access.handlers), access.propagate, logging.getLogger("uvicorn.error").level)
    phone_server.config(phone_server.make_app(lambda: None)).configure_logging()
    phone_server.config(phone_server.make_app(lambda: None)).configure_logging()
    assert (access.level, list(access.handlers), access.propagate, logging.getLogger("uvicorn.error").level) == before
    assert access.handlers
    rec = lambda path: logging.LogRecord("uvicorn.access", 20, "", 0, '%s - "%s %s HTTP/%s" %d',  # noqa: E731
                                         ("1.2.3.4:5", "GET", path, "1.1", 200), None)
    assert not access.filter(rec("/m/secret-token")) and access.filter(rec("/p/p/annotate/media"))
    assert sum(isinstance(f, phone_server._HidePhoneLinks) for f in access.filters) == 1


def test_partly_covered_lists_the_still_to_fix_until_its_mask_is_gone(cu):
    """Nick, 2026-12-16: Partly covered keeps the mask, lists the still under Clean up's Fix, opens it in the label
    review (?fix=1 shows only those stills) and keeps it out of the dataset until the partial mask is deleted."""
    from fastapi.testclient import TestClient
    from app.annotate import dataset
    client, folder = cu
    client.get("/p/p/annotate/cleanup")
    tok = phone.token(folder)
    m = TestClient(phone_server.make_app(folder.parent.parent))
    conn = sqlite3.connect(folder / "state.sqlite")
    conn.row_factory = sqlite3.Row
    q = phone.queue(folder, conn, files(folder))
    a = q[0]
    m.post(f"/m/{tok}/answer", data={"file": a["file"], "mask": a["mask"], "what": "partial"})
    assert phone.to_fix(folder, conn) == {a["file"]: [a["mask"]]}
    assert state.mask_rows(conn, a["file"])[a["mask"]]["deleted"] == 0          # kept, and checked
    page = client.get("/p/p/annotate/cleanup/review").text
    assert "Review here instead 1 to fix Fix" in text_of(page) and 'href="/p/p/labels?fix=1"' in page
    fixing = client.get("/p/p/labels?fix=1").text
    others = [f for f in files(folder) if f != a["file"]]
    assert f'data-file="{a["file"]}"' in fixing and all(f'data-file="{f}"' not in fixing for f in others)
    data = __import__("app.sam.classes", fromlist=["x"]).read(folder)["data"]["classes"]
    assert a["file"] not in dataset.included(folder, conn, files(folder), data)
    state.delete(conn, folder, a["file"], [a["mask"]])                         # the box redrawn, the old mask deleted
    assert phone.to_fix(folder, conn) == {}
    conn.close()
    assert "to fix" not in text_of(client.get("/p/p/annotate/cleanup/review").text)
    m.post(f"/m/{tok}/answer", data={"file": q[1]["file"], "mask": q[1]["mask"], "what": "partial"})
    m.post(f"/m/{tok}/undo")
    conn = sqlite3.connect(folder / "state.sqlite")
    conn.row_factory = sqlite3.Row
    assert phone.to_fix(folder, conn) == {}
    m.post(f"/m/{tok}/answer", data={"file": q[1]["file"], "mask": q[1]["mask"], "what": "partial"})
    assert phone.to_fix(folder, conn) == {q[1]["file"]: [q[1]["mask"]]}
    state.accept(conn, folder, q[1]["file"], data,
                 tag_rest=next(c["id"] for c in data if c.get("sam_group") == "urchin"))                             # accepted = done (QC PR 329)
    assert phone.to_fix(folder, conn) == {}
    conn.close()


def test_cards_group_the_same_place_and_leave_the_rest_alone():
    def q(n, box, unit="ship", mask=1):
        return {"file": f"s{n:02d}.jpg", "mask": mask, "unit": unit, "box": box, "score": 0.9, "verdict": None}
    moored = [q(n, [100 + n, 100, 300 + n, 200]) for n in range(40)]            # drifts a pixel a still
    queue = sorted(moored + [q(3, [900, 900, 950, 950], mask=2), q(7, [10, 10, 40, 40], mask=2),
                             q(5, [100, 100, 300, 200], unit="buoy", mask=3)], key=lambda x: (x["file"], x["mask"]))
    cards = phone.cards(queue)
    assert [(c["kind"], len(c["masks"])) for c in cards] == [("place", 36), ("one", 1), ("one", 1), ("one", 1), ("place", 4)]
    assert {x["unit"] for x in cards[0]["masks"]} == {"ship"} and cards[2]["masks"][0]["unit"] == "buoy"
    assert [c["masks"][0]["file"] for c in cards[1:4]] == ["s03.jpg", "s05.jpg", "s07.jpg"]   # passing ships: each alone
    out = {("s00.jpg", 1), ("s03.jpg", 2)}                                     # tapped out: alone from then on
    cards = phone.cards(queue, out)
    assert [(c["kind"], len(c["masks"])) for c in cards] == [("one", 1), ("one", 1), ("place", 36), ("one", 1),
                                                             ("one", 1), ("place", 3)]
    assert phone._iou([0, 0, 10, 10], [5, 0, 15, 10]) == pytest.approx(1 / 3) and phone._iou([0, 0, 1, 1], [1, 1, 2, 2]) == 0


def test_a_grid_card_answers_the_rest_and_undo_takes_it_back_whole(cu):
    from fastapi.testclient import TestClient
    client, folder = cu
    tok = phone.token(folder)
    m = TestClient(phone_server.make_app(folder.parent.parent))
    conn = sqlite3.connect(folder / "state.sqlite")
    conn.row_factory = sqlite3.Row
    q = phone.queue(folder, conn, files(folder))
    cards = phone.cards(q)
    assert [c["kind"] for c in cards] == ["one", "place", "one"]      # the squares move, the thin bar stays put
    card = cards[1]["masks"]
    assert len(card) == 2 and card[0]["file"] != card[1]["file"]
    for c in (cards[0], cards[2]):                                     # the two single masks first, one by one
        phone.answer(conn, folder, c["masks"][0]["file"], c["masks"][0]["mask"], "yes")
    page = m.get(f"/m/{tok}").text
    assert page.count('name="m"') == 2 and page.count("&amp;s=480") == 2 and "One by one" in page
    r = m.get(f"/m/{tok}/crop/{card[0]['file']}/{card[0]['mask']}.jpg?s=200")
    assert r.status_code == 200 and max(Image.open(__import__("io").BytesIO(r.content)).size) == 200
    ids = [f"{x['mask']}:{x['file']}" for x in card]
    m.post(f"/m/{tok}/card", data={"what": "yes", "every": ids, "m": ids[1:]})   # the first square was tapped out
    assert state.mask_rows(conn, card[1]["file"])[card[1]["mask"]]["reviewed"] == 1
    assert card[0]["mask"] not in state.mask_rows(conn, card[0]["file"])
    assert phone.taken_out(folder) == {(card[0]["file"], card[0]["mask"])} and phone.answered(folder) == 3
    assert text_of(m.get(f"/m/{tok}").text).startswith("p 3 / 4 urchin? SAM 0.")   # the square taken out, alone
    m.post(f"/m/{tok}/card", data={"what": "yes", "every": ids, "m": ids})         # a second tap: nothing new
    assert phone.answered(folder) == 3
    m.post(f"/m/{tok}/undo")                                                       # the card is whole again
    assert card[1]["mask"] not in state.mask_rows(conn, card[1]["file"])
    assert phone.taken_out(folder) == set() and phone.answered(folder) == 2
    assert text_of(m.get(f"/m/{tok}").text).startswith("p 2 / 4 urchin? 2")
    m.post(f"/m/{tok}/card", data={"what": "no", "every": ids, "m": ids})
    assert [state.mask_rows(conn, x["file"])[x["mask"]]["deleted"] for x in card] == [1, 1]
    state.keep(conn, folder, card[1]["file"], [x["mask"] for x in q if x["file"] == card[1]["file"] and x not in card])
    m.post(f"/m/{tok}/undo")       # the laptop acted on one still since: that still stays, the other comes back
    assert card[0]["mask"] not in state.mask_rows(conn, card[0]["file"]) or \
        state.mask_rows(conn, card[1]["file"])[card[1]["mask"]]["deleted"] == 1
    assert m.post(f"/m/{tok}/card", data={"what": "merged", "every": ids, "m": ids}).status_code in (200, 303)
    conn.close()


def test_a_grid_card_can_go_to_the_fix_list_whole(cu):
    from fastapi.testclient import TestClient
    client, folder = cu
    tok = phone.token(folder)
    m = TestClient(phone_server.make_app(folder.parent.parent))
    conn = sqlite3.connect(folder / "state.sqlite")
    conn.row_factory = sqlite3.Row
    card = next(c for c in phone.cards(phone.queue(folder, conn, files(folder))) if c["kind"] == "place")["masks"]
    for x in phone.queue(folder, conn, files(folder)):
        if x not in card:
            phone.answer(conn, folder, x["file"], x["mask"], "yes")
    assert "Partly covered" in text_of(m.get(f"/m/{tok}").text)
    ids = [f"{x['mask']}:{x['file']}" for x in card]
    m.post(f"/m/{tok}/card", data={"what": "partial", "every": ids, "m": ids})
    assert [state.mask_rows(conn, x["file"])[x["mask"]]["deleted"] for x in card] == [0, 0]      # kept, to fix
    assert phone.to_fix(folder, conn) == {x["file"]: [x["mask"]] for x in card}
    words = text_of(m.get(f"/m/{tok}").text)       # the end: a check, and where the partly covered ones are fixed
    assert words.startswith("p 4 / 4 All reviewed 2 to fix · on the Mac: Clean up → Fix") and "<svg" in m.get(f"/m/{tok}").text
    m.post(f"/m/{tok}/undo")
    assert phone.to_fix(folder, conn) == {} and card[0]["mask"] not in state.mask_rows(conn, card[0]["file"])
    conn.close()


def test_the_end_of_the_phone_review_says_all_reviewed(cu):
    from fastapi.testclient import TestClient
    client, folder = cu
    tok = phone.token(folder)
    m = TestClient(phone_server.make_app(folder.parent.parent))
    conn = sqlite3.connect(folder / "state.sqlite")
    conn.row_factory = sqlite3.Row
    for x in phone.queue(folder, conn, files(folder)):
        phone.answer(conn, folder, x["file"], x["mask"], "yes")
    conn.close()
    assert text_of(m.get(f"/m/{tok}").text) == "p 4 / 4 All reviewed ← Clean up Undo"       # nothing to fix: no second line


def test_a_mask_inside_a_larger_one_of_its_class_gets_its_own_cards(tmp_path):
    import numpy as np
    from app.sam import results

    def m(i, x0, y0, x1, y1):
        a = np.zeros((100, 200), dtype=bool)
        a[y0:y1, x0:x1] = True
        rle = results.encode({"box": [x0, y0, x1, y1], "mask": a[y0:y1, x0:x1]}, 200, 100)
        return {"mask_id": i, "box": [x0, y0, x1, y1], "rle": rle, "score": 0.9, "source": "text"}
    raw_ = raw(ship=[m(1, 10, 10, 110, 60), m(2, 10, 40, 110, 60), m(3, 150, 10, 190, 30), m(4, 100, 50, 130, 70)],
               buoy=[m(5, 20, 45, 30, 55)])
    assert {mm["mask_id"] for _, mm in cleanup.object_masks(raw_)} == {1, 2, 3, 4, 5}
    assert phone.inside(tmp_path, "s.jpg", raw_) == {2}       # the hull under the whole ship; not the buoy, not 4

    def q(n, mask, box, inside):
        return {"file": f"s{n}.jpg", "mask": mask, "unit": "ship", "box": box, "inside": inside, "score": 0.9,
                "verdict": None}
    queue = [x for n in range(3) for x in (q(n, 1, [10, 10, 110, 60], False), q(n, 2, [10, 40, 110, 60], True))]
    cards = phone.cards(queue)
    assert [(c["kind"], c["inside"], [x["mask"] for x in c["masks"]]) for c in cards] == [
        ("place", False, [1, 1, 1]), ("place", True, [2, 2, 2])]


def test_a_partly_covered_mask_is_redrawn_on_the_phone(cu, monkeypatch):
    """Nick, 2026-12-20 (D198): box, new mask by SAM, Yes; the still leaves the fix list and Dataset takes it again."""
    from types import SimpleNamespace
    from fastapi.testclient import TestClient
    from app.annotate import dataset, phone_fix
    from app.jobctl import JobControl
    from app.sam import results
    client, folder = cu
    data_dir = folder.parent.parent
    monkeypatch.setattr(label, "ADD_PREDICTOR", "tests.fake_sam:FakeClickPredictor")
    jc = JobControl(data_dir / "fixjobs")
    jc.register(label.add_kind())
    tok = phone.token(folder)
    m = TestClient(phone_server.make_app(data_dir, lambda: jc))
    conn = sqlite3.connect(folder / "state.sqlite")
    conn.row_factory = sqlite3.Row
    q = phone.queue(folder, conn, files(folder))
    f, old, box = q[0]["file"], q[0]["mask"], q[0]["box"]
    phone.answer(conn, folder, f, old, "partial")
    for x in q[1:]:
        phone.answer(conn, folder, x["file"], x["mask"], "yes")
    assert f'href="/m/{tok}/fix">Fix · 1</a>' in m.get(f"/m/{tok}").text
    no_jobs = TestClient(phone_server.make_app(data_dir))
    assert "on the Mac: Clean up" in no_jobs.get(f"/m/{tok}").text                  # without SAM: as before
    assert "All reviewed" in no_jobs.get(f"/m/{tok}/fix").text
    page = m.get(f"/m/{tok}/fix").text
    assert "0 / 1" in page and "Next →" in page and f'data-box="{",".join(str(v) for v in box)}"' in page
    assert m.get(f"/m/{tok}/crop/{f}/{old}.jpg?wide=1").status_code == 200
    assert m.get("/m/wrong/fix").status_code == 404

    def post(f=f, old=old, **k):
        return m.post(f"/m/{tok}/fix", data={"file": f, "mask": old, **k})

    def lst():
        return phone_fix.listing(folder, conn, jc)

    def wide(b):
        return ",".join(str(v) for v in (b[0] - 8, b[1] - 8, b[2] + 8, b[3] + 8))
    post(what="box", box="5,5,6,6", class_id="1")
    assert lst()[0]["note"] == "Box too small"
    post(what="box", box=wide(box))
    assert lst()[0]["note"] == "Pick a type" and '<option value="1">purple urchin' in m.get(f"/m/{tok}/fix").text
    post(what="run")
    post(what="yes", every=f"{old}:{f}", m=f"{old}:{f}")                            # nothing drawn: nothing happens
    assert lst()[0]["state"] == "draw" and not jc.store.all()
    post(what="box", box=wide(box), class_id="1")
    assert lst()[0]["state"] == "boxed" and "1 boxes drawn" in m.get(f"/m/{tok}/fix").text and not jc.store.all()
    m.post(f"/m/{tok}/fix/undo")
    assert lst()[0]["state"] == "draw"
    assert ",".join(str(v) for v in lst()[0]["start"]) == wide(box)                 # his box is there again
    assert m.get(f"/m/{tok}/crop/{f}/{old}.jpg?wide=2").status_code == 200

    # three masks, the boxes drawn one by one, one run, one answer for all of them
    for x in q[1:3]:
        phone._append(folder, {"file": x["file"], "mask": x["mask"], "answer": "partial"})
    for x in q[:3]:
        post(x["file"], x["mask"], what="box", box=wide(x["box"]), class_id="1")
    assert {x["state"] for x in lst()} == {"boxed"}
    boom = SimpleNamespace(store=jc.store, submit=lambda *a, **k: 1 / 0)
    phone_fix.run(folder, conn, boom)
    assert {(x["state"], x["note"]) for x in lst()} == {("boxed", "App not running on the Mac")}
    assert len(phone_fix._read(folder)["done"]) == 3                                # what did not queue keeps its Undo
    post(what="run")
    assert len(jc.store.all()) == 1 and len({x["file"] for x in q[:3]}) == 2       # D208: one job, SAM loads once
    assert {it["frame"] for it in jc.store.all()[0]["params"]["items"]} == {x["file"] for x in q[:3]}
    wait_for(lambda: {x["state"] for x in lst()} == {"check"})
    new = {(x["file"], x["mask"]): x["new"] for x in lst()}
    assert len(set(new.items())) == 3 and "New masks" in m.get(f"/m/{tok}/fix").text
    assert all(m.get(f"/m/{tok}/crop/{k[0]}/{v}.jpg").status_code == 200 for k, v in new.items())
    every = [f"{x['mask']}:{x['file']}" for x in q[:3]]
    post(what="yes", every=every, m=every[:2])                                      # the third one tapped out
    for x in q[:3]:
        k = (x["file"], x["mask"])
        rows = state.mask_rows(conn, x["file"])
        kept, gone = (k[1], new[k]) if x is q[2] else (new[k], k[1])
        assert rows[gone]["deleted"] == 1 and not (rows.get(kept) or {}).get("deleted")
    assert [(x["file"], x["mask"], x["state"]) for x in lst()] == [(q[2]["file"], q[2]["mask"], "draw")]
    assert ",".join(str(v) for v in lst()[0]["start"]) == wide(q[2]["box"])
    m.post(f"/m/{tok}/fix/undo")
    assert {x["state"] for x in lst()} == {"check"} and len(lst()) == 3
    state.keep(conn, folder, f, [new[f, old]])
    post(what="yes", every=every, m=every[:2])
    state.keep(conn, folder, f, [new[f, old]])
    assert phone_fix.undo(folder, conn) is False                                    # the laptop acted on a still since
    post(q[2]["file"], q[2]["mask"], what="remove")
    assert phone.to_fix(folder, conn) == {} and "All fixed" in m.get(f"/m/{tok}/fix").text
    cl = __import__("app.sam.classes", fromlist=["x"]).read(folder)["data"]["classes"]
    for x in q[3:]:
        if x["unit"] == "urchin":
            state.set_class(conn, folder, x["file"], [x["mask"]], 1, cl)
    assert f in dataset.included(folder, conn, files(folder), cl)
    conn.close()


@pytest.mark.parametrize("card", [False, True])
def test_the_reviews_undo_leaves_a_fix_alone(cu, card):
    """QE PR 335: Partly covered and Fix act on the same mask; the review's Undo took the Fix back and left the old
    mask and the new one on one object."""
    from types import SimpleNamespace
    from app.annotate import phone_fix
    client, folder = cu
    conn = sqlite3.connect(folder / "state.sqlite")
    conn.row_factory = sqlite3.Row
    jobs = SimpleNamespace(store=SimpleNamespace(get=lambda i: None))
    q = phone.queue(folder, conn, files(folder))
    f, old = q[0]["file"], q[0]["mask"]
    if card:
        phone.answer_card(conn, folder, q, [(f, old)], [], "partial")
    else:
        phone.answer(conn, folder, f, old, "partial")
    phone_fix.one(folder, conn, jobs, f, old, "remove")
    assert phone.undo(conn, folder) is False and state.mask_rows(conn, f)[old]["deleted"] == 1
    assert phone_fix.undo(folder, conn) is True and phone.to_fix(folder, conn) == {f: [old]}
    assert phone.undo(conn, folder) is True and old not in state.mask_rows(conn, f)      # now the answer's own turn
    other = next(x for x in phone.queue(folder, conn, files(folder)))
    cl = __import__("app.sam.classes", fromlist=["x"]).read(folder)["data"]["classes"]
    for what in ("no", "cant", "merged", "yes", "other"):
        phone.answer(conn, folder, other["file"], other["mask"], what, next(c["id"] for c in cl if c["kind"] == "object"))
        assert phone.undo(conn, folder) is True, what
    conn.close()


def fingerprinted(folder, q, extra=(), ids={"urchin": 1, "anemone": 5}):      # noqa: B006
    """Fingerprints for the queue (D206), with SAM's class by id: the masks in `extra` ({(still, mask)}) look different from the rest."""
    import numpy as np
    rng = np.random.default_rng(0)
    e = np.array([[0.0, 1.0] if (x["file"], x["mask"]) in extra else [1.0, 0.0] for x in q]) + rng.normal(0, 0.01, (len(q), 2))
    (folder / "phone").mkdir(exist_ok=True)
    np.save(folder / "phone" / "fingerprints.npy", e.astype("float32"))
    (folder / "phone" / "fingerprints.json").write_text(json.dumps([[x["file"], x["mask"], ids[x["unit"]]] for x in q]))


def test_guess_cards_ask_about_the_answer_the_closest_masks_got(tmp_path):
    from app.annotate import guess
    q = [{"file": f"s{n:02d}.jpg", "mask": 1, "unit": "anemone" if n % 2 else "urchin", "box": [0, 0, 9, 9]} for n in range(60)]
    odd = {(x["file"], 1) for x in q[:20]}
    cl = [{"id": 1, "name": "urchin", "kind": "object"}, {"id": 5, "name": "anemone", "kind": "object"}]
    assert guess.cards(tmp_path, q, set(), [], cl, 36) is None                # no fingerprints: by place, as before
    fingerprinted(tmp_path, q, odd)
    assert guess.cards(tmp_path, q, set(), [], cl, 36) is None                # nothing answered yet
    lines = [{"file": "s00.jpg", "mask": 1, "answer": "no"}, {"file": "s21.jpg", "mask": 1, "answer": "other", "class_id": 1},
             {"file": "s22.jpg", "mask": 1, "answer": "yes"}, {"file": "s23.jpg", "mask": 1, "answer": "cant"},
             {"undo": True, "file": "s23.jpg", "mask": 1}]
    left = [x for x in q if x["file"] not in ("s00.jpg", "s21.jpg", "s22.jpg")]
    got = guess.cards(tmp_path, left, {("s30.jpg", 1)}, lines, cl, 36)
    assert got[0]["kind"] == "one" and got[0]["masks"][0]["file"] == "s30.jpg"      # taken out: alone, first
    assert [(c["kind"], c["guess"], len(c["masks"])) for c in got[1:]] == [("guess", "urchin", 36), ("one", "urchin", 1),
                                                                           ("guess", "no", 19)]
    assert {x["unit"] for x in got[1]["masks"]} == {"urchin", "anemone"}            # the guess, not SAM's class
    assert guess.cards(tmp_path, left, set(), lines, [dict(cl[0], sam_group="u"), cl[1]], 36) is None


def test_a_guess_card_can_change_the_class_and_undo_takes_it_back_whole(cu):
    from fastapi.testclient import TestClient
    from app.sam import classes
    client, folder = cu
    tok = phone.token(folder)
    cfg = classes.read(folder)["data"]
    flat = [{**{k: v for k, v in c.items() if k != "sam_group"}} for c in cfg["classes"]]
    flat = [dict(c, name="urchin") if c["name"] == "purple urchin" else c for c in flat]       # one urchin class
    (folder / classes.FILE_NAME).write_text(__import__("yaml").safe_dump({"settings": cfg["settings"], "classes": flat}))
    m = TestClient(phone_server.make_app(folder.parent.parent))
    conn = sqlite3.connect(folder / "state.sqlite")
    conn.row_factory = sqlite3.Row
    q = phone.queue(folder, conn, files(folder))
    assert len(q) == 4 and {x["unit"] for x in q} == {"urchin"}
    far = [{"file": "gone.jpg", "mask": n, "unit": "urchin"} for n in range(9)]     # looks like none of them
    fingerprinted(folder, q + far, {(x["file"], x["mask"]) for x in far})
    fish = next(c["id"] for c in flat if c["name"] == "fish")
    phone.answer(conn, folder, q[0]["file"], q[0]["mask"], "other", fish)       # the pool: one mask, a fish
    rest = q[1:]
    words = text_of(m.get(f"/m/{tok}").text)
    assert words.startswith("p 1 / 4 fish? 3 alike Tap the odd ones") and "✓ Fish · 3 urchin" in words
    ids = [f"{x['mask']}:{x['file']}" for x in rest]
    row = lambda x: state.mask_rows(conn, x["file"]).get(x["mask"])      # noqa: E731
    for what, want in ((f"yes:{fish}", (fish, 0)), (f"partial:{fish}", (fish, 0)), ("no", (None, 1)), ("cant", (None, 1)),
                       ("yes:1", (None, 0))):
        m.post(f"/m/{tok}/card", data={"what": what, "every": ids, "m": ids})
        assert [(row(x)["class_id"], row(x)["deleted"]) for x in rest] == [want] * 3, what
        assert phone.answered(folder) == 4 and sum(map(len, phone.to_fix(folder, conn).values())) == (3 if "partial" in what else 0)
        m.post(f"/m/{tok}/undo")
        assert [row(x) for x in rest] == [None] * 3 and phone.answered(folder) == 1, what
    m.post(f"/m/{tok}/card", data={"what": "yes:99", "every": ids, "m": ids})    # no such class: nothing happens
    assert phone.answered(folder) == 1
    m.post(f"/m/{tok}/card", data={"what": f"yes:{fish}", "every": ids, "m": ids[1:]})     # the first one tapped out
    page = m.get(f"/m/{tok}").text
    assert text_of(page).startswith("p 3 / 4 fish? SAM") and f'value="yes:{fish}" class="rv-yes' in page
    m.post(f"/m/{tok}/answer", data={"file": rest[0]["file"], "mask": rest[0]["mask"], "what": f"partial:{fish}"})
    assert row(rest[0])["class_id"] == fish and sum(map(len, phone.to_fix(folder, conn).values())) == 1
    m.post(f"/m/{tok}/undo")
    assert row(rest[0]) is None and phone.answered(folder) == 3
    conn.close()


@pytest.mark.parametrize("change", ["rename", "remove"])
def test_a_renamed_or_removed_class_never_mixes_on_a_guess_card(cu, change):
    """QC, PR 344: a card asked "urchin?" and held masks guessed as a class since renamed or removed."""
    from fastapi.testclient import TestClient
    from app.annotate import guess
    from app.sam import classes, results
    client, folder = cu
    cfg = classes.read(folder)["data"]
    flat = [{k: v for k, v in c.items() if k != "sam_group"} for c in cfg["classes"] if c["name"] in ("purple urchin", "sea star")]
    flat = [dict(c, name="urchin") if c["name"] == "purple urchin" else c for c in flat]
    (folder / classes.FILE_NAME).write_text(__import__("yaml").safe_dump({"settings": cfg["settings"], "classes": flat}))
    fs = files(folder)
    box = [10, 10, 50, 50]
    rle = results.encode({"box": box, "mask": [[1] * 40] * 40}, 320, 240)
    for f in fs:                 # 12 urchins and 12 sea stars a still, as SAM saves them
        d = results.read(folder, f)
        d["units"] = {n: {"kind": "object", "settings": {}, "classes": {str(c): n}, "masks": [
            {"mask_id": k + i, "box": box, "score": 0.9, "area": 1600, "rle": rle, "class_id": c} for i in range(12)]}
            for n, c, k in (("urchin", 1, 100), ("sea star", 3, 200))}
        d["next_mask_id"] = 300
        results._atomic(results.raw_path(folder, f), d)
    conn = sqlite3.connect(folder / "state.sqlite")
    conn.row_factory = sqlite3.Row
    q = phone.queue(folder, conn, fs)
    assert len(q) == 48
    fingerprinted(folder, q, {(x["file"], x["mask"]) for x in q if x["unit"] == "sea star"}, {"urchin": 1, "sea star": 3})
    phone.answer(conn, folder, fs[0], 100, "yes")
    phone.answer(conn, folder, fs[0], 200, "yes")
    now = [dict(c, name="starfish") if c["id"] == 3 else c for c in flat] if change == "rename" else flat[:1]
    assert client.post("/p/p/annotate/label/classes", json={"classes": now}).json() == {}
    cl = classes.read(folder)["data"]["classes"]
    names = {c["name"] for c in cl}
    made = phone.next_cards(folder, phone.queue(folder, conn, fs), cl)
    seen = [c for c in made if c.get("guess")]
    assert seen and all(c["guess"] in names or c["guess"] in guess.REMOVE for c in seen)
    if change == "rename":
        assert {(c["guess"], x["unit"]) for c in made for x in c["masks"]} == {("urchin", "urchin"), ("starfish", "starfish")}
    m = TestClient(phone_server.make_app(folder.parent.parent))
    tok, asked = phone.token(folder), 0
    while (left := phone.queue(folder, conn, fs)) and asked < 60:      # every card: the page asks what the card holds
        card, asked = phone.next_cards(folder, left, cl)[0], asked + 1
        page = m.get(f"/m/{tok}").text
        assert f"{card.get('guess') or card['masks'][0]['unit']}?" in text_of(page)
        if not card.get("guess"):
            assert len({x["unit"] for x in card["masks"]}) == 1
        phone.answer_card(conn, folder, left, [(x["file"], x["mask"]) for x in card["masks"]], [], "yes",
                          next((c["id"] for c in cl if c["name"] == card.get("guess")), None))
    assert not left
    conn.close()


def test_fingerprint_files_that_do_not_match_fall_back_to_cards_by_place(tmp_path):
    from app.annotate import guess
    q = [{"file": "a.jpg", "mask": n, "unit": "urchin", "box": [0, 0, 9, 9]} for n in range(3)]
    fingerprinted(tmp_path, q)
    (tmp_path / "phone" / "fingerprints.json").write_text(json.dumps([["a.jpg", 0, 1]]))
    assert guess.load(tmp_path) is None


def test_suggested_boxes_follow_his_newest_box(cu, monkeypatch):
    """D207 (Nick, 2026-12-23: "does it update as I make new selections"): a mask to draw opens with his box on the
    most similar one; every new box he draws counts; Use all takes them in one Undo step; Run still sends them."""
    from fastapi.testclient import TestClient
    from app.annotate import phone_fix
    from app.jobctl import JobControl
    assert phone_fix.suggest([0, 0, 10, 10], [{"mask": [50, 50, 60, 60], "box": [40, 40, 70, 70]}]) is None
    assert phone_fix.suggest([0, 0, 10, 10], [{"mask": [1, 0, 11, 10], "box": [2, -5, 9, 12]}]) == [0, -5, 10, 12]
    client, folder = cu
    data_dir = folder.parent.parent
    monkeypatch.setattr(label, "ADD_PREDICTOR", "tests.fake_sam:FakeClickPredictor")
    monkeypatch.setattr(phone_fix, "SUGGEST_IOU", 0.0)          # the fixture's masks sit apart: any box is "similar"
    jc = JobControl(data_dir / "fixjobs")
    jc.register(label.add_kind())
    tok = phone.token(folder)
    m = TestClient(phone_server.make_app(data_dir, lambda: jc))
    conn = sqlite3.connect(folder / "state.sqlite")
    conn.row_factory = sqlite3.Row
    q = phone.queue(folder, conn, files(folder))[:3]
    cl = __import__("app.sam.classes", fromlist=["x"]).read(folder)["data"]["classes"]
    for x in phone.queue(folder, conn, files(folder)):
        phone.answer(conn, folder, x["file"], x["mask"], "partial" if x in q else "yes")
        if x in q:
            state.set_class(conn, folder, x["file"], [x["mask"]], 1, cl)      # a type known, as a ship's

    def lst():
        return {(x["file"], x["mask"]): x for x in phone_fix.listing(folder, conn, jc)}

    def wide(b, d=8):
        return [b[0] - d, b[1] - d, b[2] + d, b[3] + d]
    assert not any(x["suggested"] for x in lst().values())               # nothing drawn yet
    a, b, c = (lst()[x["file"], x["mask"]] for x in q)
    m.post(f"/m/{tok}/fix", data={"file": a["file"], "mask": a["mask"], "what": "box", "box": ",".join(map(str, wide(a["box"])))})
    assert lst()[b["file"], b["mask"]]["suggested"] and lst()[b["file"], b["mask"]]["start"] != b["box"]
    first = lst()[b["file"], b["mask"]]["start"]
    m.post(f"/m/{tok}/fix", data={"file": b["file"], "mask": b["mask"], "what": "box", "box": ",".join(map(str, wide(b["box"], 30)))})
    assert lst()[c["file"], c["mask"]]["start"] != first or b["box"] == a["box"]     # his newer box counts
    assert lst()[c["file"], c["mask"]]["suggested"]
    m.post(f"/m/{tok}/fix/undo")                                          # b's box taken back: it suggests nothing
    assert phone_fix._read(folder)["drawn"].keys() == {f"{a['mask']}:{a['file']}"}
    assert lst()[b["file"], b["mask"]]["start"] == wide(b["box"], 30)      # his own box opens again, not a guess
    assert "Use all · 1" in m.get(f"/m/{tok}/fix").text
    real = phone_fix.suggest
    phone_fix.suggest = lambda mb, dr: [0, 0, 2, 2]               # a guess SAM would refuse is not counted (QC PR 345)
    try:
        assert "Use all" not in m.get(f"/m/{tok}/fix").text
    finally:
        phone_fix.suggest = real
    moved = wide(c["box"], 3)                     # QC PR 345: the box he is moving on screen is kept, not the guess
    m.post(f"/m/{tok}/fix", data={"what": "all", "file": c["file"], "mask": c["mask"], "box": ",".join(map(str, moved))})
    assert phone_fix._read(folder)["items"][f"{c['mask']}:{c['file']}"]["box"] == moved
    assert not phone_fix._read(folder)["drawn"][f"{c['mask']}:{c['file']}"].get("auto")
    m.post(f"/m/{tok}/fix/undo")
    assert lst()[c["file"], c["mask"]]["state"] == "draw"
    d = phone_fix._read(folder)
    d["items"][f"{c['mask']}:{c['file']}"] = {"later": 0, "last": [1, 1, 9, 9], "suggested_from": "x"}
    phone_fix._write(folder, d)                                   # the stopgap's box of 2026-12-23 is no box of his
    assert lst()[c["file"], c["mask"]]["suggested"] and lst()[c["file"], c["mask"]]["start"] != [1, 1, 9, 9]
    m.post(f"/m/{tok}/fix", data={"what": "all", "file": c["file"], "mask": c["mask"],
                                  "box": ",".join(map(str, lst()[c["file"], c["mask"]]["start"]))})
    assert lst()[c["file"], c["mask"]]["state"] == "boxed" and lst()[b["file"], b["mask"]]["state"] == "draw"
    assert phone_fix._read(folder)["drawn"][f"{c['mask']}:{c['file']}"]["auto"]
    m.post(f"/m/{tok}/fix/undo")                                          # Use all comes back as one step
    assert lst()[c["file"], c["mask"]]["state"] == "draw" and lst()[c["file"], c["mask"]]["suggested"]
    m.post(f"/m/{tok}/fix", data={"what": "all"})
    m.post(f"/m/{tok}/fix", data={"what": "run"})
    wait_for(lambda: {x["state"] for k, x in lst().items() if k != (b["file"], b["mask"])} == {"check"})
    conn.close()


def test_boxes_a_stopped_sam_run_never_reached_go_back_to_run(cu, monkeypatch):
    """QC PR 346: one job holds every box, so a cancel, a crash of the app or SAM failing on one still sends the
    boxes it never reached back to "boxed" (one Run picks them up, his boxes kept), not back to draw. A still that
    cannot be opened goes back to draw with a note. An interrupted run is ended when its boxes are run again."""
    from types import SimpleNamespace
    from app.annotate import phone_fix
    from app.jobctl import JobControl
    client, folder = cu
    jc = JobControl(folder.parent.parent / "fixjobs")
    conn = sqlite3.connect(folder / "state.sqlite")
    conn.row_factory = sqlite3.Row
    q = phone.queue(folder, conn, files(folder))[:3]
    for x in q:
        phone.answer(conn, folder, x["file"], x["mask"], "partial")
    boxes = {}
    for x in q:
        b = [x["box"][0] - 8, x["box"][1] - 8, x["box"][2] + 8, x["box"][3] + 8]
        boxes[x["file"], x["mask"]] = b
        phone_fix.one(folder, conn, jc, x["file"], x["mask"], "box", b, class_id=1)
    sent = []
    jobs = SimpleNamespace(store=jc.store, cancel=jc.cancel,
                           submit=lambda kind, params, project=None: sent.append(params) or jc.store.add(kind, params, project))

    def lst():
        return {(x["file"], x["mask"]): (x["state"], x["note"]) for x in phone_fix.listing(folder, conn, jobs)}
    phone_fix.run(folder, conn, jobs)
    jid = jc.store.all()[0]["id"]
    order = [next(k for k, b in boxes.items() if k[0] == it["frame"] and list(b) == list(it["box"]))
             for it in sent[0]["items"]]                                # the job's own order
    jc.store.update(jid, state="cancelled", done=1, total=3)        # cancelled after the first box, no mask for it
    st = lst()
    assert st[order[0]] == ("draw", "SAM stopped") and {st[k] for k in order[1:]} == {("boxed", "SAM stopped")}
    jc.store.update(jid, state="done", done=3, total=3, warnings=[f"cannot open {order[1][0]}: broken"])
    st = lst()
    assert all(st[k] == ("draw", "Still could not be opened") for k in order if k[0] == order[1][0])
    jc.store.update(jid, state="error", done=3, warnings=[f"SAM failed on {order[2][0]}: RuntimeError: MPS"])
    assert all(lst()[k] == ("boxed", "SAM stopped") for k in order if k[0] == order[2][0])
    jc.store.update(jid, state="interrupted", done=0, warnings=[])     # the app quit mid-run
    assert {v for v in lst().values()} == {("boxed", "SAM stopped")} and phone_fix.progress(folder, jobs) is None
    phone_fix.run(folder, conn, jobs)                                   # one Run takes all three again
    assert len(sent) == 2 and jc.store.get(jid)["state"] == "cancelled"
    assert sorted(map(tuple, (it["box"] for it in sent[1]["items"]))) == sorted(map(tuple, boxes.values()))
    assert {it["class_id"] for it in sent[1]["items"]} == {1}
    assert {v for v in lst().values()} == {("wait", "")}
    jc.close()


def test_the_fix_pages_sam_step_shows_the_job_bars_progress(tmp_path):
    """D208 (Nick, 2026-12-23: "I do not see a status bar or time estimate"): done / total boxes, a bar and the job
    bar's own time left, over every job of the run."""
    from types import SimpleNamespace
    from app.annotate import phone_fix
    (tmp_path / "phone").mkdir()
    (tmp_path / "phone" / "fix.json").write_text(json.dumps({"items": {
        "1:a.jpg": {"job": 7, "i": 0}, "2:b.jpg": {"job": 7, "i": 1}, "3:c.jpg": {"job": 8, "i": 0}}, "done": []}))
    rows = {7: {"state": "running", "done": 30, "total": 100, "eta_s": 150}, 8: {"state": "done", "done": 5, "total": 5}}
    jobs = SimpleNamespace(store=SimpleNamespace(get=rows.get))
    assert phone_fix.progress(tmp_path, jobs) == {"done": 30, "total": 100, "percent": 30.0, "eta_s": 150, "queued": False}
    rows[7] = {"state": "queued", "done": 0, "total": 100}
    assert phone_fix.progress(tmp_path, jobs)["queued"]
    rows[7]["state"] = "done"
    assert phone_fix.progress(tmp_path, jobs) is None
    assert phone_server.TEMPLATES.env.globals["minutes"](150) == "3 min"
