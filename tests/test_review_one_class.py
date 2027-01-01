"""D254 (Nick, 2027-01-01: "a way to target a specific class for my review"): Review of one class, from its row on Clean up."""

import json
import shutil

import pytest
from fastapi.testclient import TestClient

from app.annotate import look, phone, phone_server
from app.sam import classes
from tests.test_annotate_cleanup import cu, database  # noqa: F401  (cu: the fixture)
from tests.test_annotate_media import text_of
from tests.test_look import CL, ids, project

STILLS = [[("urchin", "urchin"), ("fish", "fish")]] * 6          # mask 1 = urchin, mask 2 = fish


def fill(folder, n=6):
    """The fixture's project with these stills in it, in groups; its database, open."""
    made = folder.parent / "made"
    project(made, STILLS[:1] * n)
    for sub in ("sam_raw", "frames", "look"):
        shutil.rmtree(folder / sub, ignore_errors=True)
        shutil.copytree(made / sub, folder / sub)
    shutil.copy(made / classes.FILE_NAME, folder / classes.FILE_NAME)
    shutil.rmtree(made)
    conn = database(folder)
    conn.execute("DELETE FROM frames")
    conn.executemany("INSERT INTO frames (file, video, status) VALUES (?, '', 'kept')", [(f"s{i:03d}.jpg",) for i in range(n)])
    conn.commit()
    return conn


@pytest.mark.parametrize("vectors", [True, False])
def test_only_that_class_comes_and_the_groups_of_the_rest_are_kept(tmp_path, vectors):
    folder = tmp_path / "p"
    fs = project(folder, STILLS, vectors)
    conn = database(folder)
    every = phone.review(folder, conn, fs, CL)
    before = (folder / look.DIR / "groups.json").read_bytes() if vectors else None
    r = phone.review(folder, conn, fs, CL, "fish")
    assert (len(r["left"]), r["others"], every["others"]) == (6, 6, 0)
    assert sorted(x for c in r["coming"] for x in ids(c["masks"])) == sorted((f, 2) for f in fs)
    assert before is None or (folder / look.DIR / "groups.json").read_bytes() == before
    renamed = [{**c, "name": "rockfish"} if c["name"] == "fish" else c for c in CL]           # as Clean up counts it
    assert len(phone.review(folder, conn, fs, renamed, "rockfish")["left"]) == 6
    assert phone.review(folder, conn, fs, CL, "kelp")["card"] is None
    conn.close()


@pytest.mark.parametrize("where", ["phone", "laptop"])
def test_answers_and_undo_stay_in_the_class_until_it_is_done(cu, where):  # noqa: F811
    client, folder = cu
    conn = fill(folder)
    row = client.get("/p/p/annotate/cleanup").text
    assert 'aria-label="Review only fish"' in row and 'aria-label="Review only urchin"' in row
    if where == "phone":
        web, base = TestClient(phone_server.make_app(folder.parent.parent)), f"/m/{phone.token(folder)}"
        card, undo = base + "/card", base + "/undo"
        start = web.post(base + "/look", data={"c": "fish"})
    else:
        web, base = client, "/p/p/annotate/cleanup/groups"
        card, undo = base, base + "/undo"
        start = web.post("/p/p/annotate/cleanup/look", data={"c": "fish"})
    assert start.url.path == base and start.url.query == b"c=fish", start.url
    assert "6 left" in text_of(start.text) and "All classes" in start.text and ":s000.jpg" in start.text and "1:s000.jpg" not in start.text
    fish = [f"2:s{i:03d}.jpg" for i in range(6)]
    odd = web.post(card, data={"what": "yes:3", "every": fish, "m": fish[1:], "c": "fish"})     # one tapped out comes right back
    assert odd.url.query == b"c=fish" and odd.text.count('name="m"') == 1 and "1 left" in text_of(odd.text)
    done = web.post(card, data={"what": "yes:1", "every": fish[:1], "m": fish[:1], "again": "1", "c": "fish"})
    if where == "phone":
        assert "All fish reviewed" in text_of(done.text) and "All classes · 6" in text_of(done.text)
    else:
        assert done.url.path == "/p/p/annotate/cleanup"
    back = web.post(undo, data={"c": "fish"})
    assert back.url.params["c"] == "fish" and back.text.count('name="m"') == 1 and 'value="yes:1" class="cls on"' in back.text
    web.post(card, data={"what": "yes:1", "every": fish[:1], "m": fish[:1], "again": "1", "c": "fish"})
    shown = web.post(undo).text                    # All classes pressed first: the fish that came back is on the screen (QC, PR 387)
    assert 'value="2:s000.jpg"' in shown and 'value="yes:1" class="cls on"' in shown
    other = ["1:s000.jpg"]
    web.post(card, data={"what": "yes:1", "every": other, "m": other})
    assert "c" not in web.post(undo, data={"c": "fish"}).url.params           # another class's mask came back: all of them
    conn.close()


@pytest.mark.parametrize("vectors", [True, False])
def test_undo_shows_the_mask_that_came_back_first(tmp_path, vectors):
    folder = tmp_path / "p"
    fs = project(folder, STILLS, vectors)
    conn = database(folder)
    for m in (1, 2):
        assert (fs[3], m) in ids(phone.review(folder, conn, fs, CL, of=f"{m}:{fs[3]}")["card"]["masks"])
    conn.close()


def test_a_mask_of_a_renamed_class_takes_an_answer(tmp_path):
    """QC, PR 387: it refused every class without saying so, and came back for ever."""
    folder = tmp_path / "p"
    fs = project(folder, [[("fish", "fish")]])
    conn = database(folder)
    data = json.loads((folder / classes.FILE_NAME).read_text())
    data["classes"] = [{**c, "name": "rockfish", "prompts": ["rockfish"]} if c["name"] == "fish" else c for c in data["classes"]]
    (folder / classes.FILE_NAME).write_text(json.dumps(data))
    q = phone.queue(folder, conn, fs)
    phone.act(conn, folder, q, "yes:3", ids(q), ids(q))
    assert phone.queue(folder, conn, fs) == [] and phone.undo(conn, folder) and len(phone.queue(folder, conn, fs)) == 1
    conn.close()
