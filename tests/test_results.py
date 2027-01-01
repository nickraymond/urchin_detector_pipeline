"""Results (D264; Nick, 2027-01-01: "This needs to be an effective tool for reviewing how the model did not perform well"): a
trained model's finds on its Validate stills next to the labels, the map, the review in groups and one at a time."""

import json
import re
import subprocess
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from app import db
from app.annotate import look, missing, phone, phone_server
from app.evaluate import run as evaluate_run
from app.modelresults import act, find, match, store
from app.review import state
from app.sam import results
from app.stages import label
from app.studio import plot
from app.studio import score as studio_score
from app.train import models
from app.web import mobile
from tests import results_fixture as rf
from tests.test_clips import wait_for
from tests.test_models_browser import served
from tests.test_phone_card_fit_browser import _have_playwright
from tests.test_preview import make_project

PHONE = {"x-urchin-mobile": "1", "x-urchin-base": "/a/testtoken1234"}


def start(tmp_path, monkeypatch, kind="instance", **kw):
    monkeypatch.setattr(phone_server, "START", False)
    monkeypatch.setattr(find, "PREDICTOR", "tests.results_fixture:" + ("Finder" if kind == "instance" else "Boxes"))
    monkeypatch.setattr(look, "MODEL_HOOK", "tests.results_fixture:Look")
    monkeypatch.setattr(studio_score, "queue", lambda *a, **k: "")          # the evaluation is not what is tested here
    client, folder = make_project(tmp_path, 1)
    client.folder = folder
    return client, folder, rf.project(folder, kind, **kw)


def made(client, mid):
    r = client.post("/p/p/studio/results/make", data={"model": mid}, follow_redirects=False)
    assert r.status_code == 303 and "error" not in r.headers["location"], r.headers
    assert wait_for(lambda: 'id="rs"' in client.get(f"/p/p/studio/results?model={mid}").text, 60)
    jobs = jobs_of(client, client.folder)
    assert wait_for(lambda: not any(j["kind"] == "results_map" and j["state"] in act.OPEN for j in jobs.list()), 20)     # its worker ends after the page is there


@pytest.fixture
def done(tmp_path, monkeypatch):
    client, folder, mid = start(tmp_path, monkeypatch)
    made(client, mid)
    rdir = next((folder / "models" / mid / "results").iterdir())
    conn = db.connect(folder / "state.sqlite")
    yield client, folder, mid, rdir, conn
    conn.close()


def kinds(folder, conn, rdir):
    return store.counts(store.now(folder, conn, rdir), {1: "purple urchin", 3: "sea star"})


def post(client, mid, **data):
    return client.post("/p/p/studio/results/review", data={"model": mid, **data}, follow_redirects=False)


# --- matching -----------------------------------------------------------------------------------------------------

def thing(cls, box, score=None, mask=None):
    return {"class": cls, "box": box, "mask": mask, **({"score": score} if score is not None else {})}


def test_a_find_takes_its_own_class_first_then_any_and_what_says_nothing_is_left_out():
    a, b = [0, 0, 100, 100], [200, 0, 300, 100]
    labels = [thing(1, a), thing(2, [10, 0, 110, 100]), thing(1, b), thing(7, [400, 0, 500, 100]), thing(None, [400, 200, 500, 300])]
    finds = [thing(2, a, .9), thing(1, [5, 0, 105, 100], .8), thing(1, [2, 0, 102, 100], .5),          # the third is a double
             thing(2, b, .7), thing(1, [400, 0, 500, 100], .9), thing(1, [400, 200, 500, 300], .9),      # a class it does not know; no type yet
             thing(1, [600, 0, 700, 100], .6), thing(2, [800, 0, 900, 100], .6)]                         # left out of training; really extra
    got = match.pairs(finds, labels, {1, 2}, [[590, 0, 660, 100]])
    assert sorted(((x or {}).get("class"), (f or {}).get("class"), (f or {}).get("score")) for x, f in got if x) == [(1, 1, .8), (1, 2, .7), (2, 2, .9)]
    assert [(x, f["box"][0]) for x, f in got if x is None] == [(None, 800)]
    assert match.pairs([], labels, {1, 2}, []) == [(labels[0], None), (labels[1], None), (labels[2], None)]


def test_overlap_is_of_the_outlines_and_a_mask_comes_back_at_the_stills_size():
    m = np.zeros((40, 40), bool)
    m[:20] = True
    low = ~m
    assert match.overlap(([0, 0, 40, 40], m), ([0, 0, 40, 40], low)) == 0 and match.overlap(([0, 0, 40, 40], None), ([0, 0, 40, 40], low)) == 1
    line = {"size": [320, 240], "masks": [find.packed((10, 20, np.ones((30, 40), bool))), None]}
    box, a = match.native(line, 0, 640, 480)
    assert box == [20, 40, 100, 100] and a.shape == (60, 80) and a.all() and match.native(line, 1, 640, 480) is None
    assert (find.unpacked(find.packed((0, 0, m))) == m).all()


# --- made by the app ----------------------------------------------------------------------------------------------

def test_from_models_to_the_map_and_back(tmp_path, monkeypatch):
    client, folder, mid = start(tmp_path, monkeypatch)
    link = f"/p/p/studio/results?model={mid}"
    assert f'href="{link}">Results</a>' in client.get("/p/p/studio/models").text
    page = client.get(link).text
    assert "Make results" in page and "← Models" in page and 'href="/p/p/studio/models"' in page
    small = client.get(link, headers=PHONE).text
    assert "Make results" in small and 'href="/a/testtoken1234/p/p/studio/models"' in small
    assert client.get(f"/p/p/studio/results/review?model={mid}", follow_redirects=False).headers["location"] == link
    made(client, mid)
    for h in ({}, PHONE):
        page = client.get(link, headers=h).text
        assert "4 stills" in page and "Review 12" in page and "← Models" in page and "<canvas" in page
        assert re.findall(r"<button[^>]*data-f=\"(\w+)\"[^>]*>[^<]+<span>(\d+)", page) == [
            ("differ", "12"), ("other", "4"), ("missed", "4"), ("extra", "4"), ("agreed", "24")]
    got = client.get(f"/p/p/studio/results/data?model={mid}").json()
    assert len(got["p"]) == 36 and [c["name"] for c in got["classes"]] == ["purple urchin", "sea star"]
    assert sorted({(p[2], p[3], p[4]) for p in got["p"]}) == [(-1, 3, 3), (1, -1, 2), (1, 1, 0), (3, 1, 1), (3, 3, 0)]
    assert not list((folder / "models" / mid / "results").glob("*/vectors*"))          # only what the page needs is kept
    # the same weights are never looked at twice; other weights have results of their own
    jobs = len(jobs_of(client, folder).list())
    client.post("/p/p/studio/results/make", data={"model": mid})
    assert len(jobs_of(client, folder).list()) == jobs
    (folder / "models" / mid / "checkpoints" / "best.pt").write_bytes(b"trained on")
    assert "Make results" in client.get(link).text


def jobs_of(client, folder):
    return client.app.state.jobctl(SimpleNamespace(data_dir=folder.parents[1]))


@pytest.mark.parametrize("kind", ["instance", "detector"])
def test_stills_of_two_sizes_are_seen_at_the_size_the_model_learned(tmp_path, monkeypatch, kind):
    """The run brought in (D258) cut every still by its own height; one factor for all showed it large stills too large."""
    client, folder, mid = start(tmp_path, monkeypatch, kind, mixed=True)
    made(client, mid)
    rdir, = (folder / "models" / mid / "results").iterdir()
    assert rdir.name.endswith("-by-height")
    sizes = {(x["width"], x["height"]) for x in find.still_samples(folder, models.read_recipe(folder / "models" / mid)["train"], True)}
    assert sizes == {(640, 480), (1280, 960)}
    conn = db.connect(folder / "state.sqlite")
    n = Counter(x["kind"] for x in store.now(folder, conn, rdir))
    conn.close()
    assert n == {"agreed": 24, "other": 4, "missed": 4, "extra": 4}, n          # the same as with stills of one size
    if kind == "instance":
        assert {tuple(json.loads(x)["size"]) for x in (rdir / "predictions.jsonl").read_text().splitlines()} == {(640, 480)}


def test_the_time_to_make_results_counts_the_tiles_of_every_still(tmp_path, monkeypatch):
    client, folder, mid = start(tmp_path, monkeypatch, mixed=True)
    got = []
    monkeypatch.setattr(plot, "_timed", lambda *a: {"s": 999.0, "per_tile": 100.0})
    for scale in ({"factor": 1.0, "per_height": .75}, {"factor": 1.0}):            # every still one tile; else the large ones four
        p = folder / "models" / mid / "recipe.json"
        rec = json.loads(p.read_text())
        rec["train"]["eval_scale"] = scale
        p.write_text(json.dumps(rec))
        got.append(re.search(r"~\s*(\d+) min", client.get(f"/p/p/studio/results?model={mid}").text)[1])
    assert got == ["7", "17"]


def test_results_made_with_one_factor_are_not_shown_for_such_a_model(tmp_path, monkeypatch):
    client, folder, mid = start(tmp_path, monkeypatch, mixed=True)
    made(client, mid)
    new, = (folder / "models" / mid / "results").iterdir()
    new.rename(new.with_name(new.name[:8]))                     # where they were made before
    page = client.get(f"/p/p/studio/results?model={mid}").text
    assert "Make results" in page and 'id="rs"' not in page


def test_a_model_without_results_to_show_goes_back_to_models(tmp_path, monkeypatch):
    client, folder, mid = start(tmp_path, monkeypatch)
    for page in ("?model=nothing", "/review?model=../x", "/data?model=", "/box?model=x&i=1"):
        assert client.get(f"/p/p/studio/results{page}", follow_redirects=False).headers["location"] == "/p/p/studio/models"
    (folder / "models" / mid / "checkpoints" / "best.pt").unlink()
    assert client.get(f"/p/p/studio/results?model={mid}", follow_redirects=False).headers["location"] == "/p/p/studio/models"


def test_why_it_stopped_is_said_and_it_can_be_made_again(tmp_path, monkeypatch):
    client, folder, mid = start(tmp_path, monkeypatch)
    monkeypatch.setattr(look, "MODEL_HOOK", "tests.fake_look:Broken")
    client.post("/p/p/studio/results/make", data={"model": mid})
    link = f"/p/p/studio/results?model={mid}"
    assert wait_for(lambda: "no such model" in client.get(link).text, 60)
    for h in ({}, PHONE):
        page = client.get(link, headers=h).text
        assert "Make results" in page and "← Models" in page and "data-making" not in page.split("<script>")[0]
    monkeypatch.setattr(look, "MODEL_HOOK", "tests.results_fixture:Look")
    made(client, mid)


def test_without_the_look_alike_model_there_is_no_map_but_everything_else(tmp_path, monkeypatch):
    client, folder, mid = start(tmp_path, monkeypatch)
    monkeypatch.setattr(look, "MODEL_HOOK", None)
    monkeypatch.setattr(look, "installed", lambda: False)
    made(client, mid)
    page = client.get(f"/p/p/studio/results?model={mid}").text
    assert "No map: the look-alike model is not on this Mac." in page and "<canvas" not in page and "Review 12" in page
    assert "You: sea star" in client.get(f"/p/p/studio/results/review?model={mid}").text


# --- the review ---------------------------------------------------------------------------------------------------

def test_groups_hold_one_pair_each_and_the_odd_ones_come_next(done):
    client, folder, mid, rdir, conn = done
    page = client.get(f"/p/p/studio/results/review?model={mid}").text
    assert "You: sea star" in page and "Model: purple urchin" in page and "12 left" in page and "← Results" in page
    assert f'href="/p/p/studio/results?model={mid}"' in page
    ids = [int(i) for i in re.findall(r'type="checkbox" checked name="m" value="(\d+)"', page)]
    assert len(ids) == 4 and "✓ Sea star" in page
    for name in ("Partly covered", "Several merged", "Can't tell", "None of these", "purple urchin"):
        assert f">{name}</button>" in page.replace("&#39;", "'"), name
    r = post(client, mid, at=0, what="yes:3", m=ids[:3])                # one's own label was right: nothing changes in the labels
    assert r.headers["location"].endswith("&g=0") and not phone._lines(folder)
    page = client.get(r.headers["location"]).text
    assert re.findall(r'name="m" value="(\d+)"', page) == [str(ids[3])] and "9 left" in page
    post(client, mid, at=0, what="yes:3", m=ids[:3])                     # sent twice
    assert len(store.lines(rdir)) == 1
    r = post(client, mid, at=0, what="yes:1", m=ids[3:])                 # the model was right
    page = client.get(r.headers["location"]).text
    assert "8 left" in page and "You: sea star" not in page
    n = kinds(folder, conn, rdir)
    assert n["kinds"] == {"agreed": 25, "other": 3, "missed": 4, "extra": 4} and n["left"] == 8


def test_a_find_nobody_labeled_becomes_a_label_and_undo_takes_it_back_whole(done):
    client, folder, mid, rdir, conn = done
    got = store.now(folder, conn, rdir)
    extra = [x for x in got if x["kind"] == "extra"]
    before = {f.name: f.read_text() for f in (folder / "sam_raw").glob("*.json")}
    post(client, mid, at=0, what="yes:3", m=[x["id"] for x in extra[:2]])
    after = {x["id"]: x for x in store.now(folder, conn, rdir)}
    for x in extra[:2]:
        y = after[x["id"]]
        assert y["kind"] == "agreed" and y["seen"] and y["mask"] is not None
        m = next(m for m in results.read(folder, x["still"])["units"]["added"]["masks"] if m["mask_id"] == y["mask"])
        assert m["box"] == x["at"] and m["class_id"] == 3 and m["area"] == int(rf.DISC.sum())
        assert any(o["mask_id"] == y["mask"] for o in state.final(folder, conn, x["still"], rf.CL)["objects"])
    r = client.post("/p/p/studio/results/undo", data={"model": mid, "at": 0}, follow_redirects=False)
    assert "error" not in r.headers["location"] and "was=yes%3A3" in r.headers["location"]
    assert not store.lines(rdir) and [x["kind"] for x in store.now(folder, conn, rdir)] == [x["kind"] for x in got]
    assert all(not any(u["masks"] for k, u in json.loads((folder / "sam_raw" / f).read_text())["units"].items() if k == "added") for f in before)
    assert phone.newest(folder) is None
    # None of these: there is nothing there, the labels already say so
    post(client, mid, at=0, what="no", m=[extra[0]["id"]])
    assert phone.newest(folder) is None and next(x for x in store.now(folder, conn, rdir) if x["id"] == extra[0]["id"])["seen"]
    # Can't tell: out of the counts, and training learns nothing from the place
    post(client, mid, at=0, what="cant", m=[extra[1]["id"]])
    assert extra[1]["id"] not in {x["id"] for x in store.now(folder, conn, rdir)}
    assert missing.unlabeled(folder, conn)[extra[1]["still"]] == [extra[1]["at"]]


def test_every_answer_on_ones_own_label_is_the_same_as_anywhere_in_the_app(done):
    client, folder, mid, rdir, conn = done
    gone = [x for x in store.now(folder, conn, rdir) if x["kind"] == "missed"]
    a, b, c = gone[:3]
    post(client, mid, at=0, what="no", m=[a["id"]])
    post(client, mid, at=0, what="merged", m=[b["id"]])
    post(client, mid, at=0, what="partial:1", m=[c["id"]])
    assert phone.removed(folder, conn) == {(a["still"], a["mask"]): "no", (b["still"], b["mask"]): "merged"}
    assert phone.to_fix(folder, conn) == {c["still"]: [c["mask"]]}
    assert kinds(folder, conn, rdir)["kinds"]["missed"] == 2
    phone.undo(conn, folder)               # taken back elsewhere: this Undo has nothing of its own to take back
    with pytest.raises(ValueError, match="Nothing was undone"):
        act.undo(conn, folder, rdir, jobs_of(client, folder))
    assert len(store.lines(rdir)) == 3
    for what in ("yes:9", "yes", "hm", "", "partial:x"):
        assert "error=" in post(client, mid, at=0, what=what, m=[gone[3]["id"]]).headers["location"], what
    assert len(store.lines(rdir)) == 3


def test_one_still_at_a_time_most_differences_first_then_the_next(done):
    client, folder, mid, rdir, conn = done
    at, seen = f"/p/p/studio/results/review?model={mid}&view=stills", []
    for _ in range(12):
        page = client.get(at).text
        seen.append(int(re.search(r"Still (\d) of 4", page)[1]))
        sel = int(re.search(r'name="m" value="(\d+)"', page)[1])
        x = next(x for x in store.now(folder, conn, rdir) if x["id"] == sel)
        assert x["still"] in (order := [s["file"] for s in store.stills(rdir, store.now(folder, conn, rdir))]) and order.index(x["still"]) == seen[-1] - 1
        at = post(client, mid, at=re.search(r'name="at" value="(-?\d+)"', page)[1], view="stills", m=sel,
                  what="no" if x["you"] is None else f"yes:{x['you']}").headers["location"]
    assert seen == [1] * 4 + [2] * 4 + [3] * 2 + [4] * 2
    for h in ({}, PHONE):
        page = client.get(at, headers=h).text
        assert "All reviewed" in page and "← Results" in page and "Undo" in page
        page = client.get(f"/p/p/studio/results/review?model={mid}", headers=h).text
        assert "All reviewed" in page and "← Results" in page
        assert "All reviewed" in client.get(f"/p/p/studio/results?model={mid}", headers=h).text
    assert "Still 1 of 4" in client.get(f"/p/p/studio/results/review?model={mid}&view=stills&s=0").text


def opened_again(folder, conn, stills):
    """These stills as SAM left them: no person answered their masks."""
    for f in stills:
        for table in ("frame_review", "mask_review", "label_review_log"):
            conn.execute(f"DELETE FROM {table} WHERE frame = ?", (f,))
    conn.commit()


def test_a_mask_nobody_answered_is_no_label_until_it_is(done):
    client, folder, mid, rdir, conn = done
    every = store.now(folder, conn, rdir)
    f = every[0]["still"]
    mine = [x for x in every if x["still"] == f]
    assert {"agreed", "missed", "extra"} <= {x["kind"] for x in mine}
    opened_again(folder, conn, [f])
    got = store.now(folder, conn, rdir)
    assert [x["id"] for x in got if x["still"] == f] == [x["id"] for x in mine if x["kind"] == "extra"]       # nothing agreed, missed or other
    assert [x for x in got if x["still"] != f] == [x for x in every if x["still"] != f]
    agreed, missed = (next(x for x in mine if x["kind"] == k) for k in ("agreed", "missed"))
    phone.edit(conn, folder, f, agreed["mask"], f"yes:{agreed['you']}")        # answered in Clean up
    phone.edit(conn, folder, f, missed["mask"], "no")
    assert {x["id"]: x["kind"] for x in store.now(folder, conn, rdir) if x["still"] == f and x["kind"] != "extra"} == {agreed["id"]: "agreed"}
    row = next(iter((folder / "sam_raw").glob(f + "*")))                       # a find mostly on an open mask is no extra one
    extra = next(x for x in mine if x["kind"] == "extra")
    raw = json.loads(row.read_text())
    x0, y0, x1, y1 = extra["box"]
    unit = next(u for u in raw["units"].values() if any(m["mask_id"] == missed["mask"] for m in u["masks"]))
    big = {"box": [x0, y0, x1 + 200, y1], "mask": np.ones((y1 - y0, x1 + 200 - x0), bool)}
    unit["masks"].append({"mask_id": 99, "class_id": 1, "score": .9, "box": big["box"], "area": 1, "rle": results.encode(big, 1000, 480)})
    row.write_text(json.dumps(raw))
    assert extra["id"] not in {x["id"] for x in store.now(folder, conn, rdir)}


def test_results_are_made_of_approved_masks_and_older_ones_again_unless_answered(tmp_path, monkeypatch):
    client, folder, mid = start(tmp_path, monkeypatch)
    conn = db.connect(folder / "state.sqlite")
    stills = [s["file"] for s in find.still_samples(folder, models.read_recipe(folder / "models" / mid)["train"], True)]
    opened_again(folder, conn, stills[:1])
    made(client, mid)
    rdir = next((folder / "models" / mid / "results").iterdir())
    saved, got = store.read(rdir), store.now(folder, conn, rdir)
    assert not any(x["mask"] is not None and x["still"] == stills[0] for x in got)
    assert sorted(i for g in saved["groups"] for i in g["ids"]) == sorted(x["id"] for x in got if x["kind"] != "agreed")
    finds = (rdir / "predictions.jsonl").read_bytes()
    store.write(rdir / "done.json", {"items": 1})                              # as made before D267
    assert not store.ready(rdir) and "Make results" in client.get(f"/p/p/studio/results?model={mid}").text
    made(client, mid)
    assert (rdir / "predictions.jsonl").read_bytes() == finds and store.ready(rdir)
    post(client, mid, at=0, what="no", m=[next(x["id"] for x in got if x["kind"] == "extra")])
    store.write(rdir / "done.json", {"items": 1})                              # answers in it: kept, and shown by the same rule
    assert store.ready(rdir) and [x["id"] for x in store.now(folder, conn, rdir)] == [x["id"] for x in got]
    conn.close()


def test_of_an_approved_and_an_open_mask_the_find_takes_its_own_animal():
    def objects(*boxes):
        return [{"mask_id": i, "class_id": 1, "box": b} for i, b in enumerate(boxes, 1)]
    def got(mine, still_open):
        fin = {"frame": "a", "width": 1000, "height": 1000, "objects": objects(mine),
               "raw": {"units": {"u": {"masks": [{"mask_id": 1}]}}}}
        line = {"size": [1000, 1000], "boxes": [[1, 0, 0, 100, 100, .9]], "masks": [None]}
        return [(x["you"] and x["at"], x["model"]) for x in match.still_items(line, fin, objects(still_open), {1}, [])]
    assert got([10, 0, 110, 100], [0, 0, 100, 100]) == [([10, 0, 110, 100], 1)]                          # one animal: the approved mask counts
    assert sorted(got([48, 0, 148, 100], [0, 0, 100, 100]), key=str) == [([0, 0, 100, 100], 1), ([48, 0, 148, 100], None)]   # its neighbor is missed


def test_partly_covered_hides_nothing_and_an_open_mask_said_to_be_several_hides_the_finds_in_it(done):
    client, folder, mid, rdir, conn = done
    got = store.now(folder, conn, rdir)
    x = next(x for x in got if x["kind"] == "missed")
    post(client, mid, at=0, what=f"partial:{x['you']}", m=[x["id"]])
    assert not state.frame_state(conn, x["still"])["accepted"]                 # its still waits for the fix
    assert [(y["id"], y["kind"]) for y in store.now(folder, conn, rdir)] == [(y["id"], y["kind"]) for y in got]
    extra = next(y for y in got if y["kind"] == "extra")
    conn.execute("DELETE FROM mask_review WHERE frame = ?", (extra["still"],))
    path = next((folder / "sam_raw").glob(extra["still"] + "*"))
    raw = json.loads(path.read_text())
    x0, y0, x1, y1 = extra["box"]
    big = {"box": [x0, y0, x1 + 200, y1], "mask": np.ones((y1 - y0, x1 + 200 - x0), bool)}
    next(iter(raw["units"].values()))["masks"].append({"mask_id": 99, "class_id": 1, "score": .9, "box": big["box"], "area": 1,
                                                       "rle": results.encode(big, 1000, 480)})
    path.write_text(json.dumps(raw))
    for what, there in (("merged", False), ("cant", False), ("no", True)):
        phone.edit(conn, folder, extra["still"], 99, what)
        assert (extra["id"] in {y["id"] for y in store.now(folder, conn, rdir)}) == there, what


def test_the_box_of_a_dot(done):
    client, folder, mid, rdir, conn = done
    x = next(x for x in store.now(folder, conn, rdir) if x["kind"] == "other")
    box = client.get(f"/p/p/studio/results/box?model={mid}&i={x['id']}").text
    assert "Other class" in box and "You: sea star" in box and "Model: purple urchin 0." in box and "view=stills" in box
    assert client.get(f"/p/p/studio/results/crop/{x['id']}.jpg?model={mid}").headers["content-type"] == "image/jpeg"
    assert client.get(f"/p/p/studio/results/still/{x['id']}.jpg?model={mid}").headers["content-type"] == "image/jpeg"
    assert client.get(f"/p/p/studio/results/crop/999.jpg?model={mid}").status_code == 404
    say = lambda what: client.post("/p/p/studio/results/box", data={"model": mid, "i": x["id"], "what": what}).text  # noqa: E731
    assert "Agreed" in say("yes:1") and kinds(folder, conn, rdir)["kinds"]["other"] == 3
    assert "Other class" in say("yes:3")                # thought again
    assert ">Undo<" in (box := say("cant")) and "Open still" not in box
    assert "Other class" in say("undo") and kinds(folder, conn, rdir)["kinds"] == {"agreed": 24, "other": 4, "missed": 4, "extra": 4}
    assert client.get(f"/p/p/studio/results/box?model={mid}&i=999").status_code == 404


def test_a_detectors_find_goes_to_add_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(label, "PREDICTOR", "tests.fake_sam:FakeBoxPredictor")
    client, folder, mid = start(tmp_path, monkeypatch, "detector")
    made(client, mid)
    rdir = next((folder / "models" / mid / "results").iterdir())
    conn = db.connect(folder / "state.sqlite")
    try:
        assert kinds(folder, conn, rdir)["kinds"] == {"agreed": 24, "other": 4, "missed": 4, "extra": 4}
        extra = [x for x in store.now(folder, conn, rdir) if x["kind"] == "extra"]
        post(client, mid, at=0, what="cant", m=[extra[0]["id"]])
        assert missing.left_out(folder, extra[0]["still"]) == [extra[0]["box"]]
        client.post("/p/p/studio/results/undo", data={"model": mid})
        assert not missing.left_out(folder, extra[0]["still"])
        post(client, mid, at=0, what="yes:3", m=[x["id"] for x in extra])
        assert kinds(folder, conn, rdir)["kinds"] == {"agreed": 28, "other": 4, "missed": 4, "extra": 0}
        jobs = [j for j in jobs_of(client, folder).list() if j["kind"] == "sam_add"]
        assert len(jobs) == len({x["still"] for x in extra})
    finally:
        conn.close()


def test_the_jobs_say_what_cannot_be_done(tmp_path, monkeypatch):
    client, folder, mid = start(tmp_path, monkeypatch)
    monkeypatch.setattr(find, "PREDICTOR", None)
    assert set(evaluate_run.PREDICTORS) >= {"yolox", "yoloxproto", "rfdetr-seg", "rfdetr-det"}
    recipe = folder / "models" / mid / "recipe.json"
    body = json.loads(recipe.read_text())
    body["train"]["trainer"] = "hm"
    recipe.write_text(json.dumps(body))
    r = client.post("/p/p/studio/results/make", data={"model": mid}, follow_redirects=True)
    assert "Results are for object detection and instance segmentation" in r.text and "← Models" in r.text


@pytest.mark.skipif(not _have_playwright(), reason="needs node + Playwright")
@pytest.mark.parametrize("name", ["phone", "laptop"])
def test_walked_in_a_browser_from_models_and_back(tmp_path, monkeypatch, name):
    client, folder, mid = start(tmp_path, monkeypatch)
    with served(client, folder.parents[1]) as at:
        out = subprocess.run(["node", str(Path(__file__).parent / "browser" / "results_walk.js"), f"{at[name == 'laptop']}/p/p/studio/", mid, name],
                             capture_output=True, text=True, timeout=150)
    got = {r["step"]: r for r in map(json.loads, (x for x in out.stdout.splitlines() if x.startswith("{")))}
    assert "end" in got, out.stderr + out.stdout
    assert got["made"] == {"step": "made", "back": 1, "wide": 0, "names": ["purple urchin", "sea star"]}
    assert "You: sea star" in got["dot"]["words"] and "Other class" in got["dot"]["words"]
    flat = [re.sub(r"\s+", " ", x) for x in got["dot"]["after"]], [re.sub(r"\s+", " ", x) for x in got["dot"]["undone"]]
    assert flat == (["Disagree 11", "Other class 3", "Missed 4", "Extra 4", "Agreed 25"], ["Disagree 12", "Other class 4", "Missed 4", "Extra 4", "Agreed 24"])
    assert got["filter"]["on"] == 1 and got["filter"]["box"]
    assert got["group"] == {"step": "group", "count": "3", "left": 1, "wide": 0} and got["group undone"]["left"] == 4
    assert got["still"]["second"] == "2" and got["still"]["on"] == "1" and got["still"]["wide"] == 0
    assert got["still"]["top"] + 60 <= got["still"]["bar"] and got["still"]["kept"] and got["still"]["covered"] == 0, got["still"]
    assert got["end"]["at"] == "models" and not got["end"]["bad"]


@pytest.mark.parametrize("where", ["phone", "laptop"])
@pytest.mark.parametrize("screen", ["groups", "stills", "box"])
def test_every_results_screen_has_the_standard_answers(done, where, screen):
    """Nick, 2026-12-31: every review screen shows the classes first, then Partly covered, Several merged, Can't tell, None of these."""
    client, folder, mid, rdir, conn = done
    head = {mobile.MOBILE: "1", mobile.BASE: "/a/" + "x" * 20} if where == "phone" else {}
    i = next(x["id"] for x in store.now(folder, conn, rdir) if x["kind"] == "missed")
    at = {"groups": "/review", "stills": "/review", "box": "/box"}[screen]
    if screen == "box":                  # Edit is the box as it is after an answer
        page = client.post("/p/p/studio/results/box", data={"i": i, "model": mid, "what": "yes:1"}, headers=head).text
    else:
        page = client.get(f"/p/p/studio/results{at}", params={"model": mid, "view": screen}, headers=head).text
    got = re.findall(r'name="what" value="([^"]+)"', page)
    keys = [k.split(":")[0] for k in got if k != "undo"]
    last = max(n for n, k in enumerate(keys) if k == "yes")
    assert {"yes:1", "yes:3"} <= set(got), got
    for key, _ in phone.STANDARD:
        assert key in keys and keys.index(key) > last, (key, got)


def test_make_results_is_offered_again_when_the_app_quit_between_the_two_jobs(tmp_path, monkeypatch):
    from app.web import results_pages
    monkeypatch.setattr(results_pages, "just", lambda ended: False)
    monkeypatch.setattr(match, "after_find", lambda jobs, job: None)
    client, folder, mid = start(tmp_path, monkeypatch)
    url = f"/p/p/studio/results?model={mid}"
    assert "Make results" in client.get(url).text
    client.post("/p/p/studio/results/make", data={"model": mid})
    assert wait_for(lambda: "Make results" in client.get(url).text and next((folder / "models" / mid / "results").rglob("predictions.jsonl"), None), 60)


@pytest.mark.parametrize("button, to", [("make", ""), ("undo", ""), ("undo&view=stills", "/review")])
def test_a_reloaded_button_opens_the_page_it_is_on(done, button, to):
    client, folder, mid, rdir, conn = done
    at, _, view = button.partition("&")
    r = client.get(f"/p/p/studio/results/{at}?model={mid}&{view}")
    assert r.status_code == 200 and r.url.path == f"/p/p/studio/results{to}" and r.url.params["model"] == mid


def test_any_buttons_address_reloaded_on_the_laptop_opens_the_nearest_page(done):
    client = done[0]
    r = client.get("/p/p/studio/restart", follow_redirects=False)
    assert (r.status_code, r.headers["location"]) == (303, "/p/p")
    assert client.get("/jobs/5/cancel", follow_redirects=False).headers["location"] == "/jobs"
    assert client.get("/no/such/page").status_code == 404 and client.put("/jobs").status_code == 405
