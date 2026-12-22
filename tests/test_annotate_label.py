"""Annotate, Label (sprint AN, D183): the classes table, class sets, OWL on any still (Label image / all) and SAM
from its boxes, built to Nick's approved mockup of 2026-12-15."""

import json
import re

import pytest
from PIL import Image

from app.annotate import owl_stills
from app.screen import videos
from app.stages import label
from tests.test_annotate_media import text_of
from tests.test_app_skeleton import client_for
from tests.test_clips import wait_for

OWL = "tests.fake_owl:FakeOwlBoxes"
SAM = "tests.fake_sam:FakeBoxPredictor"


@pytest.fixture
def lab(tmp_path, monkeypatch):
    monkeypatch.setattr(owl_stills, "MODEL_HOOK", OWL)
    monkeypatch.setattr(label, "PREDICTOR", SAM)
    data = tmp_path / "data"
    data.mkdir()
    cfg = tmp_path / "config.local.toml"
    cfg.write_text(f'video_roots = {json.dumps([str(tmp_path)])}\ndata_dir = "{data}"\n')
    client = client_for(cfg)
    client.post("/projects", data={"name": "p"})
    (tmp_path / "transect").mkdir()
    for i, c in enumerate([(220, 40, 40), (200, 60, 60), (40, 40, 200)]):
        im = Image.new("RGB", (320, 240), (90, 110, 100))
        im.paste(Image.new("RGB", (60, 50), c), (40 + 30 * i, 60))
        im.save(tmp_path / "transect" / f"s{i}.jpg")
    client.post("/p/p/annotate/media/local/add", data={"path": str(tmp_path / "transect")})
    yield client, data / "projects" / "p"


def files(folder):
    import sqlite3
    conn = sqlite3.connect(folder / "state.sqlite")
    try:
        return [f for (f,) in conn.execute("SELECT file FROM frames ORDER BY file")]
    finally:
        conn.close()


def classes_of(folder):
    from app.sam import classes
    return classes.read(folder)["data"]["classes"]


def post(client, rows):
    return client.post("/p/p/annotate/label/classes", json={"classes": rows}).json()


def test_the_page_shows_what_the_mockup_shows(lab):
    client, folder = lab
    words = text_of(client.get("/p/p/annotate/label").text)
    assert words.startswith("Annotate 3 stills · 10 classes ✓ 01 Add media 3 stills 02 Review 3 kept 03 Label 10 classes")
    assert ("05 Dataset not made Class set Reef Check simplified Reef Check v10 Save as set "
            "ID Name Kind Prompts Add Min score Found 1 purple urchin object urchin × + – ×") in words
    assert re.search(r"10 black urchin object urchin × \+ – × \+ Add Image All 3 Segment with SAM Label image ~15 s "
                     r"s0\.jpg · transect 1 of 3 › Source Name Device / diver Kept LOCAL transect/ – 3 s0\.jpg s1\.jpg s2\.jpg ← Review Clean up →$", words)
    assert 'aria-label="Min score" value="0.30"' in client.get("/p/p/annotate/label").text


def test_classes_are_edited_in_the_table(lab):
    client, folder = lab
    rows = [{k: c[k] for k in c} for c in classes_of(folder)]
    fish = next(c for c in rows if c["name"] == "fish")
    fish["prompts"] = ["fish", "rockfish"]
    fish["min_score"] = 0.6
    rows = [c for c in rows if c["name"] != "rock/substrate"] + [{"name": "sea cucumber"}]
    assert post(client, rows) == {}
    got = {c["name"]: c for c in classes_of(folder)}
    assert got["fish"]["prompts"] == ["fish", "rockfish"] and got["fish"]["min_score"] == 0.6
    assert "rock/substrate" not in got
    new = got["sea cucumber"]
    assert new["id"] == 11 and new["kind"] == "object" and new["prompts"] == ["sea cucumber"]
    assert new["colour"] not in {c.get("colour") for c in got.values() if c is not new}
    assert "0.60" in client.get("/p/p/annotate/label").text
    # a problem comes back as one line and nothing is written
    bad = [{**c, "min_score": 3} if c["name"] == "fish" else c for c in classes_of(folder)]
    assert "min_score must be a number from 0 to 1" in post(client, bad)["error"]
    assert {c["name"]: c for c in classes_of(folder)}["fish"]["min_score"] == 0.6


def test_label_image_runs_owl_on_the_still_then_sam_from_its_boxes(lab):
    client, folder = lab
    s0, s1, _s2 = files(folder)
    client.post("/p/p/annotate/label/run", data={"mode": "image", "i": "0", "sam": "1"})
    assert wait_for(lambda: label.labeled_frames(folder, [s0]) and "data-running" not in
                    client.get("/p/p/annotate/label").text, 60)
    data = owl_stills.read(folder, s0)
    assert data and data["boxes"] and owl_stills.read(folder, s1) is None      # only the still asked for
    assert videos.boxes_for_frame(folder, s0)                                   # SAM's prompts
    page = client.get("/p/p/annotate/label").text
    assert f"/labeling/overlay/{s0}" in page and 'class="bx"' in page
    # a class's min score above the box scores: its boxes no longer count, without running OWL again
    rows = [{**c, "min_score": 0.99} for c in classes_of(folder)]
    assert post(client, rows) == {}
    assert videos.boxes_for_frame(folder, s0) == []
    assert 'class="bx"' not in client.get("/p/p/annotate/label").text


def test_label_all_without_sam_runs_owl_on_every_kept_still(lab):
    client, folder = lab
    client.post("/p/p/annotate/label/run", data={"mode": "all", "i": "0"})
    assert wait_for(lambda: all(owl_stills.read(folder, f) for f in files(folder)), 60)
    assert wait_for(lambda: "data-running" not in client.get("/p/p/annotate/label").text, 30)
    assert not label.labeled_frames(folder, files(folder))


def test_class_sets_load_and_save(lab):
    client, folder = lab
    r = client.post("/p/p/annotate/label/set", data={"set_name": "Reef Check simplified"}, follow_redirects=False)
    assert r.headers["location"] == "/p/p/annotate/label"
    assert [c["name"] for c in classes_of(folder)][:2] == ["urchin", "sea star"]
    client.post("/p/p/annotate/label/set", data={"set_name": "Kelp walk", "save": "1"})
    page = client.get("/p/p/annotate/label").text
    assert re.search(r"<option selected>Kelp walk</option>", page)
    r = client.post("/p/p/annotate/label/set", data={"set_name": "../x", "save": "1"})
    assert "A set name is 1-60 letters" in r.text


# --- QC / UI review PR 321 -----------------------------------------------------------------------------------------

def test_sam_never_runs_ahead_of_a_failed_owl(lab, monkeypatch):
    """SAM is queued behind OWL; when OWL fails (or pauses) SAM must not label the stills from text prompts alone."""
    client, folder = lab
    monkeypatch.setattr(owl_stills, "MODEL_HOOK", "tests.fake_owl:NoSuchOwl")
    client.post("/p/p/annotate/label/run", data={"mode": "all", "i": "0", "sam": "1"})
    from app import config
    jc = client.app.state.jobctl(config.load(folder.parent.parent.parent / "config.local.toml"))
    assert wait_for(lambda: [j["state"] for j in jc.list()] == ["error", "error"], 60)
    sam = next(j for j in jc.list() if j["kind"] == "sam")
    assert "OWL has not run on 3 of these stills" in (sam.get("message") or "")
    assert not label.labeled_frames(folder, files(folder))


def test_class_rows_sort_by_id_and_the_file_keeps_its_order(lab):
    client, folder = lab
    page = client.get("/p/p/annotate/label").text
    ids = [int(i) for i in re.findall(r'<tr data-id="(\d+)"', page)]
    assert ids == sorted(ids) and ids != [c["id"] for c in classes_of(folder)]
    rows = json.loads(re.search(r'id="an-lb">(.*?)</script>', page).group(1))["rows"]
    assert [r["id"] for r in rows] == [c["id"] for c in classes_of(folder)]     # areas keep their file order (D22)


def test_media_added_before_annotate_is_listed(tmp_path):
    """Projects from Media Ingest (photos, videos) show in Add media, Review and Label (Mac check of main a8ab490)."""
    from tests.test_ingest import make_video
    data = tmp_path / "data"
    data.mkdir()
    cfg = tmp_path / "config.local.toml"
    cfg.write_text(f'video_roots = {json.dumps([str(tmp_path)])}\ndata_dir = "{data}"\n')
    client = client_for(cfg)
    client.post("/projects", data={"name": "old"})
    folder = data / "projects" / "old"
    (tmp_path / "photos").mkdir()
    for i in range(2):
        Image.new("RGB", (64, 48), (200, 40 * i, 0)).save(tmp_path / "photos" / f"p{i}.jpg")
    make_video(tmp_path / "dive" / "GX010442.MP4", seconds=4, size="320x240")
    from app import db
    from app.stages import extract, ingest
    conn = db.connect(folder / "state.sqlite")
    ingest.add_stills(conn, tmp_path / "photos", extract.frames_dir(folder))
    ingest.add(conn, ingest.scan(tmp_path / "dive"))
    conn.commit()
    conn.close()
    words = text_of(client.get("/p/old/annotate/media?src=local").text)
    assert "GX010442.MP4 video" in words and "photos/ stills" in words and "2 ready" in words
    review = text_of(client.get("/p/old/annotate/review").text)
    assert "photos/" in review and "GX010442.MP4" in review
    assert "p0.jpg · photos 1 of 2" in text_of(client.get("/p/old/annotate/label").text)
    client.get("/p/old/annotate/media")
    assert len(json.loads((folder / "annotate" / "sources.json").read_text())["entries"]) == 2   # adopted once


def test_the_running_line_comes_from_status_not_a_reload(lab):
    client, folder = lab
    assert client.get("/p/p/annotate/label/status").json() == {}
    page = client.get("/p/p/annotate/label").text
    assert 'style="aspect-ratio: 320 / 240"' in page and 'id="an-bar" hidden' in page
    assert "location.reload(), 4000" not in client.get("/static/annotate_label.js").text


def test_one_time_left_for_label_header_and_line():
    """Nick, 2026-12-16: the header and Label's line showed different times; both now show owl_stills.chain_left."""
    from app.annotate import owl_stills
    owl = {"id": 1, "kind": "owl_stills", "project": "/p", "state": "running", "done": 10, "total": 80, "eta_s": 35}
    sam = {"id": 2, "kind": "sam", "project": "/p", "state": "queued", "params": {"files": ["f"] * 80}}
    other = {"id": 3, "kind": "sam", "project": "/q", "state": "queued", "params": {"files": ["f"] * 50}}
    assert owl_stills.chain_left([owl, sam, other], owl) == 35 + 80 * owl_stills.SAM_S
    run = {**sam, "state": "running", "done": 7, "total": 80, "eta_s": 2190}
    assert owl_stills.chain_left([run], run) == 2190
    assert owl_stills.chain_left([{**run, "eta_s": None}], {**run, "eta_s": None}) == 73 * owl_stills.SAM_S
    assert owl_stills.chain_left([], {"kind": "train"}) is None
