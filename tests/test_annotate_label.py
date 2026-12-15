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
    assert re.search(r"7 rock/substrate area rock × \+ – × \+ Add Image All 3 Segment with SAM Label image ~15 s "
                     r"s0_\w+\.jpg · transect 1 of 3 ‹ › Clean up →$", words)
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
