"""D125 (OWL_FLOW_SPEC step 5): SAM from OWL's boxes and from text, merged; one-sided masks marked to check."""

import json

from PIL import Image

from app.sam import classes, results, worker
from app.screen import videos
from tests.fake_sam import FakeBoxPredictor
from tests.test_preview import synthetic_frame

SETTINGS = {"model": "sam3", "confidence": 0.4, "tile_px": 1008, "tile_overlap": 0.2, "tile_above_px": 4000,
            "min_mask_area_px": 50}


def units():
    data = classes.parse(classes.DEFAULT_FILE.read_text())
    return [u for u in classes.run_units(data["classes"]) if u["key"] in ("urchin", "sea star")]


def test_boxes_and_text_merge_with_sources(tmp_path):
    p = tmp_path / "f.png"
    synthetic_frame(p)
    im = Image.open(p).convert("RGB")
    W, H = im.size
    f = lambda x0, y0, x1, y1: [x0 / W, y0 / H, x1 / W, y1 / H]
    owl = [["urchin", 0.7, f(950, 290, 1070, 410)],        # the big urchin: text finds it too -> both
           ["urchin", 0.4, f(1990, 490, 2110, 610)]]       # OWL calls the sea star an urchin -> box only
    out = worker.label_frame(FakeBoxPredictor({}), im, units(), SETTINGS, owl)
    src = sorted(d["source"] for d in out["urchin"]["dets"])
    assert src == ["both", "box", "text"]                  # the small urchin: text only
    # OWL boxed no sea star on this frame, SAM's text found one: a disagreement, so it is to check
    assert [d["source"] for d in out["sea star"]["dets"]] == ["text"]
    # without boxes nothing changes (no source)
    out = worker.label_frame(FakeBoxPredictor({}), im, units(), SETTINGS)
    assert all("source" not in d for d in out["urchin"]["dets"])


def test_a_frame_made_from_an_owl_still_gets_its_boxes_and_its_own_settings_key(tmp_path):
    folder = tmp_path
    code = "abc123"
    vdir = folder / "screen" / code
    vdir.mkdir(parents=True)
    (vdir / "stills.jsonl").write_text(json.dumps({"w": 3, "t": 7.5, "status": "screened", "scores": {},
                                                   "boxes": [["urchin", 0.5, [0.1, 0.1, 0.2, 0.2]],
                                                             ["urchin", 0.2, [0.3, 0.3, 0.4, 0.4]]]}) + "\n")
    frame = f"Site-25-10-16-1130-A-c1_{code}_7500.jpg"
    assert videos.boxes_for_frame(folder, frame) == [["urchin", 0.5, [0.1, 0.1, 0.2, 0.2]]]   # >= 0.30
    assert videos.boxes_for_frame(folder, f"x_{code}_8000.jpg") == []
    assert results.frame_settings(folder, frame, SETTINGS)["owl_boxes"] is True
    assert "owl_boxes" not in results.frame_settings(folder, "other_abc999_1.jpg", SETTINGS)
    u = units()[0]
    assert results.settings_key(u, {**SETTINGS, "owl_boxes": True}) != results.settings_key(u, SETTINGS)


def test_text_off_uses_boxes_only_and_marks_nothing_to_check(tmp_path):
    p = tmp_path / "f.png"
    synthetic_frame(p)
    im = Image.open(p).convert("RGB")
    W, H = im.size
    f = lambda x0, y0, x1, y1: [x0 / W, y0 / H, x1 / W, y1 / H]
    owl = [["urchin", 0.7, f(950, 290, 1070, 410)]]
    out = worker.label_frame(FakeBoxPredictor({}), im, units(), {**SETTINGS, "no_text": True}, owl)
    assert len(out["urchin"]["dets"]) == 1 and "source" not in out["urchin"]["dets"][0]   # the boxed urchin only
    assert out["sea star"]["dets"] == []                    # no box, text off: nothing


def test_the_sam_page_ticks(tmp_path):
    folder = tmp_path
    code = "abc123"
    (folder / "screen" / code).mkdir(parents=True)
    (folder / "screen" / code / "stills.jsonl").write_text(json.dumps(
        {"w": 3, "t": 7.5, "status": "screened", "scores": {}, "boxes": [["urchin", 0.5, [0.1, 0.1, 0.2, 0.2]]]}) + "\n")
    frame = f"Example-Reef-25-10-16-1130-A-c1_{code}_7500.jpg"
    assert results.sources(folder) == {"owl_boxes": True, "text": True, "skip": []}       # no file: both on
    both = results.frame_settings(folder, frame, SETTINGS)
    results.save_sources(folder, True, False)
    boxes_only = results.frame_settings(folder, frame, SETTINGS)
    assert boxes_only["no_text"] is True
    u = units()[0]
    assert results.settings_key(u, boxes_only) != results.settings_key(u, both)   # a tick change re-runs the frame
    assert "no_text" not in results.frame_settings(folder, "other_abc999_1.jpg", SETTINGS)   # no boxes: text always
    results.save_sources(folder, False, True)
    assert results.frame_settings(folder, frame, SETTINGS) == SETTINGS           # boxes off: as before D125
    import pytest
    with pytest.raises(ValueError):
        results.save_sources(folder, False, False)
    assert results.sources(folder) == {"owl_boxes": False, "text": True, "skip": []}       # the refused save wrote nothing
    (folder / results.SOURCES_FILE).write_text("{bad")
    assert results.sources(folder) == {"owl_boxes": True, "text": True, "skip": []}       # damaged: both on


def test_the_ticks_on_the_sam_page(tmp_path):
    from tests.test_class_form import start
    client, folder = start(tmp_path)
    page = client.get("/p/p/labeling").text
    assert 'name="owl_boxes" value="1"' in page and page.count("checked") >= 2
    r = client.post("/p/p/labeling/sources", data={"owl_boxes": "1"}, follow_redirects=False)
    assert r.status_code == 303 and "note" not in r.headers["location"]
    assert results.sources(folder) == {"owl_boxes": True, "text": False, "skip": []}
    r = client.post("/p/p/labeling/sources", data={}, follow_redirects=False)       # both off: refused
    assert "Not+changed" in r.headers["location"] and results.sources(folder)["owl_boxes"] is True


def test_classes_to_mask_ticks_limit_the_run(tmp_path):
    """D125h (flow mock v5): an unticked class is left out of SAM runs and the Run plan; none ticked is refused."""
    from tests.test_class_form import start
    client, folder = start(tmp_path)
    page = client.get("/p/p/labeling").text
    assert "<h1>Frames + SAM</h1>" in page and 'id="sam-classes"' in page and ">Run SAM</button>" in page
    keys = [u["key"] for u in classes.run_units(classes.read(folder)["data"]["classes"])]
    r = client.post("/p/p/labeling/sources", data={"classes_form": "1", "owl_boxes": "1", "text": "1", "cls": keys[:2]},
                    follow_redirects=False)
    assert "note" not in r.headers["location"]
    assert results.sources(folder)["skip"] == sorted(keys[2:])
    assert [u["key"] for u in results.active_units(folder, classes.run_units(classes.read(folder)["data"]["classes"]))] == keys[:2]
    r = client.post("/p/p/labeling/sources", data={"classes_form": "1", "owl_boxes": "1", "text": "1"}, follow_redirects=False)
    assert "Not+changed" in r.headers["location"]                     # none ticked
    r = client.post("/p/p/labeling/sources", data={"owl_boxes": "1"}, follow_redirects=False)   # the prompt ticks keep skip
    assert results.sources(folder)["skip"] == sorted(keys[2:])



def test_classes_show_once_as_a_table(tmp_path):
    """D125o (Nick 2026-12-02: one line of classes is hard to scan, and repeating it on each page is messy): Frames + SAM
    has one table (tick, colour, class, frames to run) in the Classes page's order; Videos + OWL shows no class list."""
    from tests.test_preview import make_project
    from app.sam import classes, results
    client, folder = make_project(tmp_path, 2)
    page = client.get("/p/p/labeling").text
    keys = [u["key"] for u in classes.run_units(classes.read(folder)["data"]["classes"])]
    table = page.split('id="sam-class-table"')[1].split("</table>")[0]
    assert [k for k in keys if f'value="{k}"' in table] == keys and table.count('type="checkbox"') == len(keys)
    assert "<td>2 of 2</td>" in table and 'class="cls"' not in page and page.count("Frames to run") == 1
    results.save_sources(folder, True, True, [keys[-1]])
    table = client.get("/p/p/labeling").text.split('id="sam-class-table"')[1].split("</table>")[0]
    assert table.count('class="off"') == 1 and "left out" in table
    owl = client.get("/p/p/owl").text
    assert 'id="owl-classes"' not in owl and "Classes" not in owl.split("<main>")[1].split('id="owl-run"')[0]
