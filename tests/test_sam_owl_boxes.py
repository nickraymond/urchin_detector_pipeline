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
