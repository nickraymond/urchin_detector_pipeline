"""D152: SAM runs a class on a frame only where OWL found it (a lowest OWL score per class in classes.yaml), and a
class in `owl_boxes_only` is made from its OWL boxes at or above that score alone."""

import json

import pytest
from PIL import Image

from app.sam import classes, results, worker
from app.screen import box_review, videos
from tests.fake_sam import FakeBoxPredictor
from tests.test_preview import synthetic_frame

SETTINGS = {"model": "sam3", "confidence": 0.4, "tile_px": 1008, "tile_overlap": 0.2, "tile_above_px": 4000,
            "min_mask_area_px": 50}


def units():
    data = classes.parse(classes.DEFAULT_FILE.read_text())
    return [u for u in classes.run_units(data["classes"]) if u["key"] in ("urchin", "sea star")]


class Recording(FakeBoxPredictor):
    def __init__(self):
        super().__init__({})
        self.finds, self.boxes = [], 0

    def find(self, state, prompt):
        self.finds.append(prompt)
        return super().find(state, prompt)

    def box(self, state, box):
        self.boxes += 1
        return super().box(state, box)


def frame(tmp_path):
    p = tmp_path / "f.png"
    synthetic_frame(p)
    im = Image.open(p).convert("RGB")
    W, H = im.size
    return im, lambda x0, y0, x1, y1: [x0 / W, y0 / H, x1 / W, y1 / H]


def test_a_class_owl_did_not_find_is_not_run(tmp_path):
    im, f = frame(tmp_path)
    owl = [["urchin", 0.7, f(950, 290, 1070, 410)]]
    st = {**SETTINGS, "owl_gate": {"default": 0.1}, "owl_scores": {"urchin": 0.7}}
    pred = Recording()
    out = worker.label_frame(pred, im, units(), st, owl)
    assert set(pred.finds) == {"urchin"}                    # no sea star find: OWL saw none on the still
    assert out["sea star"]["dets"] == [] and out["sea star"]["seconds"] == 0
    assert sorted(d["source"] for d in out["urchin"]["dets"]) == ["both", "text"]
    # OWL found nothing at all: SAM does not even load the image
    pred = Recording()
    out = worker.label_frame(pred, im, units(), {**st, "owl_scores": {}}, None)
    assert pred.calls == 0 and all(o["dets"] == [] for o in out.values())


def test_no_gate_without_a_screened_still_or_without_the_setting(tmp_path):
    im, _ = frame(tmp_path)
    for st in (SETTINGS, {**SETTINGS, "owl_gate": {"default": 0.1}}, {**SETTINGS, "owl_scores": {}}):
        out = worker.label_frame(Recording(), im, units(), st)
        assert len(out["urchin"]["dets"]) == 2 and len(out["sea star"]["dets"]) == 1
        assert all("owl_gate" not in results.unit_settings(u, st) for u in units())
        assert [results.settings_key(u, st) for u in units()] == [results.settings_key(u, SETTINGS) for u in units()]


def test_a_boxes_only_class_uses_its_boxes_from_the_gate_up(tmp_path):
    im, f = frame(tmp_path)
    owl = [["urchin", 0.7, f(950, 290, 1070, 410)],         # the big urchin
           ["urchin", 0.4, f(1990, 490, 2110, 610)]]        # below the gate: not prompted
    st = {**SETTINGS, "owl_gate": {"default": 0.1, "urchin": 0.6}, "owl_boxes_only": ["urchin"],
          "owl_scores": {"urchin": 0.7, "sea star": 0.2}, "owl_boxes": True, "owl_box_list": owl}
    pred = Recording()
    out = worker.label_frame(pred, im, units(), st, owl)
    assert pred.finds.count("urchin") == 0 and pred.boxes == 1
    assert [d["source"] for d in out["urchin"]["dets"]] == ["box"]
    assert [d["source"] for d in out["sea star"]["dets"]] == ["text"]   # gate 0.1 passed, text as before
    u = units()[0]
    assert results.unit_boxes(u, st) == owl[:1]
    assert results.unit_settings(u, st)["text"] is False and results.unit_settings(u, st)["owl_gate"] == [0.6, True]


def test_the_gate_is_in_the_settings_key(tmp_path):
    u = units()[0]
    base = {**SETTINGS, "owl_scores": {"urchin": 0.5}}
    keys = {results.settings_key(u, s) for s in (
        SETTINGS, {**base, "owl_gate": {"default": 0.1}}, {**base, "owl_gate": {"default": 0.6}},
        {**base, "owl_gate": {"urchin": 0.3}})}
    assert len(keys) == 4                                    # none, run at 0.1, skipped at 0.6, run at 0.3
    # a skipped class does not rerun when its boxes change
    a = {**base, "owl_gate": {"default": 0.6}, "owl_boxes": True, "owl_box_list": [["urchin", 0.5, [0, 0, .1, .1]]]}
    assert results.settings_key(u, a) == results.settings_key(u, {**base, "owl_gate": {"default": 0.6}})


def test_scores_come_from_every_saved_box_or_the_checked_list(tmp_path):
    code = "abc123"
    vdir = tmp_path / "screen" / code
    vdir.mkdir(parents=True)
    (vdir / "stills.jsonl").write_text(json.dumps({"w": 3, "t": 7.5, "status": "screened", "scores": {}, "boxes": [
        ["urchin", 0.5, [0.1, 0.1, 0.2, 0.2]], ["urchin", 0.2, [0.3, 0.3, 0.4, 0.4]],
        ["fish", 0.15, [0.5, 0.5, 0.6, 0.6]]]}) + "\n")
    name = f"Site-25-10-16-1130-A-c1_{code}_7500.jpg"
    assert videos.scores_for_frame(tmp_path, name) == {"urchin": 0.5, "fish": 0.15}
    assert videos.scores_for_frame(tmp_path, f"x_{code}_8000.jpg") is None
    assert videos.scores_for_frame(tmp_path, "still.png") is None
    st = {**SETTINGS, "owl_gate": {"default": 0.1, "fish": 0.6}}
    got = results.frame_settings(tmp_path, name, st)
    assert got["owl_scores"] == {"urchin": 0.5, "fish": 0.15} and got["owl_boxes"] is True
    assert "owl_scores" not in results.frame_settings(tmp_path, name, SETTINGS)   # no gate set: as before
    box_review.save(tmp_path, code, 7.5, [["fish", 1.0, [0.5, 0.5, 0.6, 0.6]]])   # Nick's list: one fish he drew
    assert videos.scores_for_frame(tmp_path, name) == {"fish": 1.0}
    results.save_sources(tmp_path, owl_boxes=False, text=True)                    # "OWL boxes" off: no gate
    assert "owl_scores" not in results.frame_settings(tmp_path, name, st)


def test_classes_yaml_takes_the_gate_and_may_leave_it_out():
    text = classes.DEFAULT_FILE.read_text()
    assert "owl_gate" not in classes.parse(text)["settings"]
    ok = text.replace("settings:\n", "settings:\n  owl_gate: {default: 0.1, fish: 0.6}\n  owl_boxes_only: [fish]\n", 1)
    st = classes.parse(ok)["settings"]
    assert st["owl_gate"] == {"default": 0.1, "fish": 0.6} and st["owl_boxes_only"] == ["fish"]
    assert classes.parse(classes.dump(classes.parse(ok)))["settings"] == st       # survives a save
    with pytest.raises(classes.ClassesError):
        classes.parse(text.replace("settings:\n", "settings:\n  owl_gate: {fish: 6}\n", 1))
