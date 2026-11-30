"""TRACKER S8: mosaic, a recipe option off by default (four frames quilted into one tile, from the earlier v2 recipe).
Synthetic frames only: solid coloured squares on a plain background, so a box's pixels show whose box it is."""

import numpy as np
import pytest
from PIL import Image

from app.train import job, samples

COLOURS = [(220, 30, 30), (30, 220, 30), (30, 30, 220), (220, 220, 30)]
BACK = (90, 90, 90)


def frame(path, colour, w=400, h=300, side=40):
    """A frame with three squares of one colour; the boxes [[0, x, y, w, h]] in frame pixels."""
    a = np.full((h, w, 3), BACK, np.uint8)
    boxes = []
    for x, y in ((40, 40), (200, 120), (300, 220)):
        a[y:y + side, x:x + side] = colour
        boxes.append([0, x, y, side, side])
    Image.fromarray(a).save(path)
    return {"image": str(path), "width": w, "height": h, "boxes": boxes, "ignore": []}


@pytest.fixture
def pool(tmp_path):
    return [frame(tmp_path / f"f{i}.png", c) for i, c in enumerate(COLOURS)]


def test_without_mosaic_every_canvas_is_exactly_as_before(pool):
    for i in range(6):
        for before, kw in (({"preset": "crop only"}, {"mosaic": 0.0, "pool": pool}),
                           ({"preset": "crop only"}, {"mosaic": 1.0, "pool": None}),
                           ({"preset": "none"}, {"mosaic": 1.0, "pool": pool}),                  # no geometry
                           ({"preset": "crop only", "train": False}, {"mosaic": 1.0, "pool": pool})):
            a = samples.make(pool[0], 128, 7, 1, i, **before)
            b = samples.make(pool[0], 128, 7, 1, i, **before, **kw)
            assert np.array_equal(a["image"], b["image"]) and a["boxes"] == b["boxes"] and not b["mosaic"]


def test_a_mosaic_quilts_frames_and_every_box_sits_on_its_own_colour(pool):
    seen_colours, made = set(), 0
    for i in range(40):
        got = samples.make(pool[0], 128, 3, 0, i, "crop only", mosaic=1.0, pool=pool)
        assert got["mosaic"] and got["image"].shape == (128, 128, 3)
        img = got["image"]
        for c, cx, cy, w, h in got["boxes"]:
            assert c == 0 and min(w, h) >= samples.MIN_BOX and 0 <= cx <= 128 and 0 <= cy <= 128
            px = tuple(int(v) for v in img[int(cy), int(cx)])
            assert px in COLOURS, (i, px)        # the box covers a square, never background or the grey board
            seen_colours.add(px)
            made += 1
    assert made > 40 and len(seen_colours) >= 3          # boxes from several of the four frames


def test_a_mosaic_is_repeatable_and_half_a_chance_gives_both_kinds(pool):
    a = samples.make(pool[1], 128, 5, 2, 9, mosaic=1.0, pool=pool)
    b = samples.make(pool[1], 128, 5, 2, 9, mosaic=1.0, pool=pool)
    assert np.array_equal(a["image"], b["image"]) and a["boxes"] == b["boxes"]
    kinds = [samples.make(pool[0], 128, 5, 0, i, "crop only", mosaic=0.5, pool=pool)["mosaic"] for i in range(60)]
    assert 15 < sum(kinds) < 45


MANIFEST = {"number": 1, "hash": "h", "classes": [{"id": 1, "name": "purple urchin"}]}


def recipe(mtype, **form):
    return job.build_recipe(mtype, form, MANIFEST, [1], {"kind": "scratch"})[1]["train"]


def test_the_recipe_records_mosaic_off_by_default_and_checks_it():
    assert "mosaic" in job.MODEL_TYPES["yolox-nano-conv"]["why"]
    t = recipe("yolox-nano-conv")
    assert (t["mosaic"], t["mosaic_off_last"]) == (0.0, 10)                     # off by default, recorded anyway
    t = recipe("yolox-tiny-conv", mosaic="0.75")
    assert (t["mosaic"], t["mosaic_off_last"]) == (0.75, 10)
    assert "mosaic" not in recipe("rfdetr-nano")                                 # its trainer has no mosaic
    for form, why in (({"mosaic": "1.5"}, "chance from 0 to 1"), ({"mosaic": "x"}, "chance from 0 to 1"),
                      ({"mosaic": "0.5", "augment": "none"}, "geometry")):
        with pytest.raises(ValueError, match=why):
            recipe("yolox-nano-conv", **form)
    with pytest.raises(ValueError, match="no mosaic option"):
        recipe("rfdetr-nano", mosaic="0.5")


def trainer(monkeypatch, mosaic, epochs=20, off_last=10):
    from app.train import yolox
    t = yolox.Trainer.__new__(yolox.Trainer)
    full = [{"name": "full", "boxes": []}]
    only = [{"name": "boxes only", "boxes": [], "boxes_only": True}]
    t.train, t.mosaic, t.mosaic_off_last, t.epochs = full + only, mosaic, off_last, epochs
    t.canvas, t.seed, t.preset, t.ids = 64, 0, "standard", [0]
    calls = []

    def fake_make(sample, canvas, seed, epoch, index, preset, train=True, mosaic=0.0, pool=None):
        calls.append({"epoch": epoch, "mosaic": mosaic, "pool": pool, "preset": preset})
        return {"image": np.zeros((64, 64, 3), np.uint8), "boxes": [], "ignore": [], "scale": 1.0, "mosaic": False}
    monkeypatch.setattr(yolox.samples, "make", fake_make)
    return t, full, only, calls


def test_the_trainer_passes_mosaic_with_a_pool_of_the_same_kind_and_stops_it_for_the_last_epochs(monkeypatch):
    t, full, only, calls = trainer(monkeypatch, 0.75)
    t._example(full[0], 0, 0, True)
    t._example(only[0], 9, 0, True)
    t._example(full[0], 10, 0, True)                      # epochs 10-19: the last 10, mosaic off
    t._example(full[0], 0, 0, False)                      # validation never
    assert [c["mosaic"] for c in calls] == [0.75, 0.75, 0.0, 0.0]
    assert calls[0]["pool"] == full and calls[1]["pool"] == only and calls[2]["pool"] is None
    t, full, only, calls = trainer(monkeypatch, 0.0)       # a recipe without mosaic (or from before it)
    t._example(full[0], 0, 0, True)
    assert calls[0]["mosaic"] == 0.0 and calls[0]["pool"] is None


def test_the_train_page_shows_mosaic_with_its_why(tmp_path):
    from tests.test_train_page import frozen, make_project
    client, folder = make_project(tmp_path, 1)
    frozen(folder)
    html = client.get("/p/p/train").text
    assert 'name="mosaic" type="number" min="0" max="1" step="0.05" value="0"' in html
    assert "Four frames quilted into one tile" in html and "off for the last 10 epochs" in html
