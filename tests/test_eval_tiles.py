"""S8 Fixes 2 / D90: the eval factor and the tile plan (app/train/tiles.py), and frame_at. No torch."""

import numpy as np
import pytest
from PIL import Image

from app.train import samples, tiles


def sample(boxes, w=400, h=300, path=""):
    return {"image": path, "width": w, "height": h, "boxes": boxes, "ignore": []}


def test_eval_scale_is_44_over_the_median_shorter_side():
    got = tiles.eval_scale([sample([[0, 0, 0, 88, 200], [0, 0, 0, 40, 30]]), sample([[0, 0, 0, 100, 100]])])
    assert got == {"raw": 0.5, "factor": 0.5, "median_side_px": 88, "boxes": 3}   # sides 30, 88, 100
    even = tiles.eval_scale([sample([[0, 0, 0, 40, 40], [0, 0, 0, 48, 48]])])
    assert even["median_side_px"] == 44 and even["factor"] == 1.0


def test_eval_scale_is_clamped_to_trainings_bounds_and_none_without_boxes():
    tiny = tiles.eval_scale([sample([[0, 0, 0, 11, 11]])])
    assert tiny["raw"] == 4.0 and tiny["factor"] == 1.5
    huge = tiles.eval_scale([sample([[0, 0, 0, 4000, 4000]])])
    assert huge["factor"] == 0.03
    assert tiles.eval_scale([sample([])])["factor"] is None


@pytest.mark.parametrize("length, canvas, ov, want", [
    (96, 96, 20, [0]), (50, 96, 20, [0]), (200, 96, 20, [0, 76, 104]), (282, 96, 44, [0, 52, 104, 156, 186]),
])
def test_origins_cover_the_side_and_end_flush(length, canvas, ov, want):
    got = tiles.origins(length, canvas, ov)
    assert got == want and got[-1] + canvas >= length
    assert all(b - a <= canvas - ov for a, b in zip(got, got[1:]))     # every object up to `ov` lies whole in one


def test_every_training_sized_box_lies_whole_and_clear_of_inner_edges_in_some_tile():
    w, h, canvas, box = 700, 450, 128, 40
    ov = tiles.overlap([sample([[0, 0, 0, box, box]])], 1.0, canvas)
    starts = tiles.plan(w, h, canvas, ov)
    for x in range(0, w - box, 7):
        for y in range(0, h - box, 11):
            det = np.array([[x + box / 2, y + box / 2, box, box, .9, 0]], np.float32)
            assert any(ox <= x and x + box <= ox + canvas and oy <= y and y + box <= oy + canvas
                       and not tiles.cut_by_inner_edge(det - [ox, oy, 0, 0, 0, 0], ox, oy, canvas, w, h, ov)[0]
                       for ox, oy in starts), (x, y)


def test_overlap_is_the_largest_box_at_the_factor_capped_at_half_a_canvas():
    train = [sample([[0, 0, 0, 50, 80]]), sample([[0, 0, 0, 30, 30]])]
    assert tiles.overlap(train, 0.5, 256) == 40 + 2 * tiles.EDGE_PX + 1
    assert tiles.overlap(train, 4.0, 256) == 128


def test_frame_at_resizes_the_whole_frame_and_its_boxes(tmp_path):
    Image.fromarray(np.zeros((300, 400, 3), np.uint8)).save(tmp_path / "f.png")
    s = {**sample([[3, 100, 50, 80, 40]], path=str(tmp_path / "f.png")), "ignore": [[0, 0, 20, 10]]}
    got = samples.frame_at(s, 0.5, 96)
    assert got["image"].shape == (150, 200, 3) and got["scale"] == 0.5
    assert got["boxes"] == [[3, 70.0, 35.0, 40.0, 20.0]] and got["ignore"] == [[5.0, 2.5, 10.0, 5.0]]
    old = samples.frame_at(s, None, 96)                        # no factor: shrunk to fit, as before
    assert old["image"].shape == (72, 96, 3)


def test_a_box_cut_by_an_inner_tile_edge_is_flagged_and_a_frame_edge_is_not():
    det = np.array([[1, 50, 4, 10, .9, 0],      # touches the left edge
                    [50, 50, 10, 10, .9, 0],    # inside
                    [95, 50, 6, 10, .9, 0]],    # touches the right edge
                   np.float32)
    assert tiles.cut_by_inner_edge(det, 0, 0, 96, 300, 96, 48).tolist() == [False, False, True]   # left = frame edge
    assert tiles.cut_by_inner_edge(det, 100, 0, 96, 300, 96, 48).tolist() == [True, False, True]
    assert tiles.cut_by_inner_edge(det, 204, 0, 96, 300, 96, 48).tolist() == [True, False, False]  # right = frame edge
    assert tiles.cut_by_inner_edge(np.zeros((0, 6)), 0, 0, 96, 96, 96, 48).tolist() == []


@pytest.mark.parametrize("box", [130, 180, 250])
def test_when_the_overlap_is_capped_no_large_object_is_dropped_in_every_tile(box):
    """QE PR 111: on a 256 px canvas the overlap is capped at 128, so a box over `guaranteed(128)` may lie
    whole in no tile clear of the edges. Each tile sees the part of the object inside it (what a detector
    would report); at every position at least one of those copies is kept."""
    w, h, canvas = 900, 256, 256          # one row: the top and bottom edges are the frame border
    train = [sample([[0, 0, 0, box, box]])]
    ov = tiles.overlap(train, 1.0, canvas)
    assert ov == 128 and tiles.wanted_overlap(train, 1.0) > ov and tiles.guaranteed(ov) == 123
    for x in range(0, w - box, 5):
        kept = 0
        for ox, oy in tiles.plan(w, h, canvas, ov):
            x1, x2 = max(x, ox), min(x + box, ox + canvas)
            if x2 - x1 < 1:
                continue
            det = np.array([[(x1 + x2) / 2 - ox, 3 + box / 2, x2 - x1, box, .9, 0]], np.float32)
            kept += not tiles.cut_by_inner_edge(det, ox, oy, canvas, w, h, ov)[0]
        assert kept >= 1, x


def test_small_boxes_are_still_dropped_when_cut_and_the_overlap_is_capped():
    det = np.array([[1, 50, 4, 100, .9, 0], [1, 50, 4, 124, .9, 0]], np.float32)   # longer sides 100, 124
    assert tiles.cut_by_inner_edge(det, 100, 0, 256, 900, 300, 128).tolist() == [True, False]


def test_a_computer_models_scale_goes_by_each_stills_height():
    """D266: the same animals filmed 960 and 2988 px high (the RF-DETR set of 2027-01-01: large Train stills, small Test stills)."""
    def still(h, side):
        return {"file": f"{h}_{side}", "height": h, "width": h * 2, "boxes": [[0, 0, 0, side * h, side * h * 1.2]], "ignore": []}
    train = [still(2988, k) for k in (.02, .03, .04)] + [still(2160, .03)]
    scale = tiles.eval_scale_by_height(train, 504)
    for h in (1080, 2160, 2988):
        assert tiles.factor_of(scale, {"height": h}, 504) * .03 * h == pytest.approx(44, abs=.1)
    assert tiles.eval_scale(train)["factor"] * .03 * 960 < 17                                   # what one factor would show
    assert tiles.factor_of(scale, {"height": 960}, 504) == 1.5                                     # as large as training ever makes it
    got, capped = tiles.overlap_of(train, scale, 504)
    assert got == round(.04 * 1.2 * 44 / .03) + 5 and not capped
    same = [still(1080, k) for k in (.02, .03, .05)]
    one = tiles.eval_scale(same)["factor"]
    assert tiles.factor_of(tiles.eval_scale_by_height(same, 504), same[0], 504) == pytest.approx(one, rel=1e-4)
    assert tiles.eval_scale_by_height([{**same[0], "boxes": []}], 504)["factor"] is None


def test_a_yolox_models_scale_goes_by_height_only_when_validate_or_test_has_another_height():
    """D270: s-007 trains on 2160 and 2988 px stills and is tested on 960 px ones."""
    def still(h):
        return {"file": str(h), "height": h, "width": h * 2, "boxes": [[0, 0, 0, .04 * h, .05 * h]], "ignore": []}
    train = [still(2160), still(2988), still(2988)]
    for known in ([], [2160], [2160, 2988]):
        assert tiles.eval_scale_for_set(train, known, 256) == tiles.eval_scale(train)            # D90, as before
    new = tiles.eval_scale_for_set(train, [2160, 960], 256)
    assert new == tiles.eval_scale_by_height(train, 256)
    assert tiles.factor_of(new, {"height": 960}, 256) * .04 * 960 == pytest.approx(44, abs=.1)
