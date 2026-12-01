"""S10: pictures of an instance segmenter's test frames (app/evaluate/overlays.py): true outlines in white, predicted
masks at the threshold in yellow with their box. Synthetic only."""

import numpy as np
from PIL import Image

from app.evaluate import instance as ev
from app.evaluate import overlays
from tests.test_instance_eval import Exact
from tests.test_instance_trainer import disc


def test_found_returns_the_picture_parts_frame_scores(tmp_path):
    p = tmp_path / "f.png"
    Image.new("RGB", (64, 64), (20, 60, 120)).save(p)
    sample = {"file": "f.png", "image": str(p), "width": 64, "height": 64, "ignore": [],
              "boxes": [[1, 12, 12, 20, 20]], "polygons": [[disc(22, 22, 10)]]}
    boxes, ious, n, pic = ev.found(sample, 1.0, 64, 0, Exact([(22, 22, 10)]), 0.45)
    assert (boxes, ious, n) == ev.frame(sample, 1.0, 64, 0, Exact([(22, 22, 10)]), 0.45)
    assert len(pic["masks"]) == len(boxes) == 1 and len(pic["truth"]) == 1 and pic["image"].shape == (64, 64, 3)


def test_the_picture_draws_truth_edges_white_and_masks_yellow_at_the_threshold():
    img = np.full((40, 60, 3), (20, 60, 120), np.uint8)
    truth = [(5, 5, np.ones((10, 10), bool))]
    masks = [(30, 5, np.ones((10, 10), bool)), (5, 25, np.ones((10, 10), bool))]
    boxes = [[1, 30, 5, 10, 10, 0.9], [1, 5, 25, 10, 10, 0.1]]           # the second is under the threshold
    a = np.asarray(overlays.picture(img, truth, masks, boxes, 0.3))
    assert tuple(a[5, 5]) == overlays.TRUTH and tuple(a[10, 10]) == (20, 60, 120)    # edge white, inside untouched
    assert a[10, 35, 0] > 100 and tuple(a[5, 30]) == overlays.PRED                   # filled yellow, yellow box
    assert tuple(a[30, 10]) == (20, 60, 120)                                         # under threshold: not drawn


def test_a_large_frame_is_drawn_at_most_draw_max_wide():
    img = np.zeros((900, 4000, 3), np.uint8)
    assert max(overlays.picture(img, [], [], [], 0.3).size) == overlays.DRAW_MAX
