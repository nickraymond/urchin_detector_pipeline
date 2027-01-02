"""A fake predictor for the evaluate job's tests (no torch): one box of class 0 in the middle of every tile,
score 0.9, so a frame's merged result is known; `fake_delay` (s per tile batch) lets a test pause mid-run."""

import time

import numpy as np


class FakePredictor:
    device = "none (fake)"

    def __init__(self, model_dir, recipe, job):
        self.batch, self.delay = 2, float(job.get("fake_delay") or 0)

    def predict(self, tiles):
        time.sleep(self.delay)
        c = tiles.shape[1] / 2
        return [np.array([[c, c, 10, 10, 0.9, 0]], np.float32) for _ in tiles]


class FakeSegmenter(FakePredictor):
    """The same box, with a mask as large as the box."""

    def predict(self, tiles):
        return [(d, [(int(d[0, 0] - 5), int(d[0, 1] - 5), np.ones((10, 10), bool))]) for d in super().predict(tiles)]
