"""A stand-in for OWLv2 in the screen worker (app.screen.job.MODEL_HOOK): no torch, no weights.
A prompt's score is the image's mean red level / 255; the patch features are made from the image's
mean colour. Each model pass is logged in <project>/owl_calls.txt so tests can count them."""

import time
from pathlib import Path

import numpy as np


class FakeOwl:
    delay = 0.0

    def __init__(self, job):
        self.log = Path(job["folder"]) / "owl_calls.txt"
        self.prompts = []

    def set_prompts(self, prompts):
        self.prompts = list(prompts)

    def run(self, image, top_k):
        a = np.asarray(image, dtype=np.float32)
        with open(self.log, "a") as f:
            f.write(f"{image.size[0]}x{image.size[1]}\n")
        if self.delay:
            time.sleep(self.delay)
        red = float(a[..., 0].mean() / 255)
        feats = np.tile(a.reshape(-1, 3).mean(0) / 255, (top_k, 256)).astype(np.float16)  # (k, 768)
        pooled = np.ones(768, np.float32) / np.sqrt(768)
        return {p: round(red, 5) for p in self.prompts}, feats, pooled


    def rescore(self, top):
        """From the stored features alone: their mean (the image's mean colour / 255, red first)."""
        with open(self.log.with_name("owl_rescores.txt"), "a") as f:
            f.write("1\n")
        red = float(np.asarray(top, dtype=np.float32)[:, 0].mean())
        return {p: round(red, 5) for p in self.prompts}


class SlowOwl(FakeOwl):
    delay = 0.4


def calls(folder):
    p = Path(folder) / "owl_calls.txt"
    return len(p.read_text().splitlines()) if p.exists() else 0


class HandOwl(FakeOwl):
    delay = 1.5     # slow enough to press Pause by hand in a self-test


class FakeOwlBoxes(FakeOwl):
    """With the box head (D125): one box per prompt, its score the prompt's score, when box_min is set."""
    box_min = None
    last_boxes: list = []

    def run(self, image, top_k):
        scores, feats, pooled = super().run(image, top_k)
        self.last_boxes = ([[p, s, [0.1, 0.2, 0.3, 0.4]] for p, s in scores.items() if s >= self.box_min]
                           if self.box_min is not None else [])
        return scores, feats, pooled
