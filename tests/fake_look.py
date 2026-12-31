"""A stand-in for DINOv2 in the look-alike worker (look.MODEL_HOOK): the vector is the close-up's mean color, so masks of
one color look alike. Each batch is logged in <project>/look_calls.txt."""

from pathlib import Path

import numpy as np

from app.annotate import look


class FakeLook:
    def __init__(self, job):
        self.log = Path(job["folder"]) / "look_calls.txt"

    def run(self, crops):
        with self.log.open("a") as fh:
            fh.write(f"{len(crops)}\n")
        c = crops.reshape(len(crops), -1, 3).astype(np.float32).mean(1) / 255
        out = np.zeros((len(crops), look.DIM), np.float32)
        out[:, :3] = c
        return out


class Broken(FakeLook):
    def run(self, crops):
        raise RuntimeError("no such model")
