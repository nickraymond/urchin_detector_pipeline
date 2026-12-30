"""The model Optimize scores: the 8-bit file the camera gets, run on the laptop (D221)."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import numpy as np

from app import ORT_OFF

REPO = Path(__file__).resolve().parents[2]


class PredictError(RuntimeError):
    """The 8-bit model cannot be run."""


class Damaged(PredictError):
    """The file itself did not open, or stopped while running."""


class Int8:
    """predict(windows) -> per window [cx, cy, w, h, score, class index], as the evaluate job's predictors return it."""
    batch = 16

    def __init__(self, tflite: Path, arch: dict, python: Path):
        if not Path(python).is_file():
            raise PredictError(f"Tool environment not found: {python}. Set the tools up on Advanced.")
        self.arch = arch
        env = {**os.environ, **ORT_OFF, "PYTHONPATH": str(REPO), "PYTHONDONTWRITEBYTECODE": "1"}
        self.child = subprocess.Popen([str(python), "-m", "app.optimize.int8_child", str(tflite)], cwd=REPO, env=env,
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE)       # its errors go to the job's log
        line = self.child.stdout.readline()
        if not line:
            raise Damaged("The 8-bit model did not open. The job's log says why.")
        self.outputs = json.loads(line)["outputs"]
        self.quants = [o["quant"] for o in self.outputs]

    def _read(self) -> list[np.ndarray]:
        got = []
        for o in self.outputs:
            want = int(np.prod(o["shape"])) * np.dtype(o["dtype"]).itemsize
            raw = self.child.stdout.read(want)
            if len(raw) != want:
                raise Damaged("The 8-bit model stopped while running. The job's log says why.")
            got.append(np.frombuffer(raw, o["dtype"]).reshape(o["shape"]))
        return got

    def predict(self, stack: np.ndarray) -> list[np.ndarray]:
        from app.bench import score
        try:
            self.child.stdin.write((json.dumps({"n": len(stack)}) + "\n").encode() + np.ascontiguousarray(stack).tobytes())
            self.child.stdin.flush()
        except OSError:
            raise Damaged("The 8-bit model stopped while running. The job's log says why.") from None
        outs = [self._read() for _ in stack]
        if score.is_instance(self.arch):
            return [score.decode_instance_tile(o, self.quants, self.arch)[0] for o in outs]
        return [score.decode_tile(o, self.quants, self.arch) for o in outs]

    def close(self) -> None:
        try:
            self.child.stdin.close()
            self.child.wait(10)
        except (OSError, subprocess.TimeoutExpired):
            self.child.kill()
            self.child.wait()
