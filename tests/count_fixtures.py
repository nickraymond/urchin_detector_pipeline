"""A made-up dive for the counting tests (D223): a textured sea floor that shifts, turns and zooms under a camera, dark round
animals at known places on it, and a detector that misses, wobbles and sometimes sees things."""

import cv2
import numpy as np

SIZE = (640, 360)


def camera(i: int) -> np.ndarray:
    """2x3 from the sea floor to frame i."""
    a, z = .0006 * i, 1 + .0008 * i
    c, s = z * np.cos(a), z * np.sin(a)
    return np.array([[c, -s, -60 - 3.0 * i], [s, c, -80 - .5 * i]])


def floor(animals) -> np.ndarray:
    rng = np.random.default_rng(3)
    f = cv2.resize(rng.integers(70, 200, (90, 200, 3), np.uint8), (1600, 720), interpolation=cv2.INTER_CUBIC)
    for x, y, r in animals:
        cv2.circle(f, (x, y), r, (60, 20, 50), -1)
    return f


def scatter(n: int = 26) -> list[tuple[int, int, int]]:
    rng, out = np.random.default_rng(5), []
    while len(out) < n:
        x, y, r = int(rng.integers(80, 1100)), int(rng.integers(110, 480)), int(rng.integers(12, 30))
        if all(np.hypot(x - a, y - b) > r + c + 8 for a, b, c in out):
            out.append((x, y, r))
    return out


def frame(ground: np.ndarray, i: int) -> np.ndarray:
    return cv2.warpAffine(ground, camera(i), SIZE)


def truth(animals, i: int) -> dict:
    """{animal: box} on frame i, cut at the picture's edge."""
    m, out = camera(i), {}
    z = np.hypot(m[0, 0], m[1, 0])
    for n, (x, y, r) in enumerate(animals):
        cx, cy = m[:, :2] @ (x, y) + m[:, 2]
        b = np.clip([cx - r * z, cy - r * z, cx + r * z, cy + r * z], 0, [*SIZE, *SIZE])
        if b[2] - b[0] > 8 and b[3] - b[1] > 8:
            out[n] = b.tolist()
    return out


def detections(animals, frames: int, every: int, seed: int = 1, miss: float = .25) -> dict[int, list]:
    rng, out = np.random.default_rng(seed), {}
    for i in range(0, frames, every):
        out[i] = [[*(np.array(b) + rng.normal(0, 1.5, 4)).round(2).tolist(), round(float(rng.uniform(.12, .95)), 3)]
                  for b in truth(animals, i).values() if rng.random() > miss]
        for _ in range(int(rng.integers(0, 3))):
            x, y = rng.uniform(0, 600), rng.uniform(0, 320)
            out[i].append([round(x, 2), round(y, 2), round(x + 35, 2), round(y + 35, 2), round(float(rng.uniform(.1, .6)), 3)])
    return out
