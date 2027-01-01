"""`python -m app.modelresults.place <results folder> <threads>`: the map's layout (class_map.layout) of vectors.npy, as
map.f32. A program of its own, away from torch (match.py)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

from app.annotate import class_map


def main() -> None:
    out, threads = Path(sys.argv[1]), int(sys.argv[2])
    e = np.load(out / "vectors.npy")
    xy = class_map.layout(e, threads or None)
    if xy.shape != (len(e), 2) or not np.isfinite(xy).all():
        raise SystemExit(f"The layout came out wrong: {xy.shape} for {len(e)} items, or numbers that are not finite.")
    tmp = out / "map.f32.tmp"
    tmp.write_bytes(np.ascontiguousarray(xy, dtype="<f4").tobytes())
    os.replace(tmp, out / "map.f32")


if __name__ == "__main__":
    main()
