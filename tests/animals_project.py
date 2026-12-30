"""A project with made-up dives for the Animals in video tests (D231) and its demo: count_fixtures' sea floor filmed at 10 a
second, a still every 2 s and SAM's masks on them, as ellipses. `python -m tests.animals_project <project folder> <video folder>`
puts them in an existing project."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

from app import db
from app.annotate import usefor
from app.sam import results
from app.stages import ingest
from tests import count_fixtures as made

SEA, FPS, EVERY = made.scatter(), 10, 20


def film(path: Path, frames: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ground = made.floor(SEA)
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, made.SIZE)
    for i in range(frames):
        w.write(made.frame(ground, i))
    w.release()


def masks(i: int, groups: dict[str, int]) -> dict:
    """SAM's raw file for a still at frame i; animal n is of the class at n modulo the classes."""
    w, h = made.SIZE
    names = list(groups)
    units = {g: {"kind": "object", "masks": []} for g in names}
    for n, b in made.truth(SEA, i).items():
        x0, y0, x1, y1 = (int(round(v)) for v in b)
        m = np.zeros((h, w), np.uint8)
        cv2.ellipse(m, ((x0 + x1) // 2, (y0 + y1) // 2), (max(1, (x1 - x0) // 2 - 1), max(1, (y1 - y0) // 2 - 1)), 0, 0, 360, 1, -1)
        g = names[n % len(names)]
        units[g]["masks"].append({"mask_id": n + 1, "class_id": groups[g], "score": round(.5 + .01 * n, 2), "box": [x0, y0, x1, y1],
                                  "area": int(m.sum()), "source": "text",
                                  "rle": results.encode({"box": [x0, y0, x1, y1], "mask": m[y0:y1, x0:x1]}, w, h)})
    return {"format": 1, "width": w, "height": h, "units": units}


def fill(folder: Path, videos: Path, uses: dict[str, str], groups: dict[str, int], frames: int = 80) -> dict[str, str]:
    """{name of a video: its path}. uses = {name: "train" / "valid" / "test"}."""
    folder, out, marks = Path(folder), {}, {}
    for d in ("frames", "sam_raw", "annotate"):
        (folder / d).mkdir(parents=True, exist_ok=True)
    conn = db.connect(folder / "state.sqlite")
    try:
        for name, use in uses.items():
            path = Path(videos) / f"{name}.mp4"
            film(path, frames)
            v = next(x for x in ingest.scan(path.parent) if x.path == path)
            ingest.add(conn, [v])
            ground = made.floor(SEA)
            for i in range(0, frames, EVERY):
                f = f"{name}_{v.code}_{i * 1000 // FPS}.jpg"
                cv2.imwrite(str(folder / "frames" / f), made.frame(ground, i))
                conn.execute("INSERT INTO frames (file, video, timestamp_ms, status) VALUES (?, ?, ?, 'kept')",
                             (f, str(path), i * 1000 // FPS))
                (folder / "sam_raw" / f"{f}.json").write_text(json.dumps({**masks(i, groups), "frame": f}))
            out[name], marks[str(path)] = str(path), {"use": use, "hand": True}
        conn.commit()
    finally:
        conn.close()
    usefor.path(folder).write_text(json.dumps({"a": 70, "b": 90, "videos": marks}))
    return out


if __name__ == "__main__":
    fill(Path(sys.argv[1]), Path(sys.argv[2]), {"Reef_2026-10-01_a": "valid", "Kelp_2026-10-02_b": "test", "Sand_2026-10-03_c": "train"},
         {"urchin": 1, "sea star": 3, "anemone": 5}, 220)
