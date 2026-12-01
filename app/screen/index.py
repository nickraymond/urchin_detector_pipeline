"""What the screen saves (D101), under <project>/screen/:

    index.json             model, settings and settings key; the prompts of each run
    <code>/stills.jsonl    one line per window decided, in time order: {w, t, status, blur, hash,
                           scores {prompt: score}, feats} with status "screened" or "duplicate"
    <code>/feats/<ms>.npz  a screened still's `top`: top-k patch features by objectness, float16
                           (k, 768), and `pooled`: the pooled image embedding, float32 (768,)
    <code>/done.json       the video is finished: windows, keyframes, stills, times (decode, model, wall)
    <code>/partial.json    times of runs that paused inside the video (added into done.json)

<code> is the video's path code (ingest). Plain formats on purpose: a line per still, appended
after its features file is in place, so a stop between the two leaves at most an unused .npz
that the next run writes again. 52,224 B of features per still (D101). A run with other settings (model, size, window, top-k) moves the
old index to <project>/screen_older/<stamp>/, never erasing it. No frame image is kept.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from datetime import datetime
from pathlib import Path

import numpy as np

MODEL_ID = "google/owlv2-base-patch16-ensemble"   # Apache-2.0 (model card), D100
SIZE = 960            # whole frame, fit into 960 x 960 (D100; OWLv2 base's own input size)
EVERY_S = 2.5         # one still per window (D100, a setting)
TOP_K = 32            # patch features kept per still (D101)
BOX_MIN = 0.1        # boxes kept from this score (the page shows from BOX_THRESHOLD; D125)
KEY_FIELDS = ("model_id", "size", "every_s", "top_k", "box_min")


def screen_dir(folder: Path) -> Path:
    return Path(folder) / "screen"


def video_dir(folder: Path, code: str) -> Path:
    return screen_dir(folder) / code


def settings_key(settings: dict) -> str:
    """Stills screened under one key can be compared and re-scored together."""
    text = json.dumps({k: settings.get(k) for k in KEY_FIELDS}, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def windows(duration_s: float, every_s: float) -> int:
    """Windows of a video: [k * every_s, (k + 1) * every_s) for k = 0 .. n-1."""
    return max(1, math.ceil(round(float(duration_s or 0) / every_s, 6)))


def window_of(t: float, every_s: float) -> int:
    return int(math.floor(round(t / every_s, 6)))


def _write_json(path: Path, data: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1) + "\n")
    os.replace(tmp, path)


def read_index(folder: Path) -> dict | None:
    p = screen_dir(folder) / "index.json"
    try:
        return json.loads(p.read_text())
    except (FileNotFoundError, ValueError):
        return None


def open_index(folder: Path, settings: dict, prompts: list[str]) -> dict:
    """index.json for these settings; an index made with other settings is moved aside first.
    Returns the index (with "moved_to" when an older one was moved)."""
    key = settings_key(settings)
    root = screen_dir(folder)
    old = read_index(folder)
    moved = None
    if root.exists() and (old is None or old.get("key") != key) and any(root.iterdir()):
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        moved = Path(folder) / "screen_older" / stamp
        moved.parent.mkdir(exist_ok=True)
        os.replace(root, moved)
        old = None
    root.mkdir(exist_ok=True)
    idx = old or {"key": key, **{k: settings.get(k) for k in KEY_FIELDS},
                  "created": datetime.now().isoformat(timespec="seconds"), "runs": []}
    idx["runs"].append({"started": datetime.now().isoformat(timespec="seconds"),
                        "prompts": list(prompts)})
    _write_json(root / "index.json", idx)
    return {**idx, "moved_to": str(moved) if moved else None}


def read_stills(folder: Path, code: str) -> list[dict]:
    """The video's decided windows, in the order written. A line cut by a crash is skipped
    (that window is screened again)."""
    p = video_dir(folder, code) / "stills.jsonl"
    if not p.is_file():
        return []
    out = []
    for text in p.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(text))
        except ValueError:
            continue
    return out


def add_still(folder: Path, code: str, rec: dict, top: np.ndarray | None = None,
              pooled: np.ndarray | None = None) -> None:
    """Append one decided window; a screened still's features go to feats/<ms>.npz first."""
    vdir = video_dir(folder, code)
    if top is not None:
        fdir = vdir / "feats"
        fdir.mkdir(parents=True, exist_ok=True)
        name = f"{round(rec['t'] * 1000)}.npz"
        tmp = fdir / (name + ".tmp")
        with open(tmp, "wb") as f:   # uncompressed: float features barely compress
            np.savez(f, top=np.asarray(top, dtype=np.float16),
                     pooled=np.asarray(pooled, dtype=np.float32).reshape(-1))
        os.replace(tmp, fdir / name)
        rec = {**rec, "feats": name}
    vdir.mkdir(parents=True, exist_ok=True)
    with open(vdir / "stills.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def read_feats(folder: Path, code: str, rec: dict) -> dict[str, np.ndarray]:
    """{"top": (k, 768) float16, "pooled": (768,) float32} of a screened still."""
    with np.load(video_dir(folder, code) / "feats" / rec["feats"]) as z:
        return {"top": z["top"], "pooled": z["pooled"]}


def read_partial(folder: Path, code: str) -> dict:
    """Times of earlier runs that paused inside this video (added into done.json at the end)."""
    try:
        d = json.loads((video_dir(folder, code) / "partial.json").read_text())
    except (FileNotFoundError, ValueError):
        d = {}
    return {"decode_s": float(d.get("decode_s") or 0), "model_s": float(d.get("model_s") or 0),
            "wall_s": float(d.get("wall_s") or 0), "runs": int(d.get("runs") or 0)}


def write_partial(folder: Path, code: str, times: dict) -> None:
    vdir = video_dir(folder, code)
    vdir.mkdir(parents=True, exist_ok=True)
    runs = read_partial(folder, code)["runs"] + 1
    _write_json(vdir / "partial.json", {**{k: round(v, 2) for k, v in times.items()}, "runs": runs})


def read_done(folder: Path, code: str) -> dict | None:
    try:
        return json.loads((video_dir(folder, code) / "done.json").read_text())
    except (FileNotFoundError, ValueError):
        return None


def mark_done(folder: Path, code: str, info: dict) -> None:
    vdir = video_dir(folder, code)
    vdir.mkdir(parents=True, exist_ok=True)
    _write_json(vdir / "done.json", {**info, "finished": datetime.now().isoformat(timespec="seconds")})


def progress(folder: Path, videos: list[dict], every_s: float) -> tuple[int, int]:
    """Windows decided / windows in all videos. A finished video counts all its windows (also
    those with no keyframe in them)."""
    done = total = 0
    for v in videos:
        n = windows(v["duration_s"], every_s)
        total += n
        done += n if read_done(folder, v["path_code"]) else min(n, len(read_stills(folder, v["path_code"])))
    return done, total


def summary(folder: Path, videos: list[dict]) -> dict:
    """For the page: videos screened, stills, footage time, the screen's own time and its
    ratio to footage time (D100 target <= 0.35x)."""
    idx = read_index(folder)
    out = {"index": idx, "videos": len(videos), "done": 0, "stills": 0, "duplicates": 0,
           "footage_s": 0.0, "wall_s": 0.0, "decode_s": 0.0, "model_s": 0.0}
    for v in videos:
        d = read_done(folder, v["path_code"])
        if not d:
            continue
        out["done"] += 1
        out["footage_s"] += float(v["duration_s"] or 0)
        for k in ("stills", "duplicates"):
            out[k] += int(d.get(k) or 0)
        for k in ("wall_s", "decode_s", "model_s"):
            out[k] += float(d.get(k) or 0)
    out["ratio"] = round(out["wall_s"] / out["footage_s"], 3) if out["footage_s"] else None
    return out
