"""Frame plan v2 (Nick, 2026-12-12, plan "smarter auto-labeling and RF-DETR flywheel" section 1): choose
which screened stills go to SAM by the objects seen, not by the clock. Read-only on the project.

Two steps, both from what the OWL screen already saved (D101, PR 229), with no new model and no decode:

1. Scene dedupe. A still whose pooled OWL embedding (the "fingerprint") is at least `min_cos` similar to
   ANY kept still of the same video is a repeat of it (today's screen compares the pixel dHash with the
   previous still only, so a diver swimming back over a patch is labeled twice).
2. Object tracks. OWL's boxes (score >= box_review.BOX_THRESHOLD, under D125d's 10 % area, overlaps merged)
   are linked from still to still by box overlap (IoU >= `iou_min`) while the two stills look alike
   (fingerprint cosine >= `scene_min`) and are at most `max_gap_s` apart. Linking ignores the class:
   one track = one object, its class is the most common prompt on it. Then the fewest stills that hold
   every track are picked from the non-repeat stills (greedy set cover; ties go to sharper views: score x sqrt(area), halved for a
   box cut by the frame edge).

Today's frames (D125g) are every still with a box plus every 10th empty still; the plan keeps the same
10 % empties among the non-repeat empty stills, so both counts compare like with like.

    uv run python -m app.screen.frameplan <project folder> [--out plan.json] [--min-cos 0.95]

Writes nothing into the project; --out writes one JSON file where you point it.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

from app.screen import box_review, index

MIN_COS = 0.90      # scene repeat on centred fingerprints (a guess; the report's sweep and spread tune it)
SCENE_MIN = 0.30    # centred fingerprints: two stills are one scene for linking boxes (loose; shift + IoU do the work)
IOU_MIN = 0.3       # box overlap that links a box to a track
MAX_GAP_S = 5.0     # two screen windows (index.EVERY_S = 2.5 s)
NMS_IOU = 0.5       # OWL keeps one box per patch with no NMS (owl.py): merge overlaps within a still first
EDGE = 0.01         # a box this close to the frame edge is cut by it
EMPTY_EVERY = 10    # D125g
SWEEP = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98)


def iou(a, b) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def nms(boxes: list, thr: float = NMS_IOU) -> list:
    """[prompt, score, [x0, y0, x1, y1]] boxes, highest score first; a box overlapping a kept one by >= thr is
    dropped whatever its prompt (one object, two names: the stronger name stays)."""
    kept = []
    for b in sorted(boxes, key=lambda b: -b[1]):
        if all(iou(b[2], k[2]) < thr for k in kept):
            kept.append(b)
    return kept


def object_boxes(still: dict) -> list:
    return nms(box_review.prompt_boxes(box_review.owl_boxes(still)))


def load(folder: Path, code: str, mean: np.ndarray | None = None) -> list[dict]:
    """Screened stills of a video in time order, each with its fingerprint under "pooled". With `mean`
    (the project's mean fingerprint, centre()) the fingerprint is centred: the dry run of 2026-12-12 found raw
    OWL pooled embeddings 0.98-0.999 alike within a video, so the shared "underwater" part must come off."""
    out = []
    for r in index.read_stills(folder, code):
        if r.get("status") != "screened" or not r.get("feats"):
            continue
        try:
            pooled = index.read_feats(folder, code, r)["pooled"].astype(np.float32)
        except (FileNotFoundError, KeyError, ValueError) as e:
            raise RuntimeError(f"{code}: cannot read the features of the still at {r['t']} s ({e}). "
                               "Run the OWL screen on this video again.") from None
        n = float(np.linalg.norm(pooled))
        pooled = pooled / n if n else pooled
        if mean is not None:
            pooled = pooled - mean
            n = float(np.linalg.norm(pooled))
            pooled = pooled / n if n else pooled
        out.append({**r, "pooled": pooled})
    return sorted(out, key=lambda r: r["t"])


def centre(folder: Path, codes: list[str]) -> np.ndarray | None:
    """Mean unit fingerprint over every screened still of the project (None when there are under 20)."""
    vs = [s["pooled"] for c in codes for s in load(folder, c)]
    return np.mean(np.stack(vs), axis=0).astype(np.float32) if len(vs) >= 20 else None


def dedupe(stills: list[dict], min_cos: float = MIN_COS) -> tuple[list[int | None], list[float]]:
    """Per still: the index of the earlier kept still it repeats, or None (kept). Also each still's highest
    cosine with the kept stills before it (the spread that tunes min_cos)."""
    kept: list[int] = []
    same, near = [], []
    for i, s in enumerate(stills):
        if kept:
            sims = np.stack([stills[k]["pooled"] for k in kept]) @ s["pooled"]
            j = int(np.argmax(sims))
            best = float(sims[j])
        else:
            j, best = -1, -1.0
        near.append(best)
        if best >= min_cos:
            same.append(kept[j])
        else:
            same.append(None)
            kept.append(i)
    return same, near


def quality(box) -> float:
    x0, y0, x1, y1 = box[2]
    q = box[1] * math.sqrt(max(0.0, (x1 - x0) * (y1 - y0)))
    cut = x0 <= EDGE or y0 <= EDGE or x1 >= 1 - EDGE or y1 >= 1 - EDGE
    return q * (0.5 if cut else 1.0)


def centre_of(b) -> tuple[float, float]:
    x0, y0, x1, y1 = b[2]
    return (x0 + x1) / 2, (y0 + y1) / 2


def shift(prev: list, boxes: list) -> tuple[float, float]:
    """The camera's move between two stills: the displacement that most box pairs of similar size agree on
    (within half the median box width), as their mean; (0, 0) when no two pairs agree. Static objects
    (urchins, sea stars) move with the camera; fish that swim on their own fall outside the agreement."""
    cand = []
    for a in prev:
        for b in boxes:
            ra = (a[2][2] - a[2][0]) * (a[2][3] - a[2][1])
            rb = (b[2][2] - b[2][0]) * (b[2][3] - b[2][1])
            if ra > 0 and rb > 0 and 0.5 <= ra / rb <= 2.0:
                (ax, ay), (bx, by) = centre_of(a), centre_of(b)
                cand.append((bx - ax, by - ay))
    if len(cand) < 2:
        return 0.0, 0.0
    tol = 0.5 * float(np.median([b[2][2] - b[2][0] for b in prev + boxes]))
    best: list = []
    for cx, cy in cand:
        agree = [(x, y) for x, y in cand if abs(x - cx) <= tol and abs(y - cy) <= tol]
        if len(agree) > len(best):
            best = agree
    if len(best) < 2:
        return 0.0, 0.0
    return float(np.mean([x for x, _ in best])), float(np.mean([y for _, y in best]))


def link(stills: list[dict], iou_min: float = IOU_MIN, scene_min: float = SCENE_MIN,
         max_gap_s: float = MAX_GAP_S) -> list[dict]:
    """Tracks: {"id", "cls", "items": [(still index, box)]}. Greedy, highest overlap first; a track ends when it
    is not matched within max_gap_s or the scene changes."""
    tracks: list[dict] = []
    for i, s in enumerate(stills):
        boxes = object_boxes(s)
        live = [t for t in tracks if s["t"] - stills[t["items"][-1][0]]["t"] <= max_gap_s + 1e-6
                and float(stills[t["items"][-1][0]]["pooled"] @ s["pooled"]) >= scene_min]
        dx, dy = shift([t["items"][-1][1] for t in live], boxes)
        moved = [[x0 + dx, y0 + dy, x1 + dx, y1 + dy] for x0, y0, x1, y1 in (t["items"][-1][1][2] for t in live)]
        pairs = sorted(((iou(moved[ti], b[2]), ti, bi) for ti in range(len(live))
                        for bi, b in enumerate(boxes)), reverse=True)
        used_t, used_b = set(), set()
        for v, ti, bi in pairs:
            if v < iou_min:
                break
            if ti in used_t or bi in used_b:
                continue
            used_t.add(ti)
            used_b.add(bi)
            live[ti]["items"].append((i, boxes[bi]))
        for bi, b in enumerate(boxes):
            if bi not in used_b:
                tracks.append({"id": len(tracks), "items": [(i, b)]})
    for t in tracks:
        names = [b[0] for _, b in t["items"]]
        t["cls"] = max(set(names), key=lambda n: (names.count(n), -names.index(n)))
    return tracks


def cover(tracks: list[dict], allowed: set[int]) -> list[int]:
    """Fewest stills (from `allowed`) that hold every track that appears in them; ties to the better views."""
    holds: dict[int, dict[int, float]] = {}
    for t in tracks:
        for i, b in t["items"]:
            if i in allowed:
                holds.setdefault(i, {})[t["id"]] = max(holds.get(i, {}).get(t["id"], 0.0), quality(b))
    left = {tid for h in holds.values() for tid in h}
    chosen = []
    while left:
        i = max(holds, key=lambda k: (len(left & holds[k].keys()),
                                      sum(q for tid, q in holds[k].items() if tid in left), -k))
        got = left & holds[i].keys()
        if not got:
            break
        chosen.append(i)
        left -= got
    return sorted(chosen)


def empties(stills: list[dict], allowed: set[int]) -> list[int]:
    idx = [i for i, s in enumerate(stills) if i in allowed and not object_boxes(s)]
    return idx[::EMPTY_EVERY]


def plan_video(folder: Path, code: str, min_cos: float = MIN_COS, iou_min: float = IOU_MIN,
               scene_min: float = SCENE_MIN, max_gap_s: float = MAX_GAP_S, mean: np.ndarray | None = None) -> dict:
    stills = load(folder, code, mean)
    every = set(range(len(stills)))
    with_box = [i for i, s in enumerate(stills) if object_boxes(s)]
    today = sorted(set(with_box) | set(empties(stills, every)))
    same, near = dedupe(stills, min_cos)
    fresh = {i for i, j in enumerate(same) if j is None}
    tracks = link(stills, iou_min, scene_min, max_gap_s)
    # a track seen only in repeat stills is taken as the same object the repeated still already shows
    chosen = set(cover(tracks, fresh))
    in_repeats = sum(1 for t in tracks if not any(i in fresh for i, _ in t["items"]))
    plan = sorted(chosen | set(empties(stills, fresh)))
    boxes = lambda idx: sum(len(object_boxes(stills[i])) for i in idx)
    lengths = [len(t["items"]) for t in tracks]
    nxt = [float(a["pooled"] @ b["pooled"]) for a, b in zip(stills, stills[1:])]  # noqa: RUF007
    return {
        "video": code, "stills": len(stills),
        "today": {"frames": len(today), "with_boxes": len(with_box), "boxes_to_sam": boxes(today)},
        "dedupe": {"min_cos": min_cos, "repeats": len(stills) - len(fresh),
                   "frames": len([i for i in today if i in fresh]),
                   "sweep": {str(c): sum(1 for v in near if v >= c) for c in SWEEP},
                   "nearest_cos": [round(float(np.percentile(near[1:], p)), 4) for p in (5, 25, 50, 75, 95)]
                   if len(near) > 1 else []},
        "tracks": {"count": len(tracks),
                   "next_cos": [round(float(np.percentile(nxt, p)), 4) for p in (5, 25, 50, 75, 95)] if nxt else [], "by_class": {c: sum(t["cls"] == c for t in tracks)
                                                      for c in sorted({t["cls"] for t in tracks})},
                   "stills_per_track_median": float(np.median(lengths)) if lengths else 0.0,
                   "single_still_tracks": sum(n == 1 for n in lengths)},
        "plan": {"frames": len(plan), "boxes_to_sam": boxes(plan), "tracks_only_in_repeats": in_repeats,
                 "times_s": [round(float(stills[i]["t"]), 2) for i in plan]},
        "settings": {"iou_min": iou_min, "scene_min": scene_min, "max_gap_s": max_gap_s,
                     "box_threshold": box_review.BOX_THRESHOLD, "nms_iou": NMS_IOU},
    }


def videos(folder: Path) -> list[str]:
    root = index.screen_dir(folder)
    return sorted(p.name for p in root.iterdir() if (p / "stills.jsonl").is_file()) if root.is_dir() else []


def plan(folder: Path, **kw) -> dict:
    codes = videos(folder)
    mean = centre(folder, codes) if kw.pop("centred", True) else None
    per = [plan_video(folder, c, mean=mean, **kw) for c in codes]
    tot = lambda f: sum(f(v) for v in per)
    return {"project": str(folder), "centred": mean is not None, "videos": per,
            "total": {"stills": tot(lambda v: v["stills"]),
                      "today_frames": tot(lambda v: v["today"]["frames"]),
                      "dedupe_frames": tot(lambda v: v["dedupe"]["frames"]),
                      "plan_frames": tot(lambda v: v["plan"]["frames"]),
                      "today_boxes": tot(lambda v: v["today"]["boxes_to_sam"]),
                      "plan_boxes": tot(lambda v: v["plan"]["boxes_to_sam"]),
                      "tracks": tot(lambda v: v["tracks"]["count"])}}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Frame plan v2: scene dedupe + object tracks (read-only).")
    ap.add_argument("project", type=Path, help="project folder (holds screen/)")
    ap.add_argument("--out", type=Path, help="write the plan as JSON here (never inside the project)")
    ap.add_argument("--min-cos", type=float, default=MIN_COS)
    ap.add_argument("--iou-min", type=float, default=IOU_MIN)
    ap.add_argument("--scene-min", type=float, default=SCENE_MIN)
    ap.add_argument("--max-gap-s", type=float, default=MAX_GAP_S)
    ap.add_argument("--raw", action="store_true", help="do not centre the fingerprints (the first dry run's way)")
    a = ap.parse_args(argv)
    if not index.screen_dir(a.project).is_dir():
        sys.exit(f"No OWL screen in {a.project} (no screen/ folder). Run the OWL screen first.")
    if a.out and a.project.resolve() in a.out.resolve().parents:
        sys.exit("--out must be outside the project folder: the frame plan is read-only on the project.")
    p = plan(a.project, min_cos=a.min_cos, iou_min=a.iou_min, scene_min=a.scene_min, max_gap_s=a.max_gap_s,
             centred=not a.raw)
    for v in p["videos"]:
        print(f"{v['video']}: {v['stills']} stills | today {v['today']['frames']} frames, "
              f"{v['today']['boxes_to_sam']} boxes | dedupe {v['dedupe']['frames']} | "
              f"tracks {v['tracks']['count']} -> plan {v['plan']['frames']} frames, {v['plan']['boxes_to_sam']} boxes")
    t = p["total"]
    print(f"TOTAL: today {t['today_frames']} frames / {t['today_boxes']} boxes -> plan {t['plan_frames']} frames / "
          f"{t['plan_boxes']} boxes ({t['tracks']} tracks)")
    if a.out:
        a.out.write_text(json.dumps(p, indent=1) + "\n")
        print(a.out)


if __name__ == "__main__":
    main()
