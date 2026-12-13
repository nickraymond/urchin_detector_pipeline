"""The OWL screen page's video list (OWL_FLOW_SPEC step 3, D125): site / date / time / diver read from the
file name, which videos are left out, and the counts per video. Nothing here decodes a video or loads a model.

File names like `Example-Reef-North-25-10-16-1130-DiverA-c1.MP4` give site "Example Reef
North", date "25-10-16", time "11:30", diver "DiverA"; a name that does not fit gives blanks
(Nick: "data comes from file name, else show blank"), never a guess."""

from __future__ import annotations

import re
from pathlib import Path

from app.screen import box_review, index, jsonfile

NAME = re.compile(r"^(?P<site>.+?)-(?P<date>\d{2}-\d{2}-\d{2})-(?P<hh>\d{2})(?P<mm>\d{2})-(?P<diver>[^-]+?)"
                  r"(?:-c\d+)?(?:_[0-9a-f]{6})?\.[A-Za-z0-9]+$")
BOX_THRESHOLD = box_review.BOX_THRESHOLD   # a still "has boxes" from this score (D125; research 2026-12-01)
SPEED = 0.2            # screen time / footage time with boxes on MPS (research: 827 s for 1873 stills, ~80 min)


def meta(path: str) -> dict:
    m = NAME.match(Path(path).name)
    if not m:
        return {"site": "", "date": "", "time": "", "diver": ""}
    return {"site": m["site"].replace("-", " "), "date": m["date"], "time": f"{m['hh']}:{m['mm']}",
            "diver": m["diver"]}


def excluded_path(folder: Path) -> Path:
    return Path(folder) / "owl_excluded.json"


def _check(d):
    if not isinstance(d, dict) or not all(isinstance(c, str) for c in d.get("codes", [])):
        raise ValueError("expected {\"codes\": [video codes]}")
    return d


def excluded(folder: Path) -> set[str]:
    """Raises jsonfile.Unreadable for a damaged file (shown on the page, never overwritten)."""
    data = jsonfile.read(excluded_path(folder), _check)
    return set(data.get("codes", [])) if data else set()


def set_excluded(folder: Path, codes: set[str]) -> None:
    jsonfile.write(excluded_path(folder), {"codes": sorted(codes)}, _check)


def counts(folder: Path, code: str) -> dict:
    """Screened stills and those with a box >= BOX_THRESHOLD (None when this index has no boxes)."""
    stills = [s for s in index.read_stills(folder, code) if s.get("status") == "screened"]
    if not stills:
        return {"stills": None, "with_boxes": None}
    if any("boxes" not in s for s in stills):
        return {"stills": len(stills), "with_boxes": None}
    return {"stills": len(stills),
            "with_boxes": sum(1 for s in stills if any(b[1] >= BOX_THRESHOLD for b in s["boxes"]))}


SORTS = ("site", "date", "diver", "name")


def rows(folder: Path, videos: list[dict], sort: str = "site") -> list[dict]:
    out = []
    off = excluded(folder)
    for v in videos:
        out.append({**v, **meta(v["path"]), **counts(folder, v["path_code"]), "name": Path(v["path"]).name,
                    "included": v["path_code"] not in off})
    key = {"site": lambda r: (r["site"] or "~", r["date"], r["time"], r["name"]),
           "date": lambda r: (r["date"] or "~", r["time"], r["name"]),
           "diver": lambda r: (r["diver"] or "~", r["date"], r["time"], r["name"]),
           "name": lambda r: r["name"]}[sort if sort in SORTS else "site"]
    return sorted(out, key=key)


def estimate_min(videos: list[dict]) -> int:
    return max(1, round(sum(float(v.get("duration_s") or 0) for v in videos) * SPEED / 60))


def frame_samples(folder: Path, videos: list[dict], prompts: list[str]) -> list[dict]:
    """OWL_FLOW_SPEC step 3 → 5 (D125): Extract's samples ({"video", "t"}) for every screened still with a
    box >= BOX_THRESHOLD for one of `prompts` (the Classes page's object prompts), in video then time order.
    A still without boxes (an index made before boxes) never counts."""
    want = set(prompts)
    out = []
    for v in videos:
        checked = box_review.read(folder, v["path_code"])   # Review boxes (step 4): a checked still's own list
        for s in index.read_stills(folder, v["path_code"]):
            if s.get("status") == "screened" and any(b[0] in want for b in box_review.boxes(s, checked)):
                out.append({"video": v, "t": float(s["t"])})
    return out


FRAME = re.compile(r"^.+_(?P<code>[0-9a-f]{6})_(?P<ms>\d+)\.jpg$")


def boxes_for_frame(folder: Path, frame: str) -> list[list]:
    """OWL's boxes (score >= BOX_THRESHOLD) of the still a frame was made from (Make frames: the frame name
    is <stem>_<code>_<ms>.jpg), as [prompt, score, [x0, y0, x1, y1] fractions]; [] for any other frame."""
    m = FRAME.match(frame)
    if not m:
        return []
    ms = int(m["ms"])
    for s in index.read_stills(folder, m["code"]):
        if s.get("status") == "screened" and round(float(s["t"]) * 1000) == ms:
            # checked list, else OWL's >= 0.30; a box over 10 % of the still is not a SAM prompt (D125d)
            return box_review.prompt_boxes(box_review.boxes(s, box_review.read(folder, m["code"])))
    return []


def still_boxes(folder: Path, frame: str) -> list | None:
    """D152: every OWL box of the still a frame was made from, [[prompt, score, [x0, y0, x1, y1] fractions]];
    None for a frame not made from a screened still. A still checked on Review boxes counts as Nick left it (his
    boxes, at any score; a box he drew is 1.0); else every box the screen saved (from its box_min, below
    BOX_THRESHOLD)."""
    m = FRAME.match(frame)
    if not m:
        return None
    ms = int(m["ms"])
    for s in index.read_stills(folder, m["code"]):
        if s.get("status") == "screened" and round(float(s["t"]) * 1000) == ms:
            c = box_review.read(folder, m["code"]).get(box_review.ms(s["t"]))
            return list(c["boxes"] if c is not None else s.get("boxes") or [])
    return None


def scores_for_frame(folder: Path, frame: str) -> dict | None:
    """D152: OWL's best score per prompt among still_boxes, {prompt: score}; None when that is None."""
    boxes = still_boxes(folder, frame)
    if boxes is None:
        return None
    out: dict = {}
    for b in boxes:
        out[b[0]] = max(out.get(b[0], 0.0), float(b[1]))
    return out


EMPTY_SHARE = 0.10   # D125g (Nick, 2026-12-02): keep ~10 % of the stills with no box as empty examples


def empty_samples(folder: Path, videos: list[dict], prompts: list[str], share: float = EMPTY_SHARE) -> list[dict]:
    """Every 1/share-th screened still with no box for `prompts` (per video, in time order): empty examples."""
    want, every = set(prompts), max(1, round(1 / share)) if share > 0 else 0
    out = []
    if not every:
        return out
    for v in videos:
        checked = box_review.read(folder, v["path_code"])
        empty = [s for s in index.read_stills(folder, v["path_code"])
                 if s.get("status") == "screened" and "boxes" in s and not box_review.is_dropped(s, checked)
                 and not any(b[0] in want for b in box_review.boxes(s, checked))]
        out += [{"video": v, "t": float(s["t"])} for s in empty[every // 2::every]]
    return out


def foreign_frames(folder: Path, conn) -> int:
    """D125a on Run OWL (QE 14 / lead 8 on PR 242): how many of the project's timed frames were not made from a
    screened still of an added video, or were dropped by Extract's filters. Run OWL makes frames only when 0:
    Extract re-applies its filters to every frame, so clip frames would be changed."""
    vids = {r["path"]: r["path_code"] for r in conn.execute("SELECT path, path_code FROM videos")}
    stills = {(c, round(float(s["t"]) * 1000)) for c in vids.values()
              for s in index.read_stills(folder, c) if s.get("status") == "screened"}
    n = 0
    for video, ms, status in conn.execute("SELECT video, timestamp_ms, status FROM frames WHERE timestamp_ms IS NOT NULL"):
        if video not in vids or (vids[video], ms) not in stills or status in ("dropped_blur", "dropped_duplicate"):
            n += 1
    return n
