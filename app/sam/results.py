"""sam_raw/<frame file>.json: SAM's raw masks per frame and run unit (DESIGN, Planned for S3).

Written atomically after each frame, also when nothing is found. Per run unit: its settings
key (a hash of model, prompts and the SAM settings), those settings and prompts, the time
taken, and the masks as COCO RLE of the full upright frame. Re-run rule (SPEC Q7): a unit
runs on a frame only if its saved settings key differs or is missing; on a re-run its
unreviewed masks are replaced and reviewed ones stay, marked from_older_settings. Units not in
this run (e.g. a class removed from classes.yaml) keep their saved results.

Every mask has a stable `mask_id` (S5, D40): an integer unique within its frame file, never
reused (`next_mask_id` counts on). Files written before S5 get ids in file order when read, so
the same file always gives the same ids, and the next write saves them. Review state lives in
state.sqlite under (frame, mask_id) (app/review/state.py).

sam_raw/class_ids.json lists {id: name} of every class with results, so classes.yaml can keep
those ids and names fixed (D6; app/sam/classes.py).
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np
from pycocotools import mask as mask_utils

from app import sidecars
from app.sam.classes import USED_FILE

FORMAT = 1
# D23d: object units labeled on a tiled frame by the worker that completes seam-cut masks with a click record
# seam_fix = SEAM_FIX. An older unit with an unreviewed mask on a tile seam is work for Run again (seam_cut).
SEAM_FIX = 1
KEY_SETTINGS = ("model", "confidence", "tile_px", "tile_overlap", "tile_above_px",
                "min_mask_area_px")


def raw_dir(folder: Path) -> Path:
    return Path(folder) / "sam_raw"


def raw_path(folder: Path, frame: str) -> Path:
    """One file per frame, named after the whole frame file name (a still's .jpg and .png of
    the same stem never share one)."""
    return raw_dir(folder) / f"{frame}.json"


def unit_settings(unit: dict, settings: dict) -> dict:
    out = {"prompts": list(unit["prompts"]), "kind": unit["kind"],  # kind: areas are unioned
           **{k: settings.get(k) for k in KEY_SETTINGS}}
    g = gate(unit, settings)
    if g is not None:                                             # D152; absent without a gate, so old keys stay
        out["owl_gate"] = [g["min"], g["run"]]
        if not g["run"]:                                          # skipped: nothing else changes its (no) masks
            return out
    if unit["kind"] == "object" and settings.get("owl_boxes"):   # D125: OWL boxes as prompts too;
        # absent elsewhere, so old keys stay. The value names this unit's boxes on the frame (D125c): a box
        # checked, moved or deleted on Review boxes after SAM ran makes this class stale, and Run redoes it.
        mine = sorted(json.dumps(b) for b in unit_boxes(unit, settings))
        out["owl_boxes"] = hashlib.sha1("\n".join(mine).encode()).hexdigest()[:12]
        if settings.get("no_text") or (g and g["boxes_only"]):    # SAM page tick "Text" off, or D152: boxes only
            out["text"] = False
    if unit["kind"] == "area" and settings.get("areas_whole_px"):  # D45; absent = S3 tiles,
        out["areas_whole_px"] = settings["areas_whole_px"]         # so object keys never change
    return out


def gate(unit: dict, settings: dict) -> dict | None:
    """D152: SAM only where OWL found the class. None when no gate applies: no `owl_gate` for this unit in
    classes.yaml, an area unit, or a frame not made from a screened OWL still (settings has no `owl_scores`).
    Else {"min": lowest OWL score, "run": OWL's best score for the unit's prompts on the still reaches it,
    "boxes_only": the unit is in `owl_boxes_only` (no text finds; masks from its boxes at or above min)}."""
    gates, scores = settings.get("owl_gate") or {}, settings.get("owl_scores")
    lowest = gates.get(unit["key"], gates.get("default"))
    if lowest is None or scores is None or unit["kind"] != "object":
        return None
    best = max((scores.get(p, 0.0) for p in unit["prompts"]), default=0.0)
    return {"min": lowest, "run": best >= lowest, "boxes_only": unit["key"] in (settings.get("owl_boxes_only") or [])}


def unit_boxes(unit: dict, settings: dict) -> list:
    """The OWL boxes one unit is prompted with on this frame: its prompts' boxes, at or above its gate (D152)."""
    g = gate(unit, settings)
    return [b for b in settings.get("owl_box_list") or []
            if b[0] in unit["prompts"] and (g is None or b[1] >= g["min"])]


def settings_key(unit: dict, settings: dict) -> str:
    """Changes whenever anything that changes this unit's masks changes."""
    blob = json.dumps(unit_settings(unit, settings), sort_keys=True)
    return hashlib.sha1(blob.encode()).hexdigest()[:12]


def classes_key(units: list[dict], settings: dict) -> str:
    """One key for all units: changes whenever any unit's results would change (an estimate
    made with other classes or settings is out of date, S4 bite 3)."""
    keys = sorted(settings_key(u, settings) for u in units)
    return hashlib.sha1(",".join(keys).encode()).hexdigest()[:12]


def encode(det: dict, width: int, height: int) -> dict:
    """COCO RLE of the detection's mask on the full frame."""
    full = np.zeros((height, width), dtype=np.uint8, order="F")
    x0, y0, x1, y1 = det["box"]
    full[y0:y1, x0:x1] = det["mask"]
    rle = mask_utils.encode(full)
    return {"size": [int(height), int(width)], "counts": rle["counts"].decode("ascii")}


def decode(rle: dict) -> np.ndarray:
    """Full-frame bool mask from a saved RLE."""
    return mask_utils.decode({"size": rle["size"], "counts": rle["counts"].encode("ascii")}
                             ).astype(bool)


def run_lengths(counts: str) -> np.ndarray:
    """COCO's compressed RLE string -> run lengths (zeros first, then ones, alternating),
    vectorised from pycocotools' rleFrString: 5 bits per character after subtracting 48,
    bit 0x20 = more characters follow, bit 0x10 on the last one = negative; from the third
    run on, each value is a difference to the run two places before."""
    c = np.frombuffer(counts.encode("ascii"), np.uint8).astype(np.int64) - 48
    if not len(c):
        return np.zeros(0, np.int64)
    ends = np.flatnonzero((c & 0x20) == 0)          # the last character of each number
    starts = np.r_[0, ends[:-1] + 1]
    k = np.arange(len(c)) - np.repeat(starts, ends - starts + 1)
    x = np.add.reduceat((c & 0x1f) << (5 * k), starts)
    neg = (c[ends] & 0x10) != 0
    x[neg] -= np.left_shift(1, 5 * (k[ends][neg] + 1))   # sign-extend
    x[1::2] = np.cumsum(x[1::2])   # run i adds run i-2 (C: if m > 2), so runs 3, 5, ... add up from 1
    x[2::2] = np.cumsum(x[2::2])   # and runs 4, 6, ... add up from 2
    return x


def decode_box(rle: dict, box: list[int]) -> np.ndarray:
    """The bool mask inside box (x0, y0, x1, y1) only, without making the full frame:
    COCO RLE runs down columns, so only the box's columns are filled (bite 5: an object's
    mask on a 5.3K frame is 16 MB when decoded whole, about 8 ms each)."""
    h, w = rle["size"]
    x0, y0, x1, y1 = box
    if (x1 - x0) * (y1 - y0) * 4 > h * w:   # a large area: pycocotools' C decode is faster
        return decode(rle)[y0:y1, x0:x1]
    runs = run_lengths(rle["counts"])
    end = np.cumsum(runs)
    s, e = (end - runs)[1::2], end[1::2]            # the runs of ones
    lo, hi = x0 * h, x1 * h
    s, e = np.clip(s, lo, hi) - lo, np.clip(e, lo, hi) - lo
    keep = e > s
    edge = np.zeros(hi - lo + 1, np.int32)
    np.add.at(edge, s[keep], 1)
    np.add.at(edge, e[keep], -1)
    cols = np.cumsum(edge[:-1]).astype(bool).reshape(x1 - x0, h)
    return cols.T[y0:y1]


def assign_ids(data: dict) -> dict:
    """Give every mask without a `mask_id` the next free one, in file order (units, then
    masks); sets `next_mask_id`. Deterministic: the same file always gets the same ids."""
    masks = [m for u in data.get("units", {}).values() for m in u.get("masks", [])]
    top = max((m["mask_id"] for m in masks if "mask_id" in m), default=0)
    nxt = max(int(data.get("next_mask_id", 1)), top + 1)
    for m in masks:
        if "mask_id" not in m:
            m["mask_id"], nxt = nxt, nxt + 1
    data["next_mask_id"] = nxt
    return data


def read(folder: Path, frame: str) -> dict | None:
    p = raw_path(folder, frame)
    if not p.is_file():
        return None
    try:
        return assign_ids(json.loads(p.read_text()))
    except ValueError as e:
        raise ValueError(f"{p} cannot be read ({e}). Move it aside; the frame will be "
                         "labeled again on the next Run.") from e


SOURCES_FILE = "sam_sources.json"   # the SAM page's two ticks (D125 step 5); absent = both on


def sources(folder: Path) -> dict:
    """{"owl_boxes": bool, "text": bool}: the SAM page's ticks; a missing or damaged file means both on."""
    try:
        d = json.loads((Path(folder) / SOURCES_FILE).read_text())
    except (OSError, ValueError):
        d = {}
    d = d if isinstance(d, dict) else {}
    skip = d.get("skip") if isinstance(d.get("skip"), list) else []
    return {**{k: d.get(k) is not False for k in ("owl_boxes", "text")},
            "skip": [k for k in skip if isinstance(k, str)]}   # classes (unit keys) left out of SAM runs (D125h)


def save_sources(folder: Path, owl_boxes: bool, text: bool, skip: list[str] | None = None) -> dict:
    """Save the ticks. Both off is refused (nothing would prompt SAM); returns what was saved. `skip`: the classes
    (unit keys) not ticked on the SAM page; None keeps the saved ones."""
    if not (owl_boxes or text):
        raise ValueError("Tick OWL boxes, Text or both.")
    d = {"owl_boxes": bool(owl_boxes), "text": bool(text),
         "skip": sorted(set(skip)) if skip is not None else sources(folder)["skip"]}
    p = Path(folder) / SOURCES_FILE
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(d))
    tmp.replace(p)
    return d


def active_units(folder: Path, units: list[dict]) -> list[dict]:
    """The units SAM runs: all but the classes unticked on the SAM page (D125h)."""
    skip = set(sources(folder)["skip"])
    return [u for u in units if u["key"] not in skip]


def frame_settings(folder: Path, frame: str, settings: dict) -> dict:
    """The settings one frame is labeled with: plus owl_boxes when OWL boxed the still it was made from and the
    "OWL boxes" tick is on (D125); plus no_text when the "Text" tick is off on such a frame. A frame without OWL
    boxes always uses its text prompts (they are its only prompts), whatever the ticks say. Plus owl_scores when
    classes.yaml has an `owl_gate` and the frame was made from a screened still (D152)."""
    from app.screen import videos   # no model, no torch
    src = sources(folder)
    if settings.get("owl_gate") and src["owl_boxes"]:   # D152: OWL's best score per prompt on the frame's still
        scores = videos.scores_for_frame(folder, frame)
        if scores is not None:
            settings = {**settings, "owl_scores": scores}
    boxes = videos.boxes_for_frame(folder, frame) if src["owl_boxes"] else []
    if not boxes:
        return settings
    return {**settings, "owl_boxes": True, "owl_box_list": boxes, **({} if src["text"] else {"no_text": True})}


def seam_cut(unit: dict, width: int | None, height: int | None) -> bool:
    """D23d: a saved object unit from before SEAM_FIX that has an unreviewed mask whose box ends on an inner tile
    edge of its frame (a mask that starts at a tile's left / top edge or ends at its right / bottom edge, as
    tiles.touches_inner_edge, from the box alone). Such masks may be cut; Run does that class on that frame again."""
    st = unit.get("settings") or {}
    if (unit.get("kind") != "object" or unit.get("seam_fix", 0) >= SEAM_FIX or not width or not height
            or not st.get("tile_px") or max(width, height) <= (st.get("tile_above_px") or 0)):
        return False
    from app.sam import tiles
    grid = tiles.tile_grid(width, height, st["tile_px"], st.get("tile_overlap") or 0)
    lo_x, hi_x = {g[0] for g in grid if g[0] > 0}, {g[2] for g in grid if g[2] < width}
    lo_y, hi_y = {g[1] for g in grid if g[1] > 0}, {g[3] for g in grid if g[3] < height}
    e = tiles.EDGE_PX

    def near(v, lines):
        return any(abs(v - L) <= e for L in lines)

    return any(not m.get("reviewed") and (near(m["box"][0], lo_x) or near(m["box"][1], lo_y)
                                          or near(m["box"][2], hi_x) or near(m["box"][3], hi_y))
               for m in unit.get("masks", []))


def to_run(folder: Path, frame: str, units: list[dict], settings: dict) -> list[dict]:
    """The units whose saved settings key for this frame differs or is missing, or whose saved masks may be cut at a
    tile seam by a worker from before D23d (seam_cut; never when that unit has a reviewed mask on this frame)."""
    settings = frame_settings(folder, frame, settings)
    data = read(folder, frame) or {}
    saved = data.get("units", {})
    out, reviewed = [], None
    for u in units:
        s = saved.get(u["key"], {})
        if s.get("settings_key") != settings_key(u, settings):
            out.append(u)
        elif seam_cut(s, data.get("width"), data.get("height")):
            if reviewed is None:
                from app.review import state as review_state
                reviewed = review_state.reviewed_ids(folder, frame)
            if not any(m.get("reviewed") or m["mask_id"] in reviewed for m in s.get("masks", [])):
                out.append(u)
    return out


def _atomic(p: Path, data: dict) -> None:
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(data, separators=(",", ":")))
    os.replace(tmp, p)


def write_frame(folder: Path, frame: str, width: int, height: int, settings: dict,
                done: dict[str, dict], reviewed_ids: set[int] = frozenset()) -> dict:
    """Save one frame's results. `done` maps unit key -> {"unit", "seconds", "dets"}, dets
    being detections as made by app.sam.tiles (box + cropped mask). `reviewed_ids`: the mask
    ids state.sqlite marks reviewed on this frame (S5); they are kept with their ids."""
    settings = frame_settings(folder, frame, settings)
    raw_dir(folder).mkdir(parents=True, exist_ok=True)
    data = read(folder, frame) or assign_ids({"format": FORMAT, "frame": frame, "units": {}})
    data.update(width=width, height=height, model=settings.get("model"))
    for key, res in done.items():
        unit = res["unit"]
        old = data["units"].get(key, {}).get("masks", [])
        single = next(iter(unit["classes"])) if not unit["group"] else None
        masks = [{**m, "from_older_settings": True} for m in old
                 if m.get("reviewed") or m["mask_id"] in reviewed_ids]
        masks += [{"mask_id": data["next_mask_id"] + i, "prompt": d["prompt"], "score": round(d["score"], 4), "box": d["box"],
                   "area": int(d["mask"].sum()), "rle": encode(d, width, height),
                   "class_id": single, "reviewed": False, "from_older_settings": False,
                   **({"source": d["source"]} if d.get("source") else {})}
                  for i, d in enumerate(res["dets"])]
        data["next_mask_id"] += len(res["dets"])
        data["units"][key] = {
            "settings_key": settings_key(unit, settings),
            "settings": unit_settings(unit, settings), "kind": unit["kind"],
            "classes": {str(k): v for k, v in unit["classes"].items()},
            "seconds": round(res["seconds"], 2), **({"relooks": res["relooks"]} if res.get("relooks") else {}),
            **({"wide_boxes": res["wide_boxes"]} if res.get("wide_boxes") else {}),
            **({"relook_clicks": res["relook_clicks"]} if res.get("relook_clicks") else {}),   # D23d
            **({"seam_fix": res["seam_fix"]} if res.get("seam_fix") else {}),
            "run_at": datetime.now().isoformat(timespec="seconds"), "masks": masks}
    _atomic(raw_path(folder, frame), data)
    note_class_ids(folder, done)
    return data


def note_class_ids(folder: Path, done: dict[str, dict]) -> None:
    """Add the classes of these units to sam_raw/class_ids.json (their ids now keep their
    names, D6)."""
    p = raw_dir(folder) / USED_FILE
    used = json.loads(p.read_text()) if p.is_file() else {}
    new = {str(k): v for res in done.values() for k, v in res["unit"]["classes"].items()}
    if any(used.get(k) != v for k, v in new.items()):
        _atomic(p, {**used, **new})


def follow_renames(folder: Path, class_list: list[dict]) -> int:
    """After classes.yaml is saved (D39): a renamed class (or group) keeps its id, but its run
    unit's key is its name, so saved units are re-keyed to the current key and their class
    names updated; class_ids.json gets the new names. Units whose ids are not all in one
    current unit are left alone (not shown, as for a removed class). Idempotent; returns the
    number of sam_raw files rewritten. Settings keys do not include names: no re-run."""
    from app.sam.classes import run_units
    units = run_units(class_list)
    names = {c["id"]: c["name"] for c in class_list}
    changed = 0
    d = raw_dir(folder)
    if not d.is_dir():
        return 0
    for p in sorted(sidecars.real(d.glob("*.json"))):
        if p.name == USED_FILE:
            continue
        try:
            data = json.loads(p.read_text())
        except ValueError:
            continue                       # reported when the frame is read
        # every saved unit's new key first (names may swap or rotate in one save, QE PR 47);
        # a unit whose ids are in no current unit keeps its key unless a current unit takes it
        moved, kept = {}, {}
        for key, u in data.get("units", {}).items():
            ids = {int(k) for k in u.get("classes", {})}
            cur = next((c for c in units if ids and ids <= set(c["classes"])), None)
            if cur is None or cur["key"] in moved:   # no current unit, or one already taken
                kept[key] = u
                continue
            fresh = {str(i): names[i] for i in sorted(ids)}
            moved[cur["key"]] = {**u, "classes": fresh}
        new = dict(moved)
        for key, u in kept.items():
            k, n = key, 1
            while k in new:                      # its old name now belongs to a current unit
                k, n = f"{key} (removed {n})", n + 1
            new[k] = u
        dirty = new != data.get("units", {})
        if dirty:
            data["units"] = new
            _atomic(p, data)
            changed += 1
    used_p = d / USED_FILE
    if used_p.is_file():
        used = json.loads(used_p.read_text())
        fixed = {k: names.get(int(k), v) for k, v in used.items()}
        if fixed != used:
            _atomic(used_p, fixed)
    return changed
