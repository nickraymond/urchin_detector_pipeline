"""Label review state (S5 bite 1, DESIGN D40): what a reviewer did, kept in state.sqlite.

sam_raw/<frame>.json stays what SAM returned (plus a stable mask_id per mask, and masks added by
hand in the unit `added`). Review lives in three tables (app/db.py):

- mask_review (frame, mask_id): class_id (a changed class, else NULL), deleted, reviewed.
  Any action on a mask marks it reviewed; accepting a frame marks every mask shown on it
  reviewed. A re-run keeps reviewed masks with their ids (results.write_frame, SPEC Q7).
- frame_review (frame): accepted, split_ok (NULL = not marked, 1 yes, 0 no: only "no" leaves
  the frame out of the detector file, D41), checked (JSON list of class ids fully checked).
- label_review_log: one row per action with the rows it changed as they were before, so `undo`
  puts them back. Undo is a stack, newest first, per frame or for the whole project.

A frame's final masks = sam_raw with the review laid over it, then the overlap rules (D22, D31;
app/sam/overlap.py). A frame cannot be accepted while it shows an untagged urchin (D18).
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np

from app.sam import overlap, results


class ReviewError(ValueError):
    """A review action that cannot be done; the message says why and what to do."""


def reviewed_ids(folder: Path, frame: str) -> set[int]:
    """Mask ids marked reviewed on this frame. Read-only, for the SAM worker: a re-run keeps
    them. A project without state.sqlite (tests) has none."""
    p = Path(folder).absolute() / "state.sqlite"
    if not p.is_file():
        return set()
    conn = sqlite3.connect(p.as_uri() + "?mode=ro", uri=True, timeout=10)
    try:
        if not conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'mask_review'").fetchone():
            return set()                       # a database from before S5, not opened since
        return {r[0] for r in conn.execute(
            "SELECT mask_id FROM mask_review WHERE frame = ? AND reviewed = 1", (frame,))}
    finally:
        conn.close()


def mask_rows(conn: sqlite3.Connection, frame: str) -> dict[int, dict]:
    return {r["mask_id"]: dict(r) for r in conn.execute(
        "SELECT mask_id, class_id, deleted, reviewed FROM mask_review WHERE frame = ?", (frame,))}


def frame_state(conn: sqlite3.Connection, frame: str) -> dict:
    """{"accepted": bool, "split_ok": True / False / None, "checked": [class ids]}."""
    r = conn.execute("SELECT * FROM frame_review WHERE frame = ?", (frame,)).fetchone()
    if r is None:
        return {"accepted": False, "split_ok": None, "checked": []}
    return {"accepted": bool(r["accepted"]),
            "split_ok": None if r["split_ok"] is None else bool(r["split_ok"]),
            "checked": json.loads(r["checked"])}


def overlay(raw: dict, rows: dict[int, dict]) -> dict:
    """A copy of a sam_raw record with the review laid over each mask (sam_raw is not changed):
    a changed class_id, reviewed, deleted."""
    out = {**raw, "units": {}}
    for key, unit in raw.get("units", {}).items():
        masks = []
        for m in unit.get("masks", []):
            r = rows.get(m["mask_id"])
            if r:
                m = {**m, "reviewed": bool(m.get("reviewed") or r["reviewed"]),
                     "deleted": bool(r["deleted"]),
                     "class_id": m.get("class_id") if r["class_id"] is None else r["class_id"]}
            masks.append(m)
        out["units"][key] = {**unit, "masks": masks}
    return out


def _read(folder: Path, frame: str) -> dict:
    raw = results.read(folder, frame)
    if raw is None:
        raise ReviewError(f"{frame} has no SAM results yet: run SAM labeling on it first.")
    return raw


def final(folder: Path, conn: sqlite3.Connection, frame: str, class_list: list[dict], drop=()) -> dict:
    """The frame as review shows and export writes it: {"frame", "width", "height", "objects",
    "areas", "untagged" (mask ids), "raw" (the overlaid record, for class_map)}. Each object is
    {mask_id, unit, class_id (None = untagged urchin), paint, score, box, area, flag, reviewed,
    from_older_settings, added}; each area {mask_id, unit, class_id, box, area, reviewed}. `drop`: mask ids taken as
    deleted (Dataset's masks nobody approved, D216), so of two masks on one animal the one that stays counts."""
    raw = overlay(_read(folder, frame), mask_rows(conn, frame))
    if drop:
        raw = without({"raw": raw, "objects": [], "untagged": []}, drop)["raw"]
    objs = [{"mask_id": o["mask"]["mask_id"], "unit": o["unit"],
             "class_id": o["mask"].get("class_id"), "paint": o["paint"],
             "score": o["mask"]["score"], "box": o["mask"]["box"], "area": o["mask"]["area"],
             "flag": o["flag"], "reviewed": bool(o["mask"].get("reviewed")),
             "from_older_settings": bool(o["mask"].get("from_older_settings")),
             "added": o["unit"] == overlap.ADDED,
             # D125: on a frame made from an OWL still, found by only SAM's text or only an OWL box
             "to_check": o["mask"].get("source") in ("text", "box") and not o["mask"].get("reviewed"),
             "source": o["mask"].get("source")}
            for o in overlap.objects(raw, class_list)]
    area_ids = {c["id"] for c in class_list if c["kind"] == "area"}
    area_units = {u["key"] for u in overlap.classes_mod.run_units(class_list)
                  if u["kind"] == "area"}
    areas = [{"mask_id": m["mask_id"], "unit": k, "class_id": m.get("class_id"),
              "box": m["box"], "area": m["area"], "reviewed": bool(m.get("reviewed"))}
             for k, u in raw["units"].items() if k in area_units
             for m in u["masks"] if not m.get("deleted") and m.get("class_id") in area_ids]
    return {"frame": frame, "width": raw["width"], "height": raw["height"], "objects": objs,
            "areas": areas, "untagged": sorted(o["mask_id"] for o in objs if o["class_id"] is None),
            "raw": raw}


def class_map(fin: dict, class_list: list[dict]) -> np.ndarray:
    """The final class map of a frame from `final()` (D22 rules 2-7, after review)."""
    return overlap.class_map(fin["raw"], class_list)


# ---- actions: each one logs the rows it changes, then commits ----

def _unit_of(raw: dict, mask_ids: list[int]) -> dict[int, str]:
    if not mask_ids:
        raise ReviewError("No mask selected: click a mask first.")
    where = {m["mask_id"]: k for k, u in raw.get("units", {}).items() for m in u["masks"]}
    missing = [i for i in mask_ids if i not in where]
    if missing:
        raise ReviewError(f"No mask {missing} on {raw.get('frame')}: reload the page "
                          "(the frame may have been labeled again).")
    return {i: where[i] for i in mask_ids}


def _frame_row(conn, frame) -> dict | None:
    r = conn.execute("SELECT accepted, split_ok, checked FROM frame_review WHERE frame = ?",
                     (frame,)).fetchone()
    return dict(r) if r else None


def _log(conn, frame: str, action: str, mask_ids=(), with_frame: bool = False) -> None:
    rows = mask_rows(conn, frame)
    before = {"masks": {str(i): rows.get(i) for i in mask_ids},
              "frame": _frame_row(conn, frame) if with_frame else "same"}
    conn.execute("INSERT INTO label_review_log (frame, action, before) VALUES (?, ?, ?)",
                 (frame, action, json.dumps(before)))


def _put_mask(conn, frame: str, mask_id: int, **change) -> None:
    row = {"class_id": None, "deleted": 0, "reviewed": 0,
           **{k: v for k, v in (mask_rows(conn, frame).get(mask_id) or {}).items()
              if k != "mask_id"}, **change, "reviewed": 1}
    conn.execute("INSERT INTO mask_review (frame, mask_id, class_id, deleted, reviewed) "
                 "VALUES (?, ?, ?, ?, ?) ON CONFLICT (frame, mask_id) DO UPDATE SET "
                 "class_id = excluded.class_id, deleted = excluded.deleted, "
                 "reviewed = excluded.reviewed, at = datetime('now', 'localtime')",
                 (frame, mask_id, row["class_id"], int(row["deleted"]), 1))


def _put_frame(conn, frame: str, **change) -> None:
    row = {**(_frame_row(conn, frame) or {"accepted": 0, "split_ok": None, "checked": "[]"}),
           **change}
    conn.execute("INSERT INTO frame_review (frame, accepted, split_ok, checked) "
                 "VALUES (?, ?, ?, ?) ON CONFLICT (frame) DO UPDATE SET "
                 "accepted = excluded.accepted, split_ok = excluded.split_ok, "
                 "checked = excluded.checked, at = datetime('now', 'localtime')",
                 (frame, int(row["accepted"]), row["split_ok"], row["checked"]))


def set_class(conn, folder: Path, frame: str, mask_ids: list[int], class_id: int,
              class_list: list[dict]) -> None:
    """Change the class of masks (also tags an urchin: its type is its class, D18, D39). The
    new class must be in classes.yaml and of the same kind (object or area) as the mask."""
    by_id = {c["id"]: c for c in class_list}
    if class_id not in by_id:
        raise ReviewError(f"No class with id {class_id} in classes.yaml.")
    kinds = {u["key"]: u["kind"] for u in overlap.classes_mod.run_units(class_list)}
    raw = _read(folder, frame)
    for mid, unit in _unit_of(raw, mask_ids).items():           # a renamed or removed class: the kind SAM ran it as
        kind = "object" if unit == overlap.ADDED else kinds.get(unit) or raw["units"][unit].get("kind")
        if kind != by_id[class_id]["kind"]:
            raise ReviewError(f"Mask {mid} is {'an ' + kind if kind else 'of a removed class'}"
                              f"; {by_id[class_id]['name']} is an {by_id[class_id]['kind']} "
                              "class. Pick a class of the same kind.")
    _log(conn, frame, f"class {by_id[class_id]['name']}", mask_ids)
    for mid in mask_ids:
        _put_mask(conn, frame, mid, class_id=class_id)
    conn.commit()


def delete(conn, folder: Path, frame: str, mask_ids: list[int]) -> None:
    """`X`: the masks are no longer shown, counted or exported (sam_raw keeps them)."""
    _unit_of(_read(folder, frame), mask_ids)
    _log(conn, frame, "delete", mask_ids)
    for mid in mask_ids:
        _put_mask(conn, frame, mid, deleted=1)
    conn.commit()


AUTO_CHECKED = ("sea star",)     # D64a's list; since Nick 2026-12-08 4:52 PM every object class is ticked


def auto_sort(conn, folder: Path, frame: str, delete_ids: list[int], accept_ids: list[int]) -> None:
    """D153 / D184 Clean up: the rules' verdicts on one frame, as one action Undo takes back: `delete_ids` are deleted
    as `X` does (sam_raw keeps them), `accept_ids` are marked reviewed. The caller leaves out masks that already have
    a review row (a person's action is never overwritten)."""
    ids = [*delete_ids, *accept_ids]
    if not ids:
        return
    _unit_of(_read(folder, frame), ids)
    _log(conn, frame, "auto-sort", ids)
    for mid in delete_ids:
        _put_mask(conn, frame, mid, deleted=1)
    for mid in accept_ids:
        _put_mask(conn, frame, mid)
    conn.commit()


def keep(conn, folder: Path, frame: str, mask_ids: list[int]) -> None:
    """D185 phone review "Yes": the masks are right as they are, marked reviewed (one action Undo takes back)."""
    if not mask_ids:
        return
    _unit_of(_read(folder, frame), mask_ids)
    _log(conn, frame, "keep", mask_ids)
    for mid in mask_ids:
        _put_mask(conn, frame, mid)
    conn.commit()


def edit(conn, folder: Path, frame: str, mask_id: int, class_id: int | None, deleted: bool, class_list: list[dict],
         reopen: bool = False) -> None:
    """D251 Edit on the class map: a new answer for one mask, whatever it was before (one taken off comes back). One action
    that Undo takes back, named as the review's own answers are. `class_id` None keeps the class; `reopen`: the frame is no
    longer accepted (a mask to fix keeps its still out of a dataset)."""
    unit = _unit_of(_read(folder, frame), [mask_id])[mask_id]
    by_id = {c["id"]: c for c in class_list}
    if class_id is not None and (class_id not in by_id or by_id[class_id].get("kind", "object") != "object"):
        raise ReviewError("Pick a class.")
    kinds = {u["key"]: u["kind"] for u in overlap.classes_mod.run_units(class_list)}
    if class_id is not None and unit != overlap.ADDED and kinds.get(unit, "object") != "object":
        raise ReviewError(f"Mask {mask_id} is an area; {by_id[class_id]['name']} is an object class.")
    back = reopen and frame_state(conn, frame)["accepted"]
    with conn:
        _log(conn, frame, "delete" if deleted else "keep" if class_id is None else f"class {by_id[class_id]['name']}",
             [mask_id], with_frame=back)
        _put_mask(conn, frame, mask_id, deleted=int(deleted), **({} if class_id is None else {"class_id": class_id}))
        if back:
            _put_frame(conn, frame, accepted=0)


def spot_check(conn, delete: dict, keep: dict, approve: dict, release: dict, reopen=()) -> None:
    """D215 Clean up's spot check, each {frame: [mask ids]}: `delete` and `keep` are the masks a person looked at,
    `approve` the rest of a class that passed (marked reviewed), `release` the rest of one that did not (their
    auto-sort row goes, so they are to check). A frame of `reopen` with a
    released mask is no longer accepted. One log action per frame and kind; all or nothing."""
    with conn:                                  # one transaction: a crash never leaves a class half settled
        for action, group in (("delete", delete), ("keep", keep), ("spot check", approve), ("to check", release)):
            for frame, ids in group.items():
                back = action == "to check" and frame in reopen
                _log(conn, frame, action, ids, with_frame=back)
                if back:
                    _put_frame(conn, frame, accepted=0)
                for mid in ids:
                    if action == "to check":
                        conn.execute("DELETE FROM mask_review WHERE frame = ? AND mask_id = ?", (frame, mid))
                    else:
                        _put_mask(conn, frame, mid, **({"deleted": 1} if action == "delete" else {}))


def unsuggest(conn, release: dict, reopen=()) -> None:
    """D250: suggested masks that look like another class go to To check, {frame: [mask ids]}: their auto-sort row goes.
    Logged as "look", which nobody looked at. A frame of `reopen` is no longer accepted. The caller holds the write lock
    (it chose the masks under it); this commits."""
    for frame, ids in release.items():
        back = frame in reopen
        _log(conn, frame, "look", ids, with_frame=back)
        if back:
            _put_frame(conn, frame, accepted=0)
        conn.executemany("DELETE FROM mask_review WHERE frame = ? AND mask_id = ?", [(frame, i) for i in ids])
    conn.commit()


def auto_checked(conn, frame: str, class_list: list[dict]) -> list[int]:
    """The classes accepting this frame marks fully checked (Nick, 2026-11-28, D64a): every
    urchin type (a class in a sam_group) and sea star, except one the reviewer unticked on this
    frame (their newest "checked" / "not checked" step for it, from the undo log, is "not"). Nick, 2026-12-08
    4:52 PM ("I am carefully reviewing for every class in the frame, so lets auto accept to all as checked"):
    every object class of the list, urchin types or not (D145 ee; amends D64a)."""
    want = [c for c in class_list if c.get("kind", "object") == "object"]
    steps = [r[0] for r in conn.execute("SELECT action FROM label_review_log WHERE frame = ? "
                                        "ORDER BY id DESC", (frame,))]
    out = []
    for c in want:
        last = next((a for a in steps if a in (f"{c['name']} checked",
                                                f"{c['name']} not checked")), None)
        if last != f"{c['name']} not checked":
            out.append(c["id"])
    return out


def below_score(fin: dict, below: float | None) -> list[int]:
    """The objects the review page's score slider hides (D125r): SAM's score under `below`; areas and masks added by
    hand are never hidden."""
    if below is None:
        return []
    return [o["mask_id"] for o in fin["objects"]
            if not o["added"] and o.get("score") is not None and o["score"] < below]


def without(fin: dict, mask_ids) -> dict:
    """`fin` as if these objects were deleted (the score slider's view, D125r): gone from objects, untagged and the
    overlaid record the class map reads. Nothing is written."""
    drop = set(mask_ids)
    if not drop:
        return fin
    raw = {**fin["raw"], "units": {k: {**u, "masks": [{**m, "deleted": True} if m["mask_id"] in drop else m
                                                     for m in u["masks"]]}
                                   for k, u in fin["raw"]["units"].items()}}
    return {**fin, "objects": [o for o in fin["objects"] if o["mask_id"] not in drop],
            "untagged": [i for i in fin["untagged"] if i not in drop], "raw": raw}


def accept(conn, folder: Path, frame: str, class_list: list[dict], below: float | None = None,
           tag_rest: int | None = None, action: str = "accept") -> None:
    """`Enter`: accept the frame for export (D41); refused while an urchin is untagged (D18).
    Every mask shown on it becomes reviewed, so a re-run keeps it. The urchin types and sea
    star become fully checked unless the reviewer unticked one (D64a); undo takes it all back.
    `below` (the score slider, D125r, as on Review boxes): objects scored under it are deleted in the same step.
    `tag_rest` (the grid's Accept all, Nick 2026-12-03: "tag them purple"): an urchin type id; the untagged urchins
    get it in the same step instead of refusing the frame, and one Undo takes back both. `action` is the log's
    name for it: Create dataset accepts as "dataset", so Clean up knows no person looked at the still (D215)."""
    fin = final(folder, conn, frame, class_list)
    low = set(below_score(fin, below))
    untagged = [i for i in fin["untagged"] if i not in low]
    if untagged and tag_rest is None:
        n = len(untagged)
        raise ReviewError(f"{n} urchin{'s' if n > 1 else ''} on this frame "
                          f"{'have' if n > 1 else 'has'} no type yet: tag "
                          f"{'each' if n > 1 else 'it'} purple, red or black first (D18).")
    ids = [o["mask_id"] for o in fin["objects"]] + [a["mask_id"] for a in fin["areas"]]
    _log(conn, frame, action, ids, with_frame=True)
    for mid in ids:
        change = {"deleted": 1} if mid in low else {}
        if tag_rest is not None and mid in untagged:
            change["class_id"] = tag_rest
        _put_mask(conn, frame, mid, **change)
    checked = set(frame_state(conn, frame)["checked"]) | set(auto_checked(conn, frame, class_list))
    _put_frame(conn, frame, accepted=1, checked=json.dumps(sorted(checked)))
    conn.commit()


def reopen(conn, frame: str) -> None:
    """Take a frame back out of the accepted set (its masks stay reviewed)."""
    _log(conn, frame, "reopen", with_frame=True)
    _put_frame(conn, frame, accepted=0)
    conn.commit()


def set_split(conn, frame: str, ok: bool | None) -> None:
    """Split check: were touching urchins separated correctly? None = not marked."""
    _log(conn, frame, f"split check {'not marked' if ok is None else 'yes' if ok else 'no'}",
         with_frame=True)
    _put_frame(conn, frame, split_ok=None if ok is None else int(ok))
    conn.commit()


def set_checked(conn, frame: str, class_id: int, checked: bool,
                class_list: list[dict]) -> None:
    """Fully checked: the reviewer looked for this class on this frame (spec §6)."""
    by_id = {c["id"]: c for c in class_list}
    if class_id not in by_id:
        raise ReviewError(f"No class with id {class_id} in classes.yaml.")
    now = set(frame_state(conn, frame)["checked"])
    now = (now | {class_id}) if checked else (now - {class_id})
    _log(conn, frame, f"{by_id[class_id]['name']} {'checked' if checked else 'not checked'}",
         with_frame=True)
    _put_frame(conn, frame, checked=json.dumps(sorted(now)))
    conn.commit()


def set_all_checked(conn, frame: str, class_list: list[dict]) -> None:
    """Enter on an accepted frame (Nick, 2026-11-30): fully checked for every class, one undo step."""
    _log(conn, frame, "all checked", with_frame=True)
    _put_frame(conn, frame, checked=json.dumps(sorted(c["id"] for c in class_list)))
    conn.commit()


def last_action(conn, frame: str) -> str | None:
    """The newest review step on this frame (what Z would undo), or None (QE 14 on PR 275: the grid's batch Undo of an
    Accept all leaves a frame alone whose newest step is no longer that accept)."""
    r = conn.execute("SELECT action FROM label_review_log WHERE frame = ? ORDER BY id DESC LIMIT 1", (frame,)).fetchone()
    return r[0] if r else None


def newest(conn, frame: str) -> sqlite3.Row | None:
    """The frame's newest action a person can mean by Undo in the review: a look-alike move (`unsuggest`) made since is
    looked past. It only ever takes the rows of masks nobody answered, so an answer under it can go back on its own."""
    return conn.execute("SELECT * FROM label_review_log WHERE frame = ? AND action != 'look' ORDER BY id DESC LIMIT 1",
                        (frame,)).fetchone()


def undo(conn, frame: str | None = None, past_look: bool = False) -> str | None:
    """`Z`: undo the newest action (on this frame, or anywhere if frame is None). Returns what
    was undone, or None when there is nothing left to undo. `past_look`: the frame's `newest` instead."""
    q = "SELECT * FROM label_review_log" + (" WHERE frame = ?" if frame else "") + \
        " ORDER BY id DESC LIMIT 1"
    r = newest(conn, frame) if past_look else conn.execute(q, (frame,) if frame else ()).fetchone()
    if r is None:
        return None
    before = json.loads(r["before"])
    for mid, row in before["masks"].items():
        conn.execute("DELETE FROM mask_review WHERE frame = ? AND mask_id = ?", (r["frame"], mid))
        if row:
            conn.execute("INSERT INTO mask_review (frame, mask_id, class_id, deleted, reviewed) "
                         "VALUES (?, ?, ?, ?, ?)", (r["frame"], int(mid), row["class_id"],
                                                    row["deleted"], row["reviewed"]))
    if before["frame"] != "same":
        conn.execute("DELETE FROM frame_review WHERE frame = ?", (r["frame"],))
        if before["frame"]:
            f = before["frame"]
            conn.execute("INSERT INTO frame_review (frame, accepted, split_ok, checked) "
                         "VALUES (?, ?, ?, ?)", (r["frame"], f["accepted"], f["split_ok"],
                                                 f["checked"]))
    conn.execute("DELETE FROM label_review_log WHERE id = ?", (r["id"],))
    conn.commit()
    return f"{r['action']} on {r['frame']}"
