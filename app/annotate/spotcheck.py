"""Clean up's numbers and its two quick checks (D215; Nick approved the page 2026-12-29 3:49 PM PT).

Every mask that is not taken off is one of three, by its class now (a class changed in review counts as the new one):

- Approved: a person settled it (an answer, a class, an accepted still, a mask drawn by hand, a passed spot check);
- Suggested: Clean up's rules or Pre-check accepted it (cleanup.apply) and no person has touched it since;
- To check: nobody has settled it.

Who settled a mask is read from the review log: any action on it other than MACHINE is a person's. Undo removes
the action, so the mask goes back to what it was.

Spot check: SAMPLE random suggested masks of one class. The wrong ones are taken off (as No), the others are kept. With at
most MAX_WRONG wrong the rest of the class is Approved; with more, the rest goes to To check. One log action per
still each time, so Undo on the label review page works as for any other action.

Blank scenes: labeled stills with no mask left. "Rest are blank" records the ones looked at in <project>/cleanup/blank.json
{"format", "blank": [files], "not_blank": [files]}; a still with an animal in it is listed to fix."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

from app.annotate import cleanup
from app.sam import classes, results

SAMPLE = 50
MAX_WRONG = 1       # of SAMPLE: 2 % passes, 4 % does not (Nick's rule of 2026-12-12: about 3 % wrong or less)
KINDS = ("approved", "suggested", "to_check")
FORMAT = 1


# log actions no person looked at: Clean up's own, Create dataset's accept, and a look-alike of another class (D250)
MACHINE = ("auto-sort", "dataset", "look")


def _log(conn) -> tuple[dict[str, set[int]], set[str]]:
    """({still: the masks a person acted on}, the stills only Create dataset accepted) from the review log. Enter on a
    still Create dataset accepted ("all checked") is a person's accept too."""
    out: dict[str, set[int]] = {}
    last: dict[str, str] = {}           # who accepted the still last
    for frame, action, before in conn.execute("SELECT frame, action, before FROM label_review_log ORDER BY id"):
        if action in ("accept", "all checked", "dataset"):
            last[frame] = action
        if action not in MACHINE:
            out.setdefault(frame, set()).update(int(i) for i in json.loads(before).get("masks", {}))
    return out, {f for f, a in last.items() if a == "dataset"}


def unseen(conn) -> set[str]:
    """Stills accepted by Create dataset only: nobody looked."""
    return _log(conn)[1]


def masks(folder: Path, conn, files: list[str], class_list: list[dict]) -> tuple[list[dict], list[str]]:
    """([{"file", "mask", "name", "class_id", "kind"}] of every mask not taken off, [labeled stills with none left])."""
    from app.review import state
    settled, made = _log(conn)
    names = {c["id"]: c["name"] for c in class_list}
    objects = {c["id"] for c in class_list if c.get("kind", "object") == "object"}
    out, empty = [], []
    for f in files:
        raw = results.light(folder, f)
        if raw is None:
            continue
        rows, accepted = state.mask_rows(conn, f), state.frame_state(conn, f)["accepted"] and f not in made
        mine = set((cleanup.read(folder, f) or {}).get("applied") or [])
        n = len(out)
        for unit, u in raw.get("units", {}).items():
            for m in u.get("masks", []):
                hand = bool(m.get("added_by_hand"))
                if u.get("kind") != "object" and not hand:
                    continue
                i, r = m["mask_id"], rows.get(m["mask_id"])
                if r and r["deleted"]:
                    continue
                cid = r["class_id"] if r and r["class_id"] is not None else m.get("class_id")
                if hand and cid is not None and cid not in objects:
                    continue
                kind = ("approved" if accepted or hand or i in settled.get(f, ()) and r
                        else "to_check" if r is None else "suggested" if i in mine else "approved")
                out.append({"file": f, "mask": i, "name": names.get(cid, unit), "class_id": cid, "kind": kind})
        if len(out) == n:
            empty.append(f)
    return out, empty


def approved(folder: Path, conn, files: list[str], class_list: list[dict]) -> dict[str, set[int]]:
    """{still: its masks a person approved, with a class}: what counts as the person's labels (D216)."""
    out: dict[str, set[int]] = {}
    for m in masks(folder, conn, files, class_list)[0]:
        if m["kind"] == "approved" and m["class_id"] is not None:
            out.setdefault(m["file"], set()).add(m["mask"])
    return out


def colours(class_list: list[dict]) -> dict[str, str]:
    """{class name, or the SAM group a class belongs to: its color}."""
    out: dict[str, str] = {}
    for c in class_list:
        for key in (c["name"], c.get("sam_group")):
            if key:
                out.setdefault(key, classes.colour(c["id"], class_list))
    return out


def summary(folder: Path, conn, files: list[str], class_list: list[dict]) -> dict:
    """The Clean up page: {"masks", "approved", "suggested", "to_check", "blank" (stills), "blank_left" (not looked at),
    "stills" (with SAM results),
    "classes": [{"name", "colour", "masks", ...KINDS}], most masks first}."""
    got, empty = masks(folder, conn, files, class_list)
    rows: dict[str, dict] = {}
    for m in got:
        r = rows.setdefault(m["name"], {"name": m["name"], "masks": 0, **dict.fromkeys(KINDS, 0)})
        r["masks"] += 1
        r[m["kind"]] += 1
    colour = colours(class_list)
    for r in rows.values():
        r["colour"] = colour.get(r["name"], "#6b6b70")
    b = read_blank(folder)
    return {"masks": len(got), "stills": len({m["file"] for m in got}) + len(empty), **{k: sum(r[k] for r in rows.values()) for k in KINDS},
            "blank": sum(f not in b["not_blank"] for f in empty),
            "blank_left": sum(f not in b["blank"] and f not in b["not_blank"] for f in empty),
            "classes": sorted(rows.values(), key=lambda r: (-r["masks"], r["name"]))}


# --- Spot check --------------------------------------------------------------------------------------------------

def suggested(got: list[dict]) -> dict[str, list[tuple[str, int]]]:
    """{class: its suggested masks}, the class with the most first."""
    out: dict[str, list[tuple[str, int]]] = {}
    for m in got:
        if m["kind"] == "suggested":
            out.setdefault(m["name"], []).append((m["file"], m["mask"]))
    return dict(sorted(out.items(), key=lambda x: (-len(x[1]), x[0])))


def sample(name: str, of: list[tuple[str, int]]) -> list[tuple[str, int]]:
    """SAMPLE random ones, the same on every reload until the class's suggested masks change."""
    of = sorted(of)
    return of if len(of) <= SAMPLE else random.Random(f"{name}:{len(of)}:{of[0]}:{of[-1]}").sample(of, SAMPLE)


def _by_still(pairs) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    for f, m in pairs:
        out.setdefault(f, []).append(m)
    return out


def finish(conn, folder: Path, files: list[str], class_list: list[dict], name: str, shown: list[tuple[str, int]],
           wrong: list[tuple[str, int]]) -> dict:
    """Done on the spot check of class `name`. `shown` must be the whole sample as it is now, so a page left open
    since something changed settles nothing. The masks are read under the write lock, so an answer given meanwhile is
    either seen here or waits. A still only Create dataset accepted is reopened when its masks go to To check.
    {"passed", "wrong", "rest"}."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        return _finish(conn, folder, files, class_list, name, shown, wrong)
    finally:
        if conn.in_transaction:         # refused or failed: nothing was settled
            conn.rollback()


def _finish(conn, folder: Path, files: list[str], class_list: list[dict], name: str, shown, wrong) -> dict:
    from app.review import state
    of = suggested(masks(folder, conn, files, class_list)[0]).get(name, [])
    want = sample(name, of)
    if not want or set(shown) != set(want) or not set(wrong) <= set(shown):
        raise state.ReviewError("The masks changed. Look again.")
    bad, seen = set(wrong), set(want)
    rest = [x for x in of if x not in seen]
    passed = len(bad) <= MAX_WRONG
    state.spot_check(conn, delete=_by_still(x for x in want if x in bad),
                     keep=_by_still(x for x in want if x not in bad),
                     approve=_by_still(rest if passed else ()), release=_by_still(() if passed else rest),
                     reopen=_log(conn)[1])
    return {"passed": passed, "wrong": len(bad), "rest": len(rest)}


# --- Blank scenes ------------------------------------------------------------------------------------------------

def _blank_path(folder: Path) -> Path:
    return Path(folder) / cleanup.DIR / "blank.json"


def read_blank(folder: Path) -> dict[str, set[str]]:
    try:
        d = json.loads(_blank_path(folder).read_text())
    except FileNotFoundError:
        d = {}
    return {k: set(d.get(k) or []) for k in ("blank", "not_blank")}


def blank_left(folder: Path, conn, files: list[str], class_list: list[dict]) -> list[str]:
    b = read_blank(folder)
    return [f for f in masks(folder, conn, files, class_list)[1] if f not in b["blank"] and f not in b["not_blank"]]


def finish_blank(folder: Path, conn, files: list[str], class_list: list[dict], shown: list[str],
                 not_blank: list[str]) -> None:
    """Rest are blank: only stills shown that are still blank and not answered count. An accepted still
    with an animal is reopened, whoever accepted it (this is the newer answer), so it waits under Fix and stays out of the
    next dataset."""
    from app.review import state
    left = set(blank_left(folder, conn, files, class_list)) & set(shown)
    for f in sorted(left & set(not_blank)):
        if state.frame_state(conn, f)["accepted"]:
            state.reopen(conn, f)
    b = read_blank(folder)
    b["not_blank"] |= left & set(not_blank)
    b["blank"] |= left - set(not_blank)
    p = _blank_path(folder)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps({"format": FORMAT, **{k: sorted(v) for k, v in b.items()}}))
    os.replace(tmp, p)


def to_fix(folder: Path, conn, files: list[str]) -> list[str]:
    """Stills answered "not blank" that still have no mask: somebody has to draw the animal."""
    from app.review import state
    want = read_blank(folder)["not_blank"]
    out = []
    for f in files:
        if f not in want or state.frame_state(conn, f)["accepted"]:
            continue
        raw, rows = results.read(folder, f), state.mask_rows(conn, f)
        if raw is not None and not any(not (rows.get(m["mask_id"]) or {}).get("deleted")
                                       for u in raw.get("units", {}).values() for m in u.get("masks", [])
                                       if u.get("kind") == "object" or m.get("added_by_hand")):
            out.append(f)
    return out
