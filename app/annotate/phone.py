"""Phone review (Annotate step 4, Clean up; D185): the masks Clean up leaves for a person, one at a time on a phone on
the same Wi-Fi, as Nick's approved Phone board draws it (and the swipe page he liked on 2026-12-12).

The project's link carries a random token kept in <project>/phone/token; the phone server (app/annotate/phone_server.py)
answers only /m/<token>/... and only for a project whose token matches. Answers go into the review state like any other
review action, so Undo on the label review page also takes them back:

- Yes: the mask is right (state.keep, marked reviewed).
- No, Can't tell, Several merged: the mask leaves the labels (state.delete, as X). The gold-set meanings
  (Nick, 2026-12-12): can't tell = unidentifiable; several merged = a cluster.
- Partly covered (Nick, 2026-12-16, in place of "Not an animal": ships are no animals, and No already covers a wrong
  find): the object is right but the mask covers only part of it. The mask is kept (reviewed) and the still is listed to
  fix (`to_fix`): Clean up's Fix opens those stills in the label review, where a box drawn round the object gives SAM a
  new mask; deleting the partial one takes the still off the list. Dataset leaves a still to fix out.
- Other class: the mask gets the class picked (state.set_class).

Each answer is also written to <project>/phone/answers.jsonl ({file, mask, answer, class_id?, at}); Undo writes
{"undo": true} and takes back the newest answer's action.

Grid cards (D193; Nick, 2026-12-17: "I keep saying yes to the same three ships over and over again"): masks that
belong together are shown as one card of small squares, and one Yes or No answers every square still in. `cards`
groups the queue, without any model: masks of one class whose boxes overlap from still to still (the same object
under a fixed camera), in cards of up to CARD; a mask with no such partner is shown alone, as before. Masks that lie mostly inside a
larger mask of their class (a part or a duplicate, `inside`) get cards of their own, marked "inside another". A square tapped out is listed in
<project>/phone/taken_out.jsonl and comes back alone, as before. A card's answers carry its "group" id in
answers.jsonl, and one Undo takes the whole card back.

Masks with look-alike vectors are asked about in groups that look alike instead (D250, app/annotate/look.py), and the ones
tapped out come back together.

A project with fingerprints gets its cards by the answer Nick would probably give instead (D206, app/annotate/guess.py):
the card asks about that guess, which may be another class than SAM's, so its Yes may change the class."""

from __future__ import annotations

import io
import json
import secrets
import socket
import threading
import time
from pathlib import Path

import numpy as np

from app.annotate import cleanup
from app.sam import classes, results

DIR = "phone"
ANSWERS = {"yes": "Yes", "no": "No", "cant": "Can't tell", "merged": "Several merged", "partial": "Partly covered",
           "other": "Other class"}
DELETES = ("no", "cant", "merged")
# The answers every review screen offers after the classes, in this order (Nick, 2026-12-31: a review tool without "Partly
# covered" is "unfortunate"): the screens draw them from `answer_set`, and a test opens each screen and looks for all.
STANDARD = (("partial", "Partly covered"), ("merged", "Several merged"), ("cant", "Can't tell"), ("no", "None of these"))
CARD = 36          # squares on one grid card (6 x 6)
INSIDE = 0.8       # this share of a mask within a larger mask of its class: "inside another" (a part or a duplicate)
LARGER = 1.15      # how much larger that other mask must be
_inside: dict[tuple, set[int]] = {}
_saving: dict[str, threading.RLock] = {}
OVERLAP = 0.3      # box overlap (IoU) with the group's newest box that makes a mask the same place


def token(folder: Path) -> str:
    """The project's phone token, made on first use (12 random URL-safe characters)."""
    p = Path(folder) / DIR / "token"
    try:
        t = p.read_text().strip()
        if len(t) >= 12:
            return t
    except OSError:
        pass
    p.parent.mkdir(parents=True, exist_ok=True)
    t = secrets.token_urlsafe(9)
    p.write_text(t + "\n")
    return t


def find_project(data_dir: Path, tok: str) -> Path | None:
    """The project folder whose token is `tok` (constant-time compare), else None."""
    from app import project
    for name in project.list_projects(data_dir):
        p = project.projects_dir(data_dir) / name / DIR / "token"
        try:
            have = p.read_text().strip()
        except OSError:
            continue
        if have and secrets.compare_digest(have, tok):
            return p.parent.parent
    return None


def lan_address() -> str:
    """This Mac's address on the local network (the route a packet would take; nothing is sent), else 127.0.0.1."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def listen_addresses() -> list[str]:
    """Where the phone server listens (QC PR 324): this Mac's home-network address, then its Tailscale address
    (100.64.0.0/10, Nick's phone reaches the Mac over Tailscale too); 127.0.0.1 when there is neither."""
    import ipaddress

    import psutil
    out = []
    lan = lan_address()
    if lan != "127.0.0.1" and not ipaddress.ip_address(lan) in ipaddress.ip_network("100.64.0.0/10"):
        out.append(lan)
    for addrs in psutil.net_if_addrs().values():
        for a in addrs:
            if a.family == socket.AF_INET and ipaddress.ip_address(a.address) in ipaddress.ip_network("100.64.0.0/10"):
                if a.address not in out:
                    out.append(a.address)
    return out or ["127.0.0.1"]


def new_token(folder: Path) -> str:
    """A new link; the old one stops working at once (each Clean up run, and a restart after the idle stop)."""
    (Path(folder) / DIR / "token").unlink(missing_ok=True)
    return token(folder)


def given(folder: Path) -> dict[tuple[str, int], dict]:
    """{(still, mask): its newest answer that is not undone}."""
    out: dict[tuple[str, int], list[dict]] = {}
    for a in _lines(folder):
        mine = out.setdefault((a.get("file"), a.get("mask")), [])
        if not a.get("undo"):
            mine.append(a)
        elif mine:
            mine.pop()
    return {k: v[-1] for k, v in out.items() if v}


def newest(folder: Path) -> dict | None:
    """The answer Undo takes back."""
    open_ = []
    for a in _lines(folder):
        if not a.get("undo"):
            open_.append(a)
        elif open_:
            open_.pop()
    return open_[-1] if open_ else None


def open_answers(folder: Path) -> list[tuple[str, int]]:
    """(still, mask) of every answer that is not undone, oldest first."""
    out: list[dict] = []
    for a in _lines(folder):
        if not a.get("undo"):
            out.append(a)
        elif out:
            out.pop()
    return [(a["file"], a["mask"]) for a in out]


def removed(folder: Path, conn=None) -> dict[tuple[str, int], str]:
    """{(still, mask): "no", "cant" or "merged"} of the masks an answer took off; with `conn`, those still off."""
    from app.review import state
    out = {k: a["answer"] for k, a in given(folder).items() if a.get("answer") in DELETES}
    if conn is None or not out:
        return out
    rows = {f: state.mask_rows(conn, f) for f in {f for f, _ in out}}
    return {(f, m): what for (f, m), what in out.items() if (rows[f].get(m) or {}).get("deleted")}


def unclear(folder: Path, conn) -> dict[str, list[list[int]]]:
    """{still: [[x0, y0, x1, y1]]} of the masks answered Can't tell or Several merged: something is there, so training must
    not learn "nothing here" from the place (D250)."""
    out: dict[str, list[list[int]]] = {}
    for (f, i), what in removed(folder, conn).items():
        if what == "no":
            continue
        box = next((m["box"] for u in (results.light(folder, f) or {}).get("units", {}).values() for m in u.get("masks", [])
                    if m["mask_id"] == i), None)
        if box:
            out.setdefault(f, []).append([int(v) for v in box])
    return out


def answer_set(card: dict | None, class_list: list[dict], pick: bool = False) -> dict | None:
    """The buttons of a review card, for every screen that shows one: {"name": what it asks about, "colour", "sure",
    "yes": the big button or None when a person has to pick (an urchin without its type), "classes": the other classes,
    "standard": STANDARD}, each button {"value", "name"}, a class with its
    "colour" and the "ink" to write on it. `pick`: every class among "classes" and no big button (Edit on the class map)."""
    if not card:
        return None
    objects = [c for c in sorted(class_list, key=lambda c: c["id"]) if c.get("kind", "object") == "object"]
    unit, guess = card["masks"][0]["unit"], card.get("guess")
    names = dict(STANDARD)
    gone = guess is not None and guess not in names and all(c["name"] != guess for c in class_list)   # taken off the list
    asks = unit if guess is None or gone else guess
    c = next((c for c in objects if c["name"] == asks), None)
    shown = c or next((c for c in objects if c.get("sam_group") == asks), None)
    if pick:
        yes = None
    elif c:
        yes = {"value": f"yes:{c['id']}", "name": c["name"]}
    elif asks in DELETES:
        yes = {"value": asks, "name": names[asks]}
    else:                          # a group can hold other labels, so only a class says what all of it is
        yes = None if card.get("look") and len(card["masks"]) > 1 else {"value": "yes", "name": asks}
    return {"name": names.get(asks, asks) if not c else asks, "yes": yes,
            "colour": classes.colour(shown["id"], class_list) if shown else "#6b6b70",
            "sure": round(100 * card["sure"]) if guess is not None and not gone and card.get("sure") else None,
            "classes": [{"value": f"yes:{x['id']}", "name": x["name"], "colour": classes.colour(x["id"], class_list),
                         "ink": ink(classes.colour(x["id"], class_list))} for x in objects if pick or x is not c],
            "standard": [{"value": f"partial:{c['id']}" if k == "partial" and c else k, "name": n} for k, n in STANDARD]}


def ink(colour: str) -> str:
    """Black or white, whichever reads better on a class's colour."""
    r, g, b = (int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5))
    lum = sum(w * (v / 12.92 if v <= .04045 else ((v + .055) / 1.055) ** 2.4) for w, v in ((.2126, r), (.7152, g), (.0722, b)))
    return "#ffffff" if 1.05 / (lum + .05) >= (lum + .05) / .0533 else "#141414"


def filled(card: dict | None, was: str, of: str) -> str:
    """The button to fill after Undo: only on a card with the mask that was undone. Edit on the class map can be undone
    here too, and its mask need not be in this review (QC, PR 385)."""
    return was if card and any(f"{x['mask']}:{x['file']}" == of for x in card["masks"]) else ""


def chosen(folder: Path, class_list: list[dict]) -> tuple[str, str]:
    """(The button of the newest answer that can be undone, its mask as "id:still"), ("", "") with none: Undo shows the
    card again with it filled in."""
    open_ = []
    for a in _lines(folder):
        if not a.get("undo"):
            open_.append(a)
        elif open_:
            open_.pop()
    if not open_:
        return "", ""
    last = open_[-1]
    of = f"{last['mask']}:{last['file']}"
    if last["answer"] in DELETES:
        return last["answer"], of
    mine = [a for a in open_ if a.get("group") and a["group"] == last.get("group")] or [last]
    cid = next((a["class_id"] for a in mine if a.get("class_id") is not None), None)
    if cid is None:                     # every label was right: the class of the label
        unit = next((k for k, u in (results.light(folder, last["file"]) or {}).get("units", {}).items()
                     if any(m["mask_id"] == last["mask"] for m in u.get("masks", []))), None)
        cid = next((c["id"] for c in class_list if c["name"] == unit), None)
    what = "partial" if last["answer"] == "partial" else "yes"
    return (f"{what}:{cid}" if cid is not None else what), of


def act(conn, folder: Path, q: list[dict], what: str, every: list[tuple[str, int]], keep: list[tuple[str, int]],
        again: bool = False) -> None:
    """A review card's answer, from any screen: `what` = a button's value, or "one" (the masks still in, one at a time)."""
    what, _, cid = what.partition(":")
    alone = what == "one"
    out = list(every) if alone else [x for x in every if x not in keep]
    answer_card(conn, folder, q, [] if alone else keep, out, "yes" if alone else what, int(cid) if cid.isdigit() else None,
                again=again, alone=alone)


def queue(folder: Path, conn, files: list[str]) -> list[dict]:
    """The masks left for a person, in Review's still order then mask id: no review row, still not accepted."""
    from app.annotate import guess, look
    from app.review import state
    out = []
    # their cards never ask what lies inside what, and that decodes every mask
    by_guess = guess.load(folder) is not None or len(look.store(folder).e) > 0
    for f in files:
        raw = results.light(folder, f) if by_guess else results.read(folder, f)
        if raw is None or state.frame_state(conn, f).get("accepted"):
            continue
        rows = state.mask_rows(conn, f)
        d = cleanup.read(folder, f) or {}
        left = [(unit, m) for unit, m in cleanup.object_masks(raw) if m["mask_id"] not in rows]
        within = inside(folder, f, raw) if left and not by_guess else set()
        for unit, m in left:
            v = (d.get("masks") or {}).get(str(m["mask_id"]), {})
            out.append({"file": f, "mask": m["mask_id"], "unit": unit, "class_id": m.get("class_id"), "score": m.get("score"),
                        "verdict": v.get("verdict"), "box": m["box"], "inside": m["mask_id"] in within})
    return out


def inside(folder: Path, file: str, raw: dict) -> set[int]:
    """The masks of a still that lie mostly (INSIDE) within a larger mask of the same class: the hull under a mask of
    the whole ship (Nick, 2026-12-17). They get cards of their own; nothing is removed for him."""
    found = [(unit, m) for unit, m in cleanup.object_masks(raw)]
    key = (str(folder), file, tuple(m["mask_id"] for _, m in found))
    if key in _inside:
        return _inside[key]
    area = {}

    def px(m, box):
        return results.decode_box(m["rle"], [int(v) for v in box])
    out = set()
    for unit, m in found:
        box = m["box"]
        for other, o in found:
            if o is m or other != unit:
                continue
            ob = o["box"]
            w, h = min(box[2], ob[2]) - max(box[0], ob[0]), min(box[3], ob[3]) - max(box[1], ob[1])
            if w <= 0 or h <= 0:
                continue
            for x in (m, o):
                if x["mask_id"] not in area:
                    area[x["mask_id"]] = int(px(x, x["box"]).sum())
            mine = area[m["mask_id"]]
            if not mine or area[o["mask_id"]] < LARGER * mine:
                continue
            if int((px(m, box) & px(o, box)).sum()) >= INSIDE * mine:
                out.add(m["mask_id"])
                break
    _inside[key] = out
    return out


def _iou(a, b) -> float:
    """Overlap of two [x0, y0, x1, y1] boxes, 0 to 1."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h)


def taken_out(folder: Path) -> set[tuple[str, int]]:
    """The masks tapped out of a grid card: shown one at a time from then on."""
    try:
        rows = (Path(folder) / DIR / "taken_out.jsonl").read_text().splitlines()
        return {(r["file"], r["mask"]) for r in map(json.loads, (x for x in rows if x.strip()))}
    except (OSError, ValueError, KeyError):
        return set()


def refused(folder: Path) -> dict[tuple[str, int], dict]:
    """{(still, mask): {"not": the answers it was tapped out of, "alone": asked about by itself (tapped out twice, or
    "One by one")}} of taken_out.jsonl."""
    out: dict[tuple[str, int], dict] = {}
    try:
        rows = [json.loads(x) for x in (Path(folder) / DIR / "taken_out.jsonl").read_text().splitlines() if x.strip()]
    except (OSError, ValueError):
        return out
    for r in rows:
        x = out.get((r["file"], r["mask"]))
        alone = x is not None or "not" not in r       # a second time, One by one, or a card of before D250
        out[(r["file"], r["mask"])] = {"not": (x["not"] if x else set()) | ({r["not"]} if r.get("not") else set()), "alone": alone}
    return out


def cards(q: list[dict], out: set[tuple[str, int]] = frozenset()) -> list[dict]:
    """The queue as cards, the masks in `out` first, then in queue order of each card's first mask: {"kind", "masks"}. "place" = one class, boxes
    overlapping from still to still; "one" = a single mask: one with no such partner, and every mask in `out`.
    Masks inside a larger mask of their class (`inside`) are grouped apart from the others, the same way."""
    groups: list[list[int]] = []
    alone = []
    for i, x in enumerate(q):
        if (x["file"], x["mask"]) in out:
            alone.append(i)
            continue
        best, most = None, OVERLAP
        for g in groups:
            last = q[g[-1]]
            if last["unit"] == x["unit"] and last["file"] != x["file"] and last.get("inside") == x.get("inside"):
                v = _iou(last["box"], x["box"])
                if v >= most:
                    best, most = g, v
        if best is None:
            groups.append([i])
        else:
            best.append(i)
    made = [("place", g[n:n + CARD]) for g in groups if len(g) > 1 for n in range(0, len(g), CARD)]
    # Nick, 2026-12-17: a mask with no same-place partner is its own object and gets its own check, never a card
    # of different objects of one class
    made += [("one", g) for g in groups if len(g) == 1]
    alone_ = set(alone)
    made += [("one", [i]) for i in alone]
    made.sort(key=lambda c: (c[1][0] not in alone_, c[1][0]))   # the squares taken out first, while the card is fresh
    return [{"kind": kind, "masks": [q[i] for i in g], "inside": bool(q[g[0]].get("inside"))}
            for kind, g in made]


def next_cards(folder: Path, q: list[dict], class_list: list[dict], conn=None, files: list[str] = (), only: str = "", of: str = "") -> list[dict]:
    """The queue as cards: groups that look alike when the masks have vectors (D250; needs `conn` and the stills `files`),
    by guessed answer when the project has fingerprints (D206), else by place (D193). `only`: one class's masks (D254).
    `of`: the mask an Undo brought back ("id:still"); its card comes first."""
    from app.annotate import guess, look
    out = taken_out(folder)
    m, _, f = of.partition(":")
    top = (f, int(m)) if m.isdigit() and f else None
    made = look.cards(folder, conn, list(files), q, class_list, only, top) if conn is not None else None
    q = of_class(q, only, class_list)
    if made is None:
        made = guess.cards(folder, q, out, _lines(folder), class_list, CARD)
    made = made or []
    have = {(x["file"], x["mask"]) for c in made for x in c["masks"]}
    made += cards([x for x in q if (x["file"], x["mask"]) not in have], out)
    return sorted(made, key=lambda c: all((x["file"], x["mask"]) != top for x in c["masks"])) if top else made


def of_class(q: list[dict], only: str, class_list: list[dict]) -> list[dict]:
    """The masks of the queue that Clean up counts as class `only` (spotcheck.masks: a renamed class by its name now)."""
    names = {c["id"]: c["name"] for c in class_list}
    return [x for x in q if names.get(x["class_id"], x["unit"]) == only] if only else q


def still_only(folder: Path, only: str, of: str, class_list: list[dict]) -> str:
    """After Undo: the class under review, or "" (all) when the mask that came back ("id:still") has another label."""
    m, _, f = of.partition(":")
    units = (results.light(folder, f) or {}).get("units", {}) if only and f else {}
    return only if of_class([{"unit": n, "class_id": x.get("class_id")} for n, u in units.items() for x in u.get("masks", [])
                             if str(x["mask_id"]) == m], only, class_list) else ""


def review(folder: Path, conn, files: list[str], class_list: list[dict], only: str = "", of: str = "") -> dict:
    """What a review screen shows, on the phone and the laptop: {"left": the queue, "coming": its cards, "card": the first
    one or None, "ask": its buttons, "done", "total"}: in groups when the cards are, else in masks. `only`: the review of
    one class (D254; Nick, 2027-01-01: "to target a specific class for my review"): "left" is its masks, "others" the rest."""
    from app.annotate import look
    left = queue(folder, conn, files)
    coming = next_cards(folder, left, class_list, conn, files, only, of)
    done = answered(folder)
    total = done + len(left)
    if coming and coming[0].get("look"):
        done, total = look.count(folder, {(x["file"], x["mask"]) for x in left})
    card = coming[0] if coming else None
    every, left = len(left), of_class(left, only, class_list)
    return {"only": only, "others": every - len(left), "left": left, "coming": coming, "card": card, "ask": answer_set(card, class_list), "done": done, "total": total,
            "pct": round(100 * done / total) if total else 100}


def answered(folder: Path) -> int:
    """Answers given on the phone, less the ones undone."""
    n = 0
    for line in _lines(folder):
        n += -1 if line.get("undo") else 1
    return max(0, n)


def to_fix(folder: Path, conn) -> dict[str, list[int]]:
    """{still: [mask ids]} answered Partly covered (not undone) whose mask is still in the labels, in answer order.
    An accepted still is done (QC PR 329: Dataset already takes it), so it is left out."""
    from app.export import writers
    from app.review import state
    done = {r["file"] for r in writers.accepted_frames(conn)}
    open_: list[dict] = []
    for line in _lines(folder):
        if line.get("undo"):
            if open_:
                open_.pop()
        else:
            open_.append(line)
    out: dict[str, list[int]] = {}
    rows: dict[str, dict] = {}
    last = {(a["file"], a["mask"]): a for a in open_}       # Edit on the class map can answer a mask again
    for a in open_:
        if a.get("answer") != "partial" or last[(a["file"], a["mask"])] is not a:
            continue
        f = a["file"]
        if f in done:
            continue
        if f not in rows:
            rows[f] = state.mask_rows(conn, f)
        r = rows[f].get(a["mask"])
        if r is not None and not r["deleted"] and a["mask"] not in out.get(f, []):
            out.setdefault(f, []).append(a["mask"])
    return out


def _lines(folder: Path) -> list[dict]:
    try:
        return [json.loads(x) for x in (Path(folder) / DIR / "answers.jsonl").read_text().splitlines() if x.strip()]
    except (OSError, ValueError):
        return []


def saving(folder: Path) -> threading.RLock:
    """Hold this from reading what is left until the answer or the Undo is saved, one at a time per project: copies of
    one answer that arrive together (a link that hung, then let all through) must see each other (QC, PR 386). Phone
    and laptop run in one process, so a lock in it is enough."""
    return _saving.setdefault(str(Path(folder).resolve()), threading.RLock())


def steps(folder: Path) -> int:
    """Lines in answers.jsonl, which every answer and every Undo adds to: an Undo sent twice is done once (D252)."""
    return len(_lines(folder))


def _append(folder: Path, row: dict) -> None:
    p = Path(folder) / DIR / "answers.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a") as fh:
        fh.write(json.dumps({**row, "at": time.strftime("%Y-%m-%dT%H:%M:%S")}) + "\n")


def answer(conn, folder: Path, file: str, mask_id: int, what: str, class_id: int | None = None) -> None:
    """`class_id`: the class picked ("other"), or the guessed class a Partly covered mask gets (D206)."""
    from app.review import state
    if what not in ANSWERS:
        raise state.ReviewError("Unknown answer.")
    if mask_id in state.mask_rows(conn, file):
        return                              # answered already (a second tap, or the laptop got there first)
    if what == "yes" or (what == "partial" and class_id is None):
        state.keep(conn, folder, file, [mask_id])
    elif what in ("other", "partial"):
        cls = classes.read(folder)["data"]
        if class_id is None or not cls:
            raise state.ReviewError("Pick a class.")
        state.set_class(conn, folder, file, [mask_id], class_id, cls["classes"])
    else:
        state.delete(conn, folder, file, [mask_id])
    _append(folder, {"file": file, "mask": mask_id, "answer": what,
                     **({"class_id": class_id} if class_id is not None and what in ("other", "partial") else {})})


def edit(conn, folder: Path, file: str, mask_id: int, what: str) -> None:
    """Edit on the class map (Nick, 2026-12-31): one mask gets a new answer, also one that was answered before; `what` = a
    button's value. One review action and one line in answers.jsonl, so Undo and every count work as for the review."""
    from app.review import state
    what, _, cid = what.partition(":")
    cls = (classes.read(folder)["data"] or {"classes": []})["classes"]
    if what not in ("yes", *dict(STANDARD)) or what == "yes" and not cid.isdigit():
        raise state.ReviewError("Unknown answer.")
    class_id = int(cid) if cid.isdigit() and what not in DELETES else None
    state.edit(conn, folder, file, mask_id, class_id, what in DELETES, cls, reopen=what == "partial")
    _append(folder, {"file": file, "mask": mask_id, "answer": "other" if what == "yes" else what,
                     **({"class_id": class_id} if class_id is not None else {})})


def answer_card(conn, folder: Path, q: list[dict], keep: list[tuple[str, int]], out: list[tuple[str, int]],
                what: str, class_id: int | None = None, again: bool = False, alone: bool = False) -> None:
    """One answer (yes, no, cant, merged or partial: Partly covered, kept and listed to fix, D191) for every mask of a grid card
    in `keep`; the masks in `out` were tapped out and come
    back one at a time. Only masks still in the queue `q` and not taken out before count. One review action per still.
    `class_id`: the class a guess card asks about (D206); on a still where SAM named a mask otherwise, yes and partial
    set that class. `again`: the card holds masks that were tapped out before. `alone`: the ones in `out` are asked about
    one at a time from now on (One by one); else a look-alike group asks about them together (D250)."""
    from app.review import state
    if what not in ("yes", "no", "partial", "cant", "merged"):
        raise state.ReviewError("Unknown answer.")
    cls = classes.read(folder)["data"] if class_id is not None else None
    if class_id is not None and (not cls or class_id not in {c["id"] for c in cls["classes"]}):
        raise state.ReviewError("Pick a class.")
    asked = next((c["name"] for c in cls["classes"] if c["id"] == class_id), None) if cls else None
    unit = {(x["file"], x["mask"]): x["unit"] for x in q}
    left = set(unit) - (set() if again else taken_out(folder))         # an old page never answers a square taken out
    if again and keep and not any(x in left for x in keep):
        return                              # sent again after it was saved (D252): the squares tapped out are noted already
    known = {c["name"] for c in (classes.read(folder)["data"] or {"classes": []})["classes"]}
    group = secrets.token_hex(4)
    p = Path(folder) / DIR / "taken_out.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a") as fh:
        for f, m in out:
            if (f, m) in left:
                no = None if alone else what if what in DELETES else asked or (unit[(f, m)] if unit[(f, m)] in known else None)
                fh.write(json.dumps({"file": f, "mask": m, "group": group, **({} if alone else {"not": no or ""})}) + "\n")
    by_still: dict[str, list[int]] = {}
    for f, m in keep:
        if (f, m) in left and (f, m) not in out and m not in by_still.get(f, []):
            by_still.setdefault(f, []).append(m)
    for f, ids in by_still.items():
        row = {"answer": what}
        if what in DELETES:
            state.delete(conn, folder, f, ids)
        elif asked is None or all(unit[(f, m)] == asked for m in ids):
            state.keep(conn, folder, f, ids)
        else:
            state.set_class(conn, folder, f, ids, class_id, cls["classes"])
            row = {"answer": "other" if what == "yes" else what, "class_id": class_id}
        for m in ids:
            _append(folder, {"file": f, "mask": m, **row, "group": group})


def _action(line: dict) -> str:
    """The review action an answer (its line in answers.jsonl) makes. Undo checks it: Fix deletes the very mask a Partly covered kept (D198), and
    the review's Undo must not take that deletion back for the answer (QE PR 335)."""
    if line["answer"] in DELETES:
        return "delete"
    return "class" if line.get("class_id") is not None else "keep"


def _undo_card(conn, folder: Path, open_: list[dict]) -> bool:
    """Take back a whole grid card: each of its stills whose newest review action is still the card's."""
    from app.review import state
    group = open_[-1]["group"]
    by_still: dict[str, list[int]] = {}
    did: dict[str, str] = {}        # the action differs from still to still on a guess card (D206)
    for line in reversed(open_):
        if line.get("group") != group:
            break
        did[line["file"]] = _action(line)
        by_still.setdefault(line["file"], []).append(line["mask"])
    n = 0
    for f, ids in by_still.items():
        r = state.newest(conn, f)
        if r is None or r["action"].split()[0] != did[f] \
                or sorted(json.loads(r["before"]).get("masks", {})) != sorted(str(i) for i in ids):
            return n > 0    # the laptop acted on this still since: it and the card's earlier stills stay answered
        state.undo(conn, f, past_look=True)
        for m in ids:
            _append(folder, {"undo": True, "file": f, "mask": m, "group": group})
        n += 1
    p = Path(folder) / DIR / "taken_out.jsonl"      # the card is whole again: its tapped-out squares go back in
    try:
        rows = [x for x in p.read_text().splitlines() if x.strip() and json.loads(x).get("group") != group]
        p.write_text("".join(x + "\n" for x in rows))
    except (OSError, ValueError):
        pass
    return n > 0


def undo(conn, folder: Path) -> bool:
    """Take back the newest phone answer that is not undone yet (its still's newest review action); a grid card's
    answer is taken back whole."""
    from app.review import state
    open_ = []
    for line in _lines(folder):
        if line.get("undo"):
            if open_:
                open_.pop()
        else:
            open_.append(line)
    if not open_:
        return False
    last = open_[-1]
    if last.get("group"):
        return _undo_card(conn, folder, open_)
    r = state.newest(conn, last["file"])
    if r is None or r["action"].split()[0] != _action(last) \
            or list(json.loads(r["before"]).get("masks", {})) != [str(last["mask"])]:
        return False        # QC PR 324: the still's newest action is not this answer (the laptop acted since)
    state.undo(conn, last["file"], past_look=True)
    _append(folder, {"undo": True, "file": open_[-1]["file"], "mask": open_[-1]["mask"]})
    return True


def square(box: list, margin: float = 0.75) -> list[int]:
    """The square a close-up shows, in picture pixels: centred on the mask, it may reach past the picture's edge."""
    x0, y0, x1, y1 = box
    half = int(max(x1 - x0, y1 - y0, 107) * margin)
    cx, cy = int((x0 + x1) / 2), int((y0 + y1) / 2)
    return [cx - half, cy - half, cx + half, cy + half]


def closeup(folder: Path, file: str, mask_id: int, colour: str, size: int = 720, margin: float = 0.75,
            tint: bool = True) -> bytes:
    """A JPEG close-up of one mask: its box with margin, the mask tinted and outlined in its class colour, `size` px
    on its longer side (a grid card's squares ask for a small one). Without `tint` the outline only: the tint hides the
    colour that tells an anemone from an urchin (D250)."""
    from PIL import Image

    from app import images
    from app.stages import extract
    raw = results.read(folder, file)
    m = next((m for u in (raw or {}).get("units", {}).values() if u.get("kind") == "object"
              for m in u.get("masks", []) if m["mask_id"] == mask_id), None)     # one added by hand too (phone_fix)
    p = extract.find_file(folder, file)
    if m is None or p is None:
        raise FileNotFoundError(f"{file} mask {mask_id}")
    img = images.open_upright(Path(p)).convert("RGB")
    # UI review PR 324: a square centred on the mask; past the picture's edge the square is filled, not shifted
    want = square(m["box"], margin)
    bx = [max(0, want[0]), max(0, want[1]), min(img.width, want[2]), min(img.height, want[3])]
    plain = Image.new("RGB", (want[2] - want[0], want[3] - want[1]), (53, 81, 79))
    plain.paste(img.crop(bx), (bx[0] - want[0], bx[1] - want[1]))
    sub = np.zeros((plain.height, plain.width), dtype=bool)
    part = results.decode_box(m["rle"], bx)
    sub[bx[1] - want[1]:bx[1] - want[1] + part.shape[0], bx[0] - want[0]:bx[0] - want[0] + part.shape[1]] = part
    scale = size / max(plain.size)       # a phone-sized picture, small masks scaled up, so the outline stays thin
    size = (max(1, round(plain.width * scale)), max(1, round(plain.height * scale)))
    plain = plain.resize(size, Image.LANCZOS)
    sub = np.asarray(Image.fromarray(sub.astype(np.uint8) * 255).resize(size, Image.NEAREST)) > 0
    crop = np.asarray(plain).astype(np.float32)
    rgb = np.array([int(colour[i:i + 2], 16) for i in (1, 3, 5)], dtype=np.float32)
    if tint:
        crop[sub] = crop[sub] * 0.7 + rgb * 0.3
    edge = sub & ~cleanup._shift_all(sub, np.logical_and)
    crop[cleanup._shift_all(edge, np.logical_or)] = rgb
    out = Image.fromarray(crop.clip(0, 255).astype(np.uint8))
    buf = io.BytesIO()
    out.save(buf, "JPEG", quality=88)
    return buf.getvalue()


def qr_svg(url: str) -> str:
    """The link as an inline SVG QR code (segno, BSD-3-Clause), dark on white with its quiet zone."""
    import segno
    return segno.make(url, error="m", micro=False).svg_inline(scale=5, border=2, dark="#141414", light="#ffffff",
                                                               omitsize=False)
