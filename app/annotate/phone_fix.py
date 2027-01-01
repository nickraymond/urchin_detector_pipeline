"""Fix partly covered masks on the phone (Nick, 2026-12-20: "I can draw the new bounding boxes all together, hit run,
and then review the results as a batch"; D198). Four steps over the fix list (phone.to_fix):

1. draw: one mask at a time, a box round the whole object (the picture zooms and pans). Remove takes a mask out of the
   labels with nothing in its place; Later puts it at the end.
2. run: all boxes at once, as one of the laptop's own "Add a missed object" jobs (sam_add): SAM loads once (D208).
3. wait: until SAM is done with every box.
4. check: the new masks as one card. Yes takes the partly covered masks out, so their stills leave the fix list and
   Dataset takes them again; a new mask tapped out leaves the labels and its box is drawn again.

The boxes and jobs are kept in <project>/phone/fix.json ({"items": {"<mask>:<still>": {"box", "class_id", "job", "i",
"last",
"later", "note"}}, "done": [what Undo takes back], "drawn": {"<mask>:<still>": {"mask": its box, "box": his box}}}), so a
closed phone or a restart loses nothing. Every change to the labels is a normal review action.

Suggested boxes (D207; Nick, 2026-12-23: "I'm repeating the same fix 30 times", "does it update as I make new
selections"): a mask still to draw opens with the box he drew on the most similar partly covered mask (the boxes of the
two partly covered masks overlap most, at least SUGGEST_IOU), widened to cover this mask. Worked out again on every page
load from every box he has drawn ("drawn", kept after the check), so each new box improves the ones still to come. A
box he placed himself is never replaced; Use all takes every suggestion at once, as one Undo step, and a suggestion
taken that way never suggests others. Nothing reaches SAM before Run, and the new masks are still checked."""

from __future__ import annotations

import contextlib
import json
import os
import threading
from pathlib import Path

from app.annotate import phone
from app.jobctl.store import FINISHED
from app.sam import overlap, results

_lock = threading.RLock()
SUGGEST_IOU = 0.3   # measured on round 4: 69 of 83 suggestions within IoU 0.7 of the box he drew (median 0.83)


def _path(folder: Path) -> Path:
    return Path(folder) / phone.DIR / "fix.json"


def _read(folder: Path) -> dict:
    try:
        d = json.loads(_path(folder).read_text())
        return {"items": dict(d["items"]), "done": list(d["done"]), "drawn": dict(d.get("drawn") or {})}
    except (OSError, ValueError, KeyError, TypeError):
        return {"items": {}, "done": [], "drawn": {}}


def _iou(a, b) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    i = w * h
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def suggest(mask_box: list[int], drawn: list[dict]) -> list[int] | None:
    """His box on the most similar partly covered mask, widened to cover this one; None when none is similar."""
    best = max(drawn, key=lambda e: _iou(e["mask"], mask_box), default=None)
    if best is None or _iou(best["mask"], mask_box) < SUGGEST_IOU:
        return None
    b = best["box"]
    return [min(b[0], mask_box[0]), min(b[1], mask_box[1]), max(b[2], mask_box[2]), max(b[3], mask_box[3])]


def _write(folder: Path, d: dict) -> None:
    p = _path(folder)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(d))
    os.replace(tmp, p)


def _progress(folder: Path, file: str, rows: dict, entry: dict, jobs) -> tuple[str, int | None, str]:
    """(draw / boxed / wait / check, the new mask's id, a note) of one mask of the list."""
    if entry.get("job") is None:
        return "boxed" if entry.get("box") else "draw", None, entry.get("note", "")
    job = jobs.store.get(entry["job"])
    if job is None:
        return "draw", None, "SAM stopped"
    request = job["params"]["items"][entry["i"]]["request"]
    added = (results.read(folder, file) or {}).get("units", {}).get(overlap.ADDED, {}).get("masks", [])
    new = next((m["mask_id"] for m in added if m.get("request") == request), None)
    if new is not None and not (rows.get(new) or {}).get("deleted"):
        return "check", new, ""
    from app.sam import add_worker
    warned = [w for w in job.get("warnings") or [] if w.endswith(f" {file}") or f" {file}: " in w]
    if any(w.startswith(add_worker.OPEN_FAILED) for w in warned):
        return "draw", None, "Still could not be opened"
    # QC PR 346: a box the run never reached (cancel, crash, SAM failed on its still) goes back to Run, not to draw
    stopped = job["state"] in ("cancelled", "error", "missed", "interrupted")
    if warned or (stopped and entry["i"] >= (job.get("done") or 0)):
        return "boxed", None, "SAM stopped"
    if job["state"] in FINISHED or stopped:
        return "draw", None, "SAM found nothing" if job["state"] == "done" else "SAM stopped"
    return "wait", None, ""


def listing(folder: Path, conn, jobs) -> list[dict]:
    """The fix list, the masks put off with Later last."""
    from app.review import state
    d = _read(folder)
    items = d["items"]
    drawn = [e for e in d["drawn"].values() if not e.get("auto")]
    out = []
    for f, ids in phone.to_fix(folder, conn).items():
        rows = state.mask_rows(conn, f)
        raw = results.read(folder, f) or {}
        masks = {m["mask_id"]: (k, u, m) for k, u in raw.get("units", {}).items() for m in u.get("masks", [])}
        for mid in ids:
            if mid not in masks:
                continue
            key, unit, m = masks[mid]
            e = items.get(f"{mid}:{f}", {})
            what, new, note = _progress(folder, f, rows, e, jobs)
            mine = e.get("last") and not e.get("suggested_from")      # suggested_from: the stopgap of 2026-12-23
            guess = suggest(m["box"], drawn) if what == "draw" and not mine else None
            group = {int(k): v for k, v in (unit.get("classes") or {}).items()}
            cid = rows[mid].get("class_id") or m.get("class_id") or (next(iter(group)) if len(group) == 1 else None)
            out.append({"file": f, "mask": mid, "unit": key, "state": what, "new": new, "note": note, "box": m["box"],
                        "start": (e.get("last") if mine else None) or guess or e.get("last") or m["box"],      # the box he drew last opens again
                        "suggested": guess is not None,
                        "class_id": int(cid) if cid is not None else None, "pick": group if cid is None else {},
                        "later": e.get("later", 0)})
    out.sort(key=lambda x: x["later"])
    return out


def step(todo: list[dict]) -> str:
    """Which of the four steps the page shows: "" when the list is empty."""
    has = {x["state"] for x in todo}
    if "check" in has and "wait" not in has:
        return "check"
    return next((s for s in ("draw", "boxed", "wait") if s in has), "")


def one(folder: Path, conn, jobs, file: str, mask: int, what: str, box: list[int] | None = None,
        class_id: int | None = None) -> None:
    """A tap on the draw page: what = box, remove or later. `class_id`: the type picked for a mask that has none yet
    (an urchin). A mask that left the list or the step meanwhile (the laptop, a second tap) changes nothing."""
    from app.review import state
    from app.sam import add
    with _lock:
        x = next((x for x in listing(folder, conn, jobs) if (x["file"], x["mask"]) == (file, mask)), None)
        if x is None or x["state"] != "draw":
            return
        d = _read(folder)
        key = f"{mask}:{file}"
        entry = d["items"].get(key, {})
        later = {"later": entry.get("later", 0), **({"last": entry["last"]} if entry.get("last") else {})}
        undo_ = {"items": {key: later}, "gone": {}}
        if what == "later":
            d["items"][key] = {**entry, "later": max([e.get("later", 0) for e in d["items"].values()], default=0) + 1}
        elif what == "box" and box:
            raw = results.read(folder, file)
            w, h = raw["width"], raw["height"]
            box = [min(max(v, 0), w if i % 2 == 0 else h) for i, v in enumerate(box)]
            cid = x["class_id"] or (class_id if class_id in x["pick"] else None)
            try:
                add.check_request(w, h, box=box)
                note = "" if cid is not None else "Pick a type"
            except ValueError:
                note = "Box too small"
            if note:
                d["items"][key] = {**later, "note": note, **({} if note == "Box too small" else {"last": box})}
            else:
                d["items"][key] = {**later, "last": box, "box": box, "class_id": cid}
                d["drawn"][key] = {"mask": x["box"], "box": box}
                d["done"].append({**undo_, "items": {key: {**later, "last": box}}})
        elif what == "remove":
            state.delete(conn, folder, file, [mask])
            d["items"].pop(key, None)
            d["done"].append({**undo_, "gone": {file: [mask]}})
        else:
            return
        _write(folder, d)


def usable(folder: Path, todo: list[dict]) -> list[dict]:
    """The masks Use all takes: to draw, a suggestion, a type, and a box SAM accepts (the button's number, QC PR 345)."""
    from app.sam import add
    out = []
    for x in todo:
        if x["state"] != "draw" or not x["suggested"] or x["class_id"] is None:
            continue
        raw = results.read(folder, x["file"]) or {}
        try:
            add.check_request(raw["width"], raw["height"], box=x["start"])
        except (ValueError, KeyError):
            continue
        out.append(x)
    return out


def use_all(folder: Path, conn, jobs, file: str = "", mask: int = 0, box: list[int] | None = None) -> int:
    """Every suggested box at once (one Undo step); a mask with no type yet or no suggestion stays to draw. `box`: the
    box on screen for `file`/`mask`; moved by him, it is saved as his own box first (QC PR 345)."""
    with _lock:
        if box is not None and file:
            x = next((x for x in listing(folder, conn, jobs) if (x["file"], x["mask"]) == (file, mask)), None)
            if x is not None and x["state"] == "draw" and list(box) != list(x["start"]):
                one(folder, conn, jobs, file, mask, "box", box)
        d = _read(folder)
        step_ = {"items": {}, "gone": {}}
        for x in usable(folder, listing(folder, conn, jobs)):
            key = f"{x['mask']}:{x['file']}"
            entry = d["items"].get(key, {})
            step_["items"][key] = {"later": entry.get("later", 0)}
            d["items"][key] = {"later": entry.get("later", 0), "last": x["start"], "box": x["start"], "class_id": x["class_id"]}
            d["drawn"][key] = {"mask": x["box"], "box": x["start"], "auto": True}
        if step_["items"]:
            d["done"].append(step_)
            _write(folder, d)
        return len(step_["items"])


def run(folder: Path, conn, jobs) -> None:
    """Every box drawn goes to SAM in one job, which loads SAM once (D208; was one job per still, 12 s of loading
    each). What cannot be queued (the app that runs SAM is closed) keeps its box."""
    from app.stages import label
    with _lock:
        d = _read(folder)
        by_still: dict[str, list[str]] = {}
        for x in listing(folder, conn, jobs):
            if x["state"] == "boxed":
                by_still.setdefault(x["file"], []).append(f"{x['mask']}:{x['file']}")
        if not by_still:
            return
        keys = [k for ks in by_still.values() for k in ks]
        old = {d["items"][k]["job"]: d["items"][k] for k in keys if d["items"][k].get("job") is not None}
        for k in keys:                     # a box back from a stopped run: its box and type come from that job
            e = d["items"][k]
            if e.get("job") is not None:
                it = (jobs.store.get(e["job"]) or {"params": {"items": {}}})["params"]["items"][e["i"]]
                d["items"][k] = {**e, "box": e.get("last") or it["box"], "class_id": it["class_id"]}
        items = {f: [{"class_id": d["items"][k]["class_id"], "box": d["items"][k]["box"]} for k in ks]
                 for f, ks in by_still.items()}
        try:
            job = jobs.submit("sam_add", label.add_params_many(folder, items), project=str(folder))
        except Exception as e:
            print(f"phone fix: {len(by_still)} stills not queued: {type(e).__name__}: {e}", flush=True)
            for k in keys:
                d["items"][k]["note"] = "App not running on the Mac"
            _write(folder, d)
            return
        for jid in old:                    # an interrupted run is ended, so Resume on the laptop cannot add them twice
            if (jobs.store.get(jid) or {}).get("state") == "interrupted":
                with contextlib.suppress(Exception):
                    jobs.cancel(jid)
        for i, k in enumerate(keys):
            d["items"][k] = {"later": d["items"][k].get("later", 0), "last": d["items"][k]["box"], "job": job, "i": i}
        # a box SAM works on is not taken back
        d["done"] = [u for u in d["done"] if u["gone"] or not set(u["items"]) & set(keys)]
        _write(folder, d)


def progress(folder: Path, jobs) -> dict | None:
    """The SAM run of the wait step, as the job bar shows it: done / total boxes and seconds left (D208)."""
    ids = {e["job"] for e in _read(folder)["items"].values() if "job" in e}
    rows = [r for r in (jobs.store.get(i) for i in ids) if r and r["state"] not in (*FINISHED, "interrupted")]
    if not rows:
        return None
    done, total = sum(r.get("done") or 0 for r in rows), sum(r.get("total") or 0 for r in rows)
    eta = [r.get("eta_s") for r in rows if r["state"] == "running"]
    return {"done": done, "total": total, "percent": round(100 * done / total, 1) if total else 0.0,
            "eta_s": eta[0] if eta and eta[0] else None, "queued": all(r["state"] == "queued" for r in rows)}


def check(folder: Path, conn, jobs, keep: list[tuple[str, int]], out: list[tuple[str, int]]) -> None:
    """The batch's answer, (still, partly covered mask) pairs: `keep` = the new mask is right, the partly covered one
    goes; `out` = the new one goes and the box is drawn again. One review action per still."""
    from app.review import state
    with _lock:
        new = {(x["file"], x["mask"]): x for x in listing(folder, conn, jobs) if x["state"] == "check"}
        d = _read(folder)
        step_ = {"items": {}, "gone": {}}
        for f, m in dict.fromkeys([*keep, *out]):
            if (f, m) not in new:
                continue
            key = f"{m}:{f}"
            entry = d["items"].pop(key)
            step_["items"][key] = entry
            if (f, m) in out:
                d["items"][key] = {"later": entry.get("later", 0), "last": entry.get("last")}
            step_["gone"].setdefault(f, []).append(new[f, m]["new"] if (f, m) in out else m)
        if not step_["gone"]:
            return
        for f, ids in step_["gone"].items():
            state.delete(conn, folder, f, ids)
        d["done"].append(step_)
        _write(folder, d)


def steps(folder: Path) -> int:
    """Steps Undo can take back: an Undo sent twice is done once (D252)."""
    return len(_read(folder)["done"])


def undo(folder: Path, conn) -> bool:
    """Take back the newest box, Remove or batch answer, unless one of its stills was changed since (the laptop)."""
    from app.review import state
    with _lock:
        d = _read(folder)
        if not d["done"]:
            return False
        last = d["done"][-1]
        for f, ids in last["gone"].items():
            r = conn.execute("SELECT before, action FROM label_review_log WHERE frame = ? ORDER BY id DESC LIMIT 1",
                             (f,)).fetchone()
            if r is None or r["action"] != "delete" or sorted(json.loads(r[0]).get("masks", {})) != sorted(str(i) for i in ids):
                return False
        for f in last["gone"]:
            state.undo(conn, f)
        d["done"].pop()
        d["items"].update(last["items"])
        for k, e in last["items"].items():
            if not e.get("box") and "job" not in e:
                d["drawn"].pop(k, None)      # a box taken back suggests nothing
        _write(folder, d)
        return True
