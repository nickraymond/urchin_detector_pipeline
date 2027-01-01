"""Add missing on the phone (D242; Nick, 2026-12-30: "I can review then but it needs to be in mobile app"): boxes drawn
around animals that have no mask yet, and boxes around areas too far or too dark to label ("Ignore area").

A drawn box is kept at once, so closing the page loses nothing. Going to the next still sends that still's boxes as one
of the laptop's own "Add a missed object" jobs (sam_add); several stills wait in line while the person draws on. SAM's
new outlines are looked at together at the end: a wrong one is taken off and its box is there to draw again.

<project>/phone/missing.json: {"stills": {still: [{"id", "class_id", "box", "request", "job", "ok", "bad"}]}}; "request" is
SAM's, "ok" = the person said yes to its outline, "bad" = said no. What SAM drew is in sam_raw as ever.
<project>/leave_out.json: {still: [{"id", "box"}]}, boxes [x0, y0, x1, y1] in still pixels. Create dataset writes them,
and the boxes without an outline, as `ignore_boxes` (D214): training learns nothing there and a detection there is
neither right nor wrong."""

from __future__ import annotations

import json
import os
import threading
import uuid
from pathlib import Path

from app.jobctl.store import FINISHED
from app.sam import classes, overlap, results

LEAST = 4                                # pixels of a box's side, as add.check_request
_lock = threading.Lock()                 # the page's requests come one after another, but not from one thread


def _path(folder: Path) -> Path:
    return Path(folder) / "phone" / "missing.json"


def _out_path(folder: Path) -> Path:
    return Path(folder) / "leave_out.json"


def _read(p: Path) -> dict:
    try:
        return json.loads(p.read_text())
    except FileNotFoundError:
        return {}
    except ValueError as e:
        raise ValueError(f"{p} cannot be read ({e}). Move it away to start again.") from e


def _write(p: Path, d: dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(d))
    os.replace(tmp, p)


def left_out(folder: Path, file: str) -> list[list[int]]:
    """The areas of a still marked with "Ignore area"."""
    return [e["box"] for e in _read(_out_path(folder)).get(file, [])]


def unlabeled(folder: Path, conn) -> dict[str, list[list[int]]]:
    """{still: [[x0, y0, x1, y1]]} of the places nothing may be learned from: the areas left out, and the boxes round an
    animal that still has no outline, and the masks answered Can't tell or Several merged (D250)."""
    from app.annotate import phone
    out = phone.unclear(folder, conn)
    for f, es in _read(_out_path(folder)).items():
        out.setdefault(f, []).extend(e["box"] for e in es)
    for f, es in _read(_path(folder)).get("stills", {}).items():
        added = _added(folder, conn, f)
        for e in es:
            m, off = added.get(e.get("request")) or (None, True)
            if m is None or off:
                out.setdefault(f, []).append(e["box"])
    return {f: b for f, b in out.items() if b}


def _added(folder: Path, conn, file: str) -> dict[str, tuple[dict, bool]]:
    """{request: (the mask SAM drew for it, taken off)} of a still."""
    from app.review import state
    rows = state.mask_rows(conn, file)
    unit = (results.read(folder, file) or {}).get("units", {}).get(overlap.ADDED, {})
    return {m["request"]: (m, bool((rows.get(m["mask_id"]) or {}).get("deleted")))
            for m in unit.get("masks", []) if m.get("request")}


def _state(entry: dict, added: dict, jobs) -> tuple[str, int | None]:
    """(drawn / wait / done / none, its mask) of one box: none = SAM found no outline, or a wrong one."""
    if entry.get("bad"):
        return "none", None
    if not entry.get("request"):
        return "drawn", None
    got = added.get(entry["request"])
    if got:
        return ("none", None) if got[1] else ("done", got[0]["mask_id"])
    job = jobs.store.get(entry["job"])
    if job is None or job["state"] in ("cancelled", "error", "missed", "interrupted"):
        return "drawn", None                    # SAM never got to it: it goes along with the next ones
    return ("none" if job["state"] in FINISHED else "wait"), None


def _outline(m: dict) -> list[list[float]]:
    from app.export import writers
    return writers.polygons(results.decode_box(m["rle"], m["box"]), m["box"][0], m["box"][1])


def still(folder: Path, conn, jobs, file: str, class_list: list[dict]) -> dict:
    """What the page draws on a still: {"labels": [{"c", "p"}] the masks that are there, "boxes": [{"id", "box", "c",
    "state", "p"}] the person's own, "out": [{"id", "box"}]}."""
    from app.review import state
    colour = {c["id"]: classes.colour(c["id"], class_list) for c in class_list}
    added, own, mine = _added(folder, conn, file), [], set()
    for e in _read(_path(folder)).get("stills", {}).get(file, []):
        what, mask = _state(e, added, jobs)
        if mask is not None:
            mine.add(mask)
        own.append({"id": e["id"], "box": e["box"], "c": colour.get(e["class_id"], "#e0218a"), "state": what,
                    "p": _outline(added[e["request"]][0]) if mask is not None else []})
    labels = []
    if results.read(folder, file) is not None:
        fin = state.final(folder, conn, file, class_list)
        raw = {m["mask_id"]: m for u in fin["raw"]["units"].values() for m in u["masks"]}
        labels = [{"c": colour.get(o["class_id"], classes.UNTAGGED_COLOUR), "p": _outline(raw[o["mask_id"]])}
                  for o in fin["objects"] if o["mask_id"] not in mine]
    return {"labels": labels, "boxes": own, "out": _read(_out_path(folder)).get(file, [])}


def _inside(a: list[int], b: list[int]) -> bool:
    """Whether the middle of one box is in the other."""
    return any(q[0] <= (p[0] + p[2]) / 2 <= q[2] and q[1] <= (p[1] + p[3]) / 2 <= q[3] for p, q in ((a, b), (b, a)))


def add(folder: Path, file: str, box: list[int], class_id: int | None, width: int, height: int, lost=()) -> str:
    """Keep a drawn box, held to the still, and return its id; class_id None = leave this area out. It takes the place of a box on the same
    spot that gave no outline (`lost`: the still's own such boxes)."""
    x0, y0, x1, y1 = max(0, box[0]), max(0, box[1]), min(width, box[2]), min(height, box[3])
    if x1 - x0 < LEAST or y1 - y0 < LEAST:
        raise ValueError("Draw a larger box.")
    e = {"id": uuid.uuid4().hex[:8], "box": [x0, y0, x1, y1]}
    with _lock:
        if class_id is None:
            d = _read(_out_path(folder))
            d.setdefault(file, []).append(e)
            _write(_out_path(folder), d)
        else:
            d = _read(_path(folder))
            mine = d.setdefault("stills", {}).setdefault(file, [])
            mine[:] = [x for x in mine if x["id"] not in {b["id"] for b in lost if _inside(b["box"], e["box"])}]
            mine.append({**e, "class_id": class_id})
            _write(_path(folder), d)
    return e["id"]


def remove(folder: Path, conn, jobs, file: str, key: str) -> None:
    """Take back one of the person's own boxes, and the outline SAM made of it. One that SAM is at has to wait."""
    from app.review import state
    with _lock:
        d = _read(_out_path(folder))
        if any(e["id"] == key for e in d.get(file, [])):
            d[file] = [e for e in d[file] if e["id"] != key]
            _write(_out_path(folder), {f: es for f, es in d.items() if es})
            return
        d = _read(_path(folder))
        mine = d.get("stills", {}).get(file, [])
        e = next((e for e in mine if e["id"] == key), None)
        if e is None:
            return
        what, mask = _state(e, _added(folder, conn, file), jobs)
        if what == "wait":
            raise ValueError("SAM is still drawing this one.")
        if mask is not None:
            state.delete(conn, folder, file, [mask])
        d["stills"][file] = [x for x in mine if x["id"] != key]
        _write(_path(folder), {"stills": {f: es for f, es in d["stills"].items() if es}})


def send(folder: Path, conn, jobs, file: str) -> list[int]:
    """Queue SAM for the still's boxes it has not seen; the jobs' numbers. A box whose job stopped keeps its request, so
    SAM draws it once, also when the stopped job goes on later."""
    from app.stages import label
    with _lock:
        d = _read(_path(folder))
        added = _added(folder, conn, file)
        new = [e for e in d.get("stills", {}).get(file, []) if _state(e, added, jobs)[0] == "drawn"]
        out = []
        for k in range(0, len(new), label.ADD_MAX):
            some = new[k:k + label.ADD_MAX]
            params = label.add_params(folder, file, [{"class_id": e["class_id"], "box": e["box"]} for e in some])
            for e, item in zip(some, params["items"]):
                item["request"] = e.get("request") or item["request"]
            out.append(jobs.submit("sam_add", params, project=str(folder)))
            for e, item in zip(some, params["items"]):
                e.update(request=item["request"], job=out[-1])
            _write(_path(folder), d)
        return out


def tally(folder: Path, conn, jobs) -> dict:
    """{"check": [(still, mask)] SAM's outlines nobody has looked at, "wait": how many it is still at, "again": [stills
    with a box that gave no good outline or never got to SAM, and that the person was not sent back to yet]}."""
    check, wait, again = [], 0, []
    for f, es in sorted(_read(_path(folder)).get("stills", {}).items()):
        added = _added(folder, conn, f)
        for e in es:
            what, mask = _state(e, added, jobs)
            if what == "done" and not e.get("ok"):
                check.append((f, mask))
            wait += what == "wait"
            if what in ("none", "drawn") and not e.get("back") and f not in again:
                again.append(f)
    return {"check": check, "wait": wait, "again": again}


def back(folder: Path, file: str) -> None:
    """The person is sent back to this still's boxes without an outline: once is enough, an animal may have none."""
    with _lock:
        d = _read(_path(folder))
        for e in d.get("stills", {}).get(file, []):
            e["back"] = True
        _write(_path(folder), d)


def checked(folder: Path, conn, shown: list[tuple[str, int]], wrong: list[tuple[str, int]]) -> None:
    """The person looked at SAM's outlines `shown`: the wrong ones are taken off, their boxes stay to be drawn again."""
    from app.review import state
    with _lock:
        d = _read(_path(folder))
        for f in dict.fromkeys(f for f, _ in shown):
            added = _added(folder, conn, f)
            ids = {m["mask_id"]: r for r, (m, off) in added.items() if not off}
            bad = [i for g, i in wrong if g == f and i in ids]
            if bad:
                state.delete(conn, folder, f, bad)
            for e in d.get("stills", {}).get(f, []):
                i = next((i for i, r in ids.items() if r == e.get("request")), None)
                if (f, i) in shown:
                    e["bad" if i in bad else "ok"] = True
        _write(_path(folder), d)
