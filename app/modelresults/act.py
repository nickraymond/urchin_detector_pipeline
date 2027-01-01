"""The person's answers in the Results review, and Undo (D264). What an answer does to the labels:

- the label is already what was pressed: nothing is written but the answer itself;
- another class, Partly covered, Several merged, Can't tell or None of these on one's own label: phone.edit, as Edit on the
  class map, so the answer counts everywhere;
- a find without a label: None of these writes nothing. Anything else adds the model's outline as a mask and answers that.
  A model that draws no outlines gives its box to Add missing, where SAM draws the outline (or, for Can't tell and Several
  merged, the place is left out of training)."""

from __future__ import annotations

import json
import secrets
from pathlib import Path

from app.annotate import missing, phone
from app.evaluate import run as runs
from app.modelresults import match, store
from app.review import state
from app.sam import add, results

WAIT = "Wait for the running job."
OPEN = ("queued", "running", "pausing", "paused", "interrupted")


def busy(jobs, folder: Path, kinds=("owl_stills", "sam", "sam_add", "cleanup")) -> bool:
    """A job that writes this project's masks is not over."""
    return any(j["kind"] in kinds and j.get("project") == str(folder) and j["state"] in OPEN for j in jobs.list())


def _find(rdir: Path, item: dict) -> dict:
    return next(line for _, line in runs._lines(rdir) if line["file"] == item["still"])


def _request(rdir: Path, item: dict) -> str:
    return f"results-{rdir.parents[1].name}-{rdir.name}-{item['id']}"


def _one(conn, folder: Path, rdir: Path, x: dict, what: str) -> dict:
    """Answer one item; returns its line for answers.jsonl: {"i", "mask": its label, "edited": a phone answer was written,
    "added": the model's outline became a mask, "box": the id of the box given to Add missing}."""
    kind, _, cid = what.partition(":")
    line = {"i": x["id"]}
    if x["mask"] is not None:
        row = state.mask_rows(conn, x["still"]).get(x["mask"])
        off = bool(row and row["deleted"])
        if (kind == "no" and off) or (kind == "yes" and not off and int(cid) == x["you"]):
            return {**line, "mask": x["mask"]}
        phone.edit(conn, folder, x["still"], x["mask"], what)
        return {**line, "mask": x["mask"], "edited": True}
    if kind == "no":
        return line
    raw = results.read(folder, x["still"])
    if raw is None:
        raise ValueError(f"{x['still']} has no labels any more.")
    W, H = raw["width"], raw["height"]
    got = match.native(_find(rdir, x), x["n"], W, H)
    if got is None:
        return {**line, "box": missing.add(folder, x["still"], x["box"], None if kind in ("cant", "merged") else int(cid), W, H)}
    mask = add.save(folder, x["still"], {"prompt": "model", "score": x["score"], "box": got[0], "mask": got[1]}, x["model"],
                    _request(rdir, x), W, H)
    phone.edit(conn, folder, x["still"], mask, what)
    return {**line, "mask": mask, "edited": True, "added": True}


def answer(conn, folder: Path, rdir: Path, jobs, what: str, ids: list[int], class_list: list[dict], again: bool = False) -> None:
    """One press for every item in `ids` that is still to review; `again`: also one that was answered (one at a time, Edit)."""
    kind, _, cid = what.partition(":")
    objects = {c["id"] for c in class_list if c.get("kind", "object") == "object"}
    if kind not in ("yes", *dict(phone.STANDARD)) or kind in ("yes", "partial") and (not cid.isdigit() or int(cid) not in objects):
        raise ValueError("Pick a class.")
    with phone.saving(folder):
        said = {x["i"]: (a["what"], x) for a in store.lines(rdir) for x in a["items"]}
        todo = [x for x in store.now(folder, conn, rdir) if x["id"] in ids and (not x["seen"] or again)
                and said.get(x["id"], ("",))[0] != what]            # the same press sent twice is one answer
        if not todo:
            return
        if busy(jobs, folder, ("owl_stills", "sam", "cleanup")):
            raise ValueError(WAIT)
        if any(said.get(x["id"], ("", {}))[1].get("box") for x in todo):
            raise ValueError("SAM has this one. Undo first, or change it in Clean up.")
        draws = any(x["mask"] is None for x in todo) and kind != "no" and busy(jobs, folder, ("sam_add",))
        if draws and match.native(*_sized(folder, rdir, next(x for x in todo if x["mask"] is None))) is not None:
            raise ValueError(WAIT)                    # it writes the same files
        act = {"act": secrets.token_hex(4), "what": what, "items": []}
        try:
            for x in todo:
                act["items"].append(_one(conn, folder, rdir, x, what))
        finally:                                      # also what was done before something went wrong
            if act["items"]:
                store.append(rdir, act)
        for f in {x["still"] for x, line in zip(todo, act["items"]) if line.get("box")}:
            missing.send(folder, conn, jobs, f)


def _sized(folder: Path, rdir: Path, x: dict) -> tuple:
    raw = results.read(folder, x["still"])
    return _find(rdir, x), x["n"], raw["width"], raw["height"]


def undo(conn, folder: Path, rdir: Path, jobs) -> list[int]:
    """Take the newest answer back, whole or not at all; the ids of its items. ValueError: something changed since."""
    with phone.saving(folder):
        done = store.lines(rdir)
        if not done:
            return []
        act, still = done[-1], {x["id"]: x["still"] for x in store.read(rdir)["items"]}
        edits = [(still[x["i"]], x["mask"]) for x in act["items"] if x.get("edited")]
        if any(x.get("added") or x.get("box") for x in act["items"]) and busy(jobs, folder):
            raise ValueError(WAIT)
        if edits and (phone.open_answers(folder)[-len(edits):] != edits or not _newest(conn, edits)):
            raise ValueError("Something changed since. Nothing was undone.")
        for _ in edits:
            if not phone.undo(conn, folder):
                raise ValueError("Something changed since.")
        for x in act["items"]:
            if x.get("added"):
                add.take_back(folder, still[x["i"]], _request(rdir, {"id": x["i"]}))
            if x.get("box"):
                missing.remove(folder, conn, jobs, still[x["i"]], x["box"])
        store.append(rdir, {"undo": act["act"]})
        return [x["i"] for x in act["items"]]


def _newest(conn, edits: list[tuple[str, int]]) -> bool:
    """The newest review actions of every still are these edits."""
    by: dict[str, list[int]] = {}
    for f, m in edits:
        by.setdefault(f, []).append(m)
    for f, ids in by.items():
        rows = conn.execute("SELECT before FROM label_review_log WHERE frame = ? AND action != 'look' ORDER BY id DESC LIMIT ?",
                            (f, len(ids))).fetchall()
        if [list(json.loads(r["before"]).get("masks", {})) for r in rows] != [[str(m)] for m in reversed(ids)]:
            return False
    return True
