"""The files of a model's results, and what they say now (D264).

<project>/models/<id>/results/<first 8 of best.pt's sha256>/ (with -by-height, see folder_of):
    predictions.jsonl  the model's finds per Validate still (find.py), each with its outline in the resized picture
    items.json         the finds next to the labels (match.py), once; written last but one
    vectors.f32        a look-alike vector per item, and map.f32 its place on the map (worker.py); absent without DINOv2
    done.json          written last: the results are there
    answers.jsonl      the person's answers, one line per press ({"act", "what", "items"} or {"undo": act})

An item never changes; what the person says of its mask now is read from the project's labels (`now`), so an answer given
anywhere in the app counts here too. Kinds: agreed (same class), other (another class), missed (only the person), extra
(only the model)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from app.annotate import phone
from app.review import state
from app.train import models, tiles

KINDS = ("agreed", "other", "missed", "extra")
DIFFER = KINDS[1:]
_items: dict[str, tuple] = {}


def folder_of(project: Path, model_id: str, sha: str) -> Path:
    """Results of a model whose tiles go by each still's height (tiles.per_height) have a folder of their own: the first ones,
    of 2027-01-01, looked at every still with one factor, which was wrong for the large ones, and are never shown."""
    mdir = models.root(project) / model_id
    by = tiles.per_height(models.read_recipe(mdir)["train"].get("eval_scale") or {})
    return mdir / "results" / (sha[:8] + ("-by-height" if by else ""))


def write(p: Path, data) -> None:
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(data, separators=(",", ":")))
    os.replace(tmp, p)


def ready(rdir: Path) -> bool:
    return (Path(rdir) / "done.json").is_file()


def read(rdir: Path) -> dict:
    """items.json: {"classes": [class ids the model knows], "stills": [names], "left_out", "items", "groups"}. Kept in memory."""
    p = Path(rdir) / "items.json"
    st = p.stat()
    stamp, old = (st.st_mtime_ns, st.st_size), _items.get(str(p))
    if old and old[0] == stamp:
        return old[1]
    data = json.loads(p.read_text())
    _items[str(p)] = (stamp, data)
    return data


def places(rdir: Path) -> np.ndarray | None:
    try:
        got = np.fromfile(Path(rdir) / "map.f32", dtype="<f4")
    except FileNotFoundError:
        return None
    return got.reshape(-1, 2) if len(got) and len(got) % 2 == 0 else None


# --- the answers ---

def lines(rdir: Path) -> list[dict]:
    """The answers that are not undone, oldest first."""
    out: list[dict] = []
    try:
        text = (Path(rdir) / "answers.jsonl").read_text()
    except FileNotFoundError:
        return out
    for line in text.splitlines():
        try:
            a = json.loads(line)
        except ValueError:
            continue                    # a line cut by a crash
        if "undo" in a:
            out = [x for x in out if x["act"] != a["undo"]]
        else:
            out.append(a)
    return out


def append(rdir: Path, row: dict) -> None:
    with (Path(rdir) / "answers.jsonl").open("a") as fh:
        fh.write(json.dumps(row) + "\n")


def now(project: Path, conn, rdir: Path) -> list[dict]:
    """Every item as it stands: {**item, "you": the class of the person's label now or None, "kind", "seen": answered here,
    "mask": its label's id, also one added here}. Without what nobody can tell, and what neither side says any more."""
    said: dict[int, dict] = {}
    for a in lines(rdir):
        for x in a["items"]:
            said[x["i"]] = {**x, "what": a["what"]}
    gone = phone.removed(project)
    rows: dict[str, dict] = {}
    out = []
    for it in read(rdir)["items"]:
        f, a = it["still"], said.get(it["id"])
        if f not in rows:
            rows[f] = state.mask_rows(conn, f)
        mask = it["mask"] if it["mask"] is not None else (a or {}).get("mask")
        you = it["you"]
        if mask is not None:
            r = rows[f].get(mask)
            if r is None:
                you = it["you"] if it["mask"] is not None else None
            elif r["deleted"]:
                if gone.get((f, mask)) in ("cant", "merged"):
                    continue
                you = None
            elif r["class_id"] is not None:
                you = r["class_id"]
        elif a and a.get("box"):                         # a detector's find: SAM outlines the box later
            what, _, cid = a["what"].partition(":")
            if what in ("cant", "merged"):
                continue
            you = int(cid) if cid.isdigit() else None
        if you is None and it["model"] is None:
            continue
        kind = "missed" if it["model"] is None else "extra" if you is None else "agreed" if you == it["model"] else "other"
        out.append({**it, "mask": mask, "you": you, "kind": kind, "seen": a is not None})
    return out


def left(got: list[dict]) -> list[dict]:
    return [x for x in got if x["kind"] in DIFFER and not x["seen"]]


def counts(got: list[dict], names: dict[int, str]) -> dict:
    """{"kinds": {kind: n}, "classes": [{"id", "name", kind: n}], "pairs": [{"you", "model", "kind", "n"}], "left"}. A find
    counts for the person's class, and for the model's when the person has no label there."""
    kinds = dict.fromkeys(KINDS, 0)
    by: dict[int, dict] = {c: dict.fromkeys(KINDS, 0) for c in names}
    pairs: dict[tuple, int] = {}
    for x in got:
        kinds[x["kind"]] += 1
        by.setdefault(x["model"] if x["you"] is None else x["you"], dict.fromkeys(KINDS, 0))[x["kind"]] += 1
        if x["kind"] in DIFFER:
            pairs[(x["you"], x["model"], x["kind"])] = pairs.get((x["you"], x["model"], x["kind"]), 0) + 1
    return {"kinds": kinds, "differ": sum(kinds[k] for k in DIFFER), "left": len(left(got)),
            "classes": [{"id": c, "name": names.get(c, str(c)), **v} for c, v in by.items()],
            "pairs": [{"you": y, "model": m, "kind": k, "n": n} for (y, m, k), n in sorted(pairs.items(), key=lambda p: -p[1])]}


def groups(rdir: Path, got: list[dict]) -> list[dict]:
    """The pages of the grouped review: {"g": its number, "you", "model", "items"}, of what is left. The groups are the ones
    made with the results, so an answer changes no other page; a find whose pair changed since comes in one after them."""
    todo = {x["id"]: x for x in left(got)}
    out, used = [], set()
    saved = read(rdir)["groups"]
    for g, s in enumerate(saved):
        mine = [todo[i] for i in s["ids"] if i in todo and (todo[i]["you"], todo[i]["model"]) == (s["you"], s["model"])]
        used |= {x["id"] for x in mine}
        if mine:
            out.append({"g": g, "you": s["you"], "model": s["model"], "items": mine})
    rest: dict[tuple, list] = {}
    for i, x in todo.items():
        if i not in used:
            rest.setdefault((x["you"], x["model"]), []).append(x)
    n = len(saved)
    for (you, model), xs in sorted(rest.items(), key=lambda p: -len(p[1])):
        for k in range(0, len(xs), 20):
            out.append({"g": n, "you": you, "model": model, "items": xs[k:k + 20]})
            n += 1
    return out


def stills(rdir: Path, got: list[dict]) -> list[dict]:
    """The stills in the order of the review one at a time, most differences first, as the results were made:
    {"n": its number, "file", "left": its differences without an answer}."""
    first: dict[str, int] = {}
    for it in read(rdir)["items"]:
        if it["you"] != it["model"]:
            first[it["still"]] = first.get(it["still"], 0) + 1
    todo: dict[str, int] = {}
    for x in left(got):
        todo[x["still"]] = todo.get(x["still"], 0) + 1
    order = sorted(set(first) | set(todo), key=lambda f: (-first.get(f, 0), f))
    return [{"n": n, "file": f, "left": todo.get(f, 0)} for n, f in enumerate(order)]
