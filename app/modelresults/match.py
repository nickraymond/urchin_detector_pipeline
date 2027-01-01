"""Results (D264), the second job: `python -m app.modelresults.match <job.json>`. Puts the finds of find.py next to the
project's labels as they are now, and lays all of it out as a map.

Per still, with overlap (IoU, of the outlines when the model draws them, else of the boxes) from OVERLAP up: each find, the
surest first, takes the free label of its own class it overlaps most; then what is left takes a label of any class. A label
without a find is missed, a find without a label extra. Left out, because nothing can be said of them: a second find on a
label that is taken, a find on an animal of a class the model was not trained on, and one on a place marked as not to learn
from (missing.unlabeled).

Only a mask the person approved is their label, as for Dataset (D216). The other masks get a find when the labels have
theirs; store.settle leaves those out until a person answers the mask (D267).

The groups of the review: one pair of answers (you, the model) each, split by look (look.split), at most look.SIZE."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

from app import db
from app.annotate import look
from app.jobctl import Kind
from app.jobctl import worker as jw
from app.modelresults import find, store
from app.sam import classes, results

OVERLAP = store.OVERLAP
SAME = 0.5      # two masks are on one animal from this IoU up


def native(line: dict, k: int, width: int, height: int) -> tuple[list[int], np.ndarray] | None:
    """Find `k` of a still's line in the still's own pixels: (box [x0, y0, x1, y1], bool mask in it); None without outline."""
    m = line["masks"][k]
    if not m or not m["w"] or not m["h"]:
        return None
    from PIL import Image
    fx, fy = width / line["size"][0], height / line["size"][1]
    x0, y0 = max(0, round(m["x"] * fx)), max(0, round(m["y"] * fy))
    x1, y1 = min(width, round((m["x"] + m["w"]) * fx)), min(height, round((m["y"] + m["h"]) * fy))
    if x1 <= x0 or y1 <= y0:
        return None
    a = np.asarray(Image.fromarray(find.unpacked(m).astype(np.uint8) * 255).resize((x1 - x0, y1 - y0), Image.BILINEAR)) > 127
    ys, xs = np.flatnonzero(a.any(1)), np.flatnonzero(a.any(0))
    if not len(ys):
        return None
    a = a[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1]
    return [int(x0 + xs[0]), int(y0 + ys[0]), int(x0 + xs[-1] + 1), int(y0 + ys[-1] + 1)], a


def overlap(a: tuple, b: tuple) -> float:
    """IoU of two (box, mask or None); boxes alone when either has no mask."""
    (p, m), (q, n) = a, b
    x0, y0, x1, y1 = max(p[0], q[0]), max(p[1], q[1]), min(p[2], q[2]), min(p[3], q[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    if m is None or n is None:
        both = (x1 - x0) * (y1 - y0)
        whole = (p[2] - p[0]) * (p[3] - p[1]) + (q[2] - q[0]) * (q[3] - q[1]) - both
    else:
        both = int((m[y0 - p[1]:y1 - p[1], x0 - p[0]:x1 - p[0]] & n[y0 - q[1]:y1 - q[1], x0 - q[0]:x1 - q[0]]).sum())
        whole = int(m.sum()) + int(n.sum()) - both
    return both / whole if whole else 0.0


def pairs(finds: list[dict], labels: list[dict], known: set[int], ignore: list[list[int]]) -> list[tuple[dict | None, dict | None]]:
    """[(label or None, find or None)] of one still. Both are {"class", "box", "mask"}, a find also "score"."""
    table = [[overlap((f["box"], f["mask"]), (x["box"], x["mask"])) for x in labels] for f in finds]
    order = sorted(range(len(finds)), key=lambda i: -finds[i]["score"])
    of, taken = {}, set()
    for same in (True, False):
        for i in order:
            free = [(v, j) for j, v in enumerate(table[i]) if v >= OVERLAP and i not in of and j not in taken
                    and labels[j]["class"] in known and (labels[j]["class"] == finds[i]["class"] or not same)]
            if free:
                of[i] = max(free)[1]
                taken.add(of[i])
    out = [(labels[j], finds[i]) for i, j in of.items()]
    out += [(x, None) for j, x in enumerate(labels) if j not in taken and x["class"] in known]
    for i, f in enumerate(finds):
        if i not in of and not store.within(f["box"], ignore) and all(v < OVERLAP for v in table[i]):
            out.append((None, f))
    return out


def outline(f: dict) -> list[list[float]]:
    from app.export import writers
    x0, y0, x1, y1 = f["box"]
    return writers.polygons(f["mask"], x0, y0) if f["mask"] is not None else [[x0, y0, x1, y0, x1, y1, x0, y1]]


def still_items(line: dict, fin: dict, still_open: list[dict], known: set[int], ignore: list) -> list[dict]:
    """The items of one still, without their numbers (`id`): see store.py. `fin`: the still with the approved masks alone;
    `still_open`: its other objects. "box" holds both outlines; "at" is the one the
    close-up is of; "poly" the model's outline; "n" the find's place in its line."""
    W, H = fin["width"], fin["height"]
    raw = {m["mask_id"]: m for u in fin["raw"]["units"].values() for m in u["masks"]}
    finds = []
    for k, (c, x, y, w, h, score) in enumerate(line["boxes"]):
        got = native(line, k, W, H)
        box = got[0] if got else [int(max(0, x)), int(max(0, y)), int(min(W, np.ceil(x + w))), int(min(H, np.ceil(y + h)))]
        if box[2] > box[0] and box[3] > box[1]:
            finds.append({"class": int(c), "box": box, "mask": got[1] if got else None, "score": score, "n": k})
    draws = any(f["mask"] is not None for f in finds)
    labels = [{"class": o["class_id"], "box": [int(v) for v in o["box"]], "id": o["mask_id"],
               "mask": results.decode_box(raw[o["mask_id"]]["rle"], [int(v) for v in o["box"]]) if draws else None}
              for o in [*fin["objects"], *still_open]]
    mine = labels[:len(fin["objects"])]             # an open mask on an approved one's animal is that animal
    labels = mine + [x for x in labels[len(mine):] if all(overlap((x["box"], x["mask"]), (y["box"], y["mask"])) < SAME for y in mine)]
    out = []
    for x, f in pairs(finds, labels, known, ignore):
        a, b = (x or f)["box"], (f or x)["box"]
        out.append({"still": fin["frame"], "mask": x["id"] if x else None, "you": x["class"] if x else None,
                    "model": f["class"] if f else None, "score": round(f["score"], 3) if f else None, "n": f["n"] if f else None,
                    "at": a, "box": [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])],
                    "poly": outline(f) if f else []})
    return out


def groups(items: list[dict], e: np.ndarray | None) -> list[dict]:
    """[{"you", "model", "ids"}]: two classes that were mixed up first, then the largest pairs; the surest finds first."""
    by: dict[tuple, list[dict]] = {}
    for x in items:
        if x["you"] != x["model"]:
            by.setdefault((x["you"], x["model"]), []).append(x)
    out = []
    for (you, model), xs in sorted(by.items(), key=lambda p: (None in p[0], -len(p[1]))):
        xs = sorted(xs, key=lambda x: (-(x["score"] or 0), x["id"]))
        parts = look.split(e[[x["id"] for x in xs]]) if e is not None else [
            list(range(k, min(k + look.SIZE, len(xs)))) for k in range(0, len(xs), look.SIZE)]
        parts = [[xs[i]["id"] for i in sorted(p)] for p in parts]
        out += [{"you": you, "model": model, "ids": ids} for ids in sorted(parts, key=lambda ids: (-len(ids), ids))]
    return out


def vectors(job: dict, items: list[dict]) -> np.ndarray:
    """A look-alike vector per item, as look_worker makes them, at length 1 about their mean."""
    from app.annotate import look_worker
    if job.get("model_hook"):
        import importlib
        mod, name = job["model_hook"].split(":")
        model = getattr(importlib.import_module(mod), name)(job)
    else:
        model = look_worker.Dino(job)
    by: dict[str, list[dict]] = {}
    for x in items:
        by.setdefault(x["still"], []).append(x)
    out = np.zeros((len(items), look.DIM), np.float32)
    for k, (f, xs) in enumerate(by.items(), 1):
        crops = look_worker.closeups(job["paths"][f], [x["at"] for x in xs])
        out[[x["id"] for x in xs]] = np.concatenate([model.run(crops[n:n + look_worker.BATCH]) for n in range(0, len(crops), look_worker.BATCH)])
        jw.emit("progress", percent=20 + 65 * k / len(by), message=f"looking at still {k} of {len(by)}")
    if not np.isfinite(out).all():
        raise RuntimeError("The look-alike model gave numbers that are not finite.")
    out -= out.mean(0)
    return out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-9)


def prepare(p: dict) -> dict:
    from app.stages import extract, label
    folder = Path(p["folder"])
    files = [line["file"] for _, line in find.runs._lines(Path(p["results"]))]
    paths = {f: str(fp) for f in files if (fp := extract.find_file(folder, f)) is not None}
    return {**p, "paths": paths, "model_id": look.MODEL_ID, "model_hook": look.MODEL_HOOK, "look": look.installed(),
            "device": "cpu" if look.MODEL_HOOK else label.pick_device(p.get("limits") or {})}


def kind() -> Kind:
    return Kind("results_map", module="app.modelresults.match", prepare=prepare, item="map", pausable=False,
                env={"PYTORCH_ENABLE_MPS_FALLBACK": "1", "HF_HUB_OFFLINE": "1"})


def after_find(jobs, job: dict) -> None:
    """runner.on_done: the finds are there, so the map is next."""
    if job["kind"] == "results":
        p = job["params"]
        jobs.submit("results_map", {k: p[k] for k in ("folder", "model", "results", "class_ids")}, project=job["project"])


def main() -> None:
    from app.annotate import missing, spotcheck
    from app.export import writers
    from app.review import state
    job = jw.load_job()
    jw.listen()
    folder, out, known = Path(job["folder"]), Path(job["results"]), set(job["class_ids"])
    lines = [line for _, line in find.runs._lines(out)]
    class_list = (classes.read(folder)["data"] or {"classes": []})["classes"]
    items, stills, gone = [], [], 0
    conn = db.connect(folder / "state.sqlite")
    try:
        ignore = missing.unlabeled(folder, conn)
        approved = spotcheck.approved(folder, conn, [line["file"] for line in lines if line["file"] in job["paths"]], class_list)
        for k, line in enumerate(lines, 1):
            f = line["file"]
            if f not in job["paths"] or results.light(folder, f) is None:
                gone += 1               # not among this project's labels (any more): nothing to compare with
                continue
            stills.append(f)
            every, mine = state.final(folder, conn, f, class_list), approved.get(f, set())
            fin = state.final(folder, conn, f, class_list, drop=writers.other_masks(every, mine))
            items += still_items(line, fin, [o for o in every["objects"] if o["mask_id"] not in mine], known, ignore.get(f, []))
            jw.emit("progress", percent=20 * k / len(lines), message=f"comparing still {k} of {len(lines)}")
        for i, x in enumerate(items):
            x["id"] = i
        shown = store.settle(folder, conn, items, {})
    finally:
        conn.close()
    if not stills:
        raise RuntimeError("None of the model's Validate stills is in this project with labels, so there is nothing to compare with.")
    e = vectors(job, items) if items and job["look"] else None
    if e is not None:
        jw.emit("progress", percent=88, message="laying out the map")
        tmp = out / "vectors.npy"
        np.save(tmp, e)
        # scikit-learn and torch in one process can clash over OpenMP on a Mac (class_map.py)
        r = subprocess.run([sys.executable, "-m", "app.modelresults.place", str(out), str((job.get("limits") or {}).get("threads") or 0)],
                           capture_output=True, text=True)
        tmp.unlink()
        if r.returncode:
            raise RuntimeError(f"The map could not be laid out: {r.stderr.strip()[-400:]}")
    else:
        (out / "map.f32").unlink(missing_ok=True)
    store.write(out / "items.json", {"format": store.FORMAT, "class_ids": sorted(known), "stills": stills, "left_out": gone, "items": items,
                                     "groups": groups(shown, e)})
    store.write(out / "done.json", {"format": store.FORMAT, "items": len(items), "stills": len(stills), "map": e is not None})
    differ = sum(x["you"] != x["model"] for x in shown)
    jw.emit("item", i=1, n=1, name="map", counts={"labels and finds": len(shown)})
    jw.emit("done", message=f"Results: {differ} of {len(shown)} finds and labels differ on {len(stills)} stills"
                            + (f"; {gone} stills are not in this project" if gone else ""))


if __name__ == "__main__":
    jw.run(main)
