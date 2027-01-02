"""S12 bite 1: the Models list in plain words (D135, D134). One row per model, newest first, from listing.rows:
a name a person can say ("Detection 2"), the type in words, the training set, a status and the devices it is built for.
Only object detection (YOLOX) and instance segmentation (YOLOX + prototype masks) can be deployed in this MVP (SPEC Q37)."""

from __future__ import annotations

import json
from pathlib import Path

from app.datasets import breakdown
from app.datasets.splits import SPLITS
from app.evaluate import listing
from app.studio import ids
from app.train import models

# Nick, 2026-12-08 (UI review 1): the industry's names for the types; a model's own name is short ("Detection 2")
TYPES = {"detector": "Object detection", "instance": "Instance segmentation", "segmenter": "Semantic segmentation"}
NAMES = {"detector": "Detection", "instance": "Segmentation", "segmenter": "Areas"}
DEPLOYABLE = {("detector", "yolox"), ("instance", "yoloxproto")}     # D134: the two families proven on all 3 boards
COMPUTER = ("rfdetr-det-", "rfdetr-seg-")             # D255, D259, model types: runs on a computer only; scored like the others, never on Deploy
DEVICES = {"pi": "Raspberry Pi Zero 2W", "n6": "OpenMV N6", "ae3": "OpenMV AE3"}   # SPEC Q39: plain names
SHORT = {"pi": "Pi Zero 2W", "n6": "N6", "ae3": "AE3"}


# Nick, 2026-12-09: the Models and Deploy tables show the architecture ("YOLOX") and its size ("Nano", "Tiny")
ARCH_NAMES = {"yolox": "YOLOX", "yoloxproto": "YOLOX", "rfdetr": "RF-DETR", "rfdetrplus": "RF-DETR",
              "rtmdetins": "RTMDet-Ins", "tvseg": "DeepLabV3", "plainseg": "Plain segmenter"}
SIZE_NAMES = {"s": "Small", "m": "Medium", "xlarge": "XL", "2xlarge": "2XL"}       # as Train's Size line says them (D211)


def size_name(size: str) -> str:
    """"det-nano" and "seg-nano" are RF-DETR's (app/modeldefs/rfdetr.py TRAINED)."""
    size = size.removeprefix("det-").removeprefix("seg-")
    return SIZE_NAMES.get(size, size.capitalize())


def family(r: dict) -> str:
    t = str(r.get("type") or "")
    return "yoloxproto" if t.startswith("yoloxproto") else "yolox" if t.startswith("yolox") else t


def status(r: dict) -> tuple[str, str]:
    """(label, css) for a row: Trained, Training n %, or Failed with the reason."""
    if r.get("error"):
        return "Failed", ""
    if r.get("status") == "training":
        epochs, done = r.get("epochs") or 0, r.get("done") or 0
        return (f"Training {round(100 * done / epochs)} %" if epochs else "Training"), "runn"
    return "Trained", "done"


KIND_ORDER = ("detector", "instance")         # UI review 2: the two types each get their own block, in this order
SECTION = {"detector": "Object detection", "instance": "Instance segmentation"}


def _value(fig: dict | None) -> tuple[float | None, list | None]:
    return ((fig or {}).get("value"), (fig or {}).get("interval"))


def scores(folder, r: dict) -> dict:
    """UI review 2 (Nick, 2026-12-08: "show metrics so users trust the models are improving"): the headline scores of
    the model's newest eval on its own test set whose weights are today's best.pt (listing's "own", not stale).
    mAP50, precision and recall are the mean over the run's classes (one class: its own interval too); an instance
    model adds its mask mAP50. {} when the model has no such eval yet."""
    own = [e for e in r.get("evals") or [] if e.get("own") and not e.get("stale")]
    if not own:
        return {}
    mdir = models.root(folder) / r["id"]
    try:
        m = json.loads((mdir / "eval" / own[0]["key"] / "metrics.json").read_text())
    except (OSError, ValueError):
        return {}
    classes = m.get("classes") or {}
    masks = ((m.get("masks") or {}).get("classes")) or {}
    out: dict = {"key": own[0]["key"], "frames": m.get("frames")}
    for name, fig, src in (("map50", "ap50", classes), ("precision", "precision", classes),
                           ("recall", "recall", classes), ("mask_map50", "mask_ap50", masks)):
        vals = [_value(c.get(fig)) for c in src.values() if (c.get(fig) or {}).get("value") is not None]
        if not vals:
            continue
        out[name] = sum(v for v, _ in vals) / len(vals)
        if len(vals) == 1 and vals[0][1]:
            out[name + "_ci"] = vals[0][1]
    return out


def start(folder, mid: str) -> str:
    """Where the run started (UI review 2: lineage): the pre-training source's name ("Urchinbot"), "scratch", or "—"."""
    try:
        t = models.read_recipe(models.root(folder) / mid).get("train") or {}
    except models.ModelError:
        return "—"
    s = t.get("start") or {}
    if s.get("kind") != "pretrained":
        return "scratch" if s.get("kind") == "scratch" else "—"
    src = (s.get("sources") or [{}])[0].get("key") or s.get("project") or "pre-trained"
    return str(src).replace("_", " ").capitalize()


def datasets(folder, rows_: list[dict]) -> list[dict]:
    """D257, D261: what each dataset the listed models learned from holds, newest first: {"name", "splits", "count": "masks" or
    "objects", "classes": the ones a model learned}. The breakdown a run kept, else (models from before D256) counted from
    the frozen version; a dataset that can't be read, and outside data, are left out."""
    used: dict[int, list[dict]] = {}
    for r in rows_:
        if r.get("version") is not None and not r.get("outside"):
            used.setdefault(r["version"], []).append(r)
    out = []
    for version in sorted(used, reverse=True):
        mine = used[version]
        b = next((r["breakdown"] for r in mine if r["breakdown"]), None)
        try:
            b = b or breakdown.of(folder, version)
            classes = [c for c in b["classes"] if any(c["name"] in r["classes"] for r in mine)]
            masks = any(c[s]["masks"] for c in classes for s in SPLITS)
            out.append({"name": mine[0]["dataset_name"] or mine[0]["dataset"], "splits": b["splits"],
                        "stills": sum(b["splits"][s]["stills"] for s in SPLITS), "count": "masks" if masks else "objects", "classes": classes})
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return out


def _kept(folder, mid: str) -> dict | None:
    """The dataset's breakdown in the model's recipe (D256)."""
    try:
        return models.read_recipe(models.root(folder) / mid)["train"]["dataset"].get("breakdown")
    except (models.ModelError, OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def names(folder) -> dict[str, str]:
    """model id -> its ID ("d-005"), from app/studio/ids.py: given once, oldest first, never changed (Nick,
    2026-12-08: tables track by the ID; a person may add a name of their own)."""
    return {mid: v["id"] for mid, v in ids.ensure(folder).items()}


def rows(folder, data_dir=None, show_archived: bool = False) -> list[dict]:
    """Newest first (listing.rows' order); names from names(), so they never change."""
    raw = listing.rows(folder, data_dir, show_archived)
    reg = ids.ensure(folder)          # over every model, archived too: archiving one never renumbers another
    out = []
    for r in raw:
        label, css = status(r)
        built = []
        for f in r.get("fits") or []:
            if f["converts"] and not f.get("again") and SHORT.get(f["camera"]) and SHORT[f["camera"]] not in built:
                built.append(SHORT[f["camera"]])
        out.append({
            "id": r["id"], "code": (reg.get(r["id"]) or {}).get("id", r["id"]),
            "label": (reg.get(r["id"]) or {}).get("name", ""),
            "name": (reg.get(r["id"]) or {}).get("name") or (reg.get(r["id"]) or {}).get("id", r["id"]),
            "dataset": ("Outside data" if r.get("data") == "outside" else ids.dataset_code(r.get("version")) or "—"),
            "dataset_name": ids.dataset_name(folder, r.get("version")) if r.get("data") != "outside" else "",
            "type": TYPES.get(r.get("kind", ""), r.get("kind") or "—"),
            "arch": ARCH_NAMES.get(family(r).split("-")[0], family(r).split("-")[0].upper() or "—"),
            "arch_size": size_name(str(r.get("size") or "")) or "—", "model_type": r.get("type") or "",
            "version": r.get("version"), "outside": r.get("data") == "outside", "classes": r.get("classes") or [],
            "breakdown": _kept(folder, r["id"]),
            "set": ("Outside data" if r.get("data") == "outside" else
                    f"Version {r['version']}" if r.get("version") is not None else "—"),
            "date": (r.get("date") or "")[:10], "status": label, "css": css, "built": built,
            "deployable": label == "Trained" and (r.get("kind"), family(r)) in DEPLOYABLE,
            "computer": str(r.get("type") or "").startswith(COMPUTER),
            "kind": r.get("kind", ""), "scores": scores(folder, r) if label == "Trained" else {},
            "archived": bool(r.get("archived")), "evals": r.get("evals") or [], "start": start(folder, r["id"]), "has_best": r.get("status") != "training" and not r.get("error")})
    return out


def progress(row: dict, job: dict | None, minutes) -> dict:
    """UI review 1 (Nick, 2026-12-08): a training model's row on the Models list: status (Queued, Training n %,
    Paused n %), its time left in the page's form ("~12 min"), and its job for Pause / Resume / Cancel."""
    if not job or job["state"] == "done":
        return {"job": None, "left": ""}
    pct = round(job.get("percent") or 0)
    state = job["state"]
    if state in ("cancelled", "error", "failed"):        # review copy: a cancelled run showed "Trained" with Deploy
        return {"job": None, "left": "", "status": "Stopped" if state == "cancelled" else "Failed", "css": "",
                "deployable": False}
    if state in ("running", "pausing"):
        label, css = f"Training {pct} %", "runn"
        left = f"~{minutes(job['eta_s'])}" if job.get("eta_s") else "estimating"
    elif state in ("paused", "interrupted"):
        label, css, left = f"Paused {pct} %", "", "paused"
    else:
        label, css, left = "Queued", "", "waiting"
    return {"job": job, "status": label, "css": css, "left": left, "deployable": False}


def headline(r: dict) -> float | None:
    """The one score a type is ranked by: mask mAP50 for instance segmentation, else mAP50 (boxes). None for a segmenter
    whose test set has no outlines (D228): its box score is never ranked among mask scores."""
    return (r.get("scores") or {}).get("mask_map50" if r.get("kind") == "instance" else "map50")


def sections(rows: list[dict], sort: str = "date", stopped: bool = False) -> list[dict]:
    """UI review 2 (Nick, 2026-12-08: "model types should be visually separated for easier screening and sorting"):
    one block per type, Object detection then Instance segmentation (then any other kind). Each row gets `delta`, its
    headline score against the best of the same type's older models, and the block its best model. Stopped and
    failed rows are counted and hidden unless `stopped`. sort="score" puts the best first, unscored last; "speed" the fastest (row "ms") first; else newest first."""
    kinds = list(KIND_ORDER) + [k for k in dict.fromkeys(r.get("kind", "") for r in rows) if k not in KIND_ORDER]
    out = []
    for kind in kinds:
        rs = [r for r in rows if r.get("kind", "") == kind]
        if not rs and kind not in KIND_ORDER:
            continue
        best_before = None
        for r in reversed(rs):                       # oldest first
            h = headline(r)
            r["delta"] = None if h is None or best_before is None else h - best_before
            if h is not None:
                best_before = h if best_before is None else max(best_before, h)
        scored = [r for r in rs if headline(r) is not None]
        best = max(scored, key=headline) if scored else None
        for r in rs:
            r["best"] = best is not None and r["id"] == best["id"]
        gone = [r for r in rs if r["status"] in ("Stopped", "Failed")]
        shown = rs if stopped else [r for r in rs if r not in gone]
        if sort == "score":
            shown = sorted(shown, key=lambda r: (headline(r) is None, -(headline(r) or 0), ids.sort_key(r.get("code"))))
        elif sort == "speed":                        # Deploy: fastest on the device first, untimed last
            shown = sorted(shown, key=lambda r: (r.get("ms") is None, r.get("ms") or 0, ids.sort_key(r.get("code"))))
        out.append({"kind": kind, "title": SECTION.get(kind, TYPES.get(kind, kind or "Other")), "rows": shown,
                    "hidden": 0 if stopped else len(gone), "best": best, "count": len(rs)})
    return out
