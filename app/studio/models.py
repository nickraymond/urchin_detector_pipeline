"""S12 bite 1: the Models list in plain words (D135, D134). One row per model, newest first, from listing.rows:
a name a person can say ("Boxes 2"), the type in words, the training set, a status and the devices it is built for.
Only Boxes (YOLOX detector) and Outlines (YOLOX + prototype masks) can be deployed in this MVP (SPEC Q37)."""

from __future__ import annotations

from app.evaluate import listing

TYPES = {"detector": "Boxes", "instance": "Outlines", "segmenter": "Areas"}
DEPLOYABLE = {("detector", "yolox"), ("instance", "yoloxproto")}     # D134: the two families proven on all 3 boards
DEVICES = {"pi": "Raspberry Pi Zero 2W", "n6": "OpenMV N6", "ae3": "OpenMV AE3"}   # SPEC Q39: plain names
SHORT = {"pi": "Pi Zero 2W", "n6": "N6", "ae3": "AE3"}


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


def rows(folder, data_dir=None) -> list[dict]:
    """Newest first (listing.rows' order); names count each type from the oldest model up, so they never change."""
    raw = listing.rows(folder, data_dir)
    counts: dict[str, int] = {}
    names: dict[str, str] = {}
    for r in reversed(raw):
        kind = TYPES.get(r.get("kind", ""), "Model")
        counts[kind] = counts.get(kind, 0) + 1
        names[r["id"]] = f"{kind} {counts[kind]}"
    out = []
    for r in raw:
        label, css = status(r)
        built = []
        for f in r.get("fits") or []:
            if f["converts"] and SHORT.get(f["camera"]) and SHORT[f["camera"]] not in built:
                built.append(SHORT[f["camera"]])
        out.append({
            "id": r["id"], "name": names[r["id"]], "type": TYPES.get(r.get("kind", ""), r.get("kind") or "—"),
            "set": ("Outside data" if r.get("data") == "outside" else
                    f"Version {r['version']}" if r.get("version") is not None else "—"),
            "date": (r.get("date") or "")[:10], "status": label, "css": css, "built": built,
            "deployable": label == "Trained" and (r.get("kind"), family(r)) in DEPLOYABLE})
    return out
