"""A setting's count on a clip whose animals a person counted (D223): how many of them got an ID, how many IDs are on
something else, and how many animals were counted twice. The rules are the prototype's eye count
(prototypes/tracking/eye_count.py at dd4d105)."""

from __future__ import annotations

from collections import Counter

import numpy as np

from app.count.track import overlaps

ON, OFF = 0.25, 0.6            # an ID is on an animal from this IoU; on something else when it is off for more of its frames


def score(truth: dict[int, dict[str, list]], ids: dict[int, list[list]], leave: dict[int, dict[str, list]] | None = None) -> dict:
    """truth: {frame: {animal: box}}; ids: {frame: [[ID, x0, y0, x1, y1], ...]} as shown by the tracker; leave: like
    truth, the things nobody could name ("Can't tell"), an ID on one counts neither way. All in one picture's pixels.

    {"animals", "found": the animals with an ID, "wrong": the IDs on something else, "twice": the IDs an animal got after
    its first, "missed": the animals without one}."""
    seen: dict[int, Counter] = {}
    for i, rows in ids.items():
        here, other = truth.get(i, {}), (leave or {}).get(i, {})
        names = [("animal", n) for n in here] + [("leave", n) for n in other]
        boxes = np.array([*here.values(), *other.values()], float).reshape(-1, 4)
        for tid, *b in rows:
            at = None
            if names:
                iou = overlaps(np.array(b[:4], float), boxes)[0]
                j = int(np.argmax(iou))
                at = names[j] if iou[j] >= ON else None
            seen.setdefault(tid, Counter())[at] += 1
    owners, wrong = {}, []
    for tid, c in seen.items():
        if c[None] > OFF * c.total():
            wrong.append(tid)
            continue
        kind, name = max((n for n in c if n), key=c.get)
        if kind == "animal":
            owners.setdefault(name, []).append(tid)
    everyone = {n for here in truth.values() for n in here}
    return {"animals": len(everyone), "found": len(owners), "wrong": len(wrong),
            "twice": sum(len(v) - 1 for v in owners.values()), "missed": sorted(everyone - set(owners), key=str),
            "wrong_ids": sorted(wrong)}


def total(clips: list[dict]) -> dict:
    """The clips' scores together."""
    return {k: sum(c[k] for c in clips) for k in ("animals", "found", "wrong", "twice")}
