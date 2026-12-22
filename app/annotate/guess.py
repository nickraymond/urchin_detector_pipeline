"""Look-alike cards for a moving camera (D206): the phone review's queue grouped by the answer Nick would probably give,
as on the urchin cards test page he tried from 2026-12-17 on ("Yes let's build it and test").

A project has them when it holds fingerprints: <project>/phone/fingerprints.npy (one row per mask, float32) and
fingerprints.json ([[still, mask id, id of SAM's class], ...], the same order; an id, because a class can be renamed). The app does not make them; they come with a
project moved in from the test page (DINOv2, one vector per mask crop). Without them the review groups by place (D193).

No training: for each mask left, the K answered masks with the closest fingerprints vote with the answer they got,
closer ones counting more. The winner is the guess, its share of the votes how sure it is. Every answer joins the pool
for the next card. Masks with the same guess go on cards, surest first; masks under SURE come one at a time, last; a
mask with no fingerprint comes after those, grouped as D193 does. Nothing is accepted without a person."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

K = 15             # answered neighbours that vote
SURE = 0.6         # a guess under this share of the votes is asked about alone
REMOVE = {"no": "not an animal", "cant": "can't tell", "merged": "several merged"}   # answers that remove the mask
_cache: dict[str, tuple] = {}


def load(folder: Path) -> tuple[dict[tuple[str, int], int], list[int], np.ndarray] | None:
    """({(still, mask): row}, the id of SAM's class per row, the vectors at length 1), or None without usable
    fingerprints: the review then groups by place, and no answer is lost."""
    npy, keys = Path(folder) / "phone" / "fingerprints.npy", Path(folder) / "phone" / "fingerprints.json"
    try:
        stamp = (npy.stat().st_mtime_ns, keys.stat().st_mtime_ns)
    except OSError:
        return None
    old = _cache.get(str(folder))
    if old and old[0] == stamp:
        return old[1]
    rows = json.loads(keys.read_text())
    e = np.load(npy).astype(np.float32)
    if len(rows) != len(e):
        print(f"[guess] {npy} has {len(e)} rows and {keys} {len(rows)}: copy both files again.", flush=True)
        return None
    e -= e.mean(0)
    e /= np.linalg.norm(e, axis=1, keepdims=True) + 1e-9
    got = ({(f, int(m)): n for n, (f, m, _) in enumerate(rows)}, [int(c) for _, _, c in rows], e)
    _cache[str(folder)] = (stamp, got)
    return got


def answers(lines: list[dict], at: dict, sam: list[int], names: dict[int, str]) -> dict[int, str]:
    """{row: the answer it got}: a class name, or a key of REMOVE. `lines`: phone/answers.jsonl, oldest first;
    `names`: the project's classes now, by id. An answer whose class was taken off the list has no vote (QC, PR 344: a
    card must never ask about one class and hold masks guessed as another)."""
    out: dict[int, str] = {}
    for a in lines:
        n = at.get((a.get("file"), a.get("mask")))
        if n is None:
            continue
        what = a.get("answer")
        if a.get("undo"):
            out.pop(n, None)
        elif what in REMOVE:
            out[n] = what
        else:                      # yes, partial, other: the class picked, else SAM's
            name = names.get(a["class_id"] if a.get("class_id") is not None else sam[n])
            if name is None:
                out.pop(n, None)
            else:
                out[n] = name
    return out


def cards(folder: Path, q: list[dict], out: set[tuple[str, int]], lines: list[dict], class_list: list[dict],
          size: int) -> list[dict] | None:
    """The queue as cards {"kind": "guess" or "one", "masks", "inside", "guess", "sure"}, or None when this project has
    no fingerprints, no answer yet, or classes that share a SAM group (a guess could not name the urchin type)."""
    got = load(folder)
    if got is None or any(c.get("sam_group") for c in class_list):
        return None
    at, sam, e = got
    names = {c["id"]: c["name"] for c in class_list}
    done = answers(lines, at, sam, names)
    # a mask of a class since taken off the list cannot be given another class (state.set_class), so it is not guessed
    left = [x for x in q if (x["file"], x["mask"]) in at and x["unit"] in names.values()]
    if not done or not left:
        return None
    rows = list(done)
    labels = sorted(set(done.values()))
    code = np.array([labels.index(done[n]) for n in rows])
    s = e[[at[(x["file"], x["mask"])] for x in left]] @ e[rows].T
    k = min(K, len(rows))
    top = np.argpartition(-s, k - 1, axis=1)[:, :k]
    w = np.take_along_axis(s, top, 1).clip(0)
    votes = np.stack([(w * (code[top] == n)).sum(1) for n in range(len(labels))], 1)
    votes /= votes.sum(1, keepdims=True) + 1e-9
    guess, sure = votes.argmax(1), votes.max(1)

    def card(kind: str, ns: list[int]) -> dict:
        return {"kind": kind, "masks": [left[n] for n in ns], "inside": False, "guess": labels[guess[ns[0]]],
                "sure": float(np.mean(sure[ns]))}
    first = [n for n, x in enumerate(left) if (x["file"], x["mask"]) in out]
    skip = set(first)
    order = [int(n) for n in np.argsort(-sure, kind="stable") if int(n) not in skip]
    made = [card("one", [n]) for n in first]           # the squares taken out first, while the card is fresh
    for lab in sorted(range(len(labels)), key=lambda j: -sum(guess[n] == j for n in order)):
        mine = [n for n in order if guess[n] == lab and sure[n] >= SURE]
        made += [card("guess" if len(mine[c:c + size]) > 1 else "one", mine[c:c + size])
                 for c in range(0, len(mine), size)]
    return made + [card("one", [n]) for n in order if sure[n] < SURE]
