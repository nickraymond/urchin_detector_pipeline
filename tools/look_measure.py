"""Measures the look-alike guesses (app/annotate/look.py, D250) against Nick's answers of 2026-12-31. Read-only, runs on the
Mac, prints numbers only (no picture, no file name):

    uv run python tools/look_measure.py ~/NereusData/urchin_detector_pipeline/look_alike_groups

The folder holds vectors.npy (one row a mask) and rows.json ({still, mask, sam, class, state, removed_as, group_answer})."""

import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("OMP_NUM_THREADS", "4")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

from app.annotate import look  # noqa: E402

REMOVED = ("no", "cant", "merged")


def voter(e, pool: dict[int, str], names: list[str]) -> look.Voter:
    v, pool = look.Voter.__new__(look.Voter), {i: t for i, t in pool.items() if t in names or t in look.GUESSED}
    v.st, v.names, v.count, v.labels = SimpleNamespace(e=e), dict.fromkeys(names), Counter(pool.values()), [*names, *look.GUESSED]
    v.rows = np.array(list(pool), dtype=np.int64)
    v.code = np.array([v.labels.index(x) for x in pool.values()], dtype=np.int64)
    v.weight = np.array([1 / np.sqrt(v.count[x]) if v.count[x] else 0 for x in v.labels], np.float32)
    return v


def table(title: str, truth, guess) -> None:
    print(title)
    for c in sorted(set(truth)):
        mine = [g for t, g in zip(truth, guess) if t == c]
        print(f"  {c}: {len(mine)}, right {100 * mine.count(c) / len(mine):.0f} %, else {dict(Counter(g for g in mine if g != c).most_common(3))}")
    print(f"  all: {100 * np.mean([t == g for t, g in zip(truth, guess)]):.1f} %")


def main(folder: Path) -> None:
    rows, e, t0 = json.loads((folder / "rows.json").read_text()), np.load(folder / "vectors.npy").astype(np.float32), time.time()
    e -= e.mean(0)
    e /= np.linalg.norm(e, axis=1, keepdims=True) + 1e-9
    names = sorted({r["class"] for r in rows if r["class"]} | {r["sam"] for r in rows if r["sam"]})
    truth = {i: r["class"] if r["state"] == "approved" else r["removed_as"] for i, r in enumerate(rows)
             if r["state"] == "approved" and r["class"] or r["removed_as"] in REMOVED}
    print("known answers", dict(Counter(truth.values())), "states", dict(Counter(r["state"] for r in rows)))

    # 1. the masks he answered in groups today, guessed from everything known before
    asked = [i for i in truth if rows[i]["group_answer"]]
    v = voter(e, {i: t for i, t in truth.items() if not rows[i]["group_answer"]}, names)
    if asked:
        s = v.shares(asked, [rows[i]["sam"] for i in asked])
        table("1. today's group answers, one mask at a time", [truth[i] for i in asked], [v.labels[n] for n in s.argmax(1)])

    # 2. every approved mask, its own video left out: how often a move from Suggested would be wrong or right
    video = np.array([re.sub(r"_[^_]*$", "", Path(r["still"]).stem) for r in rows])
    done = [i for i, t in truth.items() if rows[i]["state"] == "approved"]
    s = np.zeros((len(done), len(v.labels)), np.float32)
    for vid in sorted(set(video[done])):
        mine = [k for k, i in enumerate(done) if video[i] == vid]
        s[mine] = voter(e, {i: t for i, t in truth.items() if video[i] != vid}, names).shares([done[k] for k in mine],
                                                                                              [rows[done[k]]["sam"] for k in mine])
    print(f"videos {len(set(video[done]))}")
    table("2. approved masks from the other videos", [truth[i] for i in done], [v.labels[n] for n in s.argmax(1)])
    p, top = s / (s.sum(1, keepdims=True) + 1e-9), [v.labels[n] for n in s.argmax(1)]
    for at in (.6, .7, .75, .8, .85, .9, .95):
        flag = [top[k] != rows[i]["sam"] and p[k].max() >= at and v.count[top[k]] >= look.KNOWN for k, i in enumerate(done)]
        wrong = [rows[i]["sam"] != truth[i] for i in done]
        print(f"  move at {at}: {sum(f and w for f, w in zip(flag, wrong))} of {sum(wrong)} wrong labels caught, "
              f"{sum(f and not w for f, w in zip(flag, wrong))} of {len(done) - sum(wrong)} right ones moved")

    # 3. how pure the groups are, and how many
    todo = [i for i in truth if rows[i]["group_answer"]] or done
    for tiny in (5, 8, 10):
        look.TINY = tiny
        gs = look.split(e[todo])
        pure = [Counter(truth[todo[i]] for i in g).most_common(1)[0][1] for g in gs]
        print(f"3. groups under {tiny} joined: {len(gs)} groups of {len(todo)} masks, {100 * sum(pure) / len(todo):.1f} % are their group's most common answer")
    left = [i for i, r in enumerate(rows) if r["state"] not in ("approved", "suggested", "removed")]
    if left:
        for tiny in (5, 8, 10):
            look.TINY = tiny
            t = time.time()
            print(f"   to check now: {len(left)} masks, {len(look.split(e[left]))} groups under {tiny} joined, {time.time() - t:.1f} s")
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main(Path(sys.argv[1]).expanduser())
