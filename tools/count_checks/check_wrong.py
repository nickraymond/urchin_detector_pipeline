"""What Optimize's "wrong" animals are, on the real dives. Read only: writes nothing, prints numbers only.

    cd <a checkout of the commit>; PYTHONPATH=. python check_wrong.py <project folder> <Optimize run number> <tools_dir> [valid | test]

Each detector's first setting for after recording is counted again around the checked stills. Every wrong ID gets the first reason
that fits:
  half on an animal      it lies on a labelled animal, but not well enough to count (IoU .1 to .25), or only for part of its time
  same spot, counted     where another ID already is, or was: the track broke and began again
  edge of the still      its middle is within one box of the still's edge, where an animal shows only in part on the still
  on the still itself    the model finds it on the still's own frame too, and it has no label: a miss of the labels, or of the model
  only later or earlier  nothing on the still's frame at that place: found only in other frames
"both" = another size of model finds the same thing in the same frame at its own score limit: more likely an animal."""
import sys, time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from app.count import track
from app.optimize import around, handoff, predict, runs, worker
from app.optimize import settings as st
from app.studio import deploy

folder, number, tools = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]).expanduser()
part = sys.argv[4] if len(sys.argv) > 4 else "valid"
run, done, _ = handoff._view(folder, number)
t = next(t for t in run["types"] if t["type"] == "detector")
limits, rows = done["detector"]["limits"], handoff._rows(run, done).values()
first = {m["id"]: next((r for r in rows if r["model"] == m["id"] and r["use"] == "after"), None) for m in t["models"]}
ms = [m for m in t["models"] if first[m["id"]]]
opened = {m["id"]: predict.Int8(runs.int8_file(folder, m["id"]), deploy.arch(folder, m["id"]), tools / "convert-venv" / "bin" / "python") for m in ms}
by = {s["key"]: s for s in t["settings"]}
for m in ms:
    r = first[m["id"]]
    print(m["code"], m["size"], "setting", r["key"], "score limit", limits[m["size"]], "tracker", handoff.tracker(folder, m["id"], limits[m["size"]]), flush=True)

seen, plain_follow, plain_judge = {}, around.follow, around.judge


def follow(tracker, when, size, boxes, motion, frames):
    seen["boxes"] = boxes
    return plain_follow(tracker, when, size, boxes, motion, frames)


def judge(shown, there, left, field, size, reach):
    calls.append(dict(shown=shown, there=there, left=left, field=field, size=size, reach=reach, boxes=seen["boxes"]))
    return plain_judge(shown, there, left, field, size, reach)


around.follow, around.judge = follow, judge
iou = lambda b, many: track.overlaps(np.asarray(b[:4], float), np.asarray(many, float).reshape(-1, np.asarray(many).shape[-1]))[0] if len(many) else np.zeros(1)
mid = lambda b: ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
side = lambda b: float(np.sqrt(max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))))
WHY = ("half on an animal", "same spot, counted", "edge of the still", "on the still itself", "only later or earlier")
why, both, per, span, small, looks_of, stills = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter), defaultdict(Counter), defaultdict(list), defaultdict(list), 0
labels, reached = defaultdict(list), []
for s in around.filmed(folder, t["version"], runs.stills(folder, t["version"], t["classes"], part)["samples"]):
    try:
        film = around.read(s, worker.picture(s), {by[first[m["id"]]["key"]]["res"] for m in ms}, lambda: None)
    except Exception as e:
        print(s["file"], "not read:", e)
        continue
    if not film:
        continue
    stills += 1
    reached.append(((film["still"] - film["reach"][0]) / film["fps"], (film["reach"][1] - film["still"]) / film["fps"]))
    begin, got = time.time(), {}
    for m in ms:
        calls, x = [], by[first[m["id"]]["key"]]
        around.count(opened[m["id"]], film, s, m["classes"], [x], {"after": {x["key"]: st.LOOKS_A_SECOND}},
                     handoff.tracker(folder, m["id"], limits[m["size"]]), run["moving"], lambda: None)
        got[m["id"]] = calls
    line = []
    for m in ms:
        size, limit = m["size"], limits[m["size"]]
        for c, call in zip(m["classes"], got[m["id"]]):
            f, (lo, hi), W = call["field"], call["reach"], call["size"]
            for name, secs in (("at the still", .11), ("0.5 s", .5), ("1 s", 1), ("2 s", 2)):          # does it grow with time?
                near = (max(lo, round(film["still"] - secs * film["fps"])), min(hi, round(film["still"] + secs * film["fps"])))
                span[size, name].update(dict(zip(("animals", "found", "wrong", "twice"), plain_judge(call["shown"], call["there"], call["left"], f, W, near))))
            keep = {}
            plain = around.score.score
            around.score.score = lambda truth, ids, leave: keep.update(truth=truth, ids=ids, leave=leave) or plain(truth, ids, leave)
            plain_judge(call["shown"], call["there"], call["left"], f, W, call["reach"])
            around.score.score = plain
            res, per_id = plain(keep["truth"], keep["ids"], keep["leave"]), defaultdict(dict)
            for i, rs in keep["ids"].items():
                for tid, *b in rs:
                    per_id[tid][i] = b
            labels[size] += [side(f.carry(film["still"], n)[0]) for n in call["there"]]
            place = {}                                                                                 # each ID's place and size on the still
            for tid, at in per_id.items():
                i = min(at, key=lambda i: abs(i - film["still"]))
                p = f.back(i, *mid(at[i])) if i in f.kept else (np.nan, np.nan)
                place[tid] = (p[0], p[1], side(at[i]), i)
            zero = min(call["boxes"], key=lambda i: abs(i - film["still"]))
            here = [d for d in call["boxes"][zero] if d[4] >= limit]
            line.append(f"{size} {res['found']}/{res['wrong']}/{res['twice']} of {len(call['there'])}")
            for tid in res["wrong_ids"]:
                at, (x, y, big, i0) = per_id[tid], place[tid]
                on = max(iou(b, [*keep["truth"][i].values()]).max() for i, b in at.items())
                again = any(o != tid and np.hypot(x - q[0], y - q[1]) < .5 * max(big, q[2]) for o, q in place.items())
                rim = min(x, y, W[0] - x, W[1] - y) < big
                still = False
                for d in here if zero in f.kept else ():
                    p = f.back(zero, *mid(d))
                    still = still or np.hypot(x - p[0], y - p[1]) < .5 * max(big, side(d))
                k = WHY[0] if on >= .1 else WHY[1] if again else WHY[2] if rim else WHY[3] if still else WHY[4]
                why[size][k] += 1
                two = any(iou(b, [d for d in o["boxes"].get(i, []) if d[4] >= limits[m2["size"]]]).max() >= .3
                          for m2 in ms if m2["id"] != m["id"] for o, c2 in zip(got[m2["id"]], m2["classes"]) if c2 == c for i, b in at.items())
                both[size][k] += two
                small[size].append(big)
                looks_of[size].append(len(at))
                per[size][Path(s["video"]).stem] += 1
    print(Path(s["video"]).stem, s["file"], "found/wrong/twice:", "; ".join(line), f"{time.time() - begin:.0f} s", flush=True)
for m in opened.values():
    m.close()
print("\nstills counted:", stills, "median seconds before and after:", np.median(reached, 0).round(1).tolist())
for m in ms:
    z = m["size"]
    print(f"\n{m['code']} {z}")
    for name in ("at the still", "0.5 s", "1 s", "2 s"):
        v = span[z, name]
        print(f"  judged within {name:13}: {v['found']} found, {v['wrong']} wrong, {v['twice']} twice, of {v['animals']}")
    for k in WHY:
        print(f"  {k:22}: {why[z][k]} wrong, both {both[z][k]}")
    if small[z]:
        print(f"  size of the wrong ones {np.median(small[z]):.0f} px, of the labelled animals {np.median(labels[z]):.0f} px (medians); looks a wrong ID is shown {np.median(looks_of[z]):.0f}")
        print("  wrong per dive:", dict(per[z]))
