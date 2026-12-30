"""How well the checked stills of a dataset can be counted on video, on the real dives. Read only: writes nothing.

    cd <a checkout of the commit>; PYTHONPATH=. python check_around.py <project folder> <dataset number> <model id> <tools_dir> [part of a video's name ...]

Per dive: stills, stills that can be used (1 s or more), seconds followed before and after. Then, as a check without hand counts: the
animals the model finds on the still's own frame, carried to frames 0.5, 1, 1.5 and 2 s away; how often the model finds an animal
right there (IoU .3), and how far its middle is off in animal sizes. "one shift" is the old way."""
import sys, time
from collections import defaultdict
from pathlib import Path

import numpy as np

from app.count import track
from app.fit import convert
from app.optimize import around, look, predict, runs, worker
from app.studio import deploy
from app.train import models

WAYS = ("new",)
folder, number, mid, tools, *only = sys.argv[1:]
folder, number = Path(folder), int(number)
recipe = models.read_recipe(models.root(folder) / mid)
ids = tuple(recipe["train"]["class_ids"])
f = runs.int8_file(folder, mid)
model = predict.Int8(f, deploy.arch(folder, mid), Path(tools).expanduser() / "convert-venv" / "bin" / "python")
print("model", mid, "classes", ids, flush=True)
runs.MOST_STILLS = 10 ** 6            # every still, not the 48 or so a run takes
dives, near = defaultdict(list), defaultdict(list)
for part in ("train", "valid", "test"):
    try:
        films = around.filmed(folder, number, runs.stills(folder, number, ids, part)["samples"])
    except Exception as e:
        print(part, "not read:", e)
        continue
    for s in films:
        name = Path(s["video"]).stem
        if only and not any(o.lower() in s["video"].lower() for o in only) or part == "train" and not only:
            continue
        for how in WAYS:
            t = time.time()
            least, around.LEAST = around.LEAST, 0
            try:
                film = around.read(s, worker.picture(s), {720}, lambda: None)
            except Exception as e:
                print(name, s["file"], "not read:", e)
                continue
            finally:
                around.LEAST = least
            if not film:
                dives[part, name, how].append(None)
                print(how, part, name, s["file"], "not the video's own picture", flush=True)
                continue
            fps, still, (lo, hi), fd = film["fps"], film["still"], film["reach"], film["field"]
            sides = (still - lo) / fps, (hi - still) / fps
            dives[part, name, how].append(sides)
            print(how, part, name, s["file"], f"{len(s['boxes'])} animals, followed {sides[0]:.1f} s before, {sides[1]:.1f} s after, {time.time() - t:.0f} s", flush=True)
            frames = sorted(film["looks"])
            zero = min(frames, key=lambda i: abs(i - still))
            if abs(zero - still) > 2 or not lo <= zero <= hi or zero not in fd.kept:
                continue
            found = lambda i: look.golden.merge(look.one(model, film["looks"][i][720], film["size"], 768, 64, .2)[:, :5])
            got = found(zero)
            here = [n for n in range(len(s['boxes'])) if len(got) and track.overlaps(fd.carry(zero, n)[0], got)[0].max() >= .4]
            for i in frames:
                dt = round(abs(i - still) / fps * 2) / 2
                if not lo <= i <= hi or i not in fd.kept or dt not in (.5, 1, 1.5, 2) or abs(abs(i - still) / fps - dt) > .11:
                    continue
                got, one = found(i), track.shift(film["squares"][i], film["squares"][zero]).copy()
                one[:, 2] *= film["size"][1] / track.SQUARE
                for n in here:
                    b, (new, ok) = fd.carry(still, n)[0], fd.carry(i, n)
                    mid_ = (new[:2] + new[2:]) / 2
                    if not ok or not (0 < mid_[0] < film["size"][0] and 0 < mid_[1] < film["size"][1]):
                        continue
                    for way, x in ((how, new), ("one shift", track.moved(b, one)))[:2 if how else 1]:
                        iou = track.overlaps(np.asarray(x, float), got)[0] if len(got) else np.zeros(1)
                        d = got[int(iou.argmax())] if len(got) else None
                        size = np.sqrt((x[2] - x[0]) * (x[3] - x[1]))
                        off = np.hypot((d[0] + d[2] - x[0] - x[2]) / 2, (d[1] + d[3] - x[1] - x[3]) / 2) / size if iou.max() >= .1 else np.nan
                        near[way, dt].append((iou.max() >= .3, off))
model.close()
print("\npart / dive: usable of stills, median seconds before + after")
for (part, name, how), v in sorted(dives.items()):
    w = [x for x in v if x]
    print(f"{part:6} {name} {how}: {sum(sum(x) >= around.LEAST for x in w)} of {len(v)}, {np.median([x[0] for x in w]) if w else 0:.1f} + {np.median([x[1] for x in w]) if w else 0:.1f}")
for part, how in [(p, h) for p in ("train", "valid", "test") for h in WAYS]:
    v = [x for (p, _, h), xs in dives.items() if (p, h) == (part, how) for x in xs]
    if v:
        print(part, how, "together:", sum(bool(x) and sum(x) >= around.LEAST for x in v), "of", len(v))
print("\nway, seconds away: animals, found there again, median and 95th percentile of the distance in animal sizes")
for (way, dt), v in sorted(near.items()):
    print(f"{way:15} {dt}: {len(v)}, {np.mean([x[0] for x in v]):.0%}, {np.nanmedian([x[1] for x in v]) if any(not np.isnan(x[1]) for x in v) else float('nan'):.2f}, {np.nanpercentile([x[1] for x in v], 95) if any(not np.isnan(x[1]) for x in v) else float('nan'):.2f}")
