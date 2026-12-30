"""How well the checked stills of a dataset can be counted on video, on the real dives. Read only: writes nothing.

    cd <a checkout of the commit>; PYTHONPATH=. python check_around.py <project folder> <dataset number> <model id> <tools_dir> [part of a video's name ...]

Per dive: stills, stills that can be used (1 s or more), seconds followed before and after. Then, as a check without hand counts: the
animals the model finds on the still's own frame, carried to frames 0.5, 1, 1.5 and 2 s away; how often the model finds an animal
right there (IoU .3), and how far its middle is off in animal sizes. "one shift" is the old way. With box_motion.py (from the project
files) next to this script, everything is done a second time with its dense flow, to choose between the two."""
import sys, time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from app.count import track
from app.fit import convert
from app.optimize import around, look, predict, runs, worker
from app.studio import deploy
from app.train import models

sys.path.append(str(Path(__file__).parent))
try:
    from box_motion import Dense
except ImportError:
    Dense = None
    print("box_motion.py is not next to this script: only one way is checked")


class DenseField:
    """Same use as around.Field: the still's own boxes are carried, back() goes through the flow joined up backwards."""
    STEP=3
    def __init__(s,grays,still,small): s.g,s.still,s.small=grays,still,small;s.box={};s.back_={};s.kept={}
    def follow(s,way,most,boxes,keep):
        h,w=s.g[0].shape;e=not len(boxes)
        if e: boxes=[np.array([x-w/32,y-w/32,x+w/32,y+w/32]) for x in(w/5,w/2,.8*w) for y in(h/5,h/2,.8*h)]
        b0=np.array(boxes);b=b0.copy();ok=np.ones(len(b),bool);W=D.WIDE;Hh=round(h*W/w)
        gx,gy=np.meshgrid(np.arange(W,dtype=np.float32),np.arange(Hh,dtype=np.float32));m=np.dstack([gx,gy])
        s.b0=b0
        if s.still in keep or True: s.kept[s.still]=(b,ok,m)
        last=i=s.still
        # stops at every kept look, never more than STEP apart
        while True:
            j=i+way
            while abs(j-i)<s.STEP and j not in keep: j+=way
            if abs(j-s.still)>most:j=s.still+way*most
            if j==i or not 0<=j<len(s.g):break
            go,bk=D.fields(s.g[i],s.g[j])
            b,o=D.move(s.g[i],s.g[j],b,(go,bk));ok=ok&o
            q=np.dstack([gx,gy])+bk;m=cv2.remap(m,q[...,0],q[...,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(-9999,-9999))
            seen=[k for x,k in zip(b,ok) if _inside((x[:2]+x[2:])/2,(w,h))]
            if sum(not k for k in seen)>MOST*len(seen):break
            i=last=j
            if j in keep:s.kept[j]=(b,ok,m)
        return last
    def carry(s,i,box):
        b,ok,_=s.kept[i];j=int(np.abs(s.b0/s.small-box).sum(1).argmin())
        return b[j]/s.small,bool(ok[j])
    def back(s,i,x,y):
        m=s.kept[i][2];h,w=m.shape[:2];k=w/s.g[0].shape[1]*s.small
        return m[min(h-1,max(0,int(y*k))),min(w-1,max(0,int(x*k)))]/k


D = Dense() if Dense else None
_inside, MOST = around._inside, around.MOST
WAYS = {"corners": around.Field, **({"dense": DenseField} if Dense else {})}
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
        for how, field in WAYS.items():
            around.Field = field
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
            k = np.array([film["size"][0] / s["width"], film["size"][1] / s["height"]] * 2)
            here = [np.array(b) * k for b in look.corners([b[1:5] for b in s["boxes"]])]
            got = found(zero)
            here = [b for b in here if len(got) and track.overlaps(fd.carry(zero, b)[0], got)[0].max() >= .4]
            for i in frames:
                dt = round(abs(i - still) / fps * 2) / 2
                if not lo <= i <= hi or i not in fd.kept or dt not in (.5, 1, 1.5, 2) or abs(abs(i - still) / fps - dt) > .11:
                    continue
                got, one = found(i), track.shift(film["squares"][i], film["squares"][zero]).copy()
                one[:, 2] *= film["size"][1] / track.SQUARE
                for b in here:
                    new, ok = fd.carry(i, b)
                    mid_ = (new[:2] + new[2:]) / 2
                    if not ok or not (0 < mid_[0] < film["size"][0] and 0 < mid_[1] < film["size"][1]):
                        continue
                    for way, x in ((how, new), ("one shift", track.moved(b, one)))[:2 if how == "corners" else 1]:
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
