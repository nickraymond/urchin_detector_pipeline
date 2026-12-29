"""Prototype: score saved tracks (render.py --dump) against urchins marked by eye.

The marks (center x, center y, radius, by hand on 4 frames per clip, in 720p window pixels) were made by Claude looking at
the frames, not by Nick, and are not reviewed labels: use them for this comparison only. Three urchins that only
show at the edge (edge1, top1, edge2) were added after a tracker's box pointed them out. Between marked frames a mark
is carried by the measured camera motion from both sides and blended, so it is re-anchored by eye every 1 to 2.5 s.

    python eye_count.py <folder with det/ and out/>
"""
import json
import sys
from collections import Counter

import cv2
import numpy as np

from detect import frames, overlaps
from track import Camera

MARKS = {
 "steady": {
  24: dict(A=(40,180,50), B=(240,95,90), C=(485,170,85), D=(145,420,80), E=(385,405,100), F=(915,600,95), G=(1088,550,85),
           H=(945,275,45), I=(1057,315,75), J=(1245,415,55), K=(1262,170,35), L=(445,40,45), M=(1225,35,45), N=(850,400,40),
           O=(1200,355,30)),
  72: dict(B=(110,65,85), C=(350,130,90), D=(35,405,50), E=(235,395,105), F=(790,560,95), G=(975,510,90), H=(830,240,50),
           I=(945,280,75), J=(1170,385,80), K=(1150,130,38), M=(1180,30,45), N=(730,370,35), O=(1085,320,30),
           P=(1255,385,40), Q=(1235,580,45), R=(1265,620,45)),
  120: dict(C=(150,140,95), E=(65,385,85), F=(600,565,95), G=(800,505,90), H=(655,235,48), I=(772,268,78), J=(1000,365,78),
            K=(980,115,36), M=(1030,20,40), N=(540,365,30), O=(915,305,30), P=(1100,370,45), Q=(1060,565,50),
            R=(1165,600,105), S=(1240,520,30), T=(1145,250,38), V=(1225,270,60), W=(1250,705,30)),
  174: dict(F=(240,570,110), G=(450,495,95), H=(285,215,50), I=(412,245,85), J=(655,345,85), K=(640,70,36), N=(200,340,30),
            O=(570,275,28), P=(765,335,48), Q=(745,510,45), R=(820,555,110), S=(915,480,30), T=(820,205,38),
            V=(905,225,60), W=(940,675,50), X=(1075,285,35), Y=(1175,325,65), Z=(1262,450,35))},
 "most": {
  24: dict(F=(215,450,100), G=(405,380,95), H=(260,105,48), I=(390,135,80), J=(610,230,85), N=(205,225,25), O=(535,165,30),
           P=(720,220,50), Q=(685,400,40), R=(755,445,110), S=(860,370,30), T=(770,105,35), V=(865,125,60), W=(875,570,50),
           X=(1040,190,35), Y=(1135,230,70), Z=(1230,360,42), edge1=(1350,432,62)),
  66: dict(C=(190,65,90), E=(80,305,90), F=(595,480,95), G=(775,425,85), H=(645,155,48), I=(765,195,75), J=(975,295,78),
           K=(980,45,35), N=(540,290,30), O=(895,235,28), P=(1075,305,45), Q=(1035,485,45), R=(1120,525,110),
           S=(1215,465,30), T=(1135,180,38), V=(1225,210,55), W=(1235,670,50)),
  108: dict(A=(140,165,45), B=(300,90,90), C=(510,180,80), D=(180,395,75), E=(390,405,95), F=(860,600,95), G=(1045,565,90),
            H=(935,285,45), I=(1040,330,75), J=(1240,450,70), K=(1260,190,35), L=(490,45,40), N=(835,400,40),
            O=(1175,380,28), Q=(1270,650,25)),
  150: dict(A=(250,175,45), B=(430,90,90), C=(620,185,80), D=(295,390,75), E=(500,405,95), F=(965,615,95), G=(1150,585,90),
            H=(1040,305,45), I=(1150,355,78), L=(610,50,40), N=(930,420,40), top1=(830,15,38))},
 "pan": {
  24: dict(a=(60,40,60), b=(235,85,30), c=(330,120,70), d=(430,245,38), e=(70,290,35), f=(30,360,55), g=(85,495,50),
           h=(645,230,60), i=(570,310,70), j=(735,350,90), k=(965,350,45), l=(740,545,70), n=(1185,570,35), o=(1250,500,50),
           p=(1220,690,80), s=(1250,40,40), edge2=(-70,150,66)),
  78: dict(c=(35,125,60), d=(130,235,38), h=(340,215,60), i=(255,290,75), j=(425,330,90), k=(670,310,60), l=(430,520,70),
           n=(850,510,38), o=(885,415,95), p=(930,650,120), r=(1010,45,80), t=(1140,50,55), u=(1030,190,70),
           v=(1220,220,50), w=(1250,625,50)),
  132: dict(h=(135,300,60), i=(55,395,80), j=(215,420,90), k=(470,385,70), l=(225,610,72), n=(635,565,38), o=(680,465,90),
            p=(680,685,110), r=(795,115,80), s=(690,65,40), t=(925,110,65), u=(810,245,65), v=(990,270,45),
            w=(1050,650,70), x=(365,10,25), y=(1075,490,50)),
  204: dict(b=(70,145,35), c=(160,180,70), d=(255,300,40), h=(465,275,60), i=(375,350,80), j=(555,400,90), k=(810,395,70),
            l=(555,590,70), n=(985,600,38), o=(1040,515,95), p=(1000,700,80), r=(1170,125,85), s=(1050,60,45),
            t=(1260,110,40), u=(1185,285,75))}}


def carry(d, marks):
    """{frame: {name: box}} for every frame of the clip."""
    cam, to = Camera(), []                          # to[i]: frame 0 -> frame i
    cur = np.eye(3)
    for _, f in frames(d["video"], d["t0"], d["seconds"], d["window"], d["stride"], d["pre"]):
        cur = np.vstack([cam.step(f), [0, 0, 1]]) @ cur
        to.append(cur)
    keys, out = sorted(marks), {}
    for i in range(len(to)):
        k0, k1 = max([k for k in keys if k <= i], default=None), min([k for k in keys if k >= i], default=None)
        out[i] = {}
        for n in set(marks.get(k0, {})) | set(marks.get(k1, {})):
            pts = []
            for k in {k0, k1} - {None}:
                if n in marks[k]:
                    m = to[i] @ np.linalg.inv(to[k])
                    x, y, r = marks[k][n]
                    pts.append((1 / (abs(i - k) + .01), *(m @ [x, y, 1])[:2], r * np.hypot(m[0, 0], m[1, 0])))
            w, p = np.array(pts)[:, 0], np.array(pts)[:, 1:]
            x, y, r = (w[:, None] * p).sum(0) / w.sum()
            b = np.clip([x - r, y - r, x + r, y + r], 0, [1280, 720, 1280, 720])
            if b[2] - b[0] > 8 and b[3] - b[1] > 8:
                out[i][n] = b
    return out


def score(truth, tracks):
    seq = {}                                        # id -> [urchin name or None] per shown frame
    hit = {}
    for i, rows in tracks.items():
        names = list(truth[int(i)])
        B = np.array([truth[int(i)][n] for n in names]).reshape(-1, 4)
        for tid, *b, _ in rows:
            iou, ios = overlaps(np.array(b), B)
            j = int(np.argmax(iou)) if len(B) else -1
            n = names[j] if len(B) and iou[j] >= 0.25 else None
            seq.setdefault(tid, []).append(n)
            if n:
                hit.setdefault(n, Counter())[tid] += 1
    main, switched, false = {}, [], []
    for tid, s in seq.items():
        c = Counter(s)
        if c[None] > 0.6 * len(s):
            false.append(tid)
            continue
        good = [n for n, v in c.items() if n and v >= 12]        # on that urchin for two looks or more
        main[tid] = max((n for n in c if n), key=c.get)
        if len(good) > 1:
            switched.append((tid, good))
    owners = {}
    for tid, n in main.items():
        owners.setdefault(n, []).append(tid)
    return {"ids": len(seq), "false": sorted(false), "found": len(owners), "switched": switched,
            "extra": {n: sorted(v) for n, v in owners.items() if len(v) > 1}, "owners": owners}


if __name__ == "__main__":
    S = sys.argv[1]
    cv2.setNumThreads(2)
    for clip, marks in MARKS.items():
        d = json.load(open(f"{S}/det/{clip}.json"))
        truth = carry(d, marks)
        names = {n for m in marks.values() for n in m}
        print(f"\n{clip}: {len(names)} urchins marked by eye")
        for mode in ("plain", "camera"):
            r = score(truth, json.load(open(f"{S}/out/{clip}_{mode}.json"))["frames"])
            print(f"  {mode}: IDs {r['ids']}, urchins with an ID {r['found']}, IDs not on an urchin {len(r['false'])} {r['false']},"
                  f" switches {r['switched']}, second IDs {r['extra']}\n     no ID: {sorted(names - set(r['owners']))}")
