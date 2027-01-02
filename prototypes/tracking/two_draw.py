"""Prototype: the tracker over the looks of two_models.py, drawn as filled masks with IDs.

    python two_draw.py one LOOKS.json OUT.mp4 [--dump tracks.json]                     1920x1080, masks and IDs only
    python two_draw.py one LOOKS.json OUT.mp4 --plain                                  urchin masks only: no IDs, no other classes
    --cut 0.3: the same cut-off for both models, in place of each model's own START and KEEP
    python two_draw.py pair TOP.json BOTTOM.json OUT.mp4 --labels "..." "..."          both models, one above the other
    python two_draw.py grid A.json B.json C.json D.json OUT.mp4 --labels A B C D        2 by 2, each 1280x720, thicker lines and bigger IDs
    --by-class: one color a class, with a legend that counts each class's IDs; --only urchin: that class alone

track.py is used as it is: one Tracker per class, all fed the same camera motion, with START and KEEP from two_models.CUTS.
"""
import argparse
import json
import subprocess
import time

import cv2
import numpy as np

import track
from render import FONT, color
from two_models import CUTS

W, H, S = 1920, 1080, 1.5            # drawn size; the tracker and the looks are in 1280x720
CLASS_COLOR = {"urchin": (0, 215, 255), "sea star": (170, 70, 255), "anemone": (90, 255, 110), "fish": (255, 110, 40)}     # BGR


class Given:
    """Stands in for Tracker.camera: this frame's motion, measured once for all classes."""
    lost = 0

    def step(self, bgr):
        return self.now


class Side:
    """One model's looks: a tracker per class and the masks that go with its tracks."""

    def __init__(self, path, cut=None, by_class=False, only=None):
        self.d, self.by_class = json.load(open(path)), by_class
        self.d["classes"] = {n: self.d["classes"][n] for n in CLASS_COLOR if n in self.d["classes"] and n in (only or n)}
        self.cuts = {n: (cut, cut) for n in self.d["classes"]} if cut else CUTS[self.d["model"].removesuffix("-lean")]
        self.tr, self.now, self.soft, self.out = {}, {}, {}, {}
        for n in self.d["classes"]:
            self.tr[n] = track.Tracker("camera")
            self.tr[n].camera = Given()

    def step(self, i, small, m):
        half, size = m.copy(), (W // 2, H // 2)
        half[:, 2] *= S / 2
        shown, alive = [], set()
        for n, t in self.tr.items():
            track.START, track.KEEP = self.cuts[n]
            t.camera.now, q = m, self.d["classes"][n]
            b = q["boxes"].get(str(i))
            got = t.step(i, small, b)
            alive |= {(n, id(k)) for k in t.tracks}
            self.now = {k: [p @ m[:, :2].T + m[:, 2] for p in v] if k[0] == n else v for k, v in self.now.items()}
            b = np.array(b or [], float).reshape(-1, 5)
            for k in t.tracks:
                if k.seen == i and len(b):                      # the detection it used: same score, nearest center
                    same = np.flatnonzero(b[:, 4] == k.score)
                    at = same[np.argmin(np.hypot(*((b[same, :2] + b[same, 2:4]) / 2 - k.c).T))]
                    new = [np.array(p).reshape(-1, 2) for p in q["masks"][str(i)][at]]
                    self.now[n, id(k)] = new or self.now.get((n, id(k)), [])
            shown += [(n, k) for k in got]
        self.now = {k: v for k, v in self.now.items() if k in alive}
        self.soft = {k: cv2.warpAffine(v, half, size) for k, v in self.soft.items() if k in alive}
        self.out[i] = [[n, k.id, *k.box.round(1).tolist(), k.missed] for n, k in shown]
        self.shown = shown

    def draw(self, f, plain=False, big=1):
        """Masks and IDs onto a 1920x1080 frame, in place. A mask fades from its old shape to the new one in a few frames."""
        size = (H // 2, W // 2)
        paint, cover, at = np.zeros((*size, 3), np.float32), np.zeros(size, np.float32), []
        for n, k in self.shown:
            if plain and n != "urchin":
                continue
            key, c = (n, id(k)), CLASS_COLOR[n] if self.by_class else color(k.id + 7 * list(self.tr).index(n))
            hard = np.zeros(size, np.float32)
            cv2.fillPoly(hard, [np.round(p * S / 2 * 16).astype(np.int32) for p in self.now.get(key, [])], 1.0, cv2.LINE_AA, 4)
            old = self.soft.get(key)
            v = self.soft[key] = hard if old is None else old + .25 * (hard - old)
            paint += v[..., None] * c
            cover += v
            edge = [e * 2 for e in cv2.findContours((v > .5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]]
            if edge:
                x, y, w, _ = cv2.boundingRect(np.concatenate(edge))
                at.append((str(k.id) if n == "urchin" else f"{n} {k.id}", c, x + w // 2, y, edge))
        a = cv2.resize(np.minimum(cover, 1) * .5, (W, H))[..., None]
        flat = cv2.resize(paint / np.maximum(cover, 1e-3)[..., None], (W, H))
        f[:] = np.clip(f * (1 - a) + flat * a, 0, 255).astype(np.uint8)
        for _, c, *_, edge in at:
            cv2.polylines(f, edge, True, c, 2 * big, cv2.LINE_AA)
        for s, c, x, y, _ in [] if plain else at:
            (w, h), _ = cv2.getTextSize(s, FONT, .62 * (1 + big) / 2, big)
            x, y = int(np.clip(x - w // 2 - 4, 0, W - w - 8)), max(y - 2, h + 9)
            cv2.rectangle(f, (x, y - h - 9), (x + w + 8, y), c, -1)
            dark = .11 * c[0] + .59 * c[1] + .3 * c[2] < 130
            cv2.putText(f, s, (x + 4, y - 5), FONT, .62 * (1 + big) / 2, (255,) * 3 if dark else (0,) * 3, big, cv2.LINE_AA)
        return f

    def count(self, n="urchin"):
        return self.tr[n].count


def encoder(path, w, h, fps, crf=18):
    return subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps),
                             "-i", "-", "-an", "-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-threads", "4", "-pix_fmt", "yuv420p",
                             "-movflags", "+faststart", path], stdin=subprocess.PIPE)


def bar(f, left, right):
    cv2.rectangle(f, (0, 0), (f.shape[1], 64), (20, 20, 20), -1)
    cv2.putText(f, left, (24, 44), FONT, 1.1, (255,) * 3, 2, cv2.LINE_AA)
    w = cv2.getTextSize(right, FONT, 1.1, 2)[0][0]
    cv2.putText(f, right, (f.shape[1] - w - 24, 44), FONT, 1.1, (255,) * 3, 2, cv2.LINE_AA)


def legend(f, left, side):
    """The bar with a swatch, the name and the IDs so far of each class, from the right."""
    bar(f, left, "")
    x = f.shape[1] - 24
    for n in reversed(side.tr):
        s = f"{n} {side.count(n)}"
        x -= cv2.getTextSize(s, FONT, .95, 2)[0][0]
        cv2.putText(f, s, (x, 43), FONT, .95, (255,) * 3, 2, cv2.LINE_AA)
        cv2.rectangle(f, (x - 36, 20), (x - 10, 46), CLASS_COLOR[n], -1)
        x -= 66
    w = cv2.getTextSize("IDs so far", FONT, .8, 1)[0][0]
    cv2.putText(f, "IDs so far", (x - w, 42), FONT, .8, (190,) * 3, 1, cv2.LINE_AA)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("kind", choices=["one", "pair", "grid"]); a.add_argument("files", nargs="+")
    a.add_argument("--labels", nargs="+", default=("", "")); a.add_argument("--dump"); a.add_argument("--plain", action="store_true")
    a.add_argument("--cut", type=float, help="one cut-off for every class and model, to start and to keep an ID"); a.add_argument("--crf", type=int, default=18)
    a.add_argument("--until", type=int, help="stop after this many frames"); a.add_argument("--by-class", action="store_true"); a.add_argument("--only", nargs="+")
    a = a.parse_args()
    *inp, out = a.files
    sides = [Side(p, a.cut, a.by_class, a.only) for p in inp]
    d, cam, ms = sides[0].d, track.Camera(), []
    cap = cv2.VideoCapture(d["video"])
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.set(cv2.CAP_PROP_POS_FRAMES, round(d["t0"] * fps))
    size = {"one": (W, H), "pair": (1440, 2 * 860), "grid": (2560, 2 * 784)}[a.kind]
    enc = encoder(out, *size, fps, a.crf)
    for i in range(a.until or d["frames"]):
        ok, big = cap.read()
        if not ok:
            break
        f, small = cv2.resize(big, (W, H), interpolation=cv2.INTER_AREA), cv2.resize(big, (1280, 720), interpolation=cv2.INTER_AREA)
        t = time.perf_counter()
        m = cam.step(small)
        ms.append((time.perf_counter() - t) * 1e3)
        pics = []
        for s, lab in zip(sides, a.labels):
            s.step(i, small, m)
            g = s.draw(f.copy(), a.plain, 2 if a.kind == "grid" else 1)
            if a.kind == "pair":
                g = cv2.copyMakeBorder(cv2.resize(g, (1440, 810), interpolation=cv2.INTER_AREA), 50, 0, 0, 0, cv2.BORDER_CONSTANT)
                bar50 = np.zeros((64, 1440, 3), np.uint8)
                legend(bar50, lab, s) if a.by_class else bar(bar50, lab, f"urchin IDs so far: {s.count()}")
                g[:50] = cv2.resize(bar50, (1440, 50), interpolation=cv2.INTER_AREA)
            elif a.kind == "grid":
                top = np.zeros((64, 1280, 3), np.uint8)
                legend(top, lab, s) if a.by_class else bar(top, lab, f"urchin IDs so far: {s.count()}")
                g = np.vstack([top, cv2.resize(g, (1280, 720), interpolation=cv2.INTER_AREA)])
            pics.append(g)
        if a.kind == "grid":
            pics = [np.hstack(pics[:2]), np.hstack(pics[2:])]
        enc.stdin.write(np.vstack(pics).tobytes())
    enc.stdin.close()
    if enc.wait():
        raise SystemExit(f"ffmpeg failed on {out}")
    rep = {}
    for p, s in zip(inp, sides):
        on = {}
        for rows in s.out.values():
            for n, k, *_ in rows:
                on.setdefault(n, {}).setdefault(k, 0)
                on[n][k] += 1
        rep[s.d["model"]] = {"ids": {n: t.count for n, t in s.tr.items()},
                             "mean_s": {n: round(float(np.mean(list(v.values()))) / fps, 2) for n, v in on.items()},
                             "median_s": {n: round(float(np.median(list(v.values()))) / fps, 2) for n, v in on.items()},
                             "under_1s": {n: sum(x < fps for x in v.values()) for n, v in on.items()},
                             "match_ms_a_look": {n: round(float(np.mean(t.ms["match"])), 2) for n, t in s.tr.items()}}
    rep["motion_ms_a_frame"], rep["motion_lost"], rep["frames"] = round(float(np.mean(ms)), 2), cam.lost, len(ms)
    print(json.dumps(rep, indent=1))
    if a.dump:
        json.dump({"report": rep, "tracks": {s.d["model"]: s.out for s in sides}}, open(a.dump, "w"))
