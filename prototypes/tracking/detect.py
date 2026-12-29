"""Prototype: run the int8 nano detector on a 720p window of a clip, one look every N frames, and save the boxes.

Reads the video, writes one JSON file. Decode is the trainer's rule (app/train/yolox.py decode) in numpy.
Runs in convert-venv (LiteRT). Example: see README.md beside this file.
"""
import argparse
import json
import time

import cv2
import numpy as np

TILE, NMS_IOU, FLOOR, EDGE = 256, 0.45, 0.10, 3
# (scale, tile columns, tile rows). "trained" = the scale the model learned at (recipe eval_scale 0.60) plus half of it.
LOOKS = {"trained": [(0.60, 4, 2), (0.36, 3, 1)], "native": [(1.0, 5, 3), (0.5, 4, 2)]}


def frames(path, t0, seconds, window, stride=1, pre=None):
    """(index, 1280x720 BGR) from t0; stride 2 halves a 60 fps source; pre = resize the source to this width first."""
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, round(t0 * cap.get(cv2.CAP_PROP_FPS)))
    x, y = window
    for i in range(round(seconds * 30)):
        for _ in range(stride):
            ok, f = cap.read()
        if not ok:
            return
        if pre:
            f = cv2.resize(f, (pre, round(f.shape[0] * pre / f.shape[1])), interpolation=cv2.INTER_AREA)
        yield i, f[y:y + 720, x:x + 1280].copy()


def overlaps(b, others):
    """IoU and overlap over the smaller box, of one box against many."""
    x0, y0 = np.maximum(b[0], others[:, 0]), np.maximum(b[1], others[:, 1])
    x1, y1 = np.minimum(b[2], others[:, 2]), np.minimum(b[3], others[:, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    a, o = (b[2] - b[0]) * (b[3] - b[1]), (others[:, 2] - others[:, 0]) * (others[:, 3] - others[:, 1])
    return inter / (a + o - inter + 1e-9), inter / (np.minimum(a, o) + 1e-9)


def nms(d, iou_t=NMS_IOU, inside_t=None):
    """Rows [x0, y0, x1, y1, score, anything else]: the extra columns stay with their box."""
    d, keep = d[np.argsort(-d[:, 4])], []
    while len(d):
        keep.append(d[0])
        iou, ios = overlaps(d[0], d[1:])
        bad = iou >= iou_t
        if inside_t:
            bad |= ios >= inside_t
        d = d[1:][~bad]
    return np.array(keep).reshape(-1, d.shape[1])


class Detector:
    def __init__(self, path, threads):
        from ai_edge_litert.interpreter import Interpreter
        self.m = Interpreter(path, num_threads=threads)
        self.m.allocate_tensors()
        self.i, self.o = self.m.get_input_details()[0], self.m.get_output_details()
        self.n = 0

    def run(self, rgb):
        s, z = self.i["quantization"]
        info = np.iinfo(self.i["dtype"])
        self.m.set_tensor(self.i["index"], np.clip(np.round(rgb[None] / s) + z, info.min, info.max).astype(self.i["dtype"]))
        self.m.invoke()
        self.n += 1

    def place(self, d, ox, oy, scale):
        pass

    def tile(self, rgb):
        self.run(rgb)
        out = []
        for d in self.o:
            q, (s, z) = self.m.get_tensor(d["index"])[0], d["quantization"]
            p = (q.astype(np.float32) - z) * s                     # h, w, 6: x, y, log w, log h, objectness, class
            st = TILE // p.shape[0]
            ys, xs = np.mgrid[:p.shape[0], :p.shape[1]]
            sc = p[..., 4] * p[..., 5]
            k = sc >= FLOOR
            cx, cy = (p[..., 0] + xs)[k] * st, (p[..., 1] + ys)[k] * st
            w, h = np.exp(p[..., 2][k]) * st, np.exp(p[..., 3][k]) * st
            out.append(np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, sc[k]], 1))
        return nms(np.concatenate(out))

    def look(self, bgr, looks):
        """All tiles of one frame -> merged boxes [x0, y0, x1, y1, score] in frame pixels."""
        H, W = bgr.shape[:2]
        rgb, found = bgr[..., ::-1], []
        for scale, cols, rows in looks:
            w, h = round(W * scale), round(H * scale)
            im = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA) if scale != 1 else rgb
            for oy in np.linspace(0, h - TILE, rows).round().astype(int):
                for ox in np.linspace(0, w - TILE, cols).round().astype(int):
                    d = self.tile(im[oy:oy + TILE, ox:ox + TILE])
                    cut = ((d[:, 0] < EDGE) & (ox > 0)) | ((d[:, 1] < EDGE) & (oy > 0)) \
                        | ((d[:, 2] > TILE - EDGE) & (ox + TILE < w)) | ((d[:, 3] > TILE - EDGE) & (oy + TILE < h))
                    d = d[~cut]                                    # cut by a tile seam: another tile or look has it whole
                    self.place(d, ox, oy, scale)
                    d[:, :4] = (d[:, :4] + [ox, oy, ox, oy]) / scale
                    found.append(d)
        d = np.concatenate(found)
        d[:, :4] = np.clip(d[:, :4], 0, [W, H, W, H])
        return nms(d, inside_t=0.7)

    def outlines(self, d):
        return None                                                # a detector has boxes only


class Segmenter(Detector):
    """A yoloxproto model (app/modeldefs/yoloxproto.py): the same boxes, plus 16 numbers a box that weigh 16 mask
    pictures at 1/4 of the tile. Mask rule = app/evaluate/instance.py `_mask`: bilinear x4, cut to the box, > 0."""

    def look(self, bgr, looks):
        self.masks = []
        d = super().look(bgr, looks)
        self.kept = d[:, 5].astype(int) if len(d) else []
        return d[:, :5]

    def outlines(self, d):
        """Per box of the last look, its mask's outer outlines in frame pixels [[x, y, x, y, ...], ...]."""
        return [self.masks[k] for k in self.kept]

    def tile(self, rgb):
        out, protos = [], None
        self.run(rgb)
        for o in self.o:
            q, (s, z) = self.m.get_tensor(o["index"])[0], o["quantization"]
            p = (q.astype(np.float32) - z) * s
            if p.shape[-1] == 16:
                protos = p
                continue
            st = TILE // p.shape[0]
            ys, xs = np.mgrid[:p.shape[0], :p.shape[1]]
            k = p[..., 4] * p[..., 5] >= FLOOR
            c, wh, r = np.stack([p[..., 0] + xs, p[..., 1] + ys], -1)[k] * st, np.exp(p[..., 2:4][k]) * st, p[k]
            out.append(np.concatenate([c - wh / 2, c + wh / 2, r[:, 4:5] * r[:, 5:6], r[:, 6:]], 1))
        d = nms(np.concatenate(out))
        rows = np.zeros((len(d), 6))
        rows[:, :5] = d[:, :5]
        for n, r in enumerate(d):
            up = cv2.resize(protos @ r[5:].astype(np.float32), (TILE, TILE), interpolation=cv2.INTER_LINEAR) > 0
            x0, y0 = np.clip(np.floor(r[:2]), 0, TILE).astype(int)
            x1, y1 = np.clip(np.ceil(r[2:4]), 0, TILE).astype(int)
            m = np.zeros((TILE, TILE), np.uint8)
            m[y0:y1, x0:x1] = up[y0:y1, x0:x1]
            rows[n, 5] = len(self.masks)
            self.masks.append([c.reshape(-1, 2) for c in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
                               if cv2.contourArea(c) >= 12])
        return rows

    def place(self, d, ox, oy, scale):
        for k in d[:, 5].astype(int):
            self.masks[k] = [((c + 0.5 + [ox, oy]) / scale).round(1).ravel().tolist() for c in self.masks[k]]


def open_model(path, threads):
    m = Detector(path, threads)
    return Segmenter(path, threads) if any(o["shape"][-1] == 16 for o in m.o) else m


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("video"); a.add_argument("out")
    a.add_argument("--model", required=True)
    a.add_argument("--t0", type=float, default=0); a.add_argument("--seconds", type=float, default=6)
    a.add_argument("--window", type=int, nargs=2, default=(0, 0)); a.add_argument("--stride", type=int, default=1)
    a.add_argument("--pre", type=int); a.add_argument("--every", type=int, default=6)
    a.add_argument("--looks", default="trained", choices=LOOKS); a.add_argument("--threads", type=int, default=3)
    a = a.parse_args()
    det, res, masks, t = open_model(a.model, a.threads), {}, {}, time.time()
    for i, f in frames(a.video, a.t0, a.seconds, a.window, a.stride, a.pre):
        if i % a.every == 0:
            d = det.look(f, LOOKS[a.looks])
            res[i], masks[i] = d.round(3).tolist(), det.outlines(d)
    n = i + 1
    json.dump({"video": a.video, "t0": a.t0, "seconds": a.seconds, "window": list(a.window), "stride": a.stride,
               "pre": a.pre, "every": a.every, "looks": a.looks, "tiles_per_look": det.n // len(res), "frames": n,
               "model": a.model, "boxes": res, **({"masks": masks} if isinstance(det, Segmenter) else {})}, open(a.out, "w"))
    print(a.out, n, "frames", len(res), "looks", det.n // len(res), "tiles/look",
          "boxes>=.3 per look", np.mean([sum(b[4] >= .3 for b in v) for v in res.values()]).round(1),
          f"{time.time() - t:.0f} s")
