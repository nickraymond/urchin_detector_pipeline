"""Move each box by the picture's motion around it, from one video frame to another. Boxes are [x0, y0, x1, y1] in pixels of the frames you pass in.

    from box_motion import Dense, Nano, follow
    m = Dense()                                    # the Mac's: OpenCV's DIS flow (no extra files). Any frame size; it works on a 640-wide gray copy
    m = Nano("nanoflownet_112x160.tflite")         # OpenMV's NanoFlowNet, int8, as the N6 would run it (needs ai_edge_litert)
    boxes, sure = m.move(frame_a, frame_b, boxes)  # BGR frames, a before b (or after: both directions work). sure = False where a box is lost
    for i, boxes, sure in follow(m, frames, start, boxes, step): ...      # through a list of frames, `step` frames at a time (negative = backwards)

Dense gives shift and zoom, Nano gives shift only. Nothing here reads or writes files other than the model."""
import cv2
import numpy as np


class Dense:
    WIDE, GRID, LOST = 640, 12, 0.25     # working width; points a side in each box; lost if following back misses by more than this part of the box

    def __init__(self):
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)

    def small(self, f):
        g = f if f.ndim == 2 else cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        return g if g.shape[1] == self.WIDE else cv2.resize(g, (self.WIDE, round(g.shape[0] * self.WIDE / g.shape[1])), interpolation=cv2.INTER_AREA)

    def fields(self, a, b):
        a, b = self.small(a), self.small(b)
        return self.dis.calc(a, b, None), self.dis.calc(b, a, None)

    def move(self, a, b, boxes, fields=None):
        k = a.shape[1] / self.WIDE
        go, back = fields or self.fields(a, b)
        H, W = go.shape[:2]
        out, sure = [], []
        for x in np.asarray(boxes, float).reshape(-1, 4) / k:
            c, half = (x[:2] + x[2:]) / 2, (x[2:] - x[:2]) / 2
            t = (np.arange(self.GRID) + .5) / self.GRID * 2 - 1
            u, v = np.meshgrid(t, t)
            keep = np.hypot(u, v) <= 1                                    # an oval: the corners of a box are mostly rock
            p = np.stack([c[0] + u[keep] * half[0], c[1] + v[keep] * half[1]], 1).astype(np.float32)
            p = p[(p[:, 0] >= 0) & (p[:, 0] <= W - 1) & (p[:, 1] >= 0) & (p[:, 1] <= H - 1)]
            if len(p) < 8:
                out.append(x); sure.append(False); continue
            f = cv2.remap(go, p[:, 0], p[:, 1], cv2.INTER_LINEAR).reshape(-1, 2)
            q = p + f
            r = cv2.remap(back, q[:, 0], q[:, 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(-1, 2)
            miss = np.hypot(*(f + r).T)                                   # there and back should cancel
            good = miss <= max(1.0, self.LOST * half.mean() * 2)
            if good.sum() < max(8, len(p) * .4):
                d = np.median(f, 0); out.append(x + np.tile(d, 2)); sure.append(False); continue
            m, _ = cv2.estimateAffinePartial2D(p[good], q[good], ransacReprojThreshold=1.0)
            z = np.hypot(m[0, 0], m[1, 0]) if m is not None else 1
            if m is None or not .7 < z < 1.4:
                n, z = c + np.median(f[good], 0), 1.0
            else:
                n = m[:, :2] @ c + m[:, 2]
            out.append(np.concatenate([n - half * z, n + half * z]))
            sure.append(bool(0 <= n[0] < W and 0 <= n[1] < H))
        return np.array(out).reshape(-1, 4) * k, np.array(sure, bool)


class Nano:
    W, H = 160, 112
    GROW, LEAST, UNSURE = 1.5, 12, 4.0   # cells within 1.5 x the box, at least 12 x 12 pixels of 160 x 112; unsure if the model expects an error over this (pixels of 160)

    def __init__(self, path, threads=2):
        from ai_edge_litert.interpreter import Interpreter
        self.m = Interpreter(path, num_threads=threads); self.m.allocate_tensors()
        self.i = [next(d["index"] for d in self.m.get_input_details() if f"frame{k}" in d["name"]) for k in (0, 1)]
        self.o = self.m.get_output_details()
        self.cx, self.cy = np.meshgrid(np.arange(40) * 4 + 2, np.arange(28) * 4 + 2)

    def small(self, f):
        g = f if f.ndim == 2 else cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        return g if g.shape == (self.H, self.W) else cv2.resize(g, (self.W, self.H), interpolation=cv2.INTER_AREA)      # the whole picture, squeezed

    def fields(self, a, b):
        """Motion of 28 x 40 cells in pixels of 160 x 112, and the error the model expects."""
        for i, g in zip(self.i, (self.small(a), self.small(b))):
            self.m.set_tensor(i, (g.astype(np.int16) - 128).astype(np.int8)[None, ..., None])
        self.m.invoke(); r = {}
        for d in self.o:
            s, z = d["quantization"]; q = self.m.get_tensor(d["index"])[0]; r[q.shape[-1]] = (q.astype(np.float32) - z) * s
        return r[2], .1 + np.logaddexp(0, r[1][..., 0])

    def move(self, a, b, boxes, fields=None):
        s = np.array([self.W / a.shape[1], self.H / a.shape[0]])
        flow, err = fields or self.fields(a, b)
        out, sure = [], []
        for x in np.asarray(boxes, float).reshape(-1, 4):
            q = x.reshape(2, 2) * s
            c, half = q.mean(0), np.maximum((q[1] - q[0]) * self.GROW, self.LEAST) / 2
            c = np.clip(c, 2, [self.W - 2, self.H - 2])
            k = (abs(self.cx - c[0]) <= half[0]) & (abs(self.cy - c[1]) <= half[1])
            w = 1 / err[k] ** 2
            n = x + np.tile((flow[k] * w[:, None]).sum(0) / w.sum() / s, 2)
            m = (n[:2] + n[2:]) / 2
            out.append(n); sure.append(bool(np.average(err[k], weights=w) <= self.UNSURE and 0 <= m[0] < a.shape[1] and 0 <= m[1] < a.shape[0]))
        return np.array(out).reshape(-1, 4), np.array(sure, bool)


def follow(motion, frames, start, boxes, step=3):
    """Carry boxes from frames[start] through the frames. A box stays lost once it is lost."""
    boxes = np.asarray(boxes, float).reshape(-1, 4); sure = np.ones(len(boxes), bool); i = start
    while 0 <= i + step < len(frames) and sure.any():
        boxes, ok = motion.move(frames[i], frames[i + step], boxes); sure = sure & ok; i += step
        yield i, boxes, sure
