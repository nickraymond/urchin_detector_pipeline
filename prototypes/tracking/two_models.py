"""Prototype: two segmenters on the same clip and the same labeled stills, each cut into tiles as the app's own evaluation does.

Needs the app's code on PYTHONPATH (a checkout at bd47520 or later) and the rfdetr-train-venv python. Reads the project folders only.

    look  MODEL clip.json OUT   every EVERYth frame of the clip -> boxes, classes, outlines (1280x720 pixels) + seconds per step
    speed MODEL clip.json OUT   the same frames, timed twice after a warm-up, per batch size
    score MODEL OUT             the labeled Validate stills: outline AP50, found and wrong, urchins only

MODEL = tiny | rfdetr, with "-lean" for tiles that overlap by a fifth in place of the app's half.
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTORCH_ENABLE_MPS_FALLBACK="1")
import cv2
import numpy as np

P = Path("/Volumes/Nick_R_SSD/NereusData/urchin_si_e2e/data3/projects")
MODELS = {"tiny": (P / "Urchin-Detector/models/m18-yoloxproto-tiny-conv-256-c1", "app.evaluate.instance:Predictor"),
          "rfdetr": (P / "RF-DETR-Reef-Check/models/m1-rfdetr-seg-large-504-c4", "app.evaluate.rfdetr_seg:Predictor")}
# START, KEEP per class: best F1, and the lowest score (from 0.05) with precision 0.5, on the saved results of the Test dive
# South Wreck 2021-07-30. Neither model trained on it, and it is not the clip's dive.
CUTS = {"tiny": {"urchin": (.53, .05)},
        "rfdetr": {"urchin": (.59, .12), "anemone": (.32, .12), "fish": (.54, .26), "sea star": (.46, .16)}}


def load(name, device="mps", floor=.05):
    import importlib

    from app.evaluate import run as runs
    from app.train import tiles
    lean = name.endswith("-lean")
    mdir, spec = MODELS[name.removesuffix("-lean")]
    r = json.loads((mdir / "recipe.json").read_text())
    runs.SCORE_FLOOR = floor
    mod, cls = spec.split(":")
    m = getattr(importlib.import_module(mod), cls)(mdir, r, {"limits": {"device": device, "threads": 4}})
    t, canvas = r["train"], int(r["train"]["tile"])
    ov = round(canvas * .2) if lean else int(t["eval_overlap"])
    return m, r["arch"]["classes"], t["class_ids"], canvas, ov, lambda s: tiles.factor_of(t["eval_scale"], s, canvas)


def sync():
    import torch
    if torch.backends.mps.is_available():
        torch.mps.synchronize()


def one(m, rgb, factor, canvas, ov):
    """One frame (RGB) -> (rows [x0, y0, x1, y1, score, class] in frame pixels, masks [(x0, y0, bool)] in resized pixels,
    (sx, sy), tiles, seconds [cut, model, merge]). The steps are app/evaluate/instance.py `found`'s."""
    from app.evaluate import run as runs
    from app.train import tiles
    t0 = time.perf_counter()
    H, W = rgb.shape[:2]
    im = cv2.resize(rgb, (round(W * factor), round(H * factor)), interpolation=cv2.INTER_AREA)
    th, tw = im.shape[:2]
    at = tiles.plan(tw, th, canvas, ov)
    cuts = np.full((len(at), canvas, canvas, 3), 114, np.uint8)
    for c, (x, y) in zip(cuts, at):
        p = im[y:y + canvas, x:x + canvas]
        c[:p.shape[0], :p.shape[1]] = p
    t1 = time.perf_counter()
    got = []
    for k in range(0, len(at), m.batch):
        got += m.predict(cuts[k:k + m.batch])
    sync()
    t2 = time.perf_counter()
    rows, masks = [], []
    for (ox, oy), (det, ms) in zip(at, got):
        det = np.asarray(det, np.float32).reshape(-1, 6)
        for i in np.flatnonzero(~tiles.cut_by_inner_edge(det, ox, oy, canvas, tw, th, ov)):
            x0, y0, a = ms[i]
            rows.append([det[i, 0] + ox, det[i, 1] + oy, *det[i, 2:6], len(masks)])
            masks.append((x0 + ox, y0 + oy, a))
    d = tiles.nms(np.asarray(rows, np.float32).reshape(-1, 7), runs.NMS_IOU)
    sx, sy = tw / W, th / H
    out = np.column_stack([(d[:, 0] - d[:, 2] / 2) / sx, (d[:, 1] - d[:, 3] / 2) / sy, (d[:, 0] + d[:, 2] / 2) / sx,
                           (d[:, 1] + d[:, 3] / 2) / sy, d[:, 4], d[:, 5]])
    return out, [masks[int(k)] for k in d[:, 6]], (sx, sy), len(at), [t1 - t0, t2 - t1, time.perf_counter() - t2]


def looks(c, every=None):
    """(index, RGB) of the clip's frames the models look at, at the video's own size."""
    cap = cv2.VideoCapture(c["video"])
    first = round(c["t0"] * cap.get(cv2.CAP_PROP_FPS))
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    for i in range(c["frames"]):
        if not cap.grab():
            return
        if i % (every or c["every"]) == 0:
            yield i, cv2.cvtColor(cap.retrieve()[1], cv2.COLOR_BGR2RGB)


def look(name, c, out, device="mps"):
    m, names, _, canvas, ov, factor = load(name, device)
    res = {n: {"boxes": {}, "masks": {}} for n in names}
    for i, f in looks(c):
        H, W = f.shape[:2]
        d, ms, (sx, sy), n, _ = one(m, f, factor({"height": H}), canvas, ov)
        k = 1280 / W
        for q in res.values():
            q["boxes"][i], q["masks"][i] = [], []
        for r, (x0, y0, a) in zip(d, ms):
            cs = cv2.findContours(a.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
            cs = [((p.reshape(-1, 2) + .5 + [x0, y0]) / [sx, sy] * k).round(1).ravel().tolist() for p in cs if len(p) > 2]
            q = res[names[int(r[5])]]
            q["boxes"][i].append([*(r[:4] * k).round(1).tolist(), round(float(r[4]), 4)])
            q["masks"][i].append(cs)
    Path(out).write_text(json.dumps({**c, "model": name, "tiles": n, "classes": res}))
    print(name, n, "tiles a frame;", {k: sum(map(len, v["boxes"].values())) for k, v in res.items()})


def speed(name, c, out, n=40):
    m, _, _, canvas, ov, factor = load(name)
    F = [f for _, f in looks(c, max(1, c["frames"] // n))][:n]
    fac, res = factor({"height": F[0].shape[0]}), {}
    for b in (1, 2, 4, 8, 16, 32, 64):
        m.batch = b
        one(m, F[0], fac, canvas, ov)
        t = [sum(one(m, f, fac, canvas, ov)[4]) for f in F[:4]]
        res[b] = round(float(np.median(t)), 4)
        if b > 4 and res[b] > 1.5 * min(res.values()):
            break
    m.batch = min(res, key=res.get)
    runs = []
    for _ in range(2):
        for f in F:
            *_, k, t = one(m, f, fac, canvas, ov)
            runs.append(t)
    r = np.array(runs)
    d = {"model": name, "frames": len(F), "passes": 2, "tiles": k, "tile_px": canvas, "overlap": ov, "batch": m.batch, "by_batch_s": res,
         "ms": dict(zip(("cut", "model", "merge"), (np.median(r, 0) * 1e3).round(1).tolist())),
         "total_ms": round(float(np.median(r.sum(1))) * 1e3, 1), "p90_ms": round(float(np.percentile(r.sum(1), 90)) * 1e3, 1),
         "pass_ms": [round(float(np.median(r[i * len(F):(i + 1) * len(F)].sum(1))) * 1e3, 1) for i in range(2)], "device": str(m.device)}
    Path(out).write_text(json.dumps(d))
    print(json.dumps(d))


def score(name, out, stills=None):
    """Both models get the same pictures: unsettled animals are painted gray, as in the app. Urchin = class 1 in both projects."""
    from app.datasets import loaders
    from app.evaluate import instance, metrics
    from app.evaluate import run as runs
    m, _, ids, canvas, ov, factor = load(name, floor=.01)
    full, _ = loaders.run_frames(loaders.detector_samples(P / "RF-DETR-Reef-Check", 1, "valid", [1, 5, 6, 3], outlines=True)["samples"], [1, 5, 6, 3])
    lines = {}
    for s in full[:stills]:
        b, iou, _ = instance.frame(s, factor(s), canvas, ov, m, runs.NMS_IOU)
        lines[s["file"]] = {"boxes": [[ids[x[0]], *x[1:]] for x in b], "mask_iou": iou}
    Path(out).write_text(json.dumps({"model": name, "overlap": ov, "lines": lines}))
    cut = CUTS[name.removesuffix("-lean")]["urchin"][0]
    for what, fr in (("all", full[:stills]), ("not Fullers leadline2", [s for s in full[:stills] if "leadline2" not in s["file"]])):
        sc, n = [], 0
        for s in fr:
            a, k, _ = instance._frame_stats(s, lines[s["file"]]["boxes"], lines[s["file"]]["mask_iou"], 1, cut)
            sc, n = sc + a, n + k
        hit = [h for p, h in sc if p >= cut]
        print(name, what, "stills", len(fr), "urchins", n, "AP50", round(metrics.ap50(sc, n) or 0, 3) if n else None, f"at {cut}: found", sum(hit), "wrong", len(hit) - sum(hit), flush=True)


if __name__ == "__main__":
    job, name, *a = sys.argv[1:]
    if job == "score":
        score(name, a[0], int(a[1]) if len(a) > 1 else None)
    else:
        {"look": look, "speed": speed}[job](name, json.loads(Path(a[0]).read_text()), *a[1:])
