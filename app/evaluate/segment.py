"""Evaluating a per-pixel segmenter (S10 bite 2b; TRACKER S10; D114): best.pt scored on its version's test split, on
frames with every run class fully checked, each whole frame as it trained (app/train/segmenter.py `frame`).

Figures per class (index 0 "other", then the run's classes), each with its 95 % interval from D92's bootstrap (1,000
draws, seed 0, by site-and-date group from 5 groups on):
    iou                 pixels predicted and labeled the class / pixels either, pooled over the frames
    cover_error_mean_abs  mean over frames of |predicted cover - labeled cover|, in percentage points of the frame
    cover_within_10     share of frames whose cover is within 10 points
and once per eval, over the run's object classes: largest_object_error_mean_abs, the mean |predicted - labeled|
largest object % of the frame (D41: the largest connected region of one object class, pixel area / frame area).

The job is the "evaluate" kind (one item per frame, Pause / Resume / Cancel): `frames.jsonl` holds one line per scored
frame, so a resumed job skips them; eval.json and metrics.json are written at the end. The key is the test set's,
v<version>-<12 hex>, hashed with the class marker -1 so a segmenter's test set is never taken for a detector's."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

from app.datasets import loaders, versions
from app.evaluate import metrics
from app.evaluate import run as runs
from app.jobctl import JobError
from app.train import models

SEG_MARK = -1          # in the test set's hash: a segmenter's set


def test_frames(folder: Path, version: int, class_ids: list[int]) -> list[dict]:
    """The test split's segmenter frames with every run class fully checked (D114: eval and cover use those only)."""
    return [s for s in loaders.segmenter_samples(folder, version, "test", class_ids)["samples"] if s["full"]]


def params(folder: Path, model_id: str, recipe: dict) -> dict:
    t = recipe["train"]
    version, ids = int(t["dataset"]["version"]), list(t["class_ids"])
    try:
        frames = test_frames(folder, version, ids)
    except loaders.DatasetError as e:
        raise JobError(str(e)) from None
    if not frames:
        raise JobError(f"Version {version}'s test split has no frame with every class of model {model_id} fully "
                       "checked: there is nothing to score.")
    key = f"v{version}-{runs.test_hash(frames, [SEG_MARK, *ids])}"
    done = runs.eval_dir(folder, model_id, key) / "eval.json"
    if done.is_file():                   # S9 bite 4: newer weights get their own eval beside a stale one
        sha = versions.sha256_file(models.root(folder) / model_id / "checkpoints" / "best.pt")
        if json.loads(done.read_text()).get("weights_sha256") != sha:
            key += f"-b{sha[:8]}"
            done = runs.eval_dir(folder, model_id, key) / "eval.json"
    if done.is_file():
        raise JobError(f"Model {model_id} is already evaluated on this test set ({key}) with today's best.pt; "
                       "evals are never overwritten.")
    return {"folder": str(folder), "model_id": model_id, "version": version, "class_ids": ids, "key": key,
            "frames": len(frames), "kind": "segmenter", "trainer": t.get("trainer"), "predictor": "plainseg"}


def largest_pct(lab: np.ndarray, object_idx: list[int], valid: np.ndarray) -> float:
    """D41: the largest connected region of one object class, as % of the frame's (unpadded) pixels."""
    from scipy import ndimage
    best = 0
    for k in object_idx:
        regions, n = ndimage.label((lab == k) & valid)
        if n:
            best = max(best, int(np.bincount(regions.ravel())[1:].max()))
    return 100.0 * best / max(1, int(valid.sum()))


def frame_line(sample: dict, pred: np.ndarray, truth: np.ndarray, n: int, object_idx: list[int]) -> dict:
    ok = truth != 255
    px = int(ok.sum())
    p, t = pred[ok], truth[ok]
    return {"file": sample["file"], "pixels": px,
            "true": [int((t == k).sum()) for k in range(n)], "pred": [int((p == k).sum()) for k in range(n)],
            "inter": [int(((p == k) & (t == k)).sum()) for k in range(n)],
            "largest_true": round(largest_pct(truth, object_idx, ok), 4),
            "largest_pred": round(largest_pct(np.where(ok, pred, 255), object_idx, ok), 4)}


def figures(lines: list[dict], names: list[str], groups) -> dict:
    """metrics.json's body: per class (by name) iou, cover_error_mean_abs, cover_within_10, each with its interval;
    and largest_object_error_mean_abs."""
    files = [x["file"] for x in lines]
    d = metrics.draws(files, groups)
    px = np.array([x["pixels"] for x in lines], float)
    tru, prd, inter = (np.array([x[k] for x in lines], float) for k in ("true", "pred", "inter"))
    err = np.abs(prd - tru) / px[:, None] * 100
    out = {"frames": len(lines), "draws": {k: v for k, v in d.items() if k != "index"}, "classes": {}}

    def stats(idx, k):
        u = (tru[idx, k] + prd[idx, k] - inter[idx, k]).sum()
        return (inter[idx, k].sum() / u if u else None, float(err[idx, k].mean()), float((err[idx, k] <= 10).mean()))
    every = np.arange(len(lines))
    for k, name in enumerate(names):
        val = stats(every, k)
        per = [stats(i, k) for i in d["index"]]
        out["classes"][name] = {
            f: metrics._fig(val[j], len(lines), interval=metrics._percentiles([p[j] for p in per]))
            for j, f in enumerate(("iou", "cover_error_mean_abs", "cover_within_10"))}
    big = np.abs(np.array([x["largest_pred"] - x["largest_true"] for x in lines]))
    out["largest_object_error_mean_abs"] = metrics._fig(
        big.mean(), len(lines), interval=metrics._percentiles([float(big[i].mean()) for i in d["index"]]))
    return out


def run(job: dict, ctl, emit) -> None:
    """The evaluate worker's body for a segmenter (app/evaluate/worker.py hands over when job["kind"] is one)."""
    import torch

    from app.modeldefs import plainseg
    from app.train import segmenter, yolox
    folder, mid = Path(job["folder"]), job["model_id"]
    mdir = models.root(folder) / mid
    recipe = models.read_recipe(mdir)
    ids, version = list(job["class_ids"]), int(job["version"])
    frames = test_frames(folder, version, ids)
    base = f"v{version}-{runs.test_hash(frames, [SEG_MARK, *ids])}"
    if job["key"] != base and not job["key"].startswith(base + "-b"):
        raise RuntimeError(f"The test set of version {version} is no longer the one this job was made for (the "
                           "version was changed by hand). Start the evaluation again.")
    out = runs.eval_dir(folder, mid, job["key"])
    out.mkdir(parents=True, exist_ok=True)
    best = mdir / "checkpoints" / "best.pt"
    sha = versions.sha256_file(best)
    mark = out / "weights.sha256"
    done_lines = [json.loads(x) for x in (out / "frames.jsonl").read_text().splitlines() if x.strip().endswith("}")] \
        if (out / "frames.jsonl").is_file() else []
    if mark.is_file() and mark.read_text().strip() != sha and done_lines:
        raise RuntimeError(f"best.pt of {mid} changed since this evaluation started: delete {out} and evaluate again.")
    mark.write_text(sha + "\n")
    started, t0 = runs_now(), time.perf_counter()
    device = yolox.pick_device((job.get("limits") or {}).get("device"))
    torch.set_num_threads(int((job.get("limits") or {}).get("threads") or 4))
    model = plainseg.build_model(recipe["arch"])
    model.load_state_dict(torch.load(best, map_location="cpu", weights_only=True)["model"])
    model = model.to(device).eval()
    emit("loaded", seconds=round(time.perf_counter() - t0, 2))
    names, canvas = recipe["arch"]["classes"], int(recipe["train"]["tile"])
    classes = loaders.load(folder, version)[0]["classes"]
    kinds = {c["id"]: c["kind"] for c in classes}
    object_idx = [k for k, c in enumerate(ids, 1) if kinds.get(c) == "object"]
    done = {x["file"] for x in done_lines}
    for i, s in enumerate(frames, 1):
        if s["file"] in done:
            emit("item", i=i, n=len(frames), name=s["file"], skipped=True)
            continue
        if ctl.pause_requested():
            emit("paused")
            return
        t = time.perf_counter()
        img, lab = segmenter.frame(s, ids, canvas)
        x = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)[None])).float().to(device)
        with torch.no_grad():
            up = torch.nn.functional.interpolate(model(x), size=lab.shape, mode="bilinear", align_corners=False)
        line = frame_line(s, up.argmax(1)[0].cpu().numpy().astype(np.uint8), lab, len(names), object_idx)
        line["seconds"] = round(time.perf_counter() - t, 3)
        with open(out / "frames.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(line) + "\n")
        done_lines.append(line)
        emit("item", i=i, n=len(frames), name=s["file"], seconds=line["seconds"])
    by_file = {x["file"]: x for x in done_lines}
    lines = [by_file[s["file"]] for s in frames]           # every test frame once, in the set's order
    figs = figures(lines, names, runs.test_groups(folder, version))
    tmp = out / ".metrics.json.tmp"
    tmp.write_text(json.dumps(figs, indent=1, sort_keys=True))
    os.replace(tmp, out / "metrics.json")
    from app.train.worker import code_version
    body = {"model": mid, "kind": "segmenter", "weights": str(best.relative_to(mdir)), "weights_sha256": sha,
            "version": version, "test_set": job["key"], "class_ids": ids, "classes": names, "frames": len(frames),
            "canvas": canvas, "scale": "whole frame, longer side to the canvas (as trained)", "device": device,
            "other_holds": [c["name"] for c in classes if c["id"] not in ids],       # D114
            "code": code_version(), "started": started, "ended": runs_now()}
    tmp = out / ".eval.json.tmp"
    tmp.write_text(json.dumps(body, indent=1))
    os.replace(tmp, out / "eval.json")
    emit("done", message=f"evaluated {len(frames)} test frames of version {version}; results in {out}")


def runs_now() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
