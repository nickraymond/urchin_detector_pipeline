"""Add a missed object (S5 bite 5, D46) in its own process: `python -m app.sam.add_worker <job>`.
A job-module worker (D33) of the "sam_add" kind that app/stages/label.py registers: it loads SAM 3
with its click / box head (S1: SAM 3 has those weights, SAM 3.1 does not, D10) once, runs each
queued click or box of one frame on a crop around it (app/sam/add.py) and saves each mask under
the unit `added` as soon as it is found (Nick 2026-12-09: queue several, walk away).
Events: `loaded`, one `item` per prompt, `done` (its message says what was added, and how many
SAM found nothing for). Tests pass job["predictor"] = "module:Class" for a fake with
click(PIL crop, point=(x, y) | box=[x0, y0, x1, y1]) -> (bool mask of the crop, score) or None.
"""

from __future__ import annotations

import contextlib
import importlib
import sys
import time
from pathlib import Path

import numpy as np

from app import images
from app.jobctl import worker as jw
from app.sam import add, tiles


class SamClickPredictor:
    """SAM 3 with the interactive (click / box) head, loaded once per job (S1 click_test)."""

    def __init__(self, job: dict):
        from app.sam_test import device_patch
        device = job["device"]
        device_patch.apply(device)
        import torch
        from huggingface_hub import hf_hub_download
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model
        if jw.threads(job):
            torch.set_num_threads(jw.threads(job))
        try:
            ckpt = hf_hub_download(job["repo_id"], job["checkpoint"], local_files_only=True)
        except Exception as e:
            raise RuntimeError(f"{job['checkpoint']} is not in the Hugging Face cache. Fix, "
                               f"once, in a terminal: uvx hf download {job['repo_id']} "
                               f"{job['checkpoint']} config.json") from e
        with contextlib.redirect_stdout(sys.stderr):
            self.model = build_sam3_image_model(device=device, checkpoint_path=ckpt,
                                                load_from_HF=False,
                                                enable_inst_interactivity=True).to(device)
        self.proc = Sam3Processor(self.model, device=device)

    def click(self, crop, point=None, box=None):
        with contextlib.redirect_stdout(sys.stderr):
            state = self.proc.set_image(crop)
            kw = (dict(point_coords=np.array([point]), point_labels=np.array([1]))
                  if point is not None else dict(box=np.array(box)))
            masks, scores, _ = self.model.predict_inst(state, multimask_output=False, **kw)
        m = np.asarray(masks[0]) > 0
        return (m, float(scores[0])) if m.any() else None


OPEN_FAILED = "cannot open"        # warnings that name the still (phone_fix reads them, QC PR 346)
SAM_FAILED = "SAM failed on"


def make_predictor(job: dict):
    if job.get("predictor"):
        module, cls = job["predictor"].split(":")
        return getattr(importlib.import_module(module), cls)(job)
    return SamClickPredictor(job)


def main(job: dict) -> None:
    from app.stages import label
    folder = Path(job["folder"])
    items = label.add_items(job)
    n = len(items)
    paths = job.get("paths") or {job["frame"]: job["path"]}
    done = set()
    for f in dict.fromkeys(label.item_frame(job, it) for it in items):
        done |= add.done_requests(folder, f)
    todo = [it for it in items if it["request"] not in done]
    if not todo:                                       # resumed after every one was saved
        jw.emit("done", message="already added")
        return
    t = time.perf_counter()
    pred = make_predictor(job)
    jw.emit("loaded", seconds=round(time.perf_counter() - t, 1))
    added, missed, open_, bad = [], 0, None, {}
    for i, it in enumerate(items, 1):
        frame = label.item_frame(job, it)
        if it["request"] in done:                      # saved before a resume
            jw.emit("item", i=i, n=n, name=frame, skipped=True)
            continue
        t = time.perf_counter()                        # opening the still counts toward its time (QC PR 346)
        if frame not in bad and (open_ is None or open_[0] != frame):     # one still open at a time (D208)
            try:
                if not paths.get(frame):
                    raise FileNotFoundError("its file is missing from the project folder")
                open_ = (frame, images.open_upright(Path(paths[frame])).convert("RGB"))
            except Exception as e:                     # one bad still does not stop the others (QC PR 346)
                bad[frame] = OPEN_FAILED
                jw.emit("warning", message=f"{OPEN_FAILED} {frame}: {e}")
        if frame in bad:
            missed += 1
            jw.emit("item", i=i, n=n, name=frame, seconds=0, found=False)
            continue
        image = open_[1]
        W, H = image.size
        point, box = it.get("point"), it.get("box")
        try:
            region = add.region_for(W, H, point=point, box=box)
            x0, y0 = region[0], region[1]
            found = pred.click(image.crop(region),
                               point=None if point is None else [point[0] - x0, point[1] - y0],
                               box=None if box is None else [box[0] - x0, box[1] - y0,
                                                             box[2] - x0, box[3] - y0])
        except Exception as e:                         # the rest of this still is left for the next Run
            bad[frame] = SAM_FAILED
            missed += 1
            jw.emit("warning", message=f"{SAM_FAILED} {frame}: {type(e).__name__}: {e}")
            jw.emit("item", i=i, n=n, name=frame, seconds=round(time.perf_counter() - t, 2), found=False)
            continue
        det = None if found is None else tiles.from_region(found[0], found[1],
                                                           "click" if point else "box", region)
        if det is None:
            missed += 1
            jw.emit("item", i=i, n=n, name=frame, seconds=round(time.perf_counter() - t, 2),
                    found=False)
            continue
        mid = add.save(folder, frame, det, it["class_id"], it["request"], W, H)
        added.append(mid)
        jw.emit("item", i=i, n=n, name=frame, seconds=round(time.perf_counter() - t, 2),
                found=True, mask_id=mid, area=int(det["mask"].sum()))
    jw.emit("done", message=done_message(added, missed))


def done_message(added: list[int], missed: int) -> str:
    parts = []
    if added:
        parts.append(f"added mask{'s' if len(added) > 1 else ''} {', '.join(map(str, added))}")
    if missed:
        parts.append("SAM found nothing there: try a box around it" if missed == 1 and not added
                     else f"{missed} found nothing")
    return " · ".join(parts)


if __name__ == "__main__":
    main(jw.load_job())
