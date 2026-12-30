"""SAM in its own process (D9): `python -m app.sam.worker <job.json>`. Loads the model once,
then labels the job's frames in order and writes sam_raw/<frame>.json after each one
(app/sam/results.py). A job-module worker (D33): started by app/jobctl for the "sam" kind
that app/stages/label.py registers.

Progress goes to stdout as "@@ {json}" lines through app/jobctl/worker.py: `loaded`, one `item`
per frame, then `done` or, after "pause" on stdin, `paused` (Meta's code prints its own lines
too; those go to the job's log). A pause or crash loses at most the frame in progress: every
finished frame is on disk, and the next worker skips units whose settings key is saved.
A preview job (job["preview_file"]) also writes the numbers the Labeling page shows; an estimate
job (job["estimate_file"], D35) writes the time per frame of its frames after the first (warm-up).

The predictor is SAM 3 through Meta's Sam3Processor with the S1 run-time fixes
(app/sam_test/device_patch.py, D8). Tests pass job["predictor"] = "module:Class" for a fake
with the same two methods: set_image(PIL image) -> state, find(state, prompt) -> [(mask, score)].
"""

from __future__ import annotations

import contextlib
import importlib
import json
import os
import resource
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

from app import images
from app.jobctl import worker as jw
from app.review import state as review_state
from app.sam import results, tiles


class SamPredictor:
    """SAM 3 image model, loaded once per job."""

    def __init__(self, job: dict):
        # D125: SAM 3's interactive head (OWL box prompts; D23d: a point in a mask cut at a tile seam) calls
        # aten::_assert_async, not on MPS (research 2026-12-01); a harmless fallback (D36b)
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        from app.sam_test import device_patch
        device = job["device"]
        device_patch.apply(device)
        import torch
        from huggingface_hub import hf_hub_download
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model

        self.torch, self.device = torch, device
        if jw.threads(job):
            torch.set_num_threads(jw.threads(job))   # D36: the CPU thread cap
        try:
            ckpt = hf_hub_download(job["repo_id"], job["checkpoint"], local_files_only=True)
        except Exception as e:
            raise RuntimeError(f"{job['checkpoint']} is not in the Hugging Face cache. Fix, "
                               f"once, in a terminal: uvx hf download {job['repo_id']} "
                               f"{job['checkpoint']} config.json") from e
        with contextlib.redirect_stdout(sys.stderr):
            model = build_sam3_image_model(device=device, checkpoint_path=ckpt, load_from_HF=False,
                                           enable_inst_interactivity=True)   # D23d: always
            model = model.to(device)
        self.model = model
        self.proc = Sam3Processor(model, device=device,
                                  confidence_threshold=job["settings"]["confidence"])
        self.peak_gpu = 0

    def box(self, state, box):
        """D125: one mask from a box prompt (SAM 3's interactive head, as Add a missed object), or None."""
        with contextlib.redirect_stdout(sys.stderr):
            masks, scores, _ = self.model.predict_inst(state, box=np.array(box), multimask_output=False)
        m = np.asarray(masks[0]) > 0
        return (m, float(scores[0])) if m.any() else None

    def point(self, state, xy):
        """D23d: one mask from a single positive click at xy (pixels of the image set), or None."""
        with contextlib.redirect_stdout(sys.stderr):
            masks, scores, _ = self.model.predict_inst(state, point_coords=np.array([xy]), point_labels=np.array([1]),
                                                       multimask_output=False)
        m = np.asarray(masks[0]) > 0
        return (m, float(scores[0])) if m.any() else None

    def set_image(self, image):
        with contextlib.redirect_stdout(sys.stderr):
            return self.proc.set_image(image)

    def find(self, state, prompt: str):
        with contextlib.redirect_stdout(sys.stderr):
            out = self.proc.set_text_prompt(prompt, state)
        if self.device == "mps":
            self.torch.mps.synchronize()
            self.peak_gpu = max(self.peak_gpu, self.torch.mps.driver_allocated_memory())
        masks, scores = out["masks"], out["scores"]
        return [(masks[i, 0].cpu().numpy().astype(bool), float(scores[i]))
                for i in range(len(scores))]


def make_predictor(job: dict):
    if job.get("predictor"):
        module, cls = job["predictor"].split(":")
        return getattr(importlib.import_module(module), cls)(job)
    return SamPredictor(job)


def _iou(a: dict, b: dict) -> float:
    i = tiles.intersection(a, b)
    return i / (tiles.area(a) + tiles.area(b) - i) if i else 0.0


def merge_sources(text: list[dict], boxed: list[dict], iou: float = 0.5) -> list[dict]:
    """D125: SAM's text masks and its masks from OWL boxes, one unit: a pair with IoU >= iou is one object
    (the text mask kept, source "both"); the rest keep their source ("text" or "box": to check in review)."""
    out, used = [], set()
    for t in text:
        j = max(((_iou(t, b), k) for k, b in enumerate(boxed) if k not in used), default=(0.0, None))
        if j[1] is not None and j[0] >= iou:
            used.add(j[1])
            out.append({**t, "source": "both"})
        else:
            out.append({**t, "source": "text"})
    out += [{**b, "source": "box"} for k, b in enumerate(boxed) if k not in used]
    return sorted(out, key=lambda d: -d["score"])


def inner_point(det: dict) -> tuple[int, int]:
    """D23d: the mask pixel farthest from its outline (frame pixels): a click there is inside the object."""
    from scipy import ndimage
    dist = ndimage.distance_transform_edt(np.pad(det["mask"], 1))[1:-1, 1:-1]
    y, x = np.unravel_index(int(dist.argmax()), dist.shape)
    return det["box"][0] + int(x), det["box"][1] + int(y)


def relook(pred, image, dets: list[dict], settings: dict) -> tuple[list[dict], int, int]:
    """D23b (Nick 2026-12-02, a fish's head cut off at a tile seam): an object mask still cut by an inner tile edge
    after the seam merge is looked at again in a tile reaching past the cut (tiles.relook_region), where SAM sees the
    whole object. The new mask of the same prompt that covers at least half of the cut one replaces it (unioned).
    D23e (Nick 2026-12-08, "I am still get straight lines in clipping from SAM"; replaces D23d's click): a mask is
    cut when its box ends on a seam OR its outline runs straight along one (tiles.seam_edge: a cut piece the merge
    joined to a smaller piece past the seam, whose box no longer ends there, was never looked at again). When the
    text prompt does not mend it (on Nick's frame its urchins scored under the confidence in every re-look, and a
    union with a smaller mask keeps the line), SAM's interactive head gets a box: the cut mask's box pushed past the
    cut (tiles.past_cut_box), the prompt OWL boxes use. Its mask replaces the cut one, not unioned with it, if it
    scores at least the job's confidence, covers half the cut one and runs less straight on the seam; else the cut
    mask stays. Returns (masks, tiles looked at again, masks completed by the box)."""
    W, H = image.size
    xs, ys = tiles.seam_lines(W, H, settings["tile_px"], settings.get("tile_overlap", 0.2))
    out, looks, boxed = list(dets), 0, 0
    bar = settings.get("confidence") or 0
    for i in sorted(range(len(out)), key=lambda k: -tiles.area(out[k])):
        d = out[i]
        if not (tiles.touches_inner_edge(d, W, H) or tiles.seam_edge(d, xs, ys)):
            continue
        reg = tiles.relook_region(d, W, H, settings["tile_px"])
        looks += 1
        state = pred.set_image(image.crop(reg))
        need = 0.5 * tiles.area_in(d, reg)
        new = [n for m, s in pred.find(state, d["prompt"]) if (n := tiles.from_region(m, s, d["prompt"], reg))]
        best = max(new, key=lambda n: tiles.intersection(n, d), default=None)
        if best is not None and tiles.intersection(best, d) >= need > 0:
            d = out[i] = {**tiles.union_by_prompt([best, d])[0], "score": max(best["score"], d["score"]), "region": reg}
        cut = tiles.seam_edge(d, xs, ys)
        if not cut or not hasattr(pred, "box"):
            continue
        b = tiles.past_cut_box(d, xs, ys)
        reg = tiles.relook_region({"box": b, "region": (0, 0, W, H)}, W, H, settings["tile_px"])
        state = pred.set_image(image.crop(reg))
        got = pred.box(state, [max(b[0], reg[0]) - reg[0], max(b[1], reg[1]) - reg[1],
                               min(b[2], reg[2]) - reg[0], min(b[3], reg[3]) - reg[1]])
        n = tiles.from_region(got[0], got[1], d["prompt"], reg) if got and got[1] >= bar else None
        if (n is not None and tiles.intersection(n, d) >= 0.5 * tiles.area(d)
                and tiles.seam_edge(n, xs, ys) < cut):
            out[i] = {**n, "score": max(n["score"], d["score"])}
            boxed += 1
    return out, looks, boxed


def label_frame(pred, image, units: list[dict], settings: dict, boxes: list | None = None) -> dict[str, dict]:
    """All units on one upright image: whole if its longer side is at most tile_above_px,
    else in tiles (the image encoder runs once per tile, every prompt reuses it, D23).
    Returns {unit key: {"unit", "seconds", "dets"}}: objects after tile-edge duplicates and
    the minimum area, areas as one mask per prompt."""
    W, H = image.size
    tiled = max(W, H) > settings["tile_above_px"]
    regions = (tiles.tile_grid(W, H, settings["tile_px"], settings["tile_overlap"])
               if tiled else [(0, 0, W, H)])
    found = {u["key"]: [] for u in units}
    secs = {u["key"]: 0.0 for u in units}
    whole_px = settings.get("areas_whole_px") or 0
    areas_whole = [u for u in units if u["kind"] == "area"] if tiled and whole_px else []
    if areas_whole:   # D45: one look at the whole frame (scaled, never up), so no tile seams
        t = time.perf_counter()
        w = min(W, whole_px)
        small = image if w == W else image.resize((w, round(H * w / W)), Image.BILINEAR)
        state = pred.set_image(small)
        load = time.perf_counter() - t
        for u in areas_whole:
            t = time.perf_counter()
            for prompt in u["prompts"]:
                for mask, score in pred.find(state, prompt):
                    if small is not image:
                        mask = np.asarray(Image.fromarray(mask).resize((W, H), Image.NEAREST))
                    det = tiles.from_region(mask, score, prompt, (0, 0, W, H))
                    if det is not None:
                        found[u["key"]].append(det)
            secs[u["key"]] += time.perf_counter() - t + load / len(areas_whole)
    tile_units = [u for u in units if u not in areas_whole]
    # D125: OWL's boxes (fractions of the image) in pixels, each with the object unit of its prompt
    unit_of = {p: u for u in tile_units if u["kind"] == "object" for p in u["prompts"]}
    px = [(unit_of[b[0]], b[0], [b[2][0] * W, b[2][1] * H, b[2][2] * W, b[2][3] * H])
          for b in boxes or [] if b[0] in unit_of]
    boxed = {u["key"]: [] for u in units}
    no_text = bool(px) and settings.get("no_text")   # SAM page tick "Text" off: objects from boxes only
    wide = []   # D23c: OWL boxes that stick out of the tile holding their centre
    for region in regions if tile_units else []:
        state = pred.set_image(image.crop(region) if tiled else image)
        for u in tile_units:
            if no_text and u["kind"] == "object":
                continue
            t = time.perf_counter()
            for prompt in u["prompts"]:
                for mask, score in pred.find(state, prompt):
                    det = tiles.from_region(mask, score, prompt, region)
                    if det is not None:
                        found[u["key"]].append(det)
            secs[u["key"]] += time.perf_counter() - t
        x0r, y0r, x1r, y1r = region
        for u, prompt, (bx0, by0, bx1, by1) in px:   # a box goes to the tile holding its centre
            cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2
            if not (x0r <= cx < x1r and y0r <= cy < y1r):
                continue
            if tiled and not (x0r <= bx0 and y0r <= by0 and bx1 <= x1r and by1 <= y1r):
                # D23c: sticks out of this tile. A tile that holds it whole prompts it there (QE nit on 263); else it
                # gets its own region below, once even when its centre sits in two overlapping tiles
                if not any(r[0] <= bx0 and r[1] <= by0 and bx1 <= r[2] and by1 <= r[3] for r in regions) \
                        and (u, prompt, (bx0, by0, bx1, by1)) not in wide:
                    wide.append((u, prompt, (bx0, by0, bx1, by1)))
                continue
            t = time.perf_counter()
            got = pred.box(state, [max(bx0, x0r) - x0r, max(by0, y0r) - y0r, min(bx1, x1r) - x0r, min(by1, y1r) - y0r])
            det = tiles.from_region(got[0], got[1], prompt, region) if got else None
            if det is not None:
                boxed[u["key"]].append(det)
            secs[u["key"]] += time.perf_counter() - t
    for u, prompt, (bx0, by0, bx1, by1) in wide:   # D23c: one region holding the whole box, so SAM sees it uncut
        t = time.perf_counter()
        box = [int(bx0), int(by0), int(min(W, bx1 + 1)), int(min(H, by1 + 1))]
        reg = tiles.relook_region({"box": box, "region": (0, 0, W, H)}, W, H, settings["tile_px"])
        state = pred.set_image(image.crop(reg))
        got = pred.box(state, [max(bx0, reg[0]) - reg[0], max(by0, reg[1]) - reg[1],
                               min(bx1, reg[2]) - reg[0], min(by1, reg[3]) - reg[1]])
        det = tiles.from_region(got[0], got[1], prompt, reg) if got else None
        if det is not None:
            boxed[u["key"]].append(det)
        secs[u["key"]] += time.perf_counter() - t
    smallest = settings.get("min_mask_area_px") or 0
    out, looks, clicks = {}, {u["key"]: 0 for u in units}, {u["key"]: 0 for u in units}
    for u in units:
        if u["kind"] == "area":
            dets = tiles.union_by_prompt(found[u["key"]])
        else:
            dets = tiles.remove_duplicates(found[u["key"]], W, H)
            if tiled and dets:   # D23b: masks cut at a tile seam, once more in a tile centred on them
                t = time.perf_counter()
                dets, looks[u["key"]], clicks[u["key"]] = relook(pred, image, dets, settings)   # QE nit on 253: per class
                dets = tiles.remove_duplicates(dets, W, H)
                secs[u["key"]] += time.perf_counter() - t
            dets = [d for d in dets if tiles.area(d) >= smallest]
        if u["kind"] == "object" and px:   # D125: this frame has OWL boxes
            box_dets = [d for d in tiles.remove_duplicates(boxed[u["key"]], W, H) if tiles.area(d) >= smallest]
            # one source only (Text off): nothing to compare, so no mask is marked "to check"
            dets = sorted(box_dets, key=lambda d: -d["score"]) if no_text else merge_sources(dets, box_dets)
        out[u["key"]] = {"unit": u, "seconds": secs[u["key"]], "dets": dets, "relooks": looks[u["key"]],
                         "relook_clicks": clicks[u["key"]],                             # D23d
                         "seam_fix": results.SEAM_FIX if tiled and u["kind"] == "object" else 0,
                         "wide_boxes": sum(1 for w in wide if w[0]["key"] == u["key"])}   # QE nit on 260 (D23c)
    return out


def label_crop(pred, image, units: list[dict], settings: dict, boxes: list | None, crop: list[float] | None) -> dict:
    """label_frame inside the camera's crop (D199); the masks come back in whole-picture pixels. SAM is
    given at least a full tile (crops.grown); a mask whose centre is outside the crop is dropped."""
    from app.annotate import crops
    if not crop:
        return label_frame(pred, image, units, settings, boxes)
    W, H = image.size
    cx0, cy0, cx1, cy1 = crops.pixels(crop, W, H)
    px = crops.grown((cx0, cy0, cx1, cy1), settings["tile_px"], W, H)

    def inside(b):
        return cx0 <= (b[0] + b[2]) / 2 < cx1 and cy0 <= (b[1] + b[3]) / 2 < cy1
    out = label_frame(pred, image.crop(px), units, settings, crops.into(boxes or [], px, W, H) or None)
    for res in out.values():
        res["crop"] = crop
        dets = [{**d, "box": [d["box"][0] + px[0], d["box"][1] + px[1], d["box"][2] + px[0], d["box"][3] + px[1]]}
                for d in res["dets"]]
        res["dets"] = [d for d in dets if res["unit"]["kind"] == "area" or inside(d["box"])]
    return out


def peak_process_gb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2)  # bytes on macOS


def item(i: int, n: int, rec: dict) -> None:
    """One frame's `item` event (D33): masks per run unit become the generic counts."""
    jw.emit("item", i=i, n=n, name=rec["file"], **{k: v for k, v in rec.items() if k != "file"},
            counts=rec.get("masks", {}))


FALLBACK = "fall back to run on the CPU"   # PyTorch's warning when an op is missing on MPS
# D36b: fallbacks with no maths in them (a check), which cost nothing: the job log only
HARMLESS_FALLBACKS = {"aten::_assert_async"}


def report_cpu_fallback() -> None:
    """D36: a CPU fallback on the Apple GPU becomes a warning on the job (once per op), and
    still goes to the log as before. D36b: a harmless one goes to the job log only."""
    import warnings
    shown = warnings.showwarning
    seen: set[str] = set()

    def show(message, category, filename, lineno, file=None, line=None):
        text = str(message)
        if FALLBACK in text:
            op = text.split("'")[1] if text.count("'") >= 2 else text[:60]
            if op not in seen:
                seen.add(op)
                if op in HARMLESS_FALLBACKS:
                    jw.emit("note", message=f"Apple GPU: {op} runs on the CPU (a check, "
                                            "no maths; harmless)")
                else:
                    jw.emit("warning", message=f"One step ({op}) runs on the CPU (slower); "
                                               "SAM itself runs on the Apple GPU")
        shown(message, category, filename, lineno, file, line)
    warnings.showwarning = show


def sorter(folder: Path, job: dict):
    """D215: Annotate's Label sorts each still's masks as soon as SAM is done with it (cleanup.run_still, rules only), so
    Clean up opens ready. A still sorted since its newest masks is left alone; without the job's "sort": nothing."""
    if not job.get("sort"):
        return lambda file: None
    from app import db
    from app.annotate import cleanup
    from app.sam import classes
    mins = cleanup.min_scores(classes.ensure(folder)["classes"])

    def sort(file: str) -> None:
        if (cleanup.read(folder, file) or {}).get("rules") == cleanup.RULES and cleanup._newer(folder, file):
            return
        conn = db.connect(folder / "state.sqlite")
        try:
            cleanup.run_still(folder, conn, file, mins, False, log=lambda s: print(s, file=sys.stderr, flush=True))
        finally:
            conn.close()
    return sort


def main(job: dict) -> None:
    folder, settings = Path(job["folder"]), job["settings"]
    if job.get("device") == "mps":
        report_cpu_fallback()
    units = [{**u, "classes": {int(k): v for k, v in u["classes"].items()}} for u in job["units"]]
    from app.screen import videos   # D125: OWL's boxes per frame (none for frames not made from OWL stills)
    use_boxes = results.sources(folder)["owl_boxes"]   # the SAM page's "OWL boxes" tick
    owl = {fr["file"]: videos.boxes_for_frame(folder, fr["file"]) if use_boxes else [] for fr in job["frames"]}
    job = {**job, "owl_boxes": any(owl.values())}
    from app.annotate import crops
    crop = crops.for_files(folder, [fr["file"] for fr in job["frames"]])
    sort = sorter(folder, job)
    ctl = jw.listen()
    t = time.perf_counter()
    pred = make_predictor(job)
    load_s = round(time.perf_counter() - t, 1)
    jw.emit("loaded", seconds=load_s)
    n, recs = len(job["frames"]), []
    for i, fr in enumerate(job["frames"], 1):
        if ctl.pause_requested():
            jw.emit("paused")
            return
        rec = {"file": fr["file"]}
        try:
            todo = results.to_run(folder, fr["file"], units, settings)
        except ValueError as e:  # an unreadable sam_raw file: leave the frame, go on (QE PR 24)
            todo, rec = [], {**rec, "skipped": True, "unreadable": str(e)}
        if not todo:
            if not rec.get("unreadable"):
                sort(fr["file"])
            recs.append({"skipped": True, **rec})
            item(i, n, recs[-1])
            continue
        t = time.perf_counter()
        image = images.open_upright(Path(fr["path"])).convert("RGB")
        done = label_crop(pred, image, todo, results.frame_settings(folder, fr["file"], settings),
                          owl.get(fr["file"]) or None, crop.get(fr["file"]))
        results.write_frame(folder, fr["file"], image.width, image.height, settings, done,
                            review_state.reviewed_ids(folder, fr["file"]))
        sort(fr["file"])
        recs.append({**rec, "seconds": round(time.perf_counter() - t, 2),
                     "masks": {k: len(v["dets"]) for k, v in done.items()},
                     # QE nits on 253 / 260: per class, the seam re-looks (D23b) and the straddling OWL boxes given a
                     # region of their own (D23c, one image encoding each), in the job log and its summary
                     **{key: c for key, c in (("relooks", {k: v["relooks"] for k, v in done.items() if v.get("relooks")}),
                                              ("wide_boxes", {k: v["wide_boxes"] for k, v in done.items()
                                                              if v.get("wide_boxes")})) if c},
                     "peak_process_gb": peak_process_gb(),
                     "peak_gpu_gb": round(getattr(pred, "peak_gpu", 0) / 1e9, 2)})
        item(i, n, recs[-1])
        jw.rest(ctl, job)                       # D36: pause between frames (wakes on pause)
    if job.get("preview_file"):
        write_preview(Path(job["preview_file"]), [f["file"] for f in job["frames"]], load_s, recs)
    if job.get("estimate_file"):
        write_estimate(Path(job["estimate_file"]), load_s, recs, units, settings)
    what = ("preview: labeled" if job.get("preview_file") else
            "estimate: labeled" if job.get("estimate_file") else "labeled")
    jw.emit("done", message=final_message(recs, n, what))


def final_message(recs: list[dict], n: int, what: str = "labeled") -> str:
    done = sum(1 for r in recs if not r.get("skipped"))
    bad = [r["file"] for r in recs if r.get("unreadable")]
    note = (f"; {len(bad)} not labeled, their sam_raw file cannot be read (move it aside and "
            f"Run again): {', '.join(bad)}" if bad else "")
    extra = ""
    for key, words in (("relooks", "seam re-looks"), ("wide_boxes", "OWL boxes across tiles")):
        per: dict[str, int] = {}
        for r in recs:
            for k, v in (r.get(key) or {}).items():
                per[k] = per.get(k, 0) + v
        if per:
            extra += f"; {words}: " + ", ".join(f"{k} {v}" for k, v in sorted(per.items()))
    return f"{what} {done} frames, {n - done - len(bad)} already current" + extra + note


def write_estimate(path: Path, load_s: float, recs: list[dict], units: list[dict],
                   settings: dict) -> None:
    """D35: the first frame this worker labels warms up and is not counted; the rest give seconds
    per frame. After a Pause and Resume the frames done before are skipped, so the warm-up is
    the first one labeled after the model loaded again (QE PR 35)."""
    labeled = [r for r in recs if not r.get("skipped")]
    warmup, timed = (labeled[0], labeled[1:]) if labeled else (None, [])
    summary = {"at": datetime.now().isoformat(timespec="seconds"), "load_seconds": load_s,
               "warmup": warmup, "frames": timed,
               "seconds_per_frame": round(sum(r["seconds"] for r in timed) / len(timed), 1)
               if timed else None,
               "key": results.classes_key(units, settings)}
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(summary, indent=1))
    os.replace(tmp, path)


def write_preview(path: Path, files: list[str], load_s: float, recs: list[dict]) -> None:
    """The preview numbers the Labeling page shows (S3 bite 3), written atomically."""
    done = [r for r in recs if not r.get("skipped")]
    summary = {"files": files, "at": datetime.now().isoformat(timespec="seconds"),
               "load_seconds": load_s, "frames": recs,
               "seconds_per_frame": round(sum(r["seconds"] for r in done) / len(done), 1)
               if done else None,
               "peak_process_gb": max((r["peak_process_gb"] for r in done), default=None),
               "peak_gpu_gb": max((r["peak_gpu_gb"] for r in done), default=None)}
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(summary, indent=1))
    os.replace(tmp, path)


if __name__ == "__main__":
    main(jw.load_job())
