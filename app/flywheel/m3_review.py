"""Put a yoloxproto model's masks beside SAM's in a project's review, blind (round 1 of the ship flywheel).

For every still that SAM has labeled, the model runs on the whole frame at its own eval scale and tiles (the same
path as its evaluation, `evaluate.instance.found`). Each model mask is compared with that still's SAM masks:
- IoU >= MATCH_IOU with a SAM mask: not added; the pair is recorded, and that one answer scores both methods.
- otherwise: added to the still's SAM results as a new mask (next free mask_id, the same prompt and class), so the
  phone review shows it like any other mask, with nothing to tell which method made it.

Which method made each mask is kept only in `<project>/flywheel/<round>.json`; the sam_raw files are backed up
first to `<project>/flywheel/<round>_sam_raw_backup/`. Running it again for the same round refuses (no double adds).

    python -m app.flywheel.m3_review <project folder> <model folder> <round name> [min score, default 0.3]
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from app import sidecars
from app.evaluate import instance
from app.evaluate import run as runs
from app.sam import results

MATCH_IOU = 0.5


def _full(mask_xy, scale: float, width: int, height: int):
    """(x0, y0, bool array) in resized-frame pixels -> (box [x0, y0, x1, y1], bool array) in frame pixels."""
    x0, y0, m = mask_xy
    if not m.size or not m.any():
        return None
    W, H = max(1, round(m.shape[1] / scale)), max(1, round(m.shape[0] / scale))
    big = np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 127
    fx0, fy0 = int(round(x0 / scale)), int(round(y0 / scale))
    fx1, fy1 = min(width, fx0 + W), min(height, fy0 + H)
    big = big[:fy1 - fy0, :fx1 - fx0]
    ys, xs = np.nonzero(big)
    if not len(xs):
        return None
    bx0, by0, bx1, by1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    return [fx0 + bx0, fy0 + by0, fx0 + bx1, fy0 + by1], big[by0:by1, bx0:bx1]


def _iou(a_box, a_m, b_box, b_m) -> float:
    return instance.mask_iou((a_box[0], a_box[1], a_m), (b_box[0], b_box[1], b_m))


def run(folder: Path, model_dir: Path, round_name: str, min_score: float = 0.3) -> dict:
    folder, model_dir = Path(folder), Path(model_dir)
    out_dir = folder / "flywheel"
    record_p = out_dir / f"{round_name}.json"
    if record_p.exists():
        raise SystemExit(f"{record_p} exists: round {round_name} was already added. Pick a new round name, or restore "
                         f"the backup in {out_dir / (round_name + '_sam_raw_backup')} first.")
    recipe = json.loads((model_dir / "recipe.json").read_text())
    train = recipe["train"]
    factor = (train.get("eval_scale") or {}).get("factor")
    canvas, overlap = int(recipe["arch"]["input"][0]), int(train["eval_overlap"])
    predictor = instance.Predictor(model_dir, recipe, {})
    raw_dir = folder / "sam_raw"
    files = sorted(p.name[:-5] for p in sidecars.real(raw_dir.glob("*.json")))   # no macOS "._" files
    out_dir.mkdir(exist_ok=True)
    backup = out_dir / f"{round_name}_sam_raw_backup"
    if not backup.exists():  # a backup left by a failed earlier try holds the untouched results: keep it
        shutil.copytree(raw_dir, backup)
    record = {"round": round_name, "model": model_dir.name, "model_dir": str(model_dir), "match_iou": MATCH_IOU,
              "min_score": min_score, "eval_factor": factor, "canvas": canvas, "eval_overlap": overlap,
              "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "stills": {}}
    t0 = time.time()
    for k, frame in enumerate(files):
        data = json.loads((raw_dir / f"{frame}.json").read_text())
        units = data.get("units") or {}
        if not units:
            continue
        uname, unit = next(iter(units.items()))
        img_p = folder / "frames" / frame
        with Image.open(img_p) as im:
            width, height = im.size
        sample = {"image": str(img_p), "width": width, "height": height, "boxes": [], "polygons": []}
        boxes, _, n_tiles, pic = instance.found(sample, factor, canvas, overlap, predictor, runs.NMS_IOU)
        scale = factor if factor else min(1.0, canvas / max(width, height))
        sam = []
        for m in unit["masks"]:
            full = results.decode(m["rle"])
            x0, y0, x1, y1 = m["box"]
            sam.append((m["mask_id"], m["box"], full[y0:y1, x0:x1]))
        # ids are never reused (results.py): the file's counter, and past every id of every unit
        every = [m["mask_id"] for u in units.values() for m in u.get("masks", [])]
        next_id = max([data.get("next_mask_id", 1)] + [i + 1 for i in every])
        prompt = unit["masks"][0]["prompt"] if unit["masks"] else "ship"
        single = list(unit.get("classes") or {})
        class_id = int(single[0]) if len(single) == 1 else None     # as results.write_frame sets it
        rows = {"sam": [s[0] for s in sam], "model_added": [], "matched": [], "model_below_score": 0}
        for b, mxy in zip(boxes, pic["masks"]):
            score = float(b[5])
            if score < min_score:
                rows["model_below_score"] += 1
                continue
            got = _full(mxy, scale, width, height)
            if got is None:
                continue
            box, m = got
            best = max(((sid, _iou(box, m, sb, sm)) for sid, sb, sm in sam), key=lambda t: t[1], default=(None, 0.0))
            if best[1] >= MATCH_IOU:
                rows["matched"].append({"sam_mask": best[0], "iou": round(best[1], 4), "score": round(score, 4)})
                continue
            rle = results.encode({"box": box, "mask": m.astype(np.uint8)}, width, height)
            unit["masks"].append({"mask_id": next_id, "prompt": prompt, "score": round(score, 4), "box": box,
                                  "area": int(m.sum()), "rle": rle, "class_id": class_id, "reviewed": False,
                                  "from_older_settings": False})
            rows["model_added"].append({"mask_id": next_id, "score": round(score, 4)})
            sam.append((next_id, box, m))           # two model masks on one ship: the second matches the first
            next_id += 1
        data["next_mask_id"] = next_id
        tmp = raw_dir / f".{frame}.json.tmp"
        tmp.write_text(json.dumps(data))
        tmp.replace(raw_dir / f"{frame}.json")
        record["stills"][frame] = {**rows, "tiles": n_tiles}
        print(f"{k + 1}/{len(files)} {frame}: sam {len(rows['sam'])}, model added {len(rows['model_added'])}, "
              f"matched {len(rows['matched'])}", flush=True)
    record["seconds"] = round(time.time() - t0, 1)
    record_p.write_text(json.dumps(record, indent=1))
    return record


if __name__ == "__main__":
    if len(sys.argv) not in (4, 5):
        raise SystemExit(__doc__)
    r = run(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], *(float(a) for a in sys.argv[4:]))
    s = r["stills"].values()
    print(f"done in {r['seconds']} s: {len(r['stills'])} stills, sam {sum(len(v['sam']) for v in s)}, "
          f"model added {sum(len(v['model_added']) for v in s)}, matched {sum(len(v['matched']) for v in s)}")
