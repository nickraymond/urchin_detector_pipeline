"""Bring in the RF-DETR-Seg Large run that was trained outside the app on 2026-12-31 (D258; Nick: "this should not be a one
off", "capture the training split so we document the data set and its breakdown"). Run by hand, once the training is over:

    uv run python -m app.train.bring_in <run folder> --project <project> [--config config.local.toml] [--unfinished]

The run folder (tools/rfdetr_first, its README) is only read. What is made in the project, with the app's own code:
- the run's dataset as a frozen version: its stills, outlines, ignored places and its split by whole dives, from
  dataset/manifest.json and dataset/gathered.pkl, not from today's answers. Every still must still have the sha256 it had;
- its model as models/m<N>-...: best.pt from the run's best weights (bring_in_weights.py, in the tool environment), the
  rounds as train.jsonl, and a recipe that says where it came from ("brought_in").

A run ends by writing result.json: {"stage": 1 or 2, "checkpoint": path, "sha256", and its scores}. Stage 2 is a second,
short training in stage2/ that starts from stage 1's best weights, on the same set. When its weights won, the model has both
stages' rounds, one after the other; when stage 1's won, stage 2 is only a note in the recipe.

The app then lists, scores and compares it like any other. It is scored at the size its tiles had in training. A run that
was brought in before is refused, one that has not ended needs --unfinished, and none goes in while a job runs (jobs also
write the project's export/)."""

from __future__ import annotations

import argparse
import io
import json
import os
import pickle
import shutil
import sqlite3
import statistics
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from app import ORT_OFF, config
from app.annotate import dataset
from app.datasets import breakdown, loaders, versions
from app.export import checks, splits, writers
from app.jobctl.store import ACTIVE
from app.sam import classes as sam_classes
from app.train import job as train_job
from app.train import models, starting, tiles

REPO = Path(__file__).resolve().parents[2]
TYPE, WEIGHTS = "rfdetr-seg-large", "rfdetr-seg-large-coco"
BY_DIVE = "dive, chosen by hand"
BEST = ("checkpoint_best_total.pth", "checkpoint_best_ema.pth")       # the first is written when a run ends by itself


class BringInError(RuntimeError):
    pass


class _Plain(pickle.Unpickler):
    """gathered.pkl holds lists, dicts, text and numbers only; a pickle that asks for anything else is refused."""

    def find_class(self, module, name):
        raise BringInError(f"gathered.pkl holds {module}.{name}, not plain data. Nothing was made.")


def _json(p: Path) -> dict:
    return json.loads(p.read_text())


def _rounds(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def _inside(run: Path, name: str) -> Path:
    """A file that the run's own notes name, by its full path or from the run's folder; never one outside the run."""
    p = (run / name).resolve()
    if not p.is_relative_to(run.resolve()) or not p.is_file():
        raise BringInError(f"{name} is not a file of this run. Nothing was made.")
    return p


def read_run(run: Path) -> dict:
    run = Path(run)
    try:
        stills = _Plain(io.BytesIO((run / "dataset" / "gathered.pkl").read_bytes())).load()
        out = {"manifest": _json(run / "dataset" / "manifest.json"), "stills": {s["file"]: s for s in stills},
               "rounds": _rounds(run / "rounds.jsonl"), "settings": _json(run / "settings.json"), "info": _json(run / "run_info.json"),
               "result": _json(run / "result.json") if (run / "result.json").is_file() else None, "stage2": None}
        if out["result"]:
            best = _inside(run, out["result"]["checkpoint"])
            if versions.sha256_file(best) != out["result"]["sha256"]:
                raise BringInError(f"{best.name} is not the file that result.json names. Nothing was made.")
            if (run / "stage2" / "rounds.jsonl").is_file():
                out["stage2"] = {"settings": _json(run / "stage2" / "settings.json"), "rounds": _rounds(run / "stage2" / "rounds.jsonl")}
            if out["result"]["stage"] == 2:
                _join(run, out, best)
            elif out["result"]["stage"] != 1 or best.is_relative_to((run / "stage2").resolve()):
                raise BringInError("result.json names a stage and a checkpoint that do not belong together. Nothing was made.")
        else:
            best = next((run / "run" / n for n in BEST if (run / "run" / n).is_file()), None)
    except OSError as e:
        raise BringInError(f"{e.filename} is missing: is this the run's folder?") from None
    except (ValueError, EOFError, LookupError, TypeError, AttributeError, pickle.UnpicklingError) as e:
        raise BringInError(f"A file of the run is cut short or damaged ({type(e).__name__}: {e}). Nothing was made.") from None
    if best is None or not out["rounds"]:
        raise BringInError("No finished round with best weights in this run yet.")
    return {**out, "best": best, "best_sha": versions.sha256_file(best)}


def _join(run: Path, out: dict, best: Path) -> None:
    """Stage 2 won: its rounds follow stage 1's, counted on. It must have learned from stage 1's weights, at the same size."""
    two = out["stage2"]
    if two is None or not two["rounds"] or not best.is_relative_to((run / "stage2").resolve()):
        raise BringInError("result.json says stage 2 won, but its rounds or its checkpoint are not in stage2/. Nothing was made.")
    if two["settings"]["input"] != out["settings"]["input"]:
        raise BringInError("Stage 2 learned at another picture size than stage 1. Nothing was made.")
    start = _inside(run, two["settings"]["weights_from"])
    if start.is_relative_to((run / "stage2").resolve()) or versions.sha256_file(start) != two["settings"]["weights_sha256"]:
        raise BringInError("Stage 2 did not start from stage 1's weights. Nothing was made.")
    last = out["rounds"][-1]["round"]
    out["rounds"] = out["rounds"] + [{**r, "round": last + r["round"], "stage": 2} for r in two["rounds"]]


def _put_export(folder: Path, got: dict, class_list: list[dict]) -> dict[str, list[str]]:
    """Write the run's stills as the project's export/ (app/export/writers.py's files) -> {still: [split, dive]}."""
    man, out = got["manifest"], folder / "export.new"
    used = [r for r in man["stills"] if r["used"]]
    want = {c["name"]: c["app_class_id"] for c in man["classes"]}
    have = {c["id"] for c in class_list if c["kind"] == "object"}
    if not set(want.values()) <= have:
        raise BringInError("The project no longer has every class this run learned.")
    with sqlite3.connect((folder / "state.sqlite").as_uri() + "?mode=ro", uri=True) as conn:
        frames = {f: (v or "", ms) for f, v, ms in conn.execute("SELECT file, video, timestamp_ms FROM frames")}
    shutil.rmtree(out, ignore_errors=True)
    for sub in ("images", "seg_masks", "splits"):
        (out / sub).mkdir(parents=True)
    coco = {"info": {"description": "urchin_detector_pipeline: " + man["name"]}, "images": [], "annotations": [],
            "categories": [{"id": c["id"], "name": c["name"], "supercategory": c["kind"]} for c in class_list if c["kind"] == "object"]}
    rows, checked = [], sorted(want.values())
    for r in used:
        f, s = r["file"], got["stills"].get(r["file"])
        src = folder / "frames" / f
        if s is None or f not in frames or not src.is_file() or versions.sha256_file(src) != r["sha256"]:
            raise BringInError(f"{f} is gone or is not the picture this run learned from. Nothing was made.")
        w, h = writers.export_image(src, out / "images" / f)
        if [w, h] != list(s["wh"]):
            raise BringInError(f"{f} is {w}x{h}, but its outlines were made at {s['wh'][0]}x{s['wh'][1]}.")
        cmap, objs, away = np.zeros((h, w), np.uint8), [], [list(b) for b in s["paint"]]
        img_id = len(coco["images"]) + 1
        for a in (a for a in s["animals"] if a["name"] in want):
            polys = [p for p in a["poly"] if len(p) >= 6]
            if not polys:                       # no outline: the run painted it gray
                away.append(list(a["box"]))
                continue
            m = np.zeros((h, w), np.uint8)
            cv2.fillPoly(m, [np.array(p, np.float32).reshape(-1, 2).round().astype(np.int32) for p in polys], 1)
            cmap[m > 0] = want[a["name"]]
            x0, y0, x1, y1 = _clip(a["box"], w, h)
            objs.append({"class_id": want[a["name"]], "area": int(m.sum())})
            coco["annotations"].append({"id": len(coco["annotations"]) + 1, "image_id": img_id, "category_id": want[a["name"]],
                                        "bbox": [x0, y0, x1 - x0, y1 - y0], "area": objs[-1]["area"], "segmentation": polys,
                                        "iscrowd": 0, "score": 1.0, "added_by_hand": False})
        ignore = [[x0, y0, x1 - x0, y1 - y0] for x0, y0, x1, y1 in (_clip(b, w, h) for b in away) if x1 > x0 and y1 > y0]
        name = Path(f).stem + ".png"
        Image.fromarray(cmap, mode="L").save(out / "seg_masks" / name)
        coco["images"].append({"id": img_id, "file_name": f, "width": w, "height": h, "seg_mask": name, "split": r["split"],
                               "checked_classes": checked, **({"ignore_boxes": ignore} if ignore else {})})
        fr = {"file": f, "source": frames[f][0], "timestamp_ms": frames[f][1]}
        rows.append(writers._metrics_row(fr, {"split_ok": True, "checked": checked}, r["split"], name, cmap, objs, class_list, w * h))
    (out / "detector_coco.json").write_text(json.dumps(coco, separators=(",", ":")))
    (out / "seg_masks" / "classes.json").write_text(json.dumps({"classes": [
        {"id": 0, "name": "unknown", "kind": "area", "colour": "#000000"}] + [
        {"id": c["id"], "name": c["name"], "kind": c["kind"], "colour": sam_classes.colour(c["id"], [c]),
         **({"seg_as": c["seg_as"]} if c.get("seg_as") else {})} for c in class_list]}))
    for sp in splits.SPLITS:
        (out / "splits" / f"{sp}.txt").write_text("".join(f"{r['file']}\n" for r in used if r["split"] == sp))
    (out / "splits" / "splits.json").write_text(json.dumps({"grouped_by": BY_DIVE, "warning": None, "groups": {}}))
    writers._write_metrics(out / "frame_metrics.csv", rows, class_list)
    found = checks.run_all(out)
    bad = [f"{c['name']}: {c['detail']}" for c in found if not c["ok"]]
    if bad:
        raise BringInError("The dataset did not pass the export's checks: " + "; ".join(bad))
    (out / "checks.json").write_text(json.dumps(found, indent=1))
    (out / "summary.json").write_text(json.dumps({"frames": len(rows), "coco_images": len(rows), "objects": len(coco["annotations"]),
                                                  "split_no": 0, "ok": True, "at": man["frozen_at"]}))
    return {r["file"]: [r["split"], r["dive"]] for r in used}


def _clip(b, w: int, h: int) -> tuple[int, int, int, int]:
    return max(int(b[0]), 0), max(int(b[1]), 0), min(int(b[2]), w), min(int(b[3]), h)


def bring_dataset(folder: Path, got: dict) -> dict:
    """The run's dataset as a frozen version -> versions.freeze's answer. The export/ that was there is put back;
    where there was none, none is left."""
    data = sam_classes.read(folder)["data"]
    if not data:
        raise BringInError("The project's classes cannot be read.")
    now, mine, kept = folder / "export", folder / "export.new", folder / "export.before"
    if kept.exists():
        raise BringInError(f"{kept} is left from an earlier try: move it back to export/ first.")
    had = now.exists()
    try:
        placed = _put_export(folder, got, data["classes"])
        if had:
            os.replace(now, kept)
        os.replace(mine, now)
        made = versions.freeze(folder, got["manifest"]["name"][:versions.NAME_MAX], dataset_id=dataset.next_id(folder.parents[1], "s"),
                               placed={"grouped_by": BY_DIVE, "files": placed})
        # a second try finds its own version again: that one's manifest, with the ID it got then
        return {**made, "manifest": next(v for v in versions.list_versions(folder) if v["number"] == made["number"])}
    finally:
        shutil.rmtree(mine, ignore_errors=True)
        if kept.exists():
            shutil.rmtree(now, ignore_errors=True)
            os.replace(kept, now)
        elif not had:                       # Publish reads export/: the run's may not stay as the project's
            shutil.rmtree(now, ignore_errors=True)


def check_counts(folder: Path, number: int, man: dict) -> None:
    """The frozen version must hold, per split and class, the stills and animals the run's own manifest counted."""
    b = breakdown.of(folder, number)
    for s, v in b["splits"].items():
        mine = [r for r in man["stills"] if r["used"] and r["split"] == s]
        if v["stills"] != len(mine):
            raise BringInError(f"Version {number} has {v['stills']} {s} stills, the run had {len(mine)}.")
        for c in man["classes"]:
            n = next((x[s]["objects"] for x in b["classes"] if x["id"] == c["app_class_id"]), 0)
            want = sum(r["approved"].get(c["name"], 0) for r in mine)
            if n != want:
                print(f"note: {c['name']} in {s}: {n} outlines, the run's manifest counts {want} (an animal without an outline is an ignored place)")


def rows_of(rounds: list[dict], plain: set[int]) -> list[dict]:
    """rounds.jsonl as train.jsonl's lines. Each round has two sets of scores, of the averaged and of the plain weights: a
    stage shows those of the kind it was won with (`plain`: the stages won by plain weights), as best.pt holds that kind."""
    def row(r: dict) -> dict:
        p = "val/" if r.get("stage", 1) in plain else "val/ema_"
        names = {"val_mask_ap50": p + "segm_mAP_50", "val_mask_ap50_95": p + "segm_mAP_50_95", "val_box_ap50": p + "mAP_50",
                 "val_loss": "val/loss", "loss": "train/loss"}
        return {"epoch": r["round"] - 1, "seconds": r["seconds"], **{k: r[v] for k, v in names.items() if v in r}}
    return [row(r) for r in rounds]


def won_plain(got: dict, kind: str) -> set[int]:
    """The stages whose best weights were the plain ones. `kind` is best.pt's ("regular" or "ema"); when stage 2 won, stage 1's
    is the file stage 2 started from."""
    if (got["result"] or {}).get("stage") != 2:
        return {1} if kind == "regular" else set()
    first = "regular" in Path(got["stage2"]["settings"]["weights_from"]).name
    return ({1} if first else set()) | ({2} if kind == "regular" else set())


def scale_of(folder: Path, number: int, ids: list[int], canvas: int, per_height: float) -> dict:
    """The run cut every still into tiles of its height / `per_height`: the app cuts them so too
    (tiles.factor_of); "factor" is the middle Test still's, for a reader."""
    got = loaders.detector_samples(folder, number, "train", ids)["samples"]
    test = loaders.detector_samples(folder, number, "test", ids)["samples"] or got
    heights = [s["height"] for s in test]
    factor = round(canvas * per_height / statistics.median(heights), 6)
    at = [{"boxes": [[*b[:3], b[3] * k, b[4] * k] for b in s["boxes"]]} for s in got for k in [canvas * per_height / s["height"]]]
    want, lap = tiles.wanted_overlap(at, 1.0), tiles.overlap(at, 1.0, canvas)
    return {"eval_scale": {**tiles.eval_scale(got), "raw": factor, "factor": factor, "per_height": per_height, "rule": f"tiles of a still's height / {per_height}, as in training"},
            "eval_overlap": lap, "eval_overlap_capped": want > lap}


def bring_model(folder: Path, got: dict, number: int, tools_dir) -> Path:
    man, cfg = got["manifest"], got["settings"]
    m = next(v for v in versions.list_versions(folder) if v["number"] == number)
    order = [c["app_class_id"] for c in sorted(man["classes"], key=lambda c: c["model_output"])]      # the network's own order
    t = cfg["train"]
    key, recipe = train_job.build_recipe(TYPE, {"epochs": len(got["rounds"]), "input": cfg["input"], "seed": t["seed"], "val_every": 1},
                                         m, order, starting.record({"kind": "published", "name": WEIGHTS}))
    if got["info"]["weights_sha256"] != recipe["train"]["start"]["sha256"]:
        raise BringInError("This run started from other weights than the app's published ones.")
    recipe["train"].update(
        patience=t["early_stopping_patience"], **scale_of(folder, number, order, cfg["input"], float(man["tiling"]["tile"].rsplit("/", 1)[1])),
        brought_in={"dataset_hash": man["hash"], "weights": got["best"].name, "weights_sha256": got["best_sha"], "finished": got["result"] is not None, "result": got["result"],
                    "stage2": got["stage2"], "settings": cfg, "versions": got["info"],
                    "tiling": man["tiling"], "augmentation": got["info"].get("augmentation")})
    recipe["train"]["dataset"]["breakdown"] = breakdown.of(folder, number)
    python = train_job.tool_python("rfdetr-seg", tools_dir)
    tmp = folder / "models" / ".brought_in.pt"
    tmp.parent.mkdir(exist_ok=True)
    try:
        r = subprocess.run([python, "-m", "app.train.bring_in_weights", str(got["best"]), str(tmp), json.dumps(recipe["arch"])],
                           cwd=REPO, capture_output=True, text=True, env={**os.environ, **ORT_OFF, "URCHIN_TOOLS_DIR": str(tools_dir)})
        if r.returncode:
            raise BringInError("The weights could not be read: " + (r.stderr.strip().splitlines() or ["no message"])[-1])
        kind = (r.stdout.split() or [""])[-1]
        if kind not in ("regular", "ema"):
            raise BringInError("The weights step did not say whether these are the plain or the averaged weights.")
        recipe["train"]["brought_in"]["weights_kind"] = kind
        mdir = models.create(folder, key, recipe)
        (mdir / "checkpoints").mkdir(exist_ok=True)
        (mdir / "train.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows_of(got["rounds"], won_plain(got, kind))))
        (mdir / "rounds.jsonl").write_text("".join(json.dumps(x) + "\n" for x in got["rounds"]))
        os.replace(tmp, mdir / "checkpoints" / "best.pt")
    finally:
        tmp.unlink(missing_ok=True)
    return mdir


def already(folder: Path, weights_sha: str) -> str:
    """The model made of these very weights: another run on the same dataset, or this run further on, is another model."""
    for mid in models.list_ids(folder):
        try:
            if models.read_recipe(models.root(folder) / mid)["train"].get("brought_in", {}).get("weights_sha256") == weights_sha:
                return mid
        except (models.ModelError, KeyError):
            continue
    return ""


def busy(data_dir: Path) -> bool:
    db = Path(data_dir) / "jobs" / "jobs.sqlite"
    if not db.is_file():
        return False
    with sqlite3.connect(db.as_uri() + "?mode=ro", uri=True) as conn:
        return bool(conn.execute("SELECT 1 FROM jobs WHERE state IN (?, ?, ?) LIMIT 1", ("queued", *ACTIVE)).fetchone())


def bring(run: Path, folder: Path, tools_dir, unfinished: bool = False) -> tuple[dict, Path]:
    got = read_run(run)
    if not got["result"] and not unfinished:
        raise BringInError(f"This run has not ended: {run / 'result.json'} is not there. If it was stopped for good, add --unfinished "
                           "(it takes stage 1's best weights).")
    if mid := already(folder, got["best_sha"]):
        raise BringInError(f"This run is in the project already: {mid}.")
    if busy(folder.parents[1]):
        raise BringInError("A job is running or waiting in the app: try again when it is done.")
    train_job.tool_python("rfdetr-seg", tools_dir)          # before anything is written
    made = bring_dataset(folder, got)
    check_counts(folder, made["number"], got["manifest"])
    return made, bring_model(folder, got, made["number"], tools_dir)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run", type=Path)
    ap.add_argument("--project", required=True)
    ap.add_argument("--config", type=Path, default=config.DEFAULT_PATH)
    ap.add_argument("--unfinished", action="store_true", help="the run was stopped for good before its end")
    a = ap.parse_args()
    cfg = config.load(a.config)
    folder = Path(cfg.data_dir or "") / "projects" / a.project
    if cfg.problems or not (folder / "state.sqlite").is_file():
        print("; ".join(cfg.problems) or f"No project {a.project} in {cfg.data_dir}.", file=sys.stderr)
        return 2
    try:
        made, mdir = bring(a.run.expanduser().resolve(), folder, cfg.tools_dir, a.unfinished)
    except (BringInError, versions.FreezeError, ValueError) as e:
        print(e, file=sys.stderr)
        return 1
    m = made["manifest"]
    print(f"{m.get('dataset_id') or 'version ' + str(made['number'])}: {len(m['frames'])} stills; model {mdir.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
