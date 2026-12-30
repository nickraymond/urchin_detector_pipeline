"""Several datasets as one training set (D203; Nick, 2026-12-21: "I just want to try to train a model with the existing
data sets combined").

Train on the phone lets a person tick more than one dataset (s-001, s-002, ...), from any project of the data folder.
They are frozen into one new version of the project that holds the newest of them, in the same layout as a Create
dataset version (app/datasets/versions.py), so training reads it like any other:

- a still in more than one of them (same picture, by content hash) is taken once, from the newest dataset, with that
  dataset's labels and split (its review is the latest);
- a dive keeps one split: the newest dataset's that holds the dive in one part (QC PR 340: a dive in valid in one
  dataset and in train in another would otherwise put the same dive in both), whatever each dataset calls its groups: the
  dive is the one Add media finds (usefor.dive), else the video. A dataset split by time follows a newer one the same
  way, and keeps each other still's own split (D226);
- a video the newer dataset cuts into stretches (Add media's Cut, D220) keeps that cut: an older dataset's still takes the
  part of the stretch it lies in, and one in a gap, or one that would leave Test or go from Train to Test, is left out,
  so no near-identical stills end up on both sides;
- two different pictures with the same file name are kept apart by the dataset ID in front of the later one's name;
- every dataset must have the same classes (same IDs and names), else nothing is written;
- outside data (Urchinbot) is not combined.

The new version gets the next dataset ID and the name "s-001 + s-002 + ...", so it shows in the Datasets table. The
same datasets combined again give the same content: that version is reused, nothing is written. Nothing here changes
or removes the datasets it reads.
"""

from __future__ import annotations

import bisect
import csv
import io
import json
import os
import shutil
from datetime import datetime
from pathlib import Path

from app.annotate import usefor
from app.datasets import benchmark, versions
from app.datasets.versions import FreezeError, _copy_once, _counts, _sha, content_hash, sha256_file
from app.export.splits import BY_TIME, SPLITS, _when


def _classes(m: dict) -> list[tuple]:
    return sorted((c["id"], c["name"], c.get("kind")) for c in m["classes"])


def _ms(row: dict) -> int | None:
    ms = str(row.get("timestamp_ms") or "")
    return int(float(ms)) if ms else None


def _where(f: dict, row: dict) -> tuple:
    """A still's place in its video, for ordering."""
    return _when({"file": f["file"], "timestamp_ms": _ms(row)})[:2]


def dive_of(f: dict, row: dict) -> str:
    """The still's dive, as the Dataset page has it (split.view)."""
    src = f.get("source") or ""
    return (usefor.dive(src) or benchmark.source(src, _ms(row))[0]) if src else f["group"]


def _timed(m: dict, f: dict) -> bool:
    """A still placed by its time in the video. A combined dataset that is partly split by time holds whole dives too."""
    return m.get("grouped_by") == BY_TIME and f["group"].endswith(f" [{f['split']}]")


def _beside(laid: list[tuple], at: tuple, was: str) -> tuple[str, str] | None:
    """The (split, group) an older dataset's still takes in a video a newer one holds: `laid` = that one's stills in
    order, [(place, split, group)]. None: it lies in a gap, or would leave Test, or go from Train to Test."""
    i = bisect.bisect_left(laid, (at,))
    near = [x[1:] for x in laid[max(0, i - 1):i + 1]]
    if len({x[1] for x in laid}) == 1:             # not cut there
        return near[0]
    now = near[0][0]
    if any(split != now for split, _ in near) or (was == "test" and now != "test") or (was == "train" and now == "test"):
        return None
    return near[0]


def plan(dest: Path, picks: list[tuple[Path, int]], dataset_id: str = "") -> dict:
    """Work out the combined version of `picks` [(project folder, version number)], oldest dataset first, without
    writing anything. Returns {"manifest", "coco" (bytes), "metrics" (bytes), "files": [(src image, image name)],
    "masks": [(src mask, name)], "classes_json": src path, "same_as": N | None, "repeats": n, "left_out": n (in a newer dataset's gap)}."""
    if len(picks) < 2:
        raise FreezeError("Tick two or more datasets to combine.")
    loaded = []
    for folder, number in picks:
        vdir = versions.root(folder) / f"v{int(number)}"
        try:
            m = json.loads((vdir / "manifest.json").read_text())
            coco = json.loads((vdir / "detector_coco.json").read_text())
            with (vdir / "frame_metrics.csv").open(newline="") as fh:
                reader = csv.DictReader(fh)
                head, rows = list(reader.fieldnames or []), list(reader)
        except (OSError, ValueError) as e:
            raise FreezeError(f"Dataset {Path(folder).name} v{number} cannot be read ({e}).") from None
        if m.get("outside"):
            raise FreezeError(f"{m.get('dataset_id') or m['name']} holds outside data, which is not combined.")
        loaded.append((Path(folder), vdir, m, coco, head, rows))
    want = _classes(loaded[-1][2])
    for _, _, m, *_ in loaded:
        if _classes(m) != want:
            raise FreezeError(f"{m.get('dataset_id') or m['name']} has other classes than "
                              f"{loaded[-1][2].get('dataset_id') or loaded[-1][2]['name']}: only datasets of the same "
                              "class set are combined.")
    seen_image: set[str] = set()
    names: dict[str, str] = {}          # file name -> image it stands for
    frames, files, masks, images, annotations, rows_out, head_all = [], [], [], [], [], [], []
    repeats = left_out = 0
    laid: dict[str, list[tuple]] = {}     # a video's stills as the newer datasets place them
    newer: dict[str, set[str]] = {}       # a dive's splits in the newest dataset so far that holds it, not by time (QC PR 340, D226)
    try:                                 # benchmark.json: Test here too, also from a dataset older than it
        kept_back = [benchmark.held(Path(dest).parents[1], rows) for *_, rows in loaded]
    except benchmark.BenchmarkError as e:
        raise FreezeError(str(e)) from None
    for (folder, vdir, m, coco, head, rows), held in zip(reversed(loaded), reversed(kept_back)):     # newest first: its stills win
        tag = m.get("dataset_id") or f"v{m['number']}"
        by_name = {i["file_name"]: i for i in coco["images"]}
        anns: dict[int, list[dict]] = {}
        for a in coco["annotations"]:
            anns.setdefault(a["image_id"], []).append(a)
        row_of = {r["frame"]: r for r in rows}
        head_all += [h for h in head if h not in head_all]
        mine: list[tuple] = []
        whole: dict[str, set[str]] = {}
        for f in m["frames"]:
            if not _timed(m, f) and f["file"] not in held:
                whole.setdefault(dive_of(f, row_of.get(f["file"], {})), set()).add(f["split"])
        for f in m["frames"]:
            if f["image"] in seen_image:
                repeats += 1
                continue
            seen_image.add(f["image"])
            new = dict(f)
            place = _where(f, row_of.get(f["file"], {}))
            timed, dive = _timed(m, f), dive_of(f, row_of.get(f["file"], {}))
            if len(newer.get(dive, ())) == 1:        # one that the newer dataset spreads over parts goes by its videos, below
                (new["split"],) = newer[dive]
                if new["split"] != f["split"] or timed:
                    new["group"] = dive
            if laid.get(f.get("source")) and f["file"] not in held:
                beside = _beside(laid[f["source"]], place, f["split"])
                if beside is None:
                    left_out += 1
                    continue
                new["split"], new["group"] = beside
            if f["file"] in names:                   # another picture with this name: keep both
                new["file"] = f"{tag}-{f['file']}"
            if new["seg_mask"]:
                new["seg_mask"] = f"{tag}-{f['seg_mask']}" if any(x["seg_mask"] == f["seg_mask"] for x in frames) \
                    else f["seg_mask"]
            names[new["file"]] = f["image"]
            if f["file"] in held:
                new["split"], new["group"] = "test", held[f["file"]]
            frames.append(new)
            if f.get("source") and not timed:
                mine.append((f["source"], (place, new["split"], new["group"])))
            files.append((versions.root(folder) / "images" / f["image"], f["image"]))
            if f["seg_mask"]:
                masks.append((vdir / "seg_masks" / f["seg_mask"], new["seg_mask"]))
            img = by_name.get(f["file"])
            if img is not None:
                iid = len(images) + 1
                images.append({**img, "id": iid, "file_name": new["file"], "split": new["split"]})
                for a in anns.get(img["id"], []):
                    annotations.append({**a, "id": len(annotations) + 1, "image_id": iid})
            r = row_of.get(f["file"])
            if r is not None:
                rows_out.append({**r, "frame": new["file"], "seg_mask": new["seg_mask"], "split": new["split"]})
        for d, s in whole.items():
            newer.setdefault(d, s)
        for source, x in mine:
            laid.setdefault(source, []).append(x)
        for x in laid.values():
            x.sort()
    newest = loaded[-1]
    coco = {k: v for k, v in newest[3].items() if k not in ("images", "annotations")}
    coco["images"], coco["annotations"] = images, annotations
    coco_bytes = json.dumps(coco, separators=(",", ":")).encode()
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=head_all, restval="")
    w.writeheader()
    w.writerows(rows_out)
    metrics_bytes = buf.getvalue().encode()
    groups: dict[tuple[str, str], list[str]] = {}
    for f in frames:
        groups.setdefault((f["group"], f["split"]), []).append(f["file"])
    by_frame = {f["file"]: f["split"] for f in frames}
    classes = newest[2]["classes"]
    classes_json = newest[1] / "seg_masks" / "classes.json"
    have = versions.list_versions(dest)
    prev = have[-1] if have else None
    tags = [m.get("dataset_id") or f"{folder.name} v{m['number']}" for folder, _, m, *_ in loaded]
    manifest = {
        "number": (prev["number"] + 1) if prev else 1, "name": " + ".join(tags)[:versions.NAME_MAX],
        "created": datetime.now().isoformat(timespec="seconds"), "previous": prev["number"] if prev else None,
        "export": {}, "videos": sorted({v for _, _, m, *_ in loaded for v in m.get("videos") or []}),
        # QC PR 340: a dataset split by time (fewer than 3 dives) brings its "scores may read high" warning along
        "grouped_by": BY_TIME if any(m.get("grouped_by") == BY_TIME for _, _, m, *_ in loaded)
        else newest[2].get("grouped_by"),
        "split_warning": " ".join(f"{m.get('dataset_id') or m['name']}: {m['split_warning']}"
                                  for _, _, m, *_ in loaded if m.get("split_warning")) or None,
        "classes": classes,
        "files": {"detector_coco.json": _sha(coco_bytes), "frame_metrics.csv": _sha(metrics_bytes),
                  "seg_masks/classes.json": sha256_file(classes_json),
                  **{f"seg_masks/{name}": sha256_file(src) for src, name in masks}},
        "frames": frames,
        "groups": [{"group": g, "split": s, "frames": fs, "carried": "combined"} for (g, s), fs in groups.items()],
        "outside": [], "counts": _counts(coco, by_frame, {c["id"]: c["name"] for c in classes}),
        "combined_from": [{"project": folder.name, "number": m["number"], "dataset_id": m.get("dataset_id", "")}
                          for folder, _, m, *_ in loaded]}
    if dataset_id:
        manifest["dataset_id"] = dataset_id
    manifest["hash"] = content_hash(manifest)
    same = next((v["number"] for v in reversed(have) if v.get("hash") == manifest["hash"]), None)
    return {"manifest": manifest, "coco": coco_bytes, "metrics": metrics_bytes, "files": files, "masks": masks,
            "classes_json": classes_json, "same_as": same, "repeats": repeats, "left_out": left_out}


def combine(dest: Path, picks: list[tuple[Path, int]], dataset_id: str = "") -> dict:
    """Freeze the combined version into `dest` (a project folder). Returns {"number", "new", "manifest", "repeats"}."""
    dest = Path(dest)
    p = plan(dest, picks, dataset_id)
    m = p["manifest"]
    if p["same_as"] is not None:
        return {"number": p["same_as"], "new": False, "manifest": m, "repeats": p["repeats"]}
    top = versions.root(dest)
    (top / "images").mkdir(parents=True, exist_ok=True)
    for stale in top.glob("v*.new"):
        shutil.rmtree(stale)
    new, final = top / f"v{m['number']}.new", top / f"v{m['number']}"
    if final.exists():
        raise FreezeError(f"{final} already exists without a manifest: move it aside first.")
    (new / "seg_masks").mkdir(parents=True)
    (new / "splits").mkdir()
    for src, name in p["files"]:
        if not src.is_file():
            raise FreezeError(f"{src} is missing: that dataset is damaged.")
        _copy_once(src, top / "images" / name)
    for src, name in p["masks"]:
        shutil.copyfile(src, new / "seg_masks" / name)
    shutil.copyfile(p["classes_json"], new / "seg_masks" / "classes.json")
    (new / "detector_coco.json").write_bytes(p["coco"])
    (new / "frame_metrics.csv").write_bytes(p["metrics"])
    for s in SPLITS:
        (new / "splits" / f"{s}.txt").write_text("".join(f"{f['file']}\n" for f in m["frames"] if f["split"] == s))
    for rel, want in m["files"].items():
        if sha256_file(new / rel) != want:
            raise FreezeError(f"{rel} changed while combining: try again.")
    (new / "manifest.json").write_text(json.dumps(m, indent=1) + "\n")
    os.replace(new, final)
    return {"number": m["number"], "new": True, "manifest": m, "repeats": p["repeats"]}
