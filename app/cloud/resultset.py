"""A result set from a labeled project (Build 4, SI bite 3; D162, D163, D170; the request doc's "Result sets").

    labels = from_export(project / "export")                # reviewed: the frames accepted on the Review page
    labels = rawlabels.from_project(folder, conn, classes)  # or unreviewed OWL and SAM labels (app/export/rawlabels.py)
    records = load_records([import_folder, ...])            # Import's nereus_import.json, with its folder
    annotations, manifest, left_out = build(labels, records, source="auto_label", review="none",
                                            generator={"owl": ..., "sam": ..., "rules": ...}, produced_by="Nereus labeling machine")
    files = write(out_folder, annotations)                  # annotations.coco.json; `files` is call 5's list

It adds what the dashboard needs to draw the labels on its own copy of the media: `media_id` on every image,
`frame_index` and `time_s` on a video's frames, and the manifest in `info`. A frame belongs to a media item when
its source file is that item's file inside an Import folder (the whole path, not just the name). Frames whose
source did not come through Import are left out and counted. Nothing is uploaded here.

`review` is never guessed upward: unreviewed labels can only be published as "none", accepted frames as
"spot_checked" unless the person publishing says "full".

Standard library only.
"""

from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from app.cloud.client import ID

MAIN = "annotations.coco.json"
SOURCES = ("auto_label", "model", "edge")
REVIEWS = ("none", "spot_checked", "full")


class ResultSetError(Exception):
    """The project cannot be published as it stands; the message says what to do."""


def _load(path: Path, what: str):
    try:
        return path.read_text()
    except OSError:
        raise ResultSetError(f"{what} is missing ({path}). Create the dataset first (Dataset page), then publish.") from None


GENERATOR_KEYS = {"auto_label": ("owl", "sam", "rules"), "model": ("id", "architecture", "quantized"),
                  "edge": ("id", "architecture", "quantized", "device_type", "device_id", "firmware")}
RECORD = "nereus_import.json"
BAD = (KeyError, TypeError, ValueError, AttributeError, IndexError)


def from_export(export: Path) -> dict:
    """The app's dataset export as labels: {"coco", "sources", "reviewed": True}. `sources` maps a frame file name
    to {"source": the file it came from, "timestamp_ms": int or None}."""
    try:
        rows = csv.DictReader(_load(export / "frame_metrics.csv", "The export's frame list").splitlines())
        sources = {r["frame"]: {"source": r.get("source") or "",
                                "timestamp_ms": int(r["timestamp_ms"]) if (r.get("timestamp_ms") or "").strip() else None}
                   for r in rows}
        coco = json.loads(_load(export / "detector_coco.json", "The export's label file"))
    except BAD:
        raise ResultSetError("The export's files are damaged. Create the dataset again, then publish.") from None
    return {"coco": coco, "sources": sources, "reviewed": True}


def load_records(folders: list[Path]) -> list[dict]:
    """Import's record from each folder, with the folder it describes: [{"folder", "org_id", "files"}]."""
    out = []
    for folder in folders:
        try:
            record = json.loads(_load(Path(folder) / RECORD, "An Import folder's record"))
            out.append({"folder": Path(folder), "org_id": record["org_id"], "files": dict(record["files"])})
        except BAD:
            raise ResultSetError(f"The Import record in {folder} is damaged. Run the import again.") from None
    return out


def media_by_path(records: list[dict]) -> tuple[str, dict[Path, dict]]:
    """(org_id, resolved local path -> the media item's facts) from the Import records of one customer. The whole
    path decides: two folders may each hold a `43291.jpg` (camera media ids are row numbers; QC PR 303)."""
    orgs = {r.get("org_id") for r in records}
    if len(orgs) != 1 or not isinstance(next(iter(orgs)), str):
        raise ResultSetError("The imported media belong to no customer or to more than one. A result set covers "
                             "one customer: publish from a project that holds one customer's imports.")
    files: dict[Path, dict] = {}
    for r in records:
        for name, facts in (r.get("files") or {}).items():
            if (isinstance(name, str) and Path(name).name == name and isinstance(facts, dict)
                    and isinstance(facts.get("media_id"), str) and ID.fullmatch(facts["media_id"])):
                files[(Path(r["folder"]) / name).resolve()] = facts
    return orgs.pop(), files


def check_manifest_inputs(source: str, review: str, generator: dict, model_version: str, produced_by: str,
                          reviewed: bool) -> None:
    if source not in SOURCES:
        raise ResultSetError(f"source must be one of {', '.join(SOURCES)}, not {source!r}.")
    if review not in REVIEWS:
        raise ResultSetError(f"review must be one of {', '.join(REVIEWS)}, not {review!r}.")
    if not reviewed and (source != "auto_label" or review != "none"):
        raise ResultSetError("Labels nobody accepted can only be published as auto-labels with review \"none\". "
                             "Accept the frames on the Review page to publish them as reviewed.")
    missing = [k for k in GENERATOR_KEYS[source] if not isinstance(generator, dict) or generator.get(k) in (None, "")]
    if missing:
        raise ResultSetError(f"The generator of a {source} result set must say {', '.join(GENERATOR_KEYS[source])}; "
                             f"missing: {', '.join(missing)}.")
    if source != "auto_label" and not (isinstance(model_version, str) and model_version.strip()):
        raise ResultSetError(f"A {source} result set needs model_version: the model's id and training date.")
    if not (isinstance(produced_by, str) and produced_by.strip()):
        raise ResultSetError("produced_by must say what made the set (a generic label, never a login or host name).")


def _frame_place(facts: dict, timestamp_ms: int, frame: str) -> dict:
    fps, count = facts.get("fps"), facts.get("frame_count")
    if not isinstance(fps, (int, float)) or isinstance(fps, bool) or fps <= 0 or not isinstance(count, int) or count < 1:
        raise ResultSetError(f"{frame} comes from video {facts['media_id']}, whose frame rate and frame count the "
                             "dashboard did not list. Without them a frame cannot be placed in the player.")
    index = round(timestamp_ms / 1000 * fps)
    if not 0 <= index < count:
        raise ResultSetError(f"{frame} is at {timestamp_ms} ms, outside video {facts['media_id']} "
                             f"({count} frames at {fps} per second). Was the video replaced after the import?")
    if facts.get("fps_assumed"):        # a camera's raw stream, timed at a nominal rate (D176): the frame number
        return {"frame_index": index}   # is exact, a time in seconds would be a guess, so none is given
    return {"frame_index": index, "time_s": round(index / fps, 6)}


def build(labels: dict, records: list[dict], *, source: str, review: str, generator: dict, produced_by: str,
          model_version: str = "", produced_at: str | None = None) -> tuple[dict, dict, list[str]]:
    """Returns (annotations.coco.json as a dict, the manifest, the frames left out because their source was not
    imported from the dashboard). `labels` comes from from_export or rawlabels.from_project."""
    check_manifest_inputs(source, review, generator, model_version, produced_by, bool(labels.get("reviewed")))
    org_id, media = media_by_path(records)
    try:
        return _build(labels["coco"], labels["sources"], org_id, media, {
            "source": source, "generator": generator, "model_version": model_version,
            "produced_at": produced_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "produced_by": produced_by, "review": review})
    except BAD as e:
        raise ResultSetError(f"The label file is not in the shape the exporter writes ({type(e).__name__}: {e}). "
                             "Create the dataset again, then publish.") from None


def _build(coco: dict, sources: dict, org_id: str, media: dict, head: dict) -> tuple[dict, dict, list[str]]:
    categories = [{"id": c["id"], "name": c["name"]} for c in coco["categories"]]
    out_images, new_id, left_out = [], {}, []
    for im in coco["images"]:
        where = sources.get(im["file_name"])
        facts = media.get(Path(where["source"]).resolve()) if where and where["source"] else None
        if facts is None:
            left_out.append(im["file_name"])
            continue
        row = {"id": len(out_images) + 1, "file_name": im["file_name"], "width": int(im["width"]),
               "height": int(im["height"]), "media_id": facts["media_id"]}
        if facts.get("kind") == "video":
            if where["timestamp_ms"] is None:
                raise ResultSetError(f"{im['file_name']} comes from a video but has no time in the export.")
            row.update(_frame_place(facts, where["timestamp_ms"], im["file_name"]))
        new_id[im["id"]] = row["id"]
        out_images.append(row)
    if not out_images:
        raise ResultSetError("None of this project's labeled frames came from the dashboard, so there is nothing "
                             "to publish. Import media from Nereus first.")
    class_ids = {c["id"] for c in categories}
    out_annotations = []
    for a in coco["annotations"]:
        if a["image_id"] not in new_id:
            continue
        if a["category_id"] not in class_ids:
            raise KeyError(f"category {a['category_id']}")
        score = a.get("score")
        out_annotations.append({
            "id": len(out_annotations) + 1, "image_id": new_id[a["image_id"]], "category_id": a["category_id"],
            "bbox": [float(v) for v in a["bbox"]], "area": a["area"], "segmentation": a["segmentation"],
            "iscrowd": a.get("iscrowd", 0),
            # an object a person drew has no model score: it counts as certain, and says so
            "score": 1.0 if score is None else max(0.0, min(1.0, float(score))),
            "added_by_hand": bool(a.get("added_by_hand")),
            **({"track_id": a["track_id"]} if a.get("track_id") is not None else {})})
    manifest = {**head, "classes": categories, "media_ids": sorted({im["media_id"] for im in out_images})}
    manifest = {k: manifest[k] for k in ("source", "generator", "model_version", "classes", "produced_at",
                                         "produced_by", "review", "media_ids")}
    doc = {"info": {**manifest, "org_id": org_id}, "images": out_images, "annotations": out_annotations,
           "categories": categories}
    return doc, manifest, left_out


def write(out: Path, annotations: dict) -> list[dict]:
    """Write annotations.coco.json into `out`. Returns call 5's `files` list: name, bytes, sha256, content_type."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(annotations, separators=(",", ":")).encode()
    (out / MAIN).write_bytes(raw)
    return [{"name": MAIN, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest(), "content_type": "application/json"}]
