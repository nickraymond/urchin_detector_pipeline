"""A result set from a labeled project (Build 4, SI bite 3; D162, D163; the request doc's "Result sets").

    annotations, manifest, left_out = build(project / "export", records, source="auto_label", generator={...},
                                            produced_by="nick@macbook")
    files = write(out_folder, annotations)       # annotations.coco.json; `files` is call 5's list

It starts from what the app already exports (`export/detector_coco.json` and `export/frame_metrics.csv`: boxes,
outlines, scores, each frame's source file and time) and from Import's records (`nereus_import.json`: which
local file is which media item). It adds what the dashboard needs to draw the labels on its own copy of the
media: `media_id` on every image, `frame_index` and `time_s` on a video's frames, and the manifest in `info`.
Frames whose source did not come through Import are left out and counted. Nothing is uploaded here.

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


def frame_sources(export: Path) -> dict[str, dict]:
    """frame file name -> {"source": the file it came from, "timestamp_ms": int or None}."""
    rows = csv.DictReader(_load(export / "frame_metrics.csv", "The export's frame list").splitlines())
    return {r["frame"]: {"source": r.get("source") or "",
                         "timestamp_ms": int(r["timestamp_ms"]) if (r.get("timestamp_ms") or "").strip() else None}
            for r in rows}


def media_by_file(records: list[dict]) -> tuple[str, dict[str, dict]]:
    """(org_id, local file name -> the media item's facts) from one or more Import records of one customer."""
    orgs = {r.get("org_id") for r in records}
    if len(orgs) != 1 or not isinstance(next(iter(orgs)), str):
        raise ResultSetError("The imported media belong to no customer or to more than one. A result set covers "
                             "one customer: publish from a project that holds one customer's imports.")
    files: dict[str, dict] = {}
    for r in records:
        for name, facts in (r.get("files") or {}).items():
            if isinstance(facts, dict) and isinstance(facts.get("media_id"), str) and ID.fullmatch(facts["media_id"]):
                files[name] = facts
    return orgs.pop(), files


def _frame_place(facts: dict, timestamp_ms: int, frame: str) -> dict:
    fps, count = facts.get("fps"), facts.get("frame_count")
    if not isinstance(fps, (int, float)) or isinstance(fps, bool) or fps <= 0 or not isinstance(count, int) or count < 1:
        raise ResultSetError(f"{frame} comes from video {facts['media_id']}, whose frame rate and frame count the "
                             "dashboard did not list. Without them a frame cannot be placed in the player.")
    index = round(timestamp_ms / 1000 * fps)
    if not 0 <= index < count:
        raise ResultSetError(f"{frame} is at {timestamp_ms} ms, outside video {facts['media_id']} "
                             f"({count} frames at {fps} per second). Was the video replaced after the import?")
    return {"frame_index": index, "time_s": round(index / fps, 6)}


def build(export: Path, records: list[dict], *, source: str, generator: dict, produced_by: str,
          model_version: str = "", review: str | None = None, produced_at: str | None = None) -> tuple[dict, dict, list[str]]:
    """Returns (annotations.coco.json as a dict, the manifest, the frames left out because their source was not
    imported from the dashboard)."""
    if source not in SOURCES:
        raise ResultSetError(f"source must be one of {', '.join(SOURCES)}, not {source!r}.")
    if review not in (None, *REVIEWS):
        raise ResultSetError(f"review must be one of {', '.join(REVIEWS)}, not {review!r}.")
    try:
        coco = json.loads(_load(export / "detector_coco.json", "The export's label file"))
        images, annotations, categories = coco["images"], coco["annotations"], coco["categories"]
    except (ValueError, KeyError, TypeError):
        raise ResultSetError("The export's label file is damaged. Create the dataset again, then publish.") from None
    org_id, media = media_by_file(records)
    sources = frame_sources(export)
    class_ids = {c["id"] for c in categories}
    out_images, new_id, left_out, all_checked = [], {}, [], True
    for im in images:
        where = sources.get(im["file_name"])
        facts = media.get(Path(where["source"]).name) if where else None
        if facts is None:
            left_out.append(im["file_name"])
            continue
        row = {"id": len(out_images) + 1, "file_name": im["file_name"], "width": im["width"], "height": im["height"],
               "media_id": facts["media_id"]}
        if facts.get("kind") == "video":
            if where["timestamp_ms"] is None:
                raise ResultSetError(f"{im['file_name']} comes from a video but has no time in the export.")
            row.update(_frame_place(facts, where["timestamp_ms"], im["file_name"]))
        new_id[im["id"]] = row["id"]
        all_checked = all_checked and class_ids <= set(im.get("checked_classes") or [])
        out_images.append(row)
    if not out_images:
        raise ResultSetError("None of this project's labeled frames came from the dashboard, so there is nothing "
                             "to publish. Import media from Nereus first.")
    out_annotations = []
    for a in annotations:
        if a["image_id"] not in new_id:
            continue
        score = a.get("score")
        out_annotations.append({
            "id": len(out_annotations) + 1, "image_id": new_id[a["image_id"]], "category_id": a["category_id"],
            "bbox": a["bbox"], "area": a["area"], "segmentation": a["segmentation"], "iscrowd": a.get("iscrowd", 0),
            # an object a person drew has no model score: it counts as certain, and says so
            "score": 1.0 if score is None else max(0.0, min(1.0, float(score))),
            "added_by_hand": bool(a.get("added_by_hand")),
            **({"track_id": a["track_id"]} if a.get("track_id") is not None else {})})
    manifest = {
        "source": source, "generator": generator, "model_version": model_version,
        "classes": [{"id": c["id"], "name": c["name"]} for c in categories],
        "produced_at": produced_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "produced_by": produced_by, "review": review or ("full" if all_checked else "spot_checked"),
        "media_ids": sorted({im["media_id"] for im in out_images})}
    doc = {"info": {**manifest, "org_id": org_id}, "images": out_images, "annotations": out_annotations,
           "categories": [{"id": c["id"], "name": c["name"]} for c in categories]}
    return doc, manifest, left_out


def write(out: Path, annotations: dict) -> list[dict]:
    """Write annotations.coco.json into `out`. Returns call 5's `files` list: name, bytes, sha256, content_type."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(annotations, separators=(",", ":")).encode()
    (out / MAIN).write_bytes(raw)
    return [{"name": MAIN, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest(), "content_type": "application/json"}]
