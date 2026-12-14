"""Unreviewed OWL and SAM labels of a project, in the shape resultset.build takes (Build 4, SI bite 3; D170).

    labels = from_project(folder, conn, class_list)     # {"coco", "sources", "reviewed": False, "untagged": n}

Nick's first SF Bay deliverable is the raw boxes, masks and scores for the dashboard to draw, before anyone has
accepted a frame. This reads every kept frame that has SAM results, whether accepted or not, through the same
functions the Review page and the dataset export use (state.final, the export's outlines), so a published
outline is the one the app shows. Objects with no class yet (untagged urchins) are left out and counted.
Area classes (kelp, rock) are sent as outlines too, one per region.
It lives beside the exporter, not in app/cloud, which imports nothing else from the app. Needs numpy.
"""

from __future__ import annotations

from pathlib import Path

from app.export import writers
from app.review import state
from app.sam import results


def from_project(folder: Path, conn, class_list: list[dict]) -> dict:
    by_id = {c["id"]: c for c in class_list if c["kind"] in ("object", "area")}
    rows = conn.execute("SELECT file, video, timestamp_ms FROM frames WHERE status IN ('kept', 'kept_hand') "
                        "ORDER BY file").fetchall()
    coco = {"images": [], "annotations": [],
            "categories": [{"id": c["id"], "name": c["name"]} for c in by_id.values()]}
    sources, untagged, areas = {}, 0, 0
    for file, video, timestamp_ms in rows:
        if results.read(folder, file) is None:      # no SAM run on it yet: nothing to publish for this frame
            continue
        fin = state.final(folder, conn, file, class_list)
        img_id = len(coco["images"]) + 1
        coco["images"].append({"id": img_id, "file_name": file, "width": fin["width"], "height": fin["height"]})
        sources[file] = {"source": video or "", "timestamp_ms": timestamp_ms}
        rles = {m["mask_id"]: m for u in fin["raw"]["units"].values() for m in u["masks"]}
        for o in fin["objects"]:
            if o["class_id"] not in by_id:
                untagged += o["class_id"] is None
                continue
            x0, y0, x1, y1 = o["box"]
            crop = results.decode_box(rles[o["mask_id"]]["rle"], o["box"])
            coco["annotations"].append({
                "id": len(coco["annotations"]) + 1, "image_id": img_id, "category_id": o["class_id"],
                "bbox": [x0, y0, x1 - x0, y1 - y0], "area": int(o["area"]),
                "segmentation": writers.polygons(crop, x0, y0), "iscrowd": 0, "score": o["score"],
                "added_by_hand": o["added"]})
        # Area classes (kelp, rock): each region SAM found is one outline too, with its class and no score of its
        # own (Nick's Mac test, 2026-12-14: they were dropped without a word).
        for a in fin["areas"]:
            x0, y0, x1, y1 = a["box"]
            m = rles[a["mask_id"]]
            crop = results.decode_box(m["rle"], a["box"])
            coco["annotations"].append({
                "id": len(coco["annotations"]) + 1, "image_id": img_id, "category_id": a["class_id"],
                "bbox": [x0, y0, x1 - x0, y1 - y0], "area": int(a["area"]),
                "segmentation": writers.polygons(crop, x0, y0), "iscrowd": 0, "score": m.get("score"),
                "added_by_hand": False})
            areas += 1
    return {"coco": coco, "sources": sources, "reviewed": False, "untagged": untagged, "areas": areas}
