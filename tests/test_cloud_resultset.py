"""Build 4, SI bite 3: the result-set writer (app/cloud/resultset.py) on a hand-made export folder. No image."""

import json

import pytest

from app.cloud import convert, resultset
from app.cloud.client import Client, CloudError
from app.cloud.standin import StandIn

HEAD = "frame,source,timestamp_ms,split,split_ok,seg_mask,checked_classes\n"
GEN = {"owl": "owlv2", "sam": "sam3", "rules": "v2"}


def export(tmp_path, rows, images, annotations):
    d = tmp_path / "export"
    d.mkdir()
    (d / "frame_metrics.csv").write_text(HEAD + "".join(f"{f},{src},{ts},train,,m.png,1 2\n" for f, src, ts in rows))
    (d / "detector_coco.json").write_text(json.dumps({
        "info": {}, "images": images, "annotations": annotations,
        "categories": [{"id": 1, "name": "ship", "supercategory": "object"}, {"id": 2, "name": "ferry", "supercategory": "object"}]}))
    return d


def ann(i, image_id, score=0.8, **more):
    return {"id": i, "image_id": image_id, "category_id": 1, "bbox": [1, 2, 30, 40], "area": 900,
            "segmentation": [[1, 2, 31, 2, 31, 42]], "iscrowd": 0, "score": score, "added_by_hand": False, **more}


def img(i, name, checked=(1, 2)):
    return {"id": i, "file_name": name, "width": 640, "height": 480, "seg_mask": "m.png", "split": "train",
            "checked_classes": list(checked)}


RECORD = {"org_id": "org_A", "files": {
    "med_still.jpg": {"media_id": "med_still", "kind": "image"},
    "43291.jpg": {"media_id": "43291", "kind": "image"},
    "med_clip.mp4": {"media_id": "med_clip", "kind": "video", "fps": 30.0, "frame_count": 90}}, "failed": {}}


def test_stills_and_video_frames_get_media_ids_and_frame_places(tmp_path):
    d = export(tmp_path,
               [("a.jpg", "/imports/x/med_still.jpg", ""), ("b.jpg", "/imports/x/43291.jpg", ""),
                ("c.jpg", "/imports/x/med_clip.mp4", "1500"), ("local.jpg", "/Volumes/SSD/GX010001.MP4", "2000")],
               [img(1, "a.jpg"), img(2, "b.jpg"), img(3, "c.jpg"), img(4, "local.jpg")],
               [ann(1, 1), ann(2, 3, score=None, added_by_hand=True), ann(3, 4), ann(4, 2, score=1.7)])
    doc, manifest, left_out = resultset.build(d, [RECORD], source="auto_label", generator=GEN,
                                              produced_by="tester@laptop", produced_at="2026-12-14T07:00:00Z")
    assert left_out == ["local.jpg"]
    assert [(i["media_id"], i.get("frame_index"), i.get("time_s")) for i in doc["images"]] == [
        ("med_still", None, None), ("43291", None, None), ("med_clip", 45, 1.5)]
    assert [(a["image_id"], a["score"], a["added_by_hand"]) for a in doc["annotations"]] == [
        (1, 0.8, False), (3, 1.0, True), (2, 1.0, False)]
    assert manifest["media_ids"] == ["43291", "med_clip", "med_still"] and manifest["review"] == "full"
    assert manifest["classes"] == [{"id": 1, "name": "ship"}, {"id": 2, "name": "ferry"}]
    assert doc["info"]["source"] == "auto_label" and doc["info"]["org_id"] == "org_A"
    files = resultset.write(tmp_path / "out", doc)
    raw = (tmp_path / "out" / "annotations.coco.json").read_bytes()
    assert files == [{"name": "annotations.coco.json", "bytes": len(raw), "sha256": convert.fetch.file_sha256(
        tmp_path / "out" / "annotations.coco.json"), "content_type": "application/json"}]


def test_review_is_spot_checked_when_a_class_was_not_checked_everywhere(tmp_path):
    d = export(tmp_path, [("a.jpg", "/i/med_still.jpg", "")], [img(1, "a.jpg", checked=(1,))], [ann(1, 1)])
    assert resultset.build(d, [RECORD], source="model", generator={}, produced_by="t")[1]["review"] == "spot_checked"
    assert resultset.build(d, [RECORD], source="model", generator={}, produced_by="t", review="none")[1]["review"] == "none"


@pytest.mark.parametrize("rows,records,words", [
    ([("a.jpg", "/local/x.jpg", "")], [RECORD], "Import media from Nereus first"),
    ([("a.jpg", "/i/med_clip.mp4", "9000")], [RECORD], "outside video"),
    ([("a.jpg", "/i/med_clip.mp4", "100")], [{"org_id": "org_A", "files": {"med_clip.mp4": {"media_id": "med_clip", "kind": "video", "fps": None}}}], "frame rate and frame count"),
    ([("a.jpg", "/i/med_still.jpg", "")], [RECORD, {"org_id": "org_B", "files": {}}], "one customer"),
])
def test_what_cannot_be_published_says_why(tmp_path, rows, records, words):
    d = export(tmp_path, rows, [img(1, "a.jpg")], [ann(1, 1)])
    with pytest.raises(resultset.ResultSetError) as e:
        resultset.build(d, records, source="auto_label", generator=GEN, produced_by="t")
    assert words in str(e.value)


def test_a_missing_export_and_a_wrong_source_are_refused(tmp_path):
    with pytest.raises(resultset.ResultSetError) as e:
        resultset.build(tmp_path / "export", [RECORD], source="auto_label", generator=GEN, produced_by="t")
    assert "Create the dataset first" in str(e.value)
    with pytest.raises(resultset.ResultSetError):
        resultset.build(tmp_path, [RECORD], source="owl", generator=GEN, produced_by="t")


def test_the_stand_in_takes_the_set_the_writer_makes(tmp_path):
    server = StandIn("k").start()
    try:
        org = server.state.add_org("Bay team")
        media_id = server.state.add_media(org, b"\xff\xd8\xffjpeg", camera_id="c1")
        record = {"org_id": org, "files": {media_id + ".jpg": {"media_id": media_id, "kind": "image"}}}
        d = export(tmp_path, [("a.jpg", f"/i/{media_id}.jpg", "")], [img(1, "a.jpg")], [ann(1, 1)])
        doc, manifest, _ = resultset.build(d, [record], source="auto_label", generator=GEN, produced_by="t")
        files = resultset.write(tmp_path / "out", doc)
        client = Client(server.url, "k", timeout=5)
        made = client.create_result_set(org, manifest, files, idempotency_key="run-1")
        assert made["state"] == "uploading" and [u["name"] for u in made["uploads"]] == ["annotations.coco.json"]
    finally:
        server.stop()


def test_a_crash_in_a_renewal_is_seen_not_swallowed():
    def boom():
        raise RuntimeError("no network stack")
    with convert.Renewer(boom, every_s=0.01) as claim:
        import time
        time.sleep(0.2)
        with pytest.raises(CloudError) as e:
            claim.check()
    assert e.value.code == "renew_failed"
