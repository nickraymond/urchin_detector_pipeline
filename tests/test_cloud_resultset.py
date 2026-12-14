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


FILES = {
    "med_still.jpg": {"media_id": "med_still", "kind": "image"},
    "43291.jpg": {"media_id": "43291", "kind": "image"},
    "med_clip.mp4": {"media_id": "med_clip", "kind": "video", "fps": 30.0, "frame_count": 90}}


def records(tmp_path, files=FILES, org="org_A", name="imp"):
    folder = tmp_path / name
    folder.mkdir(exist_ok=True)
    (folder / "nereus_import.json").write_text(json.dumps({"org_id": org, "files": files, "failed": {}}))
    return resultset.load_records([folder])


def build(d, recs, **kw):
    kw = {"source": "auto_label", "review": "spot_checked", "generator": GEN, "produced_by": "tester@laptop", **kw}
    return resultset.build(resultset.from_export(d), recs, **kw)


def test_stills_and_video_frames_get_media_ids_and_frame_places(tmp_path):
    imp = tmp_path / "imp"
    d = export(tmp_path,
               [("a.jpg", imp / "med_still.jpg", ""), ("b.jpg", imp / "43291.jpg", ""),
                ("c.jpg", imp / "med_clip.mp4", "1500"), ("local.jpg", "/Volumes/SSD/GX010001.MP4", "2000")],
               [img(1, "a.jpg"), img(2, "b.jpg"), img(3, "c.jpg"), img(4, "local.jpg")],
               [ann(1, 1), ann(2, 3, score=None, added_by_hand=True), ann(3, 4), ann(4, 2, score=1.7)])
    doc, manifest, left_out = build(d, records(tmp_path), produced_at="2026-12-14T07:00:00Z")
    assert left_out == ["local.jpg"]
    assert [(i["media_id"], i.get("frame_index"), i.get("time_s")) for i in doc["images"]] == [
        ("med_still", None, None), ("43291", None, None), ("med_clip", 45, 1.5)]
    assert [(a["image_id"], a["score"], a["added_by_hand"]) for a in doc["annotations"]] == [
        (1, 0.8, False), (3, 1.0, True), (2, 1.0, False)]
    assert manifest["media_ids"] == ["43291", "med_clip", "med_still"] and manifest["review"] == "spot_checked"
    assert manifest["classes"] == [{"id": 1, "name": "ship"}, {"id": 2, "name": "ferry"}]
    assert doc["info"]["source"] == "auto_label" and doc["info"]["org_id"] == "org_A"
    files = resultset.write(tmp_path / "out", doc)
    raw = (tmp_path / "out" / "annotations.coco.json").read_bytes()
    assert files == [{"name": "annotations.coco.json", "bytes": len(raw), "sha256": convert.fetch.file_sha256(
        tmp_path / "out" / "annotations.coco.json"), "content_type": "application/json"}]


def test_the_whole_path_decides_which_media_item_a_frame_is(tmp_path):
    """QC PR 303 finding 1: two cameras' row numbers can give the same file name in two Import folders, and a
    local file of that name is no import at all."""
    one = records(tmp_path, {"43291.jpg": {"media_id": "43291", "kind": "image"}}, name="one")
    two = records(tmp_path, {"43291.jpg": {"media_id": "med_other", "kind": "image"}}, name="two")
    (tmp_path / "mine").mkdir()
    d = export(tmp_path, [("a.jpg", tmp_path / "one" / "43291.jpg", ""), ("b.jpg", tmp_path / "two" / "43291.jpg", ""),
                          ("c.jpg", tmp_path / "mine" / "43291.jpg", "")],
               [img(1, "a.jpg"), img(2, "b.jpg"), img(3, "c.jpg")], [ann(1, 1)])
    doc, _, left_out = build(d, one + two)
    assert [i["media_id"] for i in doc["images"]] == ["43291", "med_other"] and left_out == ["c.jpg"]


def test_review_is_never_guessed_upward_and_the_generator_must_be_filled(tmp_path):
    d = export(tmp_path, [("a.jpg", tmp_path / "imp" / "med_still.jpg", "")], [img(1, "a.jpg")], [ann(1, 1)])
    recs = records(tmp_path)
    assert build(d, recs, review="full")[1]["review"] == "full"          # only because the caller said so
    model = {"id": "d-003", "architecture": "yolox-nano", "quantized": False}
    assert build(d, recs, source="model", generator=model, model_version="d-003 2026-12-10")[1]["source"] == "model"
    for kw, words in [({"generator": {}}, "missing: owl, sam, rules"),
                      ({"generator": {"owl": "owlv2", "sam": "", "rules": "v2"}}, "missing: sam"),
                      ({"source": "model", "generator": model}, "needs model_version"),
                      ({"source": "edge", "generator": model, "model_version": "d-003"}, "device_type, device_id, firmware"),
                      ({"review": "checked"}, "review must be"), ({"source": "owl"}, "source must be"),
                      ({"produced_by": " "}, "produced_by")]:
        with pytest.raises(resultset.ResultSetError) as e:
            build(d, recs, **kw)
        assert words in str(e.value), kw
    unreviewed = {**resultset.from_export(d), "reviewed": False}
    with pytest.raises(resultset.ResultSetError) as e:
        resultset.build(unreviewed, recs, source="auto_label", review="spot_checked", generator=GEN, produced_by="t")
    assert "nobody accepted" in str(e.value)
    assert resultset.build(unreviewed, recs, source="auto_label", review="none", generator=GEN,
                           produced_by="t")[1]["review"] == "none"


def test_what_cannot_be_published_says_why(tmp_path):
    imp = tmp_path / "imp"
    cases = [
        ([("a.jpg", "/local/x.jpg", "")], FILES, "Import media from Nereus first"),
        ([("a.jpg", imp / "med_clip.mp4", "9000")], FILES, "outside video"),
        ([("a.jpg", imp / "med_clip.mp4", "")], FILES, "has no time"),
        ([("a.jpg", imp / "med_clip.mp4", "100")], {"med_clip.mp4": {"media_id": "med_clip", "kind": "video", "fps": None}},
         "frame rate and frame count")]
    for n, (rows, files, words) in enumerate(cases):
        sub = tmp_path / f"case{n}"
        sub.mkdir()
        d = export(sub, rows, [img(1, "a.jpg")], [ann(1, 1)])
        with pytest.raises(resultset.ResultSetError) as e:
            build(d, records(tmp_path, files))
        assert words in str(e.value)
    d = export(tmp_path, [("a.jpg", imp / "med_still.jpg", "")], [img(1, "a.jpg")], [ann(1, 1)])
    with pytest.raises(resultset.ResultSetError) as e:
        build(d, records(tmp_path) + records(tmp_path, {}, org="org_B", name="other"))
    assert "one customer" in str(e.value)


def test_damaged_files_are_refused_with_what_to_do_never_a_bare_error(tmp_path):
    """QC PR 303 finding 6."""
    with pytest.raises(resultset.ResultSetError) as e:
        resultset.from_export(tmp_path / "export")
    assert "Create the dataset first" in str(e.value)
    recs = records(tmp_path)
    src = [("a.jpg", tmp_path / "imp" / "med_still.jpg", "")]
    for n, (images, annotations) in enumerate([
            ([{"id": 1, "file_name": "a.jpg"}], [ann(1, 1)]),                     # no size
            ([img(1, "a.jpg")], [{"id": 1, "image_id": 1}]),                       # no class or box
            ([img(1, "a.jpg")], [ann(1, 1, category_id=9)]),                       # a class the export does not list
            ([img(1, "a.jpg")], [ann(1, 1, score="high")])]):
        sub = tmp_path / f"bad{n}"
        sub.mkdir()
        with pytest.raises(resultset.ResultSetError) as e:
            build(export(sub, src, images, annotations), recs)
        assert "Create the dataset again" in str(e.value)
    sub = tmp_path / "bad_csv"
    (sub / "export").mkdir(parents=True)
    (sub / "export" / "frame_metrics.csv").write_text("frame,source,timestamp_ms\na.jpg,x,soon\n")
    (sub / "export" / "detector_coco.json").write_text("{}")
    with pytest.raises(resultset.ResultSetError):
        resultset.from_export(sub / "export")
    (tmp_path / "imp" / "nereus_import.json").write_text("[1, 2]")
    with pytest.raises(resultset.ResultSetError) as e:
        resultset.load_records([tmp_path / "imp"])
    assert "Run the import again" in str(e.value)


def test_the_stand_in_takes_the_set_the_writer_makes(tmp_path):
    server = StandIn("k").start()
    try:
        org = server.state.add_org("Bay team")
        media_id = server.state.add_media(org, b"\xff\xd8\xffjpeg", camera_id="c1")
        recs = records(tmp_path, {media_id + ".jpg": {"media_id": media_id, "kind": "image"}}, org=org)
        d = export(tmp_path, [("a.jpg", tmp_path / "imp" / f"{media_id}.jpg", "")], [img(1, "a.jpg")], [ann(1, 1)])
        doc, manifest, _ = build(d, recs)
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


def test_a_camera_stream_timed_at_a_nominal_rate_gets_a_frame_number_and_no_time(tmp_path):
    imp = tmp_path / "imp"
    files = {"88.mp4": {"media_id": "88", "kind": "video", "fps": 30.0, "frame_count": 90, "fps_assumed": True,
                        "made_from": "88.h264"}}
    d = export(tmp_path, [("c.jpg", imp / "88.mp4", "1500")], [img(1, "c.jpg")], [ann(1, 1)])
    doc, manifest, left_out = build(d, records(tmp_path, files))
    assert doc["images"][0]["media_id"] == "88" and doc["images"][0]["frame_index"] == 45
    assert "time_s" not in doc["images"][0]         # the real frame rate is not known: no time is claimed (D176)
