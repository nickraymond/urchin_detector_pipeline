"""Build 4, SI bite 3: unreviewed OWL and SAM labels as a result set (app/export/rawlabels.py; D170). Synthetic
frames and masks only, built as tests/test_export.py builds them."""

import json

import numpy as np
import pytest
from PIL import Image

from app import db
from app.cloud import resultset
from app.export import rawlabels
from app.review import state
from app.sam import classes, results

PARSED = classes.parse(classes.DEFAULT_FILE.read_text())
CLASSES, SETTINGS = PARSED["classes"], PARSED["settings"]
UNITS = {u["key"]: u for u in classes.run_units(CLASSES)}
W, H = 80, 60
GEN = {"owl": "owlv2", "sam": "sam3", "rules": "v2"}


def det(box, score=0.9):
    x0, y0, x1, y1 = box
    return {"prompt": "p", "score": score, "box": list(box), "mask": np.ones((y1 - y0, x1 - x0), bool)}


@pytest.fixture
def proj(tmp_path):
    folder, imp = tmp_path / "project", tmp_path / "imp"
    (folder / "frames").mkdir(parents=True)
    imp.mkdir()
    conn = db.connect(folder / "state.sqlite", create=True)
    classes.save(folder, classes.DEFAULT_FILE.read_text())
    files = {}
    for name, media_id, sam in (("f0.jpg", "med_a", True), ("f1.jpg", "43291", True), ("f2.jpg", "med_c", False)):
        Image.new("RGB", (W, H), (20, 60, 90)).save(folder / "frames" / name, quality=95)
        conn.execute("INSERT INTO frames (file, video, timestamp_ms, status) VALUES (?, ?, NULL, 'kept')",
                     (name, str(imp / f"{media_id}.jpg")))
        files[f"{media_id}.jpg"] = {"media_id": media_id, "kind": "image"}
        if sam:
            results.write_frame(folder, name, W, H, SETTINGS, {
                "urchin": {"unit": UNITS["urchin"], "seconds": 0.1, "dets": [det((10, 10, 20, 20))]},
                "sea star": {"unit": UNITS["sea star"], "seconds": 0.1, "dets": [det((50, 30, 60, 40), 0.7)]}})
    conn.commit()
    (imp / "nereus_import.json").write_text(json.dumps({"org_id": "org_A", "files": files, "failed": {}}))
    state.set_class(conn, folder, "f0.jpg", [1], 1, CLASSES)        # f0's urchin is tagged; f1's is not
    yield folder, conn, resultset.load_records([imp])
    conn.close()


def test_unreviewed_labels_publish_as_auto_labels_with_review_none(proj):
    folder, conn, records = proj
    labels = rawlabels.from_project(folder, conn, CLASSES)
    assert labels["reviewed"] is False and labels["untagged"] == 1
    assert [i["file_name"] for i in labels["coco"]["images"]] == ["f0.jpg", "f1.jpg"]       # f2 has no SAM results
    doc, manifest, left_out = resultset.build(labels, records, source="auto_label", review="none", generator=GEN,
                                              produced_by="tester@laptop")
    assert manifest["review"] == "none" and manifest["media_ids"] == ["43291", "med_a"] and left_out == []
    by_image = {}
    for a in doc["annotations"]:
        by_image.setdefault(a["image_id"], []).append(a)
    assert len(by_image[1]) == 2 and len(by_image[2]) == 1         # f1's untagged urchin is left out
    star = by_image[2][0]
    assert star["bbox"] == [50.0, 30.0, 10.0, 10.0] and star["score"] == 0.7 and star["segmentation"]
    assert {c["name"] for c in doc["categories"]} >= {"sea star"}
    with pytest.raises(resultset.ResultSetError):                  # nobody accepted these frames
        resultset.build(labels, records, source="auto_label", review="full", generator=GEN, produced_by="t")


def test_area_classes_are_sent_as_outlines_too(proj):
    folder, conn, records = proj
    results.write_frame(folder, "f1.jpg", W, H, SETTINGS, {
        "kelp": {"unit": UNITS["kelp"], "seconds": 0.1, "dets": [det((0, 0, 40, 30), 0.6)]}})
    labels = rawlabels.from_project(folder, conn, CLASSES)
    assert labels["areas"] == 1
    doc, manifest, left_out = resultset.build(labels, records, source="auto_label", review="none", generator=GEN,
                                              produced_by="tester@laptop")
    kelp = next(c["id"] for c in doc["categories"] if c["name"] == "kelp")
    (area,) = [a for a in doc["annotations"] if a["category_id"] == kelp]
    assert area["bbox"] == [0.0, 0.0, 40.0, 30.0] and area["segmentation"] and area["score"] == 0.6
    assert {"id": kelp, "name": "kelp"} in manifest["classes"]
