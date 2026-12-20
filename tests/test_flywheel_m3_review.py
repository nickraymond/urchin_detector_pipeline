"""app.flywheel.m3_review: a model's masks join SAM's in the review, blind; matches and sources are recorded."""

import json

import numpy as np
import pytest
from PIL import Image

from app.flywheel import m3_review
from app.sam import results

W, H = 200, 100


def _project(tmp_path):
    folder = tmp_path / "proj"
    (folder / "frames").mkdir(parents=True)
    (folder / "sam_raw").mkdir()
    Image.new("RGB", (W, H)).save(folder / "frames" / "a.jpg")
    m = np.zeros((20, 40), np.uint8)
    m[:] = 1
    # a real SAM mask's fields (results.write_frame); id 2 was a SAM mask since replaced, so next_mask_id is 3
    sam_mask = {"mask_id": 1, "prompt": "ship", "score": 0.9, "box": [10, 10, 50, 30], "area": 800,
                "rle": results.encode({"box": [10, 10, 50, 30], "mask": m}, W, H),
                "class_id": 8, "reviewed": False, "from_older_settings": False}
    (folder / "sam_raw" / "a.jpg.json").write_text(json.dumps(
        {"format": 1, "frame": "a.jpg", "next_mask_id": 3,
         "units": {"ship": {"classes": {"8": {"name": "ship"}}, "masks": [sam_mask]}}}))
    model = tmp_path / "m1"
    model.mkdir()
    (model / "recipe.json").write_text(json.dumps(
        {"arch": {"input": [256, 256]}, "train": {"eval_scale": {"factor": 0.5}, "eval_overlap": 32}}))
    return folder, model


def _fake(monkeypatch, found):
    monkeypatch.setattr(m3_review.instance, "Predictor", lambda *a, **k: object())
    monkeypatch.setattr(m3_review.instance, "found", lambda *a, **k: found)


def test_new_mask_added_matching_mask_recorded(tmp_path, monkeypatch):
    folder, model = _project(tmp_path)
    same = np.ones((10, 20), bool)        # at scale 0.5: frame box [10, 10, 50, 30], the SAM mask itself
    new = np.ones((10, 10), bool)         # frame box [140, 60, 160, 80], no SAM mask there
    low = np.ones((5, 5), bool)
    boxes = [[0, 10, 10, 40, 20, 0.8], [0, 140, 60, 20, 20, 0.7], [0, 0, 0, 10, 10, 0.1]]
    _fake(monkeypatch, (boxes, [], 4, {"masks": [(5, 5, same), (70, 30, new), (0, 0, low)]}))
    rec = m3_review.run(folder, model, "r1")
    still = rec["stills"]["a.jpg"]
    assert still["matched"] == [{"sam_mask": 1, "iou": 1.0, "score": 0.8}]
    assert still["model_added"] == [{"mask_id": 3, "score": 0.7}]          # never id 2: ids are not reused
    assert still["model_below_score"] == 1
    data = json.loads((folder / "sam_raw" / "a.jpg.json").read_text())
    masks = data["units"]["ship"]["masks"]
    assert [m["mask_id"] for m in masks] == [1, 3] and data["next_mask_id"] == 4
    assert masks[1]["class_id"] == 8 and masks[1]["reviewed"] is False
    added = masks[1]
    assert added["box"] == [140, 60, 160, 80] and added["prompt"] == "ship" and added["area"] == 400
    assert results.decode(added["rle"])[60:80, 140:160].all()
    assert set(added) == set(masks[0])          # same fields as a SAM mask: nothing marks its source
    assert (folder / "flywheel" / "r1_sam_raw_backup" / "a.jpg.json").is_file()


def test_appledouble_files_skipped_and_earlier_backup_kept(tmp_path, monkeypatch):
    folder, model = _project(tmp_path)
    (folder / "sam_raw" / "._a.jpg.json").write_bytes(b"\x00\x05\x16\x07\xb0 not json")
    backup = folder / "flywheel" / "r1_sam_raw_backup"
    backup.mkdir(parents=True)
    (backup / "a.jpg.json").write_text("untouched")
    _fake(monkeypatch, ([], [], 4, {"masks": []}))
    rec = m3_review.run(folder, model, "r1")
    assert list(rec["stills"]) == ["a.jpg"]
    assert (backup / "a.jpg.json").read_text() == "untouched"


def test_same_round_twice_refused(tmp_path, monkeypatch):
    folder, model = _project(tmp_path)
    _fake(monkeypatch, ([], [], 4, {"masks": []}))
    m3_review.run(folder, model, "r1")
    with pytest.raises(SystemExit, match="already added"):
        m3_review.run(folder, model, "r1")


def test_score_counts_each_method(tmp_path):
    import sqlite3
    from app.flywheel import score
    folder = tmp_path / "p"
    (folder / "flywheel").mkdir(parents=True)
    (folder / "flywheel" / "r1.json").write_text(json.dumps({"stills": {
        "a.jpg": {"sam": [1, 2, 3], "matched": [{"sam_mask": 1}], "model_added": [{"mask_id": 4}, {"mask_id": 5}]}}}))
    conn = sqlite3.connect(folder / "state.sqlite")
    conn.execute("CREATE TABLE mask_review (frame TEXT, mask_id INTEGER, class_id INTEGER, deleted INTEGER, "
                 "reviewed INTEGER, at TEXT)")
    # kept: 1 (both), 2 (SAM only), 4 (model only); deleted: 3 (SAM), 5 (model)
    conn.executemany("INSERT INTO mask_review VALUES ('a.jpg', ?, NULL, ?, 1, '')",
                     [(1, 0), (2, 0), (3, 1), (4, 0), (5, 1)])
    conn.commit()
    conn.close()
    f = score.figures(list(score.per_still(folder, "r1").values()))
    assert f["counts"]["yes"] == 3
    assert f["owl_sam"]["precision"] == 2 / 3 and f["owl_sam"]["recall"] == 2 / 3
    assert f["model"]["precision"] == 2 / 3 and f["model"]["recall"] == 2 / 3
