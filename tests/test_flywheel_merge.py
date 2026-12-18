"""app.flywheel.merge: a reviewed round's stills, results, reviews and answers join the training project once."""

import json

import pytest

from app import db
from app.flywheel import merge


def _proj(root, name, files, classes="ship\n"):
    p = root / name
    for d in ("frames", "sam_raw", "owl_stills", "phone"):
        (p / d).mkdir(parents=True)
    (p / "classes.yaml").write_text(classes)
    conn = db.connect(p / "state.sqlite", create=True)
    for f in files:
        (p / "frames" / f).write_bytes(b"jpg")
        (p / "sam_raw" / f"{f}.json").write_text("{}")
        conn.execute("insert into stills (path, name, size_bytes, file) values (?, ?, 3, ?)", (f"/src/{f}", f, f))
        conn.execute("insert into frames (file, status) values (?, 'kept')", (f,))
        conn.execute("insert into mask_review (frame, mask_id, class_id, deleted, reviewed) values (?, 1, 8, 0, 1)", (f,))
    conn.commit()
    conn.close()
    return p


def test_round_joins_training_project_once(tmp_path):
    train = _proj(tmp_path, "train", ["a.jpg"])
    rnd = _proj(tmp_path, "r1", ["b.jpg", "c.jpg"])
    (rnd / "phone" / "answers.jsonl").write_text(json.dumps({"file": "b.jpg", "mask": 1, "answer": "partial"}) + "\n")
    e = merge.run(train, rnd, "r1")
    assert e["stills"] == 2 and e["rows"]["mask_review"] == 2 and e["answers"] == 1
    assert (train / "frames" / "c.jpg").read_bytes() == b"jpg" and (train / "sam_raw" / "b.jpg.json").exists()
    conn = db.connect(train / "state.sqlite")
    assert [r[0] for r in conn.execute("select file from frames order by file")] == ["a.jpg", "b.jpg", "c.jpg"]
    conn.close()
    assert "partial" in (train / "phone" / "answers.jsonl").read_text()
    with pytest.raises(merge.MergeError, match="already in"):
        merge.run(train, rnd, "r1")


def test_refuses_clash_and_other_classes(tmp_path):
    train = _proj(tmp_path, "train", ["a.jpg"])
    with pytest.raises(merge.MergeError, match="already in train"):
        merge.run(train, _proj(tmp_path, "r1", ["a.jpg"]), "r1")
    with pytest.raises(merge.MergeError, match="different classes"):
        merge.run(train, _proj(tmp_path, "r2", ["z.jpg"], classes="urchin\n"), "r2")
    assert not (train / "frames" / "z.jpg").exists()


def test_threshold_table_picks_f1_best():
    from app.flywheel import threshold
    truth = {"a.jpg": [[0, 0, 10, 10], [50, 50, 10, 10]]}
    preds = [{"file": "a.jpg", "boxes": [[8, 0, 0, 10, 10, 0.95], [8, 50, 50, 10, 10, 0.75], [8, 90, 90, 5, 5, 0.45]]}]
    rows = {r["t"]: r for r in threshold.table(preds, truth)}
    assert rows[0.4]["fp"] == 1 and rows[0.5]["f1"] == 1.0 and rows[0.8]["r"] == 0.5


def test_round_ends_on_every_finished_state():
    from app.flywheel import round as rnd
    assert {"done", "error", "missed", "cancelled"} <= set(rnd.END)


def test_refix_prompt_box():
    from app.flywheel import refix
    hull = [100, 200, 200, 230]
    # an OWL box over the whole ship (deck above the hull) joins the hull's box; one around a fleet does not count
    box, n = refix.prompt_box(hull, [[95, 170, 205, 232], [0, 0, 1000, 400]], 4056, 3040)
    assert (box, n) == ([95, 170, 205, 232], 1)
    box, n = refix.prompt_box(hull, [[0, 0, 1000, 400]], 4056, 3040)
    assert n == 0 and box == [90, 188, 210, 230]          # 10 % each side, 40 % up


def test_auto_counts_masks_left_to_review(tmp_path):
    from app.flywheel import auto
    b = _proj(tmp_path, "r2", ["a.jpg"])                      # mask 1 reviewed
    (b / "sam_raw" / "a.jpg.json").write_text(json.dumps({"units": {"ship": {"masks": [{"mask_id": 1}, {"mask_id": 2}]}}}))
    assert auto.left(b) == 1
