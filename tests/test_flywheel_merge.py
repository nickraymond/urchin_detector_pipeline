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


def _raw(masks, added=()):
    def box(m):                                                # apart from each other, as real masks have one
        return [10 * m, 0, 10 * m + 8, 8]
    units = {"ship": {"kind": "object", "classes": {"8": "ship"},
                      "masks": [{"mask_id": m, "class_id": 8, "box": box(m)} for m in masks]}}
    if added:
        units["added"] = {"kind": "object", "added_by_hand": True,
                          "masks": [{"mask_id": m, "class_id": 8, "box": box(m), "added_by_hand": True, "reviewed": True}
                                    for m in added]}
    return {"units": units, "width": 100, "height": 100, "next_mask_id": 9}


def test_auto_counts_what_the_phone_shows(tmp_path, monkeypatch):
    from app.annotate import review_view
    from app.flywheel import auto
    b = _proj(tmp_path, "r2", ["a.jpg"])                      # mask 1 answered
    monkeypatch.setattr(auto.project, "open_project", lambda d, n: {"settings": {}})
    monkeypatch.setattr(review_view, "label_stills", lambda f, c, e: [{"file": "a.jpg", "name": "a.jpg"}])
    (b / "sam_raw" / "a.jpg.json").write_text(json.dumps(_raw([1, 2], added=[3])))
    assert auto.left(tmp_path, b) == 1                       # mask 2; a mask drawn by hand never waits (QE PR 334)
    (b / "sam_raw" / "a.jpg.json").write_text(json.dumps(_raw([1], added=[3])))
    assert auto.left(tmp_path, b) == 0


def test_refix_masks_reach_the_phone_and_settle(tmp_path):
    from app.annotate import phone
    from app.flywheel import refix
    from app.review import state
    t = _proj(tmp_path, "train", ["a.jpg"])                  # mask 1: the partly covered one, kept and reviewed
    (t / "sam_raw" / "a.jpg.json").write_text(json.dumps(_raw([1], added=[8])))
    (t / "flywheel").mkdir()
    (t / "flywheel" / "refix.json").write_text(json.dumps({"stills": [{"file": "a.jpg", "items": [
        {"mask": 1, "class_id": 8, "new_mask": 8, "action": "new SAM mask kept for Nick to check on the Fix list"}]}]}))
    assert refix.adopt(t) == 1 and refix.adopt(t) == 0
    raw = json.loads((t / "sam_raw" / "a.jpg.json").read_text())
    assert list(raw["units"]) == ["ship"] and raw["units"]["ship"]["masks"][1]["source"] == "refix"
    conn = db.connect(t / "state.sqlite")
    assert [q["mask"] for q in phone.queue(t, conn, ["a.jpg"])] == [8]
    assert refix.settle(t, conn) == 0                         # no answer yet
    phone.answer(conn, t, "a.jpg", 8, "yes")
    assert refix.settle(t, conn) == 1 and state.mask_rows(conn, "a.jpg")[1]["deleted"] == 1
    conn.close()


def test_merge_applies_undo_before_copying(tmp_path):
    train = _proj(tmp_path, "train", ["a.jpg"])
    rnd = _proj(tmp_path, "r1", ["b.jpg"])
    lines = [{"file": "b.jpg", "mask": 1, "answer": "partial"}, {"file": "b.jpg", "mask": 2, "answer": "no"}, {"undo": True}]
    (rnd / "phone" / "answers.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    assert merge.run(train, rnd, "r1")["answers"] == 1
    assert "undo" not in (train / "phone" / "answers.jsonl").read_text()
