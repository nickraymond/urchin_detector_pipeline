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


# --- rounds by themselves (D200) ---

def _cam(root, stills):
    """{media id: captured at} -> an import folder with its record; returns {media id: source path}."""
    d = root / "imports"
    d.mkdir(exist_ok=True)
    (d / "nereus_import.json").write_text(json.dumps({"org_id": "o", "cameras": {}, "files": {
        f"{m}.jpg": {"camera_id": "CAM_0003", "captured_at": at} for m, at in stills.items()}}))
    return {m: str(d / f"{m}.jpg") for m in stills}


def _source(p, videos):
    conn = db.connect(p / "state.sqlite")
    for f, v in videos.items():
        conn.execute("update frames set video = ? where file = ?", (v, f))
    conn.commit()
    conn.close()


def test_the_next_days_follow_the_newest_training_still():
    from datetime import datetime, timezone
    from app.flywheel import auto
    assert auto.window("2026-12-19") == ("2026-12-19", "2026-12-22", datetime(2026, 12, 23, tzinfo=timezone.utc))
    assert auto.window("2026-12-30")[1] == "2027-01-02"


def test_stills_already_in_training_stay_out_of_a_batch(tmp_path):
    from app.flywheel import round as rnd
    src = _cam(tmp_path, {"1": "2026-12-19T10:00:00Z", "2": "2026-12-20T10:00:00Z"})
    data = tmp_path / "data"
    train = _proj(data / "projects", "train", ["a.jpg"])
    batch = _proj(data / "projects", "ships_r4", ["b.jpg", "c.jpg"])
    _source(train, {"a.jpg": src["1"]})
    _source(batch, {"b.jpg": src["1"], "c.jpg": src["2"]})      # b is the same still under another name
    r = rnd.Round("http://x", data, "train", "r4", "ships_r4")
    r.leave_out_known()
    conn = db.connect(batch / "state.sqlite")
    assert dict(conn.execute("select file, status from frames")) == {"b.jpg": "rejected", "c.jpg": "kept"}
    conn.close()
    _source(train, {"a.jpg": src["2"]})
    with pytest.raises(rnd.RoundError, match="no new stills"):
        r.leave_out_known()


def test_a_turn_scores_waits_for_fixes_merges_and_starts_the_next(tmp_path, monkeypatch):
    from datetime import datetime, timedelta, timezone
    from app.flywheel import auto, ledger
    src = _cam(tmp_path, {"1": "2026-12-16T10:00:00Z", "2": "2026-12-19T01:00:00Z"})
    data = tmp_path / "data"
    train = _proj(data / "projects", "train", ["a.jpg"])
    batch = _proj(data / "projects", "ships_x", ["b.jpg"])
    _source(train, {"a.jpg": src["1"]})
    _source(batch, {"b.jpg": src["2"]})
    (batch / "flywheel").mkdir()
    fixes = [1]
    monkeypatch.setattr(auto, "fixing", lambda d, b: fixes[0])
    ledger.add(train, {"round": "r3", "project": "ships_x", "model": "m", "date": "2026-12-19"})
    clock = [datetime(2026, 12, 22, 12, tzinfo=timezone.utc)]
    events = []

    def sleep(_s):
        clock[0] += timedelta(hours=6)
        events.append((clock[0].day, clock[0].hour))
        if clock[0].day == 24:                                   # he finishes the fix a day after the batch is due
            fixes[0] = 0
    waits = iter([2, 0])
    monkeypatch.setattr(auto, "left", lambda d, b: next(waits))
    monkeypatch.setattr(auto, "now", lambda: clock[0])
    monkeypatch.setattr(auto.time, "sleep", sleep)
    fig = {"f1": {"value": 0.5}}
    monkeypatch.setattr(auto.score, "score", lambda b, n: {"owl_sam": fig, "model": fig})
    got = []
    monkeypatch.setattr(auto.rnd, "run", lambda *a: got.append(a) or {"token": "t"})
    assert auto.turn("http://x", data, "train", "o", "CAM_0003") == {"token": "t"}
    assert events[-1] == (24, 0)                                  # not before the fixes, nor before Dec 23 UTC
    assert got[0][2:] == ("train", "r4", "ships_r4_1222", "o", "CAM_0003", "2026-12-19", "2026-12-22", 2.0)
    assert [x["round"] for x in json.loads((train / "flywheel" / "merged.json").read_text())["rounds"]] == ["r3"]
    assert json.loads((batch / "flywheel" / "r3_score.json").read_text())["model"] == fig
    # started again after a stop: scored and merged already, so it goes straight to the round
    n = len(events)
    auto.turn("http://x", data, "train", "o", "CAM_0003")
    assert len(events) == n and got[1] == got[0]
    text = (train / "flywheel" / "r4.status").read_text()
    assert "waiting for the fixes on ships_x" in text and "next batch: CAM_0003 2026-12-19 to 2026-12-22" in text

    # days with no new still: skipped, and the next ones start where they ended (QE PR 337)
    def none_new(*a):
        got.append(a)
        raise auto.rnd.NoNewStills("none")
    monkeypatch.setattr(auto.rnd, "run", none_new)
    assert auto.turn("http://x", data, "train", "o", "CAM_0003")["skipped"]["to"] == "2026-12-22"
    monkeypatch.setattr(auto.rnd, "run", lambda *a: got.append(a) or {"token": "t"})
    auto.turn("http://x", data, "train", "o", "CAM_0003")
    assert got[-1][4] == "ships_r4_1225" and got[-1][7:9] == ("2026-12-22", "2026-12-25")
    assert clock[0] >= datetime(2026, 12, 26, tzinfo=timezone.utc)


def test_a_stop_shows_in_a_status_line(tmp_path):
    from app.flywheel import auto, ledger
    data = tmp_path / "data"
    train = _proj(data / "projects", "train", ["a.jpg"])
    with pytest.raises(IndexError):                               # no round in the ledger yet
        auto.turn("http://x", data, "train", "o", "CAM_0003")
    assert "stopped: IndexError" in (train / "flywheel" / "auto.status").read_text()
    batch = _proj(data / "projects", "ships_x", ["b.jpg"])
    (batch / "flywheel").mkdir()
    (batch / "flywheel" / "r3_score.json").write_text("{}")
    ledger.add(train, {"round": "r3", "project": "ships_x", "model": "m", "date": "2026-12-19"})
    from app.flywheel import round as rnd
    with pytest.raises(rnd.RoundError):
        auto.turn("http://x", data, "train", "o", "CAM_0003")
    assert "stopped: RoundError: no stills of CAM_0003" in (train / "flywheel" / "r4.status").read_text()


def test_only_open_fixes_hold_the_merge(tmp_path):
    """QE PR 337: a box SAM found nothing in, or one on a mask deleted on the laptop, held the round for ever."""
    from app.flywheel import auto
    from app.jobctl.store import Store
    from app.review import state
    data = tmp_path / "data"
    b = _proj(data / "projects", "ships_x", ["b.jpg"])
    (b / "sam_raw" / "b.jpg.json").write_text(json.dumps(_raw([1])))
    (b / "phone" / "answers.jsonl").write_text(json.dumps({"file": "b.jpg", "mask": 1, "answer": "partial"}) + "\n")
    (data / "jobs").mkdir()
    store = Store(data / "jobs" / "jobs.sqlite")
    job = store.add("sam_add", {"items": [{"request": "q"}]}, project=str(b))

    def fix(**e):
        (b / "phone" / "fix.json").write_text(json.dumps({"items": {"1:b.jpg": e}, "done": []}))
        return auto.fixing(data, b)
    assert auto.fixing(data, b) == 0                              # nothing begun
    assert fix(box=[0, 0, 5, 5]) == 1 and fix(job=job, i=0) == 1   # drawn; with SAM
    store.update(job, state="done")
    assert fix(job=job, i=0) == 0                                 # SAM found nothing
    conn = db.connect(b / "state.sqlite")
    fix(box=[0, 0, 5, 5])
    state.delete(conn, b, "b.jpg", [1])
    conn.commit()
    conn.close()
    assert auto.fixing(data, b) == 0                              # its mask was deleted on the laptop
