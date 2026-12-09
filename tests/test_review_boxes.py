"""OWL_FLOW_SPEC step 4 (D125): Review boxes. Nick's checked boxes sit beside OWL's (stills.jsonl untouched) and
are what Make frames and SAM use."""

import json

import pytest

from app.screen import box_review, jsonfile, videos

CODE = "abc123"


def screened(folder, stills):
    d = folder / "screen" / CODE
    d.mkdir(parents=True)
    (d / "stills.jsonl").write_text("".join(json.dumps({"w": i, "status": "screened", "scores": {}, **s}) + "\n"
                                            for i, s in enumerate(stills)))
    return [{"path": str(folder / "Example-Reef-25-10-16-1130-DiverA-c1.MP4"), "path_code": CODE}]


def test_checked_boxes_replace_owls_for_make_frames_and_sam(tmp_path):
    vids = screened(tmp_path, [
        {"t": 2.5, "boxes": [["urchin", 0.6, [0.1, 0.1, 0.2, 0.2]], ["fish", 0.2, [0.5, 0.5, 0.6, 0.6]]]},
        {"t": 5.0, "boxes": [["urchin", 0.25, [0.1, 0.1, 0.2, 0.2]]]},          # below 0.30: not sent on
        {"t": 7.5, "boxes": [["urchin", 0.9, [0.3, 0.3, 0.4, 0.4]], ["urchin", 0.4, [0.6, 0.6, 0.7, 0.7]]]}])
    before = (tmp_path / "screen" / CODE / "stills.jsonl").read_text()
    rows = box_review.stills(tmp_path, vids, ["urchin", "fish"])
    assert [(r["t"], r["n"], r["checked"]) for r in rows] == [(7.5, 2, False), (2.5, 1, False)]   # most first
    assert [r["t"] for r in box_review.stills(tmp_path, vids, ["urchin", "fish"], order="fewest")] == [2.5, 7.5]
    # 5.0: Nick draws the missed urchin; 7.5: he deletes one box and keeps the other; 2.5: he deletes all
    box_review.save(tmp_path, CODE, 5.0, [["urchin", 0.25, [0.1, 0.1, 0.2, 0.2]], ["sea star", 1.0, [0.4, 0.4, 0.5, 0.5]]])
    box_review.save(tmp_path, CODE, 7.5, [["urchin", 0.9, [0.3, 0.3, 0.4, 0.4]]])
    box_review.save(tmp_path, CODE, 2.5, [])
    assert [s["t"] for s in videos.frame_samples(tmp_path, vids, ["urchin"])] == [5.0, 7.5]
    assert videos.boxes_for_frame(tmp_path, f"x_{CODE}_7500.jpg") == [["urchin", 0.9, [0.3, 0.3, 0.4, 0.4]]]
    assert videos.boxes_for_frame(tmp_path, f"x_{CODE}_2500.jpg") == []
    rows = box_review.stills(tmp_path, vids, ["urchin", "sea star"])
    assert all(r["checked"] for r in rows) and {r["t"] for r in rows} == {5.0, 7.5}
    assert [r["t"] for r in box_review.stills(tmp_path, vids, ["urchin", "sea star"], cls="sea star")] == [5.0]
    assert (tmp_path / "screen" / CODE / "stills.jsonl").read_text() == before        # OWL's boxes untouched
    box_review.uncheck(tmp_path, CODE, 7.5)                                              # Undo: OWL's again
    assert len(videos.boxes_for_frame(tmp_path, f"x_{CODE}_7500.jpg")) == 2


def test_bad_input_and_a_damaged_file_change_nothing(tmp_path):
    screened(tmp_path, [{"t": 2.5, "boxes": []}])
    with pytest.raises(ValueError):
        box_review.save(tmp_path, CODE, 9.0, [])                                         # no such still
    with pytest.raises(ValueError):
        box_review.save(tmp_path, CODE, 2.5, [["urchin", 1.0, [0.5, 0.5, 0.4, 0.6]]])     # empty box
    assert not box_review.path(tmp_path, CODE).exists()
    box_review.path(tmp_path, CODE).parent.mkdir(parents=True)
    box_review.path(tmp_path, CODE).write_text("{bad")
    with pytest.raises(jsonfile.Unreadable):
        box_review.save(tmp_path, CODE, 2.5, [])
    assert box_review.path(tmp_path, CODE).read_text() == "{bad"                         # shown, never overwritten


def test_the_page_and_the_still_api(tmp_path, monkeypatch):
    from tests.test_screen import code_of, project, status, wait_for
    client, lib, folder = project(tmp_path, monkeypatch, hook="tests.fake_owl:FakeOwlBoxes")
    client.post("/p/p/owl/run")
    assert wait_for(lambda: status(client)["job"].get("state") == "done", 60), status(client)
    code = code_of(folder)
    page = client.get("/p/p/owl/boxes").text
    assert "<h1>Review boxes</h1>" in page and "to check" in page
    n = page.count('<div class="tile ')
    assert n and f'<b id="todo-count">{n}</b> of <span id="rg-total">{n}</span> frames' in page   # Nick 2026-12-03 (a)
    assert "reviewgrid.js" in page and 'data-kind="boxes"' in page
    assert 'href="/p/p/owl/boxes">Review</a>' in client.get("/p/p/owl").text
    t = float(page.split('data-file="')[1].split('"')[0].rsplit("|", 1)[1])
    got = client.get(f"/p/p/owl/boxes/still?code={code}&t={t}").json()
    assert got["checked"] is False and got["boxes"] and got["threshold"] == 0.30
    r = client.post(f"/p/p/owl/boxes/still?code={code}&t={t}", json={"boxes": got["boxes"][:1]})
    assert r.json()["checked"] is True
    assert f'<b id="todo-count">{n - 1}</b> of <span id="rg-total">{n}</span> frames' in client.get("/p/p/owl/boxes").text
    r = client.post(f"/p/p/owl/boxes/still?code={code}&t={t}", json={"boxes": [["urchin", 1, [0.5, 0.5, 0.1, 0.1]]]})
    assert r.status_code == 400
    img = client.get(f"/p/p/owl/boxes/image?code={code}&t={t}")
    assert img.status_code == 200 and img.content[:2] == b"\xff\xd8"                     # the still, a JPEG
    assert client.get(f"/p/p/owl/boxes/image?code={code}&t={t + 0.123}").status_code == 404   # not a still
    assert 'id="viewer"' in page and "reviewboxes.js" in page and 'data-i="0"' in page and "&amp;w=320" in page
    client.post(f"/p/p/owl/boxes/still?code={code}&t={t}", json={"uncheck": True})
    assert f'<b id="todo-count">{n}</b> of' in client.get("/p/p/owl/boxes").text


def test_a_box_edit_after_sam_makes_only_that_class_stale(tmp_path):
    """D125c (lead 8): the SAM key of a class names its boxes on the frame, so Run redoes a class whose boxes
    were edited on Review boxes after SAM ran, and only that class."""
    from app.sam import classes, results
    screened(tmp_path, [{"t": 2.5, "boxes": [["urchin", 0.6, [0.1, 0.1, 0.2, 0.2]], ["sea star", 0.5, [0.5, 0.5, 0.6, 0.6]]]}])
    units = {u["key"]: u for u in classes.run_units(classes.parse(classes.DEFAULT_FILE.read_text())["classes"])}
    st = {"model": "sam3", "confidence": 0.4, "tile_px": 1008, "tile_overlap": 0.2, "tile_above_px": 4000,
          "min_mask_area_px": 50}
    frame = f"x_{CODE}_2500.jpg"
    key = lambda k: results.settings_key(units[k], results.frame_settings(tmp_path, frame, st))
    before = {k: key(k) for k in ("urchin", "sea star")}
    box_review.save(tmp_path, CODE, 2.5, [["urchin", 0.6, [0.1, 0.1, 0.2, 0.2]], ["sea star", 0.5, [0.5, 0.5, 0.65, 0.6]]])
    assert key("urchin") == before["urchin"] and key("sea star") != before["sea star"]   # only the moved class
    box_review.save(tmp_path, CODE, 2.5, [])                      # checked to zero boxes: back to text only
    assert results.frame_settings(tmp_path, frame, st) == st



def test_drop_a_still_from_the_thumbnails(tmp_path, monkeypatch):
    """Flow mock v5: a still dropped on the thumbnails makes no frame and is never an empty example; Undo restores."""
    vids = screened(tmp_path, [
        {"t": 2.5, "boxes": [["urchin", 0.6, [0.1, 0.1, 0.2, 0.2]]]},
        {"t": 5.0, "boxes": [["urchin", 0.7, [0.3, 0.3, 0.4, 0.4]]]}])
    box_review.drop(tmp_path, CODE, 2.5)
    assert [s["t"] for s in videos.frame_samples(tmp_path, vids, ["urchin"])] == [5.0]
    assert videos.boxes_for_frame(tmp_path, f"x_{CODE}_2500.jpg") == []
    assert all(s["t"] != 2.5 for s in videos.empty_samples(tmp_path, vids, ["urchin"], share=1.0))
    rows = {r["t"]: r for r in box_review.stills(tmp_path, vids, ["urchin"])}
    assert rows[2.5]["dropped"] and rows[2.5]["checked"] and not rows[5.0]["dropped"]
    box_review.uncheck(tmp_path, CODE, 2.5)
    assert len(videos.frame_samples(tmp_path, vids, ["urchin"])) == 2


def test_drop_route_thumbnail_and_a_bad_body(tmp_path, monkeypatch):
    from PIL import Image
    import io
    from tests.test_screen import code_of, project, status, wait_for
    client, lib, folder = project(tmp_path, monkeypatch, hook="tests.fake_owl:FakeOwlBoxes")
    client.post("/p/p/owl/run")
    assert wait_for(lambda: status(client)["job"].get("state") == "done", 60), status(client)
    code = code_of(folder)
    page = client.get("/p/p/owl/boxes").text
    t = float(page.split('data-file="')[1].split('"')[0].rsplit("|", 1)[1])
    small = client.get(f"/p/p/owl/boxes/image?code={code}&t={t}&w=320")
    assert small.status_code == 200 and max(Image.open(io.BytesIO(small.content)).size) <= 320
    assert client.post(f"/p/p/owl/boxes/still?code={code}&t={t}", json=[1, 2]).status_code == 400
    assert client.post(f"/p/p/owl/boxes/still?code={code}&t={t}", json={"drop": True}).json()["dropped"] is True
    assert "dropped" in client.get("/p/p/owl/boxes").text


def test_drop_after_run_owl_rejects_the_made_frame_and_undo_keeps_it(tmp_path, monkeypatch):
    """D125i (lead 8 on QE 14's PR 244 FAIL): the frame Run OWL made from a dropped still is rejected (moved to
    rejected/, never erased), so SAM never labels it; Undo brings it back."""
    import sqlite3
    from tests.test_screen import code_of, project, status, wait_for
    client, lib, folder = project(tmp_path, monkeypatch, hook="tests.fake_owl:FakeOwlBoxes")
    client.post("/p/p/owl/run")
    assert wait_for(lambda: status(client)["job"].get("state") == "done", 90), status(client)
    code = code_of(folder)
    page = client.get("/p/p/owl/boxes").text
    t = float(page.split('data-file="')[1].split('"')[0].rsplit("|", 1)[1])
    r = client.post(f"/p/p/owl/boxes/still?code={code}&t={t}", json={"drop": True}).json()
    assert r["frame"]

    def st():
        conn = sqlite3.connect(folder / "state.sqlite")
        v = conn.execute("SELECT status FROM frames WHERE file = ?", (r["frame"],)).fetchone()[0]
        conn.close()
        return v
    assert st() == "rejected"
    from app.stages import label
    conn = sqlite3.connect(folder / "state.sqlite")
    assert r["frame"] not in label.frames_to_label(conn)               # SAM never sees it
    conn.close()
    client.post(f"/p/p/owl/boxes/still?code={code}&t={t}", json={"uncheck": True})
    assert st() != "rejected"


def test_tab_moves_only_the_closeup():
    """Nick 2026-12-02: Tab on Review boxes selects the next box in the left close-up; the big picture does not zoom.
    Nick 2026-12-03: Shift+Tab goes back again; the keys live in the review module's panel script (D125r)."""
    from pathlib import Path
    static = Path(__file__).parents[1] / "app" / "web" / "static"
    js, panel = (static / "reviewboxes.js").read_text(), (static / "reviewpanel.js").read_text()
    assert "viewerFocus" not in js and "next(back)" in js and "window.reviewNext(" in js
    assert "(k + (back ? -1 : 1) + n) % n" in panel   # the wrap-around, shared by both pages since D145 gg
    assert 'if (k === "Tab") page.next(e.shiftKey);' in panel


def test_thumbnails_come_from_the_made_frame_without_decoding_the_video(tmp_path, monkeypatch):
    """D125q (Nick: Review boxes thumbnails took 3-7 s each): a still that Run OWL made into a frame is shown from that
    frame file (JPEG draft decode), so ffmpeg never runs for it; a still with no frame is scaled by ffmpeg itself."""
    from app.stages import extract
    from tests.test_screen import code_of, project, status, wait_for
    client, lib, folder = project(tmp_path, monkeypatch, hook="tests.fake_owl:FakeOwlBoxes")
    client.post("/p/p/owl/run")
    assert wait_for(lambda: status(client)["job"].get("state") == "done", 60), status(client)
    code = code_of(folder)
    page = client.get("/p/p/owl/boxes").text
    t = float(page.split('data-file="')[1].split('"')[0].rsplit("|", 1)[1])
    assert extract.find_file(folder, extract.frame_name(str(lib / "a.MP4"), code, t))   # Run OWL made its frame

    def no_ffmpeg(*a, **k):
        raise AssertionError("ffmpeg ran for a still that has a frame")
    monkeypatch.setattr(extract, "grab", no_ffmpeg)
    monkeypatch.setattr(extract, "grab_small", no_ffmpeg)
    small = client.get(f"/p/p/owl/boxes/image?code={code}&t={t}&w=320")
    assert small.status_code == 200 and small.content[:2] == b"\xff\xd8"
    from PIL import Image
    import io
    assert max(Image.open(io.BytesIO(small.content)).size) <= 320
    full = client.get(f"/p/p/owl/boxes/image?code={code}&t={t}")
    assert full.status_code == 200 and full.content[:2] == b"\xff\xd8"
