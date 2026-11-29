"""Sprint SC bite 3 (D102, D16): accept / reject a suggestion; only the parts outside existing clips are
added; hand-marked clips are never changed; accepted clips go into Extract's plan. Synthetic data."""

from app.screen import accept
from app.stages import clips, extract
from tests.test_clips import wait_for
from tests.test_screen import project, status

VIDEO = {"path": "/v/a.MP4", "path_code": "abc123", "duration_s": 60.0}


def test_outside_keeps_only_parts_outside_and_drops_short_bits():
    assert accept.outside(0, 10, []) == [(0, 10)]
    assert accept.outside(0, 10, [(3, 5)]) == [(0, 3), (5, 10)]
    assert accept.outside(0, 10, [(0.3, 9.8)]) == []                 # 0.3 s and 0.2 s pieces dropped
    assert accept.outside(0, 10, [(2, 4), (3, 12)]) == [(0, 2)]
    assert accept.outside(5, 8, [(0, 20)]) == []


def test_accept_adds_around_a_hand_marked_clip_and_never_changes_it(tmp_path):
    hand = {"start_s": 10.0, "end_s": 12.0, "note": "dense"}
    clips.save_video_clips(tmp_path, VIDEO["path"], 60.0, [hand])
    added = accept.decide(tmp_path, VIDEO, "urchin", 8.0, 16.0, 0.41, "accept")
    assert added == [{"start_s": 8.0, "end_s": 10.0, "note": "auto: urchin 0.41"},
                     {"start_s": 12.0, "end_s": 16.0, "note": "auto: urchin 0.41"}]
    saved = clips.load_clips(tmp_path)
    assert {"video": VIDEO["path"], **hand} in saved and len(saved) == 3
    # an earlier accepted clip of another class counts too: only the new part is added
    more = accept.decide(tmp_path, VIDEO, "sea star", 14.0, 20.0, 0.3, "accept")
    assert more == [{"start_s": 16.0, "end_s": 20.0, "note": "auto: sea star 0.30"}]
    assert accept.decided(accept.load_decisions(tmp_path)["abc123"], "urchin", 9, 9.5) == "accept"


def test_reject_adds_nothing_and_is_remembered(tmp_path):
    assert accept.decide(tmp_path, VIDEO, "urchin", 20.0, 24.0, 0.3, "reject") == []
    assert clips.load_clips(tmp_path) == []
    d = accept.load_decisions(tmp_path)["abc123"]
    assert accept.decided(d, "urchin", 21, 25) == "reject" and accept.decided(d, "fish", 21, 25) is None
    # a much larger span that only touches the reject is not decided (QE PR 165)
    assert accept.decided(d, "urchin", 22, 40) is None


def test_a_span_outside_the_video_is_refused(tmp_path):
    import pytest
    with pytest.raises(clips.ClipError):
        accept.decide(tmp_path, VIDEO, "urchin", 30.0, 30.2, 0.3, "accept")


def test_accept_reject_and_accept_all_through_the_page(tmp_path, monkeypatch):
    client, lib, folder = project(tmp_path, monkeypatch, seconds=20)
    client.post("/p/p/clips/suggest/classes", json={"classes": [
        {"name": "red", "prompts": ["red"], "threshold": 0.0},
        {"name": "also red", "prompts": ["red"], "threshold": 0.0}]})
    client.post("/p/p/clips/screen", data={"v": ""})
    assert wait_for(lambda: status(client)["job"].get("state") == "done", 60)
    code = client.get("/p/p/clips/status").json().popitem()[0]
    a = client.get(f"/p/p/clips/suggest?v={code}").json()["classes"][0]
    assert a["here"] == [{"start_s": 0.0, "end_s": 20.0, "score": a["here"][0]["score"]}] and a["open"] == 1
    # a hand-marked clip first; then accept a trimmed suggestion around it
    r = client.post("/p/p/clips/save", json={"video": code, "clips": [{"start_s": 5, "end_s": 7, "note": ""}]})
    assert r.status_code == 200
    r = client.post("/p/p/clips/suggest/decide", json={
        "video": code, "class": "red", "start_s": 2.0, "end_s": 10.0, "score": 0.33, "decision": "accept",
        "of_start_s": 0.0, "of_end_s": 20.0})                    # trimmed from the 0-20 s suggestion
    assert r.status_code == 200 and [c["start_s"] for c in r.json()["added"]] == [2.0, 7.0]
    assert r.json()["classes"][0]["open"] == 0 and r.json()["classes"][0]["here"] == []
    saved = clips.load_clips(folder)
    assert [(c["start_s"], c["end_s"], c["note"]) for c in saved] == [
        (2.0, 5.0, "auto: red 0.33"), (5.0, 7.0, ""), (7.0, 10.0, "auto: red 0.33")]
    # reject the other class's suggestion: no clip, no longer offered
    r = client.post("/p/p/clips/suggest/decide", json={
        "video": code, "class": "also red", "start_s": 0.0, "end_s": 20.0, "score": 0.33, "decision": "reject"})
    assert r.json()["added"] == [] and r.json()["classes"][1]["open"] == 0
    assert len(clips.load_clips(folder)) == 3
    # Accept all on a class with nothing open adds nothing
    r = client.post(f"/p/p/clips/suggest/accept-all?v={code}", json={"class": "red"})
    assert r.json()["accepted_clips"] == 0
    # the accepted clips are in Extract's plan like any clip (D17)
    from app import db
    from app.stages import ingest
    conn = db.connect(folder / "state.sqlite")
    samples, _ = extract.sample_plan(ingest.added(conn), clips.load_clips(folder), 2.0, 300)
    conn.close()
    assert [s["t"] for s in samples] == [2.0, 4.0, 5.0, 7.0, 9.0]
    page = client.get(f"/p/p/clips?v={code}").text
    assert "<b>A</b> accepts" in page and "data-decide=" in page
    bad = client.post("/p/p/clips/suggest/decide", json={"video": code, "class": "red", "start_s": 1,
                                                       "end_s": 1.2, "score": 0, "decision": "accept"})
    assert bad.status_code == 400


def test_accept_all_accepts_every_open_suggestion_of_the_class(tmp_path, monkeypatch):
    client, lib, folder = project(tmp_path, monkeypatch, seconds=20)
    client.post("/p/p/clips/suggest/classes", json={"classes": [{"name": "red", "prompts": ["red"],
                                                                 "threshold": 0.0}]})
    client.post("/p/p/clips/screen", data={"v": ""})
    assert wait_for(lambda: status(client)["job"].get("state") == "done", 60)
    r = client.post("/p/p/clips/suggest/accept-all", json={"class": "red"})
    assert r.json()["accepted_clips"] == 1 and r.json()["classes"][0]["open"] == 0
    saved = clips.load_clips(folder)
    assert len(saved) == 1 and saved[0]["note"].startswith("auto: red ") and saved[0]["start_s"] == 0.0
    assert client.post("/p/p/clips/suggest/accept-all", json={"class": "nope"}).status_code == 404


def test_an_unreadable_decisions_file_stops_decisions_and_is_never_saved_over(tmp_path, monkeypatch):
    client, lib, folder = project(tmp_path, monkeypatch, seconds=20)
    client.post("/p/p/clips/suggest/classes", json={"classes": [{"name": "red", "prompts": ["red"],
                                                                 "threshold": 0.0}]})
    client.post("/p/p/clips/screen", data={"v": ""})
    assert wait_for(lambda: status(client)["job"].get("state") == "done", 60)
    code = client.get("/p/p/clips/status").json().popitem()[0]
    ok = {"video": code, "class": "red", "start_s": 0.0, "end_s": 6.0, "score": 0.3, "decision": "reject"}
    assert client.post("/p/p/clips/suggest/decide", json=ok).status_code == 200
    p = folder / "screen_decisions.json"
    good = p.read_text()
    bad = good[: len(good) // 2]                                  # a truncated file
    p.write_text(bad)
    page = client.get("/p/p/clips").text
    assert "screen_decisions.json cannot be read" in page and "Set it aside" in page
    for r in (client.post("/p/p/clips/suggest/decide", json={**ok, "decision": "accept"}),
              client.post("/p/p/clips/suggest/accept-all", json={"class": "red"}),
              client.get(f"/p/p/clips/suggest?v={code}")):
        assert r.status_code == 409 and "screen_decisions.json cannot be read" in r.json()["error"]
    assert p.read_text() == bad and clips.load_clips(folder) == []   # nothing written, no clip added
    # Set it aside keeps the bad file and leaves the readable class list where it is
    client.post("/p/p/clips/suggest/set-aside", data={"v": ""})
    assert not p.exists() and [x.read_text() for x in folder.glob("screen_decisions.json.bad-*")] == [bad]
    assert (folder / "screen_classes.json").exists()
    assert client.post("/p/p/clips/suggest/decide", json=ok).status_code == 200
