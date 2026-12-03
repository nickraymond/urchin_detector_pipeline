"""D125g (Nick, flow mock v5): Run OWL also makes the frames, stills with boxes plus ~10 % empty ones, in one job;
a re-run never moves a frame out."""

import sqlite3

from app.screen import videos
from tests.test_screen import code_of, project, status, wait_for


def frames(folder):
    conn = sqlite3.connect(folder / "state.sqlite")
    rows = dict(conn.execute("SELECT status, COUNT(*) FROM frames GROUP BY status").fetchall())
    conn.close()
    return rows


def test_run_owl_makes_the_frames_with_empties(tmp_path, monkeypatch):
    client, lib, folder = project(tmp_path, monkeypatch, hook="tests.fake_owl:FakeOwlBoxes", seconds=30)
    client.post("/p/p/owl/run")
    assert wait_for(lambda: status(client)["job"].get("state") == "done", 90), status(client)
    vids = [{"path": str(lib / "a.MP4"), "path_code": code_of(folder)}]
    from app.sam import classes
    cl = classes.read(folder)["data"]["classes"]
    prompts = list(dict.fromkeys(p for c in cl if c["kind"] == "object" for p in c["prompts"]))
    boxed = videos.frame_samples(folder, vids, prompts)
    empty = videos.empty_samples(folder, vids, prompts)
    assert boxed
    assert sum(frames(folder).values()) == len(boxed) + len(empty), frames(folder)
    assert not any("dropped" in k or k == "unplanned" for k in frames(folder)), frames(folder)
    assert "frames (" in status(client)["job"].get("message", "")
    # a second run (nothing new to screen) moves nothing out
    before = frames(folder)
    client.post("/p/p/owl/run")
    assert wait_for(lambda: status(client)["job"].get("state") == "done", 90), status(client)
    assert frames(folder) == before


def test_empty_samples_take_every_tenth_still_without_a_box(tmp_path):
    import json
    code = "abc123"
    d = tmp_path / "screen" / code
    d.mkdir(parents=True)
    d.joinpath("stills.jsonl").write_text("".join(json.dumps({"w": i, "t": i * 2.5, "status": "screened", "scores": {},
                                                              "boxes": []}) + "\n" for i in range(40)))
    got = videos.empty_samples(tmp_path, [{"path": "a.MP4", "path_code": code}], ["urchin"])
    assert len(got) == 4


def test_run_owl_refuses_a_project_with_clip_or_filtered_frames(tmp_path, monkeypatch):
    """D125a on Run OWL (QE 14 / lead 8 on PR 242): a project with frames not made from OWL stills, or with a
    frame Extract dropped as blurry, is refused before anything runs; no frame changes."""
    client, lib, folder = project(tmp_path, monkeypatch, hook="tests.fake_owl:FakeOwlBoxes")
    conn = sqlite3.connect(folder / "state.sqlite")
    video = conn.execute("SELECT path FROM videos").fetchone()[0]
    conn.execute("INSERT INTO frames (file, video, timestamp_ms, status) VALUES ('clip_000000_1234.jpg', ?, 1234, "
                 "'dropped_blur')", (video,))
    conn.commit()
    conn.close()
    r = client.post("/p/p/owl/run", follow_redirects=False)
    assert "new+project" in r.headers["location"] and "Run+OWL+makes+frames" in r.headers["location"]
    assert not status(client)["job"]                                    # nothing queued
    assert frames(folder) == {"dropped_blur": 1}                         # untouched, still dropped


def test_foreign_frames_counts_clip_and_filtered_frames(tmp_path, monkeypatch):
    client, lib, folder = project(tmp_path, monkeypatch, hook="tests.fake_owl:FakeOwlBoxes")
    client.post("/p/p/owl/run")
    assert wait_for(lambda: status(client)["job"].get("state") == "done", 90), status(client)
    from app import db
    conn = db.connect(folder / "state.sqlite")
    try:
        assert videos.foreign_frames(folder, conn) == 0                  # OWL-made frames only: a re-run is fine
        conn.execute("UPDATE frames SET status = 'dropped_duplicate' WHERE rowid = (SELECT MIN(rowid) FROM frames)")
        assert videos.foreign_frames(folder, conn) == 1
    finally:
        conn.close()
