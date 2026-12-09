"""S5 bite 6: the Export page and the export job (on the job module), on synthetic frames labeled
by the fake SAM and reviewed through the Review page's routes."""

from tests.test_clips import wait_for
from tests.test_review_page import F, labeled


def accept_all(client, n=2):
    for i in range(n):
        f = f"v_aaaaaa_{i}.png"
        v = client.get(f"/p/p/labels/frame/{f}").json()
        if v["untagged"]:
            client.post(f"/p/p/labels/act/{f}", json={"action": "class", "mask_ids": v["untagged"],
                                                       "class_id": 1})
        assert client.post(f"/p/p/labels/act/{f}", json={"action": "accept"}).status_code == 200


def test_export_page_runs_the_job_and_shows_the_checks(tmp_path):
    client, folder = labeled(tmp_path)
    page = client.get("/p/p/export").text
    assert "No dataset made yet." in page and "<b>0</b> accepted frames" in page
    r = client.post("/p/p/export/start", follow_redirects=False)
    assert r.status_code == 303 and "No+accepted+frames" in r.headers["location"]
    accept_all(client)
    assert client.post("/p/p/export/start", follow_redirects=False).status_code == 303
    wait_for(lambda: "Last export" in client.get("/p/p/export").text, 60)
    page = client.get("/p/p/export").text
    assert "PASS" in page and "COCO loads with pycocotools" in page and "mask sizes and ids" in page
    assert "fair split" in page                     # one video: the D43 warning
    assert (folder / "export" / "detector_coco.json").is_file()
    assert (folder / "export" / "summary.json").is_file()
    assert 'href="/p/p/datasets"' in client.get("/p/p/labels").text and 'href="/p/p/export"' not in client.get("/p/p/labels").text
    r = client.get("/p/p/export", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/p/p/datasets#create"
    jobs = client.get("/jobs").text
    assert "Create dataset" in jobs


def test_a_failed_export_newer_than_the_good_one_is_reported(tmp_path):
    """writers.run leaves a failed build in export.failed/ (its summary.json and checks.json);
    the page shows the newer of the two, so a FAIL is never hidden by an older PASS."""
    import json
    client, folder = labeled(tmp_path)
    accept_all(client)
    client.post("/p/p/export/start")
    wait_for(lambda: "Last export" in client.get("/p/p/export").text, 60)
    good = json.loads((folder / "export" / "summary.json").read_text())
    failed = folder / "export.failed"
    failed.mkdir()
    (failed / "summary.json").write_text(json.dumps({**good, "ok": False, "at": "2999-01-01T00:00:00"}))
    (failed / "checks.json").write_text(json.dumps(
        [{"name": "mask sizes and ids", "ok": False, "detail": "1 problem(s): a.png: 10x10"}]))
    page = client.get("/p/p/export").text
    assert "FAIL" in page and "was <b>not</b> replaced" in page and "a.png: 10x10" in page


def test_export_takes_only_the_videos_checked_on_media_ingest(tmp_path):
    """Nick, 2026-12-08: "a new training set with just one video": Export uses the accepted frames of the videos checked
    on Media Ingest, and the dataset records which videos it came from."""
    from app import db
    from app.export import writers
    from app.screen import videos as screen_videos
    client, folder = labeled(tmp_path)
    accept_all(client)
    conn = db.connect(folder / "state.sqlite")
    conn.execute("INSERT OR IGNORE INTO videos (path, path_code, recording) VALUES ('/v/a.MP4', 'aaaaaa', 'a'), "
                 "('/v/b.MP4', 'bbbbbb', 'b')")
    conn.execute("UPDATE frames SET video = '/v/a.MP4', timestamp_ms = 1000 WHERE file = 'v_aaaaaa_0.png'")
    conn.execute("UPDATE frames SET video = '/v/b.MP4', timestamp_ms = 2000 WHERE file = 'v_aaaaaa_1.png'")
    conn.commit()
    screen_videos.set_excluded(folder, {"bbbbbb"} | {r[0] for r in conn.execute(
        "SELECT path_code FROM videos WHERE path NOT IN ('/v/a.MP4', '/v/b.MP4')")})
    assert [f["file"] for f in writers.accepted_frames(conn)] == ["v_aaaaaa_0.png", "v_aaaaaa_1.png"]
    assert "<b>1</b> accepted frames" in client.get("/p/p/datasets").text
    got = writers.run(folder, conn)
    assert got["summary"]["frames"] == 1 and got["summary"]["videos"] == ["/v/a.MP4"]
    screen_videos.set_excluded(folder, {r[0] for r in conn.execute("SELECT path_code FROM videos")})
    import pytest
    with pytest.raises(writers.ExportError, match="checked on Media Ingest"):
        writers.run(folder, conn)
    conn.close()
