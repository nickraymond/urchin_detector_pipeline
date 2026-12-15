"""Build 4, SI bite 4b: Publish to Nereus on the Export page, against the stand-in dashboard (D175). The project is
synthetic: stills imported from the stand-in, SAM results written by hand; nothing leaves 127.0.0.1."""

import io
import json
import sqlite3

import numpy as np
import pytest
from PIL import Image

from app import config
from app.cloud.standin import StandIn
from app.sam import classes, results
from tests.test_app_skeleton import client_for
from tests.test_clips import wait_for

KEY = "nrk_test_key_123"
W, H = 80, 60


def jpeg(colour):
    buf = io.BytesIO()
    Image.new("RGB", (W, H), colour).save(buf, "JPEG")
    return buf.getvalue()


@pytest.fixture
def setup(tmp_path):
    server = StandIn(KEY).start()
    st = server.state
    org = st.add_org("Bay team")
    st.add_camera(org, "cam-7", "Pier camera")
    ids = [st.add_media(org, jpeg((200, 30, 30)), camera_id="cam-7", captured_at="2026-12-01T10:00:00Z"),
           st.add_media(org, jpeg((30, 200, 30)), camera_id="cam-7", captured_at="2026-12-02T10:00:00Z")]
    data = tmp_path / "data"
    data.mkdir()
    key_file = tmp_path / "staff_key"
    key_file.write_text(KEY + "\n")
    key_file.chmod(0o600)
    cfg = tmp_path / "config.local.toml"
    cfg.write_text(f'video_roots = {json.dumps([str(tmp_path)])}\ndata_dir = "{data}"\n'
                   f'[cloud]\ndashboard_url = "{server.url}"\nstaff_key_file = "{key_file}"\n')
    client = client_for(cfg)
    client.post("/projects", data={"name": "p"})
    yield client, server, org, ids, data / "projects" / "p", config.load(cfg)
    client.app.state.close_jobs()
    server.stop()


def import_all(client, org):
    client.post("/p/p/ingest/nereus", data={"org": org}, follow_redirects=False)
    assert wait_for(lambda: "imported" in client.get("/p/p/ingest").text, 60)


def add_sam_results(folder):
    """What a SAM run leaves: one sea star on every frame of the project."""
    parsed = classes.parse(classes.DEFAULT_FILE.read_text())
    classes.save(folder, classes.DEFAULT_FILE.read_text())
    unit = {u["key"]: u for u in classes.run_units(parsed["classes"])}["sea star"]
    conn = sqlite3.connect(folder / "state.sqlite")
    files = [r[0] for r in conn.execute("SELECT file FROM frames ORDER BY file")]
    conn.close()
    for f in files:
        results.write_frame(folder, f, W, H, parsed["settings"], {"sea star": {"unit": unit, "seconds": 0.1, "dets": [
            {"prompt": "p", "score": 0.7, "box": [50, 30, 60, 40], "mask": np.ones((10, 10), bool)}]}})
    return files


def test_publish_auto_labels_and_a_second_press_sends_nothing(setup):
    client, server, org, ids, folder, cfg = setup
    page = client.get("/p/p/export").text
    assert "Publish to Nereus" in page and "Import media" in page          # nothing imported yet: no button
    r = client.post("/p/p/export/publish", data={"what": "auto"}, follow_redirects=False)
    assert "publish_error=no_import" in r.headers["location"]
    import_all(client, org)
    assert len(add_sam_results(folder)) == 2
    page = client.get("/p/p/export").text
    assert "Publish auto-labels" in page and "<b>2</b> frames with SAM results" in page and KEY not in page
    r = client.post("/p/p/export/publish", data={"what": "reviewed"}, follow_redirects=False)
    assert "publish_error=no_export" in r.headers["location"]
    assert "Press Export first" in client.get("/p/p/export?publish_error=no_export").text
    r = client.post("/p/p/export/publish", data={"what": "auto"}, follow_redirects=False)
    assert "publish_error" not in r.headers["location"]
    assert wait_for(lambda: "Published as" in client.get("/p/p/export").text, 60)
    ((rs_id, rs),) = server.state.result_sets.items()
    assert rs["state"] == "ready" and rs["org_id"] == org
    m = rs["manifest"]
    assert (m["source"], m["review"]) == ("auto_label", "none") and sorted(m["media_ids"]) == sorted(ids)
    assert m["generator"]["sam"] in classes.MODELS and "owlv2" in m["generator"]["owl"] and m["produced_by"] == "Nereus labeling machine"
    page = client.get("/p/p/export").text
    assert rs_id in page and "2 frames, 2 objects" in page and KEY not in page
    assert "read back and matched (1 file)" in page and "Delete from Nereus" in page
    jc = client.app.state.jobctl(cfg)
    assert KEY not in json.dumps(jc.latest("nereus_publish"))
    client.post("/p/p/export/publish", data={"what": "auto"}, follow_redirects=False)      # nothing changed
    assert wait_for(lambda: "nothing was sent" in client.get("/p/p/export").text, 60)
    assert len(server.state.result_sets) == 1
    assert "Publish to Nereus" in client.get("/jobs").text


def test_refusals_and_a_project_without_cloud_settings(setup, tmp_path):
    client, server, org, ids, folder, cfg = setup
    r = client.post("/p/p/export/publish", data={"what": "everything"}, follow_redirects=False)
    assert "publish_error=what" in r.headers["location"]
    assert "<script>" not in client.get("/p/p/export?publish_error=<script>").text.split("Publish to Nereus")[1]
    import_all(client, org)
    add_sam_results(folder)
    server.state.key = "another-key"                                       # the dashboard no longer takes this key
    client.post("/p/p/export/publish", data={"what": "auto"}, follow_redirects=False)
    jc = client.app.state.jobctl(cfg)
    assert wait_for(lambda: jc.latest("nereus_publish")["state"] == "error", 60)
    assert server.state.result_sets == {} and "Press Publish again" in client.get("/p/p/export").text
    client.app.state.close_jobs()
    plain = tmp_path / "plain.toml"
    (tmp_path / "data2").mkdir()
    plain.write_text(f'video_roots = {json.dumps([str(tmp_path)])}\ndata_dir = "{tmp_path / "data2"}"\n')
    other = client_for(plain)
    other.post("/projects", data={"name": "p"})
    assert "Not connected" in other.get("/p/p/export").text.split("Publish to Nereus")[1]
    r = other.post("/p/p/export/publish", data={"what": "auto"}, follow_redirects=False)
    assert "publish_error=not_connected" in r.headers["location"]
    other.app.state.close_jobs()


def test_accepted_frames_publish_as_reviewed_after_an_export(setup):
    from app import db
    from app.review import state
    client, server, org, ids, folder, cfg = setup
    import_all(client, org)
    files = add_sam_results(folder)
    conn = db.connect(folder / "state.sqlite")
    state.accept(conn, folder, files[0], classes.parse(classes.DEFAULT_FILE.read_text())["classes"])
    conn.commit()
    conn.close()
    client.post("/p/p/export/start", follow_redirects=False)
    assert wait_for(lambda: "export PASS" in client.get("/p/p/export").text, 60), client.get("/p/p/export").text[-1500:]
    assert "<b>1</b> frames in the last export" in client.get("/p/p/export").text
    client.post("/p/p/export/publish", data={"what": "reviewed"}, follow_redirects=False)
    assert wait_for(lambda: "Published as" in client.get("/p/p/export").text, 60)
    ((rs_id, rs),) = server.state.result_sets.items()
    assert rs["manifest"]["review"] == "spot_checked" and len(rs["manifest"]["media_ids"]) == 1     # D170
    assert rs["manifest"]["generator"]["rules"].startswith("urchin_detector_pipeline@")
    assert "1 frame, 1 object" in client.get("/p/p/export").text
    client.post("/p/p/export/publish", data={"what": "reviewed", "full": "1"}, follow_redirects=False)
    jc = client.app.state.jobctl(cfg)
    idle = lambda: jc.latest("nereus_publish")["state"] == "done"      # noqa: E731  a press during a job is refused
    assert wait_for(lambda: len(server.state.result_sets) == 2 and idle(), 60)     # the person said every class
    assert sorted(r["manifest"]["review"] for r in server.state.result_sets.values()) == ["full", "spot_checked"]
    client.post("/p/p/export/publish", data={"what": "auto", "full": "1"}, follow_redirects=False)
    assert wait_for(lambda: len(server.state.result_sets) == 3 and idle(), 60)     # full is never taken for auto
    assert sorted(r["manifest"]["review"] for r in server.state.result_sets.values())[1] == "none"
    assert 'class="primary"' not in client.get("/p/p/export").text.split("Publish to Nereus")[1]


def test_a_frame_from_the_middle_of_a_camera_video_keeps_its_frame_number(setup, tmp_path):
    from app import db
    from tests.test_nereus_import_page import h264
    client, server, org, ids, folder, cfg = setup
    cam = server.state.add_media(org, h264(tmp_path), kind="video", content_type="video/h264", camera_id="cam-7",
                                 captured_at="2026-12-03T10:00:00Z")           # 20 frames, timed at 30 a second
    import_all(client, org)
    conn = db.connect(folder / "state.sqlite")
    (video,) = [r[0] for r in conn.execute("SELECT path FROM videos")]
    assert video.endswith(f"{cam}.mp4")
    conn.execute("INSERT INTO frames (file, video, timestamp_ms, status) VALUES ('mid.jpg', ?, 400, 'kept')", (video,))
    conn.commit()
    conn.close()
    add_sam_results(folder)
    client.post("/p/p/export/publish", data={"what": "auto"}, follow_redirects=False)
    assert wait_for(lambda: "Published as" in client.get("/p/p/export").text, 60)
    ((rs_id, rs),) = server.state.result_sets.items()
    doc = json.loads(rs["files"]["annotations.coco.json"]["data"])
    (frame,) = [i for i in doc["images"] if i["media_id"] == cam]
    assert frame["frame_index"] == 12 and "time_s" not in frame               # 0.4 s at 30 a second; no time claimed
    assert cam in rs["manifest"]["media_ids"]


def test_delete_from_nereus_removes_the_set_and_the_same_labels_publish_again(setup):
    client, server, org, ids, folder, cfg = setup
    import_all(client, org)
    add_sam_results(folder)
    client.post("/p/p/export/publish", data={"what": "auto"}, follow_redirects=False)
    assert wait_for(lambda: "Published as" in client.get("/p/p/export").text, 60)
    (first,) = server.state.result_sets
    (key,) = [p.name for p in (folder / "published").iterdir()]
    r = client.post("/p/p/export/publish/delete", data={"key": "../" + key}, follow_redirects=False)
    assert "publish_error=no_set" in r.headers["location"] and first in server.state.result_sets
    server.state.key = "another key"                                    # the dashboard refuses: said on the page, once
    r = client.post("/p/p/export/publish/delete", data={"key": key}, follow_redirects=False)
    page = client.get(r.headers["location"]).text
    assert "Not deleted:" in page and KEY not in page and first in server.state.result_sets
    assert "Not deleted:" not in client.get(r.headers["location"]).text
    server.state.key = KEY
    r = client.post("/p/p/export/publish/delete", data={"key": key}, follow_redirects=False)
    assert "publish_error" not in r.headers["location"] and server.state.result_sets == {}
    page = client.get("/p/p/export").text
    table = page.split('id="published"')[1]
    assert "withdrawn" in table and f"<code>{first}</code> deleted" in table and "not sent yet" not in table
    assert "since deleted from Nereus" in page.split('id="published"')[0]      # the job line names a set now gone
    assert "since deleted from Nereus" in client.get("/p/p/live/nereus_publish").text      # and stays after a refresh
    made = json.loads((folder / "published" / key / "publish.json").read_text())
    made["sent_at"] = "2026-01-01T00:00:00Z"                                    # as if the first publish was long ago
    (folder / "published" / key / "publish.json").write_text(json.dumps(made))
    client.post("/p/p/export/publish", data={"what": "auto"}, follow_redirects=False)
    assert wait_for(lambda: len(server.state.result_sets) == 1, 60)
    assert first not in server.state.result_sets
    assert wait_for(lambda: "read back and matched" in client.get("/p/p/export").text
                    and "since deleted" not in client.get("/p/p/export").text, 60)
    again = json.loads((folder / "published" / key / "publish.json").read_text())
    assert again["sent_at"] > "2026-12" and again["withdrawn"] == [first]      # the time of this publish, not the first
    assert "2026-01-01" not in client.get("/p/p/export").text
