"""Build 4, SI bite 2b: Import from Nereus on the Media Ingest page, against the stand-in dashboard. The stills are
tiny synthetic images; nothing leaves 127.0.0.1."""

import io
import json
import sqlite3

import pytest
from PIL import Image

from app.cloud.standin import StandIn
from app.stages import nereus_import_worker
from tests.test_app_skeleton import client_for
from tests.test_clips import wait_for

KEY = "nrk_test_key_123"


def jpeg(colour):
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), colour).save(buf, "JPEG")
    return buf.getvalue()


@pytest.fixture
def setup(tmp_path):
    server = StandIn(KEY).start()
    st = server.state
    org = st.add_org("Bay team")
    st.add_org("Reef Check")
    st.add_camera(org, "cam-7", "Pier camera")
    ids = [st.add_media(org, jpeg((200, 30, 30)), camera_id="cam-7", captured_at="2026-12-01T10:00:00Z"),
           st.add_media(org, jpeg((30, 200, 30)), camera_id="cam-7", captured_at="2026-12-02T10:00:00Z"),
           st.add_media(org, jpeg((30, 30, 200)), camera_id="cam-7", captured_at="2026-12-09T10:00:00Z"),
           st.add_media(org, b"\x00\x00\x00\x18ftypmp42" + b"v" * 40, kind="video", content_type="video/mp4",
                        camera_id="cam-7", captured_at="2026-12-02T11:00:00Z")]      # a camera's small browser copy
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
    yield client, server, org, ids, data
    server.stop()


def test_pick_a_customer_import_a_span_and_the_stills_are_in_the_project(setup):
    client, server, org, ids, data = setup
    page = client.get("/p/p/ingest").text
    assert "Import from Nereus" in page and "Bay team" in page and "Reef Check" in page
    assert KEY not in page and "Pier camera" not in page           # no camera list before a customer is chosen
    page = client.get(f"/p/p/ingest?org={org}").text
    assert "Pier camera" in page and 'name="date_from"' in page and KEY not in page
    r = client.post("/p/p/ingest/nereus", data={"org": org, "camera": "cam-7", "date_from": "2026-12-01",
                                                 "date_to": "2026-12-02"}, follow_redirects=False)
    assert r.status_code == 303 and "nereus_error" not in r.headers["location"]
    assert wait_for(lambda: "imported"  in client.get(f"/p/p/ingest?org={org}").text, 60)
    page = client.get(f"/p/p/ingest?org={org}").text
    assert "2 new still images and 0 new videos imported" in page and "1 camera video left out" in page
    folder = nereus_import_worker.import_dir(data, org)
    assert sorted(p.name for p in folder.iterdir()) == sorted([f"{ids[0]}.jpg", f"{ids[1]}.jpg", "nereus_import.json"])
    conn = sqlite3.connect(data / "projects" / "p" / "state.sqlite")
    rows = conn.execute("SELECT video FROM frames WHERE status = 'kept' ORDER BY video").fetchall()
    conn.close()
    assert [r[0] for r in rows] == sorted(str(folder / f"{i}.jpg") for i in ids[:2])    # the source Publish matches on
    job = json.loads(next((data / "jobs").rglob("*.json")).read_text()) if list((data / "jobs").rglob("*.json")) else {}
    assert KEY not in json.dumps(job)
    assert "Import from Nereus" in client.get("/jobs").text


def test_refusals_are_said_on_the_page(setup):
    client, server, org, ids, data = setup
    r = client.post("/p/p/ingest/nereus", data={"org": "", "camera": ""}, follow_redirects=False)
    assert "Choose+a+customer" in r.headers["location"]
    r = client.post("/p/p/ingest/nereus", data={"org": org, "date_from": "last week"}, follow_redirects=False)
    assert "must+be+a+date" in r.headers["location"]
    server.state.key = "another-key"                               # the dashboard no longer takes this key
    page = client.get("/p/p/ingest").text
    assert "staff key" in page and KEY not in page


def test_a_project_without_cloud_settings_says_not_connected(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    cfg = tmp_path / "config.local.toml"
    cfg.write_text(f'video_roots = {json.dumps([str(tmp_path)])}\ndata_dir = "{data}"\n')
    client = client_for(cfg)
    client.post("/projects", data={"name": "p"})
    page = client.get("/p/p/ingest").text
    assert "Import from Nereus" in page and "Not connected" in page
    r = client.post("/p/p/ingest/nereus", data={"org": "org_x"}, follow_redirects=False)
    assert "not+connected" in r.headers["location"]
