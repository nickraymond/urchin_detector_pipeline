"""Build 4, SI bite 2e: uploads waiting for their web copy, converted as jobs while the app is open (D174). Against
the stand-in dashboard, on ffmpeg's test pattern; nothing leaves 127.0.0.1."""

import dataclasses
import json

import pytest

from app import config
from app.cloud.standin import StandIn
from app.stages import nereus_convert_worker
from tests.test_app_skeleton import client_for
from tests.test_clips import wait_for
from tests.test_cloud_convert import clip

KEY = "nrk_test_key_123"


@pytest.fixture
def setup(tmp_path):
    server = StandIn(KEY).start()
    server.state.part_bytes = 8 * 1024
    org = server.state.add_org("Reef Check")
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
    (poller,) = client.app.state.nereus_pollers.values()
    yield client, server, org, poller, config.load(cfg), tmp_path
    client.app.state.close_jobs()
    server.stop()


def test_a_waiting_upload_is_listed_converted_and_gone(setup):
    client, server, org, poller, cfg, tmp = setup
    assert "waiting for conversion" not in client.get("/p/p/ingest").text      # nothing seen yet, nothing shown
    media_id = server.state.add_upload(org, clip(tmp / "in.mov"))
    job_id = poller.tick()
    assert job_id and [w["media_id"] for w in poller.waiting] == [media_id]
    assert poller.tick() is None                                               # its job is queued or running
    assert wait_for(lambda: "web copy ready" in client.get("/p/p/ingest").text, 120)
    assert server.state.media[org][media_id]["state"] == "ready"
    assert KEY not in json.dumps(client.app.state.jobctl(cfg).status(job_id))
    assert poller.tick() is None and poller.waiting == []
    page = client.get("/p/p/ingest").text
    assert "waiting for conversion (0)" in page and "322 x 180" in page and KEY not in page
    assert "Convert an uploaded video" in client.get("/jobs").text
    assert "web copy ready" in client.get("/p/p/live/nereus_convert").text
    assert "/pause" not in client.get("/p/p/live/nereus_convert").text         # it cannot pause: no button


def test_nothing_starts_while_another_job_has_the_mac(setup):
    client, server, org, poller, cfg, tmp = setup
    jc = client.app.state.jobctl(cfg)
    jc.runner.stop(join_s=5)                                                   # jobs stay queued
    media_id = server.state.add_upload(org, clip(tmp / "in.mov"))
    client.post("/p/p/ingest/nereus", data={"org": org}, follow_redirects=False)
    assert poller.tick() is None and [w["media_id"] for w in poller.waiting] == [media_id]
    assert media_id in client.get("/p/p/ingest").text
    assert not [j for j in jc.list() if j["kind"] == "nereus_convert"]


def test_a_video_that_fails_is_not_tried_again_at_once_and_a_dead_dashboard_is_said(setup):
    client, server, org, poller, cfg, tmp = setup
    media_id = server.state.add_upload(org, b"\x00\x00\x00\x14ftypqt  " + b"not a video" * 50)
    assert poller.tick()
    jc = client.app.state.jobctl(cfg)
    assert wait_for(lambda: jc.latest("nereus_convert")["state"] == "error", 60)
    assert media_id in (jc.latest("nereus_convert")["message"] or "") + json.dumps(jc.latest("nereus_convert"))
    logs = "".join(p.read_text() for p in (cfg.data_dir / "jobs").rglob("*.log"))
    assert "Traceback" not in logs                                             # a refusal, not a crash
    server.state.media[org][media_id]["state"] = "awaiting_conversion"         # offered again by the dashboard
    assert poller.tick() is None                                               # not for another 30 minutes
    poller.retry_s = 0
    assert poller.tick()
    server.state.key = "another-key"
    assert poller.tick() is None and "staff key" in poller.error


def test_a_pause_file_or_the_switch_holds_conversions_and_the_page_says_why(setup):
    client, server, org, poller, cfg, tmp = setup
    media_id = server.state.add_upload(org, clip(tmp / "in.mov"))
    pause = nereus_convert_worker.pause_file(cfg.data_dir)
    pause.parent.mkdir(parents=True, exist_ok=True)
    pause.touch()                                                              # a run outside the app has the Mac
    assert poller.tick() is None and [w["media_id"] for w in poller.waiting] == [media_id]
    page = client.get("/p/p/ingest").text
    assert "Conversion is held while" in page and "PAUSE" in page
    pause.unlink()
    poller.cloud = dataclasses.replace(poller.cloud, auto_convert=False)
    assert poller.tick() is None and "auto_convert = false" in client.get("/p/p/ingest").text
    assert not [j for j in client.app.state.jobctl(cfg).list() if j["kind"] == "nereus_convert"]
    poller.cloud = dataclasses.replace(poller.cloud, auto_convert=True)
    assert poller.tick()


def test_auto_convert_is_read_from_the_settings_file():
    from app.cloud import settings
    base = {"dashboard_url": "https://example.org", "staff_key_file": "~/k"}
    assert settings.parse(base).auto_convert is True
    assert settings.parse({**base, "auto_convert": False}).auto_convert is False
    assert "auto_convert must be true or false" in settings.parse({**base, "auto_convert": "no"}).problems[0]
