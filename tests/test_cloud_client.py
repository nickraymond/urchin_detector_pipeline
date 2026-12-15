"""Build 4, SI bite 1: the dashboard client against the stand-in (app/cloud). No image is opened and nothing
leaves 127.0.0.1."""

import ast
import json
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from app import config
from app.cloud import settings
from app.cloud.client import PREFIX, Client, CloudError
from app.cloud.standin import StandIn

KEY = "nrk_test_key_123"


@pytest.fixture
def server():
    s = StandIn(KEY).start()
    yield s
    s.stop()


@pytest.fixture
def client(server):
    return Client(server.url, KEY, timeout=5)


def manifest(media_ids, source="auto_label"):
    return {"source": source, "generator": {"owl": "owlv2", "sam": "sam3", "rules": "v2"}, "model_version": "",
            "classes": [{"id": 1, "name": "purple urchin"}], "produced_at": "2026-12-13T23:00:00Z",
            "produced_by": "tester@laptop", "review": "none", "media_ids": media_ids}


def put(url, data, content_type="application/json"):
    with urllib.request.urlopen(urllib.request.Request(url, data=data, method="PUT",
                                                       headers={"Content-Type": content_type})) as r:
        return r.status


def put_etag(url, data):
    with urllib.request.urlopen(urllib.request.Request(url, data=data, method="PUT")) as r:
        return r.headers["ETag"]


def get(url):
    with urllib.request.urlopen(url) as r:
        return r.read()


def test_prefix_is_the_local_path():
    assert PREFIX == "/api/v1/ml/local"      # Nick, 2026-12-13: /api/v1/ml stays free for the remote version


def test_lists_orgs_cameras_and_media_across_pages(server, client):
    st = server.state
    org, other = st.add_org("Reef team"), st.add_org("Bay team")
    st.add_camera(org, "cam-A", lat=37.6, lon=-122.3)
    ids = [st.add_media(org, b"img%d" % i, camera_id="cam-A", captured_at=f"2026-12-01T00:{i // 60:02d}:{i % 60:02d}Z")
           for i in range(230)]                       # three pages of 100
    st.add_media(other, b"not yours")
    assert {o["name"] for o in client.orgs()} == {"Reef team", "Bay team"}
    assert [c["camera_id"] for c in client.cameras(org)] == ["cam-A"]
    got = list(client.media(org))
    assert [m["media_id"] for m in got] == ids
    assert get(got[7]["url"]) == b"img7" and got[7]["bytes"] == 4 and len(got[7]["sha256"]) == 64


def test_media_filters_and_a_video_item(server, client):
    st = server.state
    org = st.add_org("Reef team")
    st.add_media(org, b"a", camera_id="c1", captured_at="2026-12-01T10:00:00Z")
    st.add_media(org, b"b", camera_id="c2", captured_at="2026-12-02T10:00:00Z")
    clip = st.add_media(org, b"web copy", kind="video", content_type="video/mp4",      # a person's upload
                        captured_at="2026-12-03T10:00:00Z", width=3840, height=2160, fps=29.97, frame_count=90,
                        duration_s=3.0, original=b"the hevc upload")
    assert len(list(client.media(org, camera_id="c1"))) == 1
    assert len(list(client.media(org, kind="image"))) == 2
    assert len(list(client.media(org, time_from="2026-12-02T00:00:00Z", time_to="2026-12-02T23:59:59Z"))) == 1
    item = client.media_item(org, clip)
    assert (item["kind"], item["frame_count"], item["width"]) == ("video", 90, 3840)
    assert get(item["url"]) == b"web copy" and get(item["original_url"]) == b"the hevc upload"
    cam = st.add_media(org, b"\x00\x00\x00\x01raw stream", kind="video", content_type="video/h264", camera_id="c1",
                       captured_at="2026-12-04T10:00:00Z", original=b"small browser copy")
    item = client.media_item(org, cam)      # a camera video: url is the original, playback_url the small copy
    assert get(item["url"]) == b"\x00\x00\x00\x01raw stream" and get(item["playback_url"]) == b"small browser copy"
    assert "original_url" not in item
    with pytest.raises(CloudError) as e:
        list(client.media(org, kind="audio"))
    assert e.value.code == "bad_kind"


def test_publish_a_result_set_end_to_end(server, client):
    st = server.state
    org = st.add_org("Bay team")
    media = [st.add_media(org, b"still")]
    coco = json.dumps({"images": [], "annotations": []}).encode()
    files = [{"name": "annotations.coco.json", "bytes": len(coco), "sha256": "0" * 64, "content_type": "application/json"}]
    made = client.create_result_set(org, manifest(media), files, idempotency_key="run 1")
    assert made["state"] == "uploading" and [u["name"] for u in made["files"]] == ["annotations.coco.json"]
    again = client.create_result_set(org, manifest(media), files, idempotency_key="run 1")
    assert again["result_set_id"] == made["result_set_id"]          # same key, same body: the same set
    with pytest.raises(CloudError) as e:
        client.create_result_set(org, manifest(media, source="model"), files, idempotency_key="run 1")
    assert (e.value.status, e.value.code) == (422, "idempotency_mismatch")
    with pytest.raises(CloudError) as e:                             # nothing uploaded yet
        client.complete_result_set(org, made["result_set_id"])
    assert e.value.status == 422
    assert put(made["files"][0]["upload_url"], coco) == 200
    assert client.complete_result_set(org, made["result_set_id"])["state"] == "ready"
    stored = st.result_sets[made["result_set_id"]]
    assert stored["files"]["annotations.coco.json"]["data"] == coco and stored["manifest"]["source"] == "auto_label"
    with pytest.raises(CloudError) as e:                             # a ready set never changes
        client.complete_result_set(org, made["result_set_id"])
    assert (e.value.status, e.value.code) == (409, "wrong_state")


def test_another_customers_ids_answer_404(server, client):
    st = server.state
    org, other = st.add_org("Reef team"), st.add_org("Bay team")
    theirs = st.add_media(other, b"x")
    with pytest.raises(CloudError) as e:
        client.media_item(org, theirs)
    assert (e.value.status, e.value.code) == (404, "media_not_found") and e.value.hint
    with pytest.raises(CloudError) as e:                             # a manifest may not name their media either
        client.create_result_set(org, manifest([theirs]), [{"name": "a.json", "bytes": 1}], idempotency_key="k")
    assert e.value.status == 422
    with pytest.raises(CloudError) as e:
        list(client.cameras("org_unknown"))
    assert e.value.status == 404


def test_errors_carry_a_hint_and_never_the_key(server):
    wrong = Client(server.url, "wrong-key-456", timeout=5)
    with pytest.raises(CloudError) as e:
        list(wrong.orgs())
    assert e.value.status == 401 and "staff key" in e.value.hint and "wrong-key-456" not in str(e.value)
    server.stop()
    gone = Client(server.url, KEY, timeout=2)
    with pytest.raises(CloudError) as e:
        list(gone.orgs())
    assert e.value.code == "unreachable" and "dashboard_url" in e.value.hint and KEY not in str(e.value)
    server.httpd = type("Stopped", (), {"shutdown": lambda self: None, "server_close": lambda self: None})()


def redirector(target: str):
    """A server on 127.0.0.1 that answers every GET with a 302 to `target` and counts what it saw."""
    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            self.server.seen.append(dict(self.headers))
            self.send_response(302)
            self.send_header("Location", target + self.path)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *_):
            pass
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
    httpd.seen = []
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


def test_a_redirect_is_refused_and_the_key_goes_nowhere_else(server):
    """QC PR 299 finding 1: urllib would follow the 302 and resend Authorization to the other host."""
    catcher = redirector("http://127.0.0.1:1")            # where the "dashboard" points: must never be asked
    front = redirector(f"http://127.0.0.1:{catcher.server_address[1]}")
    try:
        client = Client(f"http://127.0.0.1:{front.server_address[1]}", KEY, timeout=5)
        with pytest.raises(CloudError) as e:
            list(client.orgs())
        assert (e.value.code, e.value.status) == ("redirected", 302) and "dashboard_url" in e.value.hint
        assert len(front.seen) == 1 and catcher.seen == [] and KEY not in str(e.value)
    finally:
        for h in (front, catcher):
            h.shutdown()
            h.server_close()


def test_the_stand_in_names_what_is_wrong_with_a_result_set(server, client):
    org = server.state.add_org("Bay team")
    good = [{"name": "a.json", "bytes": 1}]
    for man, files, word in ((dict(manifest([]), source="guess"), good, "source"),
                             ({k: v for k, v in manifest([]).items() if k != "review"}, good, "review"),
                             (manifest([]), [], "files"), (manifest([]), [{"name": "../a", "bytes": 1}], "name"),
                             (manifest([]), [{"name": "a", "bytes": True}], "bytes"),
                             (manifest("med_x"), good, "media_ids")):
        with pytest.raises(CloudError) as e:
            client.create_result_set(org, man, files, idempotency_key=word)
        assert e.value.status == 422 and word in e.value.message


def test_an_id_cannot_change_the_path(client):
    for bad in ("../orgs", "a/b", "", "x?y=1", "a b"):
        with pytest.raises(CloudError) as e:
            client.media_item("org_1", bad)
        assert e.value.code == "bad_id"


def test_the_key_only_travels_over_https_or_to_this_laptop():
    assert Client("https://dash.example.org", KEY).base == "https://dash.example.org" + PREFIX
    Client("http://127.0.0.1:9", KEY)
    for url in ("http://dash.example.org", "ftp://x", "https://u:p@dash.example.org", "https://dash.example.org/?a=1"):
        with pytest.raises(CloudError):
            Client(url, KEY)
    with pytest.raises(CloudError):
        Client("https://dash.example.org", "two words")


def test_settings_table_and_key_file(tmp_path):
    assert not settings.parse(None).configured and not settings.parse(None).problems      # absent: cloud is off
    good = settings.parse({"dashboard_url": "https://dash.example.org/", "staff_key_file": str(tmp_path / "k")})
    assert good.configured and good.dashboard_url == "https://dash.example.org"
    assert any("must not sit in config.local.toml" in p for p in settings.parse(
        {"dashboard_url": "https://d.example.org", "staff_key_file": "k", "staff_key": "secret"}).problems)
    assert settings.parse({"dashboard_url": "http://d.example.org", "staff_key_file": "k"}).problems
    key_file = tmp_path / "k"
    assert "Cannot read" in settings.read_key(key_file)[1]
    key_file.write_text(KEY + "\n")
    key_file.chmod(0o644)
    assert "chmod 600" in settings.read_key(key_file)[1]
    key_file.chmod(0o600)
    assert settings.read_key(key_file) == (KEY, None)


def test_key_file_inside_the_repo_is_refused_and_windows_skips_the_mode_check(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    (repo / "sub").mkdir(parents=True)
    inside = repo / "sub" / "staff_key"
    inside.write_text(KEY)
    inside.chmod(0o600)
    assert "inside the repo" in settings.read_key(inside, repo=repo)[1]
    assert "inside the repo" in settings.read_key(settings.REPO / "config.local.toml")[1]     # the real repo too
    outside = tmp_path / "k"
    outside.write_text(KEY)
    outside.chmod(0o644)
    monkeypatch.setattr(settings, "OWNER_MODES", False)         # as on Windows, where st_mode carries no such bits
    assert settings.read_key(outside, repo=repo) == (KEY, None)


def test_config_reads_the_cloud_table(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    cfg_file = tmp_path / "config.local.toml"
    cfg_file.write_text(f'data_dir = "{data}"\nvideo_roots = []\n[cloud]\ndashboard_url = "http://example.org"\n'
                        'staff_key_file = "~/k"\n')
    cfg = config.load(cfg_file)
    assert cfg.ok and not cfg.cloud.configured and any("plain http" in w for w in cfg.warnings)
    cfg_file.write_text(f'data_dir = "{data}"\nvideo_roots = []\n')
    assert config.load(cfg_file).cloud.dashboard_url is None and not config.load(cfg_file).warnings


def test_cloud_imports_nothing_else_from_the_app():
    for f in (Path(__file__).parent.parent / "app" / "cloud").glob("*.py"):
        for node in ast.walk(ast.parse(f.read_text())):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else \
                [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            for name in names:
                assert not name.startswith("app") or name.startswith("app.cloud"), f"{f.name} imports {name}"


# -- calls 7 to 11: an uploaded video gets its web copy from this laptop (D168) -------------------------------
MEASURED = {"width": 1920, "height": 1080, "fps": 30.0, "frame_count": 90, "duration_s": 3.0,
            "converter": {"ffmpeg": "7.1", "settings": "libx264 crf 18 yuv420p cfr faststart"}}


def _send_web_copy(client, media_id, lease_id, web):
    import hashlib
    links = client.web_copy_links(media_id, lease_id, len(web), hashlib.sha256(web).hexdigest())
    size = links["part_bytes"]
    return [{"part_number": p["part_number"], "etag": put_etag(p["url"], web[(p["part_number"] - 1) * size:][:size])}
            for p in links["parts"]]


def test_uploaded_video_goes_from_waiting_to_ready(server, client):
    server.state.part_bytes = 4
    org = server.state.add_org("Reef Check")
    media_id = server.state.add_upload(org, b"ORIGINAL-HEVC", captured_at="2026-12-01T10:00:00Z", lat=36.6, lon=-121.9)
    assert list(client.media(org)) == []                       # only ready items are listed
    with pytest.raises(CloudError) as e:
        client.media_item(org, media_id)
    assert e.value.status == 404
    (waiting,) = client.conversions()
    assert waiting["media_id"] == media_id and waiting["org_id"] == org and waiting["bytes"] == 13
    lease = client.claim_conversion(media_id)
    assert get(lease["original_url"]) == b"ORIGINAL-HEVC"
    assert list(client.conversions()) == []                    # claimed: no longer offered
    web = b"WEB-COPY-H264"                                     # 13 bytes = 4 parts of 4
    parts = _send_web_copy(client, media_id, lease["lease_id"], web)
    assert len(parts) == 4
    item = client.complete_conversion(media_id, lease["lease_id"], parts, MEASURED)
    assert item["media_id"] == media_id and item["source"] == "upload" and item["camera_id"] is None
    assert (item["frame_count"], item["fps"], item["bytes"]) == (90, 30.0, len(web))
    assert get(item["url"]) == web and get(item["original_url"]) == b"ORIGINAL-HEVC"
    assert client.complete_conversion(media_id, lease["lease_id"], parts, MEASURED)["media_id"] == media_id   # repeat is safe
    (listed,) = client.media(org, kind="video")
    assert listed["media_id"] == media_id and listed["lat"] == 36.6


def test_claims_renew_expire_and_refuse_a_second_run(server, client):
    org = server.state.add_org("Reef Check")
    media_id = server.state.add_upload(org, b"ORIGINAL")
    first = client.claim_conversion(media_id)
    assert client.claim_conversion(media_id, first["lease_id"])["lease_id"] == first["lease_id"]     # renew
    with pytest.raises(CloudError) as e:
        client.claim_conversion(media_id)                      # another run
    assert e.value.status == 409 and e.value.hint
    server.state.expire_leases()
    assert [w["media_id"] for w in client.conversions()] == [media_id]      # offered again
    with pytest.raises(CloudError) as e:
        client.web_copy_links(media_id, first["lease_id"], 5, "0" * 64)     # the stale lease is refused
    assert e.value.status == 409
    second = client.claim_conversion(media_id)
    assert second["lease_id"] != first["lease_id"]


def test_complete_refuses_a_missing_part_and_fail_is_recorded(server, client):
    server.state.part_bytes = 4
    org = server.state.add_org("Reef Check")
    media_id = server.state.add_upload(org, b"ORIGINAL")
    lease = client.claim_conversion(media_id)
    parts = _send_web_copy(client, media_id, lease["lease_id"], b"12345678")
    with pytest.raises(CloudError) as e:
        client.complete_conversion(media_id, lease["lease_id"], parts[:1], MEASURED)
    assert e.value.status == 409 and e.value.code == "part_missing"
    with pytest.raises(CloudError) as e:
        client.complete_conversion(media_id, lease["lease_id"], parts, {**MEASURED, "frame_count": None})
    assert e.value.status == 422
    client.fail_conversion(media_id, lease["lease_id"], "ffmpeg_failed", "ffmpeg could not read the file")
    assert server.state.media[org][media_id]["error"]["code"] == "ffmpeg_failed"
    assert client.fail_conversion(media_id, lease["lease_id"], "ffmpeg_failed", "again")["state"] == "conversion_failed"
    other = server.state.add_upload(org, b"ORIGINAL-2")
    other_lease = client.claim_conversion(other)["lease_id"]
    with pytest.raises(CloudError) as e:
        client.web_copy_links(other, other_lease, 5, "nothex")      # a SHA-256 must be 64 hex characters
    assert e.value.status == 422
    assert list(client.conversions()) == [] and list(client.media(org)) == []


def test_sixth_claim_fails_the_video(server, client):
    org = server.state.add_org("Reef Check")
    media_id = server.state.add_upload(org, b"ORIGINAL")
    for _ in range(5):
        client.claim_conversion(media_id)
        server.state.expire_leases()
    with pytest.raises(CloudError) as e:
        client.claim_conversion(media_id)
    assert e.value.code == "too_many_attempts"
    assert server.state.media[org][media_id]["state"] == "conversion_failed"
