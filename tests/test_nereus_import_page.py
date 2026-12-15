"""Build 4, SI bite 2b: Import from Nereus on the Media Ingest page, against the stand-in dashboard. The stills are
tiny synthetic images; nothing leaves 127.0.0.1."""

import hashlib
import io
import json
import re
import sqlite3
import subprocess
from pathlib import Path

import pytest
from PIL import Image

from app.cloud.standin import StandIn
from app.stages import nereus_import_worker
from tests.test_app_skeleton import client_for
from tests.test_clips import wait_for

KEY = "nrk_test_key_123"


def h264(tmp):
    """A camera's original video as the dashboard serves it: a raw H.264 stream, no container."""
    out = tmp / "cam.h264"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=160x120:rate=10:duration=2",
                    "-c:v", "libx264", "-bf", "0", "-pix_fmt", "yuv420p", "-f", "h264", str(out)], check=True)
    return out.read_bytes()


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
           st.add_media(org, h264(tmp_path), kind="video", content_type="video/h264", camera_id="cam-7",
                        captured_at="2026-12-02T11:00:00Z", original=b"\x00\x00\x00\x18ftypmp42small")]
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
    assert "Import from Nereus" in page and "/p/p/ingest/nereus?" in page
    assert "Bay team" not in page and KEY not in page             # the page itself never asks the dashboard
    form = client.get("/p/p/ingest/nereus").text
    assert "Bay team" in form and "Reef Check" in form and KEY not in form
    assert "Pier camera" not in form                              # no camera list before a customer is chosen
    form = client.get(f"/p/p/ingest/nereus?org={org}").text
    assert "Pier camera" in form and 'name="date_from"' in form and 'class="est"' in form and KEY not in form
    r = client.post("/p/p/ingest/nereus", data={"org": org, "camera": "cam-7", "date_from": "2026-12-01",
                                                 "date_to": "2026-12-02"}, follow_redirects=False)
    assert r.status_code == 303 and "nereus_error" not in r.headers["location"]
    assert wait_for(lambda: "imported"  in client.get(f"/p/p/ingest?org={org}").text, 60)
    page = client.get(f"/p/p/ingest?org={org}").text
    assert "2 new still images and 1 new video imported" in page and "left out" not in page
    folder = nereus_import_worker.import_dir(data, org)
    assert sorted(p.name for p in folder.iterdir()) == sorted([
        f"{ids[0]}.jpg", f"{ids[1]}.jpg", f"{ids[3]}.h264", f"{ids[3]}.mp4", "nereus_import.json"])
    # the camera's raw stream was put in an MP4, frame for frame, and the record says what was measured (D176)
    wrapped = json.loads((folder / "nereus_import.json").read_text())["files"][f"{ids[3]}.mp4"]
    assert (wrapped["media_id"], wrapped["frame_count"], wrapped["width"], wrapped["how"]) == (ids[3], 20, 160, "copied")
    assert wrapped["fps_assumed"] is True and wrapped["made_from"] == f"{ids[3]}.h264"
    mp4 = folder / f"{ids[3]}.mp4"       # the MP4's own size and checksum, not the raw stream's
    assert wrapped["bytes"] == mp4.stat().st_size and wrapped["sha256"] == hashlib.sha256(mp4.read_bytes()).hexdigest()
    assert wrapped["bytes"] != (folder / f"{ids[3]}.h264").stat().st_size
    # a person sees which camera and when, and the video has its picture
    page = client.get(f"/p/p/ingest?org={org}").text
    assert "Pier camera · 2026-12-02 11:00 UTC" in page
    code = re.search(r'/thumbs/([0-9a-f]+)\.jpg', page.split("In this project")[1]).group(1)
    assert client.get(f"/thumbs/{code}.jpg").status_code == 200
    from app.screen import videos
    assert videos.meta(str(mp4)) == {"site": "Pier camera", "date": "26-12-02", "time": "11:00", "diver": ""}
    overview = client.get("/p/p/overview").text
    assert "Import from Nereus" in overview.split('id="older-steps"')[0]       # not folded away
    conn = sqlite3.connect(data / "projects" / "p" / "state.sqlite")
    rows = conn.execute("SELECT video FROM frames WHERE status = 'kept' ORDER BY video").fetchall()
    videos = [r[0] for r in conn.execute("SELECT path FROM videos")]
    conn.close()
    assert [r[0] for r in rows] == sorted(str(folder / f"{i}.jpg") for i in ids[:2])    # the source Publish matches on
    assert videos == [str(folder / f"{ids[3]}.mp4")]
    job = json.loads(next((data / "jobs").rglob("*.json")).read_text()) if list((data / "jobs").rglob("*.json")) else {}
    assert KEY not in json.dumps(job)
    assert "Import from Nereus" in client.get("/jobs").text


def test_a_second_import_adds_only_what_it_asked_for_and_the_page_opens_with_the_dashboard_down(setup):
    client, server, org, ids, data = setup
    client.post("/projects", data={"name": "q"})

    def run(project, day):
        r = client.post(f"/p/{project}/ingest/nereus", data={"org": org, "date_from": day, "date_to": day},
                        follow_redirects=False)
        assert "nereus_error" not in r.headers["location"]
        assert wait_for(lambda: "imported" in client.get(f"/p/{project}/ingest").text, 60)

    def sources(project):
        conn = sqlite3.connect(data / "projects" / project / "state.sqlite")
        rows = conn.execute("SELECT video FROM frames WHERE status = 'kept' ORDER BY video").fetchall()
        conn.close()
        return [Path(r[0]).name for r in rows]

    run("p", "2026-12-01")
    run("q", "2026-12-09")                                         # same customer folder, another day
    assert sources("p") == [f"{ids[0]}.jpg"] and sources("q") == [f"{ids[2]}.jpg"]
    run("q", "2026-12-01")                                         # already in the folder: added, not fetched again
    assert sources("q") == sorted([f"{ids[0]}.jpg", f"{ids[2]}.jpg"])
    server.stop()
    page = client.get("/p/q/ingest")
    assert page.status_code == 200 and "Import from Nereus" in page.text
    assert "No answer from the dashboard" in client.get("/p/q/ingest/nereus").text


def test_refusals_are_said_on_the_page(setup):
    client, server, org, ids, data = setup

    def refused(code, **form):
        r = client.post("/p/p/ingest/nereus", data=form, follow_redirects=False)
        assert f"nereus_error={code}" in r.headers["location"]
        return client.get(r.headers["location"].split("#")[0]).text

    assert "Choose a customer first." in refused("no_customer", org="", camera="")
    assert "From must be a date" in refused("date_from", org=org, date_from="last week")
    assert "To is earlier than From." in refused("date_order", org=org, date_from="2026-12-05", date_to="2026-12-01")
    assert "<script>" not in client.get("/p/p/ingest?nereus_error=<script>x</script>").text.split("Import from Nereus")[1].split("data-load")[0]
    server.state.key = "another-key"                               # the dashboard no longer takes this key
    form = client.get("/p/p/ingest/nereus").text
    assert "staff key" in form and KEY not in form


def test_one_import_per_customer_across_projects(setup):
    client, server, org, ids, data = setup
    client.post("/projects", data={"name": "q"})
    jc = client.app.state.jobctl(__import__("app.config", fromlist=["load"]).load(data.parent / "config.local.toml"))
    jc.runner.stop(join_s=5)                                       # jobs stay queued
    r = client.post("/p/p/ingest/nereus", data={"org": org}, follow_redirects=False)
    assert "nereus_error" not in r.headers["location"]
    r = client.post("/p/q/ingest/nereus", data={"org": org}, follow_redirects=False)
    assert "nereus_error=busy" in r.headers["location"]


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
    assert "nereus_error=not_connected" in r.headers["location"]


HEIC = b"\x00\x00\x00\x18ftypheic" + b"h" * 40
FAKE_SIPS = """#!{python}
# stands in for macOS's sips in tests: writes a small JPEG where --out says (no HEIC is decoded)
import sys
from PIL import Image
args = sys.argv[1:]
assert args[:4] == ["-s", "format", "jpeg", "-s"] and args[6].endswith(".heic"), args
Image.new("RGB", (80, 60), (10, 120, 160)).save(args[args.index("--out") + 1], "JPEG")
"""


def test_phone_photos_untyped_files_and_rows_without_a_checksum(setup, tmp_path, monkeypatch):
    """What staging really lists (2026-12-15): HEIC photos, application/octet-stream uploads, no SHA-256 (D178)."""
    import os
    import sys
    client, server, org, ids, data = setup
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "sips").write_text(FAKE_SIPS.format(python=sys.executable))
    (bin_dir / "sips").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    st = server.state
    for row in st.media[org].values():
        row["sha256"] = ""
    heic = st.add_media(org, HEIC, content_type="image/heic", captured_at="2026-12-01T12:00:00Z")
    untyped = st.add_media(org, jpeg((90, 90, 10)), content_type="application/octet-stream", captured_at="2026-12-01T12:01:00Z")
    pdf = st.add_media(org, b"%PDF-1.7" + b"d" * 40, content_type="application/pdf", captured_at="2026-12-01T12:02:00Z")
    r = client.post("/p/p/ingest/nereus", data={"org": org, "date_from": "2026-12-01", "date_to": "2026-12-01"},
                    follow_redirects=False)
    assert r.status_code == 303 and "nereus_error" not in r.headers["location"]
    assert wait_for(lambda: "imported" in client.get(f"/p/p/ingest?org={org}").text, 60)
    page = client.get(f"/p/p/ingest?org={org}").text
    assert "3 new still images and 0 new videos imported; 1 file left out as not a kind the app takes" in page
    assert "could not be fetched" not in page
    folder = nereus_import_worker.import_dir(data, org)
    record = json.loads((folder / "nereus_import.json").read_text())
    assert set(record["skipped"]) == {pdf} and record["failed"] == {}
    made = record["files"][f"{heic}.jpg"]
    jpg = folder / f"{heic}.jpg"
    assert (made["media_id"], made["made_from"], made["how"], made["width"], made["height"]) == (heic, f"{heic}.heic", "sips", 80, 60)
    assert made["content_type"] == "image/jpeg" and made["sha256"] == hashlib.sha256(jpg.read_bytes()).hexdigest()
    assert (folder / f"{heic}.heic").read_bytes() == HEIC                      # the original stays, untouched
    assert record["files"][f"{ids[0]}.jpg"]["verified"] is False
    assert record["files"][f"{untyped}.jpg"]["typed_by"] == "first bytes"
    conn = sqlite3.connect(data / "projects" / "p" / "state.sqlite")
    rows = [r[0] for r in conn.execute("SELECT video FROM frames WHERE status = 'kept' ORDER BY video")]
    conn.close()
    assert rows == sorted(str(folder / f"{i}.jpg") for i in (ids[0], heic, untyped))   # the JPEG is what the project holds


def test_without_sips_a_phone_photo_is_left_out_and_a_failed_conversion_is_one_failed_file(tmp_path, monkeypatch):
    from app.stages import heic
    (tmp_path / "med_a.heic").write_bytes(HEIC)
    record = {"files": {"med_a.heic": {"media_id": "med_a", "content_type": "image/heic"}}, "failed": {}, "skipped": {}}
    monkeypatch.setattr(heic, "tool", lambda: None)
    assert nereus_import_worker.convert_heic_photos(tmp_path, record, {"med_a"}) == 0
    assert "no sips" in record["skipped"]["med_a"] and record["failed"] == {} and list(record["files"]) == ["med_a.heic"]
    broken = tmp_path / "sips"
    broken.write_text("#!/bin/sh\necho 'Error: cannot read image' >&2\nexit 13\n")
    broken.chmod(0o755)
    monkeypatch.setattr(heic, "tool", lambda: str(broken))
    record["skipped"] = {}
    assert nereus_import_worker.convert_heic_photos(tmp_path, record, {"med_a"}) == 0
    assert "cannot read image" in record["failed"]["med_a"] and not list(tmp_path.glob("*.jpg"))
    liar = tmp_path / "sips2"       # exits 0 but writes something that is no image
    liar.write_text('#!/bin/sh\nwhile [ "$1" != "--out" ]; do shift; done\necho nope > "$2"\n')
    liar.chmod(0o755)
    monkeypatch.setattr(heic, "tool", lambda: str(liar))
    record["failed"] = {}
    assert nereus_import_worker.convert_heic_photos(tmp_path, record, {"med_a"}) == 0
    assert "cannot be read" in record["failed"]["med_a"] and not list(tmp_path.glob("*.jpg"))


def test_a_turned_phone_photo_is_recorded_at_the_size_the_app_shows_it(tmp_path, monkeypatch):
    """The Mac's check, 2026-12-14: sips keeps the EXIF orientation tag and leaves the pixels as they are."""
    from app.stages import heic
    turned = tmp_path / "sips"
    turned.write_text(f"""#!{__import__("sys").executable}
import sys
from PIL import Image
exif = Image.Exif()
exif[0x0112] = 6
Image.new("RGB", (128, 72), (9, 9, 9)).save(sys.argv[sys.argv.index("--out") + 1], "JPEG", exif=exif)
""")
    turned.chmod(0o755)
    monkeypatch.setattr(heic, "tool", lambda: str(turned))
    (tmp_path / "a.heic").write_bytes(HEIC)
    assert heic.to_jpeg(tmp_path / "a.heic", tmp_path / "a.jpg") == {"width": 72, "height": 128}
    with Image.open(tmp_path / "a.jpg") as im:
        assert im.size == (128, 72)


def test_a_camera_with_no_name_is_listed_by_its_id(setup):
    client, server, org, ids, data = setup
    server.state.cameras[org].append({"camera_id": "CAM_0003", "name": None, "owned_from": None, "owned_to": None,
                                      "lat": None, "lon": None})                # as staging lists some (2026-12-15)
    form = client.get(f"/p/p/ingest/nereus?org={org}").text
    assert '<option value="CAM_0003">CAM_0003</option>' in form and ">None<" not in form
    assert "Pier camera" in form
