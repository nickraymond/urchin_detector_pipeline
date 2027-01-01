"""Sprint AN bite 1 (D182): Annotate, step 1 Add media, against the stand-in dashboard and tiny synthetic media. Nothing
leaves 127.0.0.1."""

import io
import json
import re
import sqlite3
from html import unescape

import pytest
from PIL import Image

from app.cloud.standin import StandIn
from tests.test_app_skeleton import client_for
from tests.test_clips import wait_for
from tests.test_ingest import make_video
from tests.test_nereus_import_page import KEY, h264


def jpeg(colour):
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), colour).save(buf, "JPEG")
    return buf.getvalue()


@pytest.fixture
def setup(tmp_path):
    server = StandIn(KEY).start()
    st = server.state
    org = st.add_org("Bay team")
    st.add_camera(org, "cam-7", "Pier camera")
    st.add_camera(org, "cam-8", "Kelp camera")
    ids = [st.add_media(org, jpeg((200, 30, 30)), camera_id="cam-7", captured_at="2026-12-01T10:00:00Z"),
           st.add_media(org, jpeg((30, 200, 30)), camera_id="cam-7", captured_at="2026-12-02T10:00:00Z"),
           st.add_media(org, jpeg((30, 30, 200)), camera_id="cam-8", captured_at="2026-12-02T10:00:00Z"),
           st.add_media(org, h264(tmp_path), kind="video", content_type="video/h264", camera_id="cam-7",
                        captured_at="2026-12-02T11:00:00Z", duration_s=2.0)]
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
    yield client, org, ids, data, tmp_path
    server.stop()


def text_of(html: str) -> str:
    """The words a person sees in the page's main area."""
    main = html.split("<main>", 1)[1].split("</main>", 1)[0]
    main = re.sub(r"<(script|style|svg|template).*?</\1>", " ", main, flags=re.S)
    return " ".join(unescape(re.sub(r"<[^>]+>", " ", main)).split())


def rows(data):
    conn = sqlite3.connect(data / "projects" / "p" / "state.sqlite")
    try:
        return conn.execute("SELECT file, video, status FROM frames ORDER BY file").fetchall()
    finally:
        conn.close()


def test_the_page_shows_what_the_mockup_shows_and_nothing_more(setup):
    client = setup[0]
    page = client.get("/p/p/annotate/media").text
    # the rail and the header of the mockup
    assert re.findall(r"<b>(\d\d|·)</b>(\w+)", page.split('aria-label="Project steps"')[1].split("</nav>")[0]) == [
        ("01", "Annotate"), ("02", "Train"), ("03", "Optimize"), ("04", "Deploy"), ("·", "Projects"), ("·", "Jobs"), ("·", "Advanced")]
    assert "Urchin Detector" in page and "p / Annotate" in page
    words = text_of(page)
    assert words == ("Annotate 0 stills 01 Add media 0 stills 02 Review 0 kept 03 Label 10 classes 04 Clean up – "
                     "05 Dataset not made Nereus Vision Entries 0 Media stills, video This computer Files 0 "
                     "Videos to slice 0 Customer Camera Dates Stills Videos Size Status Import nothing new ← Projects Review →")
    local = text_of(client.get("/p/p/annotate/media?src=local").text)
    assert local.endswith("Add files Add folder images or video Add Name Kind Size Length Stills Status Use for "
                          "Slice all nothing waiting ← Projects Review →")
    form = client.get("/p/p/annotate/media/nereus").text
    assert "Bay team" in form and "Pier camera" in form and "Kelp camera" in form and KEY not in form
    assert text_of("<main>" + form + "</main>").startswith("Customer Bay team Camera")


def test_a_nereus_entry_is_listed_then_imported_and_its_video_sliced(setup):
    client, org, ids, data, _ = setup
    r = client.post("/p/p/annotate/media/nereus/add", data={"org": org, "camera": "cam-7", "date_from": "2026-12-01",
                                                            "date_to": "2026-12-02"}, follow_redirects=False)
    assert r.status_code == 303 and "error" not in r.headers["location"]
    words = text_of(client.get("/p/p/annotate/media?src=nereus").text)
    assert "Bay team Pier camera 2026-12-01 → 2026-12-02 2 1" in words and " new " in words
    assert re.search(r"Import ~\d+ min ← Projects Review →$", words)            # the estimate: the time only
    client.post("/p/p/annotate/media/nereus/import")
    assert wait_for(lambda: "imported" in client.get("/p/p/annotate/media?src=nereus").text
                    and "data-running" not in client.get("/p/p/annotate/media?src=nereus").text, 90)
    words = text_of(client.get("/p/p/annotate/media?src=nereus").text)
    found = rows(data)
    stills = [f for f, v, st in found if v.endswith(".jpg")]
    sliced = [f for f, v, st in found if v.endswith(f"{ids[3]}.mp4")]
    assert len(stills) == 2 and len(sliced) == 1                     # a 2 s video, a still every 2 s
    assert "Bay team Pier camera 2026-12-01 → 2026-12-02 3 1" in words and "imported" in words
    assert "Import nothing new" in words
    # the Review fold lists Nereus stills by capture time, never by their random media-id names (UI review PR 320)
    caps = re.findall(r'"caption": "([^"]+)"', unescape(client.get("/p/p/annotate/review").text))
    assert caps[:2] == ["2026-12-01 10:00", "2026-12-02 10:00"]
    # × leaves the entry's stills out (never erased) and takes the entry off the list
    entry = json.loads((data / "projects" / "p" / "annotate" / "sources.json").read_text())["entries"][0]["id"]
    client.post("/p/p/annotate/media/remove", data={"entry": entry, "src": "nereus"})
    assert {st for _f, _v, st in rows(data)} == {"rejected"}
    assert "Bay team" not in text_of(client.get("/p/p/annotate/media?src=nereus").text)
    client.get("/p/p/annotate/review")          # QC PR 321: a removed row never comes back as an adopted one
    assert json.loads((data / "projects" / "p" / "annotate" / "sources.json").read_text())["entries"] == []


def test_local_files_wait_for_slice_and_stills_are_ready_at_once(setup):
    client, org, ids, data, tmp = setup
    make_video(tmp / "dive" / "GX010442.MP4", seconds=6, size="320x240")
    make_video(tmp / "dive" / "GX010451.MP4", seconds=4, size="320x240")
    (tmp / "transect").mkdir()
    for i, c in enumerate([(200, 0, 0), (0, 200, 0), (0, 0, 200)]):
        Image.new("RGB", (64, 48), c).save(tmp / "transect" / f"s{i}.jpg")
    assert client.post("/p/p/annotate/media/local/add", data={"path": str(tmp / "dive")}, follow_redirects=False
                       ).headers["location"] == "/p/p/annotate/media?src=local"
    client.post("/p/p/annotate/media/local/add", data={"path": str(tmp / "transect")})
    words = text_of(client.get("/p/p/annotate/media?src=local").text)
    assert "GX010442.MP4 video" in words and "0:06 ~3 waiting Slice" in words
    assert "GX010451.MP4 video" in words and "0:04 ~2 waiting Slice" in words
    assert "transect/ stills" in words and "3 ready" in words
    assert re.search(r"Slice all ~\d+ min ← Projects Review →$", words)
    assert rows(data) and all(v.endswith(".jpg") for _f, v, _s in rows(data))    # no video sliced yet
    entries = json.loads((data / "projects" / "p" / "annotate" / "sources.json").read_text())["entries"]
    first = next(e["id"] for e in entries if e["name"] == "GX010442.MP4")
    client.post("/p/p/annotate/media/slice", data={"entry": first})
    assert wait_for(lambda: "sliced" in client.get("/p/p/annotate/media?src=local").text
                    and "data-running" not in client.get("/p/p/annotate/media?src=local").text, 60)
    words = text_of(client.get("/p/p/annotate/media?src=local").text)
    assert "GX010451.MP4 video" in words and "~2 waiting Slice" in words            # the other one still waits
    assert len([f for f, v, _s in rows(data) if v.endswith("GX010442.MP4")]) == 3
    client.post("/p/p/annotate/media/slice", data={"entry": "all"})
    assert wait_for(lambda: "nothing waiting" in client.get("/p/p/annotate/media?src=local").text
                    and "data-running" not in client.get("/p/p/annotate/media?src=local").text, 60)
    assert len([f for f, v, _s in rows(data) if v.endswith("GX010442.MP4")]) == 3      # untouched by the second slice
    assert "Slice all nothing waiting" in text_of(client.get("/p/p/annotate/media?src=local").text)


def test_refusals_are_one_short_line(setup):
    client, org, *_ = setup
    r = client.post("/p/p/annotate/media/nereus/add", data={"org": org, "camera": "cam-7", "date_from": "2026-12-09",
                                                            "date_to": "2026-12-01"})
    assert "To is before From." in r.text
    r = client.post("/p/p/annotate/media/local/add", data={"path": "/no/such/place"})
    assert "Not found: /no/such/place" in r.text


def test_review_folds_per_source_and_leave_out_keeps_the_file(setup):
    client, org, ids, data, tmp = setup
    make_video(tmp / "dive" / "GX010442.MP4", seconds=6, size="320x240")
    (tmp / "transect").mkdir()
    for i, c in enumerate([(200, 0, 0), (0, 200, 0), (0, 0, 200)]):
        Image.new("RGB", (64, 48), c).save(tmp / "transect" / f"s{i}.jpg")
    client.post("/p/p/annotate/media/local/add", data={"path": str(tmp / "transect")})
    client.post("/p/p/annotate/media/local/add", data={"path": str(tmp / "dive")})
    client.post("/p/p/annotate/media/slice", data={"entry": "all"})
    assert wait_for(lambda: "nothing waiting" in client.get("/p/p/annotate/media?src=local").text
                    and "data-running" not in client.get("/p/p/annotate/media?src=local").text, 60)
    page = client.get("/p/p/annotate/review").text
    words = text_of(page)
    n = len([1 for _f, _v, st in rows(data) if st == "kept"])
    assert words.startswith(f"Annotate {n} stills · {n} kept ")
    assert (f"All Nereus Vision This computer Kept {n} Left out 0 Columns Source Name Device / diver Date Length Size "
            "Location Kept Left out LOCAL transect/ – ") in words
    assert words.endswith("Label →")
    assert page.count("<details") == 2 and page.count(" open>") == 1          # one fold per entry, the first open
    assert "s0.jpg" in words and "GX010442 · 0:00" in words
    still = next(f for f, v, st in rows(data) if v.endswith("s1.jpg"))
    r = client.post("/p/p/review/act", json={"file": still, "key": "D"})
    assert r.status_code == 200 and r.json()["status"] == "rejected"
    assert (data / "projects" / "p" / "rejected" / still).is_file() or any(
        (data / "projects" / "p").rglob(still))
    words = text_of(client.get("/p/p/annotate/review").text)
    assert f"Kept {n - 1} Left out 1" in words and "LOCAL transect/ – " in words
    client.post("/p/p/review/act", json={"file": still, "key": "K"})
    assert f"Kept {n} Left out 0" in text_of(client.get("/p/p/annotate/review").text)


# --- QC PR 320 -----------------------------------------------------------------------------------------------------

def jobs_of(setup):
    from app import config
    client, *_rest, tmp = setup
    return client.app.state.jobctl(config.load(tmp / "config.local.toml"))

def test_an_overlapping_nereus_entry_is_refused(setup):
    client, org, *_ = setup
    client.post("/p/p/annotate/media/nereus/add", data={"org": org, "camera": "cam-7", "date_from": "2026-12-01",
                                                        "date_to": "2026-12-01"})
    r = client.post("/p/p/annotate/media/nereus/add", data={"org": org, "camera": "cam-7", "date_from": "2026-12-01",
                                                            "date_to": "2026-12-02"})
    assert "Overlaps a row already in the list." in r.text
    entries = json.loads((setup[3] / "projects" / "p" / "annotate" / "sources.json").read_text())["entries"]
    assert len(entries) == 1


def test_an_entry_with_an_unsliced_video_goes_back_to_new_and_import_slices_it(setup):
    """A paused, quit or failed import can leave the video in the project with no stills: the row is "new" again,
    and Import fetches nothing new and slices it (the slice runs inside the import job, never on its own first)."""
    client, org, ids, data, _ = setup
    client.post("/p/p/annotate/media/nereus/add", data={"org": org, "camera": "cam-7", "date_from": "2026-12-01",
                                                        "date_to": "2026-12-02"})
    client.post("/p/p/annotate/media/nereus/import")
    assert wait_for(lambda: "imported" in client.get("/p/p/annotate/media?src=nereus").text
                    and "data-running" not in client.get("/p/p/annotate/media?src=nereus").text, 90)
    kinds = [j["kind"] for j in jobs_of(setup).list()]
    assert "slice" not in kinds and kinds.count("nereus_import") == 1
    db = sqlite3.connect(data / "projects" / "p" / "state.sqlite")
    db.execute("DELETE FROM frames WHERE video LIKE ?", (f"%{ids[3]}.mp4",))      # as if the slice never ran
    db.commit()
    db.close()
    assert " new " in text_of(client.get("/p/p/annotate/media?src=nereus").text)
    client.post("/p/p/annotate/media/nereus/import")
    assert wait_for(lambda: "imported" in client.get("/p/p/annotate/media?src=nereus").text
                    and "data-running" not in client.get("/p/p/annotate/media?src=nereus").text, 90)
    assert len([f for f, v, _s in rows(data) if v.endswith(f"{ids[3]}.mp4")]) == 1


def test_status_comes_from_the_entrys_own_import_job():
    from app.annotate import sources
    entry = {"id": "n1", "kind": "nereus", "media": ["m1"], "listed_stills": 1}
    imp = {"kind": "nereus_import", "params": {"entry": "n1"}}
    other = {"kind": "slice", "state": "done", "params": {"entry": "n1"}}

    def status(jobs, tmp=None):
        import tempfile
        from pathlib import Path

        from app import db
        with tempfile.TemporaryDirectory() as d:
            sources.write(Path(d), [entry])
            conn = db.connect(Path(d) / "state.sqlite", create=True)
            try:
                return sources.views(Path(d), conn, jobs, 2.0)[0]["status"]
            finally:
                conn.close()

    assert status([other, {**imp, "state": "error"}]) == "failed"      # newest first: a newer job of another kind
    assert status([{**imp, "state": "paused"}]) == "importing"
    assert status([]) == "new"


def test_remove_waits_for_the_entrys_job(setup):
    client, org, ids, data, tmp = setup
    make_video(tmp / "dive" / "GX010442.MP4", seconds=4, size="320x240")
    client.post("/p/p/annotate/media/local/add", data={"path": str(tmp / "dive" / "GX010442.MP4")})
    entry = json.loads((data / "projects" / "p" / "annotate" / "sources.json").read_text())["entries"][0]
    from datetime import datetime, timedelta
    jobs_of(setup).submit("slice", {"folder": str(data / "projects" / "p"), "videos": [entry["path"]]},
                                   project=str(data / "projects" / "p"), start_at=datetime.now() + timedelta(hours=1))
    r = client.post("/p/p/annotate/media/remove", data={"entry": entry["id"], "src": "local"})
    assert "Wait for its job to end." in r.text
    assert json.loads((data / "projects" / "p" / "annotate" / "sources.json").read_text())["entries"]


def test_adopted_customer_ids_become_names(tmp_path):
    from app.annotate import sources
    sources.write(tmp_path, [{"id": "n1", "kind": "nereus", "org": "org_7", "org_name": "org_7", "adopted": True},
                             {"id": "n2", "kind": "nereus", "org": "org_8", "org_name": "Kept name"}])
    assert sources.name_orgs(tmp_path, [{"org_id": "org_7", "name": "Reef Check"},
                                        {"org_id": "org_8", "name": "Other"}]) == 1
    assert [e["org_name"] for e in sources.read(tmp_path)] == ["Reef Check", "Kept name"]


def test_the_rail_lists_annotate_steps_when_annotate_is_open(tmp_path):
    from tests.test_app_skeleton import client_for
    data = tmp_path / "data"
    data.mkdir()
    cfg = tmp_path / "config.local.toml"
    cfg.write_text(f'video_roots = []\ndata_dir = "{data}"\n')
    client = client_for(cfg)
    client.post("/projects", data={"name": "p"})
    page = client.get("/p/p/annotate/label").text
    rail = page.split('class="rail"', 1)[1].split("</nav>", 1)[0]
    assert [t for t in re.findall(r'class="sub[^"]*">([^<]+)<', rail)] == ["Add media", "Review", "Label", "Clean up", "Dataset"]
    assert 'class="sub here">Label<' in rail
    assert 'class="sub' not in client.get("/p/p/train").text.split('class="rail"', 1)[1].split("</nav>", 1)[0]
