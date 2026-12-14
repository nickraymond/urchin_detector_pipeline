"""Build 4, SI bite 2a: Import's downloads against the stand-in (app/cloud/fetch.py). The "images" are a few
synthetic bytes with a real file signature; nothing is decoded."""

import json

import pytest

from app.cloud import fetch
from app.cloud.client import Client
from app.cloud.standin import StandIn

KEY = "nrk_test_key_123"
JPEG, PNG, MP4 = b"\xff\xd8\xff\xe0" + b"j" * 40, b"\x89PNG\r\n\x1a\n" + b"p" * 40, b"\x00\x00\x00\x18ftypmp42" + b"v" * 40


@pytest.fixture
def server():
    s = StandIn(KEY).start()
    yield s
    s.stop()


@pytest.fixture
def setup(server):
    st = server.state
    org = st.add_org("Bay team")
    ids = [st.add_media(org, JPEG, camera_id="c1", captured_at="2026-12-01T10:00:00Z", lat=37.6, lon=-122.3),
           st.add_media(org, PNG, content_type="image/png", captured_at="2026-12-01T10:01:00Z"),
           st.add_media(org, MP4, kind="video", content_type="video/mp4", captured_at="2026-12-01T10:02:00Z",
                        width=3840, height=2160, fps=29.97, frame_count=90, duration_s=3.0)]
    return server, Client(server.url, KEY, timeout=5), org, ids


def test_fetches_stills_and_a_clip_and_records_where_they_came_from(setup, tmp_path):
    server, client, org, ids = setup
    seen = []
    record = fetch.fetch_media(client, org, list(client.media(org)), tmp_path / "in",
                               progress=lambda d, t, name: seen.append((d, t)))
    names = [ids[0] + ".jpg", ids[1] + ".png", ids[2] + ".mp4"]
    assert sorted(p.name for p in (tmp_path / "in").iterdir()) == sorted(names + [fetch.RECORD])
    assert (tmp_path / "in" / names[2]).read_bytes() == MP4 and not record["failed"]
    on_disk = json.loads((tmp_path / "in" / fetch.RECORD).read_text())
    assert on_disk["org_id"] == org and on_disk["files"][names[0]]["lat"] == 37.6
    assert on_disk["files"][names[2]]["frame_count"] == 90 and "url" not in on_disk["files"][names[2]]
    assert seen[0] == (0, 3) and seen[-1] == (3, 3)


def test_a_second_run_fetches_only_what_is_missing(setup, tmp_path):
    server, client, org, ids = setup
    items = list(client.media(org))
    fetch.fetch_media(client, org, items, tmp_path)
    (tmp_path / (ids[1] + ".png")).unlink()
    server.state.links.clear()                       # every old link is now dead
    record = fetch.fetch_media(client, org, items, tmp_path)      # the missing one gets a fresh link (call 4)
    assert not record["failed"] and (tmp_path / (ids[1] + ".png")).read_bytes() == PNG


def test_a_bad_file_is_not_kept_and_the_rest_still_arrive(setup, tmp_path):
    server, client, org, ids = setup
    st = server.state
    st.media[org][ids[0]]["sha256"] = "0" * 64                               # wrong checksum
    st.media[org][ids[1]]["data"] = b"<html>not a png</html>".ljust(len(PNG), b" ")   # right size, wrong kind
    st.media[org][ids[1]]["sha256"] = None
    record = fetch.fetch_media(client, org, list(client.media(org)), tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([ids[2] + ".mp4", fetch.RECORD])
    assert "SHA-256" in record["failed"][ids[0]] and "does not start like" in record["failed"][ids[1]]
    assert list(record["files"]) == [ids[2] + ".mp4"]


def test_wrong_size_unknown_type_and_another_customers_folder(setup, tmp_path):
    server, client, org, ids = setup
    items = list(client.media(org))
    items[0]["bytes"] -= 1                                       # the link serves one byte more than listed
    items[1]["content_type"] = "application/x-msdownload"
    record = fetch.fetch_media(client, org, items, tmp_path)
    assert "bytes, not the" in record["failed"][ids[0]] and "not a file the app takes" in record["failed"][ids[1]]
    assert not list(tmp_path.glob("*.part"))
    other = server.state.add_org("Reef team")
    with pytest.raises(fetch.CloudError) as e:
        fetch.fetch_media(client, other, [], tmp_path)
    assert e.value.code == "wrong_folder"


def test_a_link_to_plain_http_elsewhere_is_refused(setup, tmp_path):
    server, client, org, ids = setup
    item = dict(list(client.media(org))[0], url="http://example.org/x.jpg")
    record = fetch.fetch_media(client, org, [item], tmp_path)
    assert "will not open" in record["failed"][ids[0]]
