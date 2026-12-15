"""Build 4, SI bite 2a: Import's downloads against the stand-in (app/cloud/fetch.py). The "images" are a few
synthetic bytes with a real file signature; nothing is decoded."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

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
    assert "bytes, not the" in record["failed"][ids[0]] and ids[1] not in record["failed"]
    assert "not a kind of file the app takes ('application/x-msdownload')" in record["skipped"][ids[1]]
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


def test_malformed_rows_fail_one_by_one_and_never_crash(setup, tmp_path):
    """QC PR 299 finding 2: a row from the dashboard is data, and may be wrong in any field."""
    server, client, org, ids = setup
    good = list(client.media(org))
    rows = [{k: v for k, v in good[0].items() if k != "url"}, dict(good[1], sha256=12345),
            dict(good[2], bytes=True), dict(good[0], bytes=-1, media_id="med_neg"), dict(good[0], url=None,
            media_id="med_nourl"), "not a row", dict(good[0], media_id="../x"), dict(good[1], sha256="zz")]
    record = fetch.fetch_media(client, org, rows, tmp_path)
    assert record["files"] == {} and [p.name for p in tmp_path.iterdir()] == [fetch.RECORD]
    assert "link" in record["failed"][ids[0]] and "SHA-256" in record["failed"][ids[1]]
    assert "size" in record["failed"][ids[2]] and "size" in record["failed"]["med_neg"]
    assert "link" in record["failed"]["med_nourl"] and "row 6" in record["failed"] and "row 7" in record["failed"]


def test_resume_fetches_again_a_file_that_no_longer_matches_its_checksum(setup, tmp_path):
    """QC PR 299 finding 3: same size, other bytes."""
    server, client, org, ids = setup
    items = list(client.media(org))
    fetch.fetch_media(client, org, items, tmp_path)
    still = tmp_path / (ids[0] + ".jpg")
    still.write_bytes(b"\xff\xd8\xff\xe0" + b"X" * 40)          # damaged on disk, size unchanged
    fetch.fetch_media(client, org, list(client.media(org)), tmp_path)
    assert still.read_bytes() == JPEG


def test_an_expired_link_gets_one_fresh_one(setup, tmp_path):
    """QC PR 299 finding 4: the list is an hour old, the links are dead; call 4 gives fresh ones."""
    server, client, org, ids = setup
    items = list(client.media(org))
    server.state.expire_links()
    record = fetch.fetch_media(client, org, items, tmp_path)
    assert not record["failed"] and len(record["files"]) == 3
    assert (tmp_path / (ids[2] + ".mp4")).read_bytes() == MP4


def test_a_second_refusal_is_a_failed_file_not_a_crash(setup, tmp_path):
    server, client, org, ids = setup
    items = list(client.media(org))
    server.state.links_dead = True                    # the fresh links are refused too
    record = fetch.fetch_media(client, org, items, tmp_path)
    assert set(record["failed"]) == set(ids) and all("answered 403" in why for why in record["failed"].values())
    assert record["files"] == {} and not list(tmp_path.glob("*.part"))
    server.state.links_dead = False                   # and a later run recovers
    assert not fetch.fetch_media(client, org, items, tmp_path)["failed"]


def test_a_corrupt_record_stops_with_a_fix(setup, tmp_path):
    server, client, org, ids = setup
    for text in ("{not json", "[]", '{"org_id": "x"}'):
        (tmp_path / fetch.RECORD).write_text(text)
        with pytest.raises(fetch.CloudError) as e:
            fetch.fetch_media(client, org, [], tmp_path)
        assert e.value.code == "bad_record" and "move" in e.value.hint


def test_a_signed_link_may_redirect_only_to_an_address_the_app_would_open(setup, tmp_path):
    """QC PR 299 finding 6: no key travels with a signed link, but a redirect to plain http elsewhere is refused."""
    server, client, org, ids = setup
    item = list(client.media(org))[0]

    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(302)
            self.send_header("Location", self.server.target)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *_):
            pass
    hop = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=hop.serve_forever, daemon=True).start()
    hop_url = f"http://127.0.0.1:{hop.server_address[1]}/x"
    try:
        hop.target = item["url"]                              # to the stand-in's own link: allowed
        fetch.download(hop_url, tmp_path / "a.jpg", item["bytes"], item["sha256"], lambda h: True)
        assert (tmp_path / "a.jpg").read_bytes() == JPEG
        hop.target = "http://example.org/elsewhere.jpg"       # plain http off this laptop: refused, never opened
        with pytest.raises(fetch.CloudError) as e:
            fetch.download(hop_url, tmp_path / "b.jpg", item["bytes"], item["sha256"], lambda h: True)
        assert e.value.code == "redirect_refused" and not (tmp_path / "b.jpg").exists()
        hop.target = hop_url                                  # a loop: stops after a few hops
        with pytest.raises(fetch.CloudError):
            fetch.download(hop_url, tmp_path / "c.jpg", item["bytes"], item["sha256"], lambda h: True)
    finally:
        hop.shutdown()
        hop.server_close()


HEIC = b"\x00\x00\x00\x18ftypheic" + b"h" * 40


def test_rows_as_staging_lists_them_no_checksum_no_type_and_phone_photos(setup, tmp_path, monkeypatch):
    """Staging, 2026-12-15: every row has an empty sha256, some uploads are application/octet-stream, many are HEIC."""
    server, client, org, ids = setup
    st = server.state
    st.media[org][ids[0]]["sha256"] = ""                                   # none listed: size and first bytes decide
    st.media[org][ids[1]]["content_type"] = "application/octet-stream"     # a PNG the dashboard could not name
    heic = st.add_media(org, HEIC, content_type="image/heic", captured_at="2026-12-01T10:03:00Z")
    blob = st.add_media(org, b"PK\x03\x04" + b"z" * 40, content_type="application/octet-stream")
    pdf = st.add_media(org, b"%PDF-1.7" + b"d" * 40, content_type="application/pdf")
    untyped_heic = st.add_media(org, HEIC, content_type="application/octet-stream")
    record = fetch.fetch_media(client, org, list(client.media(org)), tmp_path)
    assert record["failed"] == {} and set(record["skipped"]) == {blob, pdf}
    assert "first bytes" in record["skipped"][blob] and "application/pdf" in record["skipped"][pdf]
    files = record["files"]
    assert set(files) == {ids[0] + ".jpg", ids[1] + ".png", ids[2] + ".mp4", heic + ".heic", untyped_heic + ".heic"}
    assert files[ids[0] + ".jpg"]["verified"] is False and files[ids[0] + ".jpg"]["sha256"] is None
    assert files[ids[2] + ".mp4"]["verified"] is True and "typed_by" not in files[ids[2] + ".mp4"]
    assert (files[ids[1] + ".png"]["content_type"], files[ids[1] + ".png"]["typed_by"]) == ("image/png", "first bytes")
    assert files[untyped_heic + ".heic"]["content_type"] == "image/heic"
    assert not (tmp_path / (blob + ".bin")).exists() and not list(tmp_path.glob("*.part"))
    # a second run asks for nothing again: not the files, and not the first bytes of the ones it typed
    monkeypatch.setattr(fetch, "download", lambda *a, **k: pytest.fail("fetched again"))
    seen = []
    real = fetch.peek
    monkeypatch.setattr(fetch, "peek", lambda url, *a: seen.append(url) or real(url))
    again = fetch.fetch_media(client, org, list(client.media(org)), tmp_path)
    assert again["files"] == files and len(seen) == 1 and set(again["skipped"]) == {blob, pdf}


def test_sniff_knows_only_what_the_app_takes():
    assert fetch.sniff(b"\xff\xd8\xff\xe1abcdefgh") == "image/jpeg"
    assert fetch.sniff(b"\x00\x00\x00\x14ftypqt  ") == "video/quicktime"
    assert fetch.sniff(b"\x00\x00\x00\x18ftypisom") == "video/mp4"
    assert fetch.sniff(b"\x00\x00\x00\x18ftypmif1") == "image/heic"
    assert fetch.sniff(b"\x00\x00\x00\x01\x67abcdefg") is None and fetch.sniff(b"") is None
    for brand in (b"avif", b"M4A ", b"crx ", b"3gp4", b"M4B "):      # ISO files that are no MP4 video (QC PR 312)
        assert fetch.sniff(b"\x00\x00\x00\x18ftyp" + brand) is None
    for brand in fetch.MP4_BRANDS:
        assert fetch.sniff(b"\x00\x00\x00\x18ftyp" + brand) == "video/mp4"


def test_untyped_avif_and_audio_are_skipped_and_an_image_row_never_becomes_a_video(setup, tmp_path):
    server, client, org, ids = setup
    st = server.state
    octet = "application/octet-stream"
    avif = st.add_media(org, b"\x00\x00\x00\x18ftypavif" + b"a" * 40, content_type=octet)
    m4a = st.add_media(org, b"\x00\x00\x00\x18ftypM4A " + b"a" * 40, kind="video", content_type=octet)
    wrong = st.add_media(org, MP4, kind="image", content_type=octet)        # an MP4 on an image row
    right = st.add_media(org, MP4, kind="video", content_type=octet)
    record = fetch.fetch_media(client, org, list(client.media(org)), tmp_path)
    assert set(record["skipped"]) == {avif, m4a, wrong} and record["failed"] == {}
    assert record["files"][right + ".mp4"]["typed_by"] == "first bytes"
    assert not any(p.stem in (avif, m4a, wrong) for p in tmp_path.iterdir())


def test_an_untyped_row_with_an_expired_link_gets_one_fresh_one(setup, tmp_path, monkeypatch):
    server, client, org, ids = setup
    server.state.media[org][ids[0]]["content_type"] = "application/octet-stream"
    item = list(client.media(org))[0]
    real, calls = fetch.peek, []

    def peek(url, *a):
        calls.append(url)
        if len(calls) == 1:
            raise fetch.CloudError("link_refused", "A download link answered 403.", "", 403)
        return real(url)
    monkeypatch.setattr(fetch, "peek", peek)
    record = fetch.fetch_media(client, org, [item], tmp_path)
    assert record["failed"] == {} and (tmp_path / (ids[0] + ".jpg")).is_file() and len(calls) == 2
    assert calls[1] != calls[0]                                             # the fresh link, and the download used it


def test_an_untyped_row_whose_link_is_bad_fails_and_does_not_crash(setup, tmp_path):
    server, client, org, ids = setup
    item = dict(list(client.media(org))[0], content_type="application/octet-stream", url="http://example.org/x")
    record = fetch.fetch_media(client, org, [item, dict(item, url=None, media_id="med_nourl")], tmp_path)
    assert "will not open" in record["failed"][ids[0]] and "will not open" in record["failed"]["med_nourl"]
