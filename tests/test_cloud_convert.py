"""Build 4, SI bite 2d: web copies of uploaded video (app/cloud/convert.py) against the stand-in. The clips are
ffmpeg's own test pattern, made on the spot; nothing is a real frame and nothing leaves 127.0.0.1."""

import shutil
import subprocess
from pathlib import Path

import pytest

from app.cloud import convert
from app.cloud.client import Client
from app.cloud.standin import StandIn

KEY = "nrk_test_key_123"


def _has_x264() -> bool:
    if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
        return False
    return "libx264" in subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout


pytestmark = pytest.mark.skipif(not _has_x264(), reason="needs ffmpeg with libx264 and ffprobe")


def clip(path, size="322x180", fps="30000/1001", seconds=1, audio=False, codec=("-c:v", "mpeg4", "-q:v", "5")):
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc=size={size}:rate={fps}:duration={seconds}"]
    if audio:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}", "-c:a", "pcm_s16le"]
    subprocess.run([*cmd, *codec, str(path)], check=True)
    return path.read_bytes()


@pytest.fixture
def server():
    s = StandIn(KEY).start()
    yield s
    s.stop()


@pytest.fixture
def client(server):
    return Client(server.url, KEY, timeout=10)


def test_an_uploaded_clip_becomes_a_ready_web_copy(server, client, tmp_path):
    server.state.part_bytes = 8 * 1024         # several parts even for a tiny clip
    org = server.state.add_org("Reef Check")
    original = clip(tmp_path / "in.mov", audio=True)
    media_id = server.state.add_upload(org, original, captured_at="2026-12-01T10:00:00Z")
    (result,) = convert.run_waiting(client, tmp_path / "work", preset="ultrafast")
    assert result["state"] == "ready", result
    (item,) = client.media(org, kind="video")
    assert item["media_id"] == media_id and item["content_type"] == "video/mp4"
    web = tmp_path / "web.mp4"
    web.write_bytes(server.state.media[org][media_id]["data"])
    made = convert.facts(web)                   # what the dashboard now serves, measured again
    assert (made["codec"], made["pix_fmt"], made["audio"]) == ("h264", "yuv420p", True)
    assert (made["width"], made["height"]) == (322, 180) and made["rate"] == "30000/1001"
    assert made["frame_count"] == convert.facts(tmp_path / "in.mov")["frame_count"] == 30
    assert (item["frame_count"], item["width"], item["bytes"]) == (made["frame_count"], 322, web.stat().st_size)
    assert item["sha256"] == convert.fetch.file_sha256(web)
    assert web.read_bytes()[4:8] == b"ftyp" and web.read_bytes().index(b"moov") < web.read_bytes().index(b"mdat")   # faststart
    assert "crf 18" in server.state.media[org][media_id]["converter"]["settings"]
    assert list((tmp_path / "work").iterdir()) == []      # nothing is left on the laptop
    assert list(client.conversions()) == []


def test_odd_sides_are_made_even_and_nothing_is_upscaled(tmp_path):
    clip(tmp_path / "odd.mov", size="321x181", fps="25", codec=("-c:v", "libx264", "-pix_fmt", "yuv444p"))
    source = convert.facts(tmp_path / "odd.mov")
    made = convert.encode(tmp_path / "odd.mov", tmp_path / "out.mp4", source, preset="ultrafast")
    assert made["width"] % 2 == 0 and made["height"] % 2 == 0 and made["width"] <= 321 and made["height"] <= 181
    assert made["frame_count"] == source["frame_count"] == 25 and made["audio"] is False


def test_a_file_that_is_not_a_video_is_failed_on_the_dashboard(server, client, tmp_path):
    org = server.state.add_org("Reef Check")
    media_id = server.state.add_upload(org, b"\x00\x00\x00\x18ftypqt  " + b"not a movie" * 20)
    (result,) = convert.run_waiting(client, tmp_path / "work")
    assert result["state"] == "failed"
    row = server.state.media[org][media_id]
    assert row["state"] == "conversion_failed" and row["error"]["code"] == "unreadable_video"
    assert list((tmp_path / "work").iterdir()) == []


def test_nothing_starts_while_the_mac_is_busy_and_a_held_video_is_left_alone(server, client, tmp_path):
    org = server.state.add_org("Reef Check")
    media_id = server.state.add_upload(org, clip(tmp_path / "in.mov"))
    assert list(convert.run_waiting(client, tmp_path / "work", busy=lambda: True)) == []
    assert server.state.media[org][media_id]["state"] == "awaiting_conversion"
    (row,) = client.conversions()
    client.claim_conversion(media_id)           # another run holds it
    result = convert.convert_one(client, row, tmp_path / "work")
    assert result["state"] == "lost_claim" and server.state.media[org][media_id]["state"] == "converting"


def test_the_claim_is_renewed_in_the_background_and_a_lost_claim_stops_ffmpeg(server, client, tmp_path):
    org = server.state.add_org("Reef Check")
    media_id = server.state.add_upload(org, clip(tmp_path / "in.mov", size="1280x720", seconds=4))
    (row,) = client.conversions()
    calls = []
    real = client.claim_conversion

    def claim(mid, lease_id=None):
        calls.append(lease_id)
        if len(calls) == 3:                     # the second renewal: the claim has run out
            server.state.expire_leases()
        return real(mid, lease_id)
    client.claim_conversion = claim
    result = convert.convert_one(client, row, tmp_path / "work", preset="veryslow", renew_s=0.05)
    assert result["state"] == "lost_claim", result
    assert calls[0] is None and len(calls) == 3 and all(calls[1:])
    assert server.state.media[org][media_id]["state"] == "converting"     # not failed: it is offered again
    assert list((tmp_path / "work").iterdir()) == []
    assert [w["media_id"] for w in client.conversions()] == [media_id]


def test_ffmpeg_is_stopped_at_the_time_limit_and_the_dashboard_is_told(server, client, tmp_path):
    org = server.state.add_org("Reef Check")
    media_id = server.state.add_upload(org, clip(tmp_path / "in.mov", size="1280x720", seconds=4))
    (row,) = client.conversions()
    result = convert.convert_one(client, row, tmp_path / "work", preset="veryslow", timeout_s=0.3)
    assert result["state"] == "failed" and server.state.media[org][media_id]["error"]["code"] == "ffmpeg_timeout"
    assert list((tmp_path / "work").iterdir()) == []


def test_a_noisy_ffmpeg_does_not_stall_and_its_last_line_is_reported(tmp_path, monkeypatch):
    """QC PR 302 finding 1: more stderr than a pipe holds must not block ffmpeg."""
    clip(tmp_path / "in.mov")
    source = convert.facts(tmp_path / "in.mov")
    noisy = ["python3", "-c", "import sys; sys.stderr.write('x' * 2_000_000 + '\\nlast words\\n'); sys.exit(3)"]
    monkeypatch.setattr(convert, "ffmpeg_args", lambda *a, **k: noisy)
    with pytest.raises(convert.ConvertError) as e:
        convert.encode(tmp_path / "in.mov", tmp_path / "out.mp4", source, timeout_s=30)
    assert e.value.code == "ffmpeg_failed" and "last words" in str(e.value)


def test_a_portrait_picture_keeps_its_resolution_and_only_local_files_are_opened(tmp_path):
    clip(tmp_path / "tall.mov", size="180x322", fps="25")
    source = convert.facts(tmp_path / "tall.mov")
    made = convert.encode(tmp_path / "tall.mov", tmp_path / "out.mp4", source, preset="ultrafast")
    assert (made["width"], made["height"]) == (180, 322)
    w = "if(gte(iw,ih),min(3840,iw),min(2160,iw))"        # a 2160 x 3840 portrait picture is not scaled down
    assert w in convert.SCALE and "if(gte(iw,ih),min(2160,ih),min(3840,ih))" in convert.SCALE
    args = convert.ffmpeg_args(tmp_path / "a.mov", tmp_path / "b.mp4", "25/1", 25.0, False)
    assert args[args.index("-i") - 2:args.index("-i")] == ["-protocol_whitelist", "file"]
    playlist = tmp_path / "list.mov"                      # an "upload" that points ffmpeg at an address
    playlist.write_text("#EXTM3U\n#EXTINF:1,\nhttp://127.0.0.1:9/x.ts\n")
    with pytest.raises(convert.ConvertError):
        convert.facts(playlist)


def test_frame_counts_far_apart_are_flagged():
    assert convert.frame_note({"frame_count": 900}, {"frame_count": 901}) == ""
    assert "more than 1 %" in convert.frame_note({"frame_count": 900}, {"frame_count": 950})


def test_no_work_inside_the_repo_and_none_without_disk_room(server, client, tmp_path, monkeypatch):
    org = server.state.add_org("Reef Check")
    media_id = server.state.add_upload(org, clip(tmp_path / "in.mov"))
    (row,) = client.conversions()
    inside = convert.settings.REPO / "tmp_convert_test_never_made"
    result = convert.convert_one(client, row, inside)
    assert result["state"] == "stopped" and "data folder" in result["message"] and not inside.exists()
    monkeypatch.setattr(convert.shutil, "disk_usage", lambda p: type("U", (), {"free": 10})())
    result = convert.convert_one(client, row, tmp_path / "work")
    assert result["state"] == "stopped" and "GiB free" in result["message"]
    assert server.state.media[org][media_id]["state"] == "awaiting_conversion"       # never claimed


def test_upload_links_must_cover_the_file_and_pass_the_link_check(tmp_path):
    f = tmp_path / "web.mp4"
    f.write_bytes(b"x" * 10)
    with pytest.raises(convert.CloudError) as e:
        convert.upload_parts(f, {"part_bytes": 4, "parts": [{"part_number": 1, "url": "https://example.org/1"}]})
    assert e.value.code == "bad_answer"
    links = {"part_bytes": 4, "parts": [{"part_number": n, "url": "http://example.org/p"} for n in (1, 2, 3)]}
    with pytest.raises(convert.CloudError) as e:
        convert.upload_parts(f, links)          # plain http off this laptop is never opened
    assert e.value.code == "bad_link"


def test_a_full_range_camera_clip_becomes_limited_range_8_bit(tmp_path):
    """Bite 2e on the Mac: every real GoPro and rig clip is full range (yuvj420p) and failed before this."""
    clip(tmp_path / "full.mp4", codec=("-c:v", "libx264", "-pix_fmt", "yuvj420p", "-color_range", "pc"))
    source = convert.facts(tmp_path / "full.mp4")
    assert source["pix_fmt"] == "yuvj420p"
    made = convert.encode(tmp_path / "full.mp4", tmp_path / "out.mp4", source, preset="ultrafast")
    assert made["pix_fmt"] == "yuv420p" and made["color_range"] in ("tv", "") and made["frame_count"] == source["frame_count"]
    assert ":out_range=tv" in convert.SCALE


def hdr_clip(path, transfer):
    """A ten-bit BT.2020 clip tagged PQ or HLG, as a phone records by default."""
    return clip(path, codec=("-c:v", "libx265", "-pix_fmt", "yuv420p10le", "-color_primaries", "bt2020",
                             "-color_trc", transfer, "-colorspace", "bt2020nc",
                             # ffmpeg 8 drops the -color_trc tag on this path; x265 writes it itself
                             "-x265-params", f"log-level=error:colorprim=bt2020:transfer={transfer}:colormatrix=bt2020nc"))


def mean_luma(path):
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-frames:v", "1", "-vf", "scale=32:18,format=gray",
                        "-f", "rawvideo", "-"], capture_output=True, check=True)
    return sum(r.stdout) / len(r.stdout)


@pytest.mark.parametrize("transfer", ["smpte2084", "arib-std-b67"])
def test_an_hdr_original_is_tone_mapped_to_a_standard_web_copy(server, client, tmp_path, transfer):
    x265 = "libx265" in subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
    if not x265 or not convert.can_tonemap():
        pytest.skip("needs libx265 to make a ten-bit HDR clip and ffmpeg's zscale filter")
    data = hdr_clip(tmp_path / "hdr.mp4", transfer)
    assert convert.facts(tmp_path / "hdr.mp4")["color_transfer"] == transfer
    org = server.state.add_org("Reef Check")
    media_id = server.state.add_upload(org, data, content_type="video/mp4")
    (result,) = convert.run_waiting(client, tmp_path / "work", preset="ultrafast")
    assert result["state"] == "ready", result
    assert "tone-mapped" in result["converter"]["settings"]
    web = tmp_path / "web.mp4"
    web.write_bytes(server.state.media[org][media_id]["data"])
    made = convert.facts(web)
    assert (made["codec"], made["pix_fmt"], made["color_transfer"]) == ("h264", "yuv420p", "bt709")
    assert made["frame_count"] == convert.facts(tmp_path / "hdr.mp4")["frame_count"]
    assert 40 < mean_luma(web) < 215            # a picture, not black, not blown out


def test_hdr_is_refused_with_the_fix_when_ffmpeg_cannot_tone_map(server, client, tmp_path, monkeypatch):
    if "libx265" not in subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout:
        pytest.skip("needs libx265 to make a ten-bit HDR clip")
    monkeypatch.setattr(convert, "can_tonemap", lambda: False)
    org = server.state.add_org("Reef Check")
    media_id = server.state.add_upload(org, hdr_clip(tmp_path / "hdr.mp4", "smpte2084"), content_type="video/mp4")
    (result,) = convert.run_waiting(client, tmp_path / "work")
    assert result["state"] == "failed" and "HDR" in result["message"] and "zscale" in result["message"]
    assert server.state.media[org][media_id]["error"]["code"] == "hdr_not_supported"


def test_a_raw_camera_stream_is_wrapped_frame_for_frame(tmp_path):
    def raw(name, rate, bframes):
        out = tmp_path / name
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc=size=160x120:rate={rate}:duration=2",
                        "-c:v", "libx264", "-bf", str(bframes), "-pix_fmt", "yuv420p", "-f", "h264", str(out)], check=True)
        return out
    plain = convert.wrap_h264(raw("a.h264", 15, 0), tmp_path / "a.mp4", fps=15)
    assert (plain["frame_count"], plain["fps"], plain["how"], plain["fps_assumed"]) == (30, 15.0, "copied", False)
    # reordered frames: a copy would lose some, so the stream is encoded again; no rate listed: a nominal one
    reordered = convert.wrap_h264(raw("b.h264", 30, 2), tmp_path / "b.mp4")
    assert (reordered["frame_count"], reordered["how"], reordered["fps_assumed"]) == (60, "re-encoded", True)
    assert reordered["fps"] == convert.NOMINAL_FPS and not (tmp_path / "b.mp4.part").exists()
    assert reordered["duration_s"] == 2.0 and convert.facts(tmp_path / "b.mp4")["color_range"] in ("tv", "")
    unlisted = convert.wrap_h264(tmp_path / "a.h264", tmp_path / "a2.mp4")          # copied, no rate listed
    assert (unlisted["fps"], unlisted["duration_s"], unlisted["how"]) == (30.0, 1.0, "copied")
    (tmp_path / "junk.h264").write_bytes(b"\x00\x00\x00\x01" + b"not a stream" * 20)
    with pytest.raises(convert.ConvertError):
        convert.wrap_h264(tmp_path / "junk.h264", tmp_path / "junk.mp4")
    assert not (tmp_path / "junk.mp4").exists()


def test_an_uploaded_raw_stream_is_refused_not_converted(server, client, tmp_path):
    org = server.state.add_org("Reef Check")
    media_id = server.state.add_upload(org, b"\x00\x00\x00\x01" + b"x" * 64, content_type="video/h264")
    (result,) = convert.run_waiting(client, tmp_path / "work", preset="ultrafast")
    assert result["state"] == "failed" and "not a video type" in result["message"]
    assert server.state.media[org][media_id]["state"] == "conversion_failed"


def test_a_failure_message_for_the_dashboard_holds_no_folder_of_this_mac():
    """Nick, 2026-12-14 (D180): nothing sent to the dashboard says who he is. Paths are cut to their last part."""
    home = str(Path.home())
    assert convert.no_paths(f"ffmpeg stopped on med_1.mov: {home}/Data dir/w/med_1.mov: Invalid data found") == \
        "ffmpeg stopped on med_1.mov: Data dir/w/med_1.mov: Invalid data found"
    work = Path("/Volumes/Nick R SSD/Nereus Data/nereus_convert")      # a drive and a folder with spaces (QC PR 315)
    assert convert.no_paths(f"ffmpeg stopped on med_3.mov: {work}/med_3/med_3.mov: Invalid data", (work,)) == \
        "ffmpeg stopped on med_3.mov: med_3/med_3.mov: Invalid data"
    assert convert.no_paths(f"no room in {work}", (work,)) == "no room in (folder)"
    assert convert.no_paths("ffmpeg could not start: No such file: '/opt/homebrew/bin/ffmpeg'") == \
        "ffmpeg could not start: No such file: 'ffmpeg'"
    assert convert.no_paths("/Volumes/Nick_R_SSD/x/med_2.h264 has no frames") == "med_2.h264 has no frames"
    assert convert.no_paths("kept 3/4 frames at 30000/1001 fps") == "kept 3/4 frames at 30000/1001 fps"
    assert home not in convert.no_paths(f"{home}/a.mov and ~/b/c.mov")
