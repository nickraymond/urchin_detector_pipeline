"""Sprint SC bite 1 (D100, D101): the screen job and its index. Synthetic videos made by ffmpeg at
test time and a stand-in model (tests/fake_owl.py); no real footage, no weights, no torch."""

import json
import subprocess

import numpy as np
from PIL import Image

from app.screen import index, job as screen_job
from app.screen.keyframes import Keyframes
from app.screen.worker import candidates
from tests import fake_owl
from tests.test_app_skeleton import client_for, write_config
from tests.test_clips import wait_for
from tests.test_ingest import digest


def keyed_video(path, seconds=10, size="320x240", src="testsrc", gop=10):
    """10 fps with a keyframe every `gop` frames (1 per second by default), like the GoPro's."""
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"{src}{':' if '=' in src else '='}size={size}:rate=10",
                    "-t", str(seconds), "-c:v", "libx264", "-g", str(gop), "-keyint_min", str(gop),
                    "-sc_threshold", "0", "-pix_fmt", "yuv420p", "-y", str(path)], check=True)
    return path


def test_keyframes_only_with_their_times_and_fit_into_960(tmp_path):
    v = keyed_video(tmp_path / "a.mp4", seconds=6, size="1280x720")
    got = list(Keyframes(str(v)))
    assert [round(t, 2) for t, _ in got] == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    assert {im.size for _, im in got} == {(960, 540)}


def test_keyframes_of_an_unreadable_file_name_the_problem(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    try:
        list(Keyframes(str(bad)))
    except RuntimeError as e:
        assert "bad.mp4" in str(e)
    else:
        raise AssertionError("no error")


def test_one_still_per_window_the_sharpest():
    sharp = Image.fromarray((np.indices((64, 64)).sum(0) % 2 * 255).astype(np.uint8)).convert("RGB")
    flat = Image.new("RGB", (64, 64), (90, 90, 90))
    frames = [(0.0, flat), (1.0, sharp), (2.0, flat), (2.6, flat), (4.9, sharp), (5.2, flat)]
    got = [(w, t) for w, t, _, _ in candidates(iter(frames), 2.5, 3)]
    # windows [0, 2.5), [2.5, 5), [5, 7.5): the sharp frame wins in the first two
    assert got == [(0, 1.0), (1, 4.9), (2, 5.2)]
    # a time past the last window (rounding at a video's end) counts in the last one
    assert [w for w, *_ in candidates(iter([(7.6, flat)]), 2.5, 3)] == [2]


def test_settings_key_and_windows():
    s = {"model_id": index.MODEL_ID, "size": 960, "every_s": 2.5, "top_k": 32}
    assert index.settings_key(s) == index.settings_key(dict(s))
    assert index.settings_key({**s, "every_s": 2.0}) != index.settings_key(s)
    assert index.windows(10.0, 2.5) == 4 and index.windows(10.1, 2.5) == 5 and index.windows(0, 2.5) == 1


def project(tmp_path, monkeypatch, hook="tests.fake_owl:FakeOwl", seconds=10, src="testsrc", dup=0):
    monkeypatch.setattr(screen_job, "MODEL_HOOK", hook)
    lib = tmp_path / "lib"
    keyed_video(lib / "a.MP4", seconds=seconds, src=src)
    data = tmp_path / "data"
    data.mkdir()
    client = client_for(write_config(tmp_path, data, roots=[str(lib)]))
    client.post("/projects", data={"name": "p"})
    client.post("/p/p/ingest/add", data={"folder": str(lib), "paths": [str(lib / "a.MP4")]})
    client.post("/p/p/extract/filter", data={"blur": "0", "dup": str(dup)})   # the screen uses dup
    return client, lib, data / "projects" / "p"


def status(client):
    return client.get("/p/p/clips/screen/status").json()


def code_of(folder):
    return next(p.name for p in (folder / "screen").iterdir() if p.is_dir())


def test_screen_job_writes_the_index_and_a_rerun_redoes_nothing(tmp_path, monkeypatch):
    client, lib, folder = project(tmp_path, monkeypatch)
    before = digest(lib)
    page = client.get("/p/p/clips").text
    assert "Suggest clips" in page and "urchin" in page        # default: the object classes' prompts
    client.post("/p/p/clips/screen", data={"v": "", "prompts": "purple sea urchin, sea star"})
    assert wait_for(lambda: status(client)["job"].get("state") == "done", 60), status(client)
    st = status(client)
    assert st["job"]["done"] == st["job"]["total"] == 4          # 10 s in windows of 2.5 s
    code = code_of(folder)
    recs = index.read_stills(folder, code)
    assert [r["w"] for r in recs] == [0, 1, 2, 3] and {r["status"] for r in recs} == {"screened"}
    assert set(recs[0]["scores"]) == {"purple sea urchin", "sea star"}
    f = index.read_feats(folder, code, recs[0])
    assert f["top"].shape == (32, 768) and f["top"].dtype == np.float16
    assert f["pooled"].shape == (768,) and f["pooled"].dtype == np.float32
    p = index.video_dir(folder, code) / "feats" / recs[0]["feats"]
    assert p.suffix == ".npz" and p.stat().st_size < 52_224 + 1024   # D101: 52,224 B + npz headers
    assert fake_owl.calls(folder) == 4
    assert set((folder / "owl_calls.txt").read_text().split()) == {"960x720"}   # whole frame, 960 px
    done = index.read_done(folder, code)
    assert done["stills"] == 4 and done["keyframes"] == 10 and done["wall_s"] > 0
    s = st["summary"]
    assert s["done"] == 1 and s["stills"] == 4 and s["footage_s"] > 9 and s["ratio"] > 0
    assert "footage time" in client.get("/p/p/clips").text
    idx = json.loads((folder / "screen" / "index.json").read_text())
    assert idx["every_s"] == 2.5 and idx["top_k"] == 32 and idx["model_id"] == index.MODEL_ID
    # a second run skips the finished video: no model pass at all
    client.post("/p/p/clips/screen", data={"v": "", "prompts": "purple sea urchin"})
    assert wait_for(lambda: status(client)["job"].get("state") == "done"
                    and status(client)["job"]["id"] != st["job"]["id"], 60)
    assert fake_owl.calls(folder) == 4
    assert digest(lib) == before                                 # SPEC constraint 4
    assert not list(folder.rglob("*.jpg")) or all("thumbs" in str(p) or "strip" in str(p)
                                                   for p in folder.rglob("*.jpg"))   # no still saved


def test_pause_and_resume_repeat_and_skip_no_still(tmp_path, monkeypatch):
    client, lib, folder = project(tmp_path, monkeypatch, hook="tests.fake_owl:SlowOwl", seconds=20)
    client.post("/p/p/clips/screen", data={"v": "", "prompts": "urchin"})
    assert wait_for(lambda: status(client)["job"].get("done", 0) >= 2, 60)
    j = status(client)["job"]
    client.post(f"/jobs/{j['id']}/pause", data={"back": "/p/p/clips"})
    assert wait_for(lambda: status(client)["job"]["state"] == "paused", 30)
    n = fake_owl.calls(folder)
    code = code_of(folder)
    assert 2 <= n < 8 and len(index.read_stills(folder, code)) == n
    assert index.read_done(folder, code) is None and index.read_partial(folder, code)["wall_s"] > 0
    client.post(f"/jobs/{j['id']}/resume", data={"back": "/p/p/clips"})
    assert wait_for(lambda: status(client)["job"]["state"] == "done", 60)
    recs = index.read_stills(folder, code)
    assert [r["w"] for r in recs] == list(range(8))              # each window once, in order
    assert fake_owl.calls(folder) == 8
    assert index.read_done(folder, code)["runs"] == 2


def test_near_duplicates_are_not_screened(tmp_path, monkeypatch):
    # a still scene: every window after the first is a near-duplicate of it (Extract's rule)
    client, lib, folder = project(tmp_path, monkeypatch, src="color=c=red", dup=4)
    client.post("/p/p/clips/screen", data={"v": "", "prompts": "urchin"})
    assert wait_for(lambda: status(client)["job"].get("state") == "done", 60)
    recs = index.read_stills(folder, code_of(folder))
    assert [r["status"] for r in recs] == ["screened", "duplicate", "duplicate", "duplicate"]
    assert fake_owl.calls(folder) == 1
    assert recs[0]["scores"]["urchin"] > 0.9                     # the stand-in scores red
    assert status(client)["summary"]["duplicates"] == 3


def test_an_index_with_other_settings_is_moved_aside_not_erased(tmp_path):
    folder = tmp_path / "p"
    folder.mkdir()
    s = {"model_id": index.MODEL_ID, "size": 960, "every_s": 2.5, "top_k": 32}
    index.open_index(folder, s, ["urchin"])
    index.add_still(folder, "abc123", {"w": 0, "t": 0.0, "status": "screened", "scores": {}},
                    np.zeros((32, 768)), np.zeros(768))
    again = index.open_index(folder, s, ["sea star"])
    assert again["moved_to"] is None and len(again["runs"]) == 2
    moved = index.open_index(folder, {**s, "every_s": 2.0}, ["urchin"])
    assert moved["moved_to"] and (tmp_path / "p" / "screen_older").is_dir()
    assert list((tmp_path / "p" / "screen_older").rglob("0.npz"))
    assert index.read_stills(folder, "abc123") == []


def test_screen_refuses_no_classes_and_a_second_run(tmp_path, monkeypatch):
    client, lib, folder = project(tmp_path, monkeypatch, hook="tests.fake_owl:SlowOwl", seconds=20)
    r = client.post("/p/p/clips/screen", data={"v": "", "prompts": " , "})
    assert "at least one class" in r.text
    client.post("/p/p/clips/screen", data={"v": "", "prompts": "urchin"})
    r = client.post("/p/p/clips/screen", data={"v": "", "prompts": "urchin"})
    assert "already queued, scheduled or running" in r.text
    j = status(client)["job"]
    client.post(f"/jobs/{j['id']}/cancel", data={"back": "/p/p/clips"})
    assert wait_for(lambda: status(client)["job"]["state"] == "cancelled", 30)


def test_the_job_module_names_the_screen():
    k = screen_job.screen_kind()
    assert k.name == "screen" and k.module == "app.screen.worker" and k.env["HF_HUB_OFFLINE"] == "1"


def test_the_screen_stores_owl_boxes_and_box_min_is_part_of_the_settings_key(tmp_path, monkeypatch):
    """D125 (OWL_FLOW_SPEC step 3): every screened still keeps OWL's boxes from index.BOX_MIN."""
    import json
    client, lib, folder = project(tmp_path, monkeypatch, hook="tests.fake_owl:FakeOwlBoxes")
    client.post("/p/p/clips/screen", data={"v": "", "prompts": "sea urchin"})
    assert wait_for(lambda: status(client)["job"].get("state") == "done", 60), status(client)
    idx = json.loads((folder / "screen" / "index.json").read_text())
    assert idx["box_min"] == index.BOX_MIN
    recs = [json.loads(l) for l in (folder / "screen" / code_of(folder) / "stills.jsonl").read_text().splitlines()]
    screened = [r for r in recs if r["status"] == "screened"]
    assert screened and all("boxes" in r for r in screened)
    for r in screened:
        assert all(b[0] == "sea urchin" and b[1] >= index.BOX_MIN and len(b[2]) == 4 for b in r["boxes"])
    s = {"model_id": index.MODEL_ID, "size": 960, "every_s": 2.5, "top_k": 32}
    assert index.settings_key({**s, "box_min": 0.1}) != index.settings_key(s)   # an index without boxes is redone
