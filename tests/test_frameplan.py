"""Frame plan v2 (app/screen/frameplan.py): scene dedupe by OWL fingerprint and object tracks, from a
synthetic screen index (no model, no video). Read-only on the project."""

import hashlib
import itertools
import json

import numpy as np
import pytest

from app.screen import frameplan, index


def vec(seed: int, near: int | None = None, noise: float = 0.0) -> np.ndarray:
    """A unit fingerprint; `near` gives one close to another seed's (cosine ~ 1 - noise^2 / 2)."""
    rng = np.random.default_rng(seed if near is None else near)
    v = rng.normal(size=768)
    if near is not None:
        v = v / np.linalg.norm(v) + noise * np.random.default_rng(seed).normal(size=768) / np.sqrt(768)
    return (v / np.linalg.norm(v)).astype(np.float32)


def write(folder, code, stills):
    """stills: (t, fingerprint, boxes) with boxes [prompt, score, [x0, y0, x1, y1]]."""
    for w, (t, pooled, boxes) in enumerate(stills):
        index.add_still(folder, code, {"w": w, "t": t, "status": "screened", "scores": {}, "boxes": boxes},
                        top=np.zeros((2, 768)), pooled=pooled)


def box(x, y, s=0.9, name="urchin", w=0.08):
    return [name, s, [x, y, x + w, y + w]]


def test_a_swim_back_over_the_same_patch_is_a_repeat_of_any_earlier_still(tmp_path):
    a, b = vec(1), vec(2)
    write(tmp_path, "v1", [(0.0, a, [box(0.2, 0.2)]), (2.5, b, [box(0.6, 0.6)]), (5.0, vec(3, near=1, noise=0.05), [box(0.2, 0.2)])])
    stills = frameplan.load(tmp_path, "v1")
    same, near = frameplan.dedupe(stills, 0.95)
    assert same == [None, None, 0]        # the third still repeats the first, not the one before it
    assert near[2] > 0.99 and near[1] < 0.2


def test_one_urchin_drifting_across_four_stills_is_one_track_and_one_frame(tmp_path):
    scene = [vec(10 + i, near=10, noise=0.35) for i in range(4)]   # one scene, not repeats (cos ~0.89)
    write(tmp_path, "v1", [(2.5 * i, scene[i], [box(0.30 + 0.01 * i, 0.40)]) for i in range(4)])
    stills = frameplan.load(tmp_path, "v1")
    assert all(0.85 <= float(a["pooled"] @ b["pooled"]) < 0.95 for a, b in itertools.pairwise(stills))
    tracks = frameplan.link(stills)
    assert len(tracks) == 1 and len(tracks[0]["items"]) == 4
    p = frameplan.plan_video(tmp_path, "v1")
    assert p["today"]["frames"] == 4 and p["plan"]["frames"] == 1
    assert p["today"]["boxes_to_sam"] == 4 and p["plan"]["boxes_to_sam"] == 1


def test_tracks_break_on_a_scene_change_or_a_long_gap_and_ignore_the_class_name(tmp_path):
    s0 = vec(20)
    write(tmp_path, "v1", [
        (0.0, s0, [box(0.3, 0.3, name="urchin")]),
        (2.5, vec(21, near=20, noise=0.3), [box(0.31, 0.3, name="sea star", s=0.5)]),   # same object, other name
        (5.0, vec(22), [box(0.31, 0.3)]),                                                 # new scene: new track
        (20.0, vec(23, near=22, noise=0.3), [box(0.31, 0.3)]),                           # 15 s later: new track
    ])
    tracks = frameplan.link(frameplan.load(tmp_path, "v1"))
    assert [len(t["items"]) for t in tracks] == [2, 1, 1]
    assert tracks[0]["cls"] == "urchin"   # the most common name; ties go to the first seen


def test_overlapping_owl_boxes_on_one_object_count_once_and_big_boxes_are_not_objects():
    still = {"boxes": [box(0.3, 0.3, s=0.9), box(0.305, 0.3, s=0.8, name="sea star"), box(0.6, 0.6, s=0.5),
                       box(0.0, 0.0, s=0.9, w=0.5), box(0.8, 0.8, s=0.2)]}
    got = frameplan.object_boxes(still)
    assert [(b[0], b[1]) for b in got] == [("urchin", 0.9), ("urchin", 0.5)]   # merged, >= 10 % area and < 0.30 dropped


def test_the_cover_picks_the_fewest_stills_and_prefers_whole_sharp_views():
    tracks = [{"id": 0, "items": [(0, box(0.0, 0.3, s=0.9)), (1, box(0.3, 0.3, s=0.9))]},   # cut by the edge in still 0
              {"id": 1, "items": [(1, box(0.6, 0.3)), (2, box(0.6, 0.3))]},
              {"id": 2, "items": [(2, box(0.1, 0.7))]}]
    assert frameplan.cover(tracks, {0, 1, 2}) == [1, 2]
    assert frameplan.cover(tracks, {0}) == [0]
    t2 = [{"id": 0, "items": [(0, box(0.0, 0.3, s=0.9)), (1, box(0.3, 0.3, s=0.9))]}]
    assert frameplan.cover(t2, {0, 1}) == [1]   # the whole view wins over the one cut by the frame edge


def test_empty_stills_keep_one_in_ten_like_today(tmp_path):
    write(tmp_path, "v1", [(2.5 * i, vec(100 + i), []) for i in range(25)])
    p = frameplan.plan_video(tmp_path, "v1")
    assert p["today"]["frames"] == 3 and p["plan"]["frames"] == 3   # stills 0, 10, 20
    assert p["tracks"]["count"] == 0


def tree_hash(root):
    h = hashlib.sha256()
    for f in sorted(p for p in root.rglob("*") if p.is_file()):
        h.update(str(f.relative_to(root)).encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def test_the_cli_reports_totals_writes_only_its_out_file_and_refuses_an_out_inside_the_project(tmp_path, capsys):
    proj = tmp_path / "proj"
    write(proj, "v1", [(0.0, vec(1), [box(0.3, 0.3)]), (2.5, vec(2, near=1, noise=0.01), [box(0.3, 0.3)])])
    write(proj, "v2", [(0.0, vec(5), [])])
    before = tree_hash(proj)
    out = tmp_path / "plan.json"
    frameplan.main([str(proj), "--out", str(out)])
    assert tree_hash(proj) == before
    p = json.loads(out.read_text())
    assert [v["video"] for v in p["videos"]] == ["v1", "v2"]
    assert p["total"]["today_frames"] == 3 and p["total"]["plan_frames"] == 2
    assert "TOTAL" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        frameplan.main([str(proj), "--out", str(proj / "x.json")])
    with pytest.raises(SystemExit):
        frameplan.main([str(tmp_path / "nope")])


def test_a_missing_features_file_fails_with_a_fix(tmp_path):
    write(tmp_path, "v1", [(0.0, vec(1), [])])
    for f in (tmp_path / "screen" / "v1" / "feats").iterdir():
        f.unlink()
    with pytest.raises(RuntimeError, match="Run the OWL screen on this video again"):
        frameplan.load(tmp_path, "v1")


def test_a_camera_pan_is_followed_so_static_objects_keep_their_tracks(tmp_path):
    objs = [(0.20, 0.30), (0.45, 0.55), (0.60, 0.25)]
    # the diver pans 0.15 of the frame per still: no box overlaps its own last box without the shift
    write(tmp_path, "v1", [(2.5 * i, vec(41 + i, near=40, noise=0.3),
                            [box(x - 0.15 * i, y) for x, y in objs if x - 0.15 * i > 0.02]) for i in range(3)])
    stills = frameplan.load(tmp_path, "v1")
    assert frameplan.shift([box(0.2, 0.3), box(0.45, 0.55)], [box(0.05, 0.3), box(0.30, 0.55), box(0.8, 0.8)]) \
        == pytest.approx((-0.15, 0.0))
    tracks = frameplan.link(stills)
    assert sorted(len(t["items"]) for t in tracks) == [2, 3, 3]   # the object at x 0.20 leaves the frame after still 1
    assert frameplan.shift([box(0.2, 0.3)], [box(0.5, 0.5)]) == (0.0, 0.0)   # one pair proves nothing


def test_centring_removes_the_shared_part_so_different_scenes_stop_looking_alike(tmp_path):
    common = vec(50)
    scenes = []
    for i in range(30):   # every still is 0.99 alike in raw form: one strong shared part, a small own part
        own = vec(60 + i)
        v = common * 0.99 + own * 0.14
        scenes.append((v / np.linalg.norm(v)).astype(np.float32))
    write(tmp_path, "v1", [(2.5 * i, scenes[i], []) for i in range(30)])
    raw = frameplan.load(tmp_path, "v1")
    assert float(raw[0]["pooled"] @ raw[5]["pooled"]) > 0.97
    mean = frameplan.centre(tmp_path, ["v1"])
    cen = frameplan.load(tmp_path, "v1", mean)
    assert abs(float(cen[0]["pooled"] @ cen[5]["pooled"])) < 0.3
    assert frameplan.dedupe(raw, 0.95)[0].count(None) == 1           # raw: all one scene
    assert frameplan.dedupe(cen, 0.90)[0].count(None) == 30          # centred: 30 scenes
    assert frameplan.plan(tmp_path)["centred"] is True
