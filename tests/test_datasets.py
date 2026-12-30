"""S8 bite 2a: dataset versions (app/datasets): freeze from an export, manifest, hash, and
every group keeping its split across versions (D60, D61). Synthetic exports only."""

import json

import pytest

from app.datasets import splits as ds_splits
from app.datasets import benchmark, versions
from tests.dataset_fixtures import dive, fake_export, frame


def tree(p):
    return {str(f.relative_to(p)): f.read_bytes() for f in sorted(p.rglob("*")) if f.is_file()}


def four_dives():
    return dive("reef", 1, 14) + dive("cove", 2, 4) + dive("wall", 3, 2) + dive("arch", 4, 1)


def test_freeze_writes_a_version_with_manifest_counts_and_hash(tmp_path):
    frames = four_dives()
    frames[0]["split_ok"] = "no"                      # cover only: not detector data
    export = fake_export(tmp_path, frames)
    res = versions.freeze(tmp_path, "  first   run ")
    m = res["manifest"]
    assert res["new"] and res["number"] == 1 and m["name"] == "first run" and m["previous"] is None
    v1 = tmp_path / "datasets" / "v1"
    assert json.loads((v1 / "manifest.json").read_text()) == m
    assert not list((tmp_path / "datasets").glob("*.new"))
    # frames by reference: each image once, under its content hash, bytes equal to the export's
    for f in m["frames"]:
        stored = tmp_path / "datasets" / "images" / f["image"]
        assert stored.read_bytes() == (export / "images" / f["file"]).read_bytes()
        assert versions.sha256_file(stored) == f["image"].split(".")[0]
    # version 1 takes the export's splits as they are; whole groups, all three splits used
    want = {s: (export / "splits" / f"{s}.txt").read_text() for s in ("train", "valid", "test")}
    assert {s: (v1 / "splits" / f"{s}.txt").read_text() for s in want} == want
    assert {g["carried"] for g in m["groups"]} == {"export"} and len(m["groups"]) == 4
    assert m["counts"]["frames"] == {"train": 15, "valid": 4, "test": 2}
    assert m["counts"]["detector_frames"]["train"] == 14
    urchin = next(c for c in m["counts"]["classes"] if c["name"] == "purple urchin")
    assert urchin["objects"] == {"train": 28, "valid": 8, "test": 4}
    assert urchin["frames"] == {"train": 14, "valid": 4, "test": 2}
    # the label files are recorded by hash and the hash is the content's
    for rel, sha in m["files"].items():
        assert versions.sha256_file(v1 / rel) == sha
    assert m["hash"] == versions.content_hash(m) and len(m["hash"]) == 64


def test_same_export_again_writes_no_new_version_and_changes_nothing(tmp_path):
    fake_export(tmp_path, four_dives())
    versions.freeze(tmp_path)
    before = tree(tmp_path / "datasets")
    fake_export(tmp_path, four_dives(), at="2026-11-28T09:00:00")    # a re-export, same content
    res = versions.freeze(tmp_path, "another name")
    assert not res["new"] and res["number"] == 1
    assert tree(tmp_path / "datasets") == before


def test_groups_keep_their_split_when_the_export_deals_them_again(tmp_path):
    """The export deals its groups again once the data changes (D43); the version does not."""
    fake_export(tmp_path, four_dives())
    v1 = versions.freeze(tmp_path)["manifest"]
    old = {f["file"]: f["split"] for f in v1["frames"]}
    assert {g["group"]: g["split"] for g in v1["groups"]}["reef 2025-10-01"] == "train"
    # a much bigger new dive: the export alone would now put "cove" somewhere else
    frames = four_dives() + dive("pinnacle", 5, 40) + dive("reef", 1, 16)[14:]
    export = fake_export(tmp_path, frames)
    moved = [f for f in old if f not in (export / "splits" / f"{old[f]}.txt").read_text()]
    assert moved, "the fixture must make the export re-deal at least one old frame"
    before = tree(tmp_path / "datasets" / "v1")
    res = versions.freeze(tmp_path)
    v2 = res["manifest"]
    assert res["number"] == 2 and v2["previous"] == 1
    now = {f["file"]: f["split"] for f in v2["frames"]}
    assert all(now[f] == s for f, s in old.items())               # nothing moved
    groups = {g["group"]: g for g in v2["groups"]}
    assert groups["reef 2025-10-01"]["carried"] == "v1" and groups["reef 2025-10-01"]["frames"] == 16
    assert all(now[f["file"]] == "train" for f in frames if "reef" in f["file"])   # joined
    assert groups["pinnacle 2025-10-05"]["carried"] == "new"
    coco = json.loads((tmp_path / "datasets" / "v2" / "detector_coco.json").read_text())
    assert all(i["split"] == now[i["file_name"]] for i in coco["images"])
    assert tree(tmp_path / "datasets" / "v1") == before            # versions are never changed
    assert len(list((tmp_path / "datasets" / "images").iterdir())) == len(frames)   # stored once


def test_new_groups_are_dealt_toward_70_20_10_from_the_carried_counts():
    prev = {"number": 3, "frames": [{"file": f"a{i}", "split": "train"} for i in range(10)],
            "groups": [{"group": "A", "split": "train", "frames": 10}]}
    frames = [{"file": f"a{i}", "group": "A", "split": "test"} for i in range(10)]
    frames += [{"file": f"b{i}", "group": "B", "split": "train"} for i in range(4)]
    frames += [{"file": f"c{i}", "group": "C", "split": "train"} for i in range(2)]
    by_frame, groups = ds_splits.assign(frames, [prev])
    got = {g["group"]: (g["split"], g["carried"]) for g in groups}
    assert got == {"A": ("train", "v3"), "B": ("valid", "new"), "C": ("test", "new")}
    assert by_frame["a0"] == "train" and by_frame["b0"] == "valid" and by_frame["c1"] == "test"


def test_a_dive_that_straddled_splits_keeps_its_test_frames_out_of_training():
    """D61: v1 grouped by video (fewer than 3 dives) and put one dive's two videos in train
    and test; later the export groups by site + date. Old frames stay; new ones go to test."""
    prev = {"number": 1,
            "frames": [{"file": "x1", "split": "train"}, {"file": "x2", "split": "test"}],
            "groups": [{"group": "/v/a.MP4", "split": "train", "frames": 1},
                       {"group": "/v/b.MP4", "split": "test", "frames": 1}]}
    frames = [{"file": f, "group": "reef 2025-10-01", "split": "train"} for f in ("x1", "x2", "x3")]
    by_frame, groups = ds_splits.assign(frames, [prev])
    assert by_frame == {"x1": "train", "x2": "test", "x3": "test"}
    assert groups == [{"group": "reef 2025-10-01", "frames": 3, "split": "test", "carried": "v1",
                       "straddles": ["test", "train"]}]


def test_freeze_refuses_without_a_good_export_and_writes_nothing(tmp_path):
    with pytest.raises(versions.FreezeError, match="No export yet"):
        versions.freeze(tmp_path)
    export = fake_export(tmp_path, four_dives())
    s = json.loads((export / "summary.json").read_text())
    (export / "summary.json").write_text(json.dumps({**s, "ok": False}))
    with pytest.raises(versions.FreezeError, match="did not pass its checks"):
        versions.freeze(tmp_path)
    assert not (tmp_path / "datasets").exists()


def test_a_stopped_freeze_leaves_no_version_and_the_next_one_cleans_up(tmp_path):
    fake_export(tmp_path, four_dives())

    def stop(i, n, name):
        if i == 3:
            raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        versions.freeze(tmp_path, progress=stop)
    assert versions.list_versions(tmp_path) == [] and (tmp_path / "datasets" / "v1.new").is_dir()
    assert versions.freeze(tmp_path)["number"] == 1
    assert [p.name for p in (tmp_path / "datasets").iterdir() if p.name != "images"] == ["v1"]


def test_stills_and_the_video_fallback_group_like_the_export():
    """A still's source is its own path (app/stages/ingest.py), so each still is its own group
    unless its folder's name carries a site and date, exactly as app/export/splits.py does."""
    from app.export import splits as export_splits
    still = "/stills/tidepool/IMG_0042.JPG"
    assert ds_splits.group_of(still, "IMG_0042_abc123_0.jpg", "site and dive date") == still
    dated = "/stills/reef-25-10-01-shore/IMG_0001.JPG"
    assert ds_splits.group_of(dated, "f.jpg", "site and dive date") == "reef 2025-10-01"
    for src in (still, dated):
        frames = [{"file": f"f{i}.jpg", "source": s} for i, s in enumerate((src, "/a.MP4", "/b.MP4", "/c.MP4"))]
        ours = ds_splits.group_of(src, "f0.jpg", "site and dive date")
        assert ours in {g["group"] for g in export_splits.split(frames)["groups"]}
    src = "/videos/reef-25-10-01-0900-xx-GOPR.MP4"
    assert ds_splits.group_of(src, "f.png", "site and dive date") == "reef 2025-10-01"
    assert ds_splits.group_of(src, "f.png", "video") == src
    assert ds_splits.group_of(src, "f.png", "time in each video", "valid") == f"{src} [valid]"


def test_a_one_video_dataset_is_split_by_time_and_later_versions_keep_the_frames(tmp_path):
    """Nick, 2026-12-08: one video gives all three splits (by time); its frames keep them in the next version and
    its new frames join the group of their time slice."""
    src = "/videos/reef-25-10-01-0900-xx-GOPR.MP4"
    first = [frame(src, i) for i in range(10)]
    fake_export(tmp_path, first)
    versions.freeze(tmp_path)
    m1 = versions.list_versions(tmp_path)[-1]
    assert m1["grouped_by"] == "time in each video" and "read a little high" in m1["split_warning"]
    assert {s: m1["counts"]["frames"][s] for s in ("train", "valid", "test")} == {"train": 7, "valid": 2, "test": 1}
    fake_export(tmp_path, first + [frame(src, 10 + i) for i in range(10)])
    versions.freeze(tmp_path)
    m2 = versions.list_versions(tmp_path)[-1]
    old = {f["file"]: f["split"] for f in m1["frames"]}
    assert all(f["split"] == old[f["file"]] for f in m2["frames"] if f["file"] in old)
    assert all(g["group"].rsplit(" [", 1)[1][:-1] == g["split"] and not g["straddles"] for g in m2["groups"])
    assert m2["counts"]["frames"] == {"train": 11, "valid": 6, "test": 3}   # old 7/2/1 kept, new 4/4/2 by time
    assert frame(src, 0)["file"].endswith("_0.png")


def test_a_video_added_in_a_later_version_keeps_its_time_slices(tmp_path):
    """QE on a06fa2f: v1 = one 10-frame video, v2 adds a 3-frame video: its slices stay train / valid / test, for
    every pair of sizes, and no old frame moves."""
    for n1 in (1, 2, 3, 5, 10):
        for n2 in (1, 2, 3, 4, 7, 10):
            folder = tmp_path / f"{n1}-{n2}"
            a = [frame("/videos/reef-25-10-01-0900-xx-A.MP4", i) for i in range(n1)]
            b = [frame("/videos/reef-25-10-01-1000-xx-B.MP4", i) for i in range(n2)]
            fake_export(folder, a)
            versions.freeze(folder)
            m1 = versions.list_versions(folder)[-1]
            fake_export(folder, a + b)
            versions.freeze(folder)
            m2 = versions.list_versions(folder)[-1]
            got = {f["file"]: f["split"] for f in m2["frames"]}
            assert all(got[f["file"]] == f["split"] for f in m1["frames"])
            from app.export import splits as export_splits
            want = export_splits.by_time([{**f, "timestamp_ms": None} for f in b])
            assert {f["file"]: got[f["file"]] for f in b} == want, (n1, n2)
            assert all(not g["straddles"] and g["group"].endswith(f"[{g['split']}]") for g in m2["groups"])
    assert [got[f["file"]] for f in b][-1] == "test"          # the last case: 10 + 10, the new video's end is test


def test_a_frame_left_out_of_one_version_and_back_in_the_next_keeps_its_split(tmp_path):
    """QE PR 61 nit 3: the carry looks at every earlier version, newest first, not only the
    one before: a test group that is un-accepted for one version and comes back stays test."""
    fake_export(tmp_path, four_dives())
    v1 = versions.freeze(tmp_path)["manifest"]
    wall = [f["file"] for f in v1["frames"] if f["group"] == "wall 2025-10-03"]
    assert {f["split"] for f in v1["frames"] if f["file"] in wall} == {"test"}
    without = [f for f in four_dives() if "wall" not in f["file"]]
    fake_export(tmp_path, without + dive("pinnacle", 5, 40))
    v2 = versions.freeze(tmp_path)["manifest"]
    assert not [f for f in v2["frames"] if f["file"] in wall]
    fake_export(tmp_path, four_dives() + dive("pinnacle", 5, 40) + dive("ledge", 6, 30))
    v3 = versions.freeze(tmp_path)["manifest"]
    assert {f["split"] for f in v3["frames"] if f["file"] in wall} == {"test"}
    groups = {g["group"]: g for g in v3["groups"]}
    assert groups["wall 2025-10-03"]["carried"] == "v1"
    assert groups["pinnacle 2025-10-05"]["carried"] == "v2" and groups["ledge 2025-10-06"]["carried"] == "new"
    v2_split = {f["file"]: f["split"] for f in v2["frames"]}
    assert all(f["split"] == v2_split[f["file"]] for f in v3["frames"] if f["file"] in v2_split)


def test_the_same_frame_with_other_image_bytes_keeps_its_split(tmp_path):
    """QE PR 61 nit 4: the carry key is the file name, not the image hash (a rotated still is
    re-encoded on every Export, so its bytes may change). New bytes = a new version, a second
    stored image, the same split; version 1 still reads its own image."""
    from PIL import Image
    export = fake_export(tmp_path, four_dives())
    v1 = versions.freeze(tmp_path)["manifest"]
    f0 = next(f for f in v1["frames"] if f["split"] == "test")
    fake_export(tmp_path, four_dives() + dive("pinnacle", 5, 40))      # the export re-deals
    Image.new("RGB", (64, 48), (9, 9, 9)).save(export / "images" / f0["file"])
    res = versions.freeze(tmp_path)
    again = next(f for f in res["manifest"]["frames"] if f["file"] == f0["file"])
    assert res["new"] and again["split"] == "test" and again["image"] != f0["image"]
    store = tmp_path / "datasets" / "images"
    assert (store / f0["image"]).is_file() and (store / again["image"]).is_file()
    assert versions.sha256_file(store / f0["image"]) == f0["image"].split(".")[0]


def test_grouping_back_from_dive_to_video_keeps_the_dive_held_out():
    """QE PR 63 nit 1: v1 by video (A train, B test), v2 one dive holding both (new frames to
    test), v3 by video again: a new frame of video A must not train next to that dive's test
    frames. Old frames stay where they were; the group is listed as straddling."""
    v1 = {"number": 1, "frames": [{"file": "a1", "split": "train"}, {"file": "b1", "split": "test"}],
          "groups": [{"group": "/v/A.MP4", "split": "train", "frames": 1},
                     {"group": "/v/B.MP4", "split": "test", "frames": 1}]}
    dive = [{"file": f, "group": "reef 2025-10-01", "split": "train"} for f in ("a1", "b1", "a2")]
    by2, groups2 = ds_splits.assign(dive, [v1])
    assert by2 == {"a1": "train", "b1": "test", "a2": "test"}
    v2 = {"number": 2, "frames": [{"file": f, "split": s} for f, s in by2.items()], "groups": groups2}
    again = [{"file": f, "group": "/v/A.MP4", "split": "train"} for f in ("a1", "a2", "a3")] + \
            [{"file": "b1", "group": "/v/B.MP4", "split": "train"}]
    by3, groups3 = ds_splits.assign(again, [v1, v2])
    assert by3 == {"a1": "train", "a2": "test", "a3": "test", "b1": "test"}
    a = next(g for g in groups3 if g["group"] == "/v/A.MP4")
    assert (a["split"], a["straddles"], a["carried"]) == ("test", ["test", "train"], "v2")


@pytest.mark.parametrize("dives", [four_dives(), dive("reef", 1, 8) + dive("cove", 2, 8)])     # by dive, and by time
def test_a_benchmark_video_is_test_whoever_freezes(tmp_path, dives):
    """QC PR 351: the older Datasets page put benchmark.json's videos in Train."""
    folder = tmp_path / "projects" / "p"
    fake_export(folder, dives)
    plain = versions.plan(folder)["manifest"]["frames"]
    video = next(f["source"] for f in plain if f["split"] == "train")
    mine = [f["file"] for f in plain if f["source"] == video]
    (tmp_path / benchmark.FILE).write_text(json.dumps({"test": [video.split("/")[-1]]}))
    m = versions.freeze(folder)["manifest"]
    assert mine and all(f["split"] == "test" for f in m["frames"] if f["file"] in mine)
    assert {i["file_name"]: i["split"] for i in json.loads((folder / "datasets/v1/detector_coco.json").read_text())[
        "images"]}[mine[0]] == "test"
    assert mine[0] not in (folder / "datasets/v1/splits/train.txt").read_text()
    placed = {"grouped_by": "video", "files": {f["file"]: ["train", "x"] for f in m["frames"]}}
    with pytest.raises(versions.FreezeError, match="Test or Off only"):
        versions.plan(folder, placed=placed)
    (tmp_path / benchmark.FILE).write_text('{"tset": []}')
    with pytest.raises(versions.FreezeError, match="Fix it first"):
        versions.freeze(folder)


@pytest.mark.parametrize("by_time", [False, True])
def test_a_dive_that_was_test_stays_test_when_its_date_is_read_now(tmp_path, monkeypatch, by_time):
    """D226: v1 was made when "21-7-30" was not read, so each video was its own group. A new video of the dive, with none
    of the old stills left, does not train a model that is scored on v1's Test."""
    from app.export import splits as export_splits
    old = "/videos/South Wreck-21-7-30-0946-x-f4.MP4"
    others = [v for v in ("/videos/reef-25-10-01-0900-x-a.MP4", "/videos/cove-25-10-02-0900-x-a.MP4")]
    with monkeypatch.context() as was:
        for mod in (export_splits, ds_splits):
            was.setattr(mod, "site_date", lambda s, read=export_splits.site_date: None if "Wreck" in s else read(s))
        fake_export(tmp_path, [frame(v, i) for v, n in zip([*others, old], (14, 4, 2)) for i in range(n)])
        v1 = versions.freeze(tmp_path)["manifest"]
    assert {f["group"]: f["split"] for f in v1["frames"]}[old] == "test"
    before = tree(tmp_path / "datasets")
    late = "/videos/South_Wreck_2021-07-30_f9.MP4"
    now = [frame(late, i) for i in range(20)] + [frame(v, i) for v in others[:1 if by_time else 2] for i in range(4)]
    fake_export(tmp_path, now)
    v2 = versions.freeze(tmp_path)["manifest"]
    assert (v2["grouped_by"] == export_splits.BY_TIME) == by_time
    assert {f["split"] for f in v2["frames"] if f["source"] == late} == {"test"}
    assert {k: v for k, v in tree(tmp_path / "datasets").items() if k in before} == before
