"""Several datasets as one training set (D203): a still in more than one is taken once, from the newest; Train on the
phone lists every dataset of the data folder and trains on one or on several combined."""

import json

import pytest

from app.datasets import benchmark, combine, loaders, versions
from app.web import mobile
from tests.dataset_fixtures import dive, fake_export
from tests.test_preview import make_project


def two_projects(tmp_path):
    client, a = make_project(tmp_path, 1)
    client.post("/projects", data={"name": "q"})
    b = a.parent / "q"
    shared = dive("reef", 1, 4)
    fake_export(a, shared + dive("cove", 2, 3))
    versions.freeze(a, "first", dataset_id="s-001")
    fake_export(b, shared + dive("bay", 3, 2))             # the same 4 stills (same pictures), and 2 more
    versions.freeze(b, "second", dataset_id="s-002")
    return client, a, b


def test_a_still_in_two_datasets_is_taken_once_from_the_newest(tmp_path):
    _, a, b = two_projects(tmp_path)
    r = combine.combine(b, [(a, 1), (b, 1)], "s-003")
    m = r["manifest"]
    assert r["new"] and r["number"] == 2 and r["repeats"] == 4
    assert len(m["frames"]) == 4 + 3 + 2 and len({f["image"] for f in m["frames"]}) == 9
    assert m["dataset_id"] == "s-003" and m["name"] == "s-001 + s-002"
    assert [c["dataset_id"] for c in m["combined_from"]] == ["s-001", "s-002"]
    newest = json.loads((versions.root(b) / "v1" / "manifest.json").read_text())
    shared = {f["image"]: f["split"] for f in newest["frames"]}
    assert all(f["split"] == shared[f["image"]] for f in m["frames"] if f["image"] in shared)   # the newest's split
    for split in ("train", "valid", "test"):                  # the trainer reads it like any version
        loaders.detector_samples(b, 2, split, [1])
        loaders.segmenter_samples(b, 2, split, [1])
    got = loaders.detector_samples(b, 2, "train", [1])["samples"]
    assert got and all(__import__("pathlib").Path(s["image"]).is_file() for s in got)
    assert all((versions.root(b) / "v2" / "seg_masks" / f["seg_mask"]).is_file() for f in m["frames"])
    again = combine.combine(b, [(a, 1), (b, 1)], "s-004")      # the same content: reused, nothing written
    assert not again["new"] and again["number"] == 2 and len(versions.list_versions(b)) == 2


def test_two_pictures_with_one_name_are_both_kept(tmp_path):
    _, a, b = two_projects(tmp_path)
    fake_export(a, dive("reef", 1, 1, urchins=3))           # same file name as one of b's, another picture
    img = next((a / "export" / "images").iterdir())
    img.write_bytes(img.read_bytes()[:-8] + b"\x00" * 8)
    versions.freeze(a, "third", dataset_id="s-003")
    m = combine.plan(b, [(a, 2), (b, 1)])["manifest"]
    names = [f["file"] for f in m["frames"]]
    assert len(names) == len(set(names)) == 7 and any(n.startswith("s-003-") for n in names)


def test_other_classes_or_one_dataset_are_refused(tmp_path):
    _, a, b = two_projects(tmp_path)
    with pytest.raises(versions.FreezeError, match="two or more"):
        combine.plan(b, [(b, 1)])
    p = versions.root(a) / "v1" / "manifest.json"
    m = json.loads(p.read_text())
    m["classes"] = m["classes"][:2]
    p.write_text(json.dumps(m))
    with pytest.raises(versions.FreezeError, match="other classes"):
        combine.plan(b, [(a, 1), (b, 1)])
    assert len(versions.list_versions(b)) == 1


def test_train_on_the_phone_lists_every_dataset_and_combines(tmp_path, monkeypatch):
    from app.annotate import phone_server
    from app.web import studio_pages
    from fastapi.testclient import TestClient
    client, a, b = two_projects(tmp_path)
    m = TestClient(phone_server.make_app(a.parents[1], lambda: None, lambda: client.app))
    tok = mobile.app_token(a.parents[1])
    html = m.get(f"/a/{tok}/p/p/studio/new").text
    # D225: the open project's own is ticked, as on the laptop, though q's is newer; q's is offered, not ticked
    assert 'value="p:1" checked' in html and 'value="q:1">' in html and "No dataset yet" not in html
    assert html.index('value="p:1"') < html.index("Other projects") < html.index('value="q:1"')
    assert "No dataset yet" not in client.get("/p/q/studio/new").text          # the laptop: q's own, as before
    seen = []
    monkeypatch.setattr(studio_pages.studio_train, "plans",
                        lambda folder, number, *a, **k: seen.append((folder.name, number)) or [])
    r = m.post(f"/a/{tok}/p/p/studio/new", data={"models": "yolox-nano-relu6-conv", "sets": ["p:1", "q:1"], "classes_shown": "1",
                                                  "classes": "1"}, follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == f"/a/{tok}/p/q/studio/models", r.headers["location"]
    assert seen == [("q", 2)] and versions.list_versions(b)[-1]["dataset_id"] == "s-003"
    r = m.post(f"/a/{tok}/p/p/studio/new", data={"models": "yolox-nano-relu6-conv", "sets": ["p:1"], "classes_shown": "1",
                                                  "classes": "1"}, follow_redirects=False)
    assert seen[-1] == ("p", 1) and r.headers["location"] == f"/a/{tok}/p/p/studio/models"
    r = m.post(f"/a/{tok}/p/p/studio/new", data={"models": "yolox-nano-relu6-conv", "classes_shown": "1", "classes": "1",
                                                  "sets": ["x:9"]}, follow_redirects=False)
    assert "Tick+a+dataset" in r.headers["location"]


def test_the_phones_start_line_is_of_the_datasets_own_project(tmp_path, monkeypatch):
    """QC on PR 365: another project's dataset was read with the open project's models."""
    from app.annotate import phone_server
    from app.web import studio_pages
    from fastapi.testclient import TestClient
    client, a, _ = two_projects(tmp_path)
    monkeypatch.setattr(studio_pages.studio_train, "starts",
                        lambda folder, sets, scores: {s["value"]: {"yolox-nano-relu6-conv": f"from-{folder.name}"} for s in sets})
    m = TestClient(phone_server.make_app(a.parents[1], lambda: None, lambda: client.app))
    html = m.get(f"/a/{mobile.app_token(a.parents[1])}/p/p/studio/new").text
    assert '"p:1": {"yolox-nano-relu6-conv": "from-p"}' in html and '"q:1": {"yolox-nano-relu6-conv": "from-q"}' in html
    assert '"1": {"yolox-nano-relu6-conv": "from-p"}' in client.get("/p/p/studio/new").text


def test_the_phone_ticks_the_laptops_dataset_also_without_an_id(tmp_path, monkeypatch):
    """D225: Train in an urchin project ticked the newest dataset of a ship project (Nick's data, 2026-12-30)."""
    import re

    from app.annotate import phone_server
    from app.web import studio_pages
    from fastapi.testclient import TestClient
    client, a, b = two_projects(tmp_path)
    fake_export(a, dive("cove", 2, 4))
    versions.freeze(a, "no id")                              # p's newest, made without an ID
    m = TestClient(phone_server.make_app(a.parents[1], lambda: None, lambda: client.app))
    page = f"/a/{mobile.app_token(a.parents[1])}/%s/studio/new"
    html = m.get(page % "p/p").text
    assert re.findall(r'name="sets" value="([^"]+)"( checked)?', html) == [("p:2", " checked"), ("p:1", ""), ("q:1", "")]
    laptop = client.get("/p/p/studio/new").text
    assert re.search(r'<select name="version".*?<option value="(\d+)"', laptop, re.S)[1] == "2"      # the same one
    assert "Dataset 002" in html
    seen = []
    monkeypatch.setattr(studio_pages.studio_train, "plans",
                        lambda folder, number, *a, **k: seen.append((folder.name, number)) or [])
    m.post(page % "p/p", data={"models": "yolox-nano-relu6-conv", "sets": ["p:2"], "classes_shown": "1", "classes": "1"})
    assert seen == [("p", 2)]
    client.post("/projects", data={"name": "empty"})          # nothing of its own: others are offered, none is ticked
    html = m.get(page % "p/empty").text
    assert re.findall(r'name="sets" value="([^"]+)"( checked)?', html) == [("q:1", ""), ("p:1", "")]


def test_one_dive_keeps_one_split_across_datasets(tmp_path):
    """QC PR 340: reef 2025-10-01 was valid in s-001 and train in s-002, so the dive landed in both splits. A site and
    dive date group now takes the split of the newest dataset that holds it."""
    from tests.dataset_fixtures import frame
    client, a = make_project(tmp_path, 1)
    client.post("/projects", data={"name": "q"})
    b = a.parent / "q"
    src = "/videos/reef-25-10-01-0900-xx-GOPR.MP4"
    fake_export(a, [frame(src, i) for i in range(4)] + dive("cove", 2, 3) + dive("kelp", 4, 3))   # 3+ dives: by site
    versions.freeze(a, "first", dataset_id="s-001")
    fake_export(b, [frame(src, i) for i in range(4, 8)] + dive("bay", 3, 2) + dive("arch", 5, 3))   # the same dive
    versions.freeze(b, "second", dataset_id="s-002")

    def force(folder, split):
        p = versions.root(folder) / "v1" / "manifest.json"
        m = json.loads(p.read_text())
        reef = next(f["group"] for f in m["frames"] if f["source"] == src)
        for f in m["frames"]:
            if f["group"] == reef:
                f["split"] = split
        p.write_text(json.dumps(m))
        return reef, m["grouped_by"]
    assert force(a, "valid") == force(b, "train") == ("reef 2025-10-01", "site and dive date")
    m = combine.combine(b, [(a, 1), (b, 1)], "s-003")["manifest"]
    reef = [f for f in m["frames"] if f["source"] == src]
    assert len(reef) == 8 and {f["split"] for f in reef} == {"train"}          # the newest's split, for the whole dive
    coco = json.loads((versions.root(b) / "v2" / "detector_coco.json").read_text())
    names = {f["file"] for f in reef}
    assert {i["split"] for i in coco["images"] if i["file_name"] in names} == {"train"}
    assert all(f["file"] + "\n" in (versions.root(b) / "v2" / "splits" / "train.txt").read_text() for f in reef)
    splits_of = {}
    for g in m["groups"]:
        splits_of.setdefault(g["group"], set()).add(g["split"])
    assert all(len(v) == 1 for v in splits_of.values())                       # no group in two splits


def test_a_dataset_split_by_time_brings_its_warning(tmp_path):
    """QC PR 340 follow-up: two_projects' datasets have 2 dives each, so they are split by time with a warning."""
    _, a, b = two_projects(tmp_path)
    m = combine.plan(b, [(a, 1), (b, 1)])["manifest"]
    assert m["grouped_by"] == "time in each video"
    assert m["split_warning"].startswith("s-001: Only 2 site and dive date group(s)") and "s-002: " in m["split_warning"]


def test_a_benchmark_video_is_test_in_a_combined_dataset_too(tmp_path):
    """QC PR 351: also when the datasets are older than benchmark.json and had it in Train."""
    _, a, b = two_projects(tmp_path)
    before = combine.plan(b, [(a, 1), (b, 1)])["manifest"]
    name = next(f["source"] for f in before["frames"] if f["split"] == "train").split("/")[-1]
    (a.parents[1] / benchmark.FILE).write_text(json.dumps({"test": [name]}))
    p = combine.plan(b, [(a, 1), (b, 1)])
    mine = {f["file"] for f in p["manifest"]["frames"] if f["source"].endswith(name)}
    assert mine and all(f["split"] == "test" for f in p["manifest"]["frames"] if f["file"] in mine)
    assert all(i["split"] == "test" for i in json.loads(p["coco"])["images"] if i["file_name"] in mine)
    (a.parents[1] / benchmark.FILE).write_text("{")
    with pytest.raises(versions.FreezeError, match="Fix it first"):
        combine.plan(b, [(a, 1), (b, 1)])


def test_the_newer_cut_of_a_video_holds_in_a_combined_dataset(tmp_path):
    """QC PR 356: one video cut at 70 / 90 in s-001 and at 50 / 90 in s-002 had Train and Validate stills side by side.
    The newer cut holds; a still in its gap, or one that would leave Test, is left out."""
    from tests.dataset_fixtures import frame
    client, a = make_project(tmp_path, 1)
    client.post("/projects", data={"name": "q"})
    b = a.parent / "q"
    src = "/videos/reef-25-10-01-0900-xx-GOPR.MP4"

    def cut(folder, numbers, parts, name):
        frames = [frame(src, i) for i in numbers]
        fake_export(folder, frames)
        files = {f["file"]: [p, f"reef [{p}]"] for f, i in zip(frames, numbers) if (p := parts(i))}
        fake_export(folder, [f for f in frames if f["file"] in files])
        table = folder / "export" / "frame_metrics.csv"           # the fixture counts stills; here the time is the name's
        rows = [x.split(",") for x in table.read_text().splitlines()]
        table.write_text("\n".join(",".join(r if i == 0 else [*r[:2], r[0].split("_")[-1][:-4], *r[3:]]) for i, r in enumerate(rows)) + "\n")
        versions.freeze(folder, name, dataset_id=name, placed={"grouped_by": "video", "files": files})
    cut(a, range(0, 40, 2), lambda i: "train" if i < 26 else "valid" if 28 <= i < 34 else "test" if i >= 36 else None, "s-001")
    cut(b, range(1, 40, 2), lambda i: "train" if i < 18 else "valid" if 22 <= i < 36 else "test" if i >= 38 else None, "s-002")
    p = combine.plan(b, [(a, 1), (b, 1)])
    at = {int(r["timestamp_ms"]): r["split"] for r in __import__("csv").DictReader(p["metrics"].decode().splitlines())}
    order = [at[t] for t in sorted(at)]
    assert order == sorted(order, key=["train", "valid", "test"].index)                  # one stretch each, never mixed
    step = min(y - x for x, y in zip(sorted(at), sorted(at)[1:]))
    last = {s: max(t for t, x in at.items() if x == s) for s in ("train", "valid")}
    first = {s: min(t for t, x in at.items() if x == s) for s in ("valid", "test")}
    assert first["valid"] - last["train"] >= 4 * step and p["left_out"] >= 3               # the gap is still there
    assert {i["file_name"]: i["split"] for i in json.loads(p["coco"])["images"]} == {f["file"]: f["split"] for f in p["manifest"]["frames"]}


def test_a_newer_datasets_part_for_a_dive_goes_before_an_older_split_by_time(tmp_path):
    """QC PR 360: a dive that is Test in the newer dataset also got Train stills from an older one split by time (D226).
    The combined dataset keeps that rule when it is combined again."""
    from app.export.splits import site_date
    from tests.dataset_fixtures import frame
    client, a = make_project(tmp_path, 1)
    for name in ("q", "r"):
        client.post("/projects", data={"name": name})
    b, c = a.parent / "q", a.parent / "r"
    reef, late, alone = (f"/videos/{s}-xx-GOPR.MP4" for s in ("reef-25-10-01-0900", "reef-25-10-01-1100", "wall-25-10-06-0900"))
    fake_export(a, [frame(v, i) for v in (reef, alone) for i in range(10)])               # 2 dives: by time
    versions.freeze(a, "first", dataset_id="s-001")
    mine = {reef: "test", late: "test", "/videos/bay-25-10-03-0900-xx-GOPR.MP4": "train"}
    frames = [frame(v, i) for v in mine for i in range(20, 26)]
    fake_export(b, frames)
    versions.freeze(b, "second", dataset_id="s-002", placed={
        "grouped_by": "video", "files": {f["file"]: [mine[f["source"]], site_date(f["source"])] for f in frames}})
    before = [(p, p.read_bytes()) for x in (a, b) for p in sorted((versions.root(x) / "v1").rglob("*")) if p.is_file()]

    def parts(m, source):
        return [f["split"] for f in m["frames"] if f["source"] == source]
    m = combine.combine(b, [(a, 1), (b, 1)], "s-003")["manifest"]
    assert parts(m, reef) == ["test"] * 16 and set(parts(m, late)) == {"test"}
    assert sorted(set(parts(m, alone))) == ["test", "train", "valid"]                     # nobody else holds it: by time
    assert {f["group"] for f in m["frames"] if f["source"] == reef} == {"reef 2025-10-01"}
    assert m["split_warning"].startswith("s-001: Only 2")
    assert before == [(p, p.read_bytes()) for p, _ in before]                             # the datasets it reads stay as they were
    # an older dataset with another video of that dive, and one split by time in between
    fake_export(c, [frame("/videos/reef-25-10-01-1500-xx-GOPR.MP4", i) for i in range(10)])
    versions.freeze(c, "third", dataset_id="s-000")
    again = combine.plan(b, [(c, 1), (b, 2)])["manifest"]
    assert {f["split"] for f in again["frames"] if site_date(f["source"]) == "reef 2025-10-01"} == {"test"}


@pytest.mark.parametrize("old,late,other", [
    ("reef-25-10-01-0900-xx-a.MP4", "reef-25-10-01-1100-xx-b.MP4", "reef-25-10-01-1500-xx-c.MP4"),       # names as before
    ("South Wreck 21-7-30 f9.MP4", "South_Wreck_2021-07-30_f2.MP4", "South-Wreck-21-07-30-f3.MP4"),      # one date, three ways
    ("GX010042.MP4", "GX020042.MP4", "GX030042.MP4")])                                                    # GoPro chapters
@pytest.mark.parametrize("how", ["time", "page"])
def test_another_video_of_a_newer_datasets_dive_follows_it(tmp_path, how, old, late, other):
    """QC PR 362: the Dataset page names its groups by video, so the dive's other videos were not found in it."""
    from tests.dataset_fixtures import frame
    client, a = make_project(tmp_path, 1)
    client.post("/projects", data={"name": "q"})
    b = a.parent / "q"

    def page(folder, name, parts):
        frames = [frame(f"/videos/{v}", i) for v in parts for i in range(6)]
        fake_export(folder, frames)
        versions.freeze(folder, name, dataset_id=name, placed={"grouped_by": "video", "files": {
            f["file"]: [parts[f["source"].split("/")[-1]], f["source"].split("/")[-1][:-4]] for f in frames}})
    if how == "time":
        fake_export(a, [frame(f"/videos/{old}", i) for i in range(10)])
        versions.freeze(a, "s-001", dataset_id="s-001")
    else:
        page(a, "s-001", {old: "train", "wall-25-10-06-0900-xx-a.MP4": "valid"})
    page(b, "s-002", {late: "test", other: "test", "bay-25-10-03-0900-xx-a.MP4": "train"})
    m = combine.plan(b, [(a, 1), (b, 1)])["manifest"]
    assert {f["split"] for f in m["frames"] if f["source"].split("/")[-1] in (old, late, other)} == {"test"}
    assert len({(g["group"]) for g in m["groups"]}) == len(m["groups"])                      # no group in two parts
