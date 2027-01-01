"""D229: a run never starts by itself from a model that has seen what its dataset scores with. Synthetic datasets, no torch."""

import json
from pathlib import Path

from app.datasets import versions
from app.studio import train as studio_train
from app.train import clean, models
from tests.dataset_fixtures import dive, fake_export, frame
from tests.test_studio_train import page  # noqa: F401 - the fixture


def dataset(folder, **parts) -> int:
    """A dataset with these whole dives per part: train=[(site, day, stills)], ..."""
    placed, frames = {}, []
    for part, dives in parts.items():
        for site, day, n in dives:
            new = dive(site, day, n)
            frames += new
            placed.update({f["file"]: [part, f"{site} 2025-10-{day:02d}"] for f in new})
    fake_export(folder, frames)
    return versions.freeze(folder, placed={"grouped_by": "site and dive date", "files": placed})["number"]


def model(folder, number, start=None, **train) -> str:
    m = next(v for v in versions.list_versions(folder) if v["number"] == number)
    return models.create(folder, "fake", {"arch": {}, "train": {
        "data": "project", "dataset": {"version": number, "hash": m["hash"]}, "start": start or {"kind": "scratch"}, **train}}).name


def project(tmp_path, name="p"):
    folder = tmp_path / "projects" / name
    folder.mkdir(parents=True)
    return folder


def test_a_model_is_no_start_when_it_saw_a_scored_dive(tmp_path):
    f = project(tmp_path)
    old = model(f, dataset(f, train=[("reef", 1, 6), ("cove", 2, 4)], valid=[("wall", 3, 2)], test=[("cape", 4, 2)]))
    same = dataset(f, train=[("reef", 1, 7), ("cove", 2, 4)], valid=[("wall", 3, 2)], test=[("cape", 4, 2)])
    assert clean.clean(f, same, old)                                   # every dive kept its part
    tested = dataset(f, train=[("cove", 2, 4)], valid=[("wall", 3, 2)], test=[("reef", 1, 6)])
    validated = dataset(f, train=[("cove", 2, 4)], valid=[("reef", 1, 6)], test=[("cape", 4, 2)])
    picked = dataset(f, train=[("reef", 1, 6)], valid=[("cove", 9, 2)], test=[("wall", 3, 2)])     # wall picked its checkpoint
    assert not any(clean.clean(f, n, old) for n in (tested, validated, picked))
    was_test = dataset(f, train=[("reef", 1, 6)], valid=[("cape", 4, 2)], test=[("sand", 5, 2)])
    assert clean.clean(f, was_test, old)                               # it never learned from its own Test dive


def test_other_stills_of_the_dive_count_and_a_dive_also_trained_on_goes_by_pictures(tmp_path):
    f = project(tmp_path)
    old = model(f, dataset(f, train=[("reef", 1, 3), ("cove", 2, 4)], valid=[("wall", 3, 2)], test=[("cape", 4, 2)]))
    late = [x for x in dive("reef", 1, 9)][3:]                          # none of these pictures was in the old set
    def split(parts):
        frames = [x for v in parts.values() for x in v]
        fake_export(f, frames)
        return versions.freeze(f, placed={"grouped_by": "x", "files": {x["file"]: [p, p] for p, v in parts.items() for x in v}})["number"]
    assert not clean.clean(f, split({"train": dive("cove", 2, 4), "valid": dive("wall", 3, 2), "test": late}), old)
    # each video split by time: the dive is in every part, so only a picture the model learned from counts
    assert clean.clean(f, split({"train": dive("reef", 1, 3), "valid": late[:2], "test": late[2:]}), old)
    assert not clean.clean(f, split({"train": late, "valid": dive("wall", 3, 2), "test": dive("reef", 1, 1)}), old)


def test_a_dive_split_by_whole_videos_is_compared_by_video(tmp_path):
    """QC on PR 365: the new set trains on one video of a dive and tests on another the model had learned from, in other stills."""
    f = project(tmp_path)
    video = lambda name, at: [frame(f"/{at}/reef-25-10-01-0900-xx-{name}.MP4", i) for i in range(6)]
    one, two = video("ONE", "videos"), video("TWO", "videos")

    def split(**parts):
        frames = [x for v in parts.values() for x in v]
        fake_export(f, frames)
        return versions.freeze(f, placed={"grouped_by": "x", "files": {
            x["file"]: [p, f"{p} {Path(x['source']).stem}"] for p, v in parts.items() for x in v}})["number"]
    rest = dict(valid=dive("wall", 3, 2))
    saw_two, saw_one = (model(f, split(train=v[:3] + dive("cove", 2, 4), test=dive("cape", 4, 2), **rest)) for v in (two, one))
    new = split(train=one, test=two[3:], **rest)
    assert not clean.clean(f, new, saw_two)
    assert clean.clean(f, new, saw_one)                                # that video still only trains
    moved = split(train=one, test=video("TWO", "ssd/copy")[3:], **rest)
    assert not clean.clean(f, moved, saw_two)                          # the same video, read from another folder


def test_what_the_models_it_started_from_saw_counts_too(tmp_path):
    f, g = project(tmp_path), project(tmp_path, "other")
    seen = dataset(g, train=[("reef", 1, 6)], valid=[("wall", 3, 2)], test=[("cape", 4, 2)])
    first = model(g, seen)
    mine = dataset(f, train=[("cove", 2, 4)], valid=[("sand", 5, 2)], test=[("dune", 6, 2)])
    second = model(f, mine, {"kind": "pretrained", "project": "other", "model": first})
    third = model(f, mine, {"kind": "pretrained", "model": second})
    fresh = model(f, mine)
    new = dataset(f, train=[("cove", 2, 4)], valid=[("sand", 5, 2)], test=[("reef", 1, 6)])
    assert [clean.clean(f, new, m) for m in (f"other/{first}", second, third, fresh)] == [False, False, False, True]
    # Urchinbot pre-training learned from outside data, not from the stills of the version that held it
    assert clean.clean(f, new, f"other/{model(g, seen, data='outside')}")


def test_a_model_that_cant_be_checked_is_no_start(tmp_path):
    f = project(tmp_path)
    n = dataset(f, train=[("reef", 1, 6)], valid=[("wall", 3, 2)], test=[("cape", 4, 2)])
    good = model(f, n)
    lost = model(f, n, {"kind": "pretrained", "model": "m99-fake"})
    changed = model(f, n, dataset={"version": n, "hash": "0"})
    gone = model(f, n, dataset={"version": 9, "hash": "0"})
    loop = model(f, n, {"kind": "pretrained", "model": "m5-fake"})
    assert loop == "m5-fake"
    assert [clean.clean(f, n, m) for m in (good, lost, changed, gone, loop, "m77-fake")] == [True] + [False] * 5


def test_train_new_and_restart_pass_over_the_model_and_the_page_says_so(page, monkeypatch):  # noqa: F811
    """The whole way: the best own model saw the new Test dive, so the run starts from scratch here, on the page too."""
    _, folder = page
    monkeypatch.setitem(studio_train.train_job.MODEL_TYPES, "yoloxproto-nano-conv", {
        **studio_train.train_job.MODEL_TYPES["yoloxproto-nano-conv"], "start_families": ("fakeproto",)})
    parts = dict(valid=[("wall", 3, 2)], test=[("cape", 4, 2)])
    first = dataset(folder, train=[("reef", 1, 6), ("cove", 2, 4)], **parts)
    ((key, recipe),) = studio_train.plans(folder, first, ["yoloxproto-nano-conv"])
    mid = models.create(folder, key, recipe).name
    (models.root(folder) / mid / "train.jsonl").write_text("".join(json.dumps({"epoch": i}) + "\n" for i in range(2)))
    more = dataset(folder, train=[("reef", 1, 7), ("cove", 2, 4)], **parts)
    new = dataset(folder, train=[("cove", 2, 4)], valid=[("wall", 3, 2)], test=[("reef", 1, 6)])
    start = lambda n: studio_train.plans(folder, n, ["yoloxproto-nano-conv"], scores={mid: .9})[0][1]["train"]["start"]
    assert start(more) == {"kind": "pretrained", "model": mid, "licences": [], "sources": []}
    assert start(new)["kind"] == "scratch"
    said = studio_train.starts(folder, [{"value": str(n), "number": n, "outside": False} for n in (more, new)], {mid: .9})
    assert said[str(more)]["yoloxproto-nano-conv"] == "s-001" and said[str(new)]["yoloxproto-nano-conv"] == "scratch"
    stopped = {"train": {**recipe["train"], "dataset": {"version": new, "hash": ""}}}
    assert studio_train.again(folder, stopped, scores={mid: .9})[0][1]["train"]["start"]["kind"] == "scratch"


def test_the_start_lines_do_not_read_again_for_each_type_and_size(page, monkeypatch):  # noqa: F811
    """D235: the Train page took 7 s, reading the same files again for each type and size."""
    _, folder = page
    parts = dict(valid=[("wall", 3, 2)], test=[("cape", 4, 2)])
    numbers = [dataset(folder, train=[("reef", 1, n), ("cove", 2, 4)], **parts) for n in (5, 6)]
    calls = []
    for owner, name in ((studio_train.train_pages, "start_records"), (studio_train.train_pages, "plan"),
                        (studio_train.versions, "list_versions")):
        real = getattr(owner, name)
        monkeypatch.setattr(owner, name, lambda *a, _real=real, _name=name: calls.append(_name) or _real(*a))
    said = studio_train.starts(folder, [{"value": str(n), "number": n, "outside": False} for n in numbers])
    assert said["1"]["yolox-nano-relu6-conv"] == said["2"]["yoloxproto-nano-conv"] == "scratch"
    assert [calls.count(n) for n in ("start_records", "list_versions", "plan")] == [1 + 2, 1, 2]     # plan looks at the models too
