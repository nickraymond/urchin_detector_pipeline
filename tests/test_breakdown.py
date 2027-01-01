"""D256: what a dataset version holds per split, and that a training run keeps it with the model."""

import json

from app.datasets import breakdown, versions
from app.train import models, worker
from tests.dataset_fixtures import dive, fake_export


def frozen(folder):
    folder.mkdir(parents=True)
    wall = dive("wall", 3, 4)
    wall[3]["split_ok"] = "no"                             # left out of the detector's stills
    fake_export(folder, dive("reef", 1, 8, stars=1) + dive("cove", 2, 4) + wall)
    return versions.freeze(folder)


def test_it_counts_videos_dives_stills_and_masks_per_split(tmp_path):
    folder = tmp_path / "projects" / "p"
    frozen(folder)
    m = versions.list_versions(folder)[0]
    b = breakdown.of(folder, 1)
    assert {s: v["stills"] for s, v in b["splits"].items()} == m["counts"]["detector_frames"]
    assert sum(v["left_out"] for v in b["splits"].values()) == 1
    assert sum(v["videos"] for v in b["splits"].values()) == 3 == sum(v["dives"] for v in b["splits"].values())
    by = {c["name"]: c for c in b["classes"]}
    assert set(by) == {"purple urchin", "sea star"}
    for c in m["counts"]["classes"]:
        for s in b["splits"]:
            got = by[c["name"]][s]
            assert (got["objects"], got["stills"]) == (c["objects"][s], c["frames"][s]) and got["masks"] == got["objects"]


def test_a_box_without_an_outline_is_an_object_without_a_mask(tmp_path):
    folder = tmp_path / "projects" / "p"
    frozen(folder)
    f = versions.root(folder) / "v1" / "detector_coco.json"
    coco = json.loads(f.read_text())
    before = breakdown.of(folder, 1)
    coco["annotations"][0]["segmentation"] = []
    f.write_text(json.dumps(coco))
    total = lambda b, k: sum(c[s][k] for c in b["classes"] for s in b["splits"])
    after = breakdown.of(folder, 1)
    assert total(after, "masks") == total(before, "masks") - 1 and total(after, "objects") == total(before, "objects")


def test_a_run_keeps_it_and_a_dataset_that_cannot_be_read_never_stops_the_run(tmp_path, monkeypatch):
    folder = tmp_path / "projects" / "p"
    frozen(folder)
    mdir = models.root(folder) / "m1-x"
    recipe = {"train": {"dataset": {"version": 1}}}
    worker.note_breakdown(mdir, recipe)
    kept = recipe["train"]["dataset"]["breakdown"]
    assert kept == breakdown.of(folder, 1)
    kept["name"] = "first start"
    worker.note_breakdown(mdir, recipe)                    # a resume keeps the first record
    assert recipe["train"]["dataset"]["breakdown"]["name"] == "first start"
    said = []
    monkeypatch.setattr(worker.jw, "emit", lambda event, **kw: said.append((event, kw["message"])))
    gone = {"train": {"dataset": {"version": 9}}}
    worker.note_breakdown(mdir, gone)
    assert "breakdown" not in gone["train"]["dataset"] and said[0][0] == "note" and "not recorded" in said[0][1]
