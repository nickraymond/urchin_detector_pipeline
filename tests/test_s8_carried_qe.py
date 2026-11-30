"""TRACKER S8, carried from QE PRs 71 and 65: a box left under 8 px is ignored, not dropped; the preset's stable key;
"what training will see" built once per version. Synthetic data only."""

import os

import numpy as np
from PIL import Image

from app.datasets import view
from app.train import job, samples


def test_a_box_cut_under_8px_becomes_an_ignore_region_not_background():
    small = []
    kept = samples._clip([[3, -20, 10, 25, 30], [1, 50, 50, 30, 30], [2, 200, 200, 10, 10]], 100, 8, small)
    assert kept == [[1, 65.0, 65.0, 30, 30]]
    assert small == [[2.5, 25.0, 5.0, 30.0]]           # the cut box's 5 px on the canvas; the one off it is gone
    assert samples._clip([[3, -20, 10, 25, 30]], 100, 8) == []          # without `small`: as before


def test_make_greys_a_too_small_box_out_instead_of_teaching_nothing_there(tmp_path):
    a = np.full((80, 100, 3), 90, np.uint8)
    a[30:35, 40:45] = 250
    Image.fromarray(a).save(tmp_path / "f.png")
    s = {"image": str(tmp_path / "f.png"), "width": 100, "height": 80,
         "boxes": [[1, 40, 30, 5, 5], [1, 10, 10, 20, 20]], "ignore": []}
    got = samples.make(s, 128, 0, 0, 0, "none")
    assert got["boxes"] == [[1, 20.0, 20.0, 20.0, 20.0]] and got["ignore"] == [[42.5, 32.5, 5.0, 5.0]]


def test_a_recipe_records_the_preset_by_name_and_by_a_stable_key():
    assert set(samples.PRESET_KEYS) == set(samples.PRESETS)
    assert len(set(samples.PRESET_KEYS.values())) == len(samples.PRESET_KEYS)
    manifest = {"number": 1, "hash": "h", "classes": [{"id": 1, "name": "purple urchin"}]}
    t = job.build_recipe("yolox-nano-conv", {"augment": "standard + blur + haze"}, manifest, [1],
                         {"kind": "scratch"})[1]["train"]
    assert (t["augment"], t["augment_key"]) == ("standard + blur + haze", "standard_blur_haze")


def test_what_training_will_see_is_built_once_per_version_and_pick(tmp_path, monkeypatch):
    from app.datasets import versions
    folder = tmp_path / "p"
    vdir = versions.root(folder) / "v1"
    vdir.mkdir(parents=True)
    coco = vdir / "detector_coco.json"
    coco.write_text("{}")
    built = []
    monkeypatch.setattr(view, "training_view", lambda f, n, ids=None: built.append((n, ids)) or {"n": n})
    monkeypatch.setattr(view, "_CACHE", {})
    v = {"number": 1, "hash": "abc"}
    for _ in range(3):
        assert view.cached_view(folder, v) == {"n": 1}
    view.cached_view(folder, v, [1, 3])
    view.cached_view(folder, v, [3, 1])                       # the same pick in another order
    assert built == [(1, None), (1, [1, 3])]
    os.utime(coco, ns=(1, 1))                                 # the file changed by hand: read again
    view.cached_view(folder, v)
    view.cached_view(folder, {**v, "hash": "other"})
    assert len(built) == 4
