"""S8 bite 5 (first part): the Train page with a fake model type and the fake trainer (no
torch): the form, Run as a job, the recipe that is written, the curves' data, the model list."""

import json

import pytest

from app.train import job as train_job
from app.train import models
from tests.test_clips import wait_for
from tests.test_dataset_loaders import frozen
from tests.test_preview import make_project

FAKE_TYPE = {"name": "Fake-Tiny", "kind": "detector", "trainer": "fake", "family": "fake",
             "size": "tiny", "variant": "", "inputs": [64, 96], "presets": ["none", "blur + haze"],
             "defaults": {"epochs": 3, "input": 64, "augment": "blur + haze", "seed": 7},
             "why": {"type": "a stand-in for tests.", "input": "small and fast.",
                     "epochs": "three is enough here.", "augment": "turbid water."},
             "licence": "none (test)"}


@pytest.fixture
def page(tmp_path, monkeypatch):
    monkeypatch.setitem(train_job.TRAINERS, "fake", "tests.fake_trainer:FakeTrainer")
    monkeypatch.setattr(train_job, "MODEL_TYPES", {"fake-tiny": FAKE_TYPE})
    client, folder = make_project(tmp_path, 1)
    return client, folder


def run(client, **data):
    form = {"version": 1, "model_type": "fake-tiny", "classes": ["1"], "epochs": "3",
            "input": "64", "augment": "blur + haze", "seed": "7", **data}
    return client.post("/p/p/train/run", data=form, follow_redirects=False).headers["location"]


def test_page_needs_a_version_and_a_model_type(tmp_path, monkeypatch):
    client, folder = make_project(tmp_path, 1)
    assert "No dataset version yet" in client.get("/p/p/train").text
    assert 'href="/p/p/train"' in client.get("/p/p/advanced").text
    frozen(folder)
    monkeypatch.setattr(train_job, "MODEL_TYPES", {})
    assert "No model type can be trained yet" in client.get("/p/p/train").text


def test_run_writes_the_recipe_trains_as_a_job_and_lists_the_model(page):
    client, folder = page
    frozen(folder)
    html = client.get("/p/p/train").text
    assert "Fake-Tiny (detector)" in html and "three is enough here." in html
    assert 'name="classes" value="1" checked' in html and 'name="classes" value="3" checked' in html
    assert "YOLOX-Nano COCO weights (Megvii)" in html and "No model yet." in html
    where = run(client)
    assert where == "/p/p/train?model=m1-fake-tiny-64-c1"
    mdir = folder / "models" / "m1-fake-tiny-64-c1"
    assert wait_for(lambda: len(models.read_metrics(mdir)) == 3, 60)
    rec = json.loads((mdir / "recipe.json").read_text())
    manifest = json.loads((folder / "datasets" / "v1" / "manifest.json").read_text())
    assert rec["arch"] == {"kind": "detector", "family": "fake", "size": "tiny", "variant": "",
                           "input": [64, 64], "classes": ["purple urchin"],
                           "licence": "none (test)"}
    t = rec["train"]
    held = t["dataset"].pop("breakdown")                      # D256: written at the first start
    assert held["splits"]["train"]["stills"] == manifest["counts"]["detector_frames"]["train"]
    assert t["dataset"] == {"version": 1, "hash": manifest["hash"], "outside": []}
    assert (t["class_ids"], t["epochs"], t["augment"], t["seed"], t["tile"]) == \
        ([1], 3, "blur + haze", 7, 64)
    assert t["start"] == {"kind": "scratch", "licences": []} and t["recorded"][0]["code"]["commit"]
    got = client.get("/p/p/train/metrics/m1-fake-tiny-64-c1").json()
    assert got["epochs"] == 3 and [r["epoch"] for r in got["rows"]] == [0, 1, 2]
    assert all("loss" in r for r in got["rows"])
    assert wait_for(lambda: "<td>done</td>" in client.get("/p/p/train").text, 30)
    html = client.get("/p/p/train").text
    assert "Model m1-fake-tiny-64-c1" in html and "<td>3 / 3</td>" in html and "train.js" in html
    assert "Training" in client.get("/jobs").text
    assert client.get("/p/p/train/metrics/m9-nope").status_code == 404
    assert client.get("/p/p/train/metrics/..%2Fx").status_code == 404
    # a second model gets the next number; the list shows both, newest first
    assert run(client, input="96", classes=["1", "3"]) == "/p/p/train?model=m2-fake-tiny-96-c2"
    assert wait_for(lambda: len(models.read_metrics(folder / "models" / "m2-fake-tiny-96-c2")) == 3, 60)
    html = client.get("/p/p/train").text
    assert html.index("m2-fake-tiny-96-c2") < html.index('train?model=m1-fake-tiny-64-c1')


def test_a_run_that_stops_getting_better_ends_early_and_says_so(page, monkeypatch):
    """D255: 3 of 20 epochs, with a patience of 2; the job's row is full, and the model names what was asked for (QC, PR 388)."""
    client, folder = page
    monkeypatch.setitem(train_job.TRAINERS, "fake", "tests.fake_trainer:StuckTrainer")
    monkeypatch.setitem(FAKE_TYPE["defaults"], "patience", 2)
    frozen(folder)
    run(client, epochs="20")
    assert wait_for(lambda: "<td>done</td>" in client.get("/p/p/train").text, 60)
    train = models.read_recipe(folder / "models" / "m1-fake-tiny-64-c1")["train"]
    assert train["epochs"] == 3 and train["stopped_early"] == {"asked": 20, "patience": 2}
    html, jobs = client.get("/p/p/train").text, client.get("/jobs").text
    assert "<td>3 / 3 · ended early</td>" in html and "3 epochs (ended early, of 20)" in html
    assert "3 / 20" not in jobs and "stopped after 3 of 20 epochs" in jobs


def test_run_is_refused_with_a_reason_and_makes_no_model(page):
    client, folder = page
    frozen(folder)
    for data, msg in (({"classes": ["9"]}, "not+object+classes"),
                      ({"model_type": "nope"}, "Pick+a+model+type"),
                      ({"epochs": "0"}, "between+1+and+1000"),
                      ({"input": "128"}, "Input+size+must+be+one+of"),
                      ({"augment": "magic"}, "Unknown+augmentation"),
                      ({"version": 9}, "cannot+be+read"),
                      ({"start_kind": "published", "start_published": "nope"}, "No+published+weights+named"),
                      ({"start_kind": "published", "start_published": "yolox-nano-coco"}, "can+only+start+from+scratch"),
                      ({"start_kind": "pretrained", "start_model": "m1-x"}, "No+model"),
                      ({"start": "25:99"}, "error=")):
        where = run(client, **data)
        assert msg in where, (data, where)
    # sea stars only: the version has none that training would see
    assert "gives+training+no+object" in run(client, classes=["3"])
    assert not (folder / "models").exists()


def test_estimate_times_a_few_steps_as_a_job_and_makes_no_model(page):
    """Bite 5 part 2 (spec stage 8, the D35 pattern): Estimate runs the form's settings for a
    few steps, shows what the whole run would take, and leaves no model behind."""
    client, folder = page
    frozen(folder)
    html = client.get("/p/p/train").text
    assert 'formaction="/p/p/train/estimate"' in html and 'id="estimate"' not in html
    form = {"version": 1, "model_type": "fake-tiny", "classes": ["1"], "epochs": "40",
            "input": "96", "augment": "none", "seed": "3"}
    r = client.post("/p/p/train/estimate", data=form, follow_redirects=False)
    assert r.headers["location"] == "/p/p/train?version=1"
    assert wait_for(lambda: train_job.read_estimate(folder) is not None, 60)
    est = train_job.read_estimate(folder)
    # the fake trainer: 3 steps per epoch at 0.25 s + 0.5 s validation = 1.25 s per epoch
    assert (est["steps_per_epoch"], est["seconds_per_step"], est["validation_seconds"]) == (3, 0.25, 0.5)
    assert est["seconds_per_epoch"] == 1.25 and est["total_seconds"] == 50 and est["epochs"] == 40
    assert est["steps_timed"] == train_job.ESTIMATE_STEPS and est["recipe"]["train"]["tile"] == 96
    assert est["validation_passes"] == 40                       # this type's recipe validates every epoch
    assert models.list_ids(folder) == []                       # no model, no number used
    edir = folder / "models" / ".estimate"
    assert not (edir / "train.jsonl").exists() and not list(edir.glob("checkpoints/*"))
    assert wait_for(lambda: "estimate: 1.25 s per epoch" in client.get("/p/p/train").text, 60)
    html = client.get("/p/p/train").text
    assert "Estimate: about <b>1 min</b> for 40 epochs" in html and "(1.25 s per epoch)" in html and "Training (estimate)" in html
    # the form now holds what was estimated, so Run runs the same settings
    assert 'name="epochs" type="number" min="1" max="1000" value="40"' in html
    assert "<option selected>96</option>" in html and "<option selected>none</option>" in html
    # a refused estimate says why and keeps nothing new
    r = client.post("/p/p/train/estimate", data={**form, "input": "128"}, follow_redirects=False)
    assert "Input+size+must+be+one+of" in r.headers["location"]
    # Run after Estimate makes model 1 as usual
    assert run(client, epochs="2") == "/p/p/train?model=m1-fake-tiny-64-c1"


def test_validation_frames_are_served_and_listed_with_their_epoch(page):
    from PIL import Image
    client, folder = page
    frozen(folder)
    where = run(client)
    mdir = folder / "models" / "m1-fake-tiny-64-c1"
    assert wait_for(lambda: len(models.read_metrics(mdir)) == 3, 60)
    got = client.get("/p/p/train/metrics/m1-fake-tiny-64-c1").json()
    assert got["val_frames"] == [] and got["val_epoch"] is None      # this trainer draws none
    (mdir / "val_frames").mkdir()
    for i in (0, 1):
        Image.new("RGB", (8, 8), (i, 0, 0)).save(mdir / "val_frames" / f"val_{i}.png")
    (mdir / "val_frames" / "epoch.txt").write_text("3\n")
    got = client.get("/p/p/train/metrics/m1-fake-tiny-64-c1").json()
    assert got["val_frames"] == [0, 1] and got["val_epoch"] == 3
    r = client.get("/p/p/train/val/m1-fake-tiny-64-c1/1")
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    assert r.headers["cache-control"] == "no-store" and r.content[:4] == b"\x89PNG"
    assert client.get("/p/p/train/val/m1-fake-tiny-64-c1/7").status_code == 404
    assert client.get("/p/p/train/val/..%2F..%2Fx/0").status_code == 404
    html = client.get(where).text
    assert 'data-val="/p/p/train/val/m1-fake-tiny-64-c1/"' in html and "val-frames" in html
    assert "swatch white\"></span> labels" in html and "swatch yellow\"></span> model finds" in html   # Nick, 2026-12-08: just the key


def test_the_form_carries_every_model_types_defaults_and_whys(page, monkeypatch):
    """The size, epochs, preset and "why" of the form follow the model type picked (train.js
    reads them from the page); the server uses the picked type's defaults for empty fields."""
    client, folder = page
    other = {**FAKE_TYPE, "name": "Fake-Big", "size": "big", "inputs": [128],
             "defaults": {"epochs": 9, "input": 128, "augment": "none", "seed": 1},
             "why": {**FAKE_TYPE["why"], "epochs": "nine for the big one."}}
    monkeypatch.setattr(train_job, "MODEL_TYPES", {"fake-tiny": FAKE_TYPE, "fake-big": other})
    frozen(folder)
    html = client.get("/p/p/train").text
    data = json.loads(html.split('<script type="application/json" id="model-types">')[1].split("</script>")[0])
    assert data["fake-big"]["defaults"]["epochs"] == 9 and data["fake-big"]["inputs"] == [128]
    assert 'data-why="epochs">three is enough here.' in html and 'id="model-type"' in html
    where = client.post("/p/p/train/run", data={"version": 1, "model_type": "fake-big",
                                                "classes": ["1"]}, follow_redirects=False).headers["location"]
    assert where == "/p/p/train?model=m1-fake-big-128-c1"
    assert models.read_recipe(folder / "models" / "m1-fake-big-128-c1")["train"]["epochs"] == 9


def test_pretraining_on_outside_data_then_a_run_that_starts_from_it(page, monkeypatch, tmp_path):
    """TRACKER S8 bite 3 (its open half): "Train on: the version's outside data" makes a
    one-class model; when it has finished it is offered as a start; a start of another model
    type is refused."""
    from app.datasets import versions
    from tests.dataset_fixtures import dive, fake_export
    from tests.test_outside_data import make_outside
    client, folder = page
    able = {**FAKE_TYPE, "outside": True, "starts": ("scratch", "pretrained")}
    big = {**able, "name": "Fake-Big", "size": "big"}
    monkeypatch.setattr(train_job, "MODEL_TYPES", {"fake-tiny": able, "fake-big": big})
    root = make_outside(tmp_path / "outside")
    fake_export(folder, dive("reef", 1, 6) + dive("cove", 2, 2) + dive("wall", 3, 1))
    versions.freeze(folder)
    html = client.get("/p/p/train").text
    assert 'name="data" value="outside" disabled' in html and "holds no outside data" in html
    assert "holds+no+outside+data" in run(client, data="outside")
    versions.freeze(folder, outside_keys=["urchinbot"], outside_dir=root)
    # the folder is not set in the settings: refused with what to do, no model made
    assert "outside_data_dir+is+not+set" in run(client, version=2, data="outside")
    cfg = next(tmp_path.glob("*.toml"))
    cfg.write_text(cfg.read_text() + f'\noutside_data_dir = "{root}"\n')
    html = client.get("/p/p/train?version=2").text
    assert 'name="data" value="outside">' in html and "Urchinbot" in html and "CC-BY-4.0" in html
    assert run(client, version=2, data="outside", classes=[]) == "/p/p/train?model=m1-fake-tiny-64-c1"
    mdir = folder / "models" / "m1-fake-tiny-64-c1"
    rec = models.read_recipe(mdir)
    assert rec["arch"]["classes"] == ["urchin"] and rec["train"]["data"] == "outside"
    assert wait_for(lambda: len(models.read_metrics(mdir)) == 3, 60)
    assert wait_for(lambda: client.get("/p/p/train").text.count("<td>done</td>") == 1, 60)
    used = models.read_recipe(mdir)["train"]["recorded"][0]["outside_used"]
    urchinbot = {"key": "urchinbot", "licence": "CC-BY-4.0",       # QE PR 90: with its attribution text
                 "attribution": "Urchinbot Dataset - Sea Urchin Object Detection and Classification, Zenodo, "
                                "https://doi.org/10.5281/zenodo.16060266, CC BY 4.0"}
    assert used == [urchinbot]
    html = client.get("/p/p/train?version=2&model=m1-fake-tiny-64-c1").text
    assert "<option>m1-fake-tiny-64-c1</option>" in html and "pre-training on outside data" in html
    # a run on the project's frames starts from it; its record carries the source's licence
    where = run(client, version=2, start_kind="pretrained", start_model="m1-fake-tiny-64-c1")
    assert where == "/p/p/train?model=m2-fake-tiny-64-c1"
    start = models.read_recipe(folder / "models" / "m2-fake-tiny-64-c1")["train"]["start"]
    assert start["kind"] == "pretrained" and start["licences"] == ["CC-BY-4.0"]
    assert start["sources"] == [urchinbot]                                         # once, not per start
    assert wait_for(lambda: client.get("/p/p/train").text.count("<td>done</td>") == 2, 60)
    assert "different+model+type+or+size" in run(
        client, version=2, model_type="fake-big", start_kind="pretrained", start_model="m1-fake-tiny-64-c1")


def test_a_run_without_any_fully_checked_training_frame_warns_and_one_without_validation_is_refused(page):
    """D66 with the lead's calls on QE's FAIL of PR 93. Urchins fully checked everywhere, sea
    stars nowhere: a run of both is allowed, with a warning on the Train page before Run, on the
    Datasets page and on the model. No fully checked validation frame: refused."""
    from app.datasets import versions
    from tests.dataset_fixtures import dive, fake_export
    client, folder = page
    fake_export(folder, dive("reef", 1, 6, checked=[1], stars=1) + dive("cove", 2, 2) + dive("wall", 3, 1))
    assert versions.freeze(folder)["new"]
    html = client.get("/p/p/train").text
    assert 'id="frame-counts" class="problem"' in html and "<b>0</b> training frames in full" in html and "With the classes ticked:" in html
    assert 'No frame teaches "no object" with these classes' in html
    ds = client.get("/p/p/datasets").text
    assert "No training frame has every class picked above fully checked" in ds and "may fire everywhere" in ds
    assert "No training frame has every class" not in client.get("/p/p/datasets?classes=1").text
    assert run(client, classes=["1", "3"]) == "/p/p/train?model=m1-fake-tiny-64-c2"       # allowed
    assert wait_for(lambda: client.get("/p/p/train").text.count("<td>done</td>") == 1, 60)
    shown = client.get("/p/p/train?model=m1-fake-tiny-64-c2").text
    assert 'class="problem no-background"' in shown and "none of the 6 training frames" in shown
    assert run(client, classes=["1"]) == "/p/p/train?model=m2-fake-tiny-64-c1"
    assert wait_for(lambda: client.get("/p/p/train").text.count("<td>done</td>") == 2, 60)
    assert 'class="problem no-background"' not in client.get("/p/p/train?model=m2-fake-tiny-64-c1").text
    # no fully checked validation frame: refused, and both pages say so before Run
    fake_export(folder, dive("reef", 1, 6, stars=1) + dive("cove", 2, 2, checked=[1]) + dive("wall", 3, 1))
    assert versions.freeze(folder)["number"] == 2
    where = run(client, version=2, classes=["1", "3"])
    assert "No+validation+frame+has+every+picked+class" in where
    assert "A run needs at least one validation frame" in client.get("/p/p/train?version=2").text
    assert "No validation frame has every class picked above fully checked" in client.get("/p/p/datasets").text
    assert models.list_ids(folder) == ["m1-fake-tiny-64-c2", "m2-fake-tiny-64-c1"]


def test_estimate_counts_one_validation_pass_per_val_every_epochs(page):
    """Lead call (D90): with val_every = 8, 40 epochs validate 5 times (8, 16, 24, 32, 40), so validation's
    time is spread as 5 passes over the run, not one per epoch."""
    client, folder = page
    frozen(folder)
    form = {"version": 1, "model_type": "fake-tiny", "classes": ["1"], "epochs": "40",
            "input": "96", "augment": "none", "seed": "3", "val_every": "8"}
    assert client.post("/p/p/train/estimate", data=form, follow_redirects=False).headers["location"] \
        == "/p/p/train?version=1"
    assert wait_for(lambda: train_job.read_estimate(folder) is not None, 60)
    est = train_job.read_estimate(folder)
    assert est["validation_passes"] == 5 and est["recipe"]["train"]["val_every"] == 8
    assert est["seconds_per_epoch"] == pytest.approx(0.75 + 0.5 * 5 / 40, abs=1e-3)
    html = client.get("/p/p/train").text
    assert "0.5 s per validation × 5 passes" in html and 'name="val_every" type="number" min="1" max="1000" value="8"' in html


def test_frame_counts_follow_the_class_ticks(page):
    """QE PR 93: the counts under the class boxes are fetched again for the classes ticked now
    (GET /p/<name>/train/counts, the same span the page renders; train.js swaps it on every change)."""
    from app.datasets import versions
    from tests.dataset_fixtures import dive, fake_export
    client, folder = page
    fake_export(folder, dive("reef", 1, 6, checked=[1], stars=1) + dive("cove", 2, 2, checked=[1])
                + dive("wall", 3, 1, checked=[1]))
    assert versions.freeze(folder)["new"]
    html = client.get("/p/p/train").text
    assert 'data-src="/p/p/train/counts?version=1"' in html
    both = client.get("/p/p/train/counts?version=1&classes=1&classes=3").text
    urchins = client.get("/p/p/train/counts?version=1&classes=1").text
    assert both.lstrip().startswith('<span id="frame-counts" class="problem"') and "<b>0</b> training frames in full" in both
    assert 'class="problem"' not in urchins and "<b>0</b> training frames in full" not in urchins
    none = client.get("/p/p/train/counts?version=1").text      # QE 10: no class ticked is a problem, in red
    assert "Tick at least one class" in none and none.lstrip().startswith('<span id="frame-counts" class="problem"')
    assert "not object classes" in client.get("/p/p/train/counts?version=1&classes=99").text
    assert client.get("/p/p/train/counts?version=7&classes=1").status_code == 404


def test_the_model_says_when_it_has_no_best_weights_and_when_the_overlap_was_capped(page):
    """QE PR 111 nits: best.pt comes from validated epochs only, so a model without one says so (and when the
    first validation runs); a run whose tile overlap was capped says what that means for big objects."""
    client, folder = page
    frozen(folder)
    where = run(client, epochs="12", val_every="5")
    mid = where.split("model=")[1]
    assert wait_for(lambda: client.get("/p/p/train").text.count("<td>done</td>") == 1, 60)
    mdir = folder / "models" / mid
    page_ = client.get(f"/p/p/train?model={mid}").text
    assert 'class="problem no-best"' in page_ and "taken only from validated epochs" in page_
    (mdir / "checkpoints").mkdir(exist_ok=True)
    (mdir / "checkpoints" / "best.pt").write_bytes(b"weights")
    assert 'class="problem no-best"' not in client.get(f"/p/p/train?model={mid}").text
    rec = json.loads((mdir / "recipe.json").read_text())
    assert 'class="hint overlap-capped"' not in client.get(f"/p/p/train?model={mid}").text
    rec["train"].update(eval_overlap=32, eval_overlap_capped=True)
    (mdir / "recipe.json").write_text(json.dumps(rec))
    page_ = client.get(f"/p/p/train?model={mid}").text
    assert 'class="hint overlap-capped"' in page_ and "longer than 27 px" in page_


def test_a_stopped_run_names_the_epoch_of_its_first_validation(page):
    client, folder = page
    frozen(folder)
    from app.train import models
    key, recipe = train_job.build_recipe("fake-tiny", {"epochs": "12", "val_every": "5"},
                                         json.loads((folder / "datasets" / "v1" / "manifest.json").read_text()),
                                         [1], {"kind": "scratch"})
    mdir = models.create(folder, key, recipe)                  # never run: 0 of 12 epochs
    page_ = client.get(f"/p/p/train?model={mdir.name}").text
    assert "the first validation runs after epoch 5" in page_


def test_the_model_line_and_the_model_list_follow_the_run(page):
    """S8 Demo rehearsal: both were drawn once when the page opened, so a running model showed
    "0 / 120" and "next: after epoch 5" at epoch 28. They are live fragments now."""
    client, folder = page
    frozen(folder)
    key, recipe = train_job.build_recipe("fake-tiny", {"epochs": "12", "val_every": "5"},
                                         json.loads((folder / "datasets" / "v1" / "manifest.json").read_text()),
                                         [1], {"kind": "scratch"})
    mdir = models.create(folder, key, recipe)
    html = client.get(f"/p/p/train?model={mdir.name}").text
    assert f'data-live="/p/p/train/live/model?model={mdir.name}"' in html
    assert 'data-live="/p/p/train/live/models"' in html and "<h2>Models</h2>" in html
    one = client.get(f"/p/p/train/live/model?model={mdir.name}")
    assert one.headers["cache-control"] == "no-store" and "(next: after epoch 5)" in one.text
    assert "<td>0 / 12</td>" in client.get("/p/p/train/live/models").text
    with (mdir / "train.jsonl").open("a") as f:                # the run moves on: 7 epochs
        for e in range(7):
            f.write(json.dumps({"epoch": e, "seconds": 1.0, "loss": 1.0}) + "\n")
    one = client.get(f"/p/p/train/live/model?model={mdir.name}").text
    assert "(next: after epoch 10)" in one and "the first validation runs after" in one
    assert "<td>7 / 12</td>" in client.get("/p/p/train/live/models").text
    (mdir / "checkpoints").mkdir(exist_ok=True)
    (mdir / "checkpoints" / "best.pt").write_bytes(b"weights")
    assert 'class="problem no-best"' not in client.get(f"/p/p/train/live/model?model={mdir.name}").text
    assert client.get("/p/p/train/live/model?model=m9-nope").text == ""


def test_runs_line_up_and_a_paused_one_blocks_nothing(page):
    """D271: Advanced › Train queues a run while another trains or is paused, never the same one twice."""
    client, folder = page
    frozen(folder)
    assert run(client, epochs="400") == "/p/p/train?model=m1-fake-tiny-64-c1"
    assert wait_for(lambda: "running" in client.get("/jobs").text, 30)
    assert "already+waits+or+trains" in run(client, epochs="400") and len(models.list_ids(folder)) == 1
    estimate = lambda: client.post("/p/p/train/estimate", data={"version": 1, "model_type": "fake-tiny", "classes": ["1"]},  # noqa: E731
                                   follow_redirects=False).headers["location"]
    assert "waiting+or+running" in estimate()
    assert "m2-fake-tiny-96-c1" in run(client, epochs="400", input="96")
    assert not models.read_metrics(folder / "models" / "m2-fake-tiny-96-c1")         # one trains at a time: it waits
    html = client.get("/p/p/train").text
    assert 'form="train-form">Run</button>' in html and ' disabled>Estimate</button>' in html
    first = html.split('action="/jobs/')[1].split("/")[0]                           # the page shows the one that trains (D272)
    newest = str(int(first) + 1)
    client.post(f"/jobs/{newest}/cancel", data={"back": "/p/p/train"})
    client.post(f"/jobs/{first}/pause", data={"back": "/p/p/train"})
    assert wait_for(lambda: f"/jobs/{first}/resume" in client.get("/jobs").text, 30)
    assert " disabled>Estimate</button>" not in client.get("/p/p/train").text
    assert "m3-fake-tiny-64-c1" in run(client, epochs="1", seed="8")                # trains while m1 stays paused
    assert wait_for(lambda: len(models.read_metrics(folder / "models" / "m3-fake-tiny-64-c1")) == 1, 60)
    assert f"/jobs/{first}/resume" in client.get("/jobs").text


def test_pause_acts_on_the_run_that_trains_and_a_cancelled_run_can_be_made_again(page):
    """D272: with runs waiting behind it, the page still shows the one that trains. Cancelled, the same settings are accepted again."""
    client, folder = page
    frozen(folder)
    run(client, epochs="400")
    assert wait_for(lambda: "running" in client.get("/jobs").text, 30)
    first = client.get("/p/p/train").text.split('action="/jobs/')[1].split("/")[0]
    run(client, epochs="400", input="96")
    for html in (client.get("/p/p/train").text, client.get("/p/p/live/train").text):
        assert f"/jobs/{first}/pause" in html and f"/jobs/{int(first) + 1}/" not in html
    assert "already+waits+or+trains" in run(client, epochs="400")
    client.post(f"/jobs/{first}/cancel", data={"back": "/p/p/train"})
    assert wait_for(lambda: "model=m3-fake-tiny-64-c1" in run(client, epochs="400"), 30)
    for n in (1, 2):
        client.post(f"/jobs/{int(first) + n}/cancel", data={"back": "/p/p/train"})
