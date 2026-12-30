"""S13 bites 6-7 (D130, D132): the deploy station, on the fake unit and fake board only (SPEC constraint 9: builders
never touch hardware). Synthetic frames (tests/test_dataset_loaders.frozen); a hand-written built N6 file."""

import json

import pytest

from app import config
from app.bench import units
from app.fit import convert, trained
from app.studio import deploy, station
from app.train import models
from tests.test_clips import wait_for
from tests.test_dataset_loaders import frozen
from tests.test_preview import make_project
from tests.test_studio_deploy import trained_model


def built(folder, mdir, device="n6"):
    """The 256 px fit of the model as trained.prepare leaves it, and a built file for the device."""
    a = deploy.arch(folder, mdir.name)
    fdir = trained.fit_folder(mdir, a)
    rec = models.read_recipe(mdir)
    fdir.mkdir(parents=True, exist_ok=True)
    (fdir / "recipe.json").write_text(json.dumps({"arch": a, "train": {**rec["train"], "eval_overlap": 32,
                                                                    "class_ids": [3]}}))   # the synthetic test split checks class 3
    t = convert.fit_path(fdir, device).parent
    t.mkdir(parents=True, exist_ok=True)
    (t / "model_int8.tflite").write_bytes(b"compiled for the device")
    convert.fit_path(fdir, device).write_text(json.dumps({"converts": True, "file": "model_int8.tflite"}))
    return t / "model_int8.tflite"


@pytest.fixture
def site(tmp_path, monkeypatch):
    client, folder = make_project(tmp_path, 1)
    frozen(folder)
    cfg = config.load(folder.parents[2] / "config.local.toml")
    mdir = trained_model(folder)
    monkeypatch.setattr(station, "unit", lambda cfg, device: cfg.bench.unit(units.FAKE))
    return client, folder, cfg, mdir


def test_the_station_unit_is_the_first_real_unit_with_the_device(tmp_path):
    p = tmp_path / "config.local.toml"
    p.write_text(f'data_dir = "{tmp_path}"\nvideo_roots = []\n[bench]\nfield_units = ["field-pi"]\n'
                 '[bench.units.bench-z]\nssh_host = "z"\ncameras = ["ae3"]\n'
                 '[bench.units.bench-b]\nssh_host = "b"\ncameras = ["n6", "ae3"]\n'
                 '[bench.units.bench-a]\nssh_host = "a"\ncameras = ["n6"]\n')
    cfg = config.load(p)            # the config's order, not the names' order (bench-a sorts first)
    assert station.unit(cfg, "n6").name == "bench-b" and station.unit(cfg, "ae3").name == "bench-z"
    with pytest.raises(station.StationError, match="later step"):
        station.unit(cfg, "pi")


def test_look_says_found_or_why_not(site):
    _, _, cfg, _ = site
    got = station.look(cfg, "n6")
    assert got["found"] and got["unit"] == "fake" and isinstance(got["info"], dict)

    class Mute:
        def info(self):
            raise OSError("no answer on USB")
    got = station.look(cfg, "n6", open_board=lambda *a, **k: Mute())
    assert not got["found"] and "OpenMV N6 did not answer: no answer on USB" in got["error"]


def test_install_runs_the_fixed_card_then_reads_the_checks(site):
    client, folder, cfg, mdir = site
    walk = f"/p/p/studio/deploy?device=n6&types=detector&step=4&pick={mdir.name}"    # D149: step 4 of the walkthrough
    html = client.get(walk).text
    assert "Not built" in html and 'id="deploy-go">Build 1<' in html and 'id="install-go"' not in html
    board_file = built(folder, mdir)
    html = client.get(walk).text
    assert 'id="install-go"' in html and 'id="prechecks"' in html and "Station" in html and "OpenMV N6 on USB" in html
    back = client.post("/p/p/studio/station/install", data={"models": mdir.name, "device": "n6", "back": walk},
                       follow_redirects=False).headers["location"]
    assert back == walk                                               # the walkthrough comes back to step 4
    html = client.get(back).text
    assert 'id="final-check"' in html and ">Checks</a>" in html
    where = f"/p/p/studio/install?model={mdir.name}&device=n6"
    line = station.latest(folder, mdir.name, "n6")
    from app.bench import card as cards
    c = cards.load(cfg.data_dir, line["card"])
    assert c["reviewed"] and c["board"] == "n6" and c["images"]["source"] == "p v1" and c["images"]["split"] == "test"
    assert c["models"][0]["path"] == str(board_file.resolve()) and c["windows"] == 3
    jc = client.app.state.jobctl(cfg)
    assert wait_for(lambda: (jc.status(line["job"]) or {}).get("state") in ("done", "failed", "error"), 60)
    assert jc.status(line["job"])["state"] == "done", jc.status(line["job"])
    html = client.get(where).text            # the score job is queued now (no conversion env here, so it fails)
    assert "read back identical" in html and "ms per tile" in html
    # the laptop's reading, as the score job writes it: every frame the same
    from app.bench import run as runs
    folder_run = runs.run_dir(cfg.data_dir, line["run_id"])
    box = [1, 10, 10, 20, 20, 0.9]
    (folder_run / "score.json").write_text(json.dumps({"models": {"m": {"predictions": {
        "board": {"a.jpg": [box], "b.jpg": []}, "laptop_int8": {"a.jpg": [box], "b.jpg": []}}}}}))
    html = client.get(where).text
    assert "OpenMV N6 passed" in html and "2 of 2 test frames" in html and ">Done</a>" in html
    assert "Loading onto untested firmware" in html and "Mark firmware as working for Object detection" in html
    run = json.loads((folder_run / "run.json").read_text())        # a board that reports its firmware
    run["board_info"] = {"openmv": "5.0.1", "firmware": "3.4.0; MicroPython v1.28.0-64 on 2026-09-05"}
    (folder_run / "run.json").write_text(json.dumps(run))
    client.post("/p/p/studio/firmware/mark", data={"model": mdir.name, "device": "n6"})
    html = client.get(where).text
    assert "untested firmware" not in html and "Mark firmware" not in html
    (folder_run / "score.json").write_text(json.dumps({"models": {"m": {"predictions": {
        "board": {"a.jpg": [], "b.jpg": []}, "laptop_int8": {"a.jpg": [box], "b.jpg": []}}}}}))
    html = client.get(where).text
    assert "1 of 2 test frames" in html and "passed" not in html and ">Fail<" in html


def test_install_is_refused_with_a_reason(site):
    client, folder, _, mdir = site
    where = client.post("/p/p/studio/station/install", data={"model": mdir.name, "device": "n6"},
                        follow_redirects=False).headers["location"]
    assert "not+built+for+the+OpenMV+N6" in where and "/studio/deploy?" in where and not station.installs(folder)


def test_firmware_label_per_model_type_and_this_laptops_marks(tmp_path):
    from app.studio import firmware
    f = tmp_path / "compat.toml"
    f.write_text('[[n6]]\nopenmv = "v5.0.0"\nmicropython = "v1.28.0-49"\nmodels = ["boxes-type"]\n'
                 'status = "compatible"\n[[n6]]\nopenmv = "v5.0.1"\nstatus = "untested"\n')
    mp = "3.4.0; MicroPython v1.28.0-49 on 2026-07-02"
    assert firmware.check("n6", {"openmv": "5.0.0"}, "boxes-type", path=f)["status"] == "compatible"
    assert firmware.check("n6", {"firmware": mp}, "boxes-type", path=f)["status"] == "compatible"
    assert firmware.check("n6", {"firmware": mp}, "outlines-type", path=f)["status"] == "untested"   # per model type
    assert firmware.check("n6", {"openmv": "v5.0.1"}, "boxes-type", path=f)["status"] == "untested"
    assert firmware.check("n6", {"openmv": "5.1.0", "firmware": "x"}, path=f)["label"] == "OpenMV v5.1.0 (x)"
    assert firmware.check("ae3", {}, path=f)["label"] == "not reported"
    data = tmp_path / "data"
    v501 = {"openmv": "5.0.1", "firmware": "3.4.0; MicroPython v1.28.0-64 on 2026-09-05"}
    firmware.mark(data, "n6", v501, "outlines-type", "install r1: every check passed")
    assert firmware.check("n6", v501, "outlines-type", data, f)["status"] == "compatible"
    assert firmware.check("n6", v501, "boxes-type", data, f)["status"] == "untested"
    assert "v1.28.0-64" in (data / firmware.MARKS).read_text()
    with pytest.raises(ValueError, match="did not report its firmware"):
        firmware.mark(data, "n6", {"firmware": "fake 1.0"}, "x", "e")
    assert firmware.entries("n6") and firmware.entries("ae3")        # the repo's own file parses


def test_same_results_forgives_only_boxes_at_the_threshold():
    """D142 (card 13): int8 rounding on the device moved scores of 0.298 to 0.31 across the 0.3 threshold."""
    from app.evaluate import run as eruns
    t = eruns.THRESHOLD
    box = [3, 10, 10, 50, 50]
    other = [3, 100, 100, 140, 140]

    def same(board, laptop):
        return station._frames_same({"predictions": {"board": {"f": board}, "laptop_int8": {"f": laptop}}})

    assert same([box + [0.9]], [box + [0.88]]) == (1, 1)
    assert same([box + [0.9], other + [t + 0.01]], [box + [0.9], other + [t - 0.002]]) == (1, 1)   # both near
    assert same([box + [0.9], other + [t + 0.01]], [box + [0.9]]) == (1, 1)                       # extra, near
    assert same([box + [0.9]], [box + [0.9], other + [t + 0.02]]) == (1, 1)                       # missed, near
    assert same([box + [0.9], other + [0.6]], [box + [0.9]]) == (0, 1)                            # extra, clear
    assert same([box + [0.9]], [box + [0.9], other + [0.6]]) == (0, 1)                            # missed, clear


def test_install_puts_every_ticked_model_on_one_card_and_only_the_newest_counts(site):
    """QE on PR 290: an install builds the board's image from OpenMV's files plus ours, so the ticked models go on
    one card together, and only the device's newest install is what the board last ran."""
    client, folder, cfg, mdir = site
    other = trained_model(folder)
    built(folder, mdir)
    built(folder, other)
    back = client.post("/p/p/studio/station/install", data={"models": [mdir.name, other.name], "device": "n6"},
                       follow_redirects=False).headers["location"]
    assert "error" not in back
    line = station.newest(folder, "n6")
    assert station.line_models(line) == [mdir.name, other.name]
    from app.bench import card as cards
    c = cards.load(cfg.data_dir, line["card"])
    assert len(c["models"]) == 2 and {m["path"] for m in c["models"]} == {
        str(built(folder, m).resolve()) for m in (mdir, other)}
    assert station.latest(folder, other.name, "n6") is line or station.latest(folder, other.name, "n6") == line
    station.start(cfg, client.app.state.jobctl(cfg), folder, [mdir.name], "n6")      # the next install: mdir alone
    assert station.line_models(station.newest(folder, "n6")) == [mdir.name]
    jc = client.app.state.jobctl(cfg)
    assert wait_for(lambda: all((jc.status(x["job"]) or {}).get("state") in ("done", "failed", "error")
                                for x in station.installs(folder)), 60)
    walk = f"/p/p/studio/deploy?device=n6&step=4&pick={mdir.name}"
    assert wait_for(lambda: 'id="install-go"' in client.get(walk).text, 60)     # Install is offered again once it ends
    html = client.get(walk).text
    assert html.count(">Checks</a>") == 1 and 'id="install-go"' in html and 'id="test-go"' in html
    assert 'data-vendor="' in client.get("/p/p/studio/deploy?device=n6&step=3").text


def test_install_keeps_the_model_on_the_device_and_test_puts_it_back(site):
    """D146 (Nick, 2026-12-08: "deploy should leave it, if we need a test that is seperate"): Install's card keeps
    the models on the device; Test's card puts it back; both clear a kept install first. Only an Install counts as on
    the device."""
    client, folder, cfg, mdir = site
    built(folder, mdir)
    from app.bench import card as cards
    jc = client.app.state.jobctl(cfg)
    client.post("/p/p/studio/station/install", data={"model": mdir.name, "device": "n6"}, follow_redirects=False)
    line = station.newest(folder, "n6")
    c = cards.load(cfg.data_dir, line["card"])
    assert line["kept"] is True and c["keep_on_board"] is True and c["clear_ours_first"] is True
    assert wait_for(lambda: (jc.status(line["job"]) or {}).get("state") in ("done", "failed", "error"), 60)
    from app.bench import run as runs
    run = json.loads((runs.run_dir(cfg.data_dir, line["run_id"]) / "run.json").read_text())
    assert run["outcome"] == "done" and "kept_on_board" in run and not run.get("restores")
    assert station.checks(cfg, jc, line, mdir.name)["kept"] is True
    client.post("/p/p/studio/station/install", data={"model": mdir.name, "device": "n6", "test": "1"},
                follow_redirects=False)
    line = station.newest(folder, "n6")
    c = cards.load(cfg.data_dir, line["card"])
    assert line["kept"] is False and "keep_on_board" not in c and c["clear_ours_first"] is True
    assert wait_for(lambda: (jc.status(line["job"]) or {}).get("state") in ("done", "failed", "error"), 60)
    run = json.loads((runs.run_dir(cfg.data_dir, line["run_id"]) / "run.json").read_text())
    assert run["outcome"] == "done" and "kept_on_board" not in run and run.get("restores")
    html = client.get(f"/p/p/studio/deploy?device=n6&step=4&pick={mdir.name}").text
    assert "Installed ✓" not in html and ">Test · " in html and 'id="green-check"' not in html


def test_only_a_card_that_loads_model_files_on_a_camera_can_keep_them():
    from app.bench import card as cards
    src = open(cards.__file__).read()
    assert "only an N6 or AE3 card that loads model files can keep them on the board" in src


def test_one_type_shown_keeps_the_other_types_models_on_the_board(site, monkeypatch):
    """QE on PR 293 (must fix): with only Instance segmentation shown, an installed detector stays in the pick (and in
    the space bar's Keep), so Install never removes it unseen."""
    client, folder, cfg, mdir = site
    built(folder, mdir)
    from app.modeldefs import yoloxproto
    seg = models.create(folder, "yoloxproto-nano-conv-256-c1", {"arch": yoloxproto.arch("nano", 256, ["purple urchin"]),
        "train": {"trainer": "yolox", "model_type": "yoloxproto-nano-conv", "tile": 256, "epochs": 2,
                  "dataset": {"version": 1, "hash": "h"}, "class_ids": [1], "eval_scale": {"factor": 1.0}}})
    (seg / "checkpoints").mkdir(exist_ok=True)
    (seg / "checkpoints" / "best.pt").write_bytes(b"weights")
    # the detector is on the N6: the device's newest Install passed for it
    monkeypatch.setattr(station, "newest", lambda f, d: {"models": [mdir.name], "kept": True, "device": d,
                                                          "at": "2026-12-10T00:00:00"} if d == "n6" else None)
    monkeypatch.setattr(station, "checks", lambda cfg_, jc, line, mid=None: {"step": "Done", "rows": [], "kept": True})
    html = client.get("/p/p/studio/deploy?device=n6&types=instance&step=3").text
    assert 'id="also-kept"' in html and "d-001" in html and "s-001" in html
    assert f'id="pick-field" value="{mdir.name}"' in html and f'data-hidden-ids="{mdir.name}"' in html


def test_a_board_with_other_firmware_blocks_install_with_one_sentence(site, monkeypatch):
    """D230: the pre-check says it and Install is off. The run itself refuses in the agent (tests/test_n6_guard.py)."""
    from app.bench import board as bb
    client, folder, cfg, mdir = site
    built(folder, mdir)
    why = "This OpenMV N6 runs the BM camera firmware, so nothing was written to it."
    walk = f"/p/p/studio/deploy?device=n6&types=detector&step=4&pick={mdir.name}"
    assert 'id="install-go"' in client.get(walk).text

    class Theirs:
        def info(self):
            raise bb.BoardError(bb.NOT_STOCK, why)

    class Older:
        def info(self):
            return {"openmv": "5.0.0", "write_refused": why}
    for kind in (Theirs, Older):
        monkeypatch.setattr(bb, "open_board", lambda *a, _k=kind, **k: _k())
        html = client.get(walk).text
        assert html.count(why) == 1 and "Install anyway" not in html
        button = html[html.rindex("<button", 0, html.index('id="install-go"')):]
        assert "disabled" in button[:button.index(">")]
