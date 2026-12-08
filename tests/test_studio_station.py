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
    html = client.get(f"/p/p/studio/station?model={mdir.name}").text
    assert "not built for a camera yet" in html
    board_file = built(folder, mdir)
    html = client.get(f"/p/p/studio/station?model={mdir.name}").text
    assert "OpenMV N6" in html and ">Look</button>" in html and "OpenMV AE3" not in html
    html = client.get(f"/p/p/studio/station?model={mdir.name}&device=n6&looked=1").text
    assert ">Found<" in html and "Install and test" in html
    where = client.post("/p/p/studio/station/install", data={"model": mdir.name, "device": "n6"},
                        follow_redirects=False).headers["location"]
    assert where == f"/p/p/studio/install?model={mdir.name}&device=n6"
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
    assert "not+built+for+the+OpenMV+N6" in where and not station.installs(folder)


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


def test_found_page_warns_on_firmware_not_marked_compatible(site):
    client, folder, _, mdir = site
    built(folder, mdir)
    html = client.get(f"/p/p/studio/station?model={mdir.name}&device=n6&looked=1").text
    assert "Loading onto untested firmware" in html and "fake 1.0" in html and "Install and test" in html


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
