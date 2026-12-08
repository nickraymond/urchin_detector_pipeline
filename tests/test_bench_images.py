"""D116 (Lead call, lead 6): a bench card's models also run on real public images after the seeded windows: the
images of an outside source's split (Urchinbot only; nothing outside outside_data_dir), each prepared as the
evaluate job does (D90), every tile through the board, raw outputs saved on the laptop. Fake unit only; synthetic
outside images (tests/test_outside_data.make_outside); made-up unit names."""

import json

import numpy as np
import pytest

from app import config
from app.bench import card, units, worker
from app.bench import run as runs
from app.bench.board import FakeBoard
from app.jobctl import JobControl
from app.train import tiles
from tests.test_bench_run import wait
from tests.test_outside_data import make_outside

MODEL = "projects/p/models/m1-yolox-nano-conv-64-c1"
NAME = f"{MODEL}/int8/model_int8"        # a card names a model by its path in the data folder


@pytest.fixture
def site(tmp_path):
    data, out = tmp_path / "data", make_outside(tmp_path / "outside")
    mdir = data / MODEL
    (mdir / "int8").mkdir(parents=True)
    (mdir / "int8" / "model_int8.tflite").write_bytes(b"int8 model")
    (mdir / "recipe.json").write_text(json.dumps({"arch": {}, "train": {
        "tile": 16, "eval_scale": {"factor": 0.5}, "eval_overlap": 4}}))
    (data / "fit" / "plain" / "int8").mkdir(parents=True)
    (data / "fit" / "plain" / "int8" / "model_int8.tflite").write_bytes(b"untrained")
    p = tmp_path / "config.local.toml"
    p.write_text(f'data_dir = "{data}"\nvideo_roots = []\noutside_data_dir = "{out}"\n'
                 '[bench]\nfield_units = ["field-pi"]\n[bench.units.bench-a]\nssh_host = "h"\ncameras = ["n6", "ae3"]\n')
    return config.load(p), data, out


def form(**over):
    return {"question": "q", "unit": "fake", "board": "pi", "windows": "3", "n": "5", "cost_minutes": "1",
            "models": f"{MODEL}/int8/model_int8.tflite", "pass_bar": "p", "stop_rules": "a rule\n" + card.RESTORE_RULE,
            "written_by": "lead", "input": "images", "images_split": "train", "images_n": "2", **over}


def test_an_images_card_freezes_its_public_images_and_each_models_preparation(site):
    cfg, data, out = site
    c = card.build(data, cfg.bench, form(), outside_dir=out)
    imgs = c["images"]
    assert c["input"] == "images" and imgs["source"] == "urchinbot" and imgs["split"] == "train" and imgs["n"] == 2
    assert [i["file"] for i in imgs["images"]] == ["images/im0.JPG", "images/im1.JPG"]
    assert all(len(i["sha256"]) == 64 and i["bytes"] > 0 for i in imgs["images"])
    assert imgs["prep"][NAME] == {"canvas": 16, "factor": 0.5, "overlap": 4,
                                          "recipe": str((data / MODEL / "recipe.json").resolve())}
    test = card.build(data, cfg.bench, form(images_split=""), outside_dir=out)["images"]
    assert test["split"] == "test" and [i["file"] for i in test["images"]] == ["images/im3.JPG"]   # the default (Nick)
    assert "input" not in card.build(data, cfg.bench, form(input=""), outside_dir=out)    # seeded only, as before


@pytest.mark.parametrize("over, outside, why", [
    ({"images_source": "rf100_underwater"}, True, "from urchinbot or a project version"),
    ({}, False, "outside_data_dir is not set"),
    ({"models": "fit/plain/int8/model_int8.tflite"}, True, "not a model trained in this app"),
    ({"images_n": "0"}, True, "from 1 to 200"),
    ({"images_split": "holdout"}, True, "the split is test, valid, train"),
    ({"several": "on", "models": f"{MODEL}/int8/model_int8.tflite\nfit/plain/int8/model_int8.tflite"}, True,
     "one at a time"),
])
def test_an_images_card_is_refused_with_the_reason(site, over, outside, why):
    cfg, data, out = site
    with pytest.raises(card.CardError, match=why):
        card.build(data, cfg.bench, form(**over), outside_dir=out if outside else None)


def test_an_image_outside_the_outside_folder_is_never_sent(site, tmp_path):
    cfg, data, out = site
    elsewhere = tmp_path / "nicks_frames"
    elsewhere.mkdir()
    (elsewhere / "frame.JPG").write_bytes((out / "urchinbot" / "images" / "im0.JPG").read_bytes())
    target = out / "urchinbot" / "images" / "im0.JPG"
    target.unlink()
    target.symlink_to(elsewhere / "frame.JPG")                                # a link out of the folder
    with pytest.raises(card.CardError, match="is not a file inside outside_data_dir"):
        card.build(data, cfg.bench, form(), outside_dir=out)


def test_the_run_times_the_windows_then_sends_every_tile_and_saves_the_raw_outputs(site):
    cfg, data, out = site
    n = card.save(data, card.build(data, cfg.bench, form(), outside_dir=out))
    card.review(data, n, "qe")
    jc = JobControl(data / "jobs")
    jc.register(runs.bench_kind())
    try:
        p = runs.params(cfg, n, fake={"ms": {NAME: 5.0}})
        job = wait(jc, jc.submit("bench", p), "done", "error")
        assert job["state"] == "done", job
    finally:
        jc.close()
    folder = runs.run_dir(data, p["run_id"])
    assert len(runs.windows_done(folder)) == 3                                # the seeded windows, unchanged (D83i)
    lines = runs.windows_done(folder, "images.jsonl")
    assert [(x["model"], x["n"], x["file"]) for x in lines] == [(NAME, 0, "images/im0.JPG"), (NAME, 1, "images/im1.JPG")]
    x = lines[0]
    w, h = x["resized"]
    assert (w, h) == (20, 15) and x["tiles"] == [list(t) for t in tiles.plan(w, h, 16, 4)]   # 40 x 30 at 0.5
    got = np.load(folder / x["outputs"])
    assert got["out0"].shape[0] == len(x["tiles"]) and got["out0"].dtype == np.int8
    assert x["shapes"]["out0"][0] == len(x["tiles"])


class _Ctl:
    def __init__(self, after):
        self.after, self.asked = after, 0

    def pause_requested(self):
        self.asked += 1
        return self.asked > self.after


def test_pause_between_images_then_resume_skips_the_ones_on_disk(site, tmp_path):
    cfg, data, out = site
    c = card.build(data, cfg.bench, form(), outside_dir=out)
    c["number"] = 1
    board = FakeBoard(cfg.bench.unit(units.FAKE), "pi", data)
    board.loaded = {NAME: "x"}
    folder = tmp_path / "run"
    assert worker._images_stage(board, c, folder, _Ctl(after=1)) is True      # paused after the first image
    assert len(runs.windows_done(folder, "images.jsonl")) == 1
    seen = []
    board.outputs = lambda name, tile: (seen.append(tile.shape), [np.zeros((2,), np.int8)])[1]
    assert worker._images_stage(board, c, folder, _Ctl(after=99)) is False
    lines = runs.windows_done(folder, "images.jsonl")
    assert [x["n"] for x in lines] == [0, 1] and seen and all(s == (16, 16, 3) for s in seen)   # only image 1 again
    c["images"]["images"][0]["sha256"] = "0" * 64                              # the image file is not the card's
    (folder / "images.jsonl").unlink()
    with pytest.raises(RuntimeError, match="changed since card 1 was written"):
        worker._images_stage(board, c, folder, _Ctl(after=99))


def test_the_card_page_says_what_the_images_stage_sends(site):
    from fastapi.testclient import TestClient

    from app.web import server
    cfg, data, out = site
    n = card.save(data, card.build(data, cfg.bench, form(), outside_dir=out))
    html = TestClient(server.create_app(cfg.path), base_url="http://127.0.0.1:8000").get(f"/bench/cards/{n}").text
    assert 'id="card-images"' in html and "2 images of urchinbot's train split" in html and "16 px tiles" in html


@pytest.mark.parametrize("stop", ["restore_failed", "no_answer"])
def test_a_camera_run_that_stops_in_the_images_stage_still_removes_its_tile_folder_logged(site, stop):
    """Lead 6 (unit 1, card 24): a camera's own way back failed (restore_failed), so the end step was skipped and the
    RAM tile folder's removal was never asked or logged. Now every way out removes it, rig-logged."""
    from app.bench import riglog
    cfg, data, out = site
    n = card.save(data, card.build(data, cfg.bench, form(board="ae3"), outside_dir=out))
    card.review(data, n, "qe")
    jc = JobControl(data / "jobs")
    jc.register(runs.bench_kind())
    try:
        p = runs.params(cfg, n, fake={"fail": {"infer": stop}})
        job = wait(jc, jc.submit("bench", p), "done", "error")
        assert job["state"] == "error"
    finally:
        jc.close()
    run = json.loads((runs.run_dir(data, p["run_id"]) / "run.json").read_text())
    assert run["outcome"] == f"stopped: {stop}" and run["tiles_cleared"]["removed"] is True
    tiles = [(r["what"].split()[0], r["state"]) for r in riglog.read(data) if "RAM tile folder" in r["what"]]
    assert tiles == [("remove", "done"), ("make", "done")]                  # newest first


def test_an_ae3_images_card_never_ends_inside_its_last_timing_exec(site):
    """D141 (card 12, 2026-12-07): the end in the last exec removed nb_* before the images stage, which then found the
    AE3's /flash empty. An images card keeps the model until its end step: off by default, refused when asked for."""
    cfg, data, out = site
    assert card.build(data, cfg.bench, form(board="ae3"), outside_dir=out).get("end_in_exec") is not True
    assert card.build(data, cfg.bench, form(board="ae3", input=""), outside_dir=out).get("end_in_exec") is True
    with pytest.raises(card.CardError, match="images card cannot end inside its last timing exec"):
        card.build(data, cfg.bench, form(board="ae3", end_in_exec="on"), outside_dir=out)
