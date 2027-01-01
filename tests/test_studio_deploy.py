"""S12 bite 4 (D136): Deploy (a trained model -> devices) and Building, with a fake job queue and fit files written
by hand (no compiler, no torch)."""

import json
from types import SimpleNamespace

import pytest

from app.fit import convert, trained
from app.jobctl import JobError
from app.modeldefs import yolox
from app.studio import deploy
from app.train import models
from tests.test_preview import make_project


def trained_model(folder):
    arch = yolox.arch("nano", 256, ["purple urchin"], act="relu6")
    recipe = {"arch": arch, "train": {"trainer": "yolox", "model_type": "yolox-nano-relu6-conv", "tile": 256,
                                      "epochs": 2, "dataset": {"version": 1, "hash": "h"}, "class_ids": [1],
                                      "eval_scale": {"factor": 1.0}}}
    mdir = models.create(folder, "yolox-nano-relu6-conv-256-c1", recipe)
    (mdir / "checkpoints").mkdir(exist_ok=True)
    (mdir / "checkpoints" / "best.pt").write_bytes(b"weights")
    return mdir


class FakeJobs:
    def __init__(self):
        self.jobs = []

    def submit(self, kind, params, **kw):
        self.jobs.insert(0, {"id": len(self.jobs) + 1, "kind": kind, "params": params, "state": "queued"})
        return len(self.jobs)

    def list(self):
        return list(self.jobs)


@pytest.fixture
def setup(tmp_path):
    client, folder = make_project(tmp_path, 1)
    from app import config
    cfg = config.load(folder.parents[2] / "config.local.toml")
    return client, folder, cfg, trained_model(folder)


def test_submit_queues_one_convert_per_device_once(setup):
    _, folder, cfg, mdir = setup
    jc = FakeJobs()
    with pytest.raises(JobError, match="Pick at least one device"):
        deploy.submit(jc, cfg, folder, mdir.name, [])
    assert deploy.submit(jc, cfg, folder, mdir.name, ["ae3", "n6", "nope"]) == ["n6", "ae3"]
    assert [(j["kind"], j["params"]["camera"]) for j in reversed(jc.jobs)] == [("convert", "n6"), ("convert", "ae3")]
    p = jc.jobs[0]["params"]
    assert p["arch"]["input"] == [256, 256] and p["trained"]["model"] == mdir.name
    assert deploy.submit(jc, cfg, folder, mdir.name, ["n6", "ae3"]) == []          # waiting already: not queued twice


def test_building_steps_from_the_job_and_the_fit_files(setup):
    _, folder, cfg, mdir = setup
    jc = FakeJobs()
    deploy.submit(jc, cfg, folder, mdir.name, ["pi", "n6", "ae3"])
    fdir = trained.fit_folder(mdir, deploy.arch(folder, mdir.name))
    for j in jc.jobs:
        if j["params"]["camera"] == "n6":
            j["state"] = "running"
    rows = {r["device"]: r for r in deploy.building(jc, folder, mdir.name, ["pi", "n6", "ae3"])}
    assert (rows["n6"]["step"], rows["n6"]["done"]) == ("Quantize", 0) and rows["pi"]["step"] == "Queued"
    convert.int8_path(fdir).parent.mkdir(parents=True)
    convert.int8_path(fdir).write_bytes(b"int8")
    assert deploy.building(jc, folder, mdir.name, ["n6"])[0]["step"] == "Compile"
    for cam, body in (("n6", {"converts": True}), ("ae3", {"converts": False, "stage": "compile",
                                                            "error": "x\nVela: too big"})):
        t = convert.fit_path(fdir, cam)
        t.parent.mkdir(parents=True, exist_ok=True)
        t.write_text(json.dumps(body))
    rows = {r["device"]: r for r in deploy.building(jc, folder, mdir.name, ["pi", "n6", "ae3"])}
    assert (rows["n6"]["step"], rows["n6"]["done"], rows["n6"]["css"]) == ("Built", 2, "done")
    assert rows["ae3"]["step"] == "Failed" and rows["ae3"]["why"] == "compile: Vela: too big"
    assert deploy.submit(jc, cfg, folder, mdir.name, ["n6"]) == []                 # built: nothing to queue


def test_deploy_page_builds_in_the_row(setup):
    """UI review 2: one Deploy page per device; Build queues the ticked models and comes back to the same page."""
    client, folder, _, mdir = setup
    html = client.get("/p/p/studio/deploy").text                  # D149: step 1, the hardware tiles
    assert 'id="hw-n6"' in html and "OpenMV N6" in html and "Raspberry Pi Zero 2W" in html
    assert 'href="/p/p/studio/deploy" class="on"' in html
    html = client.get("/p/p/studio/deploy?device=n6").text         # step 2, the types
    assert 'id="types-next"' in html and 'value="detector"' in html
    html = client.get("/p/p/studio/deploy?device=n6&types=detector").text      # step 3, the models
    assert "d-001" in html and "not timed" in html and 'id="models-next"' in html and 'id="space"' in html
    html = client.get(f"/p/p/studio/deploy?device=n6&types=detector&step=4&pick={mdir.name}").text   # step 4
    assert 'id="deploy-go">Build 1<' in html and "Not built" in html
    assert f'/studio/deploy?model={mdir.name}' not in client.get("/p/p/studio/models").text   # round 4: no Deploy button
    assert "Tick+at+least+one" in client.post("/p/p/studio/deploy", data={"device": "n6"},
                                              follow_redirects=False).headers["location"]
    fdir = trained.fit_folder(mdir, deploy.arch(folder, mdir.name))
    t = convert.fit_path(fdir, "n6")
    t.parent.mkdir(parents=True)
    t.write_text(json.dumps({"converts": True}))
    where = client.post("/p/p/studio/deploy", data={"device": "n6", "models": [mdir.name]},
                        follow_redirects=False).headers["location"]
    assert where.startswith("/p/p/studio/deploy?") and "device=n6" in where
    html = client.get(f"/p/p/studio/deploy?device=n6&types=detector&step=3&pick={mdir.name}").text
    assert 'id="space"' in html and f'value="{mdir.name}" aria-label' in html and "checked" in html


def test_walkthrough_keeps_too_big_models_out_and_says_when_nothing_builds(setup):
    """D149 (QE self-review): a model larger than the room beside OpenMV's files is never ticked, even from a link;
    Build with nothing to queue says so; step 3 keeps the sort links."""
    client, folder, _, mdir = setup
    fdir = trained.fit_folder(mdir, deploy.arch(folder, mdir.name))
    t = convert.fit_path(fdir, "n6")
    t.parent.mkdir(parents=True)
    t.write_text(json.dumps({"converts": True, "file_bytes": 20_000_000, "limit_bytes": 25165824}))
    html = client.get(f"/p/p/studio/deploy?device=n6&step=4&pick={mdir.name}").text
    assert "Too big" in html and 'id="models-next"' in html and 'id="install-go"' not in html     # back to step 3
    assert 'data-sort="score"' in html
    t.write_text(json.dumps({"converts": True}))
    where = client.post("/p/p/studio/deploy", data={"device": "n6", "models": [mdir.name]},
                        follow_redirects=False).headers["location"]
    assert "Nothing+to+build" in where


def test_opening_deploy_queues_no_job(setup, monkeypatch):
    """v2 (2026-12-17): the rail's Deploy opens the walkthrough; opening it never queues a scoring job (the Models
    page's scored_now did that on a page load)."""
    client, _, _, mdir = setup
    from app.studio import score as studio_score
    asked = []
    monkeypatch.setattr(studio_score, "queue", lambda *a, **k: asked.append(a) or "")
    for url in ("/p/p/studio/deploy", "/p/p/studio/deploy?device=n6&types=detector",
                f"/p/p/studio/deploy?device=n6&types=detector&step=4&pick={mdir.name}"):
        html = client.get(url).text
        assert 'href="/p/p/studio/deploy" class="on"' in html, url
    assert asked == []
    html = client.get("/p/p/studio/deploy?device=n6").text
    assert '<div class="wnext"><button id="types-next">Models →</button>' in html


def test_ae3_offers_no_model_larger_than_its_free_memory(setup):
    """UI review PR 330: the AE3's ROMFS0 holds 24 MiB of models, but each runs in ~4.1 MB of free memory (Dec 9: the
    5.3 MB tiny models did not run), so a larger model is Too big there; the N6 still offers it."""
    client, folder, _, mdir = setup
    fdir = trained.fit_folder(mdir, deploy.arch(folder, mdir.name))
    for cam in ("n6", "ae3"):
        t = convert.fit_path(fdir, cam)
        t.parent.mkdir(parents=True, exist_ok=True)
        t.write_text(json.dumps({"converts": True, "file_bytes": 5_300_000}))
    assert "Too big" in client.get("/p/p/studio/deploy?device=ae3&types=detector&step=3").text
    assert "Too big" not in client.get("/p/p/studio/deploy?device=n6&types=detector&step=3").text
    assert "a model" not in client.get("/p/p/studio/deploy").text     # D238: the tile says 24 MB, as in the approved picture


def test_install_post_refuses_a_model_too_big_for_the_ae3(setup, monkeypatch):
    """QC PR 330 (nit): the install POST applies the AE3's per-model limit too, so an old page or a hand-made POST
    never sends a 5 MB model to the AE3; nothing is queued."""
    client, folder, _, mdir = setup
    from app.studio import station
    started = []
    monkeypatch.setattr(station, "start", lambda *a, **k: started.append(a))
    fdir = trained.fit_folder(mdir, deploy.arch(folder, mdir.name))
    t = convert.fit_path(fdir, "ae3")
    t.parent.mkdir(parents=True, exist_ok=True)
    t.write_text(json.dumps({"converts": True, "file_bytes": 5_300_000}))
    where = client.post("/p/p/studio/station/install", data={"device": "ae3", "models": [mdir.name]},
                        follow_redirects=False).headers["location"]
    assert "Too+big" in where and started == []


def test_back_button_names_the_step_before(setup):
    """D205 (Nick, 2026-12-21: a labelled back button bottom left, phone and laptop; QC PR 343): Deploy's steps 2 to
    4 link to the step before, keeping device, types and ticks like the Change links; only a link, no job."""
    from tests.test_mobile_app import phone_client
    client, folder, _, mdir = setup
    m, tok = phone_client(client, folder.parents[2])
    d = "/p/p/studio/deploy"
    pages = {1: d, 2: f"{d}?device=n6", 3: f"{d}?device=n6&step=3&types=detector",
             4: f"{d}?device=n6&types=detector&step=4&pick={mdir.name}"}
    laptop = {k: client.get(u).text for k, u in pages.items()}
    phone = {k: m.get(f"/a/{tok}{u}").text for k, u in pages.items()}
    assert laptop[1].count('id="an-back"') == phone[1].count('id="back"') == 1                                  # D253
    assert "← Optimize</a>" in laptop[1] and "← Optimize</a>" in phone[1]
    assert f'id="an-back" href="{d}?step=1">← Hardware</a>' in laptop[2]
    assert f'id="back" href="/a/{tok}{d}?step=1">← Hardware</a>' in phone[2]
    assert f'href="{d}?device=n6&amp;step=2&amp;types=detector">← Model types</a>' in laptop[3]
    assert f'href="/a/{tok}{d}?device=n6&amp;step=2&amp;types=detector">← Model types</a>' in phone[3]
    assert "step=3" in laptop[4].split('id="an-back" href="')[1].split('"')[0] and "← Models on the board</a>" in laptop[4]
    back = phone[4].split('id="back" href="')[1].split('"')[0]
    assert "step=3" in back and mdir.name in back and "← Models</a>" in phone[4]


def test_an_n6_file_from_before_the_accuracy_option_says_build_again_and_only_compiles(setup, monkeypatch):
    """D217, QC on PR 352: it is not Built, cannot be installed, and Build makes only the N6 file again."""
    from app.fit import convert_worker, n6
    from app.jobctl import worker
    from app.studio import models as studio_models, station
    client, folder, cfg, mdir = setup
    fdir = trained.fit_folder(mdir, deploy.arch(folder, mdir.name))
    old = {"converts": True, "file": "m.tflite", "tool_args": "--target stm32n6 --relocatable, OpenMV modelc.py default profile"}
    for cam, body in (("n6", old), ("ae3", {"converts": True, "tool_args": "--accelerator-config ethos-u55-256"})):
        t = convert.fit_path(fdir, cam)
        t.parent.mkdir(parents=True, exist_ok=True)
        t.write_text(json.dumps(body))
    convert.int8_path(fdir).parent.mkdir(parents=True, exist_ok=True)
    convert.int8_path(fdir).write_bytes(b"int8")
    rows = {r["device"]: r["step"] for r in deploy.building(FakeJobs(), folder, mdir.name, ["n6", "ae3"])}
    assert rows == {"n6": "Build again", "ae3": "Built"}
    assert studio_models.rows(folder)[0]["built"] == ["AE3"]
    with pytest.raises(station.StationError, match="build it again"):
        station.board_file(folder, mdir.name, "n6")
    html = client.get(f"/p/p/studio/deploy?device=n6&types=detector&step=4&pick={mdir.name}").text
    assert "Build again" in html and 'id="deploy-go">Build 1<' in html and "Not built" not in html
    jc = FakeJobs()
    assert deploy.submit(jc, cfg, folder, mdir.name, ["n6", "ae3"]) == ["n6"]
    p = jc.jobs[0]["params"]
    assert convert.progress(p) == (1, 2)
    jc.jobs[0]["state"] = "running"
    assert deploy.building(jc, folder, mdir.name, ["n6"])[0]["step"] == "Compile"
    monkeypatch.setattr(worker, "load_job", lambda: {**p, "compiler": "app.fit.n6", "arch_key": "k"})
    monkeypatch.setattr(worker, "listen", lambda: SimpleNamespace(pause_requested=lambda: False))
    monkeypatch.setattr(worker, "emit", lambda *a, **k: None)
    monkeypatch.setattr(n6, "compile", lambda *a: {**old, "tool_args": f"{old['tool_args']} {n6.ACCURACY_OPTION}"})
    convert_worker.main()
    assert deploy.building(FakeJobs(), folder, mdir.name, ["n6"])[0]["step"] == "Build again"       # its file is not there
    (convert.fit_path(fdir, "n6").parent / "m.tflite").write_bytes(b"n6")
    assert convert.int8_path(fdir).read_bytes() == b"int8" and convert.fit_path(fdir, "ae3").is_file()
    assert deploy.building(jc, folder, mdir.name, ["n6"])[0]["step"] == "Built"


@pytest.mark.parametrize("older", [False, True])
def test_a_build_that_never_started_shows_its_reason_and_can_be_pressed_again(setup, older):
    """QC on PR 354: the app saves a crashed job as "error", with the reason in `message`."""
    client, folder, cfg, mdir = setup
    fdir = trained.fit_folder(mdir, deploy.arch(folder, mdir.name))
    if older:
        convert.fit_path(fdir, "n6").parent.mkdir(parents=True)
        convert.fit_path(fdir, "n6").write_text(json.dumps({"converts": True, "tool_args": "--target stm32n6"}))
    jc = FakeJobs()
    assert deploy.submit(jc, cfg, folder, mdir.name, ["n6"]) == ["n6"]
    jc.jobs[0].update(state="error", message="Docker is not running. Fix: start Docker Desktop, then run this again.")
    row = deploy.building(jc, folder, mdir.name, ["n6"])[0]
    assert row["step"] == "Failed" and row["why"].startswith("Docker is not running") and not row["active"]
    assert deploy.submit(jc, cfg, folder, mdir.name, ["n6"]) == ["n6"]
    assert deploy.building(jc, folder, mdir.name, ["n6"])[0]["step"] == "Queued"
    assert deploy.submit(jc, cfg, folder, mdir.name, ["n6"]) == []                # one press, one job


@pytest.mark.parametrize("stage", ["compile", "8-bit model"])
def test_a_failed_compile_or_8_bit_step_can_be_tried_again(setup, monkeypatch, stage):
    from app.fit import convert_worker, n6
    from app.jobctl import worker
    _, folder, cfg, mdir = setup
    fdir = trained.fit_folder(mdir, deploy.arch(folder, mdir.name))
    t = convert.fit_path(fdir, "n6")
    t.parent.mkdir(parents=True)
    t.write_text(json.dumps({"converts": False, "stage": stage, "error": "INTERNAL ERROR"}))
    convert.int8_path(fdir).parent.mkdir(parents=True)
    if stage == "compile":
        convert.int8_path(fdir).write_bytes(b"int8")
    else:
        convert.int8_failed_path(fdir).write_text(json.dumps({"stage": stage, "error": "INTERNAL ERROR"}))
    jc = FakeJobs()
    assert "INTERNAL ERROR" in deploy.building(jc, folder, mdir.name, ["n6"])[0]["why"]
    assert deploy.submit(jc, cfg, folder, mdir.name, ["n6"]) == ["n6"]
    p, made = jc.jobs[0]["params"], []
    assert convert.progress(p)[0] < 2

    def int8(job, out, ctl):
        made.append(1)
        convert.int8_path(out).write_bytes(b"int8")
        return "ok"
    monkeypatch.setattr(convert_worker, "run_int8", int8)
    monkeypatch.setattr(trained, "prepare", lambda job, out: None)
    monkeypatch.setattr(worker, "load_job", lambda: {**p, "compiler": "app.fit.n6", "arch_key": "k"})
    monkeypatch.setattr(worker, "listen", lambda: SimpleNamespace(pause_requested=lambda: False))
    monkeypatch.setattr(worker, "emit", lambda *a, **k: None)
    monkeypatch.setattr(n6, "compile", lambda *a: {"converts": True, "tool_args": f"--target stm32n6 {n6.ACCURACY_OPTION}"})
    convert_worker.main()
    assert len(made) == (stage != "compile") and not convert.int8_failed_path(fdir).is_file()
    assert deploy.building(jc, folder, mdir.name, ["n6"])[0]["step"] == "Built"


@pytest.mark.parametrize("family", ["yolox", "yoloxproto"])
@pytest.mark.parametrize("size,ae3", [("nano", False), ("tiny", True), ("s", True)])
def test_deploy_says_too_big_before_a_build(setup, family, size, ae3):
    """D219: the three sizes of both types: Tiny and Small never run in the AE3's 4.1 MB, all three fit the N6's room."""
    client, folder, _, mdir = setup
    r = models.read_recipe(mdir)
    from app.modeldefs import yolox, yoloxproto
    r["arch"] = (yolox if family == "yolox" else yoloxproto).arch(size, 256, ["urchin"])
    r["train"].update(trainer=family, model_type=f"{family}-{size}-conv")
    (mdir / "recipe.json").write_text(json.dumps(r))
    kind = "detector" if family == "yolox" else "instance"
    for device, big in (("ae3", ae3), ("n6", False)):
        html = client.get(f"/p/p/studio/deploy?device={device}&types={kind}&step=3").text
        assert ("Too big" in html) == big and f'id="dep-{mdir.name}"' in html, device
