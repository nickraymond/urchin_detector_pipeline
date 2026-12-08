"""S12 bite 4 (D136): Deploy (a trained model -> devices) and Building, with a fake job queue and fit files written
by hand (no compiler, no torch)."""

import json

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


def test_deploy_and_building_pages(setup):
    client, folder, _, mdir = setup
    html = client.get("/p/p/studio/deploy").text
    assert "Detection 1" in html and "OpenMV N6" in html and "Raspberry Pi Zero 2W" in html and "not timed yet" in html
    assert 'href="/p/p/studio/deploy" class="on"' in html and ">Build</button>" in html
    assert f'/studio/deploy?model={mdir.name}' in client.get("/p/p/studio/models").text
    assert "Pick+a+trained+model" in client.post("/p/p/studio/deploy", data={"model": "m9"},
                                                 follow_redirects=False).headers["location"]
    assert "Pick+at+least+one+device" in client.post("/p/p/studio/deploy", data={"model": mdir.name},
                                                     follow_redirects=False).headers["location"]
    fdir = trained.fit_folder(mdir, deploy.arch(folder, mdir.name))
    t = convert.fit_path(fdir, "n6")
    t.parent.mkdir(parents=True)
    t.write_text(json.dumps({"converts": True}))
    where = client.post("/p/p/studio/deploy", data={"model": mdir.name, "devices": ["n6"]},
                        follow_redirects=False).headers["location"]
    assert where == f"/p/p/studio/building?model={mdir.name}&devices=n6"
    html = client.get(where).text
    assert "OpenMV N6" in html and ">Built<" in html and ">Install</a>" in html and "2 of 2" in html
