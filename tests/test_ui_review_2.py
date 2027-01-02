"""UI review 2 (Nick, 2026-12-08): the two model types in their own blocks, scores filled in without a button, one
Deploy page per device with the space bar, and model names in the Jobs table. Fake files and a fake job queue only."""

import hashlib
import json
import time

from app.studio import deploy, score
from app.studio import models as studio_models
from app.web import job_columns
from tests.test_preview import make_project
from tests.test_studio_deploy import FakeJobs
from tests.test_studio_models import model


def scored(folder, mdir, map50, mask=None, key="e1"):
    """An own eval of today's weights: listing marks it own and not stale."""
    e = mdir / "eval" / key
    e.mkdir(parents=True)
    m = {"classes": {"1": {"ap50": {"value": map50, "interval": [map50 - 0.05, map50 + 0.05]},
                           "precision": {"value": 0.7}, "recall": {"value": 0.6}}}}
    if mask is not None:
        m["masks"] = {"classes": {"1": {"mask_ap50": {"value": mask}}}}
    (e / "metrics.json").write_text(json.dumps(m))
    sha = hashlib.sha256((mdir / "checkpoints" / "best.pt").read_bytes()).hexdigest()
    (e / "eval.json").write_text(json.dumps({"version": 2, "weights_sha256": sha, "ended": "2026-12-08T10:00",
                                             "frames": 13}))


def row(name, kind, h, status="Trained", mid=None):
    s = {"mask_map50": h} if kind == "instance" else {"map50": h}
    return {"id": mid or name, "name": name, "kind": kind, "status": status, "scores": s if h is not None else {}}


def test_sections_split_the_types_and_rank_against_older_models():
    rows = [row("D3", "detector", 0.17), row("S1", "instance", 0.84), row("D2", "detector", None),
            row("D1", "detector", 0.83), row("D0", "detector", 0.5, status="Stopped")]          # newest first
    det, ins = studio_models.sections(rows)
    assert (det["kind"], ins["kind"]) == ("detector", "instance") and det["title"] == "Object detection"
    assert [r["name"] for r in det["rows"]] == ["D3", "D2", "D1"] and det["hidden"] == 1 and det["count"] == 4
    assert det["best"]["name"] == "D1" and [r["name"] for r in ins["rows"]] == ["S1"]
    by = {r["name"]: r for r in rows}
    assert round(by["D3"]["delta"], 2) == -0.66 and by["D1"]["delta"] is not None and by["D0"]["delta"] is None
    det, _ = studio_models.sections(rows, sort="score", stopped=True)
    assert [r["name"] for r in det["rows"]] == ["D1", "D0", "D3", "D2"] and det["hidden"] == 0     # unscored last


def test_a_segmenter_without_a_mask_score_is_not_ranked_by_its_boxes(tmp_path):
    """D228: its test set has no outlines. The page shows a dash, not its box score or 0."""
    client, folder = make_project(tmp_path, 1)
    scored(folder, model(folder, "a", kind="instance", family="yoloxproto"), 0.80, mask=0.40)
    b = model(folder, "b", kind="instance", family="yoloxproto")
    scored(folder, b, 0.95)
    m = json.loads((b / "eval" / "e1" / "metrics.json").read_text())
    m["masks"] = {"classes": {"1": {"mask_ap50": {"value": None, "interval": None}}}}
    (b / "eval" / "e1" / "metrics.json").write_text(json.dumps(m))
    ins = studio_models.sections(studio_models.rows(folder), sort="score")[1]
    assert [studio_models.headline(r) for r in ins["rows"]] == [0.40, None] and ins["best"]["id"] != b.name
    html = client.get("/p/p/studio/models").text
    assert "—" in html[html.index(f'<tr id="{b.name}"'):].split("</tr>")[0] and "0.95" not in html


def test_an_empty_type_still_gets_its_block():
    blocks = studio_models.sections([row("D1", "detector", 0.8)])
    assert [(b["kind"], b["count"]) for b in blocks] == [("detector", 1), ("instance", 0)]


def test_names_stay_put_and_reach_the_jobs_table(tmp_path):
    _, folder = make_project(tmp_path, 1)
    a = model(folder, "a")
    b = model(folder, "b", kind="instance", family="yoloxproto")
    c = model(folder, "c")
    assert studio_models.names(folder) == {a.name: "d-001", b.name: "s-001", c.name: "d-002"}
    item = job_columns.columns({"params": {"model_dir": str(c)}, "message": ""})["item"]
    assert item == "d-002"
    path = str(a / "fit" / "yolox-256" / "targets" / "n6" / "model_int8.tflite")
    assert job_columns.short_item(path) == "d-001 · n6"


def test_scores_and_the_page_show_each_type_in_its_block(tmp_path):
    client, folder = make_project(tmp_path, 1)
    d = model(folder, "a")
    s = model(folder, "b", kind="instance", family="yoloxproto")
    scored(folder, d, 0.83)
    scored(folder, s, 0.80, mask=0.84)
    rows = {r["name"]: r for r in studio_models.rows(folder)}
    assert round(rows["d-001"]["scores"]["map50"], 2) == 0.83 and rows["d-001"]["scores"]["map50_ci"]
    assert rows["s-001"]["scores"]["mask_map50"] == 0.84 and studio_models.headline(rows["s-001"]) == 0.84
    html = client.get("/p/p/studio/models").text
    assert 'id="type-detector"' in html and 'id="type-instance"' in html and "Mask mAP50" in html
    assert "0.83" in html and "±0.05" in html and ">Best<" not in html and "Dataset 002" in html
    html = client.get("/p/p/studio/models?sort=score").text
    assert 'class="on">mAP50' in html


def test_queue_scores_the_newest_unscored_model_once(monkeypatch):
    jc = FakeJobs()
    rows = [{"id": "m3", "status": "Trained", "deployable": True, "scores": {}},
            {"id": "m2", "status": "Trained", "deployable": True, "scores": {}}]
    jc.jobs = [{"id": 9, "kind": "evaluate", "params": {"model_id": "m3"}, "state": "failed", "project": "/f"}]
    calls = []

    class Cfg:
        outside_data_dir = None
        tools_dir = "/t"

    monkeypatch.setattr(score.eval_runs, "params", lambda folder, mid, outside_dir=None: {"model_id": mid})
    monkeypatch.setattr(score.eval_runs, "prepare", lambda p: calls.append(p["model_id"]))
    from pathlib import Path
    assert score.queue(Cfg, jc, Path("/f"), rows) == "m2"           # m3's last evaluation failed: not retried
    jc.jobs[0]["project"] = "/f"
    assert score.scoring(jc, Path("/f")) == {"m2"}
    assert score.queue(Cfg, jc, Path("/f"), rows) == ""             # one at a time
    assert calls == ["m2"]


def test_sizes_estimate_from_a_built_model_of_the_same_architecture(tmp_path, monkeypatch):
    _, folder = make_project(tmp_path, 1)
    from tests.test_studio_deploy import trained_model
    from app.fit import convert, trained
    a, b = trained_model(folder), trained_model(folder)
    fdir = trained.fit_folder(a, deploy.arch(folder, a.name))
    t = convert.fit_path(fdir, "n6")
    t.parent.mkdir(parents=True)
    key = __import__("app.modeldefs", fromlist=["arch_key"]).arch_key(deploy.arch(folder, a.name))
    t.write_text(json.dumps({"converts": True, "file_bytes": 900_000, "arch_key": key,
                             "limit_bytes": 25165824, "limit_source": "model area"}))
    got = deploy.sizes(folder, [a.name, b.name], "n6")
    assert got[a.name] == {"bytes": 900_000, "estimated": False}
    assert got[b.name] == {"bytes": 900_000, "estimated": True} and got["_limit"]["bytes"] == 25165824
    # D219: no such model built for this device yet: the size measured for its family and size; none for an unknown one
    r = json.loads((b / "recipe.json").read_text())["arch"]
    known = deploy.BUILT_BYTES[(r["family"], r["size"])]["pi"]
    assert deploy.sizes(folder, [b.name], "pi")[b.name] == {"bytes": known, "estimated": True}
    monkeypatch.setattr(deploy, "BUILT_BYTES", {})
    assert deploy.sizes(folder, [b.name], "pi")[b.name] == {"bytes": None}


def test_one_deploy_page_and_the_old_pages_redirect(tmp_path):
    client, folder = make_project(tmp_path, 1)
    from tests.test_studio_deploy import trained_model
    mdir = trained_model(folder)
    html = client.get("/p/p/studio/deploy?device=ae3&step=3").text            # D149: step 3 of the walkthrough
    assert 'id="deploy-detector"' in html and 'id="space"' in html and 'id="models-next"' in html
    assert "OpenMV AE3" in html and mdir.name in html
    for old in ("building", "station"):
        r = client.get(f"/p/p/studio/{old}?model={mdir.name}", follow_redirects=False)
        assert r.status_code in (302, 303, 307) and "/studio/deploy" in r.headers["location"]
    r = client.post("/p/p/studio/deploy", data={"device": "ae3"}, follow_redirects=False)
    assert "device=ae3" in r.headers["location"]


def test_ids_are_given_once_and_names_are_optional(tmp_path):
    """Nick, 2026-12-08: d-001 / s-001 IDs that never change; a person's own name shows beside the ID."""
    from app.studio import ids
    client, folder = make_project(tmp_path, 1)
    a = model(folder, "a")
    b = model(folder, "b", kind="instance", family="yoloxproto")
    assert {k: v["id"] for k, v in ids.ensure(folder).items()} == {a.name: "d-001", b.name: "s-001"}
    import shutil
    shutil.rmtree(a)                                        # a model gone: the others keep their IDs, none reused
    c = model(folder, "c")
    got = {k: v["id"] for k, v in ids.ensure(folder).items()}
    assert got[b.name] == "s-001" and got[c.name] == "d-002"
    r = client.post("/p/p/studio/name", data={"model": c.name, "name": "  kelp  test ", "back": "/p/p/studio/models"},
                    follow_redirects=False)
    assert r.headers["location"] == "/p/p/studio/models" and ids.ensure(folder)[c.name]["name"] == "kelp test"
    html = client.get("/p/p/studio/models").text
    assert ">d-002<" in html and 'value="kelp test"' in html
    assert "at+most+40" in client.post("/p/p/studio/name", data={"model": c.name, "name": "x" * 41},
                                       follow_redirects=False).headers["location"]
    assert ids.sort_key("d-010") > ids.sort_key("d-002") and ids.dataset_code(1) == "Dataset 001"


def test_delete_and_restart_take_only_a_stopped_run(tmp_path):
    """Nick, 2026-12-08: a stopped run's ⋯ menu has Restart and Delete (Delete hides it, archive); a trained model
    is neither deleted nor restarted from there. The menu itself is checked on the review copy (no cancelled job here)."""
    from app.evaluate import listing
    client, folder = make_project(tmp_path, 1)
    b = model(folder, "b")
    for what in ("delete", "restart"):
        r = client.post(f"/p/p/studio/{what}", data={"model": b.name}, follow_redirects=False)
        assert "Only+a+stopped" in r.headers["location"] and not listing.archived(b)
    assert len(__import__("app.train.models", fromlist=["list_ids"]).list_ids(folder)) == 1


def test_a_table_action_keeps_the_view(tmp_path):
    """Nick, 2026-12-08: deleting a stopped run with stopped runs shown must not fold them away; every action in the
    table comes back to the page as it was (sort, stopped), errors included."""
    client, folder = make_project(tmp_path, 1)
    b = model(folder, "b")
    html = client.get("/p/p/studio/models?sort=score&stopped=1").text
    assert 'name="back" value="/p/p/studio/models?sort=score&amp;stopped=1"' in html
    for what in ("delete", "restart"):
        r = client.post(f"/p/p/studio/{what}", data={"model": b.name, "back": "/p/p/studio/models?sort=score&stopped=1"},
                        follow_redirects=False)
        assert r.headers["location"].startswith("/p/p/studio/models?sort=score&stopped=1&error=")
    r = client.post("/p/p/studio/name", data={"model": b.name, "name": "x", "back": "/p/p/studio/models?stopped=1"},
                    follow_redirects=False)
    assert r.headers["location"] == "/p/p/studio/models?stopped=1"
    r = client.post("/p/p/studio/delete", data={"model": b.name, "back": "https://elsewhere.example/"},
                    follow_redirects=False)
    assert r.headers["location"].startswith("/p/p/studio/models?error=")         # never off this project


def test_validation_frames_open_in_the_viewer(tmp_path):
    """Nick, 2026-12-08: a validation frame opens full screen with previous / next and zoom (viewer.js)."""
    client, folder = make_project(tmp_path, 1)
    html = client.get("/p/p/train").text
    assert 'id="viewer"' in html and 'id="frame-list"' in html and html.index("viewer.js") < html.index("train.js")
    js = client.get("/static/train.js").text
    assert "window.openViewer(list, n)" in js
    css = client.get("/static/style.css").text
    assert "table.studio-models td, table.studio-models th { white-space: nowrap; }" in css


def test_a_finished_training_run_is_scored_at_once(tmp_path, monkeypatch):
    """QE on PR 290 (03b4520): the end of a training run queues its score, not only a page load."""
    from app import config
    from tests.test_studio_deploy import trained_model
    client, folder = make_project(tmp_path, 1)
    cfg = config.load(folder.parents[2] / "config.local.toml")
    mdir = trained_model(folder)
    jc = FakeJobs()
    seen = []
    monkeypatch.setattr(score, "queue", lambda cfg_, jc_, f, rows: seen.append((f, [r["id"] for r in rows])) or "x")
    assert score.after_train(cfg, jc, {"kind": "convert", "project": str(folder)}) == ""
    assert score.after_train(cfg, jc, {"kind": "train", "project": str(folder)}) == "x"
    assert seen == [(folder, [mdir.name])]
    assert score.after_train(cfg, jc, {"kind": "evaluate", "project": str(folder)}) == "x"      # several in a row: the next one (D272)


def test_an_open_page_and_the_end_of_a_job_never_score_a_model_twice(tmp_path, monkeypatch):
    """QC on PR 401: both saw nothing under way, and both submitted."""
    from types import SimpleNamespace
    from concurrent.futures import ThreadPoolExecutor
    jobs = []

    class Jobs:
        def list(self):
            return list(jobs)

        def submit(self, kind, p, project):
            jobs.insert(0, {"kind": kind, "project": project, "state": "queued", "params": p})

    def params(folder, mid, outside_dir=None):
        time.sleep(.2)
        return {"model_id": mid}
    monkeypatch.setattr(score.eval_runs, "params", params)
    monkeypatch.setattr(score.eval_runs, "prepare", lambda p: None)
    cfg = SimpleNamespace(outside_data_dir=None, tools_dir=tmp_path)
    rows = [{"id": "m1", "status": "Trained", "deployable": True}]
    with ThreadPoolExecutor(4) as pool:
        got = list(pool.map(lambda _: score.queue(cfg, Jobs(), tmp_path, rows), range(4)))
    assert sorted(got) == ["", "", "", "m1"] and len(jobs) == 1


def test_the_runner_calls_its_done_hooks_and_survives_a_bad_one(tmp_path):
    from app.jobctl.runner import Runner
    from app.jobctl.store import Store
    store = Store(tmp_path / "jobs.sqlite")
    jid = store.add("train", {}, project="p")
    r = Runner(store, tmp_path, {})
    got = []
    r.on_done += [lambda job: 1 / 0, lambda job: got.append(job["id"])]
    r._finish(jid, "done", 0, None, "ok", 1)
    assert got == [jid] and store.get(jid)["state"] == "done"
    ended = []
    r.on_end += [lambda job: 1 / 0, lambda job: ended.append(job["state"])]
    for last, code, want in (("done", 0, None), ("error", 1, None), (None, 0, "cancel"), ("paused", 0, "pause")):
        r._finish(jid, last, code, want, "ok", 1)
    assert ended == ["done", "error"] and got == [jid, jid]          # after an error too, never after Cancel or Pause


def test_an_urchinbot_run_shows_on_this_projects_models_list(tmp_path, monkeypatch):
    """QE on PR 290 (03b4520): Train new lands on this Models list; a run made in the Urchinbot project shows there."""
    from app.studio import train as studio_train
    from tests.test_studio_models import model as make_model
    client, folder = make_project(tmp_path, 1)
    other = folder.parent / "urchinbot_pretrain"
    other.mkdir()
    (other / "project.json").write_text("{}")
    make_model(other, "m1-yolox")
    monkeypatch.setattr(studio_train, "urchinbot", lambda f: {"folder": other, "value": "outside:urchinbot_pretrain:2"})
    html = client.get("/p/p/studio/models").text
    assert "Urchinbot pre-training" in html and 'id="studio-models-pretrain"' in html
    block = html.split('id="studio-models-pretrain"')[1]
    assert "d-001" in block and 'action="/p/p/studio/name"' not in block


def test_the_rail_after_the_sidebar_fixes(tmp_path):
    """Nick, 2026-12-08: Advanced pages light up in the rail; Export is a step of Dataset (no rail entry); the rail
    label is the page title; Jobs opened from a project keeps the project's rail."""
    from tests.test_preview import make_project
    client, _ = make_project(tmp_path, 1)

    def on(html):
        return [a.split("</b>")[1].split("</a>")[0] for a in html.split('class="rail"')[1].split("</nav>")[0]
                .split("<a ")[1:] if 'class="on"' in a]
    # v2 (AN rail, D182): Annotate, Train, Deploy; Deploy is the walkthrough (D149)
    train, deploy = client.get("/p/p/train").text, client.get("/p/p/studio/deploy").text
    assert on(train) == ["Train"] and on(deploy) == ["Deploy"] and "<b>04</b>Deploy" in deploy
    jobs = client.get("/jobs?p=p").text
    assert 'aria-label="Project steps"' in jobs and on(jobs) == ["Jobs"] and 'href="/jobs?p=p"' in jobs
    assert 'aria-label="Workspace"' in client.get("/jobs").text and 'aria-label="Workspace"' in client.get("/jobs?p=nope").text
