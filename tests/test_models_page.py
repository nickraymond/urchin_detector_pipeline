"""S9 bite 4: the model list (/p/<name>/models) with a fake predictor (no torch): rows and status from the
files, Evaluate as a job, a stale eval called out (QE PR 121), notes, archive (hides, never removes)."""

import json

import pytest

from app.datasets import versions
from app.evaluate import listing
from app.evaluate import run as runs
from tests.dataset_fixtures import dive, fake_export
from tests.test_clips import wait_for
from tests.test_evaluate import FAKE, model
from tests.test_preview import make_project


@pytest.fixture
def page(tmp_path, monkeypatch):
    monkeypatch.setitem(runs.PREDICTORS, "fake", FAKE)
    client, folder = make_project(tmp_path, 1)
    fake_export(folder, dive("reef", 1, 8) + dive("cove", 2, 4) + dive("wall", 3, 3))
    assert versions.freeze(folder)["new"]
    return client, folder, tmp_path / "data"


def test_the_list_shows_every_model_with_its_status_from_the_files(page):
    client, folder, _ = page
    assert "No model yet." in client.get("/p/p/models").text
    assert 'href="/p/p/models"' in client.get("/p/p").text and 'href="/p/p/models"' in client.get("/p/p/train").text
    model(folder, "a")
    model(folder, "b", best=False)
    model(folder, "c", data="outside")
    html = client.get("/p/p/models").text
    assert html.index("m3-fake-c-32-c1") < html.index("m2-fake-b-32-c1") < html.index("m1-fake-a-32-c1")
    rows = {r["id"]: r for r in listing.rows(folder)}
    assert rows["m1-fake-a-32-c1"]["status"] == "trained" and rows["m1-fake-a-32-c1"]["bytes"] == 7
    assert rows["m2-fake-b-32-c1"]["status"] == "training" and rows["m2-fake-b-32-c1"]["bytes"] is None
    assert "Dataset 001" in html and "Urchinbot" in html and "0.0 MB" in html
    assert "by-time" not in html and 'class="ds-note"' not in client.get("/p/p/datasets").text   # 3 dives
    # Evaluate is offered for a trained model (D115: an outside one too, on its source's test split)
    assert html.count('/evaluate"') == 2 and 'action="/p/p/models/m1-fake-a-32-c1/evaluate"' in html
    assert "source&#39;s test split</button>" in html          # D115: the outside model, on Urchinbot's test split


def test_evaluate_from_the_list_then_a_changed_best_pt_makes_the_eval_stale(page):
    client, folder, _ = page
    mdir = model(folder, "a")
    r = client.post("/p/p/models/m1-fake-a-32-c1/evaluate", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/p/p/models#m1-fake-a-32-c1"
    assert wait_for(lambda: listing.row(folder, mdir.name)["status"] == "evaluated", 60)
    # QE 11 (PR 145): eval.json comes before the job ends; a second press while it still runs is refused as
    # "waiting or running", so wait for the job itself to be done
    assert wait_for(lambda: 'data-state="done"' in client.get("/p/p/live/evaluate").text, 60)
    html = client.get("/p/p/models").text
    assert "<div>purple urchin</div>" in html and ">Recall</th>" in html and ">stale<" not in html
    again = client.post("/p/p/models/m1-fake-a-32-c1/evaluate", follow_redirects=True).text
    assert "already evaluated on this test set" in again
    (mdir / "checkpoints" / "best.pt").write_bytes(b"newer weights")        # the run went on after the eval
    row = listing.row(folder, mdir.name)
    old_key = row["evals"][0]["key"]
    assert row["stale"] == [old_key]
    assert f'title="{old_key} scored other weights' in client.get("/p/p/models").text
    client.post("/p/p/models/m1-fake-a-32-c1/evaluate")                  # the newer weights get their own eval
    assert wait_for(lambda: len(listing.row(folder, mdir.name)["evals"]) == 2, 60)
    assert wait_for(lambda: 'data-state="done"' in client.get("/p/p/live/evaluate").text, 60)
    row = listing.row(folder, mdir.name)
    sha = versions.sha256_file(mdir / "checkpoints" / "best.pt")
    assert {e["key"] for e in row["evals"]} == {old_key, f"{old_key}-b{sha[:8]}"} and row["stale"] == []
    assert ">stale<" not in client.get("/p/p/models").text and row["evals"][0]["key"] == f"{old_key}-b{sha[:8]}"
    assert "already evaluated on this test set" in client.post(
        "/p/p/models/m1-fake-a-32-c1/evaluate", follow_redirects=True).text


def test_a_refused_evaluate_says_why(page):
    client, folder, _ = page
    model(folder, "a", trainer="other")
    html = client.post("/p/p/models/m1-fake-a-32-c1/evaluate", follow_redirects=True).text
    assert "No evaluation is built for trainer" in html
    assert "No model" in client.post("/p/p/models/m9-nope/evaluate", follow_redirects=True).text


def test_notes_and_archive(page):
    client, folder, _ = page
    mdir = model(folder, "a")
    model(folder, "b")
    client.post("/p/p/models/m1-fake-a-32-c1/notes", data={"notes": "  first try on Nick's frames  "})
    assert (mdir / "notes.txt").read_text() == "first try on Nick's frames\n"
    assert "first try on Nick&#39;s frames</textarea>" in client.get("/p/p/models").text
    long = client.post("/p/p/models/m1-fake-a-32-c1/notes", data={"notes": "x" * 2001}, follow_redirects=True).text
    assert "at most 2000 characters" in long and (mdir / "notes.txt").read_text() == "first try on Nick's frames\n"
    client.post("/p/p/models/m1-fake-a-32-c1/archive", data={"archive": "1"})
    html = client.get("/p/p/models").text
    assert "m1-fake-a-32-c1" not in html and "1 archived model hidden" in html and mdir.is_dir()
    shown = client.get("/p/p/models?archived=1").text
    assert 'class="rec archived" id="m1-fake-a-32-c1"' in shown and "Unarchive" in shown
    client.post("/p/p/models/m1-fake-a-32-c1/archive", data={"archive": "0"})
    assert "m1-fake-a-32-c1" in client.get("/p/p/models").text
    assert json.loads((mdir / "state.json").read_text()) == {"archived": False}


def test_converted_and_bench_tested_come_from_the_files(page):
    client, folder, data = page
    mdir = model(folder, "a")
    (mdir / "int8").mkdir()
    (mdir / "int8" / "model_int8.tflite").write_bytes(b"t")
    (mdir / "targets" / "n6").mkdir(parents=True)
    (mdir / "targets" / "n6" / "fit.json").write_text("{}")
    assert listing.row(folder, mdir.name, data)["status"] == "converted"
    run = {"fake": True, "outcome": "done", "models": [{"path": str(mdir / "int8" / "model_int8.tflite")}]}
    (data / "bench" / "r1").mkdir(parents=True)
    (data / "bench" / "r1" / "run.json").write_text(json.dumps(run))
    assert listing.row(folder, mdir.name, data)["status"] == "converted"       # a fake unit is not a bench test
    (data / "bench" / "r2").mkdir()
    (data / "bench" / "r2" / "run.json").write_text(json.dumps({**run, "fake": False, "outcome": "stopped: no_answer"}))
    assert listing.row(folder, mdir.name, data)["status"] == "converted"       # nor a stopped run
    (data / "bench" / "r3").mkdir()
    (data / "bench" / "r3" / "run.json").write_text(json.dumps({**run, "fake": False}))
    row = listing.row(folder, mdir.name, data)
    assert row["status"] == "bench tested" and row["bench_runs"] == ["r3"]
    assert "bench tested" in client.get("/p/p/models").text


def test_a_model_of_a_dataset_split_by_time_says_its_scores_may_read_high(tmp_path, monkeypatch):
    """Nick, 2026-12-08: fewer than 3 dives -> each video split by time, with a short note that scores may read a
    little high, on the Dataset row and by the model's scores."""
    monkeypatch.setitem(runs.PREDICTORS, "fake", FAKE)
    client, folder = make_project(tmp_path, 1)
    fake_export(folder, dive("reef", 1, 10))
    assert versions.freeze(folder)["new"]
    assert versions.list_versions(folder)[0]["grouped_by"] == "time in each video"
    page = client.get("/p/p/datasets").text
    assert 'class="ds-note"' in page and "Scores may read a little high" in page
    model(folder, "a")
    model(folder, "c", data="outside")
    html = client.get("/p/p/models").text
    assert html.count('class="hint by-time"') == 1 and "these scores may read a little high" in html
