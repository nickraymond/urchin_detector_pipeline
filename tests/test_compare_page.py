"""S9 bite 5c: the Compare page (/p/<name>/compare): pick models and a test set; per class the figures with their
intervals, one chart per figure, the pair verdicts, the differences, the leak and stale flags, "Evaluate on this test
set" through the real job, and the same frames side by side. Synthetic export, evals by hand or the fake predictor."""

import io
import json
import shutil
from urllib.parse import quote

import pytest
from PIL import Image

from app.datasets import versions
from app.evaluate import compare, metrics
from app.evaluate import run as runs
from tests.dataset_fixtures import dive, fake_export
from tests.test_clips import wait_for
from tests.test_eval_compare import SITES, boxes, write_eval
from tests.test_evaluate import FAKE, model
from tests.test_preview import make_project


@pytest.fixture
def page(tmp_path, monkeypatch):
    monkeypatch.setitem(runs.PREDICTORS, "fake", FAKE)
    client, folder = make_project(tmp_path, 1)
    fake_export(folder, [f for k, s in enumerate(SITES) for f in dive(s, k + 1, 12, urchins=4)])
    assert versions.freeze(folder)["new"]
    return client, folder, runs.test_frames(folder, 1, [1])


def test_no_eval_yet_says_what_to_do(page):
    client, folder, _ = page
    model(folder, "a")
    html = client.get("/p/p/compare").text
    assert "No model has been evaluated yet" in html
    assert 'href="/p/p/compare"' in client.get("/p/p/models").text


def test_two_models_side_by_side_with_figures_charts_verdicts_and_differences(page):
    client, folder, test = page
    a, b = model(folder, "a"), model(folder, "b", epochs=9)
    key = write_eval(folder, a, test, lambda i: boxes(4))
    write_eval(folder, b, test, lambda i: boxes(2) if i % 2 else boxes(4, false=1))
    html = client.get("/p/p/compare").text                     # defaults: the set with most models, all of them
    assert f"Test set {key}" in html and html.count('type="checkbox"') == 2 and html.count(" checked>") == 2
    assert "<code>train.epochs</code>" in html                 # D93: differences above the table
    assert html.count('<svg class="chart"') == len(compare.FIGURES)
    assert f"<strong>{a.name}</strong>: {a.name} is better" in html      # recall: a finds every urchin
    assert "the figure has no value for one of the models" in html      # no empty test frame here
    assert f"Version 1's test split: {len(test)} frames" in html
    # the same frames, where they disagree most first; the viewer's picture holds both models' overlays
    rows = compare.side_by_side(folder, compare.compare(folder, key, [a.name, b.name]))
    assert rows[0]["spread"] >= rows[-1]["spread"] and rows[0]["spread"] > 0
    src = json.loads(html.split('id="frame-list">')[1].split("</script>")[0])["frames"][0]["src"]
    r = client.get(src)
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    one = Image.open(io.BytesIO(client.get(f"/p/p/models/{a.name}/eval/{key}/frame/{quote(rows[0]['file'])}").content))
    both = Image.open(io.BytesIO(r.content))
    assert both.width > one.width
    bad = client.get(f"/p/p/compare/frame/{quote(rows[0]['file'])}?key={key}&m={a.name}:v9-000000000000")
    assert bad.status_code == 404


def test_flags_and_evaluate_on_this_test_set_through_the_job(page):
    client, folder, test = page
    a = model(folder, "a")
    key = write_eval(folder, a, test, lambda i: boxes(4))
    write_eval(folder, a, test, lambda i: boxes(4), key=f"{key}-b00000000", sha="1" * 64)   # an older stale one
    v2 = versions.root(folder) / "v2"                    # a version changed by hand: a v1 test frame trains there
    shutil.copytree(versions.root(folder) / "v1", v2)
    manifest = json.loads((v2 / "manifest.json").read_text())
    manifest["number"] = 2
    next(f for f in manifest["frames"] if f["file"] == test[0]["file"])["split"] = "train"
    (v2 / "manifest.json").write_text(json.dumps(manifest))
    b = model(folder, "b", dataset={"version": 2, "hash": "h2"})
    url = f"/p/p/compare?key={key}&m={a.name}&m={b.name}"
    html = client.get(url).text
    assert f"{b.name} trained on 1 frame of this test set" in html and "(stale" not in html
    assert "Evaluate on this test set" in html and "no eval" in html
    r = client.post(f"/p/p/models/{b.name}/evaluate", data={"test_set": key, "back_to": url}, follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == url
    assert wait_for(lambda: (runs.eval_dir(folder, b.name, key) / "eval.json").is_file(), 60)
    assert wait_for(lambda: 'data-state="done"' in client.get("/p/p/live/evaluate").text, 60)
    html = client.get(url).text
    assert "Evaluate on this test set" not in html and "(trained on test frames)" in html
    again = client.post(f"/p/p/models/{b.name}/evaluate", data={"test_set": key, "back_to": url}, follow_redirects=False)
    assert again.headers["location"].startswith(url + "&error=") and "already+evaluated" in again.headers["location"]
    assert metrics.RANK_FRAMES <= len(test)
    # QE PR 173 nit: a stale eval on the set is re-run on the same set from here (the model list re-runs its own)
    (b / "checkpoints" / "best.pt").write_bytes(b"weights resumed")
    html = client.get(url).text
    assert f"{b.name}'s eval on this test set scored older weights" in html and "Evaluate again on this test set" in html
