"""S9 bite 3: the per-frame view of one eval (app/evaluate/frames.py, /p/<name>/models/<id>/eval/<key>): every test
frame with its true and predicted boxes, worst first, in the large viewer. An eval written by hand (no job, no torch)."""

import io
import json

import numpy as np
import pytest
from PIL import Image

from app.datasets import versions
from app.evaluate import frames as ef
from app.evaluate import run as runs
from tests.dataset_fixtures import dive, fake_export
from tests.test_evaluate import model
from tests.test_preview import make_project

TRUE = [[1, 4, 4, 5, 5, 0.9], [1, 10, 4, 5, 5, 0.9]]     # the fixture's two urchins per frame, found exactly


@pytest.fixture
def ev(tmp_path):
    client, folder = make_project(tmp_path, 1)
    fake_export(folder, dive("reef", 1, 8) + dive("cove", 2, 4) + dive("wall", 3, 3))
    assert versions.freeze(folder)["new"]
    mdir = model(folder, "a")
    test = runs.test_frames(folder, 1, [1])
    assert len(test) >= 3
    key = f"v1-{runs.test_hash(test, [1])}"
    out = runs.eval_dir(folder, mdir.name, key)
    out.mkdir(parents=True)
    boxes = {f["file"]: TRUE for f in test}
    boxes[test[0]["file"]] = [[1, 4, 4, 5, 5, 0.9]]                                  # one missed
    boxes[test[1]["file"]] = TRUE + [[1, 30, 20, 6, 6, 0.8], [1, 40, 30, 6, 6, 0.7],  # three false
                                     [1, 50, 10, 6, 6, 0.6], [1, 50, 30, 6, 6, 0.1]]  # (and one under 0.3)
    (out / "predictions.jsonl").write_text("".join(json.dumps({"file": f, "boxes": b}) + "\n" for f, b in boxes.items()))
    (out / "eval.json").write_text(json.dumps({"version": 1, "class_ids": [1], "threshold": 0.3, "frames": len(test)}))
    return client, folder, mdir.name, key, test


def test_rows_are_worst_first_with_missed_and_false_boxes(ev):
    _, folder, mid, key, test = ev
    rows = ef.rows(ef.load(folder, mid, key))
    assert [r["file"] for r in rows[:2]] == [test[1]["file"], test[0]["file"]]
    assert (rows[0]["count_error"], rows[0]["missed"], rows[0]["false"]) == (3, 0, 3)
    assert (rows[1]["count_error"], rows[1]["missed"], rows[1]["false"]) == (1, 1, 0)
    assert rows[0]["classes"] == [{"name": "purple urchin", "true": 2, "pred": 5, "found": 2}]
    assert all(r["count_error"] == r["wrong"] == 0 for r in rows[2:])
    by_name = ef.rows(ef.load(folder, mid, key), "file")
    assert [r["file"] for r in by_name] == sorted(f["file"] for f in test)


def test_the_page_lists_the_frames_in_order_and_feeds_the_viewer(ev):
    client, _, mid, key, test = ev
    assert f'data-frames="/p/p/models/{mid}/frames.json"' in client.get("/p/p/models").text
    html = client.get(f"/p/p/models/{mid}/eval/{key}").text
    assert html.index(test[1]["file"]) < html.index(test[0]["file"]) and 'id="frame-grid"' in html
    listed = json.loads(html.split('id="frame-list">')[1].split("</script>")[0])
    assert [f["file"] for f in listed["frames"]][:2] == [test[1]["file"], test[0]["file"]]
    assert listed["frames"][0]["src"] == f"/p/p/models/{mid}/eval/{key}/frame/{test[1]['file']}"
    assert "count error 3 · missed 0 · false 3" in listed["frames"][0]["caption"]
    assert "viewer.js" in html and 'data-i="0"' in html
    assert 'value="wrong" selected' in client.get(f"/p/p/models/{mid}/eval/{key}?sort=wrong").text


def test_a_models_row_opens_its_test_frames_worst_first(ev):
    """Nick, 2026-12-08: a row on Models (all scores) opens the test frames that scored it in the viewer."""
    client, folder, mid, key, test = ev
    got = client.get(f"/p/p/models/{mid}/frames.json").json()
    assert got["key"] == key
    assert [f["file"] for f in got["frames"]][:2] == [test[1]["file"], test[0]["file"]]
    assert got["frames"][0]["src"] == f"/p/p/models/{mid}/eval/{key}/frame/{test[1]['file']}"
    assert "count error 3 · missed 0 · false 3" in got["frames"][0]["caption"]
    assert client.get(f"/p/p/models/{mid}/eval/{key}/frame/{test[1]['file']}").status_code == 200
    assert "No model" in client.get("/p/p/models/nope/frames.json").json()["why"]


def test_the_models_record_groups_by_type_with_one_item_per_column(ev):
    client, folder, mid, key, test = ev
    html = client.get("/p/p/models").text
    assert 'id="type-detector"' in html and "Object detection" in html
    head = html.split('id="models-detector"')[1].split("</thead>")[0]
    cols = [c.split(">")[-1] for c in head.split("</th>")[:-1]]
    assert cols[:7] == ["ID", "Name", "Date", "Type", "Size", "Tile", "Dataset"]
    assert "DONE" not in html and "/Volumes/" not in html
    assert 'class="more"' in html and ">Evaluate<" in html and ">Archive<" in html


def test_the_overlay_draws_missed_true_boxes_red_and_false_predictions_cyan(ev):
    client, _, mid, key, test = ev
    r = client.get(f"/p/p/models/{mid}/eval/{key}/frame/{test[0]['file']}")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    im = np.asarray(Image.open(io.BytesIO(r.content)).convert("RGB")).astype(int)
    assert im.shape == (48, 64, 3)
    missed = im[4:6, 11:14].reshape(-1, 3).mean(0)            # top edge of the second urchin's box (missed)
    assert missed[0] > missed[1] + 60 and missed[0] > missed[2] + 60
    im = np.asarray(Image.open(io.BytesIO(client.get(
        f"/p/p/models/{mid}/eval/{key}/frame/{test[1]['file']}").content)).convert("RGB")).astype(int)
    false = im[20:22, 31:35].reshape(-1, 3).mean(0)           # top edge of a false prediction
    assert false[2] > false[0] + 60 and false[1] > false[0] + 60


def test_refusals_say_why(ev):
    client, folder, mid, key, test = ev
    assert client.get(f"/p/p/models/{mid}/eval/{key}/frame/not-a-test-frame.png").status_code == 404
    for bad in ("v1-zzz", "..", "v1-..%2F..%2Fx"):          # not a key of run.params: never a folder name
        r = client.get(f"/p/p/models/{mid}/eval/{bad}", follow_redirects=True)
        assert r.status_code == 404 or "is not an eval of this app" in r.text
    r = client.get(f"/p/p/models/{mid}/eval/{key}-w1920", follow_redirects=True).text
    assert "has no finished eval" in r
    assert "No model" in client.get(f"/p/p/models/nope/eval/{key}", follow_redirects=True).text
    other = runs.eval_dir(folder, mid, "v1-000000000000")    # its test set is not today's
    other.mkdir()
    (other / "eval.json").write_text(json.dumps({"version": 1, "class_ids": [1], "threshold": 0.3}))
    assert "no longer the one" in client.get(f"/p/p/models/{mid}/eval/v1-000000000000", follow_redirects=True).text
