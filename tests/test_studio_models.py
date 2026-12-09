"""S12 bite 1 (D135): the plain-words Models list at /p/<name>/studio/models, from the model files (no torch)."""

import json

from app.studio import models as studio_models
from app.train import models
from tests.test_preview import make_project


def model(folder, hint, kind="detector", family="yolox", best=True, epochs=300, done=0, fits=()):
    recipe = {"arch": {"kind": kind, "family": family, "classes": ["purple urchin"]},
              "train": {"trainer": "fake", "model_type": f"{family}-nano", "dataset": {"version": 2, "hash": "h"},
                        "class_ids": [1], "tile": 256, "epochs": epochs, "val_every": 1}}
    mdir = models.create(folder, f"{hint}-256-c1", recipe)
    if best:
        (mdir / "checkpoints").mkdir(exist_ok=True)
        (mdir / "checkpoints" / "best.pt").write_bytes(b"weights")
    for i in range(done):
        with open(mdir / "train.jsonl", "a") as f:
            f.write(json.dumps({"epoch": i + 1}) + "\n")
    for cam, ok in fits:
        t = mdir / "fit" / "yolox-256" / "targets" / cam
        t.mkdir(parents=True, exist_ok=True)
        (t / "fit.json").write_text(json.dumps({"converts": ok, "input": [256, 256]}))
    return mdir


def test_rows_name_type_status_and_devices_in_plain_words(tmp_path):
    _, folder = make_project(tmp_path, 1)
    model(folder, "a", fits=[("pi", True), ("n6", True), ("ae3", False)])
    model(folder, "b", kind="instance", family="yoloxproto")
    model(folder, "c", best=False, epochs=300, done=120)
    model(folder, "d", kind="detector", family="rfdetr")
    rows = studio_models.rows(folder)
    assert [r["name"] for r in rows] == ["d-003", "d-002", "s-001", "d-001"]     # newest first, stable names
    by = {r["name"]: r for r in rows}
    assert by["d-001"]["built"] == ["Pi Zero 2W", "N6"] and by["d-001"]["set"] == "Version 2"
    assert by["d-001"]["deployable"] and by["s-001"]["deployable"] and by["s-001"]["type"] == "Instance segmentation"
    assert by["d-002"]["status"] == "Training 40 %" and not by["d-002"]["deployable"]
    assert by["d-003"]["status"] == "Trained" and not by["d-003"]["deployable"]          # RF-DETR: laptop only


def test_the_page_and_the_rail(tmp_path):
    client, folder = make_project(tmp_path, 1)
    html = client.get("/p/p/studio/models").text
    assert "No model yet." in html and "Train new" in html
    model(folder, "a")
    html = client.get("/p/p/studio/models").text
    body = html.split("<tbody>")[-1].split("</tbody>")[0]
    assert "d-001" in html and ">Deploy</a>" not in body and ">Trained<" in body     # round 4: a Status column
    assert 'href="/p/p/studio/models" class="on"' in html and "Advanced" in html
    assert 'href="/p/p/models"' in client.get("/p/p").text        # the engineering pages stay reachable
