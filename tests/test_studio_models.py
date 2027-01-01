"""S12 bite 1 (D135): the plain-words Models list at /p/<name>/studio/models, from the model files (no torch)."""

import json

from app.studio import models as studio_models
from app.train import models
from tests.test_preview import make_project


def model(folder, hint, kind="detector", family="yolox", best=True, epochs=300, done=0, fits=(), size=None):
    recipe = {"arch": {"kind": kind, "family": family, "classes": ["purple urchin"], **({"size": size} if size else {})},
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
    assert 'href="/p/p/studio/new" class="on"' in html and "Advanced" in html      # v2: Train lights for these pages
    adv = client.get("/p/p/advanced").text                        # the engineering pages stay reachable
    assert all(f'href="/p/p{h}"' in adv for h in ("/models", "/studio/models", "/studio/new"))


def test_architecture_and_size_columns_on_models_and_deploy(tmp_path):
    """Nick, 2026-12-09: Architecture ("YOLOX") and Size ("Tiny") right after Name, on Models and on Deploy, both types;
    Deploy's file size column is now "File" so the two sizes are not confused."""
    from app.modeldefs import yolox, yoloxproto
    client, folder = make_project(tmp_path, 1)
    for arch, mt in ((yolox.arch("tiny", 256, ["purple urchin"]), "yolox-tiny-conv"),
                     (yoloxproto.arch("nano", 256, ["purple urchin"]), "yoloxproto-nano-conv")):
        mdir = models.create(folder, f"{mt}-256-c1", {"arch": arch, "train": {
            "trainer": "yolox", "model_type": mt, "tile": 256, "epochs": 2, "dataset": {"version": 1, "hash": "h"},
            "class_ids": [1], "eval_scale": {"factor": 1.0}}})
        (mdir / "checkpoints").mkdir(exist_ok=True)
        (mdir / "checkpoints" / "best.pt").write_bytes(b"weights")
    model(folder, "c", family="rfdetr")
    by = {r["name"]: r for r in studio_models.rows(folder)}
    assert [(by[n]["arch"], by[n]["arch_size"]) for n in ("d-001", "s-001", "d-002")] == \
        [("YOLOX", "Tiny"), ("YOLOX", "Nano"), ("RF-DETR", "—")]
    flat = " ".join(client.get("/p/p/studio/models").text.split())
    assert flat.count("<th>ID</th><th>Name</th><th>Archi&shy;tecture</th><th>Size</th><th>Date</th>") == 2   # both types
    assert '<td title="yolox-tiny-conv">YOLOX</td><td>Tiny</td>' in flat
    flat = " ".join(client.get("/p/p/studio/deploy?device=n6&step=3").text.split())
    assert flat.count("<th>Name</th><th>Architecture</th><th>Size</th><th>Date</th>") == 2
    assert '<td title="yoloxproto-nano-conv">YOLOX</td><td>Nano</td>' in flat
    assert 'title="The model file on the device">File</th>' in flat
