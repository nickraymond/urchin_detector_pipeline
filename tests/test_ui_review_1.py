"""UI review 1 (Nick, 2026-12-08): the Jobs table's columns and Train new's example picture. Synthetic images only."""

import io

from PIL import Image

from app.studio import example
from app.web import job_columns


def test_a_bench_jobs_message_becomes_item_and_result():
    c = job_columns.columns({"message": "projects/r/models/m2-yolox-nano-relu6-conv-256-c1/fit/x/targets/n6/model_int8: "
                                        "median 10.65 ms over 3 windows", "params": {"run_id": "20261207-194838-card15"}})
    assert (c["item"], c["result"], c["files"]) == ("m2 · n6", "median 10.65 ms over 3 windows", "20261207-194838-card15")


def test_a_score_jobs_message_splits_images_and_files():
    c = job_columns.columns({"message": "scored 10 of 10 model × image runs (r v1 test split (your own frames)); "
                                        "results in /data/bench/20261207-194838-card15/score.json",
                             "params": {"run_id": "20261207-194838-card15"}})
    assert c["result"] == "scored 10 of 10 model × image runs" and c["images"] == "r v1 test split"
    assert c["files"] == "20261207-194838-card15/score.json" and c["files_full"].startswith("/data/")
    assert c["item"] == "card15" and job_columns.when("2026-12-07T21:30:31") == "12-07 21:30"


def test_an_unknown_message_stays_the_result():
    assert job_columns.columns({"message": "waiting"})["result"] == "waiting"


def test_the_example_is_cropped_close_and_drawn_both_ways(tmp_path):
    p = tmp_path / "f.jpg"
    Image.new("RGB", (1920, 1080), (40, 90, 110)).save(p)
    frame = {"image": str(p), "width": 1920, "height": 1080, "names": {1: "purple urchin", 3: "sea star"},
             "boxes": [[1, 900, 500, 120, 110], [3, 1050, 520, 90, 80], [1, 100, 100, 40, 40]],
             "polygons": [[[900, 500, 1020, 500, 1020, 610, 900, 610]], [[1050, 520, 1140, 520, 1095, 600]], []]}
    frame["crop"] = example._crop(frame)
    left, top, right, bottom = frame["crop"]
    assert right - left < 600 and left <= 900 and right >= 1140          # zoomed in on the two close animals
    assert abs((right - left) / (bottom - top) - 5 / 3) < 0.01
    for kind in ("boxes", "outlines"):
        im = Image.open(io.BytesIO(example.render(frame, kind)))
        assert im.size == (example.OUT_W, example.OUT_H)
    assert [c["name"] for c in example.legend(frame)] == ["purple urchin", "sea star"]
    assert example.legend(frame)[0]["colour"] == "#e0218a"


def test_a_cancelled_or_waiting_training_never_reads_trained():
    from app.studio import models as sm
    row = {"status": "Trained", "css": "done", "deployable": True}
    mins = lambda s: f"{s // 60} min"
    assert sm.progress(row, {"state": "cancelled", "percent": 27.7}, mins)["status"] == "Stopped"
    assert not sm.progress(row, {"state": "cancelled"}, mins)["deployable"]
    assert sm.progress(row, {"state": "queued"}, mins)["status"] == "Queued"
    assert sm.progress(row, {"state": "running", "percent": 4, "eta_s": 720}, mins)["left"] == "~12 min"
    assert sm.progress(row, {"state": "done"}, mins) == {"job": None, "left": ""}


def test_a_convert_and_a_train_job_fill_item_and_files():
    c = job_columns.columns({"message": "", "params": {"camera": "ae3", "folder": "/d/projects/r/models/m2-yolox-x/fit/y"}})
    assert c["item"] == "m2 · ae3" and c["files"] == "fit/y"
    t = job_columns.columns({"message": "epoch 3 of 300", "params": {"model_dir": "/d/projects/r/models/m5-yolox-x"}})
    assert (t["item"], t["files"]) == ("m5", "models/m5-yolox-x")
