"""D116 part 2: the laptop scores an images run: the board's raw outputs decoded with the trainer's decode, merged as
the evaluate job merges tiles, S9's figures against the images' labels, and agreement with the same int8 file run on
the laptop. The board here is the bench agent on the laptop (LiteRT in the conversion environment), so it agrees
with the laptop exactly until a test changes one saved value. Synthetic images and a tiny made-up int8 model."""

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from app import config
from app.bench import card, score, worker
from app.bench import run as runs
from app.bench.board import Model
from app.bench.pi_board import PiBoard
from app.bench.transport import LocalTransport
from app.bench.units import Bench
from tests.test_bench_images import _Ctl, form, site  # noqa: F401  (site is a fixture)
from tests.test_bench_onnxruntime import CONVERT_PY
from tests.test_outside_data import make_outside

MODEL = "projects/p/models/m1-yolox-nano-conv-64-c1"
NAME = f"{MODEL}/int8/model_int8"
# three YOLOX-shaped int8 maps (stride 8, 16, 32 at 64 px; 4 + 1 + 1 channels), the box channels small and the
# objectness and class channels through a sigmoid, as the trainer's export gives them
YOLOX_LIKE = """
import sys
import numpy as np
import tensorflow as tf
tf.keras.utils.set_random_seed(0)
L = tf.keras.layers
inp = tf.keras.Input((64, 64, 3), batch_size=1)
x = L.Rescaling(1 / 255.0)(inp)
outs = []
for s in (8, 16, 32):
    f = L.Conv2D(8, s, strides=s, padding="same", activation="relu")(x)
    box = L.Conv2D(4, 1, activation="tanh")(f)
    sc = L.Conv2D(2, 1, activation="sigmoid")(f)
    outs.append(L.Concatenate()([box, sc]))
m = tf.keras.Model(inp, outs)
c = tf.lite.TFLiteConverter.from_keras_model(m)
c.optimizations = [tf.lite.Optimize.DEFAULT]
rng = np.random.default_rng(0)
c.representative_dataset = lambda: ([rng.uniform(0, 255, (1, 64, 64, 3)).astype(np.float32)] for _ in range(20))
c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
c.inference_input_type = c.inference_output_type = tf.int8
open(sys.argv[1], "wb").write(c.convert())
"""

pytestmark = pytest.mark.skipif(not CONVERT_PY.is_file(), reason="no conversion environment (LiteRT, TensorFlow)")


@pytest.fixture
def scored_run(tmp_path):
    data, out = tmp_path / "data", make_outside(tmp_path / "outside")
    mdir = data / MODEL
    (mdir / "int8").mkdir(parents=True)
    subprocess.run([str(CONVERT_PY), "-c", YOLOX_LIKE, str(mdir / "int8" / "model_int8.tflite")], check=True,
                   capture_output=True)
    (mdir / "recipe.json").write_text(json.dumps({"arch": {"classes": ["urchin"]}, "train": {
        "tile": 64, "eval_scale": {"factor": 2.0}, "eval_overlap": 8}}))
    p = tmp_path / "config.local.toml"
    p.write_text(f'data_dir = "{data}"\nvideo_roots = []\noutside_data_dir = "{out}"\n[bench]\nfield_units = ["f"]\n')
    cfg = config.load(p)
    c = card.build(data, cfg.bench, form(models=f"{MODEL}/int8/model_int8.tflite"), outside_dir=out)
    c["number"] = 1
    folder = runs.run_dir(data, runs.reserve_run_id(data, 1))
    (folder / "card.json").write_text(json.dumps(c))
    board = PiBoard(Bench().unit("fake"), tmp_path / "pi", LocalTransport(tmp_path / "agent", runtime="litert",
                                                                          python=str(CONVERT_PY)))
    try:
        board.load(Model(NAME, mdir / "int8" / "model_int8.tflite"))
        assert worker._images_stage(board, c, folder, _Ctl(after=99)) is False
    finally:
        board.close()
    return {"folder": str(folder), "data_dir": str(data), "laptop_python": str(CONVERT_PY), "cfg": cfg}, folder


def emitted():
    seen = []
    return seen, lambda event, **f: seen.append((event, f))


def test_a_board_that_runs_the_laptops_file_agrees_exactly_and_is_scored(scored_run):
    job, folder = scored_run
    seen, emit = emitted()
    score.run(job, _Ctl(after=999), emit)
    got = json.loads((folder / score.SCORE_NAME).read_text())
    m = got["models"][NAME]
    assert got["split"] == "train" and got["label"] == "Urchinbot train split, not your frames" and m["images"] == 2
    assert [(e, f.get("i"), f.get("n")) for e, f in seen] == [("item", 1, 2), ("item", 2, 2), ("done", None, None)]
    assert len(m["agreement"]["outputs"]) == 3
    assert all(o["max_abs_diff"] == 0 and o["differing"] == 0 and o["unit"] == "steps" for o in m["agreement"]["outputs"])
    assert m["agreement"]["boxes"]["board_only"] == 0
    assert m["predictions"]["board"] == m["predictions"]["laptop_int8"]
    assert set(m["figures"]) == {"board", "laptop_int8"} and m["figures"]["board"] == m["figures"]["laptop_int8"]
    assert "0" in m["figures"]["board"]["classes"]


def test_scoring_runs_as_a_job_with_the_apps_own_python(scored_run):
    """Self-test find: a job's "python" is the interpreter the runner starts the worker with, so the laptop's
    conversion environment travels as "laptop_python"."""
    from app.jobctl import JobControl
    from tests.test_bench_run import wait
    job, folder = scored_run
    cfg = job["cfg"]
    jc = JobControl(Path(job["data_dir"]) / "jobs")
    jc.register(runs.score_kind())
    try:
        p = runs.score_params(cfg, 1, folder.name)
        assert "python" not in p and p["laptop_python"].endswith("convert-venv/bin/python")
        p["laptop_python"] = str(CONVERT_PY)
        done = wait(jc, jc.submit("bench_score", p), "done", "error")
        assert done["state"] == "done", (Path(job["data_dir"]) / "jobs" / f"{done['id']}.log").read_text()[-800:]
    finally:
        jc.close()
    assert json.loads((folder / score.SCORE_NAME).read_text())["models"][NAME]["images"] == 2


def test_one_changed_value_shows_as_a_difference_of_its_steps(scored_run):
    job, folder = scored_run
    line = runs.windows_done(folder, "images.jsonl")[0]
    saved = dict(np.load(folder / line["outputs"]))
    q = saved["out0"].copy()
    q.flat[0] = np.int8(int(q.flat[0]) + 3 if q.flat[0] < 120 else int(q.flat[0]) - 3)
    saved["out0"] = q
    np.savez(folder / line["outputs"], **saved)
    score.run(job, _Ctl(after=999), emitted()[1])
    outs = json.loads((folder / score.SCORE_NAME).read_text())["models"][NAME]["agreement"]["outputs"]
    assert outs[0]["max_abs_diff"] == 3 and outs[0]["differing"] == 1 and outs[1]["differing"] == 0


def test_a_changed_model_file_is_refused(scored_run):
    job, folder = scored_run
    c = json.loads((folder / "card.json").read_text())
    c["models"][0]["sha256"] = "0" * 64
    (folder / "card.json").write_text(json.dumps(c))
    with pytest.raises(score.ScoreError, match="changed since card 1"):
        score.run(job, _Ctl(after=999), emitted()[1])


def test_maps_are_put_in_the_trainers_order_and_layout():
    maps = [np.zeros((1, 4, 4, 6), np.int8), np.zeros((1, 8, 8, 6), np.int8), np.zeros((1, 6, 2, 2), np.float32)]
    got = score.nchw_maps(maps, [(0.5, 0), (0.5, 0), None], 6, (8, 16, 32))
    assert [m.shape for m in got] == [(1, 6, 8, 8), (1, 6, 4, 4), (1, 6, 2, 2)]
    with pytest.raises(score.ScoreError, match="no axis of 7 channels"):
        score.nchw_maps(maps, [(0.5, 0)] * 3, 7, (8, 16, 32))
    with pytest.raises(score.ScoreError, match="no quantisation scale"):
        score.dequant(np.zeros(2, np.int8), (0.0, 0))


def test_the_card_page_offers_scoring_and_shows_the_score(site):
    """The page from a real images run of the fake unit, then score.json as part 2 writes it (from the first test's
    shape); a Score request for a run of another card, or a path, is refused."""
    from fastapi.testclient import TestClient

    from app.jobctl import JobControl
    from app.web import server
    from tests.test_bench_run import wait
    cfg, data, out = site
    n = card.save(data, card.build(data, cfg.bench, form(), outside_dir=out))
    card.review(data, n, "qe")
    jc = JobControl(data / "jobs")
    jc.register(runs.bench_kind())
    try:
        p = runs.params(cfg, n)
        assert wait(jc, jc.submit("bench", p), "done", "error")["state"] == "done"
    finally:
        jc.close()
    folder = runs.run_dir(data, p["run_id"])
    client = TestClient(server.create_app(cfg.path), base_url="http://127.0.0.1:8000",
                        headers={"origin": "http://127.0.0.1:8000"})
    html = client.get(f"/bench/cards/{n}").text
    assert f'id="images-{p["run_id"]}"' in html and "2 of 2 saved" in html and "Score the images" in html
    full, run_json = (folder / "images.jsonl").read_text(), json.loads((folder / "run.json").read_text())
    (folder / "images.jsonl").write_text(full.splitlines()[0] + "\n")     # lead 6, card 24: stopped after image 1
    for outcome, offered in (("stopped: no_answer", True), ("running", False)):
        (folder / "run.json").write_text(json.dumps({**run_json, "outcome": outcome}))
        part = client.get(f"/bench/cards/{n}").text
        assert ("1 of 2 saved" in part) and (("Score the images" in part) is offered), outcome
    (folder / "images.jsonl").write_text(full)
    (folder / "run.json").write_text(json.dumps(run_json))
    fig = {"value": 0.5, "frames": 2, "interval": [0.1, 0.9]}
    figs = {"classes": {"0": {k: fig for k in ("precision", "recall", "ap50", "within_20")}}}
    (folder / score.SCORE_NAME).write_text(json.dumps({"label": "Urchinbot test split, not your frames", "ended": "t",
        "models": {"m": {"images": 2, "runtime": "litert", "figures": {"board": figs, "laptop_int8": figs},
                         "agreement": {"outputs": [{"max_abs_diff": 1.0, "differing": 3, "values": 90, "unit": "steps"}],
                                       "boxes": {"matched": 4, "laptop_boxes": 5, "board_only": 1, "match_rate": 0.8,
                                                 "iou": 0.5, "threshold": 0.3}}}}}))
    html = client.get(f"/bench/cards/{n}").text
    assert "Urchinbot test split, not your frames" in html and "Score again" in html and "<b>2 images</b>" in html
    sc = json.loads((folder / score.SCORE_NAME).read_text())
    sc["models"]["m"].update(images=1, of=2)
    (folder / score.SCORE_NAME).write_text(json.dumps(sc))
    part = client.get(f"/bench/cards/{n}").text
    assert "<b>1 of 2 images</b>" in part and "only the images with complete outputs are scored" in part
    assert "1 step" in html and "3 of 90 values differ" in html and "4 of 5 matched (80.0 %)" in html
    assert html.count("0.500") == 8
    # lead 8, card 64: a card scored on class 1 only (a class-1 model) rendered HTTP 500 ("0" was hard-coded)
    sc = json.loads((folder / score.SCORE_NAME).read_text())
    for side in ("board", "laptop_int8"):
        sc["models"]["m"]["figures"][side] = {"classes": {"1": sc["models"]["m"]["figures"][side]["classes"]["0"]}}
    (folder / score.SCORE_NAME).write_text(json.dumps(sc))
    r = client.get(f"/bench/cards/{n}")
    assert r.status_code == 200 and "<td>class 1</td>" in r.text and r.text.count("0.500") == 8
    del sc["models"]["m"]["figures"]["laptop_int8"]["classes"]["1"]                # QE 14 on 276: one side lacks it
    sc["models"]["m"]["figures"]["laptop_int8"]["classes"]["2"] = sc["models"]["m"]["figures"]["board"]["classes"]["1"]
    (folder / score.SCORE_NAME).write_text(json.dumps(sc))
    r = client.get(f"/bench/cards/{n}")
    assert r.status_code == 200 and "<td>class 2</td>" in r.text and r.text.count('<td colspan="4" class="hint">—</td>') == 2
    r = client.post(f"/bench/cards/{n}/runs/20261129-000000-card99/score", follow_redirects=False)
    assert r.status_code == 303 and "error" in r.headers["location"]          # another card's run
    assert client.post(f"/bench/cards/{n}/runs/..%2F..%2Fx/score").status_code == 404    # never a path
    with pytest.raises(runs.JobError, match="not a run of card"):
        runs.score_params(cfg, n, "../../x")


def _fit(tmp_path, sha=None):
    """A fit folder as the convert job leaves it: int8/model_int8.tflite and targets/ae3/{model_int8_vela.tflite,
    fit.json}, fit.json recording the int8 file's sha256."""
    import hashlib
    key = tmp_path / "models" / "m1" / "fit" / "yolox-nano-conv-64-c1"
    (key / "int8").mkdir(parents=True)
    (key / "targets" / "ae3" / "rom").mkdir(parents=True)
    (key / "int8" / "model_int8.tflite").write_bytes(b"plain int8")
    (key / "targets" / "ae3" / "model_int8_vela.tflite").write_bytes(b"ethos-u custom op")
    (key / "targets" / "ae3" / "rom" / "model_int8_vela.tflite").write_bytes(b"ethos-u, rom")
    (key / "targets" / "ae3" / "fit.json").write_text(json.dumps({"int8": {
        "tflite_sha256": sha or hashlib.sha256(b"plain int8").hexdigest()}}))
    return key


@pytest.mark.parametrize("board, rel", [("ae3", "targets/ae3/model_int8_vela.tflite"),
                                        ("ae3", "targets/ae3/rom/model_int8_vela.tflite")])
def test_a_camera_runs_reference_is_the_int8_file_its_board_file_was_compiled_from(tmp_path, board, rel):
    """Lead 6, card 21: LiteRT cannot load a Vela file ("unresolved custom op: ethos-u")."""
    key = _fit(tmp_path)
    ref, note = score.reference_file(board, key / rel)
    assert ref == key / "int8" / "model_int8.tflite" and "compiled from" in note
    assert score.reference_file("pi", key / rel) == (key / rel, "the board's own file")


def test_a_reference_that_is_not_the_recorded_int8_file_or_has_no_fit_json_is_refused(tmp_path):
    key = _fit(tmp_path, sha="0" * 64)
    with pytest.raises(score.ScoreError, match="not the int8 file"):
        score.reference_file("ae3", key / "targets" / "ae3" / "model_int8_vela.tflite")
    loose = tmp_path / "loose.tflite"
    loose.write_bytes(b"x")
    with pytest.raises(score.ScoreError, match="no targets/<camera>/fit.json"):
        score.reference_file("n6", loose)


def test_an_ae3_run_is_scored_against_its_int8_file_never_the_vela_file(scored_run):
    """The saved outputs stand for the AE3's; the card names a file LiteRT cannot load (made-up bytes): the score
    comes from the plain int8 file fit.json points to, from the saved outputs, with no board."""
    import hashlib
    job, folder = scored_run
    c = json.loads((folder / "card.json").read_text())
    int8 = Path(c["models"][0]["path"])
    key = int8.parent.parent / "fit" / "k"
    (key / "int8").mkdir(parents=True)
    (key / "int8" / "model_int8.tflite").write_bytes(int8.read_bytes())
    (key / "targets" / "ae3").mkdir(parents=True)
    vela = key / "targets" / "ae3" / "model_int8_vela.tflite"
    vela.write_bytes(b"not a file LiteRT can load")
    (key / "targets" / "ae3" / "fit.json").write_text(json.dumps({"int8": {
        "tflite_sha256": hashlib.sha256(int8.read_bytes()).hexdigest()}}))
    c["board"], c["models"][0]["path"] = "ae3", str(vela)
    c["models"][0]["sha256"] = hashlib.sha256(vela.read_bytes()).hexdigest()
    (folder / "card.json").write_text(json.dumps(c))
    score.run(job, _Ctl(after=999), emitted()[1])
    m = json.loads((folder / score.SCORE_NAME).read_text())["models"][NAME]
    assert "fit/k/int8/model_int8.tflite" in m["reference"]
    assert all(o["max_abs_diff"] == 0 for o in m["agreement"]["outputs"])


def test_a_stopped_run_scores_the_images_with_complete_outputs_only(scored_run):
    """Lead 6 (unit 1, card 24: an AE3 stall after 7 of 20): k of n, never padded."""
    job, folder = scored_run
    lines = (folder / "images.jsonl").read_text().splitlines()
    (folder / "images.jsonl").write_text(lines[0] + "\n")                 # image 2 never came back
    seen, emit = emitted()
    score.run(job, _Ctl(after=999), emit)
    m = json.loads((folder / score.SCORE_NAME).read_text())["models"][NAME]
    assert (m["images"], m["of"]) == (1, 2) and list(m["predictions"]["board"]) == ["images/im0.JPG"]
    assert m["figures"]["board"]["frames"] == 1
    assert seen[-1][0] == "done" and "scored 1 of 2 model × image runs" in seen[-1][1]["message"]
    (folder / json.loads(lines[0])["outputs"]).unlink()                   # its outputs file gone too: nothing left
    with pytest.raises(score.ScoreError, match="no image with complete outputs"):
        score.run(job, _Ctl(after=999), emit)
