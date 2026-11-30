"""D116 part 3, the Pi: a prepared tile goes to the bench agent in its JSON line (base64, with its shape and sha256),
the agent makes the model's input (`tile_input`: NHWC or NCHW, raw 0-255, quantised by the input's own scale and
zero point) and sends every raw output back. Fake transport only (the agent as a child process on the laptop); the
real-runtime tests use the conversion environment's LiteRT and ONNX Runtime when this machine has them. No unit is
touched; synthetic tiles and outside images only."""

import base64
import hashlib
import json
import subprocess

import numpy as np
import pytest

from app.bench import card, worker
from app.bench import run as runs
from app.bench.agent import bench_agent as ag
from app.bench.board import NOT_LOADED, BoardError, Model
from app.bench.pi_board import PiBoard
from app.bench.transport import LocalTransport
from app.bench.units import Bench
from tests.test_bench_agent import model_file, talk
from tests.test_bench_images import NAME, _Ctl, form, site  # noqa: F401  (site is a fixture)
from tests.test_bench_onnxruntime import CONVERT_PY, TINY

TINY_TFLITE = """
import sys
import numpy as np
import tensorflow as tf
tf.keras.utils.set_random_seed(0)
inp = tf.keras.Input((16, 16, 3), batch_size=1)
x = tf.keras.layers.Conv2D(6, 3, strides=2, padding="same")(inp)
y = tf.keras.layers.Conv2D(4, 3, strides=2, padding="same")(x)
m = tf.keras.Model(inp, [x, y])
c = tf.lite.TFLiteConverter.from_keras_model(m)
c.optimizations = [tf.lite.Optimize.DEFAULT]
rng = np.random.default_rng(0)
c.representative_dataset = lambda: ([rng.uniform(0, 255, (1, 16, 16, 3)).astype(np.float32)] for _ in range(20))
c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
c.inference_input_type = c.inference_output_type = tf.int8
open(sys.argv[1], "wb").write(c.convert())
"""


def tile(seed=1, size=16):
    return np.random.default_rng(seed).integers(0, 256, (size, size, 3), dtype=np.uint8)


def req(rid, t, name="m", **over):
    raw = np.ascontiguousarray(t).tobytes()
    return {"id": rid, "op": "infer", "name": name, "tile_shape": list(t.shape),
            "tile_sha256": hashlib.sha256(raw).hexdigest(), "tile_b64": base64.b64encode(raw).decode(), **over}


def test_tile_input_follows_the_models_layout_and_quantisation():
    t = tile()
    q = ag.tile_input(np, t, [1, 16, 16, 3], np.int8, (1.0, -128))           # the real nano's input (scale 1, zp -128)
    assert q.dtype == np.int8 and q.shape == (1, 16, 16, 3) and (q.astype(int) == t.astype(int) - 128).all()
    f = ag.tile_input(np, t, [1, 3, 16, 16], "float32")                       # a QDQ ONNX input: NCHW float 0-255
    assert f.dtype == np.float32 and (f[0].transpose(1, 2, 0) == t).all()
    half = ag.tile_input(np, t, [1, 16, 16, 3], np.uint8, (2.0, 0))
    assert (half == np.round(t / 2.0)).all()
    for shape, dtype, quant, why in (([1, 32, 32, 3], np.int8, (1.0, 0), "prepared for another model"),
                                     ([16, 16, 3], np.int8, (1.0, 0), "4 dimensions"),
                                     ([1, 16, 16, 3], np.int8, (0.0, 0), "no quantisation scale")):
        with pytest.raises(ag.Stop, match=why):
            ag.tile_input(np, t, shape, dtype, quant)


def test_the_agent_checks_the_tile_and_answers_the_raw_outputs(tmp_path):
    folder = tmp_path / "agent"
    agent = ag.Agent(folder, "fake")
    src, sha = model_file(tmp_path)
    (folder / "models").mkdir(parents=True)
    (folder / "models" / "m").write_bytes(src.read_bytes())
    t = tile()
    early, _, ok, bad, short = talk(agent, req(1, t), {"id": 2, "op": "load", "files": {"m": sha}}, req(3, t),
                                    req(4, t, tile_sha256="0" * 64), req(5, t, tile_shape=[16, 15, 3]))
    assert early["stop"] == NOT_LOADED and bad["stop"] == short["stop"] == ag.INPUT_DIFFERS
    assert "not the [16, 16, 3] tile" in bad["error"]
    out = ok["outputs"]
    want = ag.fake_outputs(t.tobytes())
    assert ok["input_sha256"] == hashlib.sha256(t.tobytes()).hexdigest() and ok["ms"] >= 0
    assert [(o["shape"], o["dtype"], base64.b64decode(o["b64"])) for o in out] == want
    camera, = talk(agent, req(6, t, kind="n6"))
    assert camera["stop"] == ag.NOT_BUILT


def test_the_pi_board_sends_a_tile_and_gets_arrays_back(tmp_path):
    board = PiBoard(Bench().unit("fake"), tmp_path / "data", LocalTransport(tmp_path / "agent"))
    try:
        src, _ = model_file(tmp_path)
        board.load(Model("m", src))
        t = tile(seed=2, size=64)
        out, = board.infer("m", t)
        assert out.dtype == np.int8 and out.shape == (1, 4, 4, 6)
        assert out.tobytes() == ag.fake_outputs(t.tobytes())[0][2]
        with pytest.raises(BoardError) as e:
            board.infer("other", t)
        assert e.value.stop == NOT_LOADED
    finally:
        board.close()


def test_the_images_stage_runs_on_the_pi_board(site, tmp_path):
    """The worker's images stage (part 1) on the Pi route: every tile through the agent, raw outputs saved."""
    cfg, data, out = site
    c = card.build(data, cfg.bench, form(), outside_dir=out)
    c["number"] = 1
    board = PiBoard(Bench().unit("fake"), data, LocalTransport(tmp_path / "agent"))
    try:
        board.load(Model(NAME, data / f"{NAME}.tflite"))
        folder = tmp_path / "run"
        assert worker._images_stage(board, c, folder, _Ctl(after=99)) is False
    finally:
        board.close()
    lines = runs.windows_done(folder, "images.jsonl")
    assert [x["n"] for x in lines] == [0, 1]
    got = np.load(folder / lines[0]["outputs"])
    assert got["out0"].shape == (len(lines[0]["tiles"]), 1, 4, 4, 6) and got["out0"].dtype == np.int8


@pytest.mark.skipif(not CONVERT_PY.is_file(), reason="no conversion environment (LiteRT, TensorFlow) on this machine")
def test_litert_on_the_agent_gives_the_laptops_own_answer_byte_for_byte(tmp_path):
    """A real int8 TFLite file (2 outputs, int8 in and out) under LiteRT in the agent: the outputs equal the same
    interpreter's on the laptop fed `tile_input`'s tensor, and a window after it still times the seeded input."""
    model = tmp_path / "tiny_int8.tflite"
    subprocess.run([str(CONVERT_PY), "-c", TINY_TFLITE, str(model)], check=True, capture_output=True)
    t = tile(seed=3)
    laptop = subprocess.run([str(CONVERT_PY), "-c", f"""
import sys, json, numpy as np
sys.path.insert(0, {str(ag.__file__.rsplit('/', 1)[0])!r})
import bench_agent as ag
from ai_edge_litert.interpreter import Interpreter
it = Interpreter(model_path={str(model)!r}); it.allocate_tensors()
d = it.get_input_details()[0]
t = np.random.default_rng(3).integers(0, 256, (16, 16, 3), dtype=np.uint8)
it.set_tensor(d["index"], ag.tile_input(np, t, d["shape"], d["dtype"], d["quantization"])); it.invoke()
print(json.dumps([it.get_tensor(o["index"]).tobytes().hex() for o in it.get_output_details()]))
"""], check=True, capture_output=True, text=True).stdout.strip().splitlines()[-1]
    board = PiBoard(Bench().unit("fake"), tmp_path, LocalTransport(tmp_path / "agent", runtime="litert",
                                                                   python=str(CONVERT_PY)))
    try:
        board.load(Model("tiny", model))
        outs = board.infer("tiny", t)
        assert [o.tobytes().hex() for o in outs] == json.loads(laptop)
        assert {o.shape for o in outs} == {(1, 8, 8, 6), (1, 4, 4, 4)} and all(o.dtype == np.int8 for o in outs)
        io = board.load(Model("tiny", model))["io"]["tiny"]           # each output's own scale and zero point (part 2)
        assert all(len(o["quant"]) == 2 and o["quant"][0] > 0 and isinstance(o["quant"][1], int) for o in io["outputs"])
        assert io["input"]["quant"][0] > 0
        assert board.time("tiny", 5)["n"] == 5
    finally:
        board.close()


@pytest.mark.skipif(not CONVERT_PY.is_file(), reason="no conversion environment (onnxruntime 1.29.0) on this machine")
def test_onnx_runtime_on_the_agent_takes_the_tile_as_nchw_float(tmp_path):
    model = tmp_path / "tiny.onnx"
    subprocess.run([str(CONVERT_PY), "-c", TINY, str(model)], check=True)
    board = PiBoard(Bench().unit("fake"), tmp_path, LocalTransport(tmp_path / "agent", runtime="onnxruntime",
                                                                   python=str(CONVERT_PY)))
    try:
        board.load(Model("tiny", model))
        t = np.full((16, 16, 3), 9, np.uint8)
        out, = board.infer("tiny", t)
        assert out.shape == (1, 4, 16, 16) and out.dtype == np.float32
        assert np.allclose(out[0, :, 8, 8], 9.0)               # a 3 x 3 x 3 mean of 9s, inside the padding
    finally:
        board.close()
