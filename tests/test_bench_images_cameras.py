"""D116a (Lead call, lead 6): real images on the N6 and the AE3. Each tile becomes the model's int8 input on the laptop
(the Pi's `tile_input`, with ml.Model's own scale and zero point), the image's tiles go to the Pi as one file, and one
exec per image reads them from the mounted folder, checks each tile's sha256 on the board, runs the callable input and
prints the raw outputs. Fake N6 and AE3 (tests/fake_images.py runs the board script itself in CPython); no unit."""

import hashlib
import json

import numpy as np
import pytest

from app.bench.agent import bench_agent as ag
from app.bench.board import BOARD_RESET, INPUT_DIFFERS, RESTORE_FAILED, BoardError
from tests import fake_images
from tests.test_bench_ae3 import rig as ae3_rig  # noqa: F401  (fixture)
from tests.test_bench_n6 import calls, fault
from tests.test_bench_n6 import rig as n6_rig  # noqa: F401  (fixture)


def tiles(n=3):
    rng = np.random.default_rng(5)
    return [rng.integers(0, 256, (8, 8, 3), dtype=np.uint8) for _ in range(n)]


def want(t):
    """What the fake model answers for a tile: its int8 input made on the laptop as the Pi makes it."""
    q = ag.tile_input(np, t, fake_images.INPUT, np.int8, (1.0, -128)).tobytes()
    return fake_images.outputs_for(q), hashlib.sha256(q).hexdigest()


@pytest.fixture(params=["n6", "ae3"])
def cam(request):
    rig = request.getfixturevalue("n6_rig" if request.param == "n6" else "ae3_rig")
    rig["board"].load(rig["model"])
    yield rig
    rig["board"].close()


def test_one_exec_per_image_gives_each_tiles_raw_outputs(cam):
    b, state, ts = cam["board"], cam["state"], tiles()
    got = b.infer_tiles(cam["model"].name, ts)
    for row, t in zip(got, ts):
        outs, _ = want(t)
        assert [o.dtype for o in row] == [np.int8, np.int8] and [o.shape for o in row] == fake_images.OUTPUTS
        assert all((a == e).all() for a, e in zip(row, outs))
    assert json.loads((state / "image_tiles").read_text()) == [want(t)[1] for t in ts]   # the bytes the board ran
    images = [c for c in calls(state) if "mount" in c]
    assert len(images) == 1                                                             # one exec for 3 tiles
    folder = images[0][images[0].index("mount") + 1]
    assert folder.endswith("/tiles") and not list((cam["data"].parent / "agent").glob("tiles/*"))   # removed after
    assert not (cam["data"].parent / "agent" / "models" / "image_tiles.bin").exists()
    one = b.infer(cam["model"].name, ts[0])
    assert all((a == e).all() for a, e in zip(one, want(ts[0])[0]))
    asked = [c for c in calls(state) if c[0] == "mpremote" and "m.input_zero_point" in c[-1]]
    assert len(asked) == 1 and len([c for c in calls(state) if "mount" in c]) == 2   # the tensors asked once


def test_a_tile_the_board_reads_differently_is_input_differs_and_the_way_back_runs(cam):
    b, state = cam["board"], cam["state"]
    fault(state, image_flip=1)
    with pytest.raises(BoardError) as e:
        b.infer_tiles(cam["model"].name, tiles(2))
    assert e.value.stop == INPUT_DIFFERS and "tile 1 of 2" in str(e.value)
    assert b.restores                                       # the board's built-in way back, as after a window


def test_a_board_that_resets_mid_image_says_how_far_it_got(cam):
    b, state = cam["board"], cam["state"]
    fault(state, image_reset_at=1)
    with pytest.raises(BoardError) as e:
        b.infer_tiles(cam["model"].name, tiles(3))
    assert "1 of 3 tiles came back whole" in str(e.value) and "reset itself" in str(e.value)
    # the N6's way back writes ROMFS0 over DFU; the AE3's /flash removal cannot reach a board in its bootloader, so it
    # is restore_failed, as after a window that reset (RESTORE.md's power cycle)
    assert e.value.stop == (BOARD_RESET if b.kind == "n6" else RESTORE_FAILED)


def test_the_agent_refuses_a_path_that_is_not_a_model_of_ours(tmp_path):
    agent = ag.Agent(tmp_path / "agent", "fake")
    for p in ("/flash/main.py", "/rom/../flash/x.tflite", "/sd/x.tflite"):
        with pytest.raises(ag.Stop, match="refused"):
            agent._camera_path({"path": p})
