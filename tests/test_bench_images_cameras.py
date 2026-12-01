"""D116a (Lead call, lead 6): real images on the N6 and the AE3. Each tile becomes the model's int8 input on the laptop
(the Pi's `tile_input`, with ml.Model's own scale and zero point), the image's tiles go to the Pi as one file, and one
exec per image reads them from the mounted folder, checks each tile's sha256 on the board, runs the callable input and
prints the raw outputs. Fake N6 and AE3 (tests/fake_images.py runs the board script itself in CPython); no unit."""

import hashlib
import json

import numpy as np
import pytest

from app.bench import riglog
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
    rig["ram"] = rig["data"].parent / "shm"            # stands for the Pi's /dev/shm (--ram-root, tests only)
    rig["ram"].mkdir()
    rig["board"].transport.extra += ("--ram-root", str(rig["ram"]))
    rig["board"].run_tag = "20261129-220000-card9"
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
    ram = cam["ram"] / "urchin_tiles_20261129-220000-card9"
    assert images[0][images[0].index("mount") + 1] == str(ram)                          # the run's folder, in RAM
    assert ram.is_dir() and not list(ram.iterdir())                  # the image's tiles gone; the folder stays
    assert not list((cam["data"].parent / "agent").rglob("*.bin"))   # nothing on the agent's (SD card) folder
    one = b.infer(cam["model"].name, ts[0])
    assert all((a == e).all() for a, e in zip(one, want(ts[0])[0]))
    asked = [c for c in calls(state) if c[0] == "mpremote" and "m.input_zero_point" in c[-1]]
    assert len(asked) == 1 and len([c for c in calls(state) if "mount" in c]) == 2   # the tensors asked once
    done = b.clear_tiles()                                            # the card's end step
    assert done["removed"] and not ram.exists() and b.tiles_dir is None
    made = [r for r in riglog.read(cam["data"]) if "RAM tile folder" in r["what"]]
    assert [(r["what"].split()[0], r["state"]) for r in made] == [("remove", "done"), ("make", "done")]   # newest first
    assert "delete urchin_tiles_20261129-220000-card9" in made[1]["undo"]


def test_a_tile_the_board_reads_differently_is_input_differs_and_the_way_back_runs(cam):
    b, state = cam["board"], cam["state"]
    fault(state, image_flip=1)
    with pytest.raises(BoardError) as e:
        b.infer_tiles(cam["model"].name, tiles(2))
    assert e.value.stop == INPUT_DIFFERS and "tile 1 of 2" in str(e.value)
    assert len(json.loads((state / "image_tiles").read_text())) == 0   # the board stopped before any predict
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


def test_cut_output_lines_are_asked_again_by_index(cam):
    """Lead 6 (unit 1, card 16): output lines cut mid-line over serial while the exec ends with exit 0. Each line has
    its tile, output, chunk and a hash; the tiles with a missing or bad line run again, printing only those lines."""
    b, state, ts = cam["board"], cam["state"], tiles()
    fault(state, cut_lines=1)
    got = b.infer_tiles(cam["model"].name, ts)
    for row, t in zip(got, ts):
        assert all((a == e).all() for a, e in zip(row, want(t)[0]))
    assert json.loads((state / "image_runs").read_text())[-2:] == [3, 1]   # all three, then only the cut one's tile
    again = [c for c in calls(state) if "mount" in c][-1][-1]
    assert "for k, only in [[1, [[1, 0]]]]:" in again                      # tile 2's second output, chunk 0
    fault(state, cut_lines=9, cut_all=1)
    with pytest.raises(BoardError, match="output lines still missing or cut after 3 execs") as e:
        b.infer_tiles(cam["model"].name, ts)
    assert e.value.stop == "script_failed"


def test_the_tile_folder_is_only_a_runs_folder_in_ram(tmp_path, monkeypatch):
    agent = ag.Agent(tmp_path / "agent", "fake")
    monkeypatch.setattr(ag, "RAM_ROOT", "")
    for bad in ("../x", "tiles", "urchin_tiles_a/b"):
        with pytest.raises(ag.Stop, match="refused"):
            agent._tiles_dir({"dir": bad})
    monkeypatch.setattr(ag, "RAM_ROOT", str(tmp_path / "shm"))
    (tmp_path / "shm").mkdir()
    got = agent.op_tiles_dir({"dir": "urchin_tiles_r1"})
    assert got["dir"] == str(tmp_path / "shm" / "urchin_tiles_r1")
    with pytest.raises(ag.Stop) as e:
        agent.op_tile_put({"dir": "urchin_tiles_r1", "k": 0, "b64": "AAAA", "sha256": "0" * 64})
    assert e.value.stop == ag.INPUT_DIFFERS


def test_the_ram_root_is_a_tmpfs_or_refused(tmp_path, monkeypatch):
    import builtins
    agent = ag.Agent(tmp_path / "agent", "fake")
    real = builtins.open
    mounts = {"text": "tmpfs /dev/shm tmpfs rw 0 0\n/dev/mmcblk0p2 / ext4 rw 0 0\n"}
    monkeypatch.setattr(builtins, "open", lambda p, *a, **k: __import__("io").StringIO(mounts["text"])
                        if p == "/proc/mounts" else real(p, *a, **k))
    assert agent._ram_root() == "/dev/shm"
    mounts["text"] = "tmpfs /tmp tmpfs rw 0 0\n"
    assert agent._ram_root() == "/tmp"
    mounts["text"] = "/dev/mmcblk0p2 / ext4 rw 0 0\n"
    with pytest.raises(ag.Stop, match="neither /dev/shm nor /tmp is a tmpfs"):
        agent._ram_root()


def test_the_agent_refuses_a_path_that_is_not_a_model_of_ours(tmp_path):
    agent = ag.Agent(tmp_path / "agent", "fake")
    for p in ("/flash/main.py", "/rom/../flash/x.tflite", "/sd/x.tflite"):
        with pytest.raises(ag.Stop, match="refused"):
            agent._camera_path({"path": p})


def test_the_cards_end_step_removes_the_tile_folder_before_the_restore(tmp_path):
    from app.bench import worker
    from app.bench.board import FakeBoard
    from app.bench.units import Bench
    b = FakeBoard(Bench().unit("fake"), "n6", tmp_path)
    order = []
    b.tiles_dir = "/dev/shm/urchin_tiles_r1"
    b.clear_tiles = lambda: order.append("tiles") or {"removed": True}
    b.reached, b.image_on_board = True, True
    real = b.restore
    b.restore = lambda: order.append("restore") or real()
    run = {}
    assert worker._end_restore(b, run) is None
    assert order == ["tiles", "restore"] and run["tiles_cleared"] == {"removed": True}

    def fails():
        raise BoardError("no_answer", "the agent did not answer")
    b.clear_tiles, b.image_on_board = fails, True
    e = worker._end_restore(b, {})
    assert e.stop == RESTORE_FAILED and "RAM tile folder was not removed" in str(e)   # the restore still ran
