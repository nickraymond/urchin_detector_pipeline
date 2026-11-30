"""S7 bite 6: several models on one camera, the board half, on the fake board. Loaded together while they fit (peak
memory read), else loaded, run and unloaded one after the other in one script, timed as a whole. No hardware."""

import json

import pytest
from fastapi.testclient import TestClient

from app.bench import board as boards
from app.bench import card, riglog
from app.bench import run as runs
from app.bench.card import CardError
from app.web import server
from app.jobctl import JobControl
from tests.test_bench_run import new_card, site, wait  # noqa: F401  (fixture)

MS = {"yolox_nano": 10.0, "yolox_tiny": 20.0}


@pytest.fixture
def jc(tmp_path):
    """A queue of its own beside the data folder, so the app's page can open the data folder's queue meanwhile."""
    j = JobControl(tmp_path / "queue")
    j.register(runs.bench_kind())
    yield j
    j.close()


def run_card(cfg, data, jc, board="ae3", **fake):  # noqa: F811
    n = new_card(data, cfg.bench, board=board, several="on")
    p = runs.params(cfg, n, fake={"ms": MS, "jitter": 0.0, **fake})
    return n, p, wait(jc, jc.submit("bench", p), "done", "error"), runs.run_dir(data, p["run_id"])


def test_loaded_together_when_they_fit(site, jc):  # noqa: F811
    cfg, data = site
    n, p, job, folder = run_card(cfg, data, jc)
    assert job["state"] == "done", job
    lines = runs.several_done(folder)
    assert [w["window"] for w in lines] == [1, 2, 3] and {w["mode"] for w in lines} == {"together"}
    assert not (folder / "timing.jsonl").exists()          # never mixed with the plain timing's numbers (D83i)
    v = runs.summary(folder)["several"]
    assert v["mode"] == "together" and v["why"] is None and v["windows"] == 3
    assert v["median_ms"] == pytest.approx(30.0) and v["models"] == pytest.approx(MS)
    assert v["peak_bytes"] == 2_000_000 and v["mem_low"] == 2_090_000 and v["load_unload_ms"] is None
    assert job["message"].startswith("together: median 30.00 ms for one inference of each model over 3 windows")
    assert [r["what"] for r in riglog.read(data)][-1] == "load yolox_nano, yolox_tiny"     # one load, one rig change
    app = server.create_app(cfg.path)
    try:
        html = " ".join(TestClient(app, base_url="http://127.0.0.1:8000").get(f"/bench/cards/{n}").text.split())
    finally:
        app.state.close_jobs()
    assert "<th>Several models</th>" in html and "<b>together</b>: 3 of 3 windows" in html
    assert "<b>30.00 ms</b> median" in html and "peak memory 2000000 B" in html


def test_one_after_the_other_when_they_do_not_fit_together(site, jc):  # noqa: F811
    cfg, data = site
    _, _, job, folder = run_card(cfg, data, jc, heap=1_500_000)
    assert job["state"] == "done", job
    run = json.loads((folder / "run.json").read_text())
    assert run["several"]["mode"] == "one after the other" and run["several"]["window"] == 1
    assert "2 models together take 2000000 B, 1500000 B free" in run["several"]["why"]
    v = runs.summary(folder)["several"]
    assert v["mode"] == "one after the other" and v["windows"] == 3 and v["median_ms"] == pytest.approx(30.0)
    assert v["load_unload_ms"] == pytest.approx(2 * (40.0 + 2.0)) and v["peak_bytes"] == 1_000_000
    assert v["wake_ms"] == pytest.approx(30.0 + 84.0) and v["earlier"] is None       # one wake-up (QE 13 nit 3)
    w = runs.several_done(folder)[0]
    assert [s["model"] for s in w["steps"]] == ["yolox_nano", "yolox_tiny"]
    assert w["ms_total"] == pytest.approx(84.0 + (2 + 50) * 30.0)      # loads, warm-ups, N inferences, unloads


def test_a_switch_after_window_1_keeps_the_earlier_windows_apart(site, jc):  # noqa: F811
    """QE 13 (PR 170, D83i): no_room first at window 2: window 1 (together) is apart, never in a figure; the 2 windows
    one after the other give no median (D83: from 3 windows only)."""
    cfg, data = site
    n, _, job, folder = run_card(cfg, data, jc, no_room_at=2)
    assert job["state"] == "done", job
    assert [w["mode"] for w in runs.several_done(folder)] == ["together", "one after the other", "one after the other"]
    v = runs.summary(folder)["several"]
    assert v["mode"] == "one after the other" and v["windows"] == 2 and v["median_ms"] is None
    assert v["earlier"] == {"mode": "together", "windows": 1} and v["peak_bytes"] == 1_000_000   # sequence's own
    assert v["models"] == {"yolox_nano": None, "yolox_tiny": None}
    app = server.create_app(cfg.path)
    try:
        html = " ".join(TestClient(app, base_url="http://127.0.0.1:8000").get(f"/bench/cards/{n}").text.split())
    finally:
        app.state.close_jobs()
    assert "1 earlier window together, before the switch: apart, not in these figures" in html


def test_none_fits_alone_stops_with_what_it_means(site, jc):  # noqa: F811
    cfg, data = site
    _, _, job, folder = run_card(cfg, data, jc, heap=500_000)
    assert job["state"] == "error" and "stop rule no_room" in job["message"]
    assert "only one kind runs at a time" in job["message"]
    assert json.loads((folder / "run.json").read_text())["outcome"] == "stopped: no_room"


def test_the_card_checks_several(site):  # noqa: F811
    cfg, data = site
    with pytest.raises(CardError, match="needs 2 or 3 model files"):
        new_card(data, cfg.bench, several="on", models="fit/yolox_nano/int8/model_int8.tflite")
    with pytest.raises(CardError, match="plain script only"):
        new_card(data, cfg.bench, several="on", per_stage="on")
    c = card.load(data, new_card(data, cfg.bench, board="ae3", several="on"))
    assert c["several"] is True and "end_in_exec" not in c and c["one_exec"] is True    # no end window either
    assert "several" not in card.load(data, new_card(data, cfg.bench))


def test_a_board_without_the_scripts_answers_not_built():
    b = boards.Board()
    b.kind = "n6"
    for op in (b.together, b.sequence):
        with pytest.raises(boards.BoardError) as e:
            op(["a", "b"], 300)
        assert e.value.stop == boards.NOT_BUILT and "has no script" in str(e.value)
