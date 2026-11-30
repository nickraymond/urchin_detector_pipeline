"""Lead 6, after QE 13's card 40 checks: each inference's time kept on the board (a card option, off by default), with
p50, p95, p99 and the inferences over 2 x the window's median in timing.jsonl, the times in inferences.jsonl, and the
figures on the card page. Fake board, fake N6 and the local agent; no hardware."""

import json

import pytest
from fastapi.testclient import TestClient

from app.bench import run as runs
from app.bench.agent import bench_agent as ag
from app.bench.card import CardError
from app.web import server
from tests.test_bench_agent import model_file, talk
from tests.test_bench_n6 import calls, rig  # noqa: F401  (fixture)
from tests.test_bench_run import new_card, site, wait  # noqa: F401  (fixture)
from tests.test_bench_several import jc  # noqa: F401  (a queue of its own, so the page can open the data folder's)


def test_each_figures_by_nearest_rank():
    each = [10.0] * 97 + [57.8, 60.0, 78.2]
    f = runs.each_figures(each)
    assert (f["p50_ms"], f["p95_ms"], f["p99_ms"]) == (10.0, 10.0, 60.0)     # ranks 50, 95 and 99 of 100
    assert f["slow"] == 3 and f["each_n"] == 100
    assert runs.each_figures([5.0])["p99_ms"] == 5.0


def test_a_card_keeps_each_inference_and_the_page_shows_its_figures(site, jc):  # noqa: F811
    cfg, data = site
    n = new_card(data, cfg.bench, n="300", each_inference="on")
    p = runs.params(cfg, n, fake={"jitter": 0.0, "slow": {"every": 50, "ms": 57.8}})
    job = wait(jc, jc.submit("bench", p), "done", "error")
    assert job["state"] == "done", job
    folder = runs.run_dir(data, p["run_id"])
    lines = runs.windows_done(folder)
    assert len(lines) == 6 and all("ms_each" not in w for w in lines)        # 3 windows x 2 models; the list apart
    w = lines[0]
    assert (w["p50_ms"], w["p95_ms"], w["p99_ms"], w["slow"], w["each_n"]) == (10.0, 10.0, 57.8, 6, 300)   # 6 slow: ranks 295-300
    kept = [json.loads(x) for x in (folder / "inferences.jsonl").read_text().splitlines()]
    assert len(kept) == 6 and len(kept[0]["ms_each"]) == 300 and kept[0]["ms_each"][49] == 57.8
    s = runs.summary(folder)
    assert s["models"]["yolox_nano"]["each"] == {"windows": 3, "p50_ms": 10.0, "p95_ms": 10.0, "p99_ms": 57.8,
                                                 "slow": 18, "n": 900}
    assert s["diagnostic"] == "each inference kept"                          # a camera card: not compared yet
    app = server.create_app(cfg.path)
    try:
        html = " ".join(TestClient(app, base_url="http://127.0.0.1:8000").get(f"/bench/cards/{n}").text.split())
    finally:
        app.state.close_jobs()
    assert "<th>Each inference</th>" in html and "diagnostic (each inference kept)" in html
    assert "each inference: p50 10.00, p95 10.00, p99 57.80 ms; <b>18</b> of 900 over 2 × the window median" in html


def test_off_by_default_nothing_changes(site, jc):  # noqa: F811
    cfg, data = site
    n = new_card(data, cfg.bench)
    p = runs.params(cfg, n, fake={"jitter": 0.0})
    assert wait(jc, jc.submit("bench", p), "done", "error")["state"] == "done"
    folder = runs.run_dir(data, p["run_id"])
    assert all("p50_ms" not in w for w in runs.windows_done(folder)) and not (folder / "inferences.jsonl").exists()
    assert runs.summary(folder)["diagnostic"] is None and "each" not in runs.summary(folder)["models"]["yolox_nano"]


def test_the_card_refuses_it_with_several_models(site):  # noqa: F811
    cfg, data = site
    with pytest.raises(CardError, match="each inference kept is for a card that times one model at a time"):
        new_card(data, cfg.bench, board="ae3", several="on", each_inference="on")


def test_the_n6_script_keeps_each_inference_only_when_asked(rig):  # noqa: F811
    b, state = rig["board"], rig["state"]
    try:
        b.load(rig["model"])
        plain = b.time(rig["model"].name, 300)
        assert "ms_each" not in plain and plain["stages"][-1] == "N windows"
        b.each_inference = True
        t = b.time(rig["model"].name, 300)
        assert t["stages"][-1] == "N windows, each inference kept" and len(t["ms_each"]) == 300
        assert t["ms_each"][99] == 57.8 and t["ms_max"] == 57.8
        sent = [c[-1] for c in calls(state) if c[0] == "mpremote" and "exec" in c]
        assert sum("us_each" in x for x in sent) == 1                       # only the window asked for it
    finally:
        b.close()


def test_the_pi_agent_returns_each_inference_when_asked(tmp_path):
    folder = tmp_path / "agent"
    agent = ag.Agent(folder, "fake")
    src, sha = model_file(tmp_path)
    (folder / "models").mkdir(parents=True)
    (folder / "models" / ag.file_name("m.tflite")).write_bytes(src.read_bytes())
    _, plain, kept = talk(agent, {"id": 1, "op": "load", "files": {"m.tflite": sha}},
                          {"id": 2, "op": "time", "name": "m.tflite", "n": 5},
                          {"id": 3, "op": "time", "name": "m.tflite", "n": 5, "each": True})
    assert "ms_each" not in plain and len(kept["ms_each"]) == 5
    assert min(kept["ms_each"]) == kept["ms_min"] and max(kept["ms_each"]) == kept["ms_max"]
