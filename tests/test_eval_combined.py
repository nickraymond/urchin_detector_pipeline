"""S9 bite 7b (D96, D99): the combined view. Bench runs written by hand into data folders (no board), a fake model
and the fake predictor; the sensor widths are made small for the synthetic frames, as in test_eval_sensor. No torch."""

import json

import pytest

from app import config
from app.evaluate import combined
from app.evaluate import run as runs
from tests.test_clips import wait_for
from tests.test_evaluate import model
from tests.test_models_page import page  # noqa: F401  (fixture)


def bench_run(data, run_id, board, name, ms, outcome="done", fake=False, end_ms=None, **card):
    d = data / "bench" / run_id
    d.mkdir(parents=True)
    (d / "run.json").write_text(json.dumps({"board": board, "outcome": outcome, "fake": fake, "windows": 3}))
    (d / "card.json").write_text(json.dumps({"board": board, **card}))
    lines = [{"window": w, "model": name, "ms_mean": m, "n": 20} for w, m in enumerate((ms, ms + 0.2, ms - 0.2), 1)]
    if end_ms is not None:
        lines.append({"window": 4, "model": name, "ms_mean": end_ms, "n": 20, "end_window": True})
    (d / "timing.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))


def test_ms_per_tile_takes_done_real_plain_runs_and_lists_the_diagnostics_apart(tmp_path):
    a, b = tmp_path / "bench_app", tmp_path / "bench_app_2"
    bench_run(a, "r1", "ae3", "yolox-nano-conv-320-c5", 40.0, one_exec=True, end_ms=39.0)   # the end window: apart
    bench_run(b, "r2", "ae3", "yolox-nano-conv-320-c5", 41.0, one_exec=True)
    bench_run(b, "r3", "ae3", "yolox-nano-conv-320-c5", 60.0)                                # per stage
    bench_run(a, "r4", "ae3", "yolox-nano-conv-320-c5", 1.0, outcome="stopped: restore_failed", one_exec=True)
    bench_run(a, "r5", "ae3", "yolox-nano-conv-320-c5", 1.0, fake=True, one_exec=True)
    bench_run(a, "r6", "n6", "yolox-nano-conv-320-c5", 9.0)                                  # per stage only
    bench_run(a, "r7", "pi", "yolox-nano-conv-320-c5", 33.0, runtime="litert", threads=4)
    bench_run(a, "r8", "pi", "yolox-nano-conv-320-c5", 60.0, runtime="litert", threads=1)
    bench_run(a, "r9", "pi", "yolox-nano-conv-320-c5", 20.0, runtime="onnxruntime", threads=4)
    bench_run(a, "r10", "ae3", "yolox-nano-conv-256-c5", 25.0, one_exec=True)                 # another size
    bench_run(a, "r11", "ae3", "yolox-nano-conv-320-c5", 39.3, one_exec=True, free_first=True)  # D83i diagnostics
    bench_run(a, "r12", "ae3", "yolox-nano-conv-320-c5", 40.5, one_exec=True, probe_sessions=20, probe_when="after")
    bench_run(a, "r13", "ae3", "yolox-nano-conv-320-c5", 42.6, one_exec=True, ae3_route="romfs0")   # the OSPI /rom file
    bench_run(a, "r14", "n6", "yolox-nano-conv-320-c5", 8.0, one_exec=True, csi_first=True)          # D83c: 2 stages
    found = combined.bench_runs_in([a, b, tmp_path / "missing"])
    assert sorted(r["run"] for r in found) == ["r1", "r10", "r11", "r12", "r13", "r14", "r2", "r3", "r6", "r7", "r8", "r9"]
    s = combined.ms_per_tile(found, "yolox-nano-conv-320")
    assert s["ae3"]["ms"] == pytest.approx(40.5) and sorted(s["ae3"]["runs"]) == ["r1", "r2"]
    assert s["ae3"]["method"] == "one exec, /flash" and sorted(s["ae3"]["runs"]) == ["r1", "r2"]     # never mixed
    assert s["ae3"]["others"] == [{"method": "one exec, ROMFS0", "ms": 42.6, "runs": ["r13"]}]
    assert s["ae3"]["diagnostics"] == ["free the model first", "per stage", "short sessions (the probe)"]
    assert s["n6"]["ms"] is None and s["n6"]["diagnostics"] == ["CSI first", "per stage"] and s["n6"]["runs"] == []
    assert s["pi"]["ms"] == 33.0 and s["pi"]["method"] == "litert, 4 threads"
    assert [o["method"] for o in s["pi"]["others"]] == ["litert, 1 thread", "onnxruntime, 4 threads"]
    assert [o["ms"] for o in s["pi"]["others"]] == [60.0, 20.0]
    only_rom = combined.ms_per_tile([r for r in found if r["run"] == "r13"], "yolox-nano-conv-320")
    assert only_rom["ae3"]["method"] == "one exec, ROMFS0" and only_rom["ae3"]["ms"] == 42.6
    assert combined.ms_per_tile(found, "yolox-nano-conv-256")["ae3"]["ms"] == 25.0
    assert combined.speed_key("yolox-nano-conv-320-c2") == "yolox-nano-conv-320"


def test_the_setting_lists_folders_and_defaults_to_the_apps_own(tmp_path):
    data, other = tmp_path / "data", tmp_path / "bench_app"
    data.mkdir()
    other.mkdir()
    p = tmp_path / "config.local.toml"
    p.write_text(f'data_dir = "{data}"\nvideo_roots = []\n')
    assert config.load(p).bench_dirs == [data]
    p.write_text(f'data_dir = "{data}"\nvideo_roots = []\n[evaluate]\nbench_data_dirs = ["{other}", "{tmp_path}/gone"]\n')
    cfg = config.load(p)
    assert cfg.bench_dirs == [other, tmp_path / "gone"] and any("gone is not a folder" in w for w in cfg.warnings)
    p.write_text(f'data_dir = "{data}"\nvideo_roots = []\n[evaluate]\nbench_data_dirs = "{other}"\n')
    cfg = config.load(p)
    assert cfg.bench_dirs == [data] and any("must be a list" in w for w in cfg.warnings)


def test_the_view_starts_a_sensor_eval_and_shows_ms_per_frame_from_the_bench(page, monkeypatch):  # noqa: F811
    client, folder, data = page
    monkeypatch.setattr(runs, "SENSOR_WIDTHS", (32, 48, 96))
    mdir = model(folder, "a")
    html = client.get("/p/p/sizes").text
    assert "No sensor-width eval yet" in html and '<option>32</option>' in html and '<option>48</option>' in html
    assert 'href="/p/p/sizes"' in client.get("/p/p/models").text
    r = client.post(f"/p/p/models/{mdir.name}/evaluate", data={"sensor_width": "32", "back_to": "sizes"},
                    follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/p/p/sizes"
    assert wait_for(lambda: 'data-state="done"' in client.get("/p/p/live/evaluate").text, 60)
    bench_run(data, "r1", "ae3", "fake-a-32-c5", 10.0, one_exec=True)
    bench_run(data, "r2", "ae3", "fake-a-32-c5", 30.0)
    view = combined.pairs(folder, [data])
    [row] = view["rows"]
    assert row["width"] == 32 and row["tile"] == 32 and view["todo"][mdir.name]["missing"] == [48]
    ev = json.loads((runs.eval_dir(folder, mdir.name, row["key"]) / "eval.json").read_text())
    assert row["tiles_per_frame"] == pytest.approx(ev["tiles"] / ev["frames"])
    assert row["ms_per_frame"]["ae3"]["frame_ms"] == pytest.approx(10.0 * ev["tiles"] / ev["frames"])
    html = " ".join(client.get("/p/p/sizes").text.split())
    assert "purple urchin" in html and "one exec, /flash, 1 run; diagnostics not counted: per stage" in html
    assert "not timed" in html
    assert "the model's own time only" in html and "end step failed" in html
    assert "nothing here passes or fails" in html and "pass" not in html.split("Evaluate at a sensor width")[1]
    bad = client.post(f"/p/p/models/{mdir.name}/evaluate", data={"sensor_width": "96", "back_to": "sizes"},
                      follow_redirects=True).text
    assert "96 px is not one this test set can show" in bad and "Sensor width and tile size" in bad
    assert "not a whole number" in client.post(f"/p/p/models/{mdir.name}/evaluate",
                                               data={"sensor_width": "wide", "back_to": "sizes"},
                                               follow_redirects=True).text


def test_a_run_says_whether_its_numbers_can_be_compared():
    """D83i (Lead call, lead 2): only the plain timing script is compared; an end-in-exec card's windows are plain."""
    from app.bench.run import diagnostic
    ae3 = {"board": "ae3", "one_exec": True}
    assert diagnostic(ae3) is None and diagnostic({**ae3, "end_in_exec": True, "end_window": True}) is None
    assert diagnostic({"board": "pi", "threads": 4}) is None
    assert diagnostic({**ae3, "free_first": True}) == "free the model first"
    assert diagnostic({**ae3, "probe_sessions": 20, "probe_when": "before"}) == "short sessions (the probe)"
    assert diagnostic({"board": "n6", "one_exec": False}) == diagnostic({"board": "ae3"}) == "per stage"
    assert diagnostic({"board": "n6", "one_exec": True, "csi_first": True}) == "CSI first"         # QE PR 161
    assert diagnostic({**ae3, "ae3_route": "romfs0"}) is None              # plain, but its own figure (combined)
