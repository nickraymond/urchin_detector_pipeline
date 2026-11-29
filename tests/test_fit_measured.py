"""S7 bite 8 (with bite 9's input size as a row key): measured numbers on "What runs where", from bench runs written by
hand into data folders (no board) next to fit.json files written by hand. No tools, no torch, no hardware."""

import json

import pytest

from app.evaluate import combined
from app.fit import measured
from tests.test_fit_page import placed, site, write_fit  # noqa: F401  (fixture)


def bench_run(data, run_id, board, name, ms, card=1, outcome="done", fake=False, before=4_091_392, after=2_554_240,
              hwm=None, **c):
    d = data / "bench" / run_id
    d.mkdir(parents=True)
    (d / "run.json").write_text(json.dumps({"board": board, "outcome": outcome, "fake": fake, "windows": 3, "card": card}))
    (d / "card.json").write_text(json.dumps({"board": board, "number": card, **c}))
    lines = [{"window": w, "model": name, "ms_mean": m, "n": 300, "mem_before_load": before, "mem_after_load": after,
              "mem_after": after - 100 * w, **({"vm_hwm": hwm + w} if hwm else {})}
             for w, m in enumerate((ms, ms + 0.2, ms - 0.1), 1)]
    (d / "timing.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))


def test_figures_by_method_with_spread_memory_links_and_diagnostics_apart(tmp_path):
    own, other = tmp_path / "data", tmp_path / "bench_app_2"
    bench_run(own, "r1", "ae3", "yolox-nano-conv-256-c5", 25.6, card=8, one_exec=True)
    bench_run(other, "r2", "ae3", "yolox-nano-conv-256-c5", 25.4, card=15, one_exec=True, ae3_route="flash")
    bench_run(other, "r3", "ae3", "yolox-nano-conv-256-c5", 26.5, card=14, one_exec=True, ae3_route="romfs0",
              after=3_560_832)
    bench_run(other, "r4", "ae3", "yolox-nano-conv-256-c5", 24.9, card=11)                       # per stage
    bench_run(other, "r5", "ae3", "yolox-nano-conv-256-c5", 1.0, card=12, one_exec=True, fake=True)
    bench_run(other, "r6", "ae3", "yolox-nano-conv-256-c5", 1.0, card=4, one_exec=True, outcome="stopped: x")
    bench_run(other, "r7", "pi", "yolox-nano-conv-256-c2", 30.0, card=3, runtime="litert", threads=4,
              before=235_978_752, after=217_509_888, hwm=60_178_432)
    runs = combined.bench_runs_in([own, other])
    got = measured.figures(runs, "yolox-nano-conv-256-c5", "ae3", own)
    flash, rom = got["figures"]
    assert flash["method"] == "one exec, /flash" and rom["method"] == "one exec, ROMFS0"
    # the same figure as the combined view's (S9 bite 7b), with the lowest and highest window mean behind it
    assert flash["ms"] == pytest.approx(combined.ms_per_tile(runs, "yolox-nano-conv-256")["ae3"]["ms"])
    assert flash["ms"] == pytest.approx(25.5) and (flash["low_ms"], flash["high_ms"]) == pytest.approx((25.3, 25.8))
    assert flash["load_bytes"] == 4_091_392 - 2_554_240 and flash["free_low"] == 2_554_240 - 300
    assert rom["load_bytes"] == 4_091_392 - 3_560_832 and flash["peak_bytes"] is None
    assert [r["run"] for r in flash["runs"]] == ["r1", "r2"]
    assert flash["runs"][0]["href"] == "/bench/cards/8#run-r1" and flash["runs"][1]["href"] is None
    assert flash["runs"][1]["card"] == 15 and flash["runs"][1]["folder"] == str(other)
    assert got["diagnostics"] == [{"why": "per stage", "runs": [measured._link(
        {"run": "r4", "card": 11, "folder": str(other)}, own)]}]
    pi = measured.figures(runs, "yolox-nano-conv-256-c5", "pi", own)["figures"][0]   # any class count (D99 (a))
    assert pi["method"] == "litert, 4 threads" and pi["peak_bytes"] == 60_178_432 + 3
    assert measured.figures(runs, "yolox-nano-conv-320-c5", "ae3", own) is None
    fit = {"converts": True, "estimate_ms": 28.11, "memory_bytes": 524_672, "rom": {"estimate_ms": 28.94}}
    assert measured.estimate(fit, "one exec, /flash") == {"ms": 28.11, "memory_bytes": 524_672}
    assert measured.estimate(fit, "one exec, ROMFS0")["ms"] == 28.94
    assert measured.estimate({"converts": False}, "one exec, /flash")["ms"] is None
    assert measured.size_key("yolox-nano-conv-256-c5") == ("yolox-nano-conv", 256)
    assert measured.size_key("rfdetr-nano-384-c5") == ("rfdetr-nano", 384)


def test_the_page_shows_measured_cells_and_the_by_size_table(site):  # noqa: F811
    client, data = site
    assert "No finished bench run on a real unit has timed a candidate yet" in client.get("/fit").text
    ok = {"converts": True, "file_bytes": 1_006_544, "limit_bytes": 25_165_824, "memory_bytes": 524_672,
          "placement": placed(378, 0, 0, "operators")}
    write_fit(data, "yolox-nano-conv-256-c5", "ae3", estimate_ms=28.11, **ok)
    write_fit(data, "yolox-nano-conv-416-c5", "ae3", estimate_ms=70.0, **ok)
    write_fit(data, "yolox-nano-conv-416-c5", "n6", **{**ok, "file_bytes": 30_000_000, "placement": placed(5, 0, 0)})
    bench_run(data, "20261128-154831-card12", "ae3", "yolox-nano-conv-256-c5", 25.58, card=12, one_exec=True)
    bench_run(data, "20261128-154433-card11", "ae3", "yolox-nano-conv-416-c5", 70.5, card=11)     # per stage only
    html = " ".join(client.get("/fit").text.split())
    assert "Measured on the boards, by input size" in html and "(2 finished runs;" in html
    assert "<b>measured</b>: yolox-nano-conv-256-c5 25.58 ms (25.48 – 25.78; one exec, /flash), estimate 28.11 ms" in html
    assert 'href="/bench/cards/12#run-20261128-154831-card12"' in html
    assert "memory: load took 1.5 MiB, 2.4 MiB free" in html and "energy not measured" in html
    assert "only diagnostic runs, no figure (D83i)" in html and "1 diagnostic run(s), not in the figure" in html
    assert "per stage: <a href=\"/bench/cards/11#run-20261128-154433-card11\">card 11, 20261128-154433-card11</a>" in html
    # the by-size table: every size of a timed model type, a size that does not fit says why
    table = html.split('id="measured"')[1].split("Earlier work")[0]
    for px in (192, 256, 320, 416):
        assert f"<td>{px} px</td>" in table
    assert "<b>does not fit</b>" in table and "too big for the model area" in table
    assert "not timed; no compiler result yet" in table and "yolox-tiny-conv" not in table
