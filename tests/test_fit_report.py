"""S7 bite 8b: the one-page "what runs where" report, from fit.json files and bench runs written by hand. No tools,
no torch, no hardware."""

from tests.test_fit_measured import bench_run
from tests.test_fit_page import placed, site, write_fit  # noqa: F401  (fixture)

OK = {"converts": True, "file_bytes": 1_006_544, "limit_bytes": 25_165_824, "memory_bytes": 524_672}


def test_the_report_says_which_kinds_run_where_why_not_and_several_models_per_camera(site):  # noqa: F811
    client, data = site
    assert 'href="/fit/report"' in client.get("/fit").text
    write_fit(data, "yolox-nano-conv-256-c5", "ae3", estimate_ms=28.11, placement=placed(378, 0, 0, "operators"), **OK)
    write_fit(data, "yolox-nano-conv-320-c5", "ae3", estimate_ms=43.24, placement=placed(378, 0, 0, "operators"), **OK)
    write_fit(data, "plainseg-s-256-c6", "ae3", estimate_ms=9.0, placement=placed(40, 0, 0, "operators"), **OK)
    write_fit(data, "tvseg-lraspp-mnv3l-256-c6", "ae3", placement=placed(30, 0, 4, "operators"), **OK)
    write_fit(data, "yolox-nano-conv-256-c5", "n6", placement=placed(117, 2, 0), **OK)
    write_fit(data, "rtmdetins-tiny-256-c5", "n6", **{**OK, "file_bytes": 30_000_000}, placement=placed(5, 0, 0))
    write_fit(data, "rfdetr-seg-nano-312-c5", "ae3", converts=False, stage="compile", tool="Arm Vela 5.0.0",
              error="bad")
    bench_run(data, "20261128-161726-card15", "ae3", "yolox-nano-conv-256-c5", 25.58, card=15, one_exec=True)
    html = " ".join(client.get("/fit/report").text.split())
    assert "What runs where: report" in html and "1 finished bench run in" in html
    # which kinds run where, with the measured figure where timed and the estimate otherwise
    assert "yolox-nano-conv-256-c5: <b>25.58 ms</b> measured (one exec, /flash), estimate 28.11 ms" in html
    assert "yolox-nano-conv-320-c5: 43.24 ms estimate, not timed" in html
    assert "tvseg-lraspp-mnv3l-256-c6: not timed <span class=\"hint\">(runs, partly on the CPU: 4 of 34" in html
    # and why not
    assert "rtmdetins-tiny-256-c5: compiles, too big for the model area" in html
    assert "rfdetr-seg-nano-312-c5: the compiler stopped with an error (Arm Vela 5.0.0)" in html
    # what it decides
    assert ("<b>Detector</b>: trained for the OpenMV N6 <span class=\"hint\">(compiler result only, not timed yet)</span>, "
            "the OpenMV AE3 <span class=\"hint\">(timed on the board)</span>") in html
    assert "<b>Segmenter</b>: trained for the OpenMV AE3 <span class=\"hint\">(compiler result only" in html
    assert "<b>Instance segmenter</b>: runs on no camera so far: trainable as a laptop reference only" in html
    # several models: never guessed
    rows = html.split("Several models on one camera")[1]
    pi, n6, ae3 = rows.split("<tr><td>")[1:4]
    assert "<b>no kind runs</b>" in pi
    assert "<b>one kind only</b>" in n6 and "only Detector has a candidate that runs here" in n6
    assert "<b>not decided yet</b>" in ae3 and "no several-models run of these on the board yet" in ae3
    assert "1 of 1 combinations fit side by side" in ae3 and "Detector + Segmenter: fit" in ae3
    assert "<button" not in html          # a report: nothing to press
