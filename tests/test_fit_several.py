"""S7 bite 6c: the several-models headline per camera from the board's runs (both at once / one after the other / one
kind only), on "What runs where" and /fit/report, in place of D107's "not decided yet" where a run exists. Runs and
fit.json files written by hand: no tools, no hardware."""

import json

from app.fit import report
from tests.test_fit_page import placed, site, write_fit  # noqa: F401  (fixture)

OK = {"converts": True, "file_bytes": 1_006_544, "limit_bytes": 25_165_824, "memory_bytes": 524_672}
DET, SEG, INS = "yolox-nano-conv-256-c5", "plainseg-s-256-c6", "yoloxproto-nano-conv-256-c5"


def several_run(data, run_id, board, names, mode, card=1, outcome="done", fake=False, windows=3, error=None, **c):
    """A several-models run folder as the worker writes it (S7 bite 6a): run.json, card.json, several.jsonl."""
    d = data / "bench" / run_id
    d.mkdir(parents=True)
    (d / "run.json").write_text(json.dumps({"board": board, "outcome": outcome, "fake": fake, "card": card, "windows": 3,
                                            "several": {"mode": mode}, **({"error": error} if error else {})}))
    (d / "card.json").write_text(json.dumps({"board": board, "number": card, "several": True, "one_exec": True, "windows": 3,
                                             "models": [{"name": n} for n in names], **c}))
    lines = []
    for w in range(1, windows + 1):
        if mode == "together":
            lines.append({"window": w, "mode": mode, "models": {n: {"ms_mean": 10.0 * (i + 1)} for i, n in enumerate(names)},
                          "mem_before": 4_000_000, "mem_low": 1_900_000, "peak_bytes": 2_100_000})
        else:
            lines.append({"window": w, "mode": mode, "mem_before": 4_000_000, "mem_low": 3_000_000, "peak_bytes": 1_000_000,
                          "steps": [{"model": n, "ms_mean": 10.0 * (i + 1), "load_ms": 30.0, "unload_ms": 1.0}
                                    for i, n in enumerate(names)]})
    (d / "several.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))


def test_the_headline_per_camera_comes_from_the_boards_runs(site):  # noqa: F811
    client, data = site
    for cam in ("n6", "ae3"):
        write_fit(data, DET, cam, estimate_ms=28.0, placement=placed(378, 0, 0, "operators"), **OK)
        write_fit(data, SEG, cam, estimate_ms=9.0, placement=placed(40, 0, 0, "operators"), **OK)
    write_fit(data, INS, "ae3", estimate_ms=30.0, placement=placed(300, 0, 0, "operators"), **OK)
    # AE3: three kinds, only the detector + segmenter pair has run (loaded together); a fake run and another stop
    # are left out
    several_run(data, "r1", "ae3", [DET, SEG], "together", card=4, ae3_route="romfs0")
    several_run(data, "r2", "ae3", [DET, SEG, INS], "together", card=5, fake=True)
    several_run(data, "r3", "ae3", [DET, SEG, INS], "together", card=6, outcome="stopped: board_reset")
    several_run(data, "r6", "ae3", [DET, SEG, INS], "together", card=9, windows=2, outcome="stopped: restore_failed")
    several_run(data, "r7", "ae3", [DET, SEG, INS], "together", card=10, windows=4)   # D108: windows not those of the card (3)
    # N6: the pair stopped with no_room once (per stage), then ran one after the other (one exec): both listed
    several_run(data, "r4", "n6", [DET, SEG], "one after the other", card=7, outcome="stopped: no_room", windows=0,
                error="no_room: even one alone does not load", one_exec=False)
    several_run(data, "r5", "n6", [DET, SEG], "one after the other", card=8)
    # QE 13 (PR 178): not clean ends, left out: stage 3's "did not load again" (each loaded alone in stage 2), and a
    # stage 2 no_room after a window had completed
    several_run(data, "r8", "n6", [DET, SEG], "one after the other", card=11, outcome="stopped: no_room", windows=0,
                error="no_room: OpenMV N6: 0 of 2 ran, then /rom/x did not load again: memory allocation failed")
    several_run(data, "r9", "n6", [DET, SEG], "one after the other", card=12, outcome="stopped: no_room", windows=1,
                error="no_room: OpenMV N6: even one alone does not load (0 of 2 did): memory allocation failed")
    html = " ".join(client.get("/fit/report").text.split())
    rows = html.split("Several models on one camera")[1]
    pi, n6, ae3 = rows.split("<tr><td>")[1:4]
    assert "<b>no kind runs</b>" in pi
    assert "<b>one after the other</b>" in n6 and "one after the other (all three)" not in n6 and "did not fit in memory together; one after the other in one wake-up" in n6
    assert "92.00 ms with loads and unloads; from" in n6 and 'from <a href="/bench/cards/8#run-r5">' in n6   # 2 × (30 + 1) + 10 + 20
    assert n6.index("one after the other</b> <span class=\"hint\">(one exec") < n6.index("one kind only</b> <span class=\"hint\">(per stage")
    assert "<b>both at once</b>" in ae3 and "Detector + Segmenter loaded together on the board (one exec, ROMFS0)" in ae3
    assert ("both at once (detector + segmenter); all three: not run on the board yet. Detector + Segmenter loaded "
            "together") in ae3                                     # D108 amended: its set, and both sets' answers
    assert '30.00 ms, peak memory 2.0 MiB; from <a href="/bench/cards/4#run-r1">card 4, run r1</a>' in ae3
    assert all(f"run {r}" not in ae3 for r in ("r2", "r3", "r6", "r7"))
    assert "run r8" not in n6 and "run r9" not in n6 and "run r4" in n6
    assert "Detector + Segmenter + Instance segmenter: <span class=\"hint\">not run on the board yet" in ae3
    assert "not decided yet" not in rows.split("</table>")[0]
    # the same headline on What runs where, beside the stored-together check
    page = " ".join(client.get("/fit").text.split()).split('id="together"')[1].split("</table>")[0]
    assert "<b>one after the other</b>" in page and "<b>both at once</b>" in page and "<th>On the board</th>" in page


def test_all_of_the_best_decide_over_the_pair_and_no_room_is_one_kind_only():
    best = {"Detector": {"key": DET, "bytes": 1}, "Segmenter": {"key": SEG, "bytes": 1}, "Instance segmenter": {"key": INS, "bytes": 1}}
    combos = [{"labels": ls, "bytes": 2, "left": 1, "fits": True}
              for ls in (("Detector", "Segmenter"), ("Detector", "Instance segmenter"), ("Segmenter", "Instance segmenter"),
                         ("Detector", "Segmenter", "Instance segmenter"))]
    together = {cam: {"best": best if cam == "ae3" else {}, "combos": combos if cam == "ae3" else [], "note": ""}
                for cam in ("pi", "n6", "ae3")}
    run = lambda keys, answer: {"board": "ae3", "keys": sorted(k.rsplit("-c", 1)[0] for k in keys), "answer": answer,  # noqa: E731
                                "method": "one exec, /flash", "summary": {"median_ms": 30.0, "peak_bytes": None}, "error": "no_room: x", "run": "r", "card": 1,
                                "folder": "f", "href": None}
    # D108 amended (lead 6): the better answer of all three and the pair, named by its set, with both answers
    got = report.several([], together, [run([DET, SEG], "together"), run([DET, SEG, INS], "no_room")])["ae3"]
    assert got["headline"] == "both at once" and got["why"].startswith(
        "both at once (detector + segmenter); all three: one kind only. Detector + Segmenter loaded together")
    got = report.several([], together, [run([DET, SEG, INS], "no_room")])["ae3"]
    assert got["headline"] == "one kind only" and got["why"].startswith(
        "one kind only (all three); detector + segmenter: not run on the board yet. ")
    assert "even one alone did not load" in got["why"]
    got = report.several([], together, [run([DET, SEG], "together"), run([DET, SEG, INS], "together")])["ae3"]
    assert got["why"].startswith("both at once (all three); detector + segmenter: both at once")      # a tie: all three
    assert report.several([], together, [])["ae3"]["headline"] == "not decided yet"
