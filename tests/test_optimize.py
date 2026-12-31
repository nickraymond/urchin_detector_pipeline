"""Optimize (D221): the settings it tries, the N6 speeds and the ranking against counted clips, one run through the real
job with a stand-in for the 8-bit model, stop / carry on, the picks, and the page's rules."""

import json
import re

import pytest
import shutil

from app import config
from app.datasets import versions
from app.optimize import look, runs
from app.optimize import settings as st
from tests import optimize_fixtures as made
from tests.test_clips import wait_for
from tests.test_preview import make_project

URL = "/p/p/studio/optimize"
HOOK = "tests.optimize_fixtures:Predictor"
# model, width, windows, looks a second, urchins found (of 713) and wrong on the golden stills, counted live on the 7
# clips (of 131), all moving with the correction on: doe_numbers-20261230T082914-8b2d.json
COUNTED = [("nano", 768, 8, 3.01, 369, 21, 70), ("tiny", 768, 8, 1.90, 455, 24, 73), ("nano", 640, 6, 3.74, 288, 19, 70),
           ("nano", 456, 2, 7.32, 126, 14, 64), ("nano", 456, 3, 5.90, 134, 14, 63), ("small", 640, 6, 1.63, 279, 14, 60),
           ("small", 640, 6, 1.07, 279, 14, 54), ("nano", 768, 8, 2.64, 369, 21, 66)]


def test_the_grid_and_its_factors():
    full = st.grid(1920, st.FACTORS)
    assert len(full) == len({s["key"] for s in full}) == 142
    assert {s["res"] for s in full} == {1080, 720, 540, 360}
    assert all(s["second"] <= .75 * s["shrink"] for s in full)
    assert {s["res"] for s in st.grid(1280, st.FACTORS)} == {720, 540, 360}         # never larger than the stills
    for f, field in zip(st.FACTORS, ("res", "shrink", "over", "second")):
        got = st.grid(1920, [x for x in st.FACTORS if x != f])
        assert len({s[field] for s in got}) == 1 and len(got) < len(full)
    b = st.base(full)
    assert (b["res"], b["shrink"], b["windows"], b["second"]) == (720, 768, 8, 0)


def test_measured_speeds_have_no_tilde_and_the_rest_do():
    s = {x["key"]: x for x in st.grid(1920, st.FACTORS)}
    assert st.pace("detector", "Nano", s["720-768-64-0"], True) == (3.01, False)
    assert st.pace("detector", "Tiny", s["720-768-64-0"], True) == (1.80, False)
    assert st.pace("detector", "Nano", s["1080-768-64-0"], True) == (1.73, False)
    for kind, size, key, moving in (("detector", "Small", "720-768-64-0", True), ("instance", "Nano", "720-768-64-0", True),
                                    ("detector", "Nano", "720-640-64-0", True), ("detector", "Nano", "720-768-64-0", False)):
        assert st.pace(kind, size, s[key], moving)[1]
    assert st.pace("detector", "Nano", s["720-768-64-0"], False)[0] > 3.01            # fixed: nothing to follow
    assert max(st.pace("detector", z, x, m)[0] for z in st.SIZES for x in s.values() for m in (True, False)) == 5     # D241

    # the new Tiny after a recording, as the N6 project timed it: 877 ms a look for 18 windows, 420 for 8, and 100 to read a picture
    for n, ms in ((18, 877), (8, 420)):
        assert st.wait("detector", "Tiny", {"windows": n}, True) == pytest.approx(25 * (ms + 100) / 1000, abs=.05)


def test_the_live_rank_puts_the_counted_setups_in_order():
    """5 urchins is noise on these clips, so only pairs further apart than that count."""
    rank = [(st.counted(f / 713, pace), n) for _, _, _, pace, f, _, n in COUNTED]
    pairs = [(a, b) for a in rank for b in rank if a[1] - b[1] > 5]
    assert len(pairs) == 18 and all(a[0] > b[0] for a, b in pairs)


def _picked(tmp_path, shares, animals, moving=True):
    """The rows and picks of a Nano run with {setting: (found, wrong) of that many animals}."""
    settings = [s for s in st.grid(1920, st.FACTORS) if s["key"] in shares]
    got = {k: [[.9, 1]] * round(f * animals) + [[.9, 0]] * round(f * animals * w / (1 - w)) for k, (f, w) in shares.items()}
    (tmp_path / "a.jsonl").write_text(json.dumps({"file": "x", "n": {"1": animals}, "s": {k: {"1": v} for k, v in got.items()}}) + "\n")
    t = {"type": "detector", "settings": settings, "classes": [1], "videos": 1, "factors": list(st.FACTORS),
         "models": [{"id": "a", "size": "Nano", "classes": [1]}]}
    r = runs.results(tmp_path, {"moving": moving}, t, {})
    assert sorted(r["live"]) == sorted(r["after"]) == list(range(len(shares)))        # nothing lost or doubled
    return r, r["rows"][r["live"][0]]["key"], r["rows"][r["after"][0]]["key"]


def test_a_near_tie_goes_to_a_timed_speed_then_the_larger_recording_then_fewer_wrong(tmp_path):
    """The first real run (2026-12-30) picked 360p, never timed on the camera, over 720p a hair behind it."""
    near = {"360-640-64-0": (.52, .2), "720-640-64-0": (.515, .2), "720-768-64-0": (.57, .22)}
    r, live, _ = _picked(tmp_path, near, 300)
    by = {x["key"]: x for x in r["rows"]}
    assert max(near, key=lambda k: by[k]["rank"][0]) == "360-640-64-0" and not by["720-768-64-0"]["about"]
    assert live == "720-768-64-0"
    assert _picked(tmp_path, near, 300, moving=False)[1].startswith("720-")            # nothing timed: the larger recording
    after = {"540-960-64-0": (.85, .29), "720-960-64-0": (.845, .29), "720-1152-64-0": (.845, .28), "1080-960-64-0": (.845, .28)}
    assert _picked(tmp_path, after, 300)[2] == "720-1152-64-0"
    # 1080p costs video frames: only when it is better than every other by more than chance
    after = {"540-960-64-0": (.845, .29), "1080-960-64-0": (.85, .29)}
    assert _picked(tmp_path, after, 300)[2] == "540-960-64-0"
    assert _picked(tmp_path, {**after, "720-960-64-0": (.8, .29)}, 300)[2] == "540-960-64-0"
    assert _picked(tmp_path, {"720-960-64-0": (.8, .29), "1080-960-64-0": (.85, .29)}, 300)[2] == "1080-960-64-0"    # clearly better
    # many animals: the same small lead is no longer chance
    assert _picked(tmp_path, {"540-960-64-0": (.85, .29), "720-960-64-0": (.838, .29)}, 300)[2] == "720-960-64-0"
    assert _picked(tmp_path, {"540-960-64-0": (.85, .29), "720-960-64-0": (.838, .29)}, 30000)[2] == "540-960-64-0"


def test_afterwards_a_much_slower_run_wins_no_near_tie(tmp_path):
    near = {"540-960-64-0": (.85, .29), "1080-1280-112-0": (.848, .288)}                  # 45 windows against 15
    r, _, after = _picked(tmp_path, near, 300)
    slow, best = (next(x for x in r["rows"] if x["key"] == k) for k in ("1080-1280-112-0", "540-960-64-0"))
    assert slow["rank"][1] > best["rank"][1] - best["noise"][1] and slow["wait"] > runs.LONGER * best["wait"]
    assert after == "540-960-64-0"


def test_noise_shrinks_with_the_animals_counted(tmp_path):
    wide = [_picked(tmp_path, {"720-768-64-0": (.5, .2)}, n)[0]["rows"][0]["noise"] for n in (30, 300, 3000)]
    assert wide[0] > wide[1] > wide[2] > [0, 0]
    assert _picked(tmp_path, {"720-768-64-0": (1, 0)}, 30)[0]["rows"][0]["noise"][1] > 0       # all found is no certainty


def test_a_finer_look_finds_the_smaller_animals(tmp_path):
    folder = tmp_path / "p"
    made.dataset(folder, 10, 1280)
    from app.optimize.worker import picture
    s = runs.stills(folder, 1, (1, 3), "valid")["samples"][0]
    settings = st.grid(1280, ["Shrink size"])
    got = look.still(made.Predictor({"size": "Nano", "classes": [1, 3]}), picture(s), s, [1, 3], settings)
    found = [sum(ok for _, ok in got["s"][k]["1"]) for k in ("720-456-64-0", "720-768-64-0", "720-1280-64-0")]
    assert found[0] < found[2] and found == sorted(found) and found[2] <= got["n"]["1"]


@pytest.fixture
def site(tmp_path, monkeypatch):
    monkeypatch.setattr(runs, "PREDICTOR_HOOK", HOOK)
    client, folder = make_project(tmp_path, 1)
    made.dataset(folder, 10, 640)
    for kind, size in (("detector", "nano"), ("detector", "tiny"), ("instance", "nano")):
        made.model(folder, kind, size, 1)
    return client, folder, config.load(folder.parents[2] / "config.local.toml")


def ask(**types):
    return {"moving": True, "types": {k: {"version": 1, "sizes": v, "factors": ["Shrink size", "Second look"]} for k, v in types.items()}}


def done(client):
    wait_for(lambda: client.get(URL + "/state").json()["state"] != "run", 300)
    return client.get(URL + "/state").json()


def test_a_run_from_the_page_to_the_picks(site):
    client, folder, cfg = site
    v = client.get(URL + "/state").json()
    assert v["state"] == "setup"
    d = v["groups"][0]["versions"][0]
    assert set(d["sizes"]) == {"Nano", "Tiny"} and d["stills"] == 10 and not d["short"]
    before = sorted((p, p.stat().st_mtime_ns) for p in (folder / "datasets").rglob("*") if p.is_file())
    assert client.post(URL + "/run", json=ask(detector=["Nano", "Tiny"], instance=["Nano"])).json()["state"] == "run"
    assert "running" in client.post(URL + "/run", json=ask(detector=["Nano"])).json()["error"]
    v = done(client)
    assert v["state"] == "done" and v["types"] == ["detector", "instance"] and not v["error"]
    assert [b["pct"] for b in v["bars"]] == [100, 100, 100]
    got = v["results"]["detector"]
    assert len(got["rows"]) == 2 * len(st.grid(640, ["Shrink size", "Second look"]))
    assert got["test_videos"] == 1 and set(got["test"]) == {"live", "after"}
    assert [c["name"] for c in got["class_list"]] == ["Purple urchin", "Sea star"]
    after = got["rows"][got["after"][0]]["rank"][1]
    top = max(got["rows"], key=lambda r: r["rank"][1])
    assert after >= top["rank"][1] - top["noise"][1] - 1e-9
    assert sorted((p, p.stat().st_mtime_ns) for p in (folder / "datasets").rglob("*") if p.is_file()) == before
    # the best of each use is ticked; any other run can be, and stays
    assert len([k for k, on in v["ticks"].items() if on]) == 4
    r = got["rows"][got["live"][-1]]
    key = f'detector/live/{r["size"]}/{r["key"]}'
    assert client.post(URL + "/pick", json={"run": 1, "key": key, "on": True}).json() == {"ok": True}
    assert client.get(URL + "/state").json()["ticks"][key] is True
    for bad in ({"run": 1, "key": "detector/live/Nano/none", "on": True}, {"run": 9, "key": key, "on": True},
                {"run": 1, "key": "../x/y/z", "on": True}, {"run": True, "key": key, "on": True}):
        assert client.post(URL + "/pick", json=bad).status_code == 400
    # with the camera fixed nothing has to be scored again, only the speeds change
    fixed = {**ask(detector=["Nano", "Tiny"]), "moving": False}
    client.post(URL + "/run", json=fixed)
    v2 = done(client)
    assert v2["run"] == 2 and v2["results"]["detector"]["rows"][0]["pace"] > got["rows"][0]["pace"]
    assert v2["results"]["detector"]["rows"][0]["per"] == got["rows"][0]["per"]


def test_a_stopped_run_carries_on_and_a_crash_cut_line_is_dropped(site):
    client, folder, cfg = site
    client.post(URL + "/run", json=ask(detector=["Nano"]))
    done(client)
    d = runs.rdir(folder, 1)
    f = next(d.glob("*.jsonl"))
    had = f.read_text().splitlines()
    (d / "results_detector.json").unlink()
    f.write_text("\n".join(had[:4]) + "\n" + had[4][:50])                             # stopped in the middle of a line
    client.post(URL + "/run", json=ask(detector=["Nano"]))
    v = done(client)
    assert v["run"] == 2 and v["state"] == "done"
    assert (runs.rdir(folder, 2) / f.name).read_text().splitlines()[:4] == had[:4]
    assert len(runs.lines(runs.rdir(folder, 2), f.stem)) == 10


@pytest.mark.parametrize("how", ["BAD_MODEL", "BAD_PICTURE"])
def test_one_bad_model_does_not_end_the_run(site, monkeypatch, how):
    client, folder, cfg = site
    codes = {(g["type"], s): x["code"] for g in client.get(URL + "/state").json()["groups"]
             for s, x in g["versions"][0]["sizes"].items()}
    monkeypatch.setenv(how, codes["detector", "Nano"])
    client.post(URL + "/run", json=ask(detector=["Nano"], instance=["Nano"]))
    v = done(client)
    assert v["state"] == "done" and not v["error"] and list(v["results"]) == ["instance"]
    assert [(b["type"], b["failed"]) for b in v["bars"]] == [("detector", True), ("instance", False)]
    client.post(URL + "/run", json=ask(detector=["Nano"]))                            # no other model: the reason, briefly
    why = done(client)["error"]
    assert why.startswith("No model could be run: ") and "/Users" not in why and "'data'" not in why
    assert ("model_int8.tflite did not open" in why) == (how == "BAD_MODEL")
    monkeypatch.delenv(how)
    client.post(URL + "/run", json=ask(detector=["Nano"], instance=["Nano"]))         # the next Run tries it again
    assert not any(b["failed"] for b in done(client)["bars"])


def test_a_file_that_did_not_run_is_made_again(site, monkeypatch, tmp_path):
    """D224: the next Run rebuilds it and scores its stills afresh; the old file stays until the new one is there."""
    from pathlib import Path

    from app.fit import convert, convert_worker, trained
    from app.optimize import predict, worker
    client, folder, cfg = site
    client.post(URL + "/run", json=ask(detector=["Nano"]))
    done(client)
    d, fit = runs.rdir(folder, 1), tmp_path / "fit"
    run = json.loads((d / "run.json").read_text())
    m = run["types"][0]["models"][0]
    m["build"] = {"folder": str(fit), "tools_dir": str(tmp_path)}
    (d / "run.json").write_text(json.dumps(run))
    (d / "results_detector.json").unlink()
    f = d / f'{m["id"]}.jsonl'
    f.write_text("".join(f.read_text().splitlines(True)[:4]))
    file = convert.int8_path(fit)
    file.parent.mkdir(parents=True)
    file.write_bytes(b"cut sh")
    (fit / "targets" / "n6").mkdir(parents=True)
    with pytest.raises(predict.Damaged):
        predict.Int8(file, {}, Path(shutil.which("true")))        # /bin on Linux, /usr/bin on a Mac
    monkeypatch.setattr(convert, "build_job", lambda b: b)
    # the job: the model fails, and its file is remembered as the reason
    monkeypatch.setattr(worker.jw, "load_job", lambda: {"folder": str(folder), "data_dir": str(cfg.data_dir), "run": 1})
    monkeypatch.setattr(worker.jw, "listen", lambda: type("Ctl", (), {"pause_requested": lambda self: False})())
    monkeypatch.setattr(worker, "opened", lambda *a: (_ for _ in ()).throw(predict.Damaged("The 8-bit model did not open.")))
    with pytest.raises(SystemExit):                                                   # no other model to go on with
        worker.main()
    assert m["id"] in runs.read(d / "failed.json") and file.is_file() and not convert.int8_ready(fit)
    runs._carry(folder, tmp_path / "next", run["types"][0], m, True)
    assert not (tmp_path / "next").exists()                                           # nothing it scored is used again
    # the next run: a build that fails or stops brings the old folder back, a good one replaces it
    monkeypatch.setattr(trained, "prepare", lambda *a: None)

    def build(state, data=None):
        def go(job, where, ctl):
            assert not file.exists()
            (where / "int8").mkdir()
            if data:
                file.write_bytes(data)
            if state == "failed":
                runs.write(convert.int8_failed_path(where), {"error": "no memory"})
            return state
        monkeypatch.setattr(convert_worker, "run_int8", go)
        return worker.built(m, None, cfg.data_dir)
    assert build("failed") == "no memory" and file.read_bytes() == b"cut sh" and not convert.int8_failed_path(fit).exists()
    with pytest.raises(worker.Paused):
        build("paused")
    assert not convert.int8_ready(fit) and (fit / "targets").is_dir()
    assert build("ok", b"whole") == "" and convert.int8_ready(fit) and file.read_bytes() == b"whole"
    assert not (fit / "targets").exists() and not (fit / "int8.old").exists()          # compiled from the damaged file
    assert worker.built(m, None, cfg.data_dir) == ""                                   # and it is not made a third time
    # QC of PR 361: the damaged file's scores do not come back after the rebuild, those of the same file do
    assert runs.read(d / "int8.json")[m["id"]] != runs.int8_sum(m)
    runs._carry(folder, tmp_path / "next", run["types"][0], m, True)
    assert not (tmp_path / "next").exists()
    whole = file.rename(file.with_name("aside"))                                       # QC of PR 362: killed inside the rebuild
    runs._carry(folder, tmp_path / "next", run["types"][0], m, True)
    assert not (tmp_path / "next").exists()
    whole.rename(file)
    runs.note_int8(d, m["id"], runs.int8_sum(m))
    runs._carry(folder, tmp_path / "next", run["types"][0], m, True)
    assert len(runs.lines(tmp_path / "next", m["id"])) == 4
    assert runs.read(tmp_path / "next" / "int8.json") == {m["id"]: runs.int8_sum(m)}


def test_a_model_that_finds_nothing_is_not_ticked(tmp_path):
    row = {"model": "m1", "size": "Nano", "key": "k"}
    g = {"live": [0], "after": [0], "rows": [{**row, "per": {"1": [0.0, None]}}]}
    assert runs.ticks(tmp_path, tmp_path, {"detector": g}) == {}
    g["rows"][0]["per"]["1"] = [.4, 0.0]
    assert len(runs.ticks(tmp_path, tmp_path, {"detector": g})) == 2


def test_the_choices_are_there_during_a_run_when_asked_for(site):
    client, folder, cfg = site
    assert "groups" not in client.post(URL + "/run", json=ask(detector=["Nano", "Tiny"])).json()
    v = client.get(URL + "/state?groups=1").json()
    assert v["groups"][0]["versions"][0]["sizes"]
    done(client)


def test_stop_ends_the_job(site):
    client, folder, cfg = site
    client.post(URL + "/run", json=ask(detector=["Nano", "Tiny"], instance=["Nano"]))
    v = client.post(URL + "/stop", json={}).json()
    assert v["state"] != "run" and v["groups"] and not v["error"]                     # ready for the next run at once
    assert client.post(URL + "/run", json=ask(detector=["Nano"])).json()["state"] in ("run", "done")


@pytest.mark.parametrize("body", [None, [], {}, {"moving": 1, "types": {}}, {"moving": True, "types": {}},
                                  {"moving": True, "types": {"detector": 5}},
                                  {"moving": True, "types": {"detector": {"version": 7, "sizes": ["Nano"], "factors": ["Windows"]}}},
                                  {"moving": True, "types": {"detector": {"version": 1, "sizes": ["Small"], "factors": ["Windows"]}}},
                                  {"moving": True, "types": {"detector": {"version": 1, "sizes": 5, "factors": 5}}}])
def test_an_order_that_cannot_be_read_is_refused_and_starts_nothing(site, body):
    client, folder, cfg = site
    r = client.post(URL + "/run", json=body)
    assert r.status_code == 400 and r.json()["error"]
    assert not runs.numbers(folder)


def test_too_few_stills_and_too_few_animals(tmp_path, monkeypatch):
    monkeypatch.setattr(runs, "PREDICTOR_HOOK", HOOK)
    client, folder = make_project(tmp_path, 1)
    made.dataset(folder, 4, 640)
    made.model(folder, "detector", "nano", 1)
    made.dataset(folder, 10, 640, animals=3)
    made.model(folder, "detector", "nano", 2)
    v = client.get(URL + "/state").json()["groups"][0]["versions"]
    assert [x["short"] for x in v] == ["Validate has 20 purple urchins. It needs 30.", "Validate has 4 stills. It needs 10."]
    assert client.post(URL + "/run", json=ask(detector=["Nano"])).json()["error"] == "Validate has 4 stills. It needs 10."


def test_the_steps_on_both_sizes(site):
    client, folder, cfg = site
    page = client.get(URL).text
    rail = re.findall(r"<b>(\d\d)</b>\s*([A-Za-z ]+)", page)
    assert [n for n in rail if n[1].strip() in ("Annotate", "Train", "Optimize", "Deploy")] == [
        ("01", "Annotate"), ("02", "Train"), ("03", "Optimize"), ("04", "Deploy")]
    assert "optimize.js" in page


def test_after_recording_one_wrong_takes_back_one_found(tmp_path):
    """Nick, 2026-12-30: of 131 urchins, 101 found with 10 wrong is better than 108 with 24. Live keeps its own rule."""
    assert st.net(101 / 131, 10 / 131) == pytest.approx(91 / 131) and st.net(108 / 131, 24 / 131) == pytest.approx(84 / 131)
    few, many = (101 / 131, 10 / 111), (108 / 131, 24 / 132)
    for animals in (131, 1310, 13100):                              # by the score itself, not only as a near tie
        r, _, after = _picked(tmp_path, {"720-768-64-0": few, "720-1152-64-0": many}, animals)
        assert after == "720-768-64-0"
    rank = {x["key"]: x["rank"] for x in r["rows"]}
    assert rank["720-768-64-0"][1] == pytest.approx(91 / 131, abs=2e-3)
    assert rank["720-768-64-0"][0] == round(st.f1(st.counted(round(few[0], 4), 3.01), few[1]), 4)


def test_after_recording_a_run_that_finds_nothing_is_never_the_pick(tmp_path):
    bad = {"720-768-64-0": (.3, .7), "720-1152-64-0": (0, 0)}       # more wrong than found: below 0
    r, _, after = _picked(tmp_path, bad, 300)
    assert after == "720-768-64-0" and min(x["rank"][1] for x in r["rows"]) < 0
    slow = {"720-768-64-0": (0, 0), "1080-1920-64-0": (.3, .53)}     # the only one that finds anything costs video frames
    assert _picked(tmp_path, slow, 300)[2] == "1080-1920-64-0"


def test_after_recording_a_class_with_none_found_counts_its_own_wrong_ones(tmp_path):
    """80 of 100 urchins with 5 wrong and one wrong star beat 20 urchins, though neither finds a star; 500 wrong stars do not."""
    keys = ["720-768-64-0", "720-1152-64-0"]
    grid = {x["key"]: x for x in st.grid(3840, st.FACTORS)}
    for stars, best in ((1, keys[0]), (500, keys[1])):
        d = tmp_path / str(stars)
        d.mkdir()
        s = {keys[0]: {"1": [[.9, 1]] * 80 + [[.9, 0]] * 5, "2": [[.9, 0]] * stars}, keys[1]: {"1": [[.9, 1]] * 20, "2": []}}
        (d / "m.jsonl").write_text(json.dumps({"file": "a", "n": {"1": 100, "2": 5}, "s": s}) + "\n")
        t = {"type": "detector", "settings": [grid[k] for k in keys], "models": [{"id": "m", "size": "Nano", "classes": [1, 2]}],
             "classes": [1, 2], "videos": 1, "factors": list(st.FACTORS), "name": "x", "stills": 1}
        r = runs.results(d, {"moving": True}, t, {})
        assert r["rows"][r["after"][0]]["key"] == best
        rank = {x["key"]: x["rank"][1] for x in r["rows"]}
        assert rank == {keys[0]: pytest.approx((.75 - stars / 5) / 2), keys[1]: pytest.approx(.1)}


def test_a_run_finished_before_the_limit_promises_no_more_looks_either(tmp_path):
    """D241: the camera makes about 3 to 5 looks a second live; runs.finished holds older results to that."""
    runs.write(tmp_path / "results_detector.json", {"rows": [{"pace": 8.88}, {"pace": 3.01}]})
    assert [r["pace"] for r in runs.finished(tmp_path, "detector")["rows"]] == [5, 3.01]
    assert runs.finished(tmp_path, "instance") is None


def _corrected(folder, number, split):
    """A next version of `number` with one label more on a still of that part."""
    old, new = (folder / "datasets" / f"v{n}" for n in (number, number + 1))
    shutil.copytree(old, new)
    m, coco = (json.loads((new / n).read_text()) for n in ("manifest.json", "detector_coco.json"))
    file = next(f["file"] for f in m["frames"] if f["split"] == split)
    image = next(i["id"] for i in coco["images"] if i["file_name"] == file)
    coco["annotations"].append({**next(a for a in coco["annotations"] if a["image_id"] == image), "id": 99999, "bbox": [5, 5, 9, 9]})
    (new / "detector_coco.json").write_text(json.dumps(coco))
    m["files"]["detector_coco.json"] = versions.sha256_file(new / "detector_coco.json")
    m.update(number=number + 1, dataset_id=f"d-{number + 1:03d}", corrected_from={"number": number})
    m["hash"] = versions.content_hash(m)
    (new / "manifest.json").write_text(json.dumps(m))


def test_corrected_validate_and_test_stills_need_no_new_training(site):
    """D245: the models are offered on the next version while Train and every still's part stay the same, and are scored on it."""
    client, folder, cfg = site
    offered = lambda: {v["number"]: v["sizes"] for v in client.get(URL + "/state").json()["groups"][0]["versions"]}
    _corrected(folder, 1, "test")
    _corrected(folder, 2, "valid")
    got = offered()
    assert list(got) == [3, 2, 1] and {s: x["id"] for s, x in got[3].items()} == {s: x["id"] for s, x in got[1].items()}
    assert "from" not in got[1]["Nano"] and got[2]["Nano"]["from"] == got[3]["Nano"]["from"] == "Dataset 001"
    order = ask(detector=["Nano"])
    client.post(URL + "/run", json=order)
    done(client)
    order["types"]["detector"]["version"] = 3
    client.post(URL + "/run", json=order)
    v = done(client)
    assert v["run"] == 2 and not v["error"] and v["results"]["detector"]["test"]
    assert v["asked"]["types"]["detector"]["version"] == 3
    n = [sum(runs.stills(folder, k, (1, 3), "test")["animals"].values()) for k in (1, 3)]
    assert n[1] == n[0] + 1                                                                # scored with the new labels
    own = made.model(folder, "detector", "nano", 3)                                       # trained on it: that one counts
    assert offered()[3]["Nano"]["id"] == own and "from" not in offered()[3]["Nano"] and offered()[3]["Tiny"]["from"] == "Dataset 001"
    _corrected(folder, 3, "test")
    assert offered()[4]["Tiny"]["from"] == "Dataset 001"
    p = folder / "datasets" / "v4" / "manifest.json"                                       # a still that changes its part
    m = json.loads(p.read_text())
    next(f for f in m["frames"] if f["split"] == "test")["split"] = "valid"
    p.write_text(json.dumps({**m, "hash": versions.content_hash(m)}))
    assert 4 not in offered()
    shutil.rmtree(folder / "datasets" / "v4")
    _corrected(folder, 3, "train")
    assert 4 not in offered()
