"""D222: the runs ticked on Optimize go to Deploy, with a settings file next to each model (docs/CAMERA_SETTINGS.md)."""

import json
import re
from pathlib import Path

import pytest

from app.optimize import handoff, look, runs
from app.optimize import settings as st
from app.train import models
from tests.test_optimize import URL, ask, done, site  # noqa: F401

DEPLOY = "/p/p/studio/deploy"


@pytest.fixture
def ran(site):  # noqa: F811
    client, folder, cfg = site
    client.post(URL + "/run", json=ask(detector=["Nano", "Tiny"], instance=["Nano"]))
    return client, folder, done(client)


def go(client, run=1):
    return client.post(URL + "/deploy", json={"run": run})


def test_any_ticked_run_goes_to_deploy_with_its_settings(ran):
    client, folder, v = ran
    got = v["results"]["detector"]
    far = got["rows"][got["live"][-1]]                                   # not the best: any run can go
    key = f'detector/live/{far["size"]}/{far["key"]}'
    client.post(URL + "/pick", json={"run": 1, "key": key, "on": True})
    to = go(client).json()["to"]
    page = client.get("/p/p" + to).text
    rows = re.findall(r'data-id="([^"]+)" data-model="([^"]+)"', page)
    assert key in [k for k, _ in rows] and len(rows) == 5
    assert page.count("checked>") == 5 and "OpenMV N6, moving" in page and "Models on the board" in page
    # unticked on Deploy: the row stays, Optimize knows, and the file follows
    was = json.loads(handoff.path(folder, far["model"]).read_text())
    assert any(not s["best"] for s in was["setups"])
    assert client.post(URL + "/pick", json={"run": 1, "key": key, "on": False}).json() == {"ok": True}
    assert client.get("/p/p" + to).text.count("checked>") == 4
    assert client.get(URL + "/state").json()["ticks"][key] is False
    p = handoff.path(folder, far["model"])
    assert not p.exists() or all(s["best"] for s in json.loads(p.read_text())["setups"])
    # the install step keeps the runs on its way back
    four = client.get("/p/p" + to.replace("step=3", "step=4")).text
    assert "Not built" in four and "run=1" in four and "sets=detector" in four


def test_a_model_on_the_board_without_a_ticked_run_is_never_removed_unseen(ran, monkeypatch):
    """QC on PR 358: it is its own row, ticked; only its own tick takes it off the board."""
    from app.studio import station
    from tests.test_mobile_app import phone_client
    client, folder, v = ran
    for k in v["ticks"]:                                                 # the segmenter's runs only
        client.post(URL + "/pick", json={"run": 1, "key": k, "on": k.startswith("instance/")})
    mid = v["results"]["detector"]["rows"][0]["model"]
    seg = v["results"]["instance"]["rows"][0]["model"]
    line = {"models": [mid], "device": "n6", "kept": True, "at": "2026-12-30T01:00:00", "unit": "u", "jobs": []}
    monkeypatch.setattr(station, "newest", lambda f, d: line if d == "n6" else None)
    monkeypatch.setattr(station, "checks", lambda *a: {"step": "Done", "rows": [], "error": "", "kept": True})
    m, tok = phone_client(client, folder.parents[2])
    for get in (lambda u: client.get(u), lambda u: m.get(f"/a/{tok}{u}")):
        r = get(DEPLOY)
        box = re.search(rf'<input[^>]*data-other="1"[^>]*data-model="{mid}"[^>]*>', r.text)
        assert box and " checked" in box[0] and 'data-on="1"' in box[0]
        assert "Object detection" in r.text and "Instance segmentation" in r.text
        to = re.search(r'id="dr-next"[^>]*href="([^"]+)"', r.text)[1].replace("&amp;", "&")
        to = to[to.index("/p/p"):]
        held = lambda t: set(re.findall(r'name="models" value="([^"]+)"', t))      # noqa: E731
        assert held(get(to).text) == {mid, seg}
        assert held(get(to + f"&off={mid}").text) == {seg}
        again = get(to.replace("step=4", "step=3") + f"&off={mid}").text  # back from step 4: the row is there, unticked
        assert " checked" not in re.search(r'<input[^>]*data-other="1"[^>]*>', again)[0]
    # on the board and among the ticked runs: one row, no second one
    monkeypatch.setattr(station, "newest", lambda f, d: {**line, "models": [seg]} if d == "n6" else None)
    assert 'data-other="1"' not in client.get(DEPLOY).text


def test_the_file_says_what_was_scored(ran):
    client, folder, v = ran
    go(client)
    got = v["results"]["detector"]
    r = got["rows"][got["live"][0]]
    d = json.loads(handoff.path(folder, r["model"]).read_text())
    assert (d["format"], d["camera"], d["compensation"], d["input"]) == (1, "n6", True, [256, 256])
    assert d["classes"] == ["purple urchin", "sea star"]
    s = next(x for x in d["setups"] if x["use"] == "live")
    assert (s["recording"]["height"], s["look"]["width"], s["score_limit"]) == (r["res"], r["shrink"], got["limits"][r["size"]])
    assert len(s["look"]["windows"]) + len((s["second_look"] or {"windows": []})["windows"]) == r["windows"]
    assert s["speed"] == {"looks_per_s": r["pace"], "estimate": r["about"]}
    assert s["validate"]["purple urchin"] == {"found": r["per"]["1"][0], "wrong": r["per"]["1"][1]}


def test_the_windows_in_the_file_are_the_ones_the_scoring_cuts():
    import numpy as np
    for wide, over in ((768, 64), (456, 16), (1280, 112), (640, 64)):
        seen = []

        class Spy:
            batch = 99

            def predict(self, stack):
                seen.extend((int(t[0, 0, 0]), int(t[0, 0, 1]), int(t[0, 0, 2])) for t in stack)
                return [[] for _ in stack]
        tall = round(wide * 9 / 16)
        pic = np.zeros((tall, wide, 3), np.uint8)                        # every pixel says where it is
        pic[..., 0], pic[..., 1] = np.arange(wide) % 256, np.arange(tall)[:, None] % 256
        pic[..., 2] = np.arange(wide) // 256 + 10 * (np.arange(tall)[:, None] // 256)
        look.one(Spy(), pic, (wide, tall), wide, over)
        want = handoff._pass(wide, over)["windows"]
        assert seen == [(x % 256, y % 256, x // 256 + 10 * (y // 256)) for x, y in want]


def test_a_model_that_lost_its_last_tick_loses_the_file_of_this_run_only(ran):
    client, folder, v = ran
    go(client)
    mid = v["results"]["instance"]["rows"][0]["model"]
    p = handoff.path(folder, mid)
    assert p.is_file()
    keys = [k for k in v["ticks"] if k.startswith("instance/")]
    for k in keys:
        p.write_text(json.dumps({**json.loads(p.read_text()), "optimize_run": 99}))
        client.post(URL + "/pick", json={"run": 1, "key": k, "on": False})
    assert p.is_file()                                                   # another run's file stays
    p.write_text(json.dumps({**json.loads(p.read_text()), "optimize_run": 1}))
    go(client)
    assert not p.exists()


def test_the_ticks_are_there_when_deploy_is_opened_from_the_rail(ran):
    client, folder, v = ran
    page = client.get(DEPLOY).text
    ids = re.findall(r'data-id="([^"]+)"', page)
    assert set(ids) == {k for k, on in v["ticks"].items() if on} and page.count("checked>") == len(ids)
    held = {r["model"] for t in v["results"].values() for r in t["rows"]
            if any(k.split("/")[2:] == [r["size"], r["key"]] and k.startswith(t["type"]) for k in ids)}
    assert {p.parent.name for p in models.root(folder).glob(f"*/{handoff.FILE}")} == held
    # the usual lists stay reachable by the Change links, with the same models ticked
    assert "studio/deploy?step=1" in page and "step=2" in page
    assert 'id="hw-n6"' in client.get(DEPLOY + "?step=1").text
    back = re.search(r'id="an-back" href="([^"]+)"', page)[1].replace("&amp;", "&")
    assert 'id="types-next"' in client.get(back).text                    # "← Model types" opens them, not step 3 again
    usual = client.get(DEPLOY + "?device=n6&types=detector,instance").text
    assert 'id="pick-form"' in usual
    assert set(re.search(r'id="pick-field" value="([^"]*)"', usual)[1].split(",")) == held
    assert re.search(r'id="pick-field" value="([^"]*)"', client.get(DEPLOY + "?device=ae3&step=3").text)[1] == ""
    # unticked on Deploy: gone the next time; with none left Deploy is as it always was
    client.post(URL + "/pick", json={"run": 1, "key": ids[0], "on": False})
    assert re.findall(r'data-id="([^"]+)"', client.get(DEPLOY).text) == ids[1:]
    for k in ids[1:]:
        client.post(URL + "/pick", json={"run": 1, "key": k, "on": False})
    assert 'id="hw-n6"' in client.get(DEPLOY).text


def test_what_cannot_go_is_refused(ran):
    client, folder, v = ran
    assert go(client, 7).status_code == 400 and go(client, "1").status_code == 400
    for k in v["ticks"]:
        client.post(URL + "/pick", json={"run": 1, "key": k, "on": False})
    assert go(client).json()["error"] == "Tick a run."
    assert not list(models.root(folder).glob(f"*/{handoff.FILE}"))
    page = client.get(DEPLOY + "?device=n6&step=3&run=7&sets=x").text    # a gone run: the usual list and the reason
    assert "That run is gone" in page and 'id="pick-form"' in page


def test_the_page_and_the_format_agree(ran):
    client, folder, v = ran
    go(client)
    text = (Path(__file__).parents[1] / "docs/CAMERA_SETTINGS.md").read_text()
    said = json.loads(re.search(r"```json\n(.*?)```", text, re.S)[1])
    for p in models.root(folder).glob(f"*/{handoff.FILE}"):
        d = json.loads(p.read_text())
        assert set(d) == set(said) and all(set(s) == set(said["setups"][0]) for s in d["setups"])
        assert d["merge"] == said["merge"]
    assert said["setups"][0]["look"] == handoff._pass(768, 64)
    assert st.count({"shrink": 768, "over": 64, "second": 0}) == len(said["setups"][0]["look"]["windows"])


def test_a_camera_gets_one_run_and_the_same_models_best_for_the_other_mode(ran):
    client, folder, v = ran
    got = v["results"]["detector"]
    far = got["rows"][got["live"][-1]]
    key = f'detector/live/{far["size"]}/{far["key"]}'
    d = handoff.one(folder, 1, key)
    assert (d["default_use"], [s["use"] for s in d["setups"]]) == ("live", ["live", "after"])
    assert d["setups"][0]["look"]["width"] == far["shrink"] and d["model"] == far["model"] and not d["setups"][0]["best"]
    after = next(got["rows"][i] for i in got["after"] if got["rows"][i]["model"] == far["model"])
    assert d["setups"][1]["look"]["width"] == after["shrink"]
    assert d["class_ids"] == [1, 3] or len(d["class_ids"]) == len(d["classes"])
    assert d["tracking"] is True and all(isinstance(s["detections_per_s"], int) and 1 <= s["detections_per_s"] <= 5 for s in d["setups"])
    back = handoff.one(folder, 1, f'detector/after/{after["size"]}/{after["key"]}')
    assert (back["default_use"], [s["use"] for s in back["setups"]]) == ("after", ["after", "live"])
    with pytest.raises(runs.RunError):
        handoff.one(folder, 1, "detector/live/Nano/none")
    go(client)                                                          # the file next to the model says the same things
    one = json.loads(handoff.path(folder, got["rows"][got["live"][0]]["model"]).read_text())
    assert set(one) == set(d) and one["default_use"] == one["setups"][0]["use"]


def test_the_scores_of_a_track_are_the_tested_ones_or_said_to_be_an_estimate(ran):
    client, folder, v = ran
    mid = v["results"]["detector"]["rows"][0]["model"]
    assert handoff.tracker(folder, mid, .4) == {"start": .4, "continue": .06, "estimate": True}
    assert handoff.tracker(folder, mid, .05)["continue"] == .01
    p = models.root(folder) / mid / "tracker.json"
    p.write_text('{"start": 0.37, "continue": 0.05}')
    assert handoff.tracker(folder, mid, .4) == {"start": .37, "continue": .05, "estimate": False}
    for bad in ('{"start": 0.05, "continue": 0.37}', '{"start": 0.3}', "[]", "{"):
        p.write_text(bad)
        assert handoff.tracker(folder, mid, .4)["estimate"]


def test_the_page_about_the_file_names_every_field(ran):
    client, folder, v = ran
    got = v["results"]["detector"]
    r = got["rows"][got["live"][0]]
    d = handoff.one(folder, 1, f'detector/live/{r["size"]}/{r["key"]}')
    text = (Path(__file__).parents[1] / "docs" / "CAMERA_SETTINGS.md").read_text()
    for k in (*d, *d["setups"][0]):
        assert f'"{k}"' in text, k
