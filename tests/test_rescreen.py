"""Sprint SC bite 4 (D101, D103): Re-screen from the index (no decode, no image pass) and the threshold
offered from accepts and rejects. Synthetic videos, the stand-in model (tests/fake_owl.py)."""

from app.screen import index, suggest
from tests import fake_owl
from tests.test_clips import wait_for
from tests.test_screen import project, status


def test_rescreen_scores_a_new_class_from_the_index_with_no_image_pass(tmp_path, monkeypatch):
    client, lib, folder = project(tmp_path, monkeypatch)
    client.post("/p/p/clips/suggest/classes", json={"classes": [{"name": "red", "prompts": ["red"]}]})
    client.post("/p/p/clips/screen", data={"v": ""})
    assert wait_for(lambda: status(client)["job"].get("state") == "done", 60)
    passes = fake_owl.calls(folder)
    code = next(p.name for p in (folder / "screen").iterdir() if p.is_dir())
    rows = [{"name": "red", "prompts": ["red"]}, {"name": "kelp", "prompts": ["kelp", "young kelp"]}]
    a = client.post("/p/p/clips/suggest/classes", json={"classes": rows}).json()["classes"]
    assert a[1]["missing"] == 1
    page = client.get("/p/p/clips").text
    assert "/clips/rescreen" in page and "Re-screen" in page
    client.post("/p/p/clips/rescreen", data={"v": ""})
    assert wait_for(lambda: "stills re-scored" in client.get("/p/p/live/rescreen").text, 60), \
        client.get("/p/p/live/rescreen").text
    assert fake_owl.calls(folder) == passes                    # no image pass
    recs = index.read_stills(folder, code)
    assert all({"kelp", "young kelp"} <= set(r["scores"]) for r in recs if r["status"] == "screened")
    assert all(r["rescored"] == ["kelp", "young kelp"] for r in recs if r["status"] == "screened")
    # the full pass's own score is kept as it was
    assert all("red" not in r["rescored"] for r in recs if r["status"] == "screened")
    a = client.get("/p/p/clips/suggest").json()["classes"]
    assert a[1]["missing"] == 0
    # a second Re-screen has nothing to do
    n = len((folder / "owl_rescores.txt").read_text().splitlines())
    client.post("/p/p/clips/rescreen", data={"v": ""})
    assert wait_for(lambda: "0 stills re-scored" in client.get("/p/p/live/rescreen").text, 60)
    assert len((folder / "owl_rescores.txt").read_text().splitlines()) == n


def rec(w, t, s):
    return {"w": w, "t": t, "status": "screened", "scores": {"urchin": s}}


def test_the_offer_keeps_90_percent_of_accepted_stills_and_waits_for_enough():
    stills = {"v1": [rec(w, 2.5 * w, s) for w, s in enumerate(
        [0.10, 0.31, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.20, 0.22, 0.30])]}
    row = {"name": "urchin", "prompts": ["urchin"], "threshold": 0.24}
    acc = {"class": "urchin", "start_s": 2.5, "end_s": 25.0, "decision": "accept"}       # 10 stills
    rej = {"class": "urchin", "start_s": 27.5, "end_s": 32.5, "decision": "reject"}      # 3 stills
    assert suggest.offer(stills, {"v1": [acc]}, row) is None                        # no reject yet
    o = suggest.offer(stills, {"v1": [acc, rej]}, row)
    assert o == {"threshold": 0.35, "accepted": 10, "rejected": 3, "rejected_kept": 0}
    # 9 of 10 accepted stills (90 %) are at or above it
    assert sum(s >= o["threshold"] for s in [0.31, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75]) == 9
    few = {"class": "urchin", "start_s": 2.5, "end_s": 7.5, "decision": "accept"}        # 3 stills
    assert suggest.offer(stills, {"v1": [few, rej]}, row) is None                   # fewer than 5
    other = {**rej, "class": "fish"}
    assert suggest.offer(stills, {"v1": [acc, other]}, row) is None                 # reject of another class


def test_the_offer_reaches_the_panel(tmp_path, monkeypatch):
    client, lib, folder = project(tmp_path, monkeypatch, seconds=20)
    client.post("/p/p/clips/suggest/classes", json={"classes": [{"name": "red", "prompts": ["red"],
                                                                 "threshold": 0.0}]})
    client.post("/p/p/clips/screen", data={"v": ""})
    assert wait_for(lambda: status(client)["job"].get("state") == "done", 60)
    code = next(p.name for p in (folder / "screen").iterdir() if p.is_dir())
    for a, e, d in ((0.0, 14.0, "accept"), (15.0, 20.0, "reject")):
        client.post("/p/p/clips/suggest/decide", json={"video": code, "class": "red", "start_s": a,
                                                      "end_s": e, "score": 0.3, "decision": d})
    o = client.get(f"/p/p/clips/suggest?v={code}").json()["classes"][0]["offer"]
    assert o and o["accepted"] == 6 and o["rejected"] == 2 and 0 < o["threshold"] < 1
