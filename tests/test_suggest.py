"""Sprint SC bite 2 (D102): suggested clips from the screen's index; the class list; the panel's
routes. Synthetic index rows and the stand-in model (tests/fake_owl.py); no real footage."""

import json

import pytest

from app.screen import index, suggest
from tests.test_clips import wait_for
from tests.test_screen import project, status


def test_hits_join_under_6_s_pad_2_s_and_stay_inside_the_video():
    pts = [(0.0, 0.1), (2.5, 0.3), (5.0, 0.3), (10.0, 0.5), (17.0, 0.4), (30.0, 0.1)]
    got = suggest.clips_for(pts, 0.24, 31.0)
    # 2.5-10 joined (gaps 2.5 and 5 s); 17 is 7 s after 10: its own clip
    assert got == [{"start_s": 0.5, "end_s": 12.0, "score": 0.5},
                   {"start_s": 15.0, "end_s": 19.0, "score": 0.4}]
    assert suggest.clips_for(pts, 0.6, 31.0) == []
    # exactly 6 s apart is not joined (D102: "less than 6 s")
    assert len(suggest.clips_for([(10.0, 1), (16.0, 1)], 0.5, 30)) == 2
    # clips that touch once padded become one clip (D16 refuses overlapping clips)
    assert suggest.clips_for([(0.0, 1), (6.0, 1)], 0.5, 20) == [{"start_s": 0.0, "end_s": 8.0, "score": 1}]


def test_a_lone_hit_is_at_least_4_s_and_never_past_either_end():
    assert suggest.clips_for([(10.0, 0.9)], 0.24, 60) == [{"start_s": 8.0, "end_s": 12.0, "score": 0.9}]
    assert suggest.clips_for([(0.0, 0.9)], 0.24, 60) == [{"start_s": 0.0, "end_s": 4.0, "score": 0.9}]
    assert suggest.clips_for([(59.5, 0.9)], 0.24, 60) == [{"start_s": 56.0, "end_s": 60.0, "score": 0.9}]
    assert suggest.clips_for([(1.0, 0.9)], 0.24, 3.0) == [{"start_s": 0.0, "end_s": 3.0, "score": 0.9}]


def rec(w, t, status="screened", **scores):
    return {"w": w, "t": t, "status": status, **({"scores": scores} if status == "screened" else {})}


def test_a_duplicate_takes_the_scores_of_the_screened_still_before_it():
    stills = [rec(0, 0.0, urchin=0.5)] + [rec(w, 2.5 * w, "duplicate") for w in range(1, 8)]
    pts = suggest.series(stills, ["urchin"])
    assert pts == [(2.5 * w, 0.5) for w in range(8)]
    # a long still scene of urchins is one clip over the whole stretch, not one 4 s clip
    assert suggest.clips_for(pts, 0.24, 20.0) == [{"start_s": 0.0, "end_s": 19.5, "score": 0.5}]


def test_a_class_scores_the_best_of_its_prompts_and_unscreened_prompts_are_missing():
    stills = [rec(0, 0.0, **{"urchin": 0.1, "sea star": 0.6})]
    assert suggest.series(stills, ["urchin", "sea star"]) == [(0.0, 0.6)]
    assert suggest.series(stills, ["kelp"]) is None


def test_class_list_checks_name_the_row():
    ok = suggest.check([{"name": " urchin ", "prompts": ["urchin", " urchin", ""], "threshold": "0.3"}])
    assert ok == [{"name": "urchin", "prompts": ["urchin"], "threshold": 0.3}]
    for rows, words in [([{"name": "", "prompts": ["x"]}], "Class 1"),
                        ([{"name": "a", "prompts": ["x"]}, {"name": "A", "prompts": ["y"]}], "used twice"),
                        ([{"name": "a", "prompts": []}], "at least one prompt"),
                        ([{"name": "a", "prompts": ["x"], "threshold": 2}], "between 0 and 1"),
                        ([], "at least one class")]:
        with pytest.raises(suggest.SuggestError, match=words):
            suggest.check(rows)


def test_default_classes_are_the_object_classes_one_per_prompt_set(tmp_path):
    rows = suggest.default_classes(tmp_path)        # classes.yaml copied in on first use
    names = [r["name"] for r in rows]
    assert names[0] == "urchin" and "purple urchin" not in names and "kelp" not in names
    assert {r["threshold"] for r in rows} == {0.24}
    assert suggest.load_classes(tmp_path) == rows   # nothing saved yet


def test_the_panel_saves_classes_and_answers_clips_per_class(tmp_path, monkeypatch):
    client, lib, folder = project(tmp_path, monkeypatch)
    page = client.get("/p/p/clips").text
    assert 'id="suggest-classes"' in page and "suggest.js" in page and "Suggest (screen videos)" in page
    rows = [{"name": "red thing", "prompts": ["red"], "threshold": 0.3}]
    r = client.post("/p/p/clips/suggest/classes", json={"classes": rows})
    assert r.status_code == 200 and json.loads((folder / "screen_classes.json").read_text())["classes"] == rows
    client.post("/p/p/clips/screen", data={"v": ""})          # the saved classes' prompts
    assert wait_for(lambda: status(client)["job"].get("state") == "done", 60)
    assert status(client)["job"]["params"]["prompts"] == ["red"]
    code = next(p.name for p in (folder / "screen").iterdir() if p.is_dir())
    scores = [s["scores"]["red"] for s in index.read_stills(folder, code)]
    low = round(min(scores) - 0.01, 2)
    a = client.post(f"/p/p/clips/suggest/classes?v={code}",
                    json={"classes": [{**rows[0], "threshold": low}]}).json()["classes"][0]
    assert a["n"] == 1 and a["here"] and a["here"][0]["start_s"] == 0.0 and a["missing"] == 0
    none = client.get(f"/p/p/clips/suggest?v={code}").json()["classes"][0]
    assert none["threshold"] == low                            # saved, read back
    a = client.post("/p/p/clips/suggest/classes",
                    json={"classes": [{**rows[0], "threshold": 1.0}]}).json()["classes"][0]
    assert a["n"] == 0 and a["seconds"] == 0
    # a new class on a screened video has no scores yet: counted as missing (Re-screen, bite 4)
    a = client.post("/p/p/clips/suggest/classes",
                    json={"classes": rows + [{"name": "kelp", "prompts": ["kelp"]}]}).json()["classes"]
    assert a[1]["missing"] == 1 and a[1]["n"] == 0
    bad = client.post("/p/p/clips/suggest/classes", json={"classes": [{"name": "", "prompts": []}]})
    assert bad.status_code == 400 and "name" in bad.json()["error"]
    assert "last job" in client.get("/p/p/clips").text         # the job's own wall time, load included


def test_an_unreadable_class_file_is_shown_never_saved_over_and_can_be_set_aside(tmp_path, monkeypatch):
    client, lib, folder = project(tmp_path, monkeypatch)
    p = folder / "screen_classes.json"
    for bad in ('{"classes": [', '{"classes": [{"name": "urchin", "prompts": []}]}'):
        p.write_text(bad)
        page = client.get("/p/p/clips").text
        assert "screen_classes.json cannot be read" in page and "Set it aside" in page
        r = client.post("/p/p/clips/suggest/classes", json={"classes": [{"name": "x", "prompts": ["x"]}]})
        assert r.status_code == 409 and "cannot be read" in r.json()["error"]
        assert p.read_text() == bad                                  # not saved over
        assert client.get("/p/p/clips/suggest").status_code == 409
        r = client.post("/p/p/clips/screen", data={"v": ""})
        assert "cannot be read" in r.text
    client.post("/p/p/clips/suggest/set-aside", data={"v": ""})
    assert not p.exists() and [x.read_text() for x in folder.glob("screen_classes.json.bad-*")] == [bad]
    assert client.get("/p/p/clips/suggest").json()["classes"][0]["name"] == "urchin"   # defaults again
    assert client.post("/p/p/clips/suggest/classes",
                       json={"classes": [{"name": "x", "prompts": ["x"]}]}).status_code == 200


def test_a_broken_classes_yaml_answers_with_its_message_not_a_500(tmp_path, monkeypatch):
    client, lib, folder = project(tmp_path, monkeypatch)
    client.get("/p/p/clips")                                     # classes.yaml copied in
    (folder / "classes.yaml").write_text("classes: [{id: 1}]\n")
    r = client.get("/p/p/clips/suggest")
    assert r.status_code == 409 and r.json()["error"]
    assert "classes.yaml has a problem" in client.get("/p/p/clips").text
