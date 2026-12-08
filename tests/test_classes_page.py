"""OWL_FLOW_SPEC step 1 (Nick 2026-12-01): the Classes page and saved class sets."""

from app.sam import class_sets, classes
from tests.test_preview import make_project


def test_classes_page_project_row_and_saved_sets(tmp_path):
    client, folder = make_project(tmp_path, 1)
    page = client.get("/p/p/classes").text
    assert "<h1>Classes</h1>" in page and 'id="class-form-data"' in page and "classform.js" in page
    assert '<option value="Reef Check simplified">Reef Check simplified</option>' in page
    assert client.get("/p/p", follow_redirects=False).headers["location"] == "/p/p/classes"   # no classes saved yet
    # load the built-in set: one urchin class
    r = client.post("/p/p/classes/sets/load", data={"set_name": "Reef Check simplified"}, follow_redirects=False)
    assert r.status_code == 303 and "Loaded+set" in r.headers["location"]
    names = [c["name"] for c in classes.read(folder)["data"]["classes"]]
    assert names[:2] == ["urchin", "sea star"] and "purple urchin" not in names and "fish" in names
    assert 'value="Reef Check simplified" selected' in client.get("/p/p/classes").text   # the set loaded is the one shown
    assert client.get("/p/p", follow_redirects=False).headers["location"] == "/p/p/classes"  # Nick 2:37 PM: always Classes
    # save it under a new name; it is listed, stored under the data dir, not in the project
    r = client.post("/p/p/classes/sets/save", data={"set_name": "my set"}, follow_redirects=False)
    assert "Saved+as+set" in r.headers["location"]
    assert (tmp_path / "data" / "class_sets" / "my set.yaml").is_file()
    assert {"name": "my set", "built_in": False, "edited": False} in class_sets.list_sets(tmp_path / "data")
    # refusals: bad name, an unknown set
    for data, msg in (({"set_name": "../x"}, "set+name"),):
        assert msg in client.post("/p/p/classes/sets/save", data=data, follow_redirects=False).headers["location"]
    assert "No+class+set" in client.post("/p/p/classes/sets/load", data={"set_name": "nope"},
                                         follow_redirects=False).headers["location"]
    # the Labeling page keeps the same class editor
    assert 'id="class-form-data"' not in client.get("/p/p/labeling").text   # D125p: Classes page only




def test_a_set_is_not_loaded_into_a_project_that_has_results(tmp_path):
    """Lead call on QE 14's PR 228 FAIL: a set would rename purple urchin and drop the red / black types, so
    their tagged masks would leave review and export. Refused; nothing changes; the message says new project."""
    from tests.test_review_page import labeled
    client, folder = labeled(tmp_path, 1)          # SAM results exist
    before = classes.read(folder)["text"]
    r = client.post("/p/p/classes/sets/load", data={"set_name": "Reef Check simplified"}, follow_redirects=False)
    assert r.status_code == 303 and "new+project" in r.headers["location"]
    assert classes.read(folder)["text"] == before
    assert "purple urchin" in [c["name"] for c in classes.read(folder)["data"]["classes"]]
    assert class_sets.in_use(folder) and not class_sets.in_use(tmp_path / "nothing")


def test_reef_check_v10_is_the_manuals_species_list(tmp_path):
    """The built-in "Reef Check v10" set: one object class per row of the RCCA manual's Tables 3-5 (33 + 11 + 35)."""
    data = classes.parse((class_sets.BUILT_IN / "Reef Check v10.yaml").read_text())
    cls = data["classes"]
    assert len(cls) == 79 and all(c["kind"] == "object" for c in cls)
    ids = {c["name"]: c["id"] for c in cls}
    assert (ids["purple urchin"], ids["red urchin"], ids["sunflower sea star"]) == (1, 2, 4)   # the starting list's ids
    assert {"crowned urchin", "garibaldi", "giant kelp", "largemouth blenny", "Caulerpa"} <= set(ids)
    client, folder = make_project(tmp_path, 1)
    assert ">Reef Check v10<" in client.get("/p/p/classes").text
    r = client.post("/p/p/classes/sets/load", data={"set_name": "Reef Check v10"}, follow_redirects=False)
    assert "Loaded+set" in r.headers["location"]
    assert len(classes.read(folder)["data"]["classes"]) == 79


def test_save_as_set_takes_the_classes_shown_on_the_page(tmp_path):
    """D125e (Nick, e2e): Save as set saves the edits on the page, saved to classes.yaml or not; the project's file
    is not changed; a list with problems is refused and writes nothing."""
    import json
    client, folder = make_project(tmp_path, 1)
    before = classes.read(folder)["text"]
    shown = classes.parse(classes.DEFAULT_FILE.read_text())
    shown["classes"] = shown["classes"] + [{"id": 40, "name": "sea cucumber", "kind": "object", "prompts": ["sea cucumber"]}]
    r = client.post("/p/p/classes/sets/save", data={"set_name": "edited", "data": json.dumps(shown)}, follow_redirects=False)
    assert "Saved+as+set" in r.headers["location"]
    saved = classes.parse((tmp_path / "data" / "class_sets" / "edited.yaml").read_text())
    assert "sea cucumber" in [c["name"] for c in saved["classes"]]
    assert classes.read(folder)["text"] == before                       # the project's file is untouched
    bad = {**shown, "classes": shown["classes"] + [{"id": 40, "name": "dup id", "kind": "object", "prompts": ["x"]}]}
    r = client.post("/p/p/classes/sets/save", data={"set_name": "bad", "data": json.dumps(bad)}, follow_redirects=False)
    assert "error=" in r.headers["location"] and not (tmp_path / "data" / "class_sets" / "bad.yaml").exists()
    assert 'name="data"' in client.get("/p/p/classes").text and "classFormPayload" in client.get("/p/p/classes").text


def test_a_set_is_shown_loaded_on_choice_and_save_edits_it(tmp_path):
    """D125k (Nick 2026-12-02): the list shows the set the classes came from; choosing one loads it (no Load
    button); Save on the Classes page also saves the set, built-in ones too (a copy in the data dir: the app's
    file never changes), so loading it again gives the edits."""
    import json
    client, folder = make_project(tmp_path, 1)
    assert '<option value="" selected disabled>' in client.get("/p/p/classes").text   # nothing loaded yet
    client.post("/p/p/classes/sets/load", data={"set_name": "Reef Check simplified"})
    page = client.get("/p/p/classes").text
    assert '<option value="Reef Check simplified" selected>' in page and 'onchange="this.form.submit()"' in page
    form = json.loads(page.split('id="class-form-data">')[1].split("</script>")[0])
    assert form["save"].endswith("?set=Reef+Check+simplified")
    built = (class_sets.BUILT_IN / "Reef Check simplified.yaml").read_text()
    body = {"settings": form["settings"], "classes": [c for c in form["classes"] if c["name"] != "anemone"]}
    r = client.post(form["save"], json=body)
    assert r.status_code == 200 and "and set" in r.json()["note"]
    assert (class_sets.BUILT_IN / "Reef Check simplified.yaml").read_text() == built        # the app's file: unchanged
    assert {"name": "Reef Check simplified", "built_in": True, "edited": True} in class_sets.list_sets(tmp_path / "data")
    assert "Reef Check simplified (edited)" in client.get("/p/p/classes").text
    # another project loads the edited set
    client.post("/projects", data={"name": "q"})
    client.post("/p/q/classes/sets/load", data={"set_name": "Reef Check simplified"})
    q = tmp_path / "data" / "projects" / "q"
    assert "anemone" not in [c["name"] for c in classes.read(q)["data"]["classes"]]
    # Save on the Labeling page (no set) saves only classes.yaml
    assert "note" not in client.post("/p/p/labeling/classes/form", json=body).json()
def test_a_class_keeps_the_colour_picked_for_it(tmp_path):
    """D125l (Nick 2026-12-02): the built-in sets use Nick's palette; a colour picked on the Classes page is saved
    in classes.yaml and used for masks, legends and export; a bad colour is refused; no colour = the old one by id."""
    import json
    client, folder = make_project(tmp_path, 1)
    client.post("/p/p/classes/sets/load", data={"set_name": "Reef Check simplified"})
    data = classes.read(folder)["data"]
    assert {c["name"]: c["colour"] for c in data["classes"]}["urchin"] == "#e0218a"
    assert classes.colour(1, data["classes"]) == "#e0218a" and classes.colour(1) == classes.PALETTE[0]
    form = json.loads(client.get("/p/p/classes").text.split('id="class-form-data">')[1].split("</script>")[0])
    assert form["brand"] == classes.BRAND
    body = {"settings": form["settings"], "classes": [{**c, "colour": "#123456"} if c["name"] == "fish" else c
                                                      for c in form["classes"]]}
    assert client.post("/p/p/labeling/classes/form", json=body).status_code == 200
    fish = next(c for c in classes.read(folder)["data"]["classes"] if c["name"] == "fish")
    assert fish["colour"] == "#123456"
    unit = next(u for u in classes.run_units(classes.read(folder)["data"]["classes"]) if u["key"] == "fish")
    from app.stages import label
    from app.sam import results
    assert label.unit_colour(unit) == "#123456"
    st = classes.read(folder)["data"]["settings"]
    assert results.settings_key(unit, st) == results.settings_key({**unit, "colour": None}, st)   # no SAM re-run
    bad = {**body, "classes": [{**c, "colour": "red"} for c in body["classes"]]}
    r = client.post("/p/p/labeling/classes/form?check=1", json=bad)
    assert r.status_code == 400 and "colour must be like" in r.text


def test_the_form_check_never_saves_on_the_classes_page(tmp_path):
    """QE-style guard found by builder 14: with ?set=… in the save URL, the live check must still only check."""
    import json
    from pathlib import Path
    client, folder = make_project(tmp_path, 1)
    client.post("/p/p/classes/sets/load", data={"set_name": "Reef Check simplified"})
    form = json.loads(client.get("/p/p/classes").text.split('id="class-form-data">')[1].split("</script>")[0])
    js = (Path(__file__).parents[1] / "app" / "web" / "static" / "classform.js").read_text()
    assert 'F.save + (F.save.includes("?") ? "&" : "?") + "check=1"' in js
    before = (folder / "classes.yaml").read_text()
    body = {"settings": form["settings"], "classes": form["classes"][:-1]}
    r = client.post(form["save"] + "&check=1", json=body)
    assert r.status_code == 200 and (folder / "classes.yaml").read_text() == before
    assert not (tmp_path / "data" / "class_sets" / "Reef Check simplified.yaml").exists()


def test_an_edited_built_in_set_can_be_reset_and_the_edits_are_kept(tmp_path):
    """QE 14's nit on 252: Reset puts an edited built-in set back to the built-in one; the edited copy moves to
    class_sets/replaced/ (never erased); this project's classes.yaml is not changed; a set that is not an edited
    built-in one cannot be reset."""
    import json
    client, folder = make_project(tmp_path, 1)
    client.post("/p/p/classes/sets/load", data={"set_name": "Reef Check simplified"})
    assert 'id="set-reset"' not in client.get("/p/p/classes").text                         # not edited: no Reset
    form = json.loads(client.get("/p/p/classes").text.split('id="class-form-data">')[1].split("</script>")[0])
    body = {"settings": form["settings"], "classes": [c for c in form["classes"] if c["name"] != "anemone"]}
    client.post(form["save"], json=body)
    assert 'id="set-reset"' in client.get("/p/p/classes").text
    mine = (folder / "classes.yaml").read_text()
    r = client.post("/p/p/classes/sets/reset", data={"set_name": "Reef Check simplified"}, follow_redirects=True)
    assert "reset to built-in" in r.text and "class_sets/replaced/Reef Check simplified." in r.text and 'id="set-reset"' not in r.text
    data = tmp_path / "data"
    assert {"name": "Reef Check simplified", "built_in": True, "edited": False} in class_sets.list_sets(data)
    kept = list((data / "class_sets" / "replaced").glob("Reef Check simplified.*.yaml"))
    assert len(kept) == 1 and "anemone" not in kept[0].read_text()                         # the edits, kept
    assert (folder / "classes.yaml").read_text() == mine                                    # this project: unchanged
    for name, why in (("Reef Check simplified", "not edited"), ("mine", "not a built-in set"),
                      ("../projects/p/classes", "1-60 letters")):
        r = client.post("/p/p/classes/sets/reset", data={"set_name": name}, follow_redirects=True)
        assert why in r.text
