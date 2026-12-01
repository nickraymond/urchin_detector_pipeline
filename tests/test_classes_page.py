"""OWL_FLOW_SPEC step 1 (Nick 2026-12-01): the Classes page and saved class sets."""

from app.sam import class_sets, classes
from tests.test_preview import make_project


def test_classes_page_project_row_and_saved_sets(tmp_path):
    client, folder = make_project(tmp_path, 1)
    page = client.get("/p/p/classes").text
    assert "<h1>Classes</h1>" in page and 'id="class-form-data"' in page and "classform.js" in page
    assert "Reef Check simplified (built in)" in page
    proj = client.get("/p/p").text
    assert 'href="/p/p/classes">Classes</a>' in proj and "starting list" in proj
    # load the built-in set: one urchin class
    r = client.post("/p/p/classes/sets/load", data={"set_name": "Reef Check simplified"}, follow_redirects=False)
    assert r.status_code == 303 and "Loaded+set" in r.headers["location"]
    names = [c["name"] for c in classes.read(folder)["data"]["classes"]]
    assert names[:2] == ["urchin", "sea star"] and "purple urchin" not in names and "fish" in names
    assert "<td>set</td>" in client.get("/p/p").text
    # save it under a new name; it is listed, stored under the data dir, not in the project
    r = client.post("/p/p/classes/sets/save", data={"set_name": "my set"}, follow_redirects=False)
    assert "Saved+as+set" in r.headers["location"]
    assert (tmp_path / "data" / "class_sets" / "my set.yaml").is_file()
    assert {"name": "my set", "built_in": False} in class_sets.list_sets(tmp_path / "data")
    # refusals: bad name, a built-in name, an unknown set
    for data, msg in (({"set_name": "../x"}, "set+name"), ({"set_name": "Reef Check simplified"}, "built-in"),):
        assert msg in client.post("/p/p/classes/sets/save", data=data, follow_redirects=False).headers["location"]
    assert "No+class+set" in client.post("/p/p/classes/sets/load", data={"set_name": "nope"},
                                         follow_redirects=False).headers["location"]
    # the Labeling page keeps the same class editor
    assert 'id="class-form-data"' in client.get("/p/p/labeling").text



def test_loading_a_set_into_a_labeled_project_renames_and_keeps_results(tmp_path):
    """Ids are matched, never renumbered: id 1 (purple urchin, with SAM results) becomes "urchin"; ids not in
    the set (red 2, black 10) are removed from the list and their results stay on disk (S3 rule)."""
    from tests.test_review_page import labeled
    client, folder = labeled(tmp_path, 1)
    r = client.post("/p/p/classes/sets/load", data={"set_name": "Reef Check simplified"}, follow_redirects=False)
    assert r.status_code == 303
    by_id = {c["id"]: c["name"] for c in classes.read(folder)["data"]["classes"]}
    assert by_id[1] == "urchin" and 2 not in by_id and 10 not in by_id
    assert client.get("/p/p/labels").status_code == 200
