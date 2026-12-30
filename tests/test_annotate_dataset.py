"""Annotate, Dataset (sprint AN, D189): the checked stills become one frozen dataset with its own ID, built to Nick's
approved mockup of 2026-12-15."""

import json
import sqlite3

from app.annotate import cleanup, dataset
from app.datasets import versions
from app.review import state
from app.sam import classes
from tests.test_annotate_cleanup import cu  # noqa: F401  (the fixture: a project with 2 stills labeled)
from tests.test_annotate_label import files
from tests.test_annotate_media import text_of
from tests.test_clips import wait_for


def test_ids_count_per_letter_across_projects(tmp_path):
    for proj, n, did in (("a", 1, "s-001"), ("a", 2, "s-003"), ("b", 1, "d-002"), ("b", 2, "")):
        v = tmp_path / "projects" / proj / "datasets" / f"v{n}"
        v.mkdir(parents=True)
        (tmp_path / "projects" / proj / "project.json").write_text("{}")
        m = {"number": n, "name": "", "created": "2026-12-15T10:00:00", "frames": [{}] * 3,
             "counts": {"classes": [{"objects": {"train": 2, "valid": 1, "test": 0}},
                                    {"objects": {"train": 0, "valid": 0, "test": 0}}]}}
        if did:
            m["dataset_id"] = did
        (v / "manifest.json").write_text(json.dumps(m))
    assert [d["id"] for d in dataset.made(tmp_path)] == ["s-003", "s-001", "d-002"]    # a version without an ID: not listed
    assert dataset.made(tmp_path)[0] | {} == {"id": "s-003", "name": "", "date": "2026-12-15", "stills": 3,
                                              "objects": 3, "classes": 1, "project": "a", "number": 2}
    assert dataset.next_id(tmp_path) == "s-004" and dataset.next_id(tmp_path, "d") == "d-003"
    assert dataset.next_id(tmp_path / "none") == "s-001"


def test_only_checked_stills_and_create_dataset(cu, monkeypatch):
    client, folder = cu
    words = text_of(client.get("/p/p/annotate/dataset").text)
    assert words.startswith("Annotate 0 of 2 stills checked ✓ 01 Add media 2 stills")
    assert ("05 Dataset not made ID s-001 masks · from SAM Name Create dataset ~1 s Class Objects Total · 0 stills 0 "
            "Datasets ID Name Date Stills Objects Classes Status ← Clean up Train →") in words
    r = client.post("/p/p/annotate/dataset/run", data={"ds_name": "x"}, follow_redirects=False)
    assert "finish+Clean+up" in r.headers["location"]
    monkeypatch.setattr(cleanup, "JUDGE_HOOK", "tests.test_annotate_cleanup:yes")
    client.post("/p/p/annotate/cleanup/run", data={"precheck": "1"})      # Pre-check says yes: nothing left to check
    assert wait_for(lambda: 'id="an-cu-note"' not in client.get("/p/p/annotate/cleanup").text, 30)
    assert "Total · 0 stills" in text_of(client.get("/p/p/annotate/dataset").text)     # urchins with no type yet
    data = classes.read(folder)["data"]["classes"]
    purple = next(c["id"] for c in data if c["name"] == "purple urchin")
    conn = sqlite3.connect(folder / "state.sqlite")
    conn.row_factory = sqlite3.Row
    for f in files(folder):
        state.set_class(conn, folder, f, state.final(folder, conn, f, data)["untagged"], purple, data)
    conn.close()
    words = text_of(client.get("/p/p/annotate/dataset").text)
    assert words.startswith("Annotate 2 stills · all checked")
    assert "Class Objects purple urchin 2 Total · 2 stills 2 Datasets" in words
    client.post("/p/p/annotate/dataset/run", data={"ds_name": "  first   set "})
    assert wait_for(lambda: dataset.made(folder.parents[1]), 60)
    m = versions.list_versions(folder)[-1]
    assert m["dataset_id"] == "s-001" and m["name"] == "first set" and len(m["frames"]) == 2   # = the page's Total
    assert wait_for(lambda: "data-running" not in client.get("/p/p/annotate/dataset").text
                    and "Create dataset ~" in text_of(client.get("/p/p/annotate/dataset").text), 30)
    words = text_of(client.get("/p/p/annotate/dataset").text)
    assert "05 Dataset s-001 ID s-002 masks · from SAM" in words
    assert "Status s-001 first set 20" in words and " 2 2 1 FROZEN ← Clean up Train →" in words
    assert "✓ 05" in text_of(client.get("/p/p/annotate/media").text)


def test_an_older_version_without_an_id_does_not_swallow_create(cu, monkeypatch):
    client, folder = cu
    monkeypatch.setattr(cleanup, "JUDGE_HOOK", "tests.test_annotate_cleanup:yes")
    client.post("/p/p/annotate/cleanup/run", data={"precheck": "1"})
    assert wait_for(lambda: 'id="an-cu-note"' not in client.get("/p/p/annotate/cleanup").text, 30)
    data = classes.read(folder)["data"]["classes"]
    purple = next(c["id"] for c in data if c["name"] == "purple urchin")
    conn = sqlite3.connect(folder / "state.sqlite")
    conn.row_factory = sqlite3.Row
    for f in files(folder):
        state.set_class(conn, folder, f, state.final(folder, conn, f, data)["untagged"], purple, data)
        state.accept(conn, folder, f, data)
    accepted_first = files(folder)[0]
    state.reopen(conn, files(folder)[1])
    from app.export import writers
    assert writers.run(folder, conn)["ok"]
    conn.close()
    assert versions.freeze(folder)["new"]                    # an old-style version, no ID, same content as below
    words = text_of(client.get("/p/p/annotate/dataset").text)
    assert "Total · 2 stills 2 Datasets" in words and accepted_first in files(folder)
    client.post("/p/p/annotate/dataset/run", data={})
    assert wait_for(lambda: dataset.made(folder.parents[1]), 60)
    assert [v.get("dataset_id") for v in versions.list_versions(folder)] == [None, "s-001"]
    assert len(versions.list_versions(folder)[-1]["frames"]) == 2


def test_the_id_is_taken_when_the_job_freezes(tmp_path):
    p = dataset.job_params(tmp_path, ["a.jpg"], " x ")
    assert p == {"folder": str(tmp_path), "files": ["a.jpg"], "name": "x", "letter": "s"}


def test_step_4_counts_follow_review_answers(cu):
    client, folder = cu
    assert "04 Clean up 4 to check" in text_of(client.get("/p/p/annotate/media").text)
    assert "04 Clean up 4 to check" in text_of(client.get("/p/p/annotate/review").text)     # from the cache
    data = classes.read(folder)["data"]["classes"]
    conn = sqlite3.connect(folder / "state.sqlite")
    conn.row_factory = sqlite3.Row
    f = files(folder)[0]
    state.keep(conn, folder, f, [m["mask_id"] for m in state.final(folder, conn, f, data)["objects"]][:1])
    conn.close()
    assert "04 Clean up 3 to check" in text_of(client.get("/p/p/annotate/media").text)


def test_annotate_dataset_export_skips_the_v1_in_use_rule(tmp_path, monkeypatch):
    """QC PR 330: the merged v1 rule (label.in_use: of an OWL-screened video only its OWL frames) must not drop stills
    Annotate sliced; Annotate's Dataset exports every accepted kept still, as its pages count them."""
    import inspect
    import pytest
    from app import db
    from app.annotate import dataset_worker
    from app.export import writers
    from app.stages import label
    from tests.test_export_page import accept_all
    from tests.test_review_page import labeled
    client, folder = labeled(tmp_path)
    accept_all(client)
    monkeypatch.setattr(label, "in_use", lambda folder, conn: (lambda file, video: False))   # nothing "in use"
    class_list = classes.read(folder)["data"]["classes"]
    conn = db.connect(folder / "state.sqlite")
    try:
        with pytest.raises(writers.ExportError):
            writers.build(folder, conn, class_list, tmp_path / "a")
        summary = writers.build(folder, conn, class_list, tmp_path / "b", use_filter=False)
    finally:
        conn.close()
    assert summary and len(json.loads((tmp_path / "b" / "detector_coco.json").read_text())["images"]) == \
        len(writers.accepted_frames(sqlite3.connect(folder / "state.sqlite")))
    assert "use_filter=False" in inspect.getsource(dataset_worker)
