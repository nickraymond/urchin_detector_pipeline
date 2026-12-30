"""S8 bite 2a: the Datasets page and the freeze job, on a real export (fake SAM, synthetic
frames) made through the app's own pages, so the version reads exactly what Export writes."""

import json

from tests.test_clips import wait_for
from tests.test_export_page import accept_all
from tests.test_review_page import labeled


def test_freeze_from_the_page_on_a_real_export(tmp_path):
    client, folder = labeled(tmp_path)
    page = client.get("/p/p/datasets").text
    assert "No dataset made yet" in page and "No dataset yet" in page
    assert 'href="/p/p/datasets"' in client.get("/p/p/advanced").text   # AN (D182): older pages under Advanced
    r = client.post("/p/p/datasets/freeze", data={}, follow_redirects=False)
    assert r.status_code == 303 and "No+export+yet" in r.headers["location"]
    accept_all(client)
    client.post("/p/p/export/start")
    assert wait_for(lambda: "Last export" in client.get("/p/p/export").text, 60)
    # refused while the export job is still finishing, accepted once it has ended
    def freeze():
        return client.post("/p/p/datasets/freeze", data={"version_name": "first try"},
                           follow_redirects=False).headers["location"]
    seen = []
    assert wait_for(lambda: seen.append(freeze()) or seen[-1] == "/p/p/datasets", 60)
    assert all("export+is+queued+or+running" in s for s in seen[:-1])
    assert wait_for(lambda: "<strong>Dataset 001</strong></td><td>first try</td>" in client.get("/p/p/datasets").text, 60)
    page = client.get("/p/p/datasets").text
    m = json.loads((folder / "datasets" / "v1" / "manifest.json").read_text())
    assert "purple urchin" in page and "Splits from the export" in page   # Nick: no hash line
    assert len(m["frames"]) == 2 and sum(m["counts"]["frames"].values()) == 2
    assert {c["name"] for c in m["classes"]} >= {"unknown", "purple urchin", "kelp"}
    for f in m["frames"]:
        assert (folder / "datasets" / "images" / f["image"]).is_file()
        assert (folder / "datasets" / "v1" / "seg_masks" / f["seg_mask"]).is_file()
    assert "Freeze a dataset version" in client.get("/jobs").text
    # the same export again: the job says so and no version 2 appears
    client.post("/p/p/datasets/freeze", data={})
    assert wait_for(lambda: "nothing changed since version 1" in client.get("/jobs").text, 60)
    assert not (folder / "datasets" / "v2").exists()
    # a name that is too long is refused before any job
    r = client.post("/p/p/datasets/freeze", data={"version_name": "x" * 81}, follow_redirects=False)
    assert "too+long" in r.headers["location"]


def test_create_dataset_exports_and_freezes_in_one_step(tmp_path):
    """Nick, 2026-12-08 5:19 PM ("if I want to export I want to freeze for this tool"): one Create dataset button; one
    job exports and, when the checks pass, freezes the next dataset with its ID. Refused with no accepted frame."""
    client, folder = labeled(tmp_path)
    page = client.get("/p/p/datasets").text
    assert ">Create dataset</button>" in page and 'action="/p/p/datasets/create"' in page
    assert "Freeze a version" not in page and "/export/start" not in page
    r = client.post("/p/p/datasets/create", data={}, follow_redirects=False)
    assert "No+accepted+frames" in r.headers["location"]
    accept_all(client)
    bench = folder.parents[1] / "benchmark.json"          # QC PR 351: a file that can't be read stops both buttons
    bench.write_text("{")
    for button in ("create", "freeze"):
        r = client.post(f"/p/p/datasets/{button}", data={}, follow_redirects=False)
        assert "benchmark.json" in r.headers["location"] or "No+export+yet" in r.headers["location"]
    bench.unlink()
    r = client.post("/p/p/datasets/create", data={"version_name": "one step"}, follow_redirects=False)
    assert r.headers["location"] == "/p/p/datasets#create"
    assert wait_for(lambda: "<strong>Dataset 001</strong></td><td>one step</td>" in client.get("/p/p/datasets").text, 60)
    assert wait_for(lambda: "Dataset 001 created: 2 frames" in client.get("/p/p/datasets").text, 60)
    assert (folder / "export" / "summary.json").is_file() and (folder / "datasets" / "v1" / "manifest.json").is_file()
    client.post("/p/p/datasets/create", data={})
    assert wait_for(lambda: "nothing changed since Dataset 001" in client.get("/p/p/datasets").text, 60)
    assert not (folder / "datasets" / "v2").exists()
    r = client.post("/p/p/datasets/create", data={"version_name": "x" * 81}, follow_redirects=False)
    assert "too+long" in r.headers["location"]


def test_page_shows_what_training_will_see(tmp_path):
    """Bite 2b: on a synthetic export with review flags set, the page shows the numbers of
    app/datasets/view.py, and the class choice in the address changes them."""
    from tests.test_dataset_loaders import frozen
    from tests.test_preview import make_project
    client, folder = make_project(tmp_path, 1)
    frozen(folder)
    page = client.get("/p/p/datasets").text
    assert "What training will see (detector)" in page
    assert "<td>purple urchin</td><td>22 (11)</td><td>8 (4)</td><td>0 (0)</td><td>30</td>" in page
    assert "<b>under</b>: 120 more" in page and "6 objects on 3 frames" in page
    assert "1 frame(s) left out by the split check" in page
    assert "4 frame(s) with a class not fully checked" in page
    # counted by the trainer's rule: frames where only some picked classes are fully checked
    assert "for its labeled boxes only" in page and "3 frame(s) with this choice" in page   # D66
    assert "every class picked above" in page
    assert "<b>11</b> + 1 for their boxes only (2 left out)" in page
    stars = client.get("/p/p/datasets?classes=3").text
    assert "<td>purple urchin</td><td>22 (11)</td>" not in stars and "frame(s) with this choice" not in stars
    assert "<td>sea star</td><td>0 (11)</td>" in stars
    assert "not object classes" in client.get("/p/p/datasets?classes=9").text


def test_review_one_datasets_test_frames(tmp_path):
    """Nick, 2026-12-08 6:43 PM: review only a dataset's test frames before the scores count. The Dataset page links
    to Review labels with ?dataset=N&split=test; frames of that split not in the review list are named, not hidden."""
    from tests.test_dataset_loaders import frozen
    from tests.test_preview import make_project
    client, folder = make_project(tmp_path, 1)
    frozen(folder)
    assert 'href="/p/p/labels?dataset=1&split=test"' in client.get("/p/p/datasets").text
    page = client.get("/p/p/labels?dataset=1&split=test").text
    assert 'id="only-set"' in page and "Dataset 001's test frames" in page and "Show every frame" in page
    assert "cannot be read" in client.get("/p/p/labels?dataset=9&split=test").text
    assert 'id="only-set"' not in client.get("/p/p/labels?dataset=1&split=nope").text
