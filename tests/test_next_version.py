"""D244: stills of a dataset that were corrected in a project of their own go back into that dataset's next version."""

import csv
import json
import re
import shutil

import pytest

from app import db
from app.annotate import dataset, missing, next_version, split
from app.datasets import correct, loaders, versions
from app.review import state
from app.sam import classes
from app.stages import label
from tests.test_annotate_cleanup import cu, wait_for   # noqa: F401 (fixture: a project with SAM masks)
from tests.test_annotate_dataset import post, typed
from tests.test_annotate_label import files
from tests.test_annotate_media import text_of
from tests.test_mobile_app import phone_client
from tests.test_phone_missing import TINY, acts

URL = "/p/p/annotate/dataset"


def everything(folder):
    return {str(p.relative_to(folder)): p.read_bytes() for p in sorted((folder / "datasets").rglob("*")) if p.is_file()}


@pytest.fixture
def two(cu, monkeypatch):   # noqa: F811
    """(client, the project with one still to correct, the project "big" with d-004 of that still and another one, conn)."""
    client, folder = cu
    typed(client, folder, monkeypatch)[0].close()
    post(client, client.get(URL).text, "Split by whole dives", a=50)
    assert wait_for(lambda: dataset.made(folder.parents[1]), 60)
    assert wait_for(lambda: 'id="an-ds-run"' not in client.get(URL).text, 30)                 # its job has ended too
    client.post("/projects", data={"name": "big"})
    big = folder.parent / "big"
    shutil.move(folder / "datasets", big / "datasets")
    v = big / "datasets" / "v1"
    m, coco = (json.loads((v / n).read_text()) for n in ("manifest.json", "detector_coco.json"))
    for x in (m["frames"][0], coco["images"][0]):                       # a place d-004 itself leaves out
        x["ignore_boxes"] = [[1, 1, 10, 10]]
    (v / "detector_coco.json").write_text(json.dumps(coco))
    m["files"]["detector_coco.json"] = versions.sha256_file(v / "detector_coco.json")
    (v / "manifest.json").write_text(json.dumps({**m, "dataset_id": "d-004", "made_by": "a script"}))
    monkeypatch.setattr(label, "ADD_PREDICTOR", "tests.fake_sam:FakeClickPredictor")
    conn = db.connect(folder / "state.sqlite")
    conn.execute("UPDATE frames SET status = 'rejected' WHERE file = ?", (files(folder)[1],))
    conn.commit()
    yield client, folder, big, conn
    conn.close()


def create(client, html, **k):
    d = {n: re.search(rf'name="{n}" value="([^"]*)"', html)[1] for n in ("into", "seen")}
    return client.post(URL + "/run", data={**d, **k}, follow_redirects=False).headers["location"]


def made(big, n):
    assert wait_for(lambda: len(versions.list_versions(big)) == n, 60)
    return versions.list_versions(big)[-1]


def test_the_corrected_still_goes_into_the_next_version(two):
    client, folder, big, conn = two
    f, other = files(folder)
    before, data = everything(big), classes.read(folder)["data"]["classes"]
    html = client.get(URL).text
    assert "Next version of d-004" in html and "Create d-005" in html and "Your 1 still<" in html
    m, tok = phone_client(client, folder.parents[1])
    act = acts(m, f"/a/{tok}/p/p/annotate", f)
    act(what="add", box=TINY, class_id=1)                                                  # a missing urchin, drawn on the phone
    act(what="send")
    assert wait_for(lambda: len(state.final(folder, conn, f, data)["objects"]) == 2, 60)
    missing.add(folder, f, [100, 0, 200, 50], None, 320, 240)
    html = client.get(URL).text
    words = text_of(html)
    assert re.search(r"Your 1 still d-004 d-005 purple urchin 1 2 Ignored areas 1 2 All stills d-004 d-005 Train 1 1 Validate 1 1 Test 0 0", words), words
    assert "Create d-005" in m.get(f"/a/{tok}{URL}").text
    assert "error" not in create(client, html)
    new, old = made(big, 2), json.loads(before["datasets/v1/manifest.json"])
    assert {k: v for k, v in everything(big).items() if k in before} == before             # d-004 and its pictures as they were
    assert new["dataset_id"] == "d-005" and new["previous"] == 1 and new["name"] == "Split by whole dives" and new["made_by"] == "a script"
    a, b = ({x["file"]: x for x in v["frames"]} for v in (old, new))
    assert list(a) == list(b) and b[other] == a[other]
    assert {k: b[f][k] for k in ("image", "split", "group", "source", "seg_mask")} == {k: a[f][k] for k in ("image", "split", "group", "source", "seg_mask")}
    assert b[f]["checked_classes"] == [c for c in b[f]["checked_classes"] if c in {x["id"] for x in new["classes"]}]
    assert new["groups"] == old["groups"] and new["corrected_from"]["project"] == "p" and new["corrected_from"]["dataset_id"] == "d-004"
    got = next(s for s in loaders.detector_samples(big, 2, b[f]["split"], [1])["samples"] if s["file"] == f)
    assert len(got["boxes"]) == 2 and [100, 0, 100, 50] in got["ignore"]
    was, now = (json.loads(everything(big)[f"datasets/v{n}/detector_coco.json"]) for n in (1, 2))
    pick = [[{k: v for k, v in x.items() if k != "id"} for x in c["annotations"] if x["image_id"] == next(i["id"] for i in c["images"] if i["file_name"] == other)] for c in (was, now)]
    assert pick[0] == pick[1] and pick[0]
    rows = [list(csv.DictReader(everything(big)[f"datasets/v{n}/frame_metrics.csv"].decode().splitlines())) for n in (1, 2)]
    assert [r for r in rows[0] if r["frame"] == other] == [r for r in rows[1] if r["frame"] == other]
    assert all(versions.sha256_file(big / "datasets" / "v2" / k) == v for k, v in new["files"].items())
    html = client.get(URL).text                                                          # made: nothing more to press
    assert "✓ d-005" in html and "Next version of d-004" in html and 'purple urchin</td><td>1</td><td><b>2</b>' in html
    assert "✓ 05" in text_of(client.get("/p/p/annotate/media").text) and "d-005" in client.get("/p/p/annotate/media").text
    assert "error" in create(client, html)
    # an area taken back leaves again; what d-004 itself had left out stays
    missing.remove(folder, conn, None, f, missing._read(folder / "leave_out.json")[f][0]["id"])
    html = client.get(URL).text
    assert "Create d-006" in html and "Next version of d-005" in html
    assert re.search(r"Ignored areas</td><td>2</td><td><b>1</b>", html)
    create(client, html)
    b = {x["file"]: x for x in made(big, 3)["frames"]}
    assert b[f]["ignore_boxes"] == a[f]["ignore_boxes"] and b[other] == a[other]


def test_new_dataset_is_the_page_as_before(two):
    client, folder, big, conn = two
    html = client.get(URL + "?new=1").text
    assert 'name="split"' in html and "Next version of d-004" in html and "Create dataset" in html
    shutil.rmtree(big / "datasets")
    assert "Next version" not in client.get(URL).text


def test_only_a_dataset_with_the_same_stills_and_classes_is_offered(two):
    client, folder, big, conn = two
    f, data = files(folder)[0], classes.read(folder)["data"]["classes"]
    data_dir = folder.parents[1]
    assert next_version.holder(data_dir, folder, [f], data)[1]["dataset_id"] == "d-004"
    assert next_version.holder(data_dir, folder, [f, "x.jpg"], data) is None
    assert next_version.holder(data_dir, folder, [f], [*data, {"id": 99, "name": "crab", "kind": "object"}]) is None
    assert next_version.holder(data_dir, big, [f], data) is None                           # its own project makes new ones
    p = folder / "frames" / f
    p.write_bytes(p.read_bytes() + b"x")                                                   # another picture with that name
    assert next_version.holder(data_dir, folder, [f], data) is None


def test_a_page_left_open_and_a_damaged_version_make_nothing(two):
    client, folder, big, conn = two
    f, html = files(folder)[0], client.get(URL).text
    missing.add(folder, f, [100, 0, 200, 50], None, 320, 240)
    assert "changed" in create(client, html)
    assert len(versions.list_versions(big)) == 1
    v = split.view(folder, conn, [f], classes.read(folder)["data"]["classes"])
    from app.export import writers
    assert writers.run(folder, conn, use_filter=False, only=v["approved"])["ok"]
    mask = big / "datasets" / "v1" / "seg_masks" / next(x["seg_mask"] for x in versions.list_versions(big)[0]["frames"] if x["file"] != f)
    mask.write_bytes(mask.read_bytes() + b"x")
    create(client, client.get(URL).text)                                                   # the reason stands on the page, on both sizes
    assert wait_for(lambda: "changed by hand" in client.get(URL).text, 60)
    m, tok = phone_client(client, folder.parents[1])
    assert "changed by hand" in m.get(f"/a/{tok}{URL}").text and "changed by hand" in m.get(f"/a/{tok}/jobs").text
    coco = big / "datasets" / "v1" / "detector_coco.json"
    coco.write_text(coco.read_text() + " ")
    for what in ("detector_coco.json", mask.name):                                         # one changed file each time
        with pytest.raises(versions.FreezeError, match=what + ".* changed by hand"):
            correct.write(big, 1, folder, [f], "d-005")
        coco.write_text(coco.read_text().rstrip())
    assert len(versions.list_versions(big)) == 1


def test_a_mask_not_listed_and_a_version_already_followed_make_nothing(two):
    client, folder, big, conn = two
    f = files(folder)[0]
    create(client, client.get(URL).text)
    assert made(big, 2)["corrected_from"]["number"] == 1
    with pytest.raises(versions.FreezeError, match="d-005 was made of d-004 in the meantime"):       # a second project's order
        correct.write(big, 1, folder, [f], "d-006")
    p = big / "datasets" / "v2" / "manifest.json"
    m = json.loads(p.read_text())
    mask = next(x["seg_mask"] for x in m["frames"] if x["file"] != f)
    del m["files"][f"seg_masks/{mask}"]
    p.write_text(json.dumps(m))
    with pytest.raises(versions.FreezeError, match="does not list the mask of"):
        correct.write(big, 2, folder, [f], "d-006")
    assert [v["number"] for v in versions.list_versions(big)] == [1, 2] and not (big / "datasets" / "v3").exists()
