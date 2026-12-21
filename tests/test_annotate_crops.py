"""One crop per camera (D199): set on the phone, used by OWL and SAM, boxes and masks stay in whole-picture pixels."""

import json
import re
import sqlite3

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageOps

from app import images
from app.annotate import crops, owl_stills, phone, phone_server
from app.sam import results
from app.stages import extract, label
from tests.fake_owl import calls
from tests.test_annotate_label import files, lab  # noqa: F401  (the fixture)
from tests.test_clips import wait_for


@pytest.fixture
def cam(lab, tmp_path):  # noqa: F811
    """The label fixture with its three 320 x 240 stills from one camera; an urchin-coloured block (tests/fake_sam.py) at (40, 60)-(100, 110) on s0."""
    client, folder = lab
    for f in files(folder)[:1]:
        p = extract.find_file(folder, f)
        im = Image.new("RGB", (320, 240), (90, 110, 100))
        im.paste((200, 30, 200), (40, 60, 100, 110))
        im.save(p, quality=100, subsampling=0)
    (tmp_path / "transect" / "nereus_import.json").write_text(json.dumps({
        "org_id": "o", "failed": {}, "cameras": {"cam-1": "CAM_0003"},
        "files": {f"s{i}.jpg": {"camera_id": "cam-1", "captured_at": f"2026-12-1{i}T10:00:00Z"} for i in range(3)}}))
    return client, folder, folder.parent.parent


CAM = "o/cam-1"


def put(data, box, first="2026-12-10T10:00:00Z", last="2026-12-12T10:00:00Z"):
    crops.save(data, CAM, "CAM_0003", box, first, last)


def run_all(client, folder):
    client.post("/p/p/annotate/label/run", data={"mode": "all", "i": "0", "sam": "1"})
    assert wait_for(lambda: label.labeled_frames(folder, files(folder)) and "data-running" not in
                    client.get("/p/p/annotate/label").text, 60)


def test_the_box_maths():
    px = crops.pixels([0.25, 0.5, 0.75, 1.0], 400, 200)
    assert px == (100, 100, 300, 200)
    b = [["ship", 0.9, [0.3, 0.6, 0.5, 0.8]]]
    back = crops.out_of(crops.into(b, px, 400, 200), px, 400, 200)
    assert back[0][2] == pytest.approx(b[0][2])
    assert crops.into([["ship", 0.9, [0.0, 0.0, 0.1, 0.1]]], px, 400, 200) == []              # outside
    assert crops.into([["ship", 0.9, [0.2, 0.6, 0.4, 0.8]]], px, 400, 200)[0][2][0] == 0.0    # cut at the edge
    half = [0, 0.4, 1, 0.8]
    assert crops.covers(None, half) and crops.covers(half, [0, 0.5, 1, 0.7])
    assert not crops.covers(half, [0, 0.3, 1, 0.8]) and not crops.covers(half, None)
    for bad in ([0, 0, 0.01, 1], [0.5, 0.5, 0.2, 0.9], [float("nan"), 0, 1, 1]):
        with pytest.raises(ValueError):
            crops.checked(bad)


def test_a_damaged_file_stops_the_run(tmp_path):
    assert crops.read(tmp_path) == {}
    (tmp_path / crops.FILE).write_text('{"cam-1": {"name": "x"}}')
    with pytest.raises(ValueError, match="cannot be read"):
        crops.read(tmp_path)


def test_owl_and_sam_look_only_inside_the_crop(cam):
    client, folder, data = cam
    s0, s1, s2 = files(folder)
    assert crops.cameras(folder, [s0]) == {s0: (CAM, "CAM_0003", "2026-12-10T10:00:00Z")}
    crop = [0.0, 0.2, 0.5, 0.75]                                   # 160 x 132 of 320 x 240: s0's block is inside
    put(data, crop)
    run_all(client, folder)
    assert (folder / "owl_calls.txt").read_text().split() == ["160x132"] * 3
    own = owl_stills.read(folder, s0)
    assert own["crop"] == crop
    for _, _, b in own["boxes"]:
        assert b[0] >= crop[0] and b[1] >= crop[1] and b[2] <= crop[2] and b[3] <= crop[3]
    raw = results.read(folder, s0)
    assert (raw["width"], raw["height"]) == (320, 240)
    units = [u for u in raw["units"].values() if u["masks"]]
    assert units and all(u["crop"] == crop for u in raw["units"].values())
    m = units[0]["masks"][0]
    got = results.decode(m["rle"])
    assert got.shape == (240, 320) and m["box"][0] in range(38, 43) and m["box"][1] in range(58, 63)
    ys, xs = got.nonzero()
    assert [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1] == m["box"]      # the mask sits where its box is


def test_sam_gets_full_tiles_round_a_low_crop():
    import numpy as np
    from app.sam import tiles, worker
    from tests.fake_sam import FakeBoxPredictor
    im = Image.new("RGB", (900, 600), (90, 110, 100))
    im.paste((200, 30, 200), (500, 300, 540, 320))      # in the crop, across its tiles
    im.paste((200, 30, 200), (100, 200, 140, 220))      # above the crop, inside the tiles round it
    unit = {"key": "urchin", "kind": "object", "prompts": ["urchin"], "classes": {1: "urchin"}, "group": False}
    st = {"tile_px": 200, "tile_overlap": 0.2, "tile_above_px": 200, "min_mask_area_px": 0}
    sizes = []

    class Pred(FakeBoxPredictor):
        def set_image(self, image):
            sizes.append(image.size)
            return super().set_image(image)
    crop = [0.0, 0.45, 1.0, 0.6]                       # y 270-360: 90 px, less than a tile
    assert crops.grown(crops.pixels(crop, 900, 600), 200, 900, 600) == (0, 215, 900, 415)
    assert crops.grown((0, 0, 900, 90), 200, 900, 600) == (0, 0, 900, 200)      # at the picture's edge
    out = worker.label_crop(Pred({}), im, [unit], st, None, crop)["urchin"]
    assert set(sizes) == {(200, 200)} and len(sizes) < len(tiles.tile_grid(900, 600, 200, 0.2))
    assert [d["box"] for d in out["dets"]] == [[500, 300, 540, 320]] and out["crop"] == crop
    assert np.asarray(out["dets"][0]["mask"]).shape == (20, 40)
    whole = worker.label_crop(Pred({}), im, [unit], st, None, None)["urchin"]
    assert len(whole["dets"]) == 2 and "crop" not in whole


def test_only_a_larger_crop_runs_a_still_again(cam):
    client, folder, data = cam
    run_all(client, folder)                                        # whole pictures
    n = calls(folder)
    p = owl_stills.job_params(folder, files(folder), owl_stills.read(folder, files(folder)[0])["prompts"])
    sam = label.job_params(folder, files(folder))
    put(data, [0, 0.2, 1, 0.8])
    assert owl_stills.todo(p) == [] and label.progress(sam) == (3, 3)          # the whole picture holds any crop
    for f in files(folder):
        (folder / owl_stills.DIR / f"{f}.json").unlink()
        results.raw_path(folder, f).unlink()
    run_all(client, folder)
    assert calls(folder) == n + 3
    put(data, [0, 0.3, 1, 0.7])                     # smaller: nothing to do
    assert owl_stills.todo(p) == [] and label.progress(sam) == (3, 3)
    put(data, [0, 0.1, 1, 0.8])                     # larger: all again
    assert len(owl_stills.todo(p)) == 3 and label.progress(sam) == (0, 3)
    put(data, None)                                 # and so is the whole picture
    assert crops.for_files(folder, files(folder)) == {} and len(owl_stills.todo(p)) == 3 and label.progress(sam) == (0, 3)


def test_a_crop_counts_from_its_date_on(cam):
    """CAM_0003 looked at urchins, then at ships, and was turned: a new crop must not reach back."""
    client, folder, data = cam
    s0, s1, s2 = files(folder)      # Dec 10, 11, 12
    a, b = [0, 0.2, 1, 0.8], [0, 0.5, 1, 0.7]
    put(data, a, first="2026-12-11T00:00:00Z")
    assert crops.for_files(folder, [s0, s1, s2]) == {s1: a, s2: a}
    put(data, b, first="2026-12-12T00:00:00Z", last="2026-12-13T00:00:00Z")
    assert crops.for_files(folder, [s0, s1, s2]) == {s1: a, s2: b}
    put(data, None, first="2026-12-12T00:00:00Z", last="2026-12-13T00:00:00Z")      # the whole picture from Dec 12
    assert crops.for_files(folder, [s0, s1, s2]) == {s1: a}
    put(data, b, first="2026-12-10T00:00:00Z")                                       # the same stills: replaced
    assert [e["from"] for e in crops.read(data)[CAM]] == ["2026-12-10T00:00:00Z"]
    assert crops.at_time(crops.read(data)[CAM], "") is None                         # no capture time: whole


def test_the_phone_sets_the_crop(cam):
    client, folder, data = cam
    m = TestClient(phone_server.make_app(data))
    tok = phone.token(folder)
    page = m.get(f"/m/{tok}/area").text
    assert "CAM_0003" in page and "Save crop" in page and 'data-box="0,0,320,240"' in page     # no masks: the whole
    still = re.search(r"area\.jpg\?file=([^\"]+)", page)[1]
    assert m.get(f"/m/{tok}/area.jpg?file={still}").headers["content-type"] == "image/jpeg"
    assert m.get(f"/m/{tok}/area.jpg?file=../state.sqlite").status_code == 404
    assert m.get("/m/nope/area").status_code == 404
    run_all(client, folder)
    x0, y0, x1, y1 = map(int, re.search(r'data-box="([\d,]+)"', m.get(f"/m/{tok}/area").text)[1].split(","))
    conn = sqlite3.connect(folder / "state.sqlite")
    conn.row_factory = sqlite3.Row
    assert crops.example(folder, conn, files(folder))[1] != [0, 0, 1, 1]        # now it offers the masks' own area
    conn.close()
    assert 0 < y0 <= 60 and x0 <= 40 and y1 >= 110 and (x1 - x0) * (y1 - y0) < 320 * 240

    def post(**d):
        return m.post(f"/m/{tok}/area", data={"cam": CAM, "w": "320", "h": "240", **d}).text
    assert "✓ Saved" in post(what="save", box="0,48,320,192")
    assert crops.read(data) == {CAM: [{"from": "2026-12-10T10:00:00Z", "name": "CAM_0003", "box": [0, 0.2, 1, 0.8]}]}
    assert 'data-box="0,48,320,192"' in m.get(f"/m/{tok}/area").text
    for bad in ("5,5,6,6", "", "a,b,c,d"):
        assert "Too small" in post(what="save", box=bad)
    post(what="save", box="0,0,320,100", cam="other")
    assert [e["box"] for e in crops.read(data)[CAM]] == [[0, 0.2, 1, 0.8]]                 # nothing above changed it
    (data / crops.FILE).write_text("{")                                          # damaged: its own message
    for r in (m.get(f"/m/{tok}/area"), m.post(f"/m/{tok}/area", data={"cam": CAM, "w": "320", "h": "240",
                                                                      "what": "save", "box": "0,48,320,192"})):
        assert r.status_code == 503 and "Move it aside" in r.text
    (data / crops.FILE).unlink()
    assert "✓ Saved" in post(what="whole") and [e["box"] for e in crops.read(data)[CAM]] == [crops.WHOLE]
    assert 'data-box="0,0,320,240"' in m.get(f"/m/{tok}/area").text


def test_a_saved_crop_reaches_back_until_the_camera_was_turned(cam):
    """QE PR 336: from the oldest still whose masks all sit inside the crop, not only the newest stills."""
    client, folder, data = cam
    run_all(client, folder)                       # s0 (Dec 10) has its block at y 60-110; s1, s2 have none
    m = TestClient(phone_server.make_app(data))
    tok = phone.token(folder)
    post = lambda box: m.post(f"/m/{tok}/area", data={"cam": CAM, "w": "320", "h": "240", "what": "save", "box": box})
    post("0,120,320,240")                         # below s0's block: counts from s1 on
    assert [e["from"] for e in crops.read(data)[CAM]] == ["2026-12-11T10:00:00Z"]
    post("0,40,320,240")                          # holds it: from s0 on, and it replaces the one above
    assert [(e["from"], e["box"][1]) for e in crops.read(data)[CAM]] == [("2026-12-10T10:00:00Z", round(40 / 240, 5))]
    assert "from 2026-12-10" in m.get(f"/m/{tok}/area").text
    results.raw_path(folder, files(folder)[1]).unlink()      # s1 not labelled: no evidence before s2
    post("0,40,320,240")
    assert [e["from"] for e in crops.read(data)[CAM]] == ["2026-12-10T10:00:00Z", "2026-12-12T10:00:00Z"]


def test_a_still_with_no_camera_has_no_crop(lab):  # noqa: F811
    client, folder = lab
    m = TestClient(phone_server.make_app(folder.parent.parent))
    assert "No camera" in m.get(f"/m/{phone.token(folder)}/area").text
    put(folder.parent.parent, [0, 0.2, 1, 0.8])
    assert crops.for_files(folder, files(folder)) == {}


def test_the_size_of_a_turned_photo(tmp_path):
    im = Image.new("RGB", (30, 20))
    ex = im.getexif()
    ex[0x0112] = 6
    im.save(tmp_path / "a.jpg", exif=ex)
    assert images.upright_size(tmp_path / "a.jpg") == (20, 30) == ImageOps.exif_transpose(Image.open(tmp_path / "a.jpg")).size
