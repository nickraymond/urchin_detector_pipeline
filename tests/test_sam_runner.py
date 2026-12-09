"""S3 bite 2: tiles + tile-edge duplicates (D23), sam_raw files and the re-run rule, and the
SAM worker process driven with a fake predictor (tests/fake_sam.py). Synthetic images only."""

import json

import numpy as np
import pytest
from PIL import Image, ImageDraw

from app.sam import classes, results, tiles
from app.stages import label
from tests.fake_sam import COLOURS, run_sam

FAKE = "tests.fake_sam:FakePredictor"


def det(box, region, prompt="urchin", score=0.9):
    x0, y0, x1, y1 = box
    return {"prompt": prompt, "score": score, "box": list(box), "region": region,
            "mask": np.ones((y1 - y0, x1 - x0), bool)}


def test_old_tiles_import_still_works():
    from app.sam_test.tiles import tile_grid
    assert tile_grid is tiles.tile_grid


def test_from_region_moves_mask_to_frame_coordinates():
    m = np.zeros((100, 100), bool)
    m[10:20, 30:35] = True
    d = tiles.from_region(m, 0.8, "urchin", (500, 200, 600, 300))
    assert d["box"] == [530, 210, 535, 220] and d["mask"].shape == (10, 5)
    assert tiles.from_region(np.zeros((4, 4), bool), 0.9, "x", (0, 0, 4, 4)) is None


def test_cut_off_half_at_a_tile_edge_is_dropped_but_whole_one_kept():
    W, H = 2000, 1000
    left, right = (0, 0, 1008, 1000), (800, 0, 2000, 1000)
    whole = det((950, 100, 1050, 200), right)        # inside the right tile
    half = det((950, 100, 1008, 200), left)          # cut by the left tile's right edge
    lone = det((1000, 500, 1008, 520), left)         # cut, but nothing else covers it
    kept = tiles.remove_duplicates([half, whole, lone], W, H)
    assert sorted(d["box"] for d in kept) == sorted([whole["box"], lone["box"]])
    assert tiles.area(next(d for d in kept if d["box"] == whole["box"])) == 100 * 100
    # IoU alone would keep both: 58 % of the pixels of one are the other
    assert tiles.iou(half, whole) < 0.6


def test_an_object_wider_than_the_overlap_is_unioned_across_the_seam():
    W, H = 2000, 1000
    left, right = (0, 0, 1008, 1000), (800, 0, 2000, 1000)
    a = det((700, 100, 1008, 200), left)             # cut by the left tile's right edge
    b = det((800, 100, 1300, 200), right)            # cut by the right tile's left edge
    kept = tiles.remove_duplicates([a, b], W, H)
    assert len(kept) == 1 and kept[0]["box"] == [700, 100, 1300, 200]
    assert tiles.area(kept[0]) == 600 * 100


def test_iou_duplicates_keep_the_higher_score_per_prompt():
    a = det((0, 0, 10, 10), (0, 0, 100, 100), score=0.5)
    b = det((1, 0, 11, 10), (0, 0, 100, 100), score=0.7)
    c = det((1, 0, 11, 10), (0, 0, 100, 100), prompt="fish", score=0.6)
    assert tiles.remove_duplicates([a, b, c], 100, 100) == [b, c]


def test_settings_key_changes_with_prompt_or_setting():
    unit = {"key": "fish", "prompts": ["fish"], "kind": "object"}
    s = classes.parse(classes.DEFAULT_FILE.read_text())["settings"]
    k = results.settings_key(unit, s)
    assert k == results.settings_key(dict(unit), dict(s))
    assert k != results.settings_key({**unit, "prompts": ["fishes"]}, s)
    assert k != results.settings_key(unit, {**s, "confidence": 0.5})
    assert k != results.settings_key({**unit, "kind": "area"}, s)


def test_write_frame_rle_reviewed_masks_and_class_ids(tmp_path):
    units = classes.run_units(classes.parse(classes.DEFAULT_FILE.read_text())["classes"])
    urchin, fish = units[0], next(u for u in units if u["key"] == "fish")
    s = classes.parse(classes.DEFAULT_FILE.read_text())["settings"]
    d = det((2, 3, 6, 5), (0, 0, 20, 10))
    data = results.write_frame(tmp_path, "f.jpg", 20, 10, s, {
        "urchin": {"unit": urchin, "seconds": 1.0, "dets": [d]},
        "fish": {"unit": fish, "seconds": 0.5, "dets": []}})              # zero masks saved too
    m = data["units"]["urchin"]["masks"][0]
    assert m["class_id"] is None and m["area"] == 8 and m["box"] == [2, 3, 6, 5]
    full = results.decode(m["rle"])
    assert full.shape == (10, 20) and full.sum() == 8 and full[3:5, 2:6].all()
    assert data["units"]["fish"]["masks"] == []
    assert results.to_run(tmp_path, "f.jpg", units, s) == [u for u in units
                                                           if u["key"] not in ("urchin", "fish")]
    assert json.loads((tmp_path / "sam_raw" / "class_ids.json").read_text()) == {
        "1": "purple urchin", "2": "red urchin", "10": "black urchin", "6": "fish"}
    # a re-run replaces unreviewed masks and keeps reviewed ones, marked as older
    raw = results.read(tmp_path, "f.jpg")
    raw["units"]["urchin"]["masks"][0]["reviewed"] = True
    results.raw_path(tmp_path, "f.jpg").write_text(json.dumps(raw))
    data = results.write_frame(tmp_path, "f.jpg", 20, 10, {**s, "confidence": 0.5}, {
        "urchin": {"unit": urchin, "seconds": 1.0, "dets": [det((10, 0, 12, 2), (0, 0, 20, 10))]}})
    masks = data["units"]["urchin"]["masks"]
    assert [(m["reviewed"], m["from_older_settings"]) for m in masks] == [(True, True),
                                                                          (False, False)]
    assert data["units"]["fish"]["masks"] == []                           # other units untouched
    # the classes check now holds those names to their ids (D6); a rename keeps the id (D39)
    with pytest.raises(classes.ClassesError):
        classes.save(tmp_path, classes.DEFAULT_FILE.read_text().replace("{id: 6, name: fish,",
                                                                        "{id: 11, name: fish,"))


def synthetic_frame(path, size=(2600, 1200)):
    """Two urchins (one straddling the first tile seam), a sea star, a kelp band."""
    im = Image.new("RGB", size, (10, 60, 90))
    d = ImageDraw.Draw(im)
    d.rectangle((0, 1000, size[0], size[1]), fill=COLOURS["kelp"])
    d.ellipse((960, 300, 1060, 400), fill=COLOURS["urchin"])   # across x = 1008
    d.ellipse((200, 200, 260, 260), fill=COLOURS["urchin"])
    d.ellipse((2000, 500, 2100, 600), fill=COLOURS["sea star"])
    im.save(path)
    return path


def project_with_frames(tmp_path, n=2):
    folder = tmp_path / "p"
    (folder / "frames").mkdir(parents=True)
    for i in range(n):
        synthetic_frame(folder / "frames" / f"v_aaaaaa_{i}.png")
    return folder, [f"v_aaaaaa_{i}.png" for i in range(n)]


def test_worker_process_labels_frames_with_tiles_and_skips_done_units(tmp_path):
    folder, files = project_with_frames(tmp_path)
    out = run_sam(folder, files)
    assert [e["i"] for e in out["frames"]] == [1, 2] and out["code"] == 0 and out["done"]
    assert [e["name"] for e in out["frames"]] == files and out["frames"][0]["counts"]["urchin"] == 2
    raw = results.read(folder, files[0])
    assert (raw["width"], raw["height"]) == (2600, 1200)
    counts = {k: len(u["masks"]) for k, u in raw["units"].items()}
    assert counts["urchin"] == 2                       # the seam urchin counted once (D23)
    assert counts["sea star"] == 1 and counts["kelp"] == 1 and counts["fish"] == 0
    assert len(counts) == 8                            # every unit saved, also with no masks
    assert (folder / "classes.yaml").is_file()        # copied in on first use
    # same settings again: nothing re-runs
    again = run_sam(folder, files)
    assert all(e.get("skipped") for e in again["frames"])
    # a changed prompt re-runs that unit only
    text = (folder / "classes.yaml").read_text().replace("prompts: [fish]", "prompts: [rock]")
    classes.save(folder, text)
    before = results.read(folder, files[0])["units"]["urchin"]["run_at"]
    third = run_sam(folder, files[:1])
    assert list(third["frames"][0]["masks"]) == ["fish"]
    assert results.read(folder, files[0])["units"]["urchin"]["run_at"] == before


def test_kelp_area_and_min_mask_area(tmp_path):
    folder, files = project_with_frames(tmp_path, n=1)
    text = classes.DEFAULT_FILE.read_text().replace("min_mask_area_px: 500 ",
                                                    "min_mask_area_px: 5000")
    classes.save(folder, text)
    run_sam(folder, files)
    raw = results.read(folder, files[0])
    assert len(raw["units"]["urchin"]["masks"]) == 1   # the 60 px urchin is below 5000 px
    assert raw["units"]["kelp"]["masks"][0]["class_id"] == 9


def test_a_failing_worker_reports_and_keeps_finished_frames(tmp_path):
    folder, files = project_with_frames(tmp_path, n=1)
    (folder / "frames" / "bad.png").write_bytes(b"not an image")
    out = run_sam(folder, files + ["bad.png"])
    assert out["code"] != 0 and out["done"] is None and len(out["frames"]) == 1
    assert "Traceback" in out["log"]
    assert results.read(folder, files[0]) is not None


def test_a_missing_frame_file_is_named(tmp_path):
    folder, files = project_with_frames(tmp_path, n=1)
    with pytest.raises(label.LabelError, match="v_gone_1.png is missing"):
        label.build_job({"folder": str(folder), "files": files + ["v_gone_1.png"]})


def test_a_mask_cut_at_a_tile_seam_is_looked_at_again_centred_on_it():
    """D23b (Nick 2026-12-02: a fish's head cut off at a seam): the left tile does not find the front of a long
    object, so the seam merge has nothing to join; a tile reaching past the cut sees it whole."""
    from app.sam import worker

    W, H = 3000, 1200
    obj = (600, 400, 1600, 700)                               # 1000 px long, wider than the 202 px overlap
    img = Image.new("RGB", (W, H), (0, 60, 90))
    ImageDraw.Draw(img).rectangle([obj[0], obj[1], obj[2] - 1, obj[3] - 1], fill=COLOURS["urchin"])
    from tests.fake_sam import FakePredictor
    fake = FakePredictor({})

    class Partial(FakePredictor):   # SAM 3 on a tile: a blob cut at the tile's left edge is not "urchin" at all
        def find(self, state, prompt):
            return [(m, s) for m, s in super().find(state, prompt) if not m[:, 0].any() or m.shape[1] > 1100]

    cut = det((806, 400, 1600, 700), (806, 0, 1814, 1008))   # the piece the tiles found: cut at x = 806
    dets, looks, clicks = worker.relook(Partial({}), img, [cut], {"tile_px": 1008})
    assert looks == 1 and clicks == 0 and dets[0]["box"] == [600, 400, 1600, 700] and tiles.area(dets[0]) == 1000 * 300
    region = tiles.relook_region(cut, W, H, 1008)
    assert region == (528, 0, 1719, 1191)          # 1.5 × the longer side; the room on the cut (left) side
    whole = det((2000, 100, 2100, 200), (1612, 0, 2620, 1008))   # not cut: not looked at again
    assert worker.relook(fake, img, [whole], {"tile_px": 1008}) == ([whole], 0, 0)


class Boxer:
    """SAM 3 on a re-look tile: the text prompt finds nothing (Nick's urchins scored under the confidence in every
    re-look, 2026-12-03 and 2026-12-08); a box prompt answers the blob under the box's middle with `score`."""
    def __init__(self, score=0.77):
        from tests.fake_sam import FakePredictor
        self.fake, self.score, self.boxes = FakePredictor({}), score, []

    def set_image(self, image):
        return self.fake.set_image(image)

    def find(self, state, prompt):
        return []

    def box(self, state, box):
        from scipy import ndimage
        self.boxes.append([int(v) for v in box])
        labels, _ = ndimage.label(np.abs(state - COLOURS["urchin"]).sum(axis=2) < 30)
        x0, y0, x1, y1 = (int(v) for v in box)
        found = set(labels[y0:y1, x0:x1].ravel()) - {0}
        return (np.isin(labels, list(found)), self.score) if found else None


def seam_image():
    W, H = 3000, 1200
    img = Image.new("RGB", (W, H), (0, 60, 90))
    ImageDraw.Draw(img).rectangle([1700, 500, 1899, 699], fill=COLOURS["urchin"])   # crosses the x 1814 tile end
    return img, det((1700, 500, 1814, 700), (806, 0, 1814, 1008), score=0.45)        # the piece tile 806-1814 found


ST = {"tile_px": 1008, "tile_overlap": 0.2, "confidence": 0.4}


def test_a_cut_mask_the_text_relook_misses_is_completed_by_a_box_past_the_cut():
    """D23e (Nick 2026-12-08, "still get straight lines in clipping from SAM"): the re-look's text prompt finds
    nothing, so SAM's box head gets the cut mask's box pushed past the cut, and its mask replaces the cut one."""
    from app.sam import worker
    img, cut = seam_image()
    pred = Boxer()
    dets, looks, boxed = worker.relook(pred, img, [cut], ST)
    assert looks == 1 and boxed == 1 and dets[0]["box"] == [1700, 500, 1900, 700]
    assert tiles.area(dets[0]) == 200 * 200 and dets[0]["score"] == 0.77
    assert tiles.past_cut_box(cut, *tiles.seam_lines(3000, 1200, 1008, 0.2)) == [1700, 500, 1900, 700]


def test_a_box_mask_under_the_confidence_is_not_used():
    """D23e: a box answer scoring under the job's confidence is dropped; the cut mask stays as it was."""
    from app.sam import worker
    img, cut = seam_image()
    dets, looks, boxed = worker.relook(Boxer(score=0.31), img, [cut], ST)
    assert (looks, boxed) == (1, 0) and dets[0]["box"] == [1700, 500, 1814, 700]


def test_a_cut_piece_joined_to_a_smaller_piece_is_still_seen_as_cut():
    """D23e, Nick's frame 59666a_54054 (mask 19): the merge joined the piece cut at x 3426 to a smaller piece past the
    seam, so its box goes past the line and touches_inner_edge missed it; its outline still runs straight on x 1814
    here for most of its height, so it is looked at again and replaced by the whole urchin."""
    from app.sam import worker
    img, _ = seam_image()
    m = np.zeros((200, 160), bool)
    m[:, :114] = True                     # the cut piece, x 1700-1813
    m[:60, 114:160] = True                # a smaller piece past the seam, top rows only
    joined = {"prompt": "urchin", "score": 0.58, "box": [1700, 500, 1860, 700], "mask": m, "region": (806, 0, 3000, 1200)}
    xs, ys = tiles.seam_lines(3000, 1200, 1008, 0.2)
    assert not tiles.touches_inner_edge(joined, 3000, 1200)
    assert tiles.seam_edge(joined, xs, ys) == 140           # 140 of 200 rows end on x 1814
    dets, looks, boxed = worker.relook(Boxer(), img, [joined], ST)
    assert (looks, boxed) == (1, 1) and dets[0]["box"] == [1700, 500, 1900, 700] and tiles.seam_edge(dets[0], xs, ys) == 0


def test_a_round_mask_near_a_seam_is_not_cut():
    """D23e: an outline that only crosses a seam line (an urchin lying over it, found whole) is not a straight edge."""
    yy, xx = np.mgrid[0:200, 0:200]
    whole = {"box": [1714, 500, 1914, 700], "mask": (yy - 100) ** 2 + (xx - 100) ** 2 < 100 ** 2}
    assert tiles.seam_edge(whole, *tiles.seam_lines(3000, 1200, 1008, 0.2)) == 0


def test_label_frame_completes_a_seam_cut_mask_and_marks_the_unit():
    """D23e through label_frame: the tiles see the urchin only cut (the fake's text finds nothing in the tile that
    holds it whole, nor in the re-look); the box past the cut completes it, and the unit records seam_fix."""
    from app.sam import worker

    class TileCut(Boxer):
        def find(self, state, prompt):   # a 1008 px tile: only a blob touching its right edge is found
            if state.shape[1] != 1008:
                return []
            return [(m, s) for m, s in self.fake.find(state, prompt) if m[:, -1].any()]

    img, _ = seam_image()
    unit = {"key": "urchin", "group": False, "kind": "object", "prompts": ["urchin"], "classes": {1: "urchin"}}
    st = {"tile_px": 1008, "tile_overlap": 0.2, "tile_above_px": 2000, "min_mask_area_px": 0, "confidence": 0.4}
    out = worker.label_frame(TileCut(), img, [unit], st)["urchin"]
    assert [d["box"] for d in out["dets"]] == [[1700, 500, 1900, 700]]
    assert out["relook_clicks"] == 1 and out["seam_fix"] == results.SEAM_FIX == 2


def test_run_redoes_a_class_whose_old_masks_end_on_a_tile_seam(tmp_path):
    """D23d: a unit saved before SEAM_FIX with an unreviewed mask on a tile seam is work for Run again (that class on
    that frame only); one saved with seam_fix, one with a reviewed mask, or one with no mask on a seam is not."""
    folder, files = project_with_frames(tmp_path, n=1)
    cfg = classes.ensure(folder)
    units = classes.run_units(cfg["classes"])
    st = cfg["settings"]
    run_sam(folder, files)
    assert results.to_run(folder, files[0], units, st) == []
    p = results.raw_path(folder, files[0])
    data = json.loads(p.read_text())
    assert data["units"]["urchin"].get("seam_fix") == results.SEAM_FIX   # 2600 px: tiled, so marked
    for u in data["units"].values():
        u.pop("seam_fix", None)                                         # as saved by a worker from before D23d
    seam = data["units"]["urchin"]["masks"][0]
    seam_box = list(seam["box"])
    seam["box"] = [seam_box[0], seam_box[1], 1008, seam_box[3]]          # ends on tile 0-1008's right edge
    p.write_text(json.dumps(data))
    assert [u["key"] for u in results.to_run(folder, files[0], units, st)] == ["urchin"]
    seam["box"] = [seam_box[0], seam_box[1], 1100, seam_box[3]]          # not on a seam line
    p.write_text(json.dumps(data))
    assert results.to_run(folder, files[0], units, st) == []
    seam["box"] = [seam_box[0], seam_box[1], 1008, seam_box[3]]
    data["units"]["urchin"]["masks"][-1]["reviewed"] = True               # Nick checked one: the unit stays as it is
    p.write_text(json.dumps(data))
    assert results.to_run(folder, files[0], units, st) == []


def test_relooks_are_recorded_per_class():
    """QE nit on 253: label_frame says how many cut masks each class looked at again."""
    from app.sam import worker
    from tests.fake_sam import FakePredictor
    img = Image.new("RGB", (3000, 1200), (0, 60, 90))
    ImageDraw.Draw(img).rectangle([600, 400, 1599, 699], fill=COLOURS["urchin"])
    unit = {"key": "urchin", "group": False, "kind": "object", "prompts": ["urchin"], "classes": {1: "urchin"}}
    st = {"tile_px": 1008, "tile_overlap": 0.2, "tile_above_px": 2000, "min_mask_area_px": 0}
    out = worker.label_frame(FakePredictor({}), img, [unit], st)
    assert out["urchin"]["relooks"] >= 1 and len(out["urchin"]["dets"]) == 1
    assert out["urchin"]["dets"][0]["box"] == [600, 400, 1600, 700]


def test_an_owl_box_sticking_out_of_its_tile_gets_its_own_region():
    """D23c (builder 13's 232 nit; Nick's seam clipping): an OWL box wider than the tile holding its centre is prompted
    in one region that holds the whole box, so the box mask is not cut at the tile edge."""
    from app.sam import worker
    from tests.fake_sam import FakeBoxPredictor
    W, H = 3000, 1200
    img = Image.new("RGB", (W, H), (0, 60, 90))
    ImageDraw.Draw(img).rectangle([600, 400, 1599, 699], fill=COLOURS["sea star"])
    unit = {"key": "sea star", "group": False, "kind": "object", "prompts": ["sea star"], "classes": {3: "sea star"}}
    st = {"tile_px": 1008, "tile_overlap": 0.2, "tile_above_px": 2000, "min_mask_area_px": 0, "no_text": True}
    box = ["sea star", 0.6, [590 / W, 390 / H, 1610 / W, 710 / H]]   # centre x 1100: tile 806-1814; x0 590 is outside it
    out = worker.label_frame(FakeBoxPredictor({}), img, [unit], st, boxes=[box])
    assert [d["box"] for d in out["sea star"]["dets"]] == [[600, 400, 1600, 700]]
    assert out["sea star"]["wide_boxes"] == 1                       # QE nit on 260: counted per class


def test_a_box_one_tile_holds_whole_is_prompted_there_only():
    """QE nit on 263: a box whole in tile A whose centre is also in tile B (where it sticks out) is prompted in A, not
    again in a region of its own."""
    from app.sam import worker
    from tests.fake_sam import FakeBoxPredictor

    class Count(FakeBoxPredictor):
        n = 0

        def set_image(self, image):
            Count.n += 1
            return super().set_image(image)

    W, H = 3000, 1200
    img = Image.new("RGB", (W, H), (0, 60, 90))
    ImageDraw.Draw(img).rectangle([850, 400, 949, 499], fill=COLOURS["sea star"])   # in tile 806-1814 whole
    unit = {"key": "sea star", "group": False, "kind": "object", "prompts": ["sea star"], "classes": {3: "sea star"}}
    st = {"tile_px": 1008, "tile_overlap": 0.2, "tile_above_px": 2000, "min_mask_area_px": 0, "no_text": True}
    box = ["sea star", 0.6, [840 / W, 390 / H, 1010 / W, 510 / H]]   # centre x 925: also in tile 0-1008, sticking out
    tiles_n = len(tiles.tile_grid(W, H, 1008, 0.2))
    out = worker.label_frame(Count({}), img, [unit], st, boxes=[box])
    assert out["sea star"]["wide_boxes"] == 0 and Count.n == tiles_n            # no extra region encoded
    assert [d["box"] for d in out["sea star"]["dets"]] == [[850, 400, 950, 500]]


def test_relooks_and_straddling_boxes_reach_the_job_log_and_summary():
    """QE nits on 253 / 260: the per-class seam re-looks and OWL boxes across tiles go into the frame's item event
    (the job log) and are summed per class in the done message."""
    from app.sam import worker
    recs = [{"file": "a", "relooks": {"urchin": 2}, "wide_boxes": {"urchin": 1}},
            {"file": "b", "relooks": {"urchin": 1, "fish": 1}}, {"file": "c", "skipped": True}]
    msg = worker.final_message(recs, 3)
    assert msg == "labeled 2 frames, 1 already current; seam re-looks: fish 1, urchin 3; OWL boxes across tiles: urchin 1"
    assert worker.final_message([{"file": "a"}], 1) == "labeled 1 frames, 0 already current"
