"""S5 bite 3a: the label Review page and its routes, on synthetic frames labeled by the fake SAM
(tests/fake_sam.py): page, frame view, picture modes, click-to-select, actions with refusals."""

import io
import json
import sqlite3

from PIL import Image

from tests.fake_sam import run_sam
from tests.test_preview import make_project

F = "v_aaaaaa_0.png"   # synthetic_frame: urchins at (960-1060, 300-400) and (200-260, 200-260),
                       # a sea star at (2000-2100, 500-600), a kelp band y 1000-1200


def labeled(tmp_path, n=2):
    client, folder = make_project(tmp_path, n)
    out = run_sam(folder, [f"v_aaaaaa_{i}.png" for i in range(n)])
    assert out["done"], out["log"]
    return client, folder


def test_page_lists_labeled_frames_and_the_project_links_it(tmp_path):
    client, folder = labeled(tmp_path)
    page = client.get("/p/p/labels").text
    assert "Review labels" in page and F in page and "v_aaaaaa_1.png" in page
    assert 'id="todo-count">2<' in page and "labelreview.js" in page and "viewer.js" in page
    assert 'href="/p/p/labels"' in client.get("/p/p/labeling").text


def test_page_without_results_says_run_sam_first(tmp_path):
    client, folder = make_project(tmp_path, 1)
    assert "run SAM on the" in client.get("/p/p/labels").text


def test_frame_view_click_select_tag_accept_and_undo(tmp_path):
    client, folder = labeled(tmp_path)
    v = client.get(f"/p/p/labels/frame/{F}").json()
    assert (v["width"], v["height"]) == (2600, 1200) and len(v["untagged"]) == 2
    kinds = sorted((m["kind"], m["name"]) for m in v["masks"])
    assert ("area", "kelp") in kinds and ("object", "sea star") in kinds
    # click inside the far urchin selects it; on the kelp band selects the area; on water: none
    urchin = client.get(f"/p/p/labels/at/{F}?x=1010&y=350").json()["mask_id"]
    assert urchin in v["untagged"]
    kelp = client.get(f"/p/p/labels/at/{F}?x=100&y=1100").json()["mask_id"]
    assert next(m for m in v["masks"] if m["id"] == kelp)["kind"] == "area"
    assert client.get(f"/p/p/labels/at/{F}?x=1500&y=100").json()["mask_id"] is None
    # accept is refused while urchins are untagged; nothing changes
    r = client.post(f"/p/p/labels/act/{F}", json={"action": "accept"})
    assert r.status_code == 400 and "no type yet" in r.json()["error"]
    # a urchin cannot become kelp (an area)
    r = client.post(f"/p/p/labels/act/{F}", json={"action": "class", "mask_ids": [urchin],
                                                   "class_id": 9})
    assert r.status_code == 400 and "same kind" in r.json()["error"]
    for mid in v["untagged"]:
        r = client.post(f"/p/p/labels/act/{F}", json={"action": "class", "mask_ids": [mid],
                                                       "class_id": 1})
        assert r.status_code == 200 and r.json()["note"] == "class changed"
    r = client.post(f"/p/p/labels/act/{F}", json={"action": "accept"})
    assert r.status_code == 200 and r.json()["state"]["accepted"]
    assert 'id="todo-count">1<' in client.get("/p/p/labels").text
    r = client.post(f"/p/p/labels/act/{F}", json={"action": "undo"})
    assert r.json()["note"] == "undone: accept" and not r.json()["state"]["accepted"]


def test_delete_hides_the_mask_and_undo_brings_it_back(tmp_path):
    client, folder = labeled(tmp_path)
    star = client.get(f"/p/p/labels/at/{F}?x=2050&y=550").json()["mask_id"]
    r = client.post(f"/p/p/labels/act/{F}", json={"action": "delete", "mask_ids": [star]})
    assert star not in [m["id"] for m in r.json()["masks"]]
    assert client.get(f"/p/p/labels/at/{F}?x=2050&y=550").json()["mask_id"] is None
    r = client.post(f"/p/p/labels/act/{F}", json={"action": "undo"})
    assert star in [m["id"] for m in r.json()["masks"]]
    assert client.post(f"/p/p/labels/act/{F}", json={"action": "fly"}).status_code == 400
    r = client.post(f"/p/p/labels/act/{F}", json={"action": "delete", "mask_ids": "x"})
    assert r.status_code == 400 and "must be a list of numbers" in r.json()["error"]
    assert client.post(f"/p/p/labels/act/{F}", content=b"{oops",
                       headers={"content-type": "application/json"}).status_code == 400


def test_picture_modes_and_selection_outline(tmp_path):
    client, folder = labeled(tmp_path)
    star = client.get(f"/p/p/labels/at/{F}?x=2050&y=550").json()["mask_id"]
    pics = {}
    for mode in ("all", "objects", "areas", "map"):
        r = client.get(f"/p/p/labels/picture/{F}?mode={mode}")
        assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
        pics[mode] = Image.open(io.BytesIO(r.content)).convert("RGB")
        assert pics[mode].size == (2600, 1200)               # never scaled up
    px = lambda im, x, y: im.getpixel((x, y))
    assert px(pics["objects"], 100, 1100) != px(pics["areas"], 100, 1100)   # kelp: areas only
    sel = Image.open(io.BytesIO(client.get(f"/p/p/labels/picture/{F}?sel={star}").content))
    r, g, b = sel.convert("RGB").getpixel((2050, 500))       # the star's top edge: white
    assert min(r, g, b) > 200
    assert client.get("/p/p/labels/picture/nope.png").status_code == 404
    assert client.get("/p/p/labels/frame/../x.png").status_code == 404


def test_split_check_fully_checked_and_running_totals(tmp_path):
    client, folder = labeled(tmp_path)
    v = client.get(f"/p/p/labels/frame/{F}").json()
    assert v["state"] == {"accepted": False, "split_ok": None, "checked": []}
    r = client.post(f"/p/p/labels/act/{F}", json={"action": "split", "ok": False})
    assert r.json()["state"]["split_ok"] is False and r.json()["note"] == "split check no"
    r = client.post(f"/p/p/labels/act/{F}", json={"action": "checked", "class_id": 3, "checked": True})
    r = client.post(f"/p/p/labels/act/{F}", json={"action": "checked", "class_id": 1, "checked": True})
    assert r.json()["state"]["checked"] == [1, 3]
    assert client.post(f"/p/p/labels/act/{F}", json={"action": "split", "ok": "maybe"}
                       ).status_code == 400
    # totals count accepted frames only
    page = client.get("/p/p/labels").text
    assert "Running totals" in page and 'max="150" value="0"' in page
    for mid in v["untagged"]:
        client.post(f"/p/p/labels/act/{F}", json={"action": "class", "mask_ids": [mid], "class_id": 1})
    r = client.post(f"/p/p/labels/act/{F}", json={"action": "accept"})
    t = {x["name"]: x for x in r.json()["totals"]}
    assert (t["purple urchin"]["objects"], t["purple urchin"]["frames"]) == (0, 0)   # split "no"
    assert (t["purple urchin"]["split_no"], t["sea star"]["split_no"]) == (2, 1)
    assert "kelp" not in t                                    # areas are not counted objects
    # a change on an accepted frame updates the totals (the cache follows the review)
    r = client.post(f"/p/p/labels/act/{F}", json={"action": "class", "mask_ids": [v["untagged"][0]],
                                                   "class_id": 2})
    t = {x["name"]: x for x in r.json()["totals"]}
    assert (t["purple urchin"]["split_no"], t["red urchin"]["split_no"]) == (1, 1)
    assert r.json()["state"]["accepted"]
    # the frame's split check is "no" (set above): the detector totals leave it out (QE PR 51)
    assert t["purple urchin"]["split_no"] == 1 and t["sea star"]["split_no"] == 1
    r = client.post(f"/p/p/labels/act/{F}", json={"action": "split", "ok": True})
    t = {x["name"]: x for x in r.json()["totals"]}
    assert (t["sea star"]["objects"], t["sea star"]["split_no"]) == (1, 0)


def test_urchin_types_tab_order_tag_tag_all_and_closeup(tmp_path):
    """Bite 4b: the view says which masks are urchins, their reading order and zoom rectangles;
    tag / tag_all actions; the close-up picture."""
    client, folder = labeled(tmp_path)
    v = client.get(f"/p/p/labels/frame/{F}").json()
    assert [(t["name"], t["key"]) for t in v["types"]] == [
        ("purple urchin", "P"), ("red urchin", "R"), ("black urchin", "B")]
    by = {m["id"]: m for m in v["masks"]}
    small, far = sorted(v["untagged"], key=lambda i: by[i]["box"][1])   # y 200 first, then 300
    assert v["order"].index(small) < v["order"].index(far)              # reading order
    assert by[small]["urchin"] and by[small]["focus"][2] - by[small]["focus"][0] >= 400
    star = next(m for m in v["masks"] if m["name"] == "sea star")
    assert not star["urchin"]
    r = client.post(f"/p/p/labels/act/{F}", json={"action": "tag", "mask_ids": [star["id"]], "class_id": 2})
    assert r.status_code == 400 and "not an urchin" in r.json()["error"]
    r = client.post(f"/p/p/labels/act/{F}", json={"action": "tag", "mask_ids": [far], "class_id": 10})
    assert r.json()["note"] == "tagged black urchin" and r.json()["untagged"] == [small]
    r = client.post(f"/p/p/labels/act/{F}", json={"action": "tag_all", "class_id": 1})
    assert r.json()["note"] == "tagged 1 remaining urchin purple urchin" and r.json()["untagged"] == []
    r = client.post(f"/p/p/labels/act/{F}", json={"action": "tag_all", "class_id": 1})
    assert r.status_code == 400 and "No untagged" in r.json()["error"]
    cu = client.get(f"/p/p/labels/closeup/{F}?mask={far}")
    assert cu.status_code == 200 and Image.open(io.BytesIO(cu.content)).width == 480
    assert client.get(f"/p/p/labels/closeup/{F}?mask=999").status_code == 404
    assert 'id="rv-tag-all"' in client.get("/p/p/labels").text


def test_add_a_missed_object_through_the_job_module(tmp_path, monkeypatch):
    """Bite 5b: the page's add route queues a sam_add job; when it is done the frame view has
    the new mask, added by hand, with the class picked."""
    from app.stages import label
    from tests.test_clips import wait_for
    monkeypatch.setattr(label, "ADD_PREDICTOR", "tests.fake_sam:FakeClickPredictor")
    client, folder = labeled(tmp_path)
    star = client.get(f"/p/p/labels/at/{F}?x=2050&y=550").json()["mask_id"]
    client.post(f"/p/p/labels/act/{F}", json={"action": "delete", "mask_ids": [star]})
    for bad, msg in (({"point": [5, 5]}, "object class"),
                     ({"point": [5, 5], "class_id": 9}, "object class"),            # kelp: an area
                     ({"point": [9999, 5], "class_id": 3}, "outside"),
                     ({"box": [1, 1, 2, 2], "class_id": 3}, "at least 4"),
                     ({"point": "x", "class_id": 3}, "Bad request")):
        r = client.post(f"/p/p/labels/add/{F}", json=bad)
        assert r.status_code == 400 and msg in r.json()["error"], (bad, r.json())
    r = client.post(f"/p/p/labels/add/{F}", json={"box": [1980, 480, 2120, 620], "class_id": 4})
    jid = r.json()["job_id"]
    wait_for(lambda: client.get(f"/p/p/labels/job/{jid}").json()["state"] == "done", 60)
    assert "added mask" in client.get(f"/p/p/labels/job/{jid}").json()["message"]
    v = client.get(f"/p/p/labels/frame/{F}").json()
    added = [m for m in v["masks"] if m.get("added")]
    assert [(m["name"], m["box"]) for m in added] == [("sunflower sea star", [2000, 500, 2101, 601])]
    assert client.get("/p/p/labels/job/99999").status_code == 404
    # Nick 2026-12-09: boxes queued on the frame go as one job; one bad item refuses them all
    for bad, msg in (({"items": []}, "Draw a box"),
                     ({"items": [{"point": [5, 5], "class_id": 1}, {"point": [9999, 5], "class_id": 1}]}, "outside"),
                     ({"items": [{"point": [5, 5], "class_id": 1}] * 51}, "At most 50")):
        r = client.post(f"/p/p/labels/add/{F}", json=bad)
        assert r.status_code == 400 and msg in r.json()["error"], (bad, r.json())
    r = client.post(f"/p/p/labels/add/{F}", json={"items": [{"point": [230, 230], "class_id": 1},
                                                           {"point": [1010, 350], "class_id": 2}]})
    jid = r.json()["job_id"]
    wait_for(lambda: client.get(f"/p/p/labels/job/{jid}").json()["state"] == "done", 60)
    assert client.get(f"/p/p/labels/job/{jid}").json()["message"].startswith("added masks")
    page = client.get("/p/p/labels").text
    assert 'id="rv-queue"' in page and 'id="rv-run"' in page


def test_most_sam_objects_first_with_the_running_count_toward_the_target(tmp_path, monkeypatch):
    """Lead 6 (S8): the frames with the most SAM objects of one class first, and the running count of objects toward
    the 150-200 target (the Datasets page's), so the target is reached in the fewest frames. Read only."""
    client, folder = labeled(tmp_path, n=3)
    f0, f1, f2 = (f"v_aaaaaa_{i}.png" for i in range(3))
    v = client.get(f"/p/p/labels/frame/{f1}").json()
    star = next(m for m in v["masks"] if m["name"] == "sea star")
    assert client.post(f"/p/p/labels/act/{f1}", json={"action": "delete", "mask_ids": [star["id"]]}).status_code == 200
    v2 = client.get(f"/p/p/labels/frame/{f2}").json()
    for mid in v2["untagged"]:                                    # frame 2: both urchins purple, then accepted
        client.post(f"/p/p/labels/act/{f2}", json={"action": "class", "mask_ids": [mid], "class_id": 1})
    assert client.post(f"/p/p/labels/act/{f2}", json={"action": "accept"}).status_code == 200
    # by sea star: frames 0 and 2 hold one, frame 1 none (its was deleted); ties by name
    page = " ".join(client.get(f"/p/p/labels?sort=sam-{star['class_id']}").text.split())
    rows = page.split('id="label-frames"')[1]
    assert rows.index(f0) < rows.index(f2) < rows.index(f1)
    # by purple urchin: untagged urchins of its SAM prompt count, shown apart; frame 2's already count
    page = " ".join(client.get("/p/p/labels?sort=sam-1").text.split())
    assert "<b>2</b> objects already on frames that count" in page and "against the target of 150–200" in page
    assert ("All these frames hold 2 tagged in all, short of 150, and up to 4 more among their untagged urchins"
            in page)
    assert "2 <span class=\"hint\">(0 tagged, 2 untagged)</span>" in page
    rows = page.split('id="label-frames"')[1].split("</table>")[0].split("<tr data-file=")[1:]
    seen = [(r.split('"')[1], r.split("<td>")[5].split("<")[0].strip(), "yes" in r.split("<td>")[4]) for r in rows]
    assert seen == [(f0, "2", False), (f1, "2", False), (f2, "2", True)]     # file, running (tagged only), counts now
    assert "2 <span class=\"hint\">(up to +2)</span>" in page and "2 <span class=\"hint\">(up to +4)</span>" in page
    # QE 14 (PR 200): one untagged urchin is not purple and red and black at once, so a target is reached on tagged
    # objects only. With a target of 1-2, purple has reached it; black, with the same untagged urchins, has not
    from app.datasets import view
    monkeypatch.setattr(view, "TARGET", (1, 2))
    page = " ".join(client.get("/p/p/labels?sort=sam-1").text.split())
    assert "The 1 mark is reached." in page
    page = " ".join(client.get("/p/p/labels?sort=sam-10").text.split())
    assert "All these frames hold 0 tagged in all, short of 1, and up to 4 more" in page and "reached" not in page
    # nothing changed: frame 2 is the only accepted frame, and the plain page keeps name order
    assert 'id="todo-count">2<' in client.get("/p/p/labels").text
    assert "Unknown sort &#39;sam-x&#39;" in client.get("/p/p/labels?sort=sam-x").text
    assert "No object class with id 9" in client.get("/p/p/labels?sort=sam-9").text      # kelp is an area



def test_side_panel_raw_frame_closeup_zoom_and_enter_again(tmp_path):
    """Nick 2026-11-30: the panel is a side bar; Space shows the raw frame (mode none, no selection
    outline); [ ] zoom the close-up around the mask; Enter on an accepted frame ticks every class."""
    from app.stages import review_labels
    client, folder = labeled(tmp_path)
    page = client.get("/p/p/labels").text
    for part in ('class="viewer has-side rv"', 'id="rv-noobj"', 'id="rv-show"', 'data-czi="3"', 'id="rv-legend"'):
        assert part in page, part
    assert page.index('class="v-review"') < page.index('id="rv-legend"')   # the legend is in the panel
    v = client.get(f"/p/p/labels/frame/{F}").json()
    m = v["untagged"][0]
    pic = lambda q: Image.open(io.BytesIO(client.get(f"/p/p/labels/picture/{F}?{q}").content)).convert("L")
    raw, raw_sel, drawn = pic("mode=none"), pic(f"mode=none&sel={m}"), pic("mode=all")
    assert raw.tobytes() == raw_sel.tobytes()          # no outline on the raw frame
    assert raw.tobytes() != drawn.tobytes()
    # close-up zoom: a smaller crop around the mask's centre, inside the frame; unknown zooms are 1x
    box, W, H = [960, 300, 1060, 400], 1920, 1080
    r1, r2, r8 = (review_labels.closeup_rect(box, W, H, z) for z in (1, 2, 8))
    assert abs((r2[2] - r2[0]) * 2 - (r1[2] - r1[0])) <= 2
    assert r8[2] - r8[0] >= 32
    assert all(0 <= r[0] < r[2] <= W and 0 <= r[1] < r[3] <= H for r in (r1, r2, r8))
    assert abs((r2[0] + r2[2]) / 2 - 1010) <= 1 and abs((r2[1] + r2[3]) / 2 - 350) <= 1
    c1, c2, c3 = (client.get(f"/p/p/labels/closeup/{F}?mask={m}&zoom={z}").content for z in (1, 2, 3))
    assert c1 != c2 and c1 == c3 and Image.open(io.BytesIO(c2)).width == 480
    # Enter again: every class fully checked in one step; Z takes it back
    for mid in v["untagged"]:
        client.post(f"/p/p/labels/act/{F}", json={"action": "class", "mask_ids": [mid], "class_id": 1})
    r = client.post(f"/p/p/labels/act/{F}", json={"action": "checked_all"})
    assert r.status_code == 400 and "Accept the frame first" in r.json()["error"]   # QE 14, PR 215
    before = client.post(f"/p/p/labels/act/{F}", json={"action": "accept"}).json()["state"]["checked"]
    r = client.post(f"/p/p/labels/act/{F}", json={"action": "checked_all"}).json()
    ids = sorted(c["id"] for c in json.loads(page.split('id="review-data">')[1].split("</script>")[0])["class_info"])
    assert r["note"] == "fully checked for every class" and r["state"]["checked"] == ids
    assert r["state"]["accepted"]
    r = client.post(f"/p/p/labels/act/{F}", json={"action": "undo"}).json()
    assert r["state"]["checked"] == before and r["state"]["accepted"]


def test_frame_list_filter_by_class_and_order_by_count(tmp_path):
    """Nick 2026-11-30: frames holding every ticked class, most / fewest objects first, after review."""
    client, folder = labeled(tmp_path, 3)
    page = client.get("/p/p/labels?sort=most").text
    assert "<th>Objects</th>" in page and 'id="todo-count">3<' in page
    # every synthetic frame: 2 untagged urchins (count toward each urchin type) and a sea star
    page = client.get("/p/p/labels?has=3").text   # sea star
    assert 'id="rg-total">3<' in page and '<option value="3" selected>sea star' in page
    # delete the sea star on one frame: it drops out of the filter, and its count falls for "most"
    v = client.get(f"/p/p/labels/frame/{F}").json()
    star = next(m["id"] for m in v["masks"] if m["name"] == "sea star")
    client.post(f"/p/p/labels/act/{F}", json={"action": "delete", "mask_ids": [star]})
    page = client.get("/p/p/labels?has=3").text
    assert 'id="rg-total">2<' in page and F not in page.split('id="label-frames"')[1]
    page = client.get("/p/p/labels?has=1&has=3&sort=fewest").text   # purple (untagged counts) and sea star
    assert 'id="rg-total">2<' in page
    rows = page.split('id="label-frames"')[1]
    assert rows.count('class="n-count">3<') == 2       # 2 untagged urchins once + 1 sea star
    page = client.get("/p/p/labels?sort=fewest").text.split('id="label-frames"')[1]
    assert page.index(F) < page.index("v_aaaaaa_1.png")   # F has one object fewer
    assert "No object class with id 99" in client.get("/p/p/labels?has=99").text
    page = client.get("/p/p/labels?has=4").text   # sunflower sea star: on no frame
    assert 'id="rg-total">0<' in page and "run SAM on the" not in page


def v_ids(client, frame):
    return client.get(f"/p/p/labels/frame/{frame}").json()["to_check"]


def test_masks_found_by_one_source_only_are_to_check_until_reviewed(tmp_path):
    """D125: on a frame made from an OWL still, a mask SAM found by only its text or only an OWL box is
    "to check": listed in the view (Tab goes there first), counted by the "to check first" order."""
    from app.sam import results
    client, folder = labeled(tmp_path)
    p = results.raw_path(folder, F)
    raw = json.loads(p.read_text())
    masks = [m for u in raw["units"].values() for m in u["masks"]]
    masks[0]["source"], masks[1]["source"] = "box", "both"
    p.write_text(json.dumps(raw))
    v = client.get(f"/p/p/labels/frame/{F}").json()
    assert v["to_check"] == [masks[0]["mask_id"]]
    m = next(x for x in v["masks"] if x["id"] == masks[0]["mask_id"])
    assert m["to_check"] and m["source"] == "box"
    page = client.get("/p/p/labels?sort=check").text
    assert "<th>SAM ≠ OWL</th>" in page
    rows = page.split('id="label-frames"')[1]
    assert rows.index(F) < rows.index("v_aaaaaa_1.png") and 'class="n-check">1<' in rows
    # D125t (Nick 2026-12-03: "screen the things they disagree on first and then skim the stuff they agree on"):
    # disagreements first is the default order; the tile carries an amber chip; Show keeps one side only.
    # The other frame gets two masks found by SAM's text only, so it leads by default and trails by name
    G = "v_aaaaaa_1.png"
    q = results.raw_path(folder, G)
    raw_g = json.loads(q.read_text())
    for g in [g for u in raw_g["units"].values() for g in u["masks"]][:2]:
        g["source"] = "text"
    q.write_text(json.dumps(raw_g))
    page = client.get("/p/p/labels").text
    grid = page.split('id="label-grid"')[1].split('id="label-frames"')[0]
    assert grid.index(G) < grid.index(F) and 'class="rg-disagree">2 SAM ≠ OWL<' in grid and ">1 SAM ≠ OWL<" in grid
    page = client.get("/p/p/labels?sort=name").text.split('id="label-grid"')[1]
    assert page.index(F) < page.index(G)
    client.post(f"/p/p/labels/act/{G}", json={"action": "delete", "mask_ids": v_ids(client, G)})   # decided: agree now
    page = client.get("/p/p/labels?show=disagree").text
    assert 'id="rg-total">1<' in page and f'data-file="{F}"' in page and f'data-file="{G}"' not in page
    page = client.get("/p/p/labels?show=agree").text
    assert f'data-file="{F}"' not in page and f'data-file="{G}"' in page
    # the viewer's picture (Nick on 279: "make the thin bounding box already around the object to be dotted"): only that
    # object's own box changes, dotted, nothing drawn outside it; marks=0 (the Diff marks toggle) draws it solid
    import io
    import numpy as np
    from PIL import Image

    def pic(marks):
        r = client.get(f"/p/p/labels/picture/{F}?mode=all&marks={marks}")
        return np.asarray(Image.open(io.BytesIO(r.content)).convert("RGB")).astype(int)
    on, off = pic(1), pic(0)
    ys, xs = np.nonzero(abs(on - off).sum(axis=2) > 60)
    assert len(xs)
    k = on.shape[1] / v["width"]
    x0, y0, x1, y1 = (round(c * k) for c in m["box"])
    assert xs.min() >= x0 - 8 and xs.max() <= x1 + 8 and ys.min() >= y0 - 8 and ys.max() <= y1 + 8   # JPEG blocks
    # a decision on the mask (here: its class) clears it
    client.post(f"/p/p/labels/act/{F}", json={"action": "class", "mask_ids": [masks[0]["mask_id"]], "class_id": 3})
    assert client.get(f"/p/p/labels/frame/{F}").json()["to_check"] == []
    assert (pic(1) == pic(0)).all()
    assert "rg-disagree" not in client.get("/p/p/labels").text and ">0 SAM" not in client.get("/p/p/labels").text


def test_review_opens_on_thumbnails_and_a_frame_can_be_dropped(tmp_path):
    """Flow mock v5: Review masks + labels opens on a thumbnail grid (masks drawn); × drops a frame (Review frames'
    D: rejected/, never erased) and Z brings it back."""
    client, folder = labeled(tmp_path)
    files = [f"v_aaaaaa_{i}.png" for i in range(2)]
    page = client.get("/p/p/labels").text
    assert "<h1>Review masks + labels</h1>" in page and page.count('<div class="tile ') == len(files)
    assert "reviewgrid.js" in page and 'data-kind="masks"' in page and "/labeling/overlay/" in page
    r = client.post("/p/p/review/act", json={"file": files[0], "key": "D"})
    assert r.status_code == 200 and r.json()["status"] == "rejected"
    assert client.post("/p/p/review/act", json={"file": "", "key": "Z"}).json()["status"] != "rejected"


def test_grid_z_undoes_only_its_own_frame(tmp_path):
    """QE nit on 248: Z on the grid sends the dropped frame's name, so a later decision on another frame (made on
    Review frames) stays; the undo step of the other frame stays in the history."""
    client, folder = labeled(tmp_path)
    a, b = (f"v_aaaaaa_{i}.png" for i in range(2))
    act = lambda f, k: client.post("/p/p/review/act", json={"file": f, "key": k}).json()
    assert act(a, "D")["status"] == "rejected"           # the grid's drop
    assert act(b, "D")["status"] == "rejected"           # later, on Review frames
    z = act(a, "Z")
    assert z["file"] == a and z["status"] != "rejected"
    status = dict(sqlite3.connect(folder / "state.sqlite").execute("SELECT file, status FROM frames"))
    assert status[a] != "rejected" and status[b] == "rejected" and (folder / "rejected" / b).is_file()
    assert "error" in act(a, "Z")                        # nothing left for that frame: no other frame is touched
    assert dict(sqlite3.connect(folder / "state.sqlite").execute("SELECT file, status FROM frames"))[b] == "rejected"
    assert act("", "Z")["file"] == b                     # the page-wide Z (Review frames) still undoes the newest


def test_review_names_the_classes_sam_did_not_mask(tmp_path):
    """QE nit on 245: classes unticked on Frames + SAM are named on Review labels (D66: fully checked means looked for)."""
    from app.sam import results
    client, folder = labeled(tmp_path)
    assert 'id="skipped-classes"' not in client.get("/p/p/labels").text
    results.save_sources(folder, True, True, ["fish"])
    page = client.get("/p/p/labels").text
    assert 'id="skipped-classes"' in page and "<b>fish</b>" in page


def test_frames_sam_review_line_counts_masks_to_check(tmp_path):
    """Handoff item (mock v5: Review with what is left beside it): Frames + SAM's Review line says how many masks are
    left to check, the same count Review labels uses; a decision on the mask takes it off."""
    from app.sam import results
    from app.stages import review_labels
    client, folder = labeled(tmp_path)
    assert 'id="sam-to-check"' not in client.get("/p/p/labeling").text            # no one-source masks yet
    p = results.raw_path(folder, F)
    raw = json.loads(p.read_text())
    masks = [m for u in raw["units"].values() for m in u["masks"]]
    masks[0]["source"], masks[1]["source"] = "box", "text"
    p.write_text(json.dumps(raw))
    want = client.get(f"/p/p/labels/frame/{F}").json()["to_check"]
    page = client.get("/p/p/labeling").text
    assert f'<span id="sam-to-check">{len(want)} masks to check</span>' in page and len(want) == 2
    client.post(f"/p/p/labels/act/{F}", json={"action": "class", "mask_ids": [want[0]], "class_id": 3})
    assert '<span id="sam-to-check">1 mask to check</span>' in client.get("/p/p/labeling").text


def test_both_review_pages_use_the_one_review_grid(tmp_path):
    """Review module (Nick 2026-12-03: "those review pages should be the same module"): Review masks + labels and
    Review boxes share _review_grid.html and reviewgrid.js; the line reads "N of M frames"; the filters sit on a
    sub-line under Review next; one Class select (no "With" ticks); thumbnail captions carry no file names."""
    from pathlib import Path
    root = Path(__file__).parents[1] / "app" / "web"
    for page in ("review_labels.html", "review_boxes.html"):
        src = (root / "templates" / page).read_text()
        assert '{% import "_review_grid.html" as rg %}' in src and "rg.band(" in src and "rg.tile(" in src
        assert "reviewgrid.js" in src and "labelgrid.js" not in src
    assert not (root / "static" / "labelgrid.js").exists()
    client, folder = labeled(tmp_path, 3)
    page = client.get("/p/p/labels").text
    band = page.split('id="rg-top"')[1].split('id="label-grid"')[0]
    assert '<b id="todo-count">3</b> of <span id="rg-total">3</span> frames' in band
    assert band.index('id="rg-next"') < band.index('id="rg-filters"') and 'name="has"' in band and 'type="checkbox" onchange' not in band
    for cap in page.split('class="cap">')[1:]:
        assert ".png" not in cap.split("</div>")[0]            # no file names under the thumbnails
    assert page.count('class="cap">') == 3 and "3 objects" in page
    assert 'id="rg-total">3<' in client.get("/p/p/labels?has=").text   # the Class select's "all"


def test_accept_updates_the_thumbnail_tile():
    """Nick 2026-12-03: after Accept in the detail view the grid tile kept saying "to do"; labelreview.js now updates
    the tile (class done, status "accepted") as well as the list row."""
    from pathlib import Path
    js = (Path(__file__).parents[1] / "app" / "web" / "static" / "labelreview.js").read_text()
    assert "window.reviewGrid.mark(view.frame, st.accepted)" in js        # review module: the shared grid's call
    grid = (Path(__file__).parents[1] / "app" / "web" / "static" / "reviewgrid.js").read_text()
    assert "mark(key, done)" in grid and 'setState(t, done ? "done" : "todo")' in grid


def test_score_slider_hides_masks_and_accept_deletes_them(tmp_path):
    """D125r (the mock's REC 1, taken with "Ok build it"): the SAM score slider hides objects scored under it; Accept
    deletes them in the same step (so a hidden untagged urchin no longer blocks it) and Z brings them all back."""
    client, folder = labeled(tmp_path)
    page = client.get("/p/p/labels").text
    assert 'id="rv-thr" min="0.05" max="0.95" step="0.01" value="0.4"' in page   # starts at the run's cut-off
    v = client.get(f"/p/p/labels/frame/{F}").json()
    objs = [m for m in v["masks"] if m["kind"] == "object"]
    assert objs and all(m["score"] < 0.95 for m in objs) and v["untagged"]
    pic = lambda q: client.get(f"/p/p/labels/picture/{F}?{q}").content
    assert pic("mode=all&min=0.95") == pic("mode=areas") != pic("mode=all&min=0.4")   # hidden = not drawn
    assert pic("mode=map&min=0.95") != pic("mode=map")                                 # nor in the class map
    m = objs[0]
    x, y = (m["box"][0] + m["box"][2]) // 2, (m["box"][1] + m["box"][3]) // 2
    assert client.get(f"/p/p/labels/at/{F}?x={x}&y={y}&min=0.95").json()["mask_id"] != m["id"]
    r = client.post(f"/p/p/labels/act/{F}", json={"action": "accept"})
    assert r.status_code == 400 and "no type yet" in r.json()["error"]                  # D18 still holds
    assert client.post(f"/p/p/labels/act/{F}", json={"action": "accept", "below": 2}).status_code == 400
    r = client.post(f"/p/p/labels/act/{F}", json={"action": "accept", "below": 0.95}).json()
    assert r["state"]["accepted"] and f"{len(objs)} masks under the score deleted" in r["note"]
    assert not [k for k in r["masks"] if k["kind"] == "object"] and not r["untagged"]
    r = client.post(f"/p/p/labels/act/{F}", json={"action": "undo"}).json()            # one step brings all back
    assert not r["state"]["accepted"] and len([k for k in r["masks"] if k["kind"] == "object"]) == len(objs)


def test_both_review_pages_use_the_one_detail_panel(tmp_path):
    """Review module (D125r): one viewer + side panel (_review_panel.html) and one controller (reviewpanel.js) for
    Review boxes and Review masks; Tab / Shift+Tab, X, Space, [ ], Enter, Z, ` live there once; Tab never zooms the
    big picture; the panel is light and the picture backdrop dark grey (Nick: "dark grey not black")."""
    from pathlib import Path
    root = Path(__file__).parents[1] / "app" / "web"
    for page in ("review_labels.html", "review_boxes.html"):
        src = (root / "templates" / page).read_text()
        assert '{% import "_review_panel.html" as rp %}' in src and "rp.viewer(" in src and "reviewpanel.js" in src
    boxes, masks = ((root / "static" / f).read_text() for f in ("reviewboxes.js", "labelreview.js"))
    assert "keydown" not in boxes and "window.reviewPanel({" in boxes and "window.reviewPanel({" in masks
    assert "viewerFocus" not in boxes + masks and "focusOn" not in masks
    assert '"keydown"' not in masks.replace('window.addEventListener("keydown"', "")   # only its Esc for add mode
    css = (root / "static" / "style.css").read_text()
    assert ".viewer.rv { background: #2b2b2e;" in css and "--rv-bg: #f3f3f5" in css
    client, folder = labeled(tmp_path)
    page = client.get("/p/p/labels").text
    assert '<span class="rv-title">Masks</span>' in page and "+ Object <kbd>A</kbd>" in page


def test_accept_says_how_many_it_deletes():
    """QE 14 on 266: while the score slider hides any, Accept reads "Accept (deletes N)" on both review pages."""
    from pathlib import Path
    static = Path(__file__).parents[1] / "app" / "web" / "static"
    panel = (static / "reviewpanel.js").read_text()
    assert 'drops(n, hid) {' in panel and 'n ? "deletes " + n : ""' in panel
    assert "ui.drops(items.filter(b => b.owl && b.s < thr).length);" in (static / "reviewboxes.js").read_text()
    assert "ui.drops(st.accepted ? 0 : view.masks.filter(k => hidden(k.id)).length," in (static / "labelreview.js").read_text()


def test_accept_all_on_both_review_grids(tmp_path):
    """Nick 2026-12-03: "accept all that are not marked for deletion … to fast approve everything else". The shared grid
    has Accept all: every tile shown that is not dropped or done, through each viewer's own accept (boxes: the boxes
    the viewer starts with; masks: the frame accept, so D18 still refuses a frame with an untagged urchin); Undo takes
    the batch back."""
    from pathlib import Path
    root = Path(__file__).parents[1] / "app" / "web"
    js = (root / "static" / "reviewgrid.js").read_text()
    assert 'filter(t => t.classList.contains("todo"))' in js and "post(still(key), {boxes: d.boxes})" in js
    assert '{action: "accept", tag_rest: tagRest}' in js and "if (last.accept)" in js and '" untagged urchins tagged " + tagName' in js
    client, folder = labeled(tmp_path, 2)
    page = client.get("/p/p/labels").text
    assert 'id="rg-accept-all"' in page and ">Accept all</button>" in page
    r = client.post(f"/p/p/labels/act/{F}", json={"action": "accept"})          # the viewer's Enter: D18 refuses
    assert r.status_code == 400 and "no type yet" in r.json()["error"]
    # Nick 2026-12-03 ("Yes, tag them purple"): Accept all sends tag_rest, purple's id; one step, one Undo
    before = client.get(f"/p/p/labels/frame/{F}").json()
    purple = next(t["id"] for t in before["types"] if t["name"] == "purple urchin")
    assert f'data-tag-rest="{purple}" data-tag-rest-name="purple urchin"' in page
    assert before["untagged"]
    assert client.post(f"/p/p/labels/act/{F}", json={"action": "accept", "tag_rest": 3}).status_code == 400   # sea star
    assert client.post(f"/p/p/labels/act/{F}", json={"action": "accept", "tag_rest": True}).status_code == 400
    r = client.post(f"/p/p/labels/act/{F}", json={"action": "accept", "tag_rest": purple}).json()
    n = len(before["untagged"])
    assert r["state"]["accepted"] and r["untagged"] == [] and f"{n} untagged urchin{'s' if n != 1 else ''} tagged purple urchin" in r["note"]
    assert all(m["class_id"] == purple for m in r["masks"] if m["id"] in before["untagged"])
    r = client.post(f"/p/p/labels/act/{F}", json={"action": "undo"}).json()
    assert not r["state"]["accepted"] and sorted(r["untagged"]) == sorted(before["untagged"])
    # QE 14 on 275: the batch Undo leaves a frame alone whose newest step is no longer that accept
    assert '"kept"' in js and 'last_step !== "accept"' in js and "JSON.stringify(saved)" in js
    v = client.get(f"/p/p/labels/frame/{F}").json()
    assert v["last_step"] is None
    client.post(f"/p/p/labels/act/{F}", json={"action": "tag_all", "class_id": v["types"][0]["id"]})
    client.post(f"/p/p/labels/act/{F}", json={"action": "accept"})
    assert client.get(f"/p/p/labels/frame/{F}").json()["last_step"] == "accept"
    client.post(f"/p/p/labels/act/{F}", json={"action": "delete", "mask_ids": [v["order"][0]]})
    assert client.get(f"/p/p/labels/frame/{F}").json()["last_step"] == "delete"
    # D125t, QE 14 on 279: Diff marks toggle (M, remembered per browser); M is no urchin type's key
    assert 'id="rg-marks" checked' in page and 'localStorage.setItem(MARKS' in js
    assert "M" in __import__("app.review.tagging", fromlist=["RESERVED"]).RESERVED
    assert "urchin types and sea star fully checked" in page


def test_a_legend_chip_hides_its_class(tmp_path):
    """Nick 2026-12-03: "toggle the bounding box and mask on and off by clicking on the color icon next to the class
    name". hide= (class ids, u = untagged urchins) takes those masks off the picture and out of click-to-select."""
    import numpy as np
    client, folder = labeled(tmp_path)
    pic = lambda q="": np.asarray(Image.open(io.BytesIO(client.get(f"/p/p/labels/picture/{F}?mode=all{q}").content)).convert("RGB")).astype(int)
    shown, gone = pic(), pic("&hide=u")
    assert abs(shown - gone).sum() > 0 and (pic("&hide=99") == shown).all()
    assert client.get(f"/p/p/labels/at/{F}?x=1010&y=350").json()["mask_id"] is not None
    assert client.get(f"/p/p/labels/at/{F}?x=1010&y=350&hide=u").json()["mask_id"] is None
    js = (__import__("pathlib").Path(__file__).parents[1] / "app/web/static/labelreview.js").read_text()
    assert 'q.set("hide"' in js and "off: off.has(key)" in js
    # QE 14 on 280: Accept still accepts a hidden class, so its label counts them
    assert "!hidden(k.id) && offId(k.id)).length" in js
    panel = (__import__("pathlib").Path(__file__).parents[1] / "app/web/static/reviewpanel.js").read_text()
    assert 'hid ? hid + " hidden" : ""' in panel
