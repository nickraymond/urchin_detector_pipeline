"""The phone app (D201): the laptop app's pages with phone templates, served by the phone server under /a/<token>/,
and the one-tap class change on the phone review (Nick, 2026-12-21)."""

import io
import sqlite3

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.annotate import phone, phone_server
from app.review import state
from app.web import mobile
from tests.test_annotate_cleanup import cu   # noqa: F401 (fixture: a project with SAM masks)
from tests.test_annotate_label import files
from tests.test_annotate_media import text_of
from tests.test_studio_deploy import setup, trained_model   # noqa: F401 (fixture: a project with a trained model)


def phone_client(client, data_dir):
    return TestClient(phone_server.make_app(data_dir, lambda: None, lambda: client.app)), mobile.app_token(data_dir)


def test_only_the_token_and_the_listed_paths_reach_the_app(cu):
    client, folder = cu
    m, tok = phone_client(client, folder.parents[1])
    assert len(tok) >= 16 and mobile.app_token(folder.parents[1]) == tok          # kept: a bookmark keeps working
    assert m.get("/a/wrong-token-000000000/").status_code == 404
    assert m.get(f"/a/{tok}/fit").status_code == 404                              # not a phone page
    assert m.get(f"/a/{tok}/p/p/advanced").status_code == 404
    assert m.post(f"/a/{tok}/app/restart").status_code == 404
    assert m.get("/a/t\u00e9st-token-00000000000/").status_code == 404                # non-ASCII: 404, not 500
    assert m.post(f"/a/{tok}/p/p/annotate/media/local/add", data={"path": "/"}).status_code == 404   # no Mac paths
    assert not mobile.allowed("p/p/annotate/anything/else")
    r = m.post(f"/a/{tok}/p/p/annotate/media/upload", headers={"content-length": str(mobile.MAX_BODY + 1)},
               content=b"")
    assert r.status_code == 413
    r = m.get(f"/a/{tok}", follow_redirects=False)
    assert r.headers["location"] == f"/a/{tok}/"
    home = m.get(f"/a/{tok}/")
    assert home.status_code == 200 and 'nav class="tabs"' in home.text and f'href="/a/{tok}/p/p/annotate/media"' in home.text
    # an action is the laptop's own route; its redirect stays in the phone app
    r = m.post(f"/a/{tok}/p/p/annotate/cleanup/run", data={}, follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == f"/a/{tok}/p/p/annotate/cleanup"
    # a file response comes through whole (a thumbnail)
    f = files(folder)[0]
    r = m.get(f"/a/{tok}/p/p/framethumbs/{f}")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg" and len(r.content) > 500


def test_the_laptop_pages_are_unchanged(cu):
    client, folder = cu
    for path in ("/", "/jobs", "/p/p/annotate/media", "/p/p/annotate/cleanup", "/p/p/studio/deploy"):
        html = client.get(path).text
        assert 'nav class="tabs"' not in html and 'class="rail"' in html, path
    # the phone headers on a laptop request without a well-formed base change nothing
    html = client.get("/p/p/annotate/media", headers={mobile.MOBILE: "1", mobile.BASE: "evil"}).text
    assert 'nav class="tabs"' not in html


def test_every_annotate_step_on_the_phone(cu):
    client, folder = cu
    m, tok = phone_client(client, folder.parents[1])
    a = f"/a/{tok}/p/p/annotate"
    words = text_of(m.get(f"{a}/media?src=local").text)
    assert "This phone" in words and "Add photos or videos" in words and "Slice all" in words
    assert "transect/" in words
    words = text_of(m.get(f"{a}/review").text)
    assert "Kept 2 Left out 0" in words and "Crop →" in words      # D203: Crop comes between Review and Label
    html = m.get(f"{a}/label").text
    assert "Label image" in html and "Segment with SAM" in html and f'href="/a/{tok}/p/p/annotate/label?i=1"' in html
    html = m.get(f"{a}/cleanup").text
    assert f'href="/m/{phone.token(folder)}">Review</a>' in html
    assert "4 Masks Add missing 0 Approved 0 Suggested 4 To check Review 0 Blank scenes Class" in text_of(html)
    words = text_of(m.get(f"{a}/dataset").text)
    assert "Create dataset" in words and "Left out: 4 masks not approved" in words
    words = text_of(m.get(f"/a/{tok}/jobs").text)
    assert "SAM labeling" in words


def test_photos_from_the_phone_land_in_the_project(cu):
    client, folder = cu
    m, tok = phone_client(client, folder.parents[1])
    buf = io.BytesIO()
    Image.new("RGB", (320, 240), (90, 110, 100)).save(buf, "JPEG")
    r = m.post(f"/a/{tok}/p/p/annotate/media/upload", follow_redirects=False,
               files=[("files", ("IMG_0001.JPG", buf.getvalue(), "image/jpeg")),
                      ("files", ("notes.txt", b"x", "text/plain"))])
    assert r.status_code == 303 and "error" not in r.headers["location"]
    up = list((folder / "uploads").glob("phone-*/*"))
    assert [p.name for p in up] == ["IMG_0001.JPG"]                 # only photos and videos are kept
    assert len(files(folder)) == 3 or "phone-" in text_of(m.get(f"/a/{tok}/p/p/annotate/media?src=local").text)


def test_train_and_deploy_on_the_phone(setup):
    client, folder, cfg, mdir = setup
    m, tok = phone_client(client, folder.parents[1])
    s = f"/a/{tok}/p/p/studio"
    assert "Train new" in m.get(f"{s}/new").text
    words = text_of(m.get(f"{s}/models").text)
    assert "Models" in words and "d-001" in words
    html = m.get(f"{s}/deploy").text
    assert "OpenMV N6" in html and f'href="{s}/deploy?device=n6"' in html
    assert 'id="tnext"' in m.get(f"{s}/deploy?device=n6").text
    html = m.get(f"{s}/deploy?device=n6&types=detector").text
    assert 'id="sp"' in html and f'value="{mdir.name}"' in html
    html = m.get(f"{s}/deploy?device=n6&types=detector&step=4&pick={mdir.name}").text
    assert "Build 1" in html and "Not built" in html
    r = m.post(f"{s}/deploy", data={"device": "n6"}, follow_redirects=False)
    assert r.headers["location"].startswith(f"{s}/deploy?") and "Tick+at+least+one" in r.headers["location"]


def test_class_buttons_on_the_review_screen(cu):
    """Nick, 2026-12-21: a mask's other class is one tap on the review screen, and tapped squares of a card too."""
    client, folder = cu
    tok = phone.token(folder)
    m = TestClient(phone_server.make_app(folder.parents[1]))
    html = m.get(f"/m/{tok}").text
    assert 'value="other:' in html and "Other class" not in html
    sea_star = int(html.split('value="other:')[1].split('"')[0])
    conn = sqlite3.connect(folder / "state.sqlite")
    conn.row_factory = sqlite3.Row
    q = phone.queue(folder, conn, files(folder))
    m.post(f"/m/{tok}/answer", data={"file": q[0]["file"], "mask": q[0]["mask"], "what": f"other:{sea_star}"})
    assert q[0]["mask"] in state.mask_rows(conn, q[0]["file"])
    conn.close()
    assert text_of(m.get(f"/m/{tok}").text).startswith("p 1 / 4")


def test_a_card_gives_its_tapped_squares_another_class(cu):
    client, folder = cu
    conn = sqlite3.connect(folder / "state.sqlite")
    conn.row_factory = sqlite3.Row
    q = phone.queue(folder, conn, files(folder))
    cls = {c["name"]: c["id"] for c in __import__("app.sam.classes", fromlist=["x"]).read(folder)["data"]["classes"]}
    picked = [(q[0]["file"], q[0]["mask"])]
    phone.class_card(conn, folder, q, picked, cls["sea star"])
    assert q[0]["mask"] in state.mask_rows(conn, q[0]["file"])
    assert len(phone.queue(folder, conn, files(folder))) == len(q) - 1
    assert phone.undo(conn, folder)                                  # one Undo takes the change back
    assert len(phone.queue(folder, conn, files(folder))) == len(q)
    with pytest.raises(ValueError):
        phone.class_card(conn, folder, q, picked, 9999)
    conn.close()


def _links(html: str, tok: str) -> tuple[set[str], set[str]]:
    """Every phone-app path a page names: (pages to open, every path incl. form actions and JS URLs)."""
    import re
    every = {m.split("?")[0].split("#")[0] for m in re.findall(rf"/a/{tok}/([^\"'\s<>\\]*)", html)}
    pages = {m.split("#")[0] for m in re.findall(rf"(?:href|data-load)=\"/a/{tok}/([^\"]*)\"", html)}
    return pages, every


def _crawl(m, tok, start):
    """Opens every page linked from `start` (breadth first) and fails on any phone link or form off the allowlist."""
    seen, todo, bad = set(), list(start), []
    while todo and len(seen) < 200:
        path = todo.pop(0)
        if path in seen:
            continue
        seen.add(path)
        r = m.get(f"/a/{tok}/{path}")
        if r.status_code != 200 or "text/html" not in r.headers.get("content-type", ""):
            if r.status_code >= 400:
                bad.append((path, r.status_code))
            continue
        pages, every = _links(r.text, tok)
        bad += [(f"{path} → {x}", "off the allowlist") for x in every if not mobile.allowed(x)]
        todo += [x for x in pages if x not in seen and not x.split("?")[0].endswith((".jpg", ".png"))]
    return seen, bad


def test_every_phone_link_and_form_is_on_the_allowlist(cu):
    """QE's link crawl on PR 338: a phone page that links off the allowlist would show the phone a 404."""
    client, folder = cu
    m, tok = phone_client(client, folder.parents[1])
    seen, bad = _crawl(m, tok, ["", "jobs", "p/p/annotate/media", "p/p/annotate/media?src=local",
                                "p/p/annotate/review", "p/p/annotate/label", "p/p/annotate/cleanup",
                                "p/p/annotate/dataset"])
    assert not bad, bad
    assert {"p/p/annotate/dataset", "p/p/studio/new"} <= {s.split("?")[0] for s in seen}


def test_every_train_and_deploy_link_is_on_the_allowlist(setup):
    client, folder, cfg, mdir = setup
    m, tok = phone_client(client, folder.parents[1])
    seen, bad = _crawl(m, tok, ["p/p/studio/new", "p/p/studio/models", "p/p/studio/deploy",
                                "p/p/studio/deploy?device=n6&types=detector",
                                f"p/p/studio/deploy?device=n6&types=detector&step=4&pick={mdir.name}"])
    assert not bad, bad


def test_crop_before_label_on_the_phone(cu):
    """D203 (Nick, 2026-12-21): crop one still or all kept stills, greyed outside, back / next, saved shown; OWL and
    SAM then get the still's own crop; Review shows the stills cropped, with a Full picture box."""
    from app.annotate import crops
    client, folder = cu
    m, tok = phone_client(client, folder.parents[1])
    assert client.get("/p/p/annotate/crop", follow_redirects=False).headers["location"] == "/p/p/annotate/label"
    assert "Crop" not in text_of(client.get("/p/p/annotate/review").text).split("Review")[0]   # laptop strip: 5 steps
    a, b = files(folder)[:2]
    review = m.get(f"/a/{tok}/p/p/annotate/review").text
    assert f'href="/a/{tok}/p/p/annotate/crop"' in review and "Crop →" in text_of(review) and 'id="full"' not in review
    words = text_of(m.get(f"/a/{tok}/p/p/annotate/crop?f={a}").text)
    assert "Crop whole" in words and "1 / 2 · whole" in words and "Label →" in words
    page = m.get(f"/a/{tok}/p/p/annotate/crop?f={a}").text
    assert f'href="/a/{tok}/p/p/annotate/crop?f={b}"' in page and 'id="shade"' in page
    r = m.post(f"/a/{tok}/p/p/annotate/crop", data={"f": a, "what": "save", "scope": "one", "box": "0,60,320,180",
                                                     "w": 320, "h": 240}, follow_redirects=False)
    assert r.headers["location"] == f"/a/{tok}/p/p/annotate/crop?f={a}&saved=1"
    assert "✓ Saved" in text_of(m.get(r.headers["location"]).text)
    assert crops.for_files(folder, [a, b]) == {a: [0.0, 0.25, 1.0, 0.75]}
    pic = Image.open(io.BytesIO(m.get(f"/a/{tok}/p/p/annotate/crop/pic/{a}?s=320").content))
    assert pic.size == (320, 120)                                            # inside the crop
    full = Image.open(io.BytesIO(m.get(f"/a/{tok}/p/p/annotate/crop/pic/{a}?s=320&full=1").content))
    assert full.size == (320, 240)                                           # whole, the rest greyed
    review = m.get(f"/a/{tok}/p/p/annotate/review").text
    assert 'id="full"' in review and f"/annotate/crop/pic/{a}?s=240" in review
    m.post(f"/a/{tok}/p/p/annotate/crop", data={"f": b, "what": "save", "scope": "all", "box": "10,10,200,200",
                                                 "w": 320, "h": 240})
    assert set(crops.for_files(folder, [a, b])) == {a, b}
    m.post(f"/a/{tok}/p/p/annotate/crop", data={"f": b, "what": "whole", "scope": "one", "w": 320, "h": 240})
    assert set(crops.for_files(folder, [a, b])) == {a}
    r = m.post(f"/a/{tok}/p/p/annotate/crop", data={"f": a, "what": "save", "scope": "one", "box": "0,0,3,3",
                                                     "w": 320, "h": 240}, follow_redirects=False)
    assert "Draw+a+larger+box" in r.headers["location"]


def test_label_shows_the_crop_on_the_phone(cu):
    """D203 (Nick, 2026-12-21: "when I open label I expected to only see the cropped image"): with a crop saved, the
    phone Label picture shows only the crop, OWL boxes outside it are not shown, and "Full picture" shows it whole."""
    from app.annotate import owl_stills
    client, folder = cu
    m, tok = phone_client(client, folder.parents[1])
    a, b = files(folder)[:2]
    plain = m.get(f"/a/{tok}/p/p/annotate/label?i=0").text
    assert 'id="fullpic"' not in plain and 'class="cv"' not in plain
    m.post(f"/a/{tok}/p/p/annotate/crop", data={"f": a, "what": "save", "scope": "one", "box": "0,60,320,180",
                                                 "w": 320, "h": 240})
    owl_stills.write(folder, a, ["urchin"], [["urchin", 0.9, [0.1, 0.3, 0.2, 0.4]],
                                             ["urchin", 0.9, [0.1, 0.8, 0.2, 0.9]]], "owl", crop=[0, 0.25, 1, 0.75])
    pages = [m.get(f"/a/{tok}/p/p/annotate/label?i={i}").text for i in range(2)]
    page = next(p for p in pages if f"/{a}\"" in p)
    assert 'id="fullpic"' in page and 'data-crop="320 / 120"' in page and 'data-full="320 / 240"' in page
    assert 'class="cv" style="left: -0.0%; top: -50.0%; width: 100.0%; height: 200.0%"' in page
    assert page.count('class="bx"') == 1                                     # the box below the crop is not shown
    laptop = [client.get(f"/p/p/annotate/label?i={i}").text for i in range(2)]
    laptop = next(t for t in laptop if f"/{a}\"" in t)
    assert laptop.count('class="bx"') == 2 and 'id="fullpic"' not in laptop   # laptop unchanged (QC PR 342)


def test_label_full_picture_greys_outside_the_crop_in_a_browser(cu, tmp_path):
    """QC PR 342: in Full picture the grey and the outline sit on the crop, at the picture's own size (needs node +
    Playwright, like test_phone_card_fit_browser)."""
    import json
    import shutil
    import subprocess
    if not shutil.which("node"):
        pytest.skip("node not installed")
    client, folder = cu
    m, tok = phone_client(client, folder.parents[1])
    a = files(folder)[0]
    m.post(f"/a/{tok}/p/p/annotate/crop", data={"f": a, "what": "save", "scope": "one", "box": "0,60,320,180",
                                                 "w": 320, "h": 240})
    page = next(p for p in (m.get(f"/a/{tok}/p/p/annotate/label?i={i}").text for i in range(2)) if f"/{a}\"" in p)
    (tmp_path / "index.html").write_text(page)
    js = tmp_path / "check.js"
    js.write_text("""const {chromium} = require('playwright');
(async () => { const b = await chromium.launch(); const p = await b.newPage({viewport: {width: 390, height: 844}});
await p.goto('file://' + process.argv[2]); await p.check('#fullpic');
const r = await p.evaluate(() => { const h = document.getElementById('hero').getBoundingClientRect();
  const s = document.querySelector('.shade').getBoundingClientRect(), o = document.querySelector('.shade rect').getBoundingClientRect();
  return {h: [h.left, h.top, h.width, h.height], s: [s.left, s.top, s.width, s.height], o: [o.left, o.top, o.width, o.height]}; });
console.log(JSON.stringify(r)); await b.close(); })();""")
    try:
        out = subprocess.run(["node", str(js), str(tmp_path / "index.html")], capture_output=True, text=True,
                             timeout=60, check=True).stdout
    except subprocess.CalledProcessError as e:
        if "Cannot find module" in e.stderr:
            pytest.skip("Playwright not installed")
        raise
    r = json.loads(out)
    hl, ht, hw, hh = r["h"]
    assert r["s"] == pytest.approx(r["h"], abs=1)                            # the grey covers the whole picture
    ol, ot, ow, oh = r["o"]
    assert hh == pytest.approx(hw * 240 / 320, abs=1)                        # whole picture's shape
    assert (ol - hl, ot - ht, ow, oh) == pytest.approx((0, hh / 4, hw, hh / 2), abs=2)   # outline on the crop


def test_back_button_names_the_step_before(cu):
    """D205 (Nick, 2026-12-21: "a back arrow with a label at the bottom left to help get back to the previous
    screen ... good for mobile and desktop"): every Annotate step but the first has "← <step before>", the phone's
    Crop included."""
    client, folder = cu
    m, tok = phone_client(client, folder.parents[1])
    a = files(folder)[0]
    want = {"media": None, "review": "Add media", "label": "Crop", "cleanup": "Label", "dataset": "Clean up"}
    for step, before in want.items():
        page = m.get(f"/a/{tok}/p/p/annotate/{step}").text
        if before is None:
            assert 'id="back"' not in page
        else:
            assert f'id="back"' in page and f"← {before}</a>" in page, step
    crop = m.get(f"/a/{tok}/p/p/annotate/crop?f={a}").text
    assert f'id="back" href="/a/{tok}/p/p/annotate/review">← Review</a>' in crop
    laptop = {"media": None, "review": "Add media", "label": "Review", "cleanup": "Label", "dataset": "Clean up"}
    for step, before in laptop.items():
        page = client.get(f"/p/p/annotate/{step}").text
        assert ('id="an-back"' in page) == bool(before) and (not before or f"← {before}</a>" in page), step
