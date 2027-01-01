"""D253 (Nick, 2026-12-31: "a way to always be able to navigate from the page I am on back to the previous page")."""

import re

from fastapi.testclient import TestClient

from app.annotate import phone, phone_server
from tests.test_annotate_cleanup import cu, database, files  # noqa: F401  (cu: the fixture)
from tests.test_annotate_media import text_of
from tests.test_mobile_app import phone_client

BACK = re.compile(r'id="(?:an-)?back" href="([^"]*)"[^>]*>← ([^<]+)</a>')
PARTS = re.compile(r"/live/|/train/counts|/nereus$|/map/mask|^/$")          # pieces of a page, and Projects, the first page


def pages(app) -> list[str]:
    from fastapi.responses import HTMLResponse
    return sorted({r.path for r in app.routes if "GET" in (getattr(r, "methods", None) or ())
                   and getattr(r, "response_class", None) is HTMLResponse and not PARTS.search(r.path)})


def test_every_page_has_one_way_back_bottom_left(cu):  # noqa: F811
    client, folder = cu
    m, tok = phone_client(client, folder.parents[1])
    seen = {"laptop": {}, "phone": {}}
    for path in pages(client.app):
        if re.sub(r"^/p/\{name\}|\{", "", path) != path.replace("/p/{name}", ""):
            continue                                  # a page of one model or card: test_the_parents
        url = path.replace("{name}", "p")
        for where, get in (("laptop", client.get(url)), ("phone", m.get(f"/a/{tok}{url}"))):
            if get.status_code == 404 and where == "phone":
                continue                              # only on the laptop
            page = get.text
            assert get.status_code == 200, (where, url, page[:300])
            if str(get.url.path) != (f"/a/{tok}" if where == "phone" else "") + url:
                continue                              # it opens another page
            got = BACK.findall(page)
            assert len(got) == 1, (where, url, got, [x for x in seen])
            assert got[0][0].startswith(f"/a/{tok}/" if where == "phone" else "/"), (where, url, got)
            assert "Back to Clean up" not in page
            seen[where][url] = got[0][1]
    p = "/p/p/"
    assert {k: seen["laptop"][p + k] for k in ("annotate/media", "annotate/cleanup/groups", "train", "studio/models", "studio/optimize", "labels")} == {
        "annotate/media": "Projects", "annotate/cleanup/groups": "Clean up", "train": "Advanced", "studio/models": "Train", "studio/optimize": "Train",
        "labels": "Advanced"}
    assert {k: seen["phone"][p + k] for k in ("annotate/media", "annotate/missing", "studio/new", "studio/optimize", "studio/deploy")} == {
        "annotate/media": "Projects", "annotate/missing": "Clean up", "studio/new": "Dataset", "studio/optimize": "Train", "studio/deploy": "Optimize"}
    assert seen["phone"]["/jobs"] == "Projects" and len(seen["laptop"]) > 25 and len(seen["phone"]) > 12, seen


def test_the_parents_of_pages_about_one_thing():
    from types import SimpleNamespace as N

    from app.web import back
    at = lambda path: back.parent(N(url=N(path=path), headers={}), {"name": "my reef"})  # noqa: E731
    assert at("/p/my reef/models/m4/eval/x")["href"] == "/p/my%20reef/models"
    assert at("/bench/cards/3")["href"] == "/bench/cards" and at("/jobs")["href"] == "/p/my%20reef" and at("/") is None


def test_the_phone_review_goes_back_to_the_numbers(cu):  # noqa: F811
    """Opened from its own link there is no phone app to go back to: the review has its own summary, which names no app link."""
    client, folder = cu
    data, tok = folder.parents[1], phone.token(folder)
    m = TestClient(phone_server.make_app(data, main=lambda: client.app))
    page = m.get(f"/m/{tok}").text
    assert BACK.findall(page) == [(f"/m/{tok}/summary", "Clean up")] and "data-app" in page
    words = text_of(m.get(f"/m/{tok}/summary").text)
    assert "Clean up 4 Masks 0 Approved 0 Suggested 4 To check Review" in words, words
    conn = database(folder)
    q = phone.queue(folder, conn, files(folder))
    phone.act(conn, folder, q, "partial:1", [(q[0]["file"], q[0]["mask"])], [(q[0]["file"], q[0]["mask"])])
    conn.close()
    for p in ("", "/fix", "/area", "/summary"):
        t = m.get(f"/m/{tok}{p}").text
        assert ('id="back"' in t) == (p != "/summary") and "/a/" not in re.sub(r"<script>.*?</script>", "", t, flags=re.S), p
    assert m.get("/m/wrong-token-000/summary").status_code == 404




def test_a_jobs_log_is_a_page_with_a_way_back(cu):  # noqa: F811
    """The job line at the top of every page opens the log: it was plain text without the menu, a dead end."""
    client, folder = cu
    jobs = folder.parents[1] / "jobs"
    jobs.mkdir(exist_ok=True)
    (jobs / "77.log").write_text("line one <b>\n")
    page = client.get("/jobs/77/log", headers={"accept": "text/html,*/*"}).text
    assert BACK.findall(page) == [("/jobs", "Jobs")] and "line one &lt;b&gt;" in page and "Projects" in page
    assert client.get("/jobs/77/log").text == "line one <b>\n"            # anything that is not a browser gets the text
