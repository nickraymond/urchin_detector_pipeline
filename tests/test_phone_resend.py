"""D252 (Nick, 2026-12-31: "The app keep dropping and then when I reload I get this error"): a button's address reloaded
goes back to its page, and an answer that is sent twice is saved once."""

import sqlite3

from fastapi.testclient import TestClient

from app import db
from app.annotate import phone, phone_fix, phone_server
from tests.test_annotate_cleanup import cu, database, files   # noqa: F401  (cu: the fixture)
from tests.test_mobile_app import phone_client

SEND = {"X-Phone-Send": "1"}


def test_a_buttons_address_reloaded_goes_to_its_page(cu):  # noqa: F811
    client, folder = cu
    m, app_tok = phone_client(client, folder.parents[1])
    tok = phone.token(folder)
    for what, to in (("card", ""), ("answer", ""), ("undo", ""), ("look", ""), ("fix/undo", "/fix")):
        r = m.get(f"/m/{tok}/{what}", follow_redirects=False)
        assert r.status_code == 303 and r.headers["location"] == f"/m/{tok}{to}", what
    assert m.get(f"/m/{tok}/card").status_code == 200
    for path, to in (("cleanup/look", "cleanup"), ("cleanup/map/make", "cleanup/map"), ("label/run", "label"), ("cleanup/run", "cleanup")):
        r = m.get(f"/a/{app_tok}/p/p/annotate/{path}", follow_redirects=False)
        assert r.status_code == 303 and r.headers["location"] == f"/a/{app_tok}/p/p/annotate/{to}", path
    assert m.get(f"/a/{app_tok}/jobs/1/cancel").status_code == 200                       # up to a page that exists
    for bad in ("/m/wrong/card", "/a/wrong-token-000000000/p/p/annotate/cleanup/look", "/nothing"):
        assert m.get(bad).status_code == 404, bad


def test_the_phones_script_gets_the_next_address(cu):  # noqa: F811
    _, folder = cu
    m, tok = TestClient(phone_server.make_app(folder.parent.parent)), phone.token(folder)
    page = m.get(f"/m/{tok}").text
    assert "X-Phone-Send" in page and page.count('name="at" value="0"') == 1
    assert "X-Phone-Send" in m.get(f"/m/{tok}/fix").text or phone_fix.step([]) == ""
    r = m.post(f"/m/{tok}/undo", headers=SEND, follow_redirects=False)
    assert r.status_code == 200 and r.json() == {"to": f"/m/{tok}"}
    assert m.post(f"/m/{tok}/undo", follow_redirects=False).status_code == 303           # a plain form, as before
    assert m.post("/m/wrong/undo", headers=SEND).status_code == 404


def test_an_answer_and_an_undo_sent_twice_count_once(cu):  # noqa: F811
    _, folder = cu
    m, tok = TestClient(phone_server.make_app(folder.parent.parent)), phone.token(folder)
    conn = database(folder)
    q = phone.queue(folder, conn, files(folder))
    every = [f"{x['mask']}:{x['file']}" for x in q[:3]]
    card = {"what": "yes", "every": every, "m": every[1:], "again": "1"}
    noted = folder / phone.DIR / "taken_out.jsonl"
    for _ in range(2):
        m.post(f"/m/{tok}/card", data=card, headers=SEND)
        assert phone.steps(folder) == 2 and len(noted.read_text().splitlines()) == 1
    m.post(f"/m/{tok}/answer", data={"file": q[3]["file"], "mask": q[3]["mask"], "what": "yes"})
    assert phone.steps(folder) == 3
    for _ in range(2):
        m.post(f"/m/{tok}/undo", data={"at": "3"}, headers=SEND)                         # only the newest answer comes back
        assert phone.steps(folder) == 4 and len(phone.queue(folder, conn, files(folder))) == len(q) - 2
    conn.close()


def test_opening_a_project_does_not_wait_for_a_writer(tmp_path):
    path = tmp_path / "state.sqlite"
    db.connect(path, create=True).close()
    busy = sqlite3.connect(path)
    busy.execute("BEGIN IMMEDIATE")                  # a job or another page is writing
    try:
        conn = db.connect(path)                      # was "database is locked" after 5 s
        assert len(db.stage_statuses(conn)) == len(db.STAGES)
        conn.close()
    finally:
        busy.rollback()
        busy.close()


def test_an_answer_that_cannot_be_saved_is_an_error_the_phone_sends_again(cu, monkeypatch):  # noqa: F811
    _, folder = cu
    m, tok = TestClient(phone_server.make_app(folder.parent.parent), raise_server_exceptions=False), phone.token(folder)

    def locked(*a, **k):
        raise sqlite3.OperationalError("database is locked")
    monkeypatch.setattr(phone, "act", locked)
    assert m.post(f"/m/{tok}/card", data={"what": "yes", "every": ["1:a"], "m": ["1:a"]}, headers=SEND).status_code == 500
