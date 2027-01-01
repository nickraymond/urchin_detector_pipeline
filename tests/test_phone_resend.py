"""D252 (Nick, 2026-12-31: "The app keep dropping and then when I reload I get this error"): a button's address reloaded
goes back to its page, and an answer that is sent twice is saved once."""

import sqlite3
import threading
import time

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


def at_once(n, send):
    """`send` n times at the same moment, as a link that hung lets them through."""
    gate, out = threading.Barrier(n), []

    def go():
        gate.wait()
        out.append(send().status_code)
    ts = [threading.Thread(target=go) for _ in range(n)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert out == [200] * n


def test_copies_that_arrive_together_count_once(cu, monkeypatch):  # noqa: F811
    """QC, PR 386: four copies at once were saved double, and then Undo gave nothing back."""
    client, folder = cu
    app, tok = phone_server.make_app(folder.parent.parent), phone.token(folder)
    conn = database(folder)
    q = phone.queue(folder, conn, files(folder))
    ids = [f"{x['mask']}:{x['file']}" for x in q]
    real = phone.queue
    monkeypatch.setattr(phone, "queue", lambda *a, **k: (real(*a, **k), time.sleep(0.1))[0])      # the gap they slipped through

    def post(path, **data):
        return lambda: TestClient(app).post(f"/m/{tok}/{path}", data=data, headers=SEND)
    assert len(q) >= 4
    at_once(4, post("card", what="yes", every=ids[:2], m=ids[1:2]))
    assert phone.steps(folder) == 1 and len((folder / phone.DIR / "taken_out.jsonl").read_text().splitlines()) == 1
    at_once(4, post("answer", file=q[2]["file"], mask=q[2]["mask"], what="yes"))
    assert phone.steps(folder) == 2
    at_once(4, lambda: client.post("/p/p/annotate/cleanup/groups", data={"what": "yes", "every": ids[3:4], "m": ids[3:4]}))   # the laptop
    assert phone.steps(folder) == 3
    for back, at in ((1, 3), (2, 4), (3, 5)):                       # every Undo gives back one answer
        at_once(4, post("undo", at=str(at)))
        assert len(real(folder, conn, files(folder))) == len(q) - 3 + back
    conn.close()


def test_copies_of_an_undo_on_fix_take_back_one_step(cu, monkeypatch):  # noqa: F811
    _, folder = cu
    app, tok = phone_server.make_app(folder.parent.parent), phone.token(folder)
    (folder / phone.DIR).mkdir(exist_ok=True)
    phone_fix._write(folder, {"items": {}, "drawn": {}, "done": [{"items": {}, "gone": {}} for _ in range(5)]})
    real = phone_fix.steps
    monkeypatch.setattr(phone_fix, "steps", lambda f: (real(f), time.sleep(0.1))[0])
    at_once(4, lambda: TestClient(app).post(f"/m/{tok}/fix/undo", data={"at": "5"}, headers=SEND))
    assert real(folder) == 4


def test_the_laptops_undo_address_reloaded(cu):  # noqa: F811
    client, _ = cu
    r = client.get("/p/p/annotate/cleanup/groups/undo", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/p/p/annotate/cleanup/groups"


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
