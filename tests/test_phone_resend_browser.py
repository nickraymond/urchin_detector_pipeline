"""Browser check (D252): an answer given while the connection is gone stays on screen, is sent again and is saved once,
also after a reload. Runs only with Playwright for Python: uv run --with playwright python -m pytest <this file>; CHROME =
a browser to use in place of Playwright's own."""

import os
import socket
import threading
import time

import pytest

from app.annotate import phone, phone_server
from tests.test_annotate_cleanup import cu   # noqa: F401  (the fixture)

play = pytest.importorskip("playwright.sync_api")


@pytest.fixture
def page(cu):  # noqa: F811
    import uvicorn
    _, folder = cu
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    srv = uvicorn.Server(uvicorn.Config(phone_server.make_app(folder.parent.parent), host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=srv.run, daemon=True).start()
    while not srv.started:
        time.sleep(0.05)
    with play.sync_playwright() as p:
        b = p.chromium.launch(executable_path=os.environ.get("CHROME") or None)
        pg = b.new_page(viewport={"width": 390, "height": 844})
        pg.goto(f"http://127.0.0.1:{port}/m/{phone.token(folder)}")
        yield pg, folder
        b.close()
    srv.should_exit = True


def saved(folder, n):
    for _ in range(100):
        if phone.steps(folder) >= n:
            break
        time.sleep(0.1)
    time.sleep(0.5)
    return phone.steps(folder)


def test_an_answer_goes_out_when_the_connection_is_back(page):
    pg, folder = page
    first = pg.locator("input[name=every]").first.get_attribute("value")
    n = pg.locator("input[name=m]:enabled").count()
    pg.route("**/card", lambda r: r.abort())
    pg.click("#no")
    pg.wait_for_selector("#unsent:has-text('Not saved yet')")
    assert phone.steps(folder) == 0 and pg.locator("input[name=every]").first.get_attribute("value") == first
    pg.unroute("**/card")
    assert saved(folder, n) == n
    pg.wait_for_function("f => document.querySelector('input[name=every]')?.value !== f", arg=first)
    assert pg.locator("#unsent").is_hidden() and "/card" not in pg.url


def test_a_lost_reply_does_not_answer_or_undo_twice(page):
    pg, folder = page
    n = pg.locator("input[name=m]:enabled").count()
    times = []

    def lose(route):                                  # the Mac gets it, the phone never hears
        times.append(1)
        if len(times) == 1:
            route.fetch()
            route.abort()
        else:
            route.continue_()
    pg.route("**/card", lose)
    with pg.expect_navigation():
        pg.click("#no")
    assert len(times) == 2 and saved(folder, n) == n
    times.clear()
    pg.route("**/undo", lose)
    with pg.expect_navigation():
        pg.click("text=Undo")
    assert len(times) == 2 and saved(folder, 2 * n) == 2 * n


def test_a_reload_sends_the_answer_that_was_waiting(page):
    pg, folder = page
    n = pg.locator("input[name=m]:enabled").count()
    pg.route("**/card", lambda r: r.abort())
    pg.click("#no")
    pg.wait_for_selector("#unsent:has-text('Not saved yet')")
    pg.unroute("**/card")
    pg.evaluate("window.stop()")
    pg.reload()
    assert saved(folder, n) == n
