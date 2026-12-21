"""Browser check (QE on PR 338, D202): a grid card shows only the squares its answer counts, before and after the
first tap brings up the "N tapped · change to" row, on a tall phone, a small one and a turned one.
Runs only where node and Playwright are installed (tests/browser/card_fit.js); skipped elsewhere."""

import json
import shutil
import socket
import subprocess
import threading
import time
from pathlib import Path

import pytest

from app.annotate import phone, phone_server
from tests.test_annotate_cleanup import cu  # noqa: F401  (the fixture)

JS = Path(__file__).parent / "browser" / "card_fit.js"


def _have_playwright() -> bool:
    node = shutil.which("node")
    return bool(node) and subprocess.run([node, "-e", "require('playwright')"], capture_output=True).returncode == 0


@pytest.mark.skipif(not _have_playwright(), reason="needs node + Playwright")
def test_a_card_shows_what_its_answer_counts(cu, monkeypatch):  # noqa: F811
    import uvicorn
    client, folder = cu
    real = phone.cards

    def many(*a, **k):                     # one card of 36 squares: more than any phone shows
        c = next(c for c in real(*a, **k) if c["kind"] == "place")
        return [dict(c, masks=(c["masks"] * 18)[:36])]
    monkeypatch.setattr(phone, "cards", many)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    srv = uvicorn.Server(uvicorn.Config(phone_server.make_app(folder.parent.parent), host="127.0.0.1", port=port,
                                        log_level="warning"))
    threading.Thread(target=srv.run, daemon=True).start()
    try:
        for _ in range(50):
            if srv.started:
                break
            time.sleep(0.1)
        out = subprocess.run(["node", str(JS), f"http://127.0.0.1:{port}/m/{phone.token(folder)}"],
                             capture_output=True, text=True, timeout=120)
    finally:
        srv.should_exit = True
    rows = [json.loads(x) for x in out.stdout.splitlines() if x.startswith("{")]
    assert len(rows) == 3, out.stderr
    for r in rows:                          # Yes counts the tapped square back in: every square seen is one answered
        assert r["visible"] == r["fully_on_screen"] == r["yes"] and r["tappedRow"] == "visible", r
    assert rows[0]["device"] == "iPhone 13" and rows[0]["visible"] >= 18      # 3+ rows: a card is worth grouping
