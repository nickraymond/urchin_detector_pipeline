"""Browser check (QE on PR 338, D202): a grid card shows only the squares its answer counts, before and after the
first tap, on a tall phone, a small one and a turned one.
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
        assert r["visible"] == r["fully_on_screen"] == r["yes"], r
    assert rows[0]["device"] == "iPhone 13" and rows[0]["visible"] >= 15      # 3+ rows: a card is worth grouping


def run(script: str, *pages) -> list[dict]:
    """The JSON lines of a script in tests/browser, given each (app, path) served on a port of its own."""
    import uvicorn
    urls, servers = [], []
    for app, path in pages:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", lifespan="off"))
        threading.Thread(target=srv.run, daemon=True).start()
        servers.append(srv)
        urls.append(f"http://127.0.0.1:{port}{path}")
    try:
        for _ in range(50):
            if all(s.started for s in servers):
                break
            time.sleep(0.1)
        out = subprocess.run(["node", str(JS.with_name(script)), *urls], capture_output=True, text=True, timeout=120)
    finally:
        for s in servers:
            s.should_exit = True
    rows = [json.loads(x) for x in out.stdout.splitlines() if x.startswith("{")]
    assert len(rows) == len(pages), out.stderr
    return rows


@pytest.mark.skipif(not _have_playwright(), reason="needs node + Playwright")
def test_a_dot_of_the_class_map_opens_its_mask_and_edit_recolors_it(cu, tmp_path):  # noqa: F811
    """D251, laptop then phone: the second page finds the class the first one gave."""
    from app.annotate import class_map
    from app.sam import classes
    from app.web import mobile
    from tests.test_annotate_cleanup import database
    from tests.test_class_map import lay
    from tests.test_look import CL, project
    client, folder = cu
    project(tmp_path / "mine", [[("urchin", "urchin")]])
    for sub in ("sam_raw", "frames", "look"):
        shutil.rmtree(folder / sub, ignore_errors=True)
        shutil.copytree(tmp_path / "mine" / sub, folder / sub)
    shutil.copy(tmp_path / "mine" / classes.FILE_NAME, folder / classes.FILE_NAME)
    lay(folder)
    class_map._path(folder).write_bytes(class_map.layout(class_map.look.store(folder).e).tobytes())
    conn = database(folder)
    conn.execute("DELETE FROM frames")
    conn.execute("INSERT INTO frames (file, video, status) VALUES ('s000.jpg', '', 'kept')")
    conn.commit()
    conn.close()
    data = folder.parent.parent
    rows = run("class_map.js", (client.app, "/p/p/annotate/cleanup"),
               (phone_server.make_app(data, main=lambda: client.app), f"/a/{mobile.app_token(data)}/p/p/annotate/cleanup"))
    for r, was in zip(rows, ("urchin", "fish")):
        colour = {c["name"]: [int(classes.colour(c["id"], CL)[i:i + 2], 16) for i in (1, 3, 5)] for c in CL}
        assert r["name"] == {"text": was, "border": "0px"} and r["hidden"] and r["before"] == colour[was], r
        assert (r["on"], r["now"], r["after"], r["errors"]) == (["fish"], ["fish"], colour["fish"], []), r
        assert r["row"].split()[:3] == ["fish", "1", "1"], r


@pytest.mark.skipif(not _have_playwright(), reason="needs node + Playwright")
def test_enter_on_a_square_never_picks_a_class(cu, tmp_path):  # noqa: F811
    """QC of PR 384: with no big button (urchins without a type) Enter pressed the first class. A word stays whole on a
    small phone."""
    from app.sam import classes
    from tests.test_look import project
    client, folder = cu
    project(tmp_path / "mine", [[("urchin", "urchin")]] * 8)
    for sub in ("sam_raw", "frames", "look"):
        shutil.rmtree(folder / sub, ignore_errors=True)
        shutil.copytree(tmp_path / "mine" / sub, folder / sub)
    names = ("purple urchin", "red urchin", "container ship")
    (folder / classes.FILE_NAME).write_text(json.dumps({
        "settings": classes.parse(classes.DEFAULT_FILE.read_text())["settings"],
        "classes": [{"id": i, "name": n, "kind": "object", "prompts": ["urchin"], **({"sam_group": "urchin"} if "urchin" in n else {"prompts": ["ship"]})}
                    for i, n in enumerate(names, 1)]}))
    from tests.test_annotate_cleanup import database
    conn = database(folder)
    conn.execute("DELETE FROM frames")
    conn.executemany("INSERT INTO frames (file, video, status) VALUES (?, '', 'kept')", [(f"s{i:03d}.jpg",) for i in range(8)])
    conn.commit()
    conn.close()
    rows = run("enter_key.js", (client.app, "/p/p/annotate/cleanup/groups"),
               (phone_server.make_app(folder.parent.parent), f"/m/{phone.token(folder)}"))
    for r in rows:
        assert (r["yes"], r["posts"], r["lines"]) == (0, [], 1), r


@pytest.mark.skipif(not _have_playwright(), reason="needs node + Playwright")
def test_the_back_button_covers_no_answer_on_a_small_laptop(cu):  # noqa: F811
    """QC of PR 387: at 1280 x 800 it lay over Can't tell, None of these, Undo and One by one."""
    from tests.test_review_one_class import fill
    client, folder = cu
    fill(folder, 20).close()
    r = run("review_bar.js", (client.app, "/p/p/annotate/cleanup/groups"))[0]
    assert r["covered"] == [] and r["buttons"] >= 9, r
