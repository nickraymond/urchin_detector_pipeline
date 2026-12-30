"""Browser check (QC of PR 357, D221): with "Change" open during a run the finished results still show, and the page goes to
the results when the run ends. Runs only where node and Playwright are installed; skipped elsewhere."""

import json
import socket
import subprocess
import threading
import time
from pathlib import Path

import pytest

from tests.test_optimize import URL, ask, done, site  # noqa: F401
from tests.test_phone_card_fit_browser import _have_playwright

JS = Path(__file__).parent / "browser" / "optimize_change.js"


@pytest.mark.skipif(not _have_playwright(), reason="needs node + Playwright")
def test_change_during_a_run_never_hides_the_results(site):  # noqa: F811
    import uvicorn
    client, folder, cfg = site
    client.post(URL + "/run", json=ask(detector=["Nano", "Tiny"], instance=["Nano"]))
    done(client)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    srv = uvicorn.Server(uvicorn.Config(client.app, host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=srv.run, daemon=True).start()
    try:
        for _ in range(50):
            if srv.started:
                break
            time.sleep(0.1)
        out = subprocess.run(["node", str(JS), f"http://127.0.0.1:{port}{URL}"], capture_output=True, text=True, timeout=120)
    finally:
        srv.should_exit = True
    got = {r["stage"]: r for r in (json.loads(x) for x in out.stdout.splitlines() if x.startswith("{"))}
    assert len(got) == 5, out.stderr
    ticks = got.pop("ticks")
    assert (ticks["before"], ticks["other"], ticks["here"]) == ("true", "false", "true")
    assert not got["again"]["errors"]
    seen = {k: (r["sizes"], r["stop"], r["results"]) for k, r in got.items()}
    assert seen == {"none": (3, 1, 0), "half": (3, 1, 1), "done": (0, 0, 1), "again": (3, 0, 0)}
    assert got["none"]["nano"] == got["half"]["nano"] == got["again"]["nano"] == "false"    # the changed choice waited
    assert got["again"]["run"] == 1
