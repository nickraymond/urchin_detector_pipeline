"""Browser check: Deploy's page follows a build without closing what is open (phone and laptop). Runs only where node and
Playwright are installed; the fake unit and board only, as in tests/test_studio_station.py."""

import json
import socket
import subprocess
import threading
import time
from pathlib import Path

import pytest

from app.annotate import phone_server
from app.studio import deploy, station
from app.web import mobile
from tests.test_clips import wait_for
from tests.test_phone_card_fit_browser import _have_playwright
from tests.test_studio_deploy import trained_model
from tests.test_studio_station import built, site  # noqa: F401  (the fixture)

JS = Path(__file__).parent / "browser" / "deploy_live.js"


@pytest.mark.skipif(not _have_playwright(), reason="needs node + Playwright")
def test_what_is_open_on_deploy_stays_open_during_a_build(site, monkeypatch):  # noqa: F811
    import uvicorn
    client, folder, cfg, mdir = site
    built(folder, mdir)
    client.post("/p/p/studio/station/install", data={"models": mdir.name, "device": "n6"}, follow_redirects=False)
    line, jc = station.latest(folder, mdir.name, "n6"), client.app.state.jobctl(cfg)
    assert wait_for(lambda: (jc.status(line["job"]) or {}).get("state") in ("done", "failed", "error"), 60)
    other = trained_model(folder)
    assert other.name != mdir.name
    built(folder, other)
    real, since = deploy.building, {}

    def building(jc_, folder_, model, devices):           # the other model's build: its line changes, then it is built
        got = real(jc_, folder_, model, devices)
        t = time.time() - since.setdefault("at", time.time())
        if model == other.name and t < since["for"]:
            got[0] = {**got[0], "step": "Failed", "why": f"part {int(t // 4)}", "active": True}
        return got
    monkeypatch.setattr(deploy, "building", building)
    look, looks = station.look, []

    def slow(*a, **k):                                    # the check of the station when the work is over: longer than 15 s
        looks.append(1)
        time.sleep(17)
        return look(*a, **k)
    monkeypatch.setattr(station, "look", slow)
    data = folder.parents[1]
    at, servers = [], []
    for app in (phone_server.make_app(data, lambda: None, lambda: client.app), client.app):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            at.append(s.getsockname()[1])
        servers.append(uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=at[-1], log_level="warning")))
        threading.Thread(target=servers[-1].run, daemon=True).start()
    try:
        assert wait_for(lambda: all(s.started for s in servers), 5)
        q = f"/p/p/studio/deploy?device=n6&pick={mdir.name},{other.name}&step="
        got = {}
        for n, base in enumerate((f"http://127.0.0.1:{at[0]}/a/{mobile.app_token(data)}", f"http://127.0.0.1:{at[1]}")):
            since.clear()
            looks.clear()
            since["for"] = 22
            out = subprocess.run(["node", str(JS), base + q + "4", base + q + "3", ["phone", "laptop"][n]],
                                 capture_output=True, text=True, timeout=120)
            r = [json.loads(x) for x in out.stdout.splitlines() if x.startswith("{")]
            assert len(r) == 1, out.stderr
            got[r[0]["name"]] = {**r[0], "looks": len(looks)}
    finally:
        for s in servers:
            s.should_exit = True
    assert set(got) == {"phone", "laptop"}
    for r in got.values():
        assert r["moved"] and r["open"] == [True, True] and r["same"] and r["install"] and r["tick"] and not r["errors"], r
        assert r["looks"] == 1, r                         # the station is asked once
    asked, still = got["laptop"]["hidden"]
    assert asked >= 2 and still, got["laptop"]
    assert got["laptop"]["typed"] == "pi@reef.local"
