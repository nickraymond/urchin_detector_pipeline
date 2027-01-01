"""Browser check: the Models list follows a training without closing what is open, on the phone and on the laptop. Runs only
where node and Playwright are installed; skipped elsewhere."""

import contextlib
import json
import os
import socket
import subprocess
import threading
import time
from pathlib import Path

import pytest

from app.annotate import phone_server
from app.studio import train as studio_train
from app.train import job as train_job
from app.web import mobile
from tests.test_dataset_loaders import frozen
from tests.test_phone_card_fit_browser import _have_playwright
from tests.test_studio_train import page  # noqa: F401  (the fixture: fake model types)

JS = Path(__file__).parent / "browser" / "models_live.js"


@contextlib.contextmanager
def served(client, data):
    """The phone's and the laptop's address of this app's pages."""
    import uvicorn
    at, servers = [], []
    for app in (phone_server.make_app(data, lambda: None, lambda: client.app), client.app):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            at.append(s.getsockname()[1])
        servers.append(uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=at[-1], log_level="warning")))
        threading.Thread(target=servers[-1].run, daemon=True).start()
    try:
        for _ in range(50):
            if all(s.started for s in servers):
                break
            time.sleep(0.1)
        yield f"http://127.0.0.1:{at[0]}/a/{mobile.app_token(data)}", f"http://127.0.0.1:{at[1]}"
    finally:
        for s in servers:
            s.should_exit = True


@pytest.mark.skipif(not _have_playwright(), reason="needs node + Playwright")
def test_train_new_is_as_it_was_left_after_back(page):  # noqa: F811
    client, folder = page
    frozen(folder)
    with served(client, folder.parents[1]) as (phone, laptop):
        out = subprocess.run(["node", str(JS.with_name("train_back.js")), f"{phone}/p/p/studio/", f"{laptop}/p/p/studio/"],
                             capture_output=True, text=True, timeout=150)
    got = {r["name"]: r for r in (json.loads(x) for x in out.stdout.splitlines() if x.startswith("{"))}
    assert set(got) == {"phone", "laptop"}, out.stderr
    for r in got.values():
        assert r["after"] == r["before"] and r["before"]["tab"] == r["before"]["shown"] == "outlines" and r["before"]["go"] == "Train 1 model", r


@pytest.mark.skipif(not _have_playwright(), reason="needs node + Playwright")
def test_what_is_open_stays_open_while_a_model_trains(page, monkeypatch):  # noqa: F811
    client, folder = page
    frozen(folder)
    monkeypatch.setattr(studio_train, "EPOCHS", 1000)
    monkeypatch.setitem(train_job.TRAINERS, "fake", "tests.fake_trainer:SlowTrainer")
    client.post("/p/p/studio/new", data={"version": 1, "models": ["yolox-nano-relu6-conv", "yoloxproto-nano-conv"]})
    try:
        with served(client, folder.parents[1]) as (phone, laptop):
            out = subprocess.run(["node", str(JS), f"{phone}/p/p/studio/models", f"{laptop}/p/p/studio/models", os.environ.get("SHOTS", "")],
                                 capture_output=True, text=True, timeout=150)
    finally:
        for part in client.get("/p/p/studio/models").text.split('action="/jobs/')[1:]:
            if part.split('"')[0].endswith("/cancel"):
                client.post(f"/jobs/{part.split('/')[0]}/cancel", data={"back": "/p/p/studio/models"})
    got = {r["name"]: r for r in (json.loads(x) for x in out.stdout.splitlines() if x.startswith("{"))}
    menu = got.pop("menu", None)
    assert set(got) == {"phone", "laptop"}, out.stderr
    assert menu and menu["menus"] and not menu["open"], menu
    assert got["phone"]["seen"] == [[True, False, True, False], [True, False, True, True]]      # type, its model, type, its model
    assert got["phone"]["saved"] == [True, False, True, True]                                   # Save loads the page again
    for r in got.values():
        assert r["same"] and r["moved"] and r["on"] and r["typed"] == "kelp" and not r["errors"], r


@pytest.mark.skipif(not _have_playwright(), reason="needs node + Playwright")
def test_models_is_never_wider_than_its_window(page):  # noqa: F811
    client, folder = page
    frozen(folder)
    client.post("/p/p/studio/new", data={"version": 1, "models": ["yoloxproto-nano-conv"]})
    with served(client, folder.parents[1]) as (_, laptop):
        out = subprocess.run(["node", str(JS.with_name("models_fit.js")), f"{laptop}/p/p/studio/models"], capture_output=True, text=True, timeout=150)
    got = [json.loads(x) for x in out.stdout.splitlines() if x.startswith("{")]
    assert [r["width"] for r in got] == [1024, 1152, 1280, 1440] * 2, out.stderr
    assert all(r["over"] <= 0 and r["held"] <= 0 for r in got), got


@pytest.mark.skipif(not _have_playwright(), reason="needs node + Playwright")
def test_a_refused_train_keeps_what_was_picked(page, monkeypatch):  # noqa: F811
    client, folder = page
    frozen(folder)
    monkeypatch.setattr(studio_train, "EPOCHS", 1000)
    monkeypatch.setitem(train_job.TRAINERS, "fake", "tests.fake_trainer:SlowTrainer")
    client.post("/p/p/studio/new", data={"version": 1, "models": ["yolox-nano-relu6-conv"]})
    try:
        with served(client, folder.parents[1]) as (phone, laptop):
            out = subprocess.run(["node", str(JS.with_name("train_refused.js")), f"{phone}/p/p/studio/", f"{laptop}/p/p/studio/"],
                                 capture_output=True, text=True, timeout=150)
    finally:
        for part in client.get("/p/p/studio/models").text.split('action="/jobs/')[1:]:
            if part.split('"')[0].endswith("/cancel"):
                client.post(f"/jobs/{part.split('/')[0]}/cancel", data={"back": "/p/p/studio/models"})
    got = {r["name"]: r for r in (json.loads(x) for x in out.stdout.splitlines() if x.startswith("{"))}
    assert set(got) == {"phone", "laptop"}, out.stderr
    for r in got.values():
        assert r["after"] == r["before"] and len(r["before"]["models"]) == 2 and not r["errors"], r
        assert not r["fresh"]["models"], r                     # opened anew it starts clean
