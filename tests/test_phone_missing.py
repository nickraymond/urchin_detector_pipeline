"""Add missing on the phone (D242): boxes round animals without a mask go to SAM, areas nobody can label are left out."""

import io
import json
import os
import shutil
import socket
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from app import db
from app.annotate import missing, phone_server, spotcheck
from app.export import writers
from app.jobctl import JobControl
from app.review import state
from app.sam import classes
from app.stages import label
from app.web import mobile
from tests.test_annotate_cleanup import cu, wait_for   # noqa: F401 (fixture: a project with SAM masks)
from tests.test_annotate_label import files
from tests.test_annotate_media import text_of
from tests.test_mobile_app import phone_client

JS = Path(__file__).parent / "browser" / "add_missing.js"
TINY, WATER = [244, 94, 262, 206], [120, 10, 160, 50]      # round the urchin at (250-256, 100-200); nothing there


@pytest.fixture
def ph(cu, monkeypatch):   # noqa: F811
    """(phone client, "/a/<token>/p/p/annotate", project folder, conn, its first still) with that urchin's mask gone."""
    client, folder = cu
    monkeypatch.setattr(label, "ADD_PREDICTOR", "tests.fake_sam:FakeClickPredictor")
    m, tok = phone_client(client, folder.parents[1])
    conn, f = db.connect(folder / "state.sqlite"), files(folder)[0]
    fin = state.final(folder, conn, f, classes.read(folder)["data"]["classes"])
    state.delete(conn, folder, f, [o["mask_id"] for o in fin["objects"] if o["box"][0] == 250])
    yield m, f"/a/{tok}/p/p/annotate", folder, conn, f
    conn.close()


def acts(m, at, f):
    def act(**k):
        return m.post(at + "/missing/act", content=json.dumps({"file": f, **k}), headers={"content-type": "application/json"})
    return act


def test_a_box_becomes_a_mask_and_a_wrong_one_comes_off(ph):
    m, at, folder, conn, f = ph
    assert f'href="{at}/missing"' in m.get(at + "/cleanup").text
    page = m.get(at + "/missing").text
    assert "Add missing" in page and "1 / 2" in page and "Next still →" in page
    assert "Finish →" in m.get(f"{at}/missing?f={files(folder)[1]}").text
    act, still = acts(m, at, f), lambda: m.get(f"{at}/missing/still?f={f}").json()
    before = len(still()["labels"])
    got = act(what="add", box=[-20, 94, 262, 900], class_id=1).json()["boxes"]
    assert got[0]["box"] == [0, 94, 262, 240] and got[0]["state"] == "drawn"                   # held to the still
    assert act(what="remove", id=got[0]["id"]).json()["boxes"] == []
    assert "3 Masks" in text_of(m.get(at + "/cleanup").text)
    raw = os.stat(folder / "sam_raw")
    act(what="add", box=TINY, class_id=1)
    act(what="add", box=WATER, class_id=1)
    assert [b["state"] for b in act(what="send").json()["boxes"]] in (["wait"] * 2, ["done", "none"])
    assert wait_for(lambda: [b["state"] for b in still()["boxes"]] == ["done", "none"], 60)
    s = still()
    assert len(s["labels"]) == before and s["boxes"][0]["p"]                                   # his own is not drawn twice
    os.utime(folder / "sam_raw", ns=(raw.st_atime_ns, raw.st_mtime_ns))                        # an exFAT folder's time stays as it was
    assert "4 Masks" in text_of(m.get(at + "/cleanup").text)
    act(what="send")                                                                          # nothing new: no second mask
    fresh = [o for o in state.final(folder, conn, f, classes.read(folder)["data"]["classes"])["objects"] if o["added"]]
    assert [(o["box"], o["class_id"]) for o in fresh] == [([250, 100, 256, 200], 1)]
    data = classes.read(folder)["data"]["classes"]
    kinds = {x["mask"]: x["kind"] for x in spotcheck.masks(folder, conn, [f], data)[0]}
    assert kinds[fresh[0]["mask_id"]] == "approved"                                            # it goes into the dataset
    page = m.get(at + "/missing/new").text
    assert "New masks" in page and page.count('name="shown"') == 1
    one = f"{fresh[0]['mask_id']}:{f}"
    r = m.post(at + "/missing/new", data={"shown": one, "wrong": one}, follow_redirects=False)
    assert r.status_code == 303
    assert [b["state"] for b in still()["boxes"]] == ["none", "none"]
    assert not [o for o in state.final(folder, conn, f, data)["objects"] if o["added"]]
    r = m.get(at + "/missing/new", follow_redirects=False)
    assert r.headers["location"].endswith(f"/missing?f={f}")                                   # back to draw it again
    assert m.get(at + "/missing/new", follow_redirects=False).headers["location"].endswith("/cleanup")      # but only once
    boxes = act(what="add", box=[v + 1 for v in TINY], class_id=1).json()["boxes"]             # drawn anew: in the old one's place
    assert [(b["box"][0], b["state"]) for b in boxes] == [(WATER[0], "none"), (TINY[0] + 1, "drawn")]


def test_a_box_sam_never_got_to_goes_along_with_the_next(cu, monkeypatch):   # noqa: F811
    _, folder = cu
    monkeypatch.setattr(label, "ADD_PREDICTOR", "tests.fake_sam:FakeClickPredictor")
    sent = []
    monkeypatch.setattr(JobControl, "submit", lambda self, kind, params, **k: sent.append(params["items"]) or len(sent))
    conn, f, jc = db.connect(folder / "state.sqlite"), files(folder)[0], JobControl(folder / "jobs")
    data = classes.read(folder)["data"]["classes"]
    missing.add(folder, f, TINY, 1, 320, 240)
    for how, want in (("queued", "wait"), ("running", "wait"), ("cancelled", "drawn"), ("done", "none")):
        monkeypatch.setattr(jc.store, "get", lambda j: {"state": how})                         # noqa: B023
        missing.send(folder, conn, jc, f)
        assert missing.still(folder, conn, jc, f, data)["boxes"][0]["state"] == want
        if how == "running":
            with pytest.raises(ValueError, match="still drawing"):
                missing.remove(folder, conn, jc, f, missing.still(folder, conn, jc, f, data)["boxes"][0]["id"])
    assert len(sent) == 2 and sent[0][0]["request"] == sent[1][0]["request"]                   # so a job that goes on adds no second mask
    for k in range(55):
        missing.add(folder, f, [5 * k, 10, 5 * k + 5, 20], 1, 320, 240)
    assert len(missing.send(folder, conn, jc, f)) == 2 and [len(x) for x in sent[2:]] == [50, 5]
    conn.close()


def test_the_laptop_shows_the_areas(ph):
    m, at, folder, conn, f = ph
    from app.stages import review_labels
    data = classes.read(folder)["data"]["classes"]
    before = {k: review_labels.picture(folder, conn, f, data, k) for k in ("all", "none")}
    acts(m, at, f)(what="add", box=[100, 0, 200, 50], class_id=None)
    assert review_labels.picture(folder, conn, f, data, "none") == before["none"]
    a, b = (np.asarray(Image.open(io.BytesIO(x)).convert("L")).astype(int)
            for x in (before["all"], review_labels.picture(folder, conn, f, data, "all")))
    k, there = a.shape[1] / 320, np.abs(a - b) > 25
    assert there[:round(50 * k), round(100 * k):round(200 * k)].mean() > .2
    assert not there[round(60 * k):].any() and not there[:, :round(90 * k)].any()


def test_what_is_left_out_teaches_nothing(ph):
    m, at, folder, conn, f = ph
    act, data = acts(m, at, f), classes.read(folder)["data"]["classes"]
    area = act(what="add", box=[100, 0, 200, 50], class_id=None).json()["out"][0]
    gone = act(what="add", box=[0, 0, 50, 50], class_id=None).json()["out"][1]
    act(what="remove", id=gone["id"])
    act(what="add", box=TINY, class_id=1)                                                     # no outline yet
    assert area["box"] == [100, 0, 200, 50]
    want = {}
    for x in files(folder):
        fin = state.final(folder, conn, x, data)
        state.set_class(conn, folder, x, fin["untagged"], 1, data)
        want[x] = [o["mask_id"] for o in fin["objects"]]
    res = writers.run(folder, conn, use_filter=False, only=want)
    assert res["ok"]
    images = {i["file_name"]: i for i in json.loads((Path(res["folder"]) / "detector_coco.json").read_text())["images"]}
    assert images[f]["ignore_boxes"] == [[100, 0, 100, 50], [244, 94, 18, 112]]
    assert "ignore_boxes" not in images[files(folder)[1]]


def test_wrong_requests_change_nothing(ph, cu):   # noqa: F811
    m, at, folder, conn, f = ph
    act = acts(m, at, f)
    for bad in ({"what": "add", "box": [1, 2, 3], "class_id": 1}, {"what": "add", "box": WATER, "class_id": 999},
                {"what": "add", "box": [10, 10, 12, 60], "class_id": 1}, {"what": "?"},
                {"what": "add", "box": WATER, "class_id": True}, {"what": "add", "box": WATER, "class_id": 1.0}, {"what": "add", "file": "../x.jpg"}):
        r = act(**bad)
        assert r.status_code == 400 and r.json()["error"], bad
    assert not (folder / "phone" / "missing.json").exists() and not (folder / "leave_out.json").exists()
    r = cu[0].get("/p/p/annotate/missing", follow_redirects=False)                             # the laptop has its own page
    assert r.headers["location"] == "/p/p/labels"
    assert cu[0].get("/p/p/annotate/missing/new", follow_redirects=False).headers["location"] == "/p/p/labels"
    assert not mobile.allowed("p/p/annotate/missing/other")


def _have_playwright() -> bool:
    node = shutil.which("node")
    return bool(node) and subprocess.run([node, "-e", "require('playwright')"], capture_output=True).returncode == 0


@pytest.mark.skipif(not _have_playwright(), reason="needs node + Playwright")
def test_fingers_draw_and_zoom(ph, cu):   # noqa: F811
    import uvicorn
    _, at, folder, conn, f = ph
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    srv = uvicorn.Server(uvicorn.Config(phone_server.make_app(folder.parents[1], lambda: None, lambda: cu[0].app),
                                        host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=srv.run, daemon=True).start()
    try:
        for _ in range(50):
            if srv.started:
                break
            time.sleep(0.1)
        out = subprocess.run(["node", str(JS), f"http://127.0.0.1:{port}{at}/missing"], capture_output=True, text=True, timeout=120)
    finally:
        srv.should_exit = True
    assert out.stdout.startswith("{"), out.stderr
    r = json.loads(out.stdout)
    assert r["errors"] == []
    assert r["zoomed"] < r["whole"] / 1.5 and r["after_pinch"] == 0                            # two fingers draw nothing
    assert all(abs(a - b) <= 2 for a, b in zip(r["box"], TINY)), r["box"]                       # drawn while zoomed in
    assert r["quick"] == 3 and r["undone"] == 2 and r["selected"] == "Remove" and r["removed"] == 1
    assert r["next"] == "2 / 2" and r["sent"] and r["fits"] and r["covered"] == [], r
