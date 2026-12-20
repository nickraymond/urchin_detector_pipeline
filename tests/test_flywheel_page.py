"""D194: the Flywheel page and its rail link (only for a project with a flywheel ledger)."""

import json
import sqlite3

from app import project
from app.flywheel import ledger
from tests.test_app_skeleton import client_for, write_config


def _round(data):
    r = project.create(data, "ships_r1")
    (r / "flywheel").mkdir()
    (r / "flywheel" / "r1.json").write_text(json.dumps({"seconds": 27.0, "stills": {
        "a.jpg": {"sam": [1, 2], "matched": [{"sam_mask": 1}], "model_added": [{"mask_id": 3}], "tiles": 48},
        "b.jpg": {"sam": [1], "matched": [], "model_added": [], "tiles": 48}}}))
    conn = sqlite3.connect(r / "state.sqlite")
    conn.execute("CREATE TABLE IF NOT EXISTS mask_review (frame TEXT NOT NULL, mask_id INTEGER NOT NULL, class_id "
                 "INTEGER, deleted INTEGER NOT NULL DEFAULT 0, reviewed INTEGER NOT NULL DEFAULT 0, at TEXT NOT NULL "
                 "DEFAULT '', PRIMARY KEY (frame, mask_id))")
    conn.executemany("INSERT OR REPLACE INTO mask_review (frame, mask_id, deleted, reviewed) VALUES (?, ?, ?, 1)",
                     [("a.jpg", 1, 0), ("a.jpg", 2, 1), ("a.jpg", 3, 0), ("b.jpg", 1, 0)])
    conn.commit()
    conn.close()


def test_page_with_a_scored_round(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    train = project.create(data, "ships")
    _round(data)
    ledger.add(train, {"round": "r1", "project": "ships_r1", "model": "m1-yoloxproto-nano-conv-256-c1",
                       "masks": 220, "days": 2, "date": "2026-12-18"})
    c = client_for(write_config(tmp_path, data))
    assert c.get("/jobs").status_code == 200          # the app makes its job store
    js = sqlite3.connect(data / "jobs" / "jobs.sqlite")  # the round's OWL (60 s) and SAM (300 s) jobs, done
    for kind, a, b in (("owl_stills", "10:00:00", "10:01:00"), ("sam", "10:01:00", "10:06:00")):
        js.execute("INSERT INTO jobs (kind, project, params, state, created, started, ended) VALUES "
                   "(?, ?, '{}', 'done', ?, ?, ?)", (kind, str(data / "projects" / "ships_r1"),
                                                     "2026-12-18T" + a, "2026-12-18T" + a, "2026-12-18T" + b))
    js.commit()
    js.close()
    page = c.get("/p/ships/flywheel")
    assert page.status_code == 200
    t = page.text
    assert "<h1>Training rounds</h1>" in t and "Training rounds</a>" in t and 'href="/p/ships/flywheel" class="on"' in t
    assert "m1-yoloxproto-nano-conv-256-c1" in t and "220" in t
    data_json = json.loads(t.split('<script id="fw-data" type="application/json">')[1].split("</script>")[0])
    r = data_json["rounds"][0]
    # kept: a1 (both), a3 (model), b1 (SAM); deleted: a2 (SAM)
    assert r["scored"] and r["ships"] == 3
    assert round(r["owl"]["precision"]["value"], 4) == round(2 / 3, 4)
    assert r["model_s"]["precision"]["value"] == 1.0
    assert any(s["d"] == "N6" for s in data_json["speed"])
    owl = [s for s in data_json["speed"] if s["m"] == "OWL+SAM"]
    assert owl and owl[0]["ms"] == 360 / 2 * 1000      # 360 s over the round's 2 stills (QE on PR 333)


def test_no_ledger_no_rail_link(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    project.create(data, "reef")
    c = client_for(write_config(tmp_path, data))
    assert "/flywheel" not in c.get("/p/reef/annotate/media").text
