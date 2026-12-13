"""D153: the auto-sort after SAM. Synthetic masks only: no SAM, no model (Gemma is a stand-in function)."""

import json

import numpy as np
import pytest

from app import db
from app.review import state
from app.sam import autosort, classes, results

YAML = """settings:
  model: sam3
  confidence: 0.4
  tile_px: 1008
  tile_overlap: 0.2
  tile_above_px: 2000
  min_mask_area_px: 500
  owl_gate: {default: 0.1, fish: 0.6}
  owl_boxes_only: [fish]
classes:
  - {id: 1, name: urchin, kind: object, prompts: [urchin]}
  - {id: 3, name: sea star, kind: object, prompts: [sea star]}
  - {id: 5, name: anemone, kind: object, prompts: [anemone]}
  - {id: 6, name: fish, kind: object, prompts: [fish]}
"""
PARSED = classes.parse(YAML)
CLASSES, SETTINGS = PARSED["classes"], PARSED["settings"]
UNITS = {u["key"]: u for u in classes.run_units(CLASSES)}
W, H = 1000, 500
F = "f.jpg"


def det(box, source=None, score=0.9):
    x0, y0, x1, y1 = box
    return {"prompt": "p", "score": score, "box": list(box), "mask": np.ones((y1 - y0, x1 - x0), bool),
            **({"source": source} if source else {})}


@pytest.fixture
def proj(tmp_path):
    (tmp_path / classes.FILE_NAME).write_text(YAML)
    conn = db.connect(tmp_path / "state.sqlite", create=True)
    done = {
        "urchin": [det((10, 10, 60, 60), "both"), det((100, 10, 150, 60), "text"), det((200, 10, 250, 60), "box")],
        "sea star": [det((300, 10, 350, 60), "both"), det((400, 10, 450, 60), "box")],
        "anemone": [det((12, 12, 60, 60), "text"),      # the first urchin again
                    det((500, 10, 550, 60), "box"), det((600, 10, 650, 60), "text")],
        "fish": [det((700, 10, 750, 60), "box"), det((800, 10, 850, 60), "both"), det((900, 10, 950, 60), "text")],
    }
    results.write_frame(tmp_path, F, W, H, SETTINGS,
                        {k: {"unit": UNITS[k], "seconds": 0.1, "dets": v} for k, v in done.items()})
    yield tmp_path, conn
    conn.close()


def box(prompt, score, px):
    return [prompt, score, [px[0] / W, px[1] / H, px[2] / W, px[3] / H]]


OWL = [box("fish", 0.7, (700, 10, 750, 60)), box("fish", 0.4, (800, 10, 850, 60))]


def acts(got):
    return {i: v["action"] for i, v in got.items()}


def test_the_rules_without_and_with_gemma(proj):
    folder, _ = proj
    raw = results.read(folder, F)
    got = autosort.sort_frame(raw, SETTINGS, OWL, {})
    assert acts(got) == {1: "pending", 2: "pending", 3: "review",      # urchin: both and text wait for Gemma
                         4: "accept", 5: "review",                     # sea star: OWL and SAM agree = accept
                         6: "reject", 7: "reject", 8: "review",        # anemone: the urchin again; box; text
                         9: "review", 10: "reject", 11: "reject"}      # fish: OWL 0.7; OWL 0.4; text only
    assert got[6]["why"] == "duplicate of urchin mask 1" and "0.4" in got[10]["why"]
    got = autosort.sort_frame(raw, SETTINGS, OWL, {1: "yes", 2: "unsure"})
    assert (got[1]["action"], got[2]["action"]) == ("accept", "review") and got[2]["verdict"] == "unsure"
    assert sum(autosort.needs_judge(v["unit"], v["source"]) for v in got.values()) == 2


def test_a_class_without_a_rule_goes_to_review(proj):
    folder, _ = proj
    raw = results.read(folder, F)
    raw["units"]["crab"] = {"kind": "object", "masks": [{"mask_id": 99, "box": [0, 300, 50, 350], "source": "both"}]}
    raw["units"]["kelp"] = {"kind": "area", "masks": [{"mask_id": 98, "box": [0, 0, 9, 9]}]}
    got = autosort.sort_frame(raw, {}, None, {})
    assert got[99]["action"] == "review" and 98 not in got               # areas are not sorted
    assert got[9]["action"] == "review" and got[11]["action"] == "reject"   # no gate in classes.yaml: the table only


def test_run_asks_gemma_once_and_apply_is_one_undo(proj):
    folder, conn = proj
    asked = []

    def judge(img, m, name):
        asked.append((m["mask_id"], name))
        if m["mask_id"] == 2:
            raise OSError("server away")
        return "yes"
    (folder / "frames").mkdir()
    from PIL import Image
    Image.new("RGB", (W, H)).save(folder / "frames" / F)
    got = autosort.run_frame(folder, F, SETTINGS, None)                   # --no-judge
    assert got[1]["action"] == "pending" and autosort.read(folder, F)["masks"]["1"]["action"] == "pending"
    logs = []
    got = autosort.run_frame(folder, F, SETTINGS, judge, logs.append)
    assert asked == [(1, "urchin"), (2, "urchin")] and len(logs) == 1    # mask 2: no answer, stays pending
    assert (got[1]["action"], got[2]["action"]) == ("accept", "pending")
    autosort.run_frame(folder, F, SETTINGS, lambda *a: "no")              # only the missing one is asked again
    saved = autosort.read(folder, F)["masks"]
    assert saved["1"]["verdict"] == "yes" and saved["2"] == {"unit": "urchin", "source": "text", "action": "review",
                                                             "verdict": "no", "why": "urchin, text, Gemma no"}
    state.delete(conn, folder, F, [4])                                     # a person's action stays
    got = {int(k): v for k, v in saved.items()}
    assert autosort.apply(conn, folder, F, got) == (3, 1)                  # 6, 7, 11 deleted; 1 accepted (not from
    # an OWL still, so fish masks follow the table alone: box and both to review)
    rows = state.mask_rows(conn, F)
    assert {i for i, r in rows.items() if r["deleted"]} == {4, 6, 7, 11} and rows[1]["reviewed"] == 1
    assert autosort.apply(conn, folder, F, got) == (0, 0)                  # again: nothing new
    assert state.undo(conn, F) == "auto-sort on f.jpg"
    assert set(state.mask_rows(conn, F)) == {4}
    assert autosort.summary(folder) == {"frames": 1, "masks": 11, "accept": 1, "reject": 3, "review": 7, "pending": 0}
    raw = json.loads(results.raw_path(folder, F).read_text())
    assert sum(len(u["masks"]) for u in raw["units"].values()) == 11       # sam_raw untouched


def test_the_model_must_be_on_this_laptop():
    autosort.check_local("http://127.0.0.1:8080/v1")
    for bad in ("https://api.example.com/v1", "http://127.0.0.1.evil.com/v1", "http://192.168.1.5:8080/v1"):
        with pytest.raises(ValueError):
            autosort.check_local(bad)
    assert autosort.parse_verdict('ok {"verdict": "Yes"}') == "yes" and autosort.parse_verdict("yes") is None


def test_the_cli_sorts_and_applies(proj, capsys):
    folder, conn = proj
    assert autosort.main([str(folder), "--no-judge", "--apply"]) == 0
    assert "done:" in capsys.readouterr().out
    assert json.loads((folder / "autosort" / "summary.json").read_text())["pending"] == 2
    assert sum(r["deleted"] for r in state.mask_rows(conn, F).values()) == 3   # 6, 7, 11
    assert autosort.main([str(folder), "--endpoint", "http://example.com/v1"]) == 2
