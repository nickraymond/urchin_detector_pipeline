"""D125d (lead 8, from the SO end-to-end test): OWL frames skip Extract's blur / duplicate drop; large boxes are not
SAM prompts; the project page's OWL row, the job name and Review boxes' class names."""

import json
import sqlite3

from app.screen import box_review, videos
from tests.test_screen import code_of, project, status, wait_for


def test_make_frames_keeps_every_owl_still_even_with_a_blur_filter(tmp_path, monkeypatch):
    client, lib, folder = project(tmp_path, monkeypatch, hook="tests.fake_owl:FakeOwlBoxes", seconds=30)
    client.post("/p/p/owl/run")
    assert wait_for(lambda: status(client)["job"].get("state") == "done", 60), status(client)
    client.post("/p/p/extract/filter", data={"blur": "50", "dup": "10"})      # after OWL (the screen uses dup)
    n = int(client.get("/p/p/owl").text.split("Make frames · ")[1].split(" ")[0])
    assert n >= 4                                                                  # enough for a 50 % blur drop
    client.post("/p/p/owl/frames")

    def kept():
        conn = sqlite3.connect(folder / "state.sqlite")
        rows = dict(conn.execute("SELECT status, COUNT(*) FROM frames GROUP BY status").fetchall())
        conn.close()
        return rows
    assert wait_for(lambda: sum(kept().values()) == n, 60), kept()
    assert not any("dropped" in k for k in kept()), kept()
    # the project page's OWL row and the job's name
    page = client.get("/p/p").text
    assert "stills ·" in page and "with boxes" in page
    assert "OWL screen" in client.get("/jobs").text
    # Review boxes: the class filter shows class names
    rb = client.get("/p/p/owl/boxes").text
    assert ">urchin<" in rb or ">purple urchin<" in rb


def test_a_large_box_is_not_a_sam_prompt_and_is_counted(tmp_path):
    code = "abc123"
    d = tmp_path / "screen" / code
    d.mkdir(parents=True)
    d.joinpath("stills.jsonl").write_text(json.dumps({"w": 0, "t": 2.5, "status": "screened", "scores": {}, "boxes": [
        ["urchin", 0.6, [0.1, 0.1, 0.2, 0.2]],          # 1 %
        ["young kelp", 0.7, [0.0, 0.0, 0.5, 0.5]]]}) + "\n")   # 25 %: SAM would fill the box
    assert videos.boxes_for_frame(tmp_path, f"x_{code}_2500.jpg") == [["urchin", 0.6, [0.1, 0.1, 0.2, 0.2]]]
    rows = box_review.stills(tmp_path, [{"path": str(tmp_path / "a.MP4"), "path_code": code}], ["urchin", "young kelp"])
    assert rows[0]["n"] == 2 and rows[0]["big"] == 1
