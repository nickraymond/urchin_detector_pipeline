"""OWL_FLOW_SPEC step 3 (D125): the OWL screen page: file-name details, include / exclude, Run with boxes."""

import json

from app.screen import videos
from tests.test_screen import code_of, project, status, wait_for


def test_site_date_time_diver_from_the_file_name_else_blank():
    m = videos.meta("/x/Example-Reef-North-25-10-16-1130-DiverA-c1.MP4")
    assert m == {"site": "Example Reef North", "date": "25-10-16", "time": "11:30", "diver": "DiverA"}
    assert videos.meta("/x/Test-Cove-25-10-18-0910-DiverB.mov")["diver"] == "DiverB"
    assert videos.meta("/x/GX010234.MP4") == {"site": "", "date": "", "time": "", "diver": ""}
    assert videos.estimate_min([{"duration_s": 600}, {"duration_s": 300}]) == 3   # 0.2 x footage


def test_owl_page_include_exclude_and_run_with_boxes(tmp_path, monkeypatch):
    client, lib, folder = project(tmp_path, monkeypatch, hook="tests.fake_owl:FakeOwlBoxes")
    page = client.get("/p/p/owl").text
    assert "<h1>OWL screen</h1>" in page and 'id="owl-videos"' in page and "Run OWL · 1 video<" in page
    assert "urchin" in page                                   # the project's classes (starting list)
    code = page.split('data-code="')[1].split('"')[0]
    # untick it: greyed, Run off, nothing to run
    r = client.post("/p/p/owl/include", data={"sort": "site"}, follow_redirects=False)
    assert r.status_code == 303
    assert json.loads((folder / "owl_excluded.json").read_text()) == {"codes": [code]}
    page = client.get("/p/p/owl").text
    assert 'class="off"' in page and "Run OWL · 0 videos" in page
    r = client.post("/p/p/owl/run", follow_redirects=False)
    assert "error=" in r.headers["location"]                  # no video to screen
    # tick it again and run: boxes are stored, the page counts them
    client.post("/p/p/owl/include", data={"on": code})
    client.post("/p/p/owl/run")
    assert wait_for(lambda: status(client)["job"].get("state") == "done", 60), status(client)
    recs = [json.loads(l) for l in (folder / "screen" / code_of(folder) / "stills.jsonl").read_text().splitlines()]
    assert any(r.get("boxes") is not None for r in recs if r["status"] == "screened")
    row = client.get("/p/p/owl").text.split(f'data-code="{code}"')[1].split("</tr>")[0]
    assert "—" not in row.split("<td>")[6]                    # Stills counted
    assert 'href="/p/p/owl">OWL screen</a>' in client.get("/p/p").text
