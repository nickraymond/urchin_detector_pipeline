"""OWL_FLOW_SPEC step 3 (D125): the OWL screen page: file-name details, include / exclude, Run with boxes."""

import json

from app.screen import videos
from tests.test_screen import code_of, project, status, wait_for


def test_site_date_time_diver_from_the_file_name_else_blank():
    m = videos.meta("/x/Example-Reef-North-25-10-16-1130-DiverA-c1.MP4")
    assert m == {"site": "Example Reef North", "date": "25-10-16", "time": "11:30", "diver": "DiverA"}
    assert videos.meta("/x/Test-Cove-25-10-18-0910-DiverB.mov")["diver"] == "DiverB"
    assert videos.meta("/x/GX010234.MP4") == {"site": "", "date": "", "time": "", "diver": ""}
    # Nick, 2026-12-08: the names on his drive that were shown unparsed
    assert videos.meta("/x/FullersResto-2022-10-15-xxx-JanFreiwald-leadline.MP4") == {
        "site": "FullersResto", "date": "22-10-15", "time": "", "diver": "JanFreiwald"}
    assert videos.meta("/x/South Wreck-21-7-30-0946-DanAbbott-f4.MP4") == {
        "site": "South Wreck", "date": "21-07-30", "time": "09:46", "diver": "DanAbbott"}
    assert videos.meta("/x/South Wreck-24-07-14-1320-TrueBarnes-f3.mp4")["diver"] == "TrueBarnes"
    assert videos.estimate_min([{"duration_s": 600}, {"duration_s": 300}]) == 3   # 0.2 x footage


def test_owl_page_include_exclude_and_run_with_boxes(tmp_path, monkeypatch):
    client, lib, folder = project(tmp_path, monkeypatch, hook="tests.fake_owl:FakeOwlBoxes")
    page = client.get("/p/p/owl").text
    assert "<h1>Media Ingest</h1>" in page and 'id="owl-videos"' in page and ">Run OWL</button>" in page and "1 video · ~" in page
    assert 'id="owl-classes"' not in page                     # D125o: classes live on the Classes page
    code = page.split('data-code="')[1].split('"')[0]
    # untick it: greyed, Run off, nothing to run
    r = client.post("/p/p/owl/include", data={"sort": "site"}, follow_redirects=False)
    assert r.status_code == 303
    assert json.loads((folder / "owl_excluded.json").read_text()) == {"codes": [code]}
    page = client.get("/p/p/owl").text
    assert 'class="off"' in page and "no videos included" in page
    r = client.post("/p/p/owl/run", follow_redirects=False)
    assert "error=" in r.headers["location"]                  # no video to screen
    # tick it again and run: boxes are stored, the page counts them
    client.post("/p/p/owl/include", data={"on": code})
    client.post("/p/p/owl/run")
    assert wait_for(lambda: status(client)["job"].get("state") == "done", 60), status(client)
    recs = [json.loads(l) for l in (folder / "screen" / code_of(folder) / "stills.jsonl").read_text().splitlines()]
    assert any(r.get("boxes") is not None for r in recs if r["status"] == "screened")
    head = client.get("/p/p/owl").text.split('id="owl-videos"')[1].split("</thead>")[0]   # Nick, 2026-12-08: one plain table
    assert [h.split(">")[-1] for h in head.split("</th>")[:-1]] == ["Use", "", "Site", "Date", "Time", "Diver", "Length", "Size"]
    assert client.get("/p/p", follow_redirects=False).headers["location"] == "/p/p/classes"   # Nick 2:37 PM: always Classes
    # Nick 2:52 PM, "the review button is not working": the page reloads when OWL ends, so Review is on after a run
    page = client.get("/p/p/owl").text
    assert 'data-reload-on="done error cancelled"' in page.split('/live/screen')[1].split(">")[0]
    review = page.split('id="owl-review"')[1].split("</a>")[0]
    assert 'href="/p/p/owl/boxes"' in review and " off" not in review


def test_make_frames_extracts_the_stills_with_boxes(tmp_path, monkeypatch):
    """D125: stills with a box >= 0.30 for the classes become kept frames through the Extract job."""
    import sqlite3
    client, lib, folder = project(tmp_path, monkeypatch, hook="tests.fake_owl:FakeOwlBoxes")
    r = client.post("/p/p/owl/frames", follow_redirects=False)
    assert "run+OWL+first" in r.headers["location"]            # nothing screened yet
    client.post("/p/p/owl/run")
    assert wait_for(lambda: status(client)["job"].get("state") == "done", 60), status(client)
    code = code_of(folder)
    want = videos.frame_samples(folder, [{"path": str(lib / "a.MP4"), "path_code": code}],
                                ["urchin"])
    stills = [json.loads(l) for l in (folder / "screen" / code / "stills.jsonl").read_text().splitlines()]
    expect = [s["t"] for s in stills if s["status"] == "screened" and any(b[1] >= 0.30 for b in s["boxes"])]
    assert [w["t"] for w in want] == expect
    page = client.get("/p/p/owl").text
    assert f"of {len(expect)} frames</span>" in page                          # the Review line (Nick 2026-12-03: "N of M frames")
    assert expect, "the fake's boxes (red level) should pass 0.30 on testsrc"
    client.post("/p/p/owl/frames")
    def done():
        conn = sqlite3.connect(folder / "state.sqlite")
        n = conn.execute("SELECT COUNT(*) FROM frames WHERE timestamp_ms IS NOT NULL").fetchone()[0]
        conn.close()
        return n == len(expect)
    assert wait_for(done, 60)
    conn = sqlite3.connect(folder / "state.sqlite")
    ms = sorted(r[0] for r in conn.execute("SELECT timestamp_ms FROM frames"))
    assert ms == sorted(round(t * 1000) for t in expect)



def test_make_frames_is_refused_on_a_project_that_already_has_frames(tmp_path, monkeypatch):
    """Lead call on QE 14's PR 231 FAIL: Extract's plan would move this project's frames (and their reviews) to
    dropped/unplanned/; Make frames only runs in a project with no frames, labels or Extract job, and never
    touches an existing job."""
    import sqlite3
    client, lib, folder = project(tmp_path, monkeypatch, hook="tests.fake_owl:FakeOwlBoxes")
    client.post("/p/p/owl/run")
    assert wait_for(lambda: status(client)["job"].get("state") == "done", 60), status(client)
    conn = sqlite3.connect(folder / "state.sqlite")
    n = conn.execute("SELECT COUNT(*) FROM frames").fetchone()[0]           # Run OWL made them (D125g)
    conn.close()
    assert n
    r = client.post("/p/p/owl/frames", follow_redirects=False)
    assert "new+project" in r.headers["location"]
    conn = sqlite3.connect(folder / "state.sqlite")
    assert conn.execute("SELECT COUNT(*) FROM frames").fetchone()[0] == n          # untouched
    conn.close()
    assert not client.get("/p/p/extract/status").json().get("job")                 # no Extract job queued


def test_videos_are_added_on_the_videos_owl_page(tmp_path):
    """D125n (Nick 2026-12-02): the folder picker is on Videos + OWL (open with no videos, else after Add videos),
    with only what adding needs (video, length, size); Add ticked comes back here with the folder still open."""
    from tests.test_screen import client_for, keyed_video, write_config
    lib = tmp_path / "lib"
    keyed_video(lib / "Example-Reef-25-10-16-1130-DiverA-c1.MP4", seconds=4)
    data = tmp_path / "data"
    data.mkdir()
    client = client_for(write_config(tmp_path, data, roots=[str(lib)]))
    client.post("/projects", data={"name": "p"})
    page = client.get("/p/p/owl").text
    assert 'id="add"' in page and 'id="pick-videos"' in page and "Example-Reef-25-10-16-1130-DiverA-c1.MP4" in page
    assert "<th>Codec</th>" not in page and "Still images" not in page and 'href="/p/p/ingest"' not in page
    r = client.post("/p/p/ingest/add", data={"folder": str(lib), "back": "owl",
                                             "paths": [str(lib / "Example-Reef-25-10-16-1130-DiverA-c1.MP4")]},
                    follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"].startswith("/p/p/owl?") and "add=1" in r.headers["location"]
    page = client.get(r.headers["location"]).text
    assert 'id="owl-videos"' in page and ">added<" not in page          # Nick, 2026-12-08: no repeated "added" rows
    assert "Every video in this folder is in the project already." in page
    page = client.get("/p/p/owl").text                       # videos in the project: the picker waits for Add videos
    assert 'id="pick-videos"' not in page and 'href="?add=1#add"' in page


def test_step_pages_put_filters_on_a_sub_line_under_the_main_action():
    """Nick 2026-12-03 (point 5): "the primary action of review or run is always on top, then filtering is a sub-line
    below that": Videos + OWL's Sort and Frames + SAM's Prompts sit in the band under Run, before any table."""
    from pathlib import Path
    t = Path(__file__).parents[1] / "app" / "web" / "templates"
    owl, sam = (t / "owl.html").read_text(), (t / "labeling.html").read_text()
    assert owl.index('id="owl-run"') < owl.index('id="owl-sort"') < owl.index('id="owl-videos"')
    assert 'class="rg-filters" id="owl-sort"' in owl and "stills left to check" not in owl
    assert sam.index(">Run SAM</button>") < sam.index('id="sources"') < sam.index('id="sam-classes"')
    assert 'class="rg-filters" id="sources"' in sam
