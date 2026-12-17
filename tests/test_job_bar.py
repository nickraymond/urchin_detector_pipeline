"""UI_BRIEF §1 (SO): one job bar in the header of every page, live from /live/jobbar."""

from tests.test_app_skeleton import client_for, write_config


def start(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    client = client_for(write_config(tmp_path, data))
    client.post("/projects", data={"name": "p"})
    return client


def test_every_page_has_the_bar_and_it_is_empty_with_no_job(tmp_path):
    client = start(tmp_path)
    for url in ("/", "/jobs", "/p/p", "/p/p/labeling"):
        page = client.get(url).text
        assert 'id="job-bar" data-live="/live/jobbar"' in page, url
        assert page.count("live.js") >= 1
    assert client.get("/live/jobbar").text.strip() == ""


def test_the_bar_shows_the_running_job_and_the_queue(tmp_path):
    from tests.test_live import jc_of
    client = start(tmp_path)
    jc = jc_of(client, tmp_path)
    proj = str(tmp_path / "data" / "projects" / "p")
    a = jc.store.add("sam", {}, project=proj, state="running", done=40, total=100, eta_s=300)
    b = jc.store.add("export", {}, project=proj, state="paused")       # paused jobs are not "queued"
    bar = client.get("/live/jobbar").text
    assert "SAM labeling" in bar and "40 / 100" in bar and "~5 min" in bar and "queued" not in bar
    assert 'href="/jobs"' in bar
    assert "40 / 100" in client.get("/p/p/overview").text                         # on a page, at load
    jc.store.update(a, state="done")
    jc.store.update(b, state="queued")   # the first in line shows when nothing runs
    c = jc.store.add("sam", {}, project=proj, state="queued")
    bar = client.get("/live/jobbar").text
    assert "Create dataset" in bar   # the export kind, named for its one button (D145 hh)
    assert "+1 queued" in bar


def test_a_paused_job_stays_with_resume_and_a_new_job_says_its_place(tmp_path):
    """Flow mock v5: a paused job stays in the bar with Resume; the job just queued behind a running one says its place."""
    from tests.test_live import jc_of
    client = start(tmp_path)
    jc = jc_of(client, tmp_path)
    proj = str(tmp_path / "data" / "projects" / "p")
    a = jc.store.add("sam", {}, project=proj, state="paused", done=8, total=63)
    bar = client.get("/live/jobbar").text
    assert "SAM labeling" in bar and "8 / 63" in bar and "paused" in bar and f'action="/jobs/{a}/resume"' in bar
    jc.store.update(a, state="done")
    jc.store.add("sam", {}, project=proj, state="running", done=40, total=100, eta_s=300)
    jc.store.add("export", {}, project=proj, state="queued")
    bar = client.get("/live/jobbar").text
    assert "queued · 1st in line" in bar and "Resume" not in bar
