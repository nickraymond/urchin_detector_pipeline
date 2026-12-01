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
    assert "40 / 100" in client.get("/p/p").text                         # on a page, at load
    jc.store.update(a, state="done")
    jc.store.update(b, state="queued")   # the first in line shows when nothing runs
    c = jc.store.add("sam", {}, project=proj, state="queued")
    bar = client.get("/live/jobbar").text
    assert "Export" in bar or "export" in bar.lower()
    assert "+1 queued" in bar
