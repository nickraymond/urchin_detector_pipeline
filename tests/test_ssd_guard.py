"""app.web.ssd_guard: the SSD unplugged shows one plain screen; an unhandled error is logged and offers Restart."""

from pathlib import Path

from fastapi.testclient import TestClient

from app.web import server, ssd_guard

BASE = "http://127.0.0.1:8000"


def _client(tmp_path, data_dir: str):
    cfg = tmp_path / "config.toml"
    cfg.write_text(f'data_dir = "{data_dir}"\n')
    app = server.create_app(cfg)
    return app, TestClient(app, base_url=BASE, raise_server_exceptions=False)


def test_unplugged_ssd_shows_one_screen_on_every_page(tmp_path):
    _, c = _client(tmp_path, "/Volumes/No_Such_SSD_x7/NereusData")
    for path in ("/", "/jobs", "/p/ships/annotate/media"):
        r = c.get(path, follow_redirects=False)
        assert r.status_code == 503, path
        assert "SSD not connected" in r.text and "No_Such_SSD_x7" in r.text
        assert 'http-equiv="refresh"' in r.text
    r = c.post("/projects", data={"name": "x"}, headers={"Origin": BASE})
    assert r.status_code == 503 and "plug in No_Such_SSD_x7" in r.text
    assert c.get("/static/style.css").status_code == 200


def test_missing_folder_off_the_ssd_stays_a_setup_problem(tmp_path):
    _, c = _client(tmp_path, str(tmp_path / "nowhere"))
    r = c.get("/")
    assert "SSD not connected" not in r.text and "Data folder not found" in r.text


def test_settings_file_on_an_unplugged_ssd(tmp_path):
    gone = ssd_guard.missing_ssd(Path("/Volumes/No_Such_SSD_x7/config.toml"))
    assert gone == {"volume": "No_Such_SSD_x7", "path": "/Volumes/No_Such_SSD_x7/config.toml"}


def test_unhandled_error_is_logged_and_offers_restart(tmp_path, monkeypatch):
    log = tmp_path / "logs" / "app_errors.log"
    monkeypatch.setattr(ssd_guard, "ERROR_LOG", log)
    data = tmp_path / "data"
    data.mkdir()
    app, c = _client(tmp_path, str(data))

    def boom():
        raise OSError(5, "Input/output error")
    app.add_api_route("/boom", boom)
    r = c.get("/boom")
    assert r.status_code == 500
    assert "This page failed" in r.text and "Input/output error" in r.text and "Restart app" in r.text
    assert "OSError" in log.read_text() and "/boom" in log.read_text()

    started = []
    monkeypatch.setattr(ssd_guard, "restart_soon", lambda: started.append(1))
    r = c.post("/app/restart", headers={"Origin": BASE})
    assert r.status_code == 200 and started == [1]


def test_error_page_shows_when_the_log_cannot_be_written(tmp_path, monkeypatch):
    link = tmp_path / "logs"
    link.symlink_to("/Volumes/No_Such_SSD_x7/logs")          # a log folder that went with the SSD (QE on PR 333)
    monkeypatch.setattr(ssd_guard, "ERROR_LOG", link / "app_errors.log")
    data = tmp_path / "data"
    data.mkdir()
    app, c = _client(tmp_path, str(data))

    def boom():
        raise RuntimeError("stale handle")
    app.add_api_route("/boom", boom)
    r = c.get("/boom")
    assert r.status_code == 500 and "This page failed" in r.text and "not written" in r.text


def test_data_folder_linked_into_an_unplugged_ssd(tmp_path):
    link = tmp_path / "NereusData"
    link.symlink_to("/Volumes/No_Such_SSD_x7/image/NereusData")
    _, c = _client(tmp_path, str(link / "data3"))
    r = c.get("/")
    assert r.status_code == 503 and "No_Such_SSD_x7" in r.text
