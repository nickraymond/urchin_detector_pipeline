"""Station setup on the Deploy page (Nick, 2026-12-08): find the Pi station and its boards, save it without editing
config.local.toml. No test connects to anything: ssh and tailscale are stand-ins."""

import json
import subprocess
import tomllib

import pytest

from app import config
from app.studio import setup

BENCH = '''data_dir = "{d}"
video_roots = []

[bench]
field_units = ["bmcam001", "nereus000"]
n6_dfu_serial = "0011AABB"
# the Pi 5 over LAN
[bench.units.bench-pi5]
ssh_host = "pi@nereus001.local"
cameras = ["n6"]
[bench.units.bench-pi5.n6_base]
path = "/x/alt3.bin"
sha256 = "{sha}"
firmware = "v5.0.1"
[bench.units.bench-pi]
ssh_host = "pi@nereus002"
cameras = ["n6", "ae3"]

[evaluate]
bench_data_dirs = []
'''


def cfg_at(tmp_path, text):
    p = tmp_path / "config.local.toml"
    p.write_text(text.format(d=tmp_path, sha="a" * 64))
    return config.load(p)


class Run:
    """ssh -G, ssh and tailscale stand-ins; records every command."""
    def __init__(self, looks, peers=()):
        self.looks, self.peers, self.calls = looks, peers, []

    def __call__(self, argv, **kw):
        self.calls.append(argv)
        if argv[0].endswith(("Tailscale", "tailscale")):
            peer = {str(i): {"HostName": h, "Online": True, "OS": "linux"} for i, h in enumerate(self.peers)}
            return subprocess.CompletedProcess(argv, 0, json.dumps({"Peer": peer}), "")
        if argv[:2] == ["ssh", "-G"]:
            return subprocess.CompletedProcess(argv, 0, f"hostname {argv[2].split('@')[-1]}\n", "")
        host = argv[-2]
        if host not in self.looks:
            return subprocess.CompletedProcess(argv, 255, "", "no route")
        return subprocess.CompletedProcess(argv, 0, self.looks[host], "")


def test_a_look_counts_boards_not_interfaces():
    text = ("Raspberry Pi 5 Model B Rev 1.0\nusb-OpenMV_Pyboard_Virtual_Comm_Port_in_FS_Mode_X1-if00\n"
            "usb-OpenMV_OpenMV_Camera_Y2-if00\nusb-OpenMV_OpenMV_Camera_Y2-if02\n")
    assert setup.parse_look(text) == {"board": "Raspberry Pi 5", "n6": 1, "ae3": 1}


def test_find_looks_at_the_listed_units_and_the_typed_host_only(tmp_path):
    """QE on b466215: never a tailnet sweep (SPEC constraint 9, D128); never a field unit."""
    cfg = cfg_at(tmp_path, BENCH)
    run = Run({"pi@nereus001.local": "Raspberry Pi 5 Model B Rev 1.0\nusb-x_Pyboard_1-if00\nusb-x_OpenMV_Camera_2-if00\n"},
              peers=["labpi", "otherpi"])
    rows = setup.find(cfg, "pi@labpi.local", run)
    assert rows[0] == {"host": "pi@nereus001.local", "board": "Raspberry Pi 5", "n6": 1, "ae3": 1, "error": ""}
    looked = {c[-2] for c in run.calls if c[0] == "ssh" and c[1] != "-G"}
    assert looked == {"pi@nereus001.local", "pi@nereus002", "pi@labpi.local"}
    assert not any("ailscale" in c[0] for c in run.calls)               # the tailnet is never asked
    assert {r["host"] for r in setup.find(cfg, "pi@nereus001", run)} == {"pi@nereus001.local", "pi@nereus002"}
    assert all(c[c.index("--") + 1].startswith("pi@") for c in run.calls if c[0] == "ssh" and c[1] != "-G")
    for bad, msg in (("pi@bmcam001.local", "field unit"), ("pi@x; rm -rf /", "pi@<name>.local"),
                     ("-oProxyCommand=x", "pi@<name>.local"), ("pi@-x", "pi@<name>.local")):   # QE on 1b1dcab
        with pytest.raises(setup.SetupError, match=msg):
            setup.find(cfg, bad, run)


def test_find_and_save_refuse_without_a_field_list(tmp_path):
    cfg = cfg_at(tmp_path, 'data_dir = "{d}"\nvideo_roots = []\n')
    with pytest.raises(setup.SetupError, match="field-unit list"):
        setup.find(cfg, Run({}))
    with pytest.raises(setup.SetupError, match="field-unit list"):
        setup.save(cfg, "pi@labpi", ["n6"])


def test_save_puts_the_station_first_and_keeps_a_copy(tmp_path):
    cfg = cfg_at(tmp_path, BENCH)
    before = cfg.path.read_text()
    assert setup.save(cfg, "pi@nereus002", ["n6"]) == "bench-pi"        # an existing unit: cameras set, moved first
    raw = tomllib.loads(cfg.path.read_text())
    assert list(raw["bench"]["units"]) == ["bench-pi", "bench-pi5"] and raw["bench"]["units"]["bench-pi"]["cameras"] == ["n6"]
    assert raw["bench"]["units"]["bench-pi5"]["n6_base"]["firmware"] == "v5.0.1"   # sub-table kept with its unit
    assert raw["evaluate"] == {"bench_data_dirs": []} and "# the Pi 5 over LAN" in cfg.path.read_text()
    assert (tmp_path / "config.local.toml.bak").read_text() == before
    cfg = config.load(cfg.path)
    assert setup.save(cfg, "pi@labpi", ["n6", "ae3"]) == "labpi"          # a new unit
    assert list(config.load(cfg.path).bench.units) == ["labpi", "bench-pi", "bench-pi5"]
    with pytest.raises(setup.SetupError, match="field unit"):
        setup.save(cfg, "pi@bmcam001", ["n6"])
    with pytest.raises(setup.SetupError, match="No OpenMV board"):
        setup.save(cfg, "pi@labpi", [])


def test_the_deploy_page_finds_and_uses_a_station(tmp_path, monkeypatch):
    from tests.test_preview import make_project
    monkeypatch.setenv("URCHIN_FAKE_STATIONS", "1")
    from tests.test_studio_deploy import trained_model
    client, folder = make_project(tmp_path, 1)
    mdir = trained_model(folder)
    html = client.get(f"/p/p/studio/deploy?device=n6&step=4&pick={mdir.name}").text      # D149: the station is set up in step 4
    assert "No N6 is set up for installing." in html and 'id="install-go"' not in html      # D239: and the way to a package
    assert 'href="/p/p/studio/deploy?device=bm">Camera package →</a>' in html
    ae3 = client.get(f"/p/p/studio/deploy?device=ae3&step=4&pick={mdir.name}").text
    assert "No station has the OpenMV AE3" in ae3 and "Camera package" not in ae3
    html = client.get(f"/p/p/studio/deploy?device=n6&step=4&pick={mdir.name}&find=1&host=pi@station-demo.local").text
    assert "pi@station-demo" in html and ">Use</button>" in html
    r = client.post("/p/p/studio/station/use", data={"device": "n6", "host": "pi@station-demo", "cameras": ["n6", "ae3"]},
                    follow_redirects=False)
    assert "error" not in r.headers["location"], r.headers["location"]
    html = client.get(f"/p/p/studio/deploy?device=n6&step=4&pick={mdir.name}").text
    assert "Station station-demo" in html
