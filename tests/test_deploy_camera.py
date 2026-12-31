"""D238: Deploy for the BM camera: one run ticked on Optimize, handed over as one package (pictures approved 2026-12-30)."""

import hashlib
import io
import json
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from app.fit import convert, trained
from app.optimize import handoff
from app.studio import camera, deploy, station
from app.train import models
from tests.test_mobile_app import phone_client
from tests.test_optimize import URL
from tests.test_optimize_handoff import DEPLOY, ran, site  # noqa: F401

PACK = DEPLOY + "/package"


@pytest.fixture
def sized(ran, monkeypatch):  # noqa: F811
    """A Nano as measured, and one model made too big for the camera."""
    client, folder, v = ran
    big = {r["model"]: r["size"] != "Nano" for r in v["results"]["detector"]["rows"]}
    monkeypatch.setattr(deploy, "sizes", lambda f, ids, d: {m: {"bytes": 13_000_000 if big.get(m) else 1_203_736, "estimated": True} for m in ids})
    return client, folder, v


def tick(client, v, want):
    for k in v["ticks"]:
        client.post(URL + "/pick", json={"run": 1, "key": k, "on": k in want})
    for k in want:
        client.post(URL + "/pick", json={"run": 1, "key": k, "on": True})


def keys(v, size, use):
    got = v["results"]["detector"]
    return [f'detector/{use}/{size}/{got["rows"][i]["key"]}' for i in got[use] if got["rows"][i]["size"] == size]


def rounds(page):
    return {m[1]: ("checked" in m[0], "disabled" in m[0]) for m in re.finditer(r'<input type="radio"[^>]*value="([^"]+)"[^>]*>', page)}


def both(client, folder):
    m, tok = phone_client(client, folder.parents[2])
    return (lambda u: client.get(u)), (lambda u: m.get(f"/a/{tok}{u}"))


def test_the_camera_is_a_fourth_tile_and_the_boards_are_unchanged(sized):
    client, folder, _ = sized
    for get in both(client, folder):
        page = get(DEPLOY + "?step=1").text
        assert "BM camera N6" in page and "device=bm" in page and "12 MB" in page and "Dashboard" in page
        assert all(f"device={d}" in page for d in ("pi", "n6", "ae3"))


def test_live_is_chosen_first_and_a_model_too_big_cannot_be(sized):
    client, folder, v = sized
    live, after, big = keys(v, "Nano", "live")[0], keys(v, "Nano", "after")[0], keys(v, "Tiny", "live")[0]
    seg = next(k for k in v["ticks"] if k.startswith("instance/"))
    tick(client, v, [after, live, big, seg])
    for get in both(client, folder):
        page = get(DEPLOY + "?device=bm").text
        assert rounds(page) == {live: (True, False), after: (False, False), big: (False, True)}      # no segmenter
        assert "BM camera N6, moving" in page and "Too big" in page and "Package →" in page
        assert "<h2>Models on the board" not in page and "<h2>Install" not in page and "<h2>Package" in page
        assert rounds(get(DEPLOY + f"?device=bm&run=1&key={after}").text)[after] == (True, False)      # Change comes back to it
        four = get(DEPLOY + f"?device=bm&run=1&key={after}&step=4").text
        assert "Nano, after recording" in four and "Download" in four and camera.DASHBOARD in four and "← Model<" in four
        assert re.search(r"<span>Name</span><span id=.dc-name.>d-\d+-s1</span>", four)
        assert not rounds(four)
        assert rounds(get(DEPLOY + f"?device=bm&run=1&key={big}&step=4").text)[live] == (True, False)  # not by address either


def test_a_large_model_can_be_chosen_and_says_what_it_needs(ran, monkeypatch):  # noqa: F811
    """D249: Tiny and Small fit since 2026-12-31, with a new enough Pi module and camera; a Nano goes on any."""
    client, folder, v = ran
    of = {r["model"]: r["size"] for r in v["results"]["detector"]["rows"]}
    monkeypatch.setattr(deploy, "sizes", lambda f, ids, d: {m: {"bytes": 1_203_736 if of.get(m) == "Nano" else 5_275_192} for m in ids})
    nano, tiny = keys(v, "Nano", "live")[0], keys(v, "Tiny", "live")[0]
    tick(client, v, [nano, tiny])
    for get in both(client, folder):
        page = get(DEPLOY + "?device=bm").text
        assert rounds(page) == {nano: (True, False), tiny: (False, False)} and "Too big" not in page
        four = get(DEPLOY + f"?device=bm&run=1&key={tiny}&step=4").text
        assert "<span>Needs Pi module software</span><span>1.0.9 or newer</span>" in four
        assert "<span>Needs camera firmware</span><span>a110000a or newer</span>" in four
        assert "dc-needs" not in get(DEPLOY + f"?device=bm&run=1&key={nano}&step=4").text
    assert [bool(camera.needs({"bytes": b})) for b in (0, 1_290_000, 1_300_000, 5_275_192)] == [False, False, True, True]


def test_nothing_ticked_leads_back_to_optimize(sized):
    client, folder, v = sized
    tick(client, v, [])
    for get in both(client, folder):
        page = get(DEPLOY + "?device=bm").text
        assert "No object detection run ticked on Optimize yet." in page and "Optimize →" in page and "dc-next" not in page
    assert client.get(DEPLOY + "?device=bm&run=99").status_code == 200


def test_a_name_belongs_to_one_model_file_and_what_the_camera_does_with_it(sized):
    client, folder, v = sized
    live, after = keys(v, "Nano", "live")[0], keys(v, "Nano", "after")[0]
    one, two = (handoff.one(folder, 1, k) for k in (live, after))
    mid, code = one["model"], one["code"]
    first, n = camera.name_of(folder, mid, one, b"a")
    assert re.fullmatch(code + "-s1-[0-9a-f]{6}", first) and n == 1
    assert camera.name_of(folder, mid, one, None) == (f"{code}-s1", 1)              # not built: the code is not known yet
    assert camera.name_of(folder, mid, one, b"b")[0] != first                       # another project's d-001, nothing made here
    made = camera._home(folder, mid) / "made.json"
    made.parent.mkdir(parents=True)
    made.write_text(json.dumps({camera._sha(b"a", one): 1}))
    scored = {**one, "written": "later", "optimize_run": 7, "setups": [
        {**s, "best": False, "speed": {}, "validate": {}} for s in one["setups"]]}
    assert camera.name_of(folder, mid, scored, b"a") == (first, 1)
    assert camera.name_of(folder, mid, two, b"a")[1] == camera.name_of(folder, mid, one, b"b")[1] == 2
    assert camera.name_of(folder, mid, {**one, "setups": [{**s, "score_limit": .99} for s in one["setups"]]}, b"a")[1] == 2
    with pytest.raises(camera.PackError, match="too long"):
        camera.name_of(folder, mid, {**two, "code": "d" * 23}, b"a")


def test_downloads_at_the_same_moment_get_their_own_names(sized, monkeypatch, tmp_path):
    client, folder, v = sized
    model = tmp_path / "m.tflite"
    model.write_bytes(b"m" * 200_000)
    monkeypatch.setattr(station, "board_file", lambda f, i, d: model)
    jc = SimpleNamespace(list=lambda: [])
    want = [keys(v, "Nano", "live")[0], keys(v, "Nano", "after")[0]] * 4
    with ThreadPoolExecutor(8) as ex:
        got = [r["name"] for r in ex.map(lambda k: camera.order(jc, None, folder, 1, k), want)]
    assert got[:2] * 4 == got and {n.split("-")[2] for n in got[:2]} == {"s1", "s2"}
    mid = handoff.one(folder, 1, want[0])["model"]
    for name, use in zip(got[:2], ("live", "after")):
        z = zipfile.ZipFile(camera.package(folder, mid, f"{name}/{name}.zip"))
        assert f'"default_use": "{use}"'.encode() in z.read(z.namelist()[0]) and f'"name": "{name}"'.encode() in z.read(z.namelist()[0])
    before = (camera._home(folder, mid) / got[0] / f"{got[0]}.zip").read_bytes()
    model.write_bytes(b"n" * 200_000)                                               # built again
    new = camera.order(jc, None, folder, 1, want[0])["name"]
    assert new.split("-")[2] == "s3" and (camera._home(folder, mid) / got[0] / f"{got[0]}.zip").read_bytes() == before


def test_a_built_file_that_is_gone_is_built_again(sized, monkeypatch):
    client, folder, v = sized
    live = keys(v, "Nano", "live")[0]
    mid = handoff.one(folder, 1, live)["model"]
    fdir = trained.fit_folder(models.root(folder) / mid, deploy.arch(folder, mid))
    fit = convert.fit_path(fdir, "n6")
    fit.parent.mkdir(parents=True, exist_ok=True)
    fit.write_text(json.dumps({"converts": True, "file": "gone.tflite"}))
    queued = []
    monkeypatch.setattr(trained, "params", lambda *a, **k: {"folder": str(fdir), "camera": "n6"})
    jc = SimpleNamespace(list=lambda: [], submit=lambda kind, p, project: queued.append(p))
    got = camera.order(jc, SimpleNamespace(tools_dir="", outside_data_dir="", fit=None), folder, 1, live)
    assert not got["ready"] and got["file"] == "" and queued[0]["again"] is True


def test_download_builds_first_then_gives_the_file(sized, monkeypatch, tmp_path):
    client, folder, v = sized
    live = keys(v, "Nano", "live")[0]
    seg = next(k for k in v["ticks"] if k.startswith("instance/"))
    mid = handoff.one(folder, 1, live)["model"]
    m, tok = phone_client(client, folder.parents[2])
    ask = {"run": 1, "key": live}
    asked = []
    monkeypatch.setattr(deploy, "submit", lambda jc, cfg, f, model, devices: asked.append((model, devices)))
    assert client.post(PACK, json=ask).json()["file"] == "" and asked == [(mid, ["n6"])]
    assert client.get(PACK + f"?model={mid}").json()["ready"] is False
    assert client.get(PACK + "?model=nope").status_code == 404

    model = tmp_path / "model_int8.tflite"
    model.write_bytes(b"m" * 1000)
    monkeypatch.setattr(station, "board_file", lambda f, i, d: model)
    model.write_bytes(b"\x1c\0\0\0TFL3" + b"m" * 1000)                  # the trained 8-bit file, not the N6's
    r = client.post(PACK, json=ask)
    assert r.status_code == 400 and "not built for the N6" in r.json()["error"]
    assert not (camera._home(folder, mid) / "made.json").exists()
    model.write_bytes(b"m" * 400_000)
    for post, get in ((client.post, client.get), (lambda u, **k: m.post(f"/a/{tok}{u}", **k), lambda u: m.get(f"/a/{tok}{u}"))):
        file = post(PACK, json=ask).json()["file"]
        assert re.fullmatch(r"(d-\d+-s1-[0-9a-f]{6})/\1\.zip", file)
        r = get(PACK + f"/file?model={mid}&file={file}")
        z = zipfile.ZipFile(io.BytesIO(r.content))
        assert z.namelist() == [f"{file.split('/')[0]}_{n}.bin" for n in (1, 2, 3, 4)]
        assert b'"default_use": "live"' in z.read(z.namelist()[0]) and file.split("/")[1] in r.headers["content-disposition"]
    assert client.get(PACK + f"/file?model={mid}&file=../made.json").status_code == 404
    assert client.get(PACK + f"/file?model={mid}&file={file.split('/')[0]}/camera_settings.json").status_code == 404

    model.write_bytes(b"m" * (camera.LIMIT_BYTES + 1))
    assert "Too big" in client.post(PACK, json=ask).json()["error"]
    for bad in ({"run": 1, "key": seg}, {"run": 1, "key": "x"}, {"run": True, "key": live}, [], {}):
        assert client.post(PACK, json=bad).status_code == 400


def test_the_packer_is_the_cameras_own_and_gives_its_sample_packages(tmp_path):
    """Hashes from the N6 project, commit 1e683d9 (app/fit/n6_packer/README.md)."""
    def sha(b):
        return hashlib.sha256(b).hexdigest()
    root = camera.PACKER.parents[3]
    for f, want in (("firmware/bm_n6c/fwup/pack.py", "e5dbe5154b65216e901a701bb8aad86a0bca0a332f7ed0ece3d2d435bc95b0f1"),
                    ("firmware/bm_n6c/fwup/mcuimg.py", "8621c81381e63e05c6cb9bd78665d69ff17d0bbce742a8c1edf3a08c4fcaf4f0"),
                    ("bmcam/modelsettings.py", "c4871b3213987f9de63ad3af1b9a57749ac1039696b9c9350c065bc4b92c93bd"),
                    ("bmcam/sjson.py", "aaeafcaf670f5bc87a35ca5327364782100eba7284f7fbe917a47b45501e401d"),
                    ("bmcam/floats.py", "23424c2af8152fd27825fd5c025020a36ede77aa47f4d2b6e3c698051614cd90")):
        assert sha((root / f).read_bytes()) == want
    text = camera.PACKER.read_text()
    assert f"MODEL_SLOT = 0x{camera.SLOT_BYTES:X} " in text and f"MODEL_LARGE = 0x{camera.LIMIT_BYTES:X} " in text
    assert f"MODEL_PARTS = {camera.PARTS_MAX} " in text
    for name, times, want in (("packer-test-small", 4, ["b7ad5aa7278926956e9731932cee3e2652502442d3e2dfc0dd572774ab63d54d"]),
                              ("packer-test-parts", 4096, [
                                  "5d4d19a3133d114a430ebb5172d48ae880fcd7ce4e09a345a1ae12dda25aa216",
                                  "b171c06dfbbf811cf7a43f7d30e150f693f2c55cd5a64ef1842c56c0ac5792b2",
                                  "e6092ea1f6dc2668a86bbdff396680c2df52a488c3d44671af0ff35e75ea421a",
                                  "cf193f5d40430689d47f321e8fd36f9019be86dfb0344515ac6503e3ed58a510",
                                  "86629da9a5054fed1570babddaa2a91dcc2b5b831b78ccb241413dfa60be5f2b",
                                  "065fd16add674a78620649038bb82979a86aae716d1f3f7b22383c81a267034c",
                                  "8aff02c8339085d448beaa97ce50da2375f8bbd59d1184b4b27ab181d9e1fc6e",
                                  "43740546908f837f6bd328f073343c2d30f72e1235194fdbd235e32b1bf9faad"])):
        model = tmp_path / f"{name}.tflite"
        model.write_bytes(bytes(range(256)) * times)
        z = zipfile.ZipFile(camera.pack(model, root / "sample_settings.json", name, tmp_path))
        assert [sha(z.read(n)) for n in z.namelist()] == want
    for spare, fits in ((90_000, True), (9000, False)):                               # the parts' headers count too
        model.write_bytes(b"m" * (camera.LIMIT_BYTES - spare))
        if fits:
            z = zipfile.ZipFile(camera.pack(model, root / "sample_settings.json", "y", tmp_path))
            assert z.namelist() == [f"y_{n}.bin" for n in range(1, len(z.namelist()) + 1)] and 70 < len(z.namelist()) <= 80
            assert sum(i.file_size for i in z.infolist()) <= camera.LIMIT_BYTES
        else:
            with pytest.raises(camera.PackError, match="Too big.*dashboard takes 80|the camera has 12582912"):
                camera.pack(model, root / "sample_settings.json", "y", tmp_path)
    for size in (5_275_192, 9_600_000):                                                # a Tiny, and about a Small
        model.write_bytes(bytes(range(251)) * (size // 251))
        z = zipfile.ZipFile(camera.pack(model, root / "sample_settings.json", "x", tmp_path))
        assert sum(i.file_size for i in z.infolist()) > size - 251 and len(z.namelist()) == -(-size // 163840) + 1
        assert z.testzip() is None and z.namelist()[-1] == f"x_{len(z.namelist())}.bin"
    model.write_bytes(b"m" * 100)
    twice = tmp_path / "twice.json"                                                    # what the camera would ignore stops here
    twice.write_text((root / "sample_settings.json").read_text().replace('"tracking"', '"tracking": true, "tracking"', 1))
    with pytest.raises(camera.PackError, match="duplicate key"):
        camera.pack(model, twice, "x", tmp_path)


def test_every_run_of_optimize_makes_a_package(sized, tmp_path):
    """The camera's own check of the settings takes what we write, for every setting that Optimize tries."""
    client, folder, v = sized
    model = tmp_path / "m.tflite"
    model.write_bytes(b"m" * 100)
    got = v["results"]["detector"]
    for use in ("live", "after"):
        for i in got[use]:
            r = got["rows"][i]
            s = tmp_path / "s.json"
            s.write_text(json.dumps(handoff.one(folder, 1, f'detector/{use}/{r["size"]}/{r["key"]}')))
            assert camera.pack(model, s, "x", tmp_path).is_file()
