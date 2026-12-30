"""Use for at Add media (D220): Train / Validate / Test per file before labeling, one part per dive, the slider, long
videos cut into stretches with a gap; Dataset starts from it. Built to the page Nick approved 2026-12-29 11:51 PM PT."""

import json
import re
from html import unescape
from pathlib import Path

import pytest

from app import db
from app.annotate import split, usefor
from app.datasets import benchmark, versions
from tests.test_annotate_cleanup import cu  # noqa: F401
from tests.test_annotate_dataset import JS, page_videos, run_js, typed
from tests.test_annotate_label import files
from tests.test_annotate_media import setup, text_of  # noqa: F401
from tests.test_clips import wait_for
from tests.test_ingest import make_video

PAGE = "/p/p/annotate/media"


def rows_of(html: str) -> list[dict]:
    return json.loads(re.search(r"var V = (\[.*?\]), saved = ", unescape(html))[1])


def add(client, tmp, *names, seconds=6):
    for n in names:
        make_video(tmp / "dives" / n, seconds=seconds, size="320x240")
    client.post(PAGE + "/local/add", data={"path": str(tmp / "dives")})
    return rows_of(client.get(PAGE + "?src=local").text)


def test_dives_come_from_the_name_the_folder_or_the_gopro_recording():
    d = usefor.dive
    assert d("/x/South-Wreck-21-07-30-f9.MP4") == d("/y/South-Wreck-21-07-30-f10.MP4") == "South-Wreck 2021-07-30"
    assert d("/x/South Wreck-21-7-30-0946-DanAbbott-f4.MP4") == "South-Wreck 2021-07-30"
    assert d("/x/GX010442.MP4") == d("/x/GX020442.MP4") != d("/x/GX010443.MP4")
    assert d("/x/Caspar-25-10-16/IMG_1.MOV") == "Caspar 2025-10-16" and d("/x/IMG_1.MOV") == ""


def test_the_page_lists_each_file_with_its_dive_and_nothing_is_sliced(setup):  # noqa: F811
    client, _org, _ids, data, tmp = setup
    rows = add(client, tmp, "Reef-25-10-16-c1.MP4", "Reef-25-10-16-c3.MP4", "Wreck-21-07-30-f9.MP4")
    assert [(r["d"], r["m"], r["e"], r["v"], r["h"]) for r in rows] == [
        ("Reef 2025-10-16", 3, True, True, False)] * 2 + [("Wreck 2021-07-30", 3, True, True, False)]
    html = client.get(PAGE + "?src=local").text
    words = text_of(html)
    assert words.startswith("Annotate 3 videos 01 Add media 3 videos 02 Review – 03 Label – 04 Clean up – 05 Dataset –")
    assert "Add files Add folder images or video Add Reset Train Validate Test Name Kind" in words
    assert "Use for" in words and 'id="us-reset" style="margin-left: auto" hidden' in html
    assert "Use for" not in client.get(PAGE + "?src=nereus").text            # not on the mockup's Nereus side


def test_saving_checks_the_files_the_parts_and_the_benchmark(setup):  # noqa: F811
    client, _org, _ids, data, tmp = setup
    rows = add(client, tmp, "Reef-25-10-16-c1.MP4", "Wreck-21-07-30-f9.MP4")
    keys = [r["ks"][0][0] for r in rows]
    folder = data / "projects" / "p"

    def post(videos, a=70, b=90):
        return client.post(PAGE + "/use", json={"a": a, "b": b, "videos": videos})
    good = {keys[0]: {"use": "cut", "hand": False, "cut": [[0, 4, "train"], [4.6, 6, "valid"]]}, keys[1]: {"use": "test", "hand": True}}
    assert post(good, 60, 85).json() == {"ok": True}
    assert usefor.read(folder) == {"a": 60, "b": 85, "videos": {
        keys[0]: {"use": "cut", "hand": False, "cut": [[0.0, 4.0, "train"], [4.6, 6.0, "valid"]]},
        keys[1]: {"use": "test", "hand": True}}}
    for bad in ({"nope": {"use": "train"}}, {keys[0]: {"use": "x"}}, {keys[0]: {"use": "cut"}},
                {keys[0]: {"use": "cut", "cut": [[0, 4, "train"], [3, 6, "valid"]]}},
                {keys[0]: {"use": "cut", "cut": [[0, 4, "off"]]}}):
        assert post(bad).status_code == 400, bad
    assert post(good, 90, 70).status_code == 400
    assert client.post(PAGE + "/use", content=b"{", headers={"content-type": "application/json"}).status_code == 400
    (data / benchmark.FILE).write_text(json.dumps({"test": ["Reef-25-10-16-c1"]}))
    assert rows_of(client.get(PAGE + "?src=local").text)[0]["b"] == 2
    r = post({keys[0]: {"use": "train"}})
    assert r.status_code == 400 and "Test or Off only" in r.json()["error"]
    assert usefor.read(folder)["a"] == 60                       # a refused save changes nothing
    (data / benchmark.FILE).write_text("{")
    html = client.get(PAGE + "?src=local").text
    assert "Fix it first." in text_of(html) and "data-use" not in html
    usefor.path(folder).write_text("{")
    assert usefor.read(folder) == {"a": 70, "b": 90, "videos": {}}


def test_a_file_taken_off_the_list_is_not_asked_about(setup):  # noqa: F811
    client, _org, _ids, data, tmp = setup
    rows = add(client, tmp, "Reef-25-10-16-c1.MP4", "Wreck-21-07-30-f9.MP4")
    client.post(PAGE + "/remove", data={"entry": rows[0]["i"], "src": "local"})
    left = rows_of(client.get(PAGE + "?src=local").text)
    assert [r["i"] for r in left] == [rows[1]["i"]]
    assert client.post(PAGE + "/use", json={"a": 70, "b": 90, "videos": {rows[0]["ks"][0][0]: {"use": "train"}}}).status_code == 400


def test_after_slicing_every_still_has_its_time_and_a_folder_its_places(setup):  # noqa: F811
    from PIL import Image
    client, _org, _ids, data, tmp = setup
    (tmp / "transect").mkdir()
    for i in range(4):
        Image.new("RGB", (64, 48), (60 * i, 10, 10)).save(tmp / "transect" / f"s{i}.jpg")
    client.post(PAGE + "/local/add", data={"path": str(tmp / "transect")})
    add(client, tmp, "Reef-25-10-16-c1.MP4")
    client.post(PAGE + "/slice", data={"entry": "all"})
    assert wait_for(lambda: "nothing waiting" in client.get(PAGE + "?src=local").text
                    and "data-running" not in client.get(PAGE + "?src=local").text, 60)
    by = {r["v"]: r for r in rows_of(client.get(PAGE + "?src=local").text)}
    assert by[True]["e"] is False and by[False]["t"] == [[0, float(i)] for i in range(4)] and by[False]["l"] == 4
    assert all(k == 0 and t in (0.0, 2.0, 4.0) for k, t in by[True]["t"]) and by[True]["l"] == pytest.approx(6, abs=.2)


def test_dataset_starts_from_the_marks_and_leaves_the_gap_out(cu, monkeypatch):  # noqa: F811
    client, folder = cu
    conn, data = typed(client, folder, monkeypatch)
    v = split.view(folder, conn, files(folder), data)
    key = v["videos"][0]["key"]
    conn.close()
    n = len(v["videos"][0]["stills"])
    assert len(v["videos"]) == 1 and n == 2 and not any(x["mark"] for x in v["videos"])
    ats = [s["at"] for s in v["videos"][0]["stills"]]
    usefor.path(folder).parent.mkdir(exist_ok=True)
    usefor.path(folder).write_text(json.dumps({"a": 60, "b": 95, "videos": {
        key: {"use": "cut", "hand": True, "cut": [[0, ats[0] + .5, "train"], [ats[1], ats[1] + 1, "valid"]]}}}))
    html = client.get("/p/p/annotate/dataset").text
    got = page_videos(html)[0]
    assert got["u"] == "cut" and got["hand"] and got["c"][1][2] == "valid" and 'from = {"a": 60, "b": 95}' in html
    seen = re.search(r'seen: "(\w*)"', html)[1]

    def post(**more):
        return split.place(split.view(folder, db.connect(folder / "state.sqlite"), files(folder), data),
                           json.dumps({"a": 60, "b": 95, "seen": seen, "use": {key: "cut"}, **more}))
    placed = post(cuts={key: got["c"]})
    assert placed["grouped_by"] == split.BY_VIDEO
    assert [x[0] for x in placed["files"].values()] == ["train", "valid"]
    assert all(g.endswith(f"[{p}]") for p, g in placed["files"].values())
    with pytest.raises(split.SplitError, match="could not be read"):
        post()
    with pytest.raises(split.SplitError, match="each need a still"):          # the second still is in the gap
        post(cuts={key: [[0, ats[0] + .5, "train"], [ats[1] + 1, ats[1] + 2, "valid"], [ats[1] + 3, ats[1] + 4, "test"]]})
    r = client.post("/p/p/annotate/dataset/run", follow_redirects=False, data={"ds_name": "", "split": json.dumps(
        {"a": 60, "b": 95, "seen": seen, "use": {key: "cut"}, "cuts": {key: got["c"]}})})
    assert "error" not in r.headers["location"]
    assert wait_for(lambda: versions.list_versions(folder), 60)
    m = versions.list_versions(folder)[-1]
    assert sorted(f["split"] for f in m["frames"]) == ["train", "valid"] and m["grouped_by"] == "video"
    assert m["split_warning"] is None


JS_CHECK = """
var fails = [], rnd = 7; function r(n) { rnd = (rnd * 1103515245 + 12345) % 2147483648; return rnd % n; }
function V(rows) { return rows.map(function (x, i) { return {k: "v" + i, d: x[0], m: x[1], l: x[2] || x[1] * 2.5, v: true, e: true, every: 2.5, b: x[3] || 0, s: [], t: []}; }); }
var six = V([["a", 101], ["a", 91], ["b", 50], ["b", 44], ["c", 128], ["d", 38]]), g = dsPlace(six, 70, 90, {});
var two = V([["c", 304, 760], ["d", 38, 96]]), h = dsPlace(two, 70, 90, {});
var out = {six: six.map(function (v) { return g[v.k]; }), two: two.map(function (v) { return h[v.k]; }), cut: dsStretch(760, true, 70, 90, true),
  one: dsPlace(V([["a", 100]]), 70, 90, {}), all: dsStretch(100, true, 70, 90, false), folder: dsStretch(8, false, 70, 90, false), tiny: dsStretch(2, false, 70, 90, false),
  hand: dsPlace(two, 70, 90, {v0: 0}),
  later: dsPlace(V([["bay", 40], ["reef", 90], ["reef", 60], ["bay", 30]]), 70, 90, {v0: 1, v1: 0, v2: 0}),
  added: dsPlace(V([["caspar", 40], ["caspar", 50], ["reef", 90], ["kelp", 80], ["caspar", 70]]), 70, 90, {v0: 2, v1: 2}),
  bench: dsPlace(V([["reef", 40, 0, 2], ["reef", 50], ["reef", 45, 0, 3], ["kelp", 90], ["cove", 80]]), 70, 90, {}),
  learned: dsPlace(V([["reef", 60, 0, 3], ["kelp", 200, 0, 3], ["cove", 80], ["bay", 70]]), 70, 90, {}),
  pair: dsPlace(V([["reef", 60, 0, 3], ["kelp", 200]]), 70, 90, {}), only: dsPlace(V([["reef", 60, 0, 3], ["kelp", 200, 0, 3], ["cove", 90, 0, 3]]), 70, 90, {}),
  off: dsPlace(V([["reef", 40, 0, 2], ["reef", 50], ["kelp", 90], ["cove", 80]]), 70, 90, {v0: 3})};
for (var t = 0; t < 600; t++) {
  var rows = [], pick = {}; for (var i = 0, n = 1 + r(12); i < n; i++) rows.push(["d" + r(6), 1 + r(200), 0, r(9) === 0 ? 2 : r(5) === 0 ? 3 : 0]);
  var W = V(rows), a = 5 + r(80), b = a + 5 + r(91 - a); W.forEach(function (v) { if (r(8) === 0) pick[v.k] = r(5); });
  var o = dsPlace(W, a, b, pick), dive = {};
  W.forEach(function (v) { var k = o[v.k];
    if (k === undefined) fails.push("no place"); if (v.b === 2 && k !== 2 && k !== 3) fails.push("benchmark moved");
    if (v.b !== 2 && pick[v.k] !== undefined && pick[v.k] !== k) fails.push("hand pick moved");
    if (v.b === 0 && pick[v.k] === undefined) { var mates = W.filter(function (x) { return x.d === v.d && (x.b === 2 || pick[x.k] !== undefined); });
      if (mates.length && !mates.some(function (x) { return o[x.k] === k; })) fails.push("left its dive"); }
    if (v.b === 3 && pick[v.k] === undefined && k === 2) fails.push("trained on, now Test");
    if (v.b === 0 && pick[v.k] === undefined && W.some(function (x) { return x.d === v.d && x.b === 2 && pick[x.k] !== 3; }) && k !== 2) fails.push("left its benchmark dive");
    if (v.b !== 2 && pick[v.k] === undefined && !W.some(function (x) { return x.d === v.d && (x.b > 1 || pick[x.k] !== undefined); })) { if (dive[v.d] !== undefined && dive[v.d] !== k) fails.push("a dive split up"); dive[v.d] = k; } });
  var own = W.filter(function (v) { return pick[v.k] === undefined && !W.some(function (x) { return x.d === v.d && (x.b === 2 || pick[x.k] !== undefined); }); });
  function learnt(v) { return W.some(function (x) { return x.d === v.d && x.b === 3; }); }
  if (own.some(function (v) { return learnt(v) && o[v.k] === 1; }) && W.some(function (v) { return !learnt(v) && (o[v.k] === 1 || o[v.k] === 4); })) fails.push("trained on, now Validate");
  var l = 1 + r(900), c = dsStretch(l, r(2) === 0, a, b, r(2) === 0);
  c.forEach(function (x, i) { if (!(x[0] < x[1]) || (i && x[0] < c[i - 1][1]) || x[1] > l + 0.05) fails.push("stretch " + JSON.stringify([l, a, b, c])); });
}
JSON.stringify({fails: fails.slice(0, 5), out: out});
"""


@pytest.mark.skipif(not JS, reason="needs node or macOS's own JavaScript")
def test_the_pages_rule_is_the_mockups(tmp_path):
    p = tmp_path / "check.js"
    p.write_text((Path(split.__file__).parents[1] / "web/templates/_split.js").read_text() + JS_CHECK)
    got = run_js(p)
    assert got["fails"] == []
    out = got["out"]
    assert out["six"] == [0, 0, 1, 1, 0, 2] and out["two"] == [4, 2]          # the two pages of the mockup
    assert out["cut"] == [[0, 567.8, 0], [597.8, 760, 1]]                      # 0:00 to 9:28, 9:58 to 12:40
    assert out["one"] == {"v0": 4} and [x[2] for x in out["all"]] == [0, 1, 2]
    assert out["folder"] == [[0, 6, 0], [6, 7, 1], [7, 8, 2]] and out["tiny"] == [[0, 1, 0], [1, 2, 1]]
    assert out["later"]["v3"] == 1 and out["added"]["v4"] == 2                 # a file added later stays with its dive
    assert [out["bench"][f"v{i}"] for i in range(3)][:2] == [2, 2] and out["bench"]["v2"] != 2      # one that was Train is no Test
    # a dive that was Train stays there, unless nothing else is left for Validate
    assert [out["learned"][f"v{i}"] for i in range(2)] == [0, 0] and sorted([out["learned"]["v2"], out["learned"]["v3"]]) == [1, 2]
    assert out["pair"] == {"v0": 0, "v1": 4} and 1 in out["only"].values() and 2 not in out["only"].values()
    assert out["off"] != {} and out["off"]["v1"] == 3
    assert out["hand"] == {"v0": 0, "v1": 4}                                   # Validate is never left empty by the rule


def test_a_stretch_starts_at_its_first_second_and_the_last_has_no_end():
    cut = [[0, 10, "train"], [13, 20, "valid"]]
    assert [usefor.part_at(cut, t) for t in (0, 9.9, 10, 12, 13, 20, 99)] == ["train", "train", "off", "off", "valid", "valid", "valid"]


def test_while_slicing_a_video_counts_by_its_length(setup, monkeypatch):  # noqa: F811
    """QC PR 356: half-sliced stills made a long video look short, and the split saved from them."""
    client, _org, _ids, data, tmp = setup
    before = add(client, tmp, "Reef-25-10-16-c1.MP4", seconds=20)[0]
    folder = data / "projects" / "p"
    key = before["ks"][0][0]
    conn = db.connect(folder / "state.sqlite")
    from app.annotate import sources
    entry = [e for e in sources.views(folder, conn, [], 2.0) if e["kind"] == "video"]
    for i in range(3):
        conn.execute("INSERT INTO frames (file, video, timestamp_ms, status) VALUES (?, ?, ?, 'kept')", (f"f{i}.jpg", key, i * 2000))
    still = {"stills": {}, "videos": {}, "test": set(), "validate": set()}
    job = {"kind": "slice", "state": "running", "params": {"videos": [key]}}
    busy = usefor.rows(folder, conn, entry, 2.0, {"f0.jpg"}, still, usefor.unfinished([job]))[0]
    assert (busy["m"], busy["e"], busy["s"]) == (before["m"], True, []) and busy["h"]
    done = usefor.rows(folder, conn, entry, 2.0, set(), still, usefor.unfinished([{**job, "state": "done"}]))[0]
    conn.close()
    assert done["m"] == 3 and not done["e"]


def test_a_split_with_numbers_no_page_sends_is_refused(setup):  # noqa: F811
    client, _org, _ids, _data, tmp = setup
    add(client, tmp, "Reef-25-10-16-c1.MP4")
    r = client.post(PAGE + "/use", content=b'{"a": 1e999, "b": 90, "videos": {}}', headers={"content-type": "application/json"})
    assert r.status_code == 400


def test_dataset_moves_a_whole_dive_and_leaves_the_count_room():
    page = (Path(split.__file__).parents[1] / "web/templates/_split.html").read_text()
    assert "paired && x.d === v.d" in page and ".ds-v .k{flex:none}" in page
