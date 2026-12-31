"""Annotate, Dataset (sprint AN, D189): the checked stills become one frozen dataset with its own ID, built to Nick's
approved mockup of 2026-12-15."""

import json
import re
import shutil
import sqlite3
import subprocess
from pathlib import Path

import pytest

from app import db
from app.annotate import cleanup, dataset, split
from app.datasets import benchmark, versions
from app.review import state
from app.sam import classes
from tests.test_annotate_cleanup import cu  # noqa: F401  (the fixture: a project with 2 stills labeled)
from tests.test_annotate_label import files
from tests.test_annotate_media import text_of
from tests.test_clips import wait_for


def test_ids_count_per_letter_across_projects(tmp_path):
    for proj, n, did in (("a", 1, "s-001"), ("a", 2, "s-003"), ("b", 1, "d-002"), ("b", 2, "")):
        v = tmp_path / "projects" / proj / "datasets" / f"v{n}"
        v.mkdir(parents=True)
        (tmp_path / "projects" / proj / "project.json").write_text("{}")
        m = {"number": n, "name": "", "created": "2026-12-15T10:00:00", "frames": [{}] * 3,
             "counts": {"classes": [{"objects": {"train": 2, "valid": 1, "test": 0}},
                                    {"objects": {"train": 0, "valid": 0, "test": 0}}]}}
        if did:
            m["dataset_id"] = did
        (v / "manifest.json").write_text(json.dumps(m))
    assert [d["id"] for d in dataset.made(tmp_path)] == ["s-003", "s-001", "d-002"]    # a version without an ID: not listed
    assert dataset.made(tmp_path)[0] | {} == {"id": "s-003", "name": "", "date": "2026-12-15",
                                              "created": "2026-12-15T10:00:00", "stills": 3, "objects": 3, "classes": 1, "project": "a", "number": 2,
                                              "corrected_by": ""}
    assert dataset.next_id(tmp_path) == "s-004" and dataset.next_id(tmp_path, "d") == "d-003"
    assert dataset.next_id(tmp_path / "none") == "s-001"


def typed(client, folder, monkeypatch):
    """Pre-check says yes to everything, then a person types the urchins: every mask is approved."""
    monkeypatch.setattr(cleanup, "JUDGE_HOOK", "tests.test_annotate_cleanup:yes")
    client.post("/p/p/annotate/cleanup/run", data={"precheck": "1"})
    assert wait_for(lambda: 'id="an-cu-note"' not in client.get("/p/p/annotate/cleanup").text, 30)
    data = classes.read(folder)["data"]["classes"]
    purple = next(c["id"] for c in data if c["name"] == "purple urchin")
    conn = db.connect(folder / "state.sqlite")
    for f in files(folder):
        state.set_class(conn, folder, f, state.final(folder, conn, f, data)["untagged"], purple, data)
    return conn, data


def post(client, html: str, name: str = "", **split_):
    """Create dataset as the page's script sends it."""
    seen = re.search(r'seen: "(\w*)"', html)[1]
    return client.post("/p/p/annotate/dataset/run", data={"ds_name": name, "split": json.dumps(
        {"a": 70, "b": 90, "seen": seen, **split_})}, follow_redirects=False).headers["location"]


def page_videos(html: str) -> list[dict]:
    return json.loads(re.search(r"var V = (\[.*?\]), from =", html)[1])


def test_the_page_and_create_dataset(cu, monkeypatch):
    client, folder = cu
    html = client.get("/p/p/annotate/dataset").text
    assert text_of(html).startswith("Annotate 0 masks approved ✓ 01 Add media 2 stills")
    assert "Left out: 4 masks not approved, 0 blank scenes · Clean up" in text_of(html) and "disabled>Create dataset" in html
    typed(client, folder, monkeypatch)[0].close()
    html = client.get("/p/p/annotate/dataset").text
    assert text_of(html).startswith("Annotate 2 masks approved") and 'value="s-001"' in html
    v = page_videos(html)
    assert sum(x["m"] for x in v) == 2 and "Status" not in text_of(html)            # the datasets made are not listed here
    assert "error" not in post(client, html, "  first   set ", a=50)
    assert wait_for(lambda: dataset.made(folder.parents[1]), 60)
    m = versions.list_versions(folder)[-1]
    assert m["dataset_id"] == "s-001" and m["name"] == "first set" and len(m["frames"]) == 2
    assert m["grouped_by"] == split.BY_TIME and [f["split"] for f in m["frames"]] == ["train", "valid"]
    assert sum(sum(c["objects"].values()) for c in m["counts"]["classes"]) == 2
    conn = sqlite3.connect(folder / "state.sqlite")
    assert conn.execute("SELECT count(*) FROM frame_review WHERE accepted = 1").fetchone()[0] == 0      # answers untouched
    assert wait_for(lambda: 'id="an-ds-run"' not in client.get("/p/p/annotate/dataset").text, 30)
    assert 'value="s-002"' in client.get("/p/p/annotate/dataset").text
    assert "✓ 05" in text_of(client.get("/p/p/annotate/media").text)


def test_masks_nobody_approved_are_kept_out_and_their_places_written_down(cu):
    client, folder = cu
    data = classes.read(folder)["data"]["classes"]
    conn = db.connect(folder / "state.sqlite")
    purple = next(c["id"] for c in data if c["name"] == "purple urchin")
    want = {}
    for f in files(folder):
        fin = state.final(folder, conn, f, data)
        state.set_class(conn, folder, f, fin["untagged"][:1], purple, data)
        want[f] = fin["untagged"][:1]
    v = split.view(folder, conn, files(folder), data)
    assert v["approved"] == want and v["masks"] == 2 and v["left"] == 2
    placed = split.place(v, json.dumps({"a": 50, "b": 90, "seen": v["seen"]}))
    from app.export import writers
    assert writers.run(folder, conn, use_filter=False, only=v["approved"])["ok"]
    m = versions.freeze(folder, placed=placed)["manifest"]
    from app.datasets import loaders
    got = loaders.detector_samples(folder, m["number"], "train", [purple])["samples"]
    f = got[0]["file"]
    other = [o for o in state.final(folder, conn, f, data)["objects"] if o["mask_id"] not in want[f]]
    assert len(got[0]["boxes"]) == 1 and len(got[0]["ignore"]) == len(other) == 1
    x0, y0, x1, y1 = other[0]["box"]
    assert got[0]["ignore"][0] == [x0, y0, x1 - x0, y1 - y0] and got[0]["checked"] == [purple]
    conn.close()


def test_every_mask_but_the_approved_ones_and_the_areas_is_dropped():
    from app.export.writers import other_masks
    raw = {"units": {"urchin": {"masks": [{"mask_id": 1}, {"mask_id": 2}]}, "anemone": {"masks": [{"mask_id": 3}]},
                     "kelp": {"masks": [{"mask_id": 4}]}}}
    # 3 is on the same animal as 1, so `objects` hides it; it must not take the place of 1
    assert other_masks({"raw": raw, "objects": [{"mask_id": 1}], "areas": [{"mask_id": 4}]}, [1]) == [2, 3]


def video(name, n=4, bench=0, was=()):
    return {"key": name, "name": name, "masks": n, "bench": bench, "why": "Benchmark" if bench == 2 else "",
            "stills": [{"file": f"{name}{i}", "masks": 1, "was": was[i] if i < len(was) else 0} for i in range(n)]}


def test_place_checks_what_the_page_posted():
    v = {"videos": [video("a"), video("b"), video("c", bench=2), video("d", was=[1])], "seen": "x"}

    def post(a="train", b="valid", c="test", d="train", **more):
        return split.place(v, json.dumps({"a": 70, "b": 90, "seen": "x", "use": dict(a=a, b=b, c=c, d=d, **more)}))
    got = post()
    assert got["grouped_by"] == "video" and got["files"]["a0"] == ["train", "a"] and got["files"]["c3"] == ["test", "c"]
    assert got["files"]["d0"] == ["test", "d [test]"] and got["files"]["d1"] == ["train", "d"]     # it was Test before
    assert not any(f.startswith("d") for f in post(d="off")["files"])
    for bad, why in ((dict(c="train"), "Test or Off only"), (dict(e="train"), "changed"), (dict(b="train"), "Validate"),
                     (dict(a="x"), "changed")):
        with pytest.raises(split.SplitError, match=why):
            post(**bad)
    for bad in ("", "-", "{}", "[]", '{"a": 90, "b": 70, "use": {}}', '{"a": 70, "b": 90, "use": {}, "seen": "old"}'):
        with pytest.raises(split.SplitError):
            split.place(v, bad)
    cut = split.place({"videos": [video("a", 10, was=[2] * 10)], "seen": "x"}, '{"a": 70, "b": 90, "seen": "x"}')["files"]
    assert [cut[f"a{i}"][0] for i in range(10)] == ["train"] * 7 + ["valid"] * 3        # trained on before: never Test


def test_a_benchmark_is_known_by_name_or_from_an_earlier_dataset(cu, monkeypatch):
    client, folder = cu
    conn, data = typed(client, folder, monkeypatch)
    bench = folder.parents[1] / benchmark.FILE

    def videos():
        return split.view(folder, conn, files(folder), data)["videos"]
    assert not any(x["bench"] for x in videos())
    name = videos()[0]["name"]
    for written in (name.replace("_", " ").upper(), name + ".MP4", name + ".mov"):
        bench.write_text(json.dumps({"test": [written]}))
        assert (videos()[0]["bench"], videos()[0]["why"]) == (2, "Benchmark"), written
    bench.unlink()

    def earlier(part):
        monkeypatch.setattr(versions, "list_versions", lambda f: [
            {"number": 1, "dataset_id": "s-001", "frames": [{"file": x, "split": part} for x in files(folder)]}])
        return {(x["bench"], x["why"], *(s["was"] for s in x["stills"][:1])) for x in videos()}
    assert earlier("test") == {(2, "Was Test in s-001", 1)}
    assert earlier("train") == {(3, "", 2)} and earlier("valid") == {(1, "", 0)}
    conn.close()


def test_a_benchmark_file_that_cannot_be_used_stops_create_and_a_gap_in_it_is_said(cu, monkeypatch):
    """QC PR 351: a mistake in the file made its videos ordinary without a word."""
    client, folder = cu
    conn, data = typed(client, folder, monkeypatch)
    bench, page = folder.parents[1] / benchmark.FILE, "/p/p/annotate/dataset"
    assert "No benchmark.json: no benchmark video is held back." in text_of(client.get(page).text)
    name = split.view(folder, conn, files(folder), data)["videos"][0]["name"]
    for bad in ("", "{", "[]", '["a"]', "{}", '{"tests": ["a"]}', '{"test": "a"}', '{"test": [1]}'):
        bench.write_text(bad)
        r = client.get(page)
        assert r.status_code == 200 and "Fix it first." in text_of(r.text) and "disabled>Create dataset" in r.text, bad
        for d in ({"split": json.dumps({"a": 70, "b": 90, "seen": "x"})}, {}):              # the page, and the flywheel
            assert "Fix+it+first" in client.post(page + "/run", data=d, follow_redirects=False).headers["location"], bad
    bench.write_text(json.dumps({"test": ["Nowhere_01", name]}))
    assert "benchmark.json names no video here: Nowhere_01" in text_of(client.get(page).text)
    bench.write_text(json.dumps({"validate": [name + ".mp4"]}))
    assert 'id="ds-note"' not in client.get(page).text
    conn.close()


def test_a_page_left_open_or_without_its_script_saves_nothing(cu, monkeypatch):
    client, folder = cu
    conn, data = typed(client, folder, monkeypatch)
    old = client.get("/p/p/annotate/dataset").text
    assert 'name="split" value="-"' in old
    r = client.post("/p/p/annotate/dataset/run", data={"ds_name": "", "split": "-"}, follow_redirects=False)
    assert "could+not+be+read" in r.headers["location"]
    f = files(folder)[0]
    left = next(o["mask_id"] for o in state.final(folder, conn, f, data)["objects"])
    state.delete(conn, folder, f, [left])
    assert "The+masks+changed" in post(client, old)
    assert not dataset.made(folder.parents[1])
    conn.close()


def test_a_dataset_made_without_the_page_keeps_the_benchmark_in_test(cu, monkeypatch):
    client, folder = cu
    conn, data = typed(client, folder, monkeypatch)
    name = split.view(folder, conn, files(folder), data)["videos"][0]["name"]
    mine = [s["file"] for s in split.view(folder, conn, files(folder), data)["videos"][0]["stills"]]
    conn.close()
    (folder.parents[1] / benchmark.FILE).write_text(json.dumps({"test": [name]}))
    client.post("/p/p/annotate/dataset/run", data={"ds_name": "flywheel r1"})
    assert wait_for(lambda: dataset.made(folder.parents[1]), 60)
    m = versions.list_versions(folder)[-1]
    assert mine and all(f["split"] == "test" and f["group"] == name for f in m["frames"] if f["file"] in mine)
    assert {"group": name, "split": "test", "frames": len(mine), "carried": "benchmark", "straddles": []} in m["groups"]


JS = shutil.which("node") or shutil.which("osascript")


def run_js(path) -> dict:
    """The result of a script whose last line is JSON.stringify(...), in node or macOS's own JavaScript."""
    if JS.endswith("node"):
        cmd = [JS, "-e", 'console.log(require("vm").runInThisContext(require("fs").readFileSync(process.argv[1], "utf8")))', str(path)]
    else:
        cmd = [JS, "-l", "JavaScript", str(path)]
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    assert out.stdout.strip(), out.stderr
    return json.loads(out.stdout)


JS_CHECK = """
var fails = [], rnd = 7; function r(n) { rnd = (rnd * 1103515245 + 12345) % 2147483648; return rnd % n; }
for (var t = 0; t < 400; t++) {
  var V = [], pick = {}, tot = 0;
  for (var i = 0, n = 3 + r(12); i < n; i++) { var s = []; for (var j = 0; j < 1 + r(9); j++) s.push([r(6), r(12) === 0 ? 1 : 0]);
    var m = s.reduce(function (x, y) { return x + y[0]; }, 0); V.push({k: "v" + i, m: m, b: r(8) === 0 ? 2 : r(6) === 0 ? 1 : r(3) === 0 ? 3 : 0, s: s}); if (r(9) === 0) pick["v" + i] = r(4); }
  var a = 5 + r(80), b = a + 5 + r(91 - a), o = dsSplit(V, a, b, pick), sum = 0;
  V.forEach(function (v) { var g = o.g[v.k]; if (g === undefined) fails.push("no place");
    if (v.b === 2 && g < 2) fails.push("benchmark moved"); if (v.b !== 2 && pick[v.k] !== undefined && pick[v.k] !== g) fails.push("hand pick moved");
    if (v.b === 3 && pick[v.k] === undefined && g === 2) fails.push("trained on, now Test");
    if (g < 3) sum += v.m; });
  if (sum !== o.sum[0] + o.sum[1] + o.sum[2] || sum !== o.tot) fails.push("sum " + sum + " " + o.sum);
}
var cuts = []; for (var n = 1; n < 40; n++) [[70, 90], [5, 10], [5, 50], [90, 95], [33, 66]].forEach(function (c) {
  var s = []; for (var i = 0; i < n; i++) s.push([1, 0]); var q = dsCut([{s: s, b: 0}], c[0], c[1]).sum; cuts.push([n, c[0], c[1], q[0], q[0] + q[1]]); });
JSON.stringify({fails: fails, cuts: cuts});
"""


@pytest.mark.skipif(not JS, reason="needs node or macOS's own JavaScript")
def test_the_pages_script_keeps_the_rules(tmp_path):
    p = tmp_path / "check.js"
    p.write_text((Path(split.__file__).parents[1] / "web/templates/_split.js").read_text() + JS_CHECK)
    got = run_js(p)
    assert got["fails"] == []
    assert all(split.cut(n, a, b) == (t, v) for n, a, b, t, v in got["cuts"])       # the same cut as the server's


def test_without_a_split_it_is_made_as_before_and_an_older_version_does_not_swallow_it(cu, monkeypatch):
    """The flywheel posts no split (app/flywheel/round.py): every settled still, accepted, split by dive (D189)."""
    client, folder = cu
    r = client.post("/p/p/annotate/dataset/run", data={"ds_name": "x"}, follow_redirects=False)
    assert "finish+Clean+up" in r.headers["location"]
    conn, data = typed(client, folder, monkeypatch)
    for f in files(folder):
        state.accept(conn, folder, f, data)
    state.reopen(conn, files(folder)[1])
    from app.export import writers
    assert writers.run(folder, conn)["ok"]
    conn.close()
    assert versions.freeze(folder)["new"]                    # an old-style version, no ID, same content as below
    client.post("/p/p/annotate/dataset/run", data={})
    assert wait_for(lambda: dataset.made(folder.parents[1]), 60)
    assert [v.get("dataset_id") for v in versions.list_versions(folder)] == [None, "s-001"]
    assert len(versions.list_versions(folder)[-1]["frames"]) == 2


def test_the_id_is_taken_when_the_job_freezes(tmp_path):
    p = dataset.job_params(tmp_path, ["a.jpg"], " x ")
    assert p == {"folder": str(tmp_path), "files": ["a.jpg"], "name": "x", "letter": "s"}
    assert dataset.job_params(tmp_path, ["a.jpg"], "s-001")["name"] == ""       # the page fills in the next ID


def test_step_4_counts_follow_review_answers(cu):
    client, folder = cu
    assert "04 Clean up 4 to check" in text_of(client.get("/p/p/annotate/media").text)
    assert "04 Clean up 4 to check" in text_of(client.get("/p/p/annotate/review").text)     # from the cache
    data = classes.read(folder)["data"]["classes"]
    conn = sqlite3.connect(folder / "state.sqlite")
    conn.row_factory = sqlite3.Row
    f = files(folder)[0]
    state.keep(conn, folder, f, [m["mask_id"] for m in state.final(folder, conn, f, data)["objects"]][:1])
    conn.close()
    assert "04 Clean up 3 to check" in text_of(client.get("/p/p/annotate/media").text)


def test_annotate_dataset_export_skips_the_v1_in_use_rule(tmp_path, monkeypatch):
    """QC PR 330: the merged v1 rule (label.in_use: of an OWL-screened video only its OWL frames) must not drop stills
    Annotate sliced; Annotate's Dataset exports every accepted kept still, as its pages count them."""
    import inspect
    import pytest
    from app import db
    from app.annotate import dataset_worker
    from app.export import writers
    from app.stages import label
    from tests.test_export_page import accept_all
    from tests.test_review_page import labeled
    client, folder = labeled(tmp_path)
    accept_all(client)
    monkeypatch.setattr(label, "in_use", lambda folder, conn: (lambda file, video: False))   # nothing "in use"
    class_list = classes.read(folder)["data"]["classes"]
    conn = db.connect(folder / "state.sqlite")
    try:
        with pytest.raises(writers.ExportError):
            writers.build(folder, conn, class_list, tmp_path / "a")
        summary = writers.build(folder, conn, class_list, tmp_path / "b", use_filter=False)
    finally:
        conn.close()
    assert summary and len(json.loads((tmp_path / "b" / "detector_coco.json").read_text())["images"]) == \
        len(writers.accepted_frames(sqlite3.connect(folder / "state.sqlite")))
    assert "use_filter=False" in inspect.getsource(dataset_worker)


def test_a_new_video_of_a_dive_that_was_test_is_test_or_off_only(tmp_path, monkeypatch):
    """D226: whatever way its date is written, and also when the old video is not in the project any more."""
    old, late, wall = ("/v/South Wreck-21-7-30-0946-x-f4.MP4", "/v/South_Wreck_2021-07-30_f9.MP4", "/v/wall-25-10-06-0900-x-a.MP4")
    folder = tmp_path / "projects" / "p"

    def bench(parts):
        monkeypatch.setattr(versions, "list_versions", lambda f: [{"number": 1, "dataset_id": "s-001", "frames": [
            {"file": f"{i}.png", "source": s, "group": s, "split": p} for i, (s, p) in enumerate(parts)]}])
        return split.standing(folder, {"n.png": (late, 0), "w.png": (wall, 0)})["videos"]
    assert bench([(old, "test"), (wall, "train")]) == {late: (2, "Was Test in s-001"), wall: (0, "")}
    assert bench([(old, "train"), (old.replace("f4", "f5"), "test")])[late] == (0, "")        # a dive in two parts locks nothing
