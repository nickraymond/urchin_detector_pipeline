"""Dataset's split (D216; Nick approved the page 2026-12-29 3:52 PM PT): which videos train, validate and test.

What goes in: every mask a person approved (spotcheck.masks "approved", with a class). A still with other masks still on
it goes in too: those places are written down as `ignore_boxes`, so training never learns "nothing here" from them
(D214). Blank scenes a person called blank go in with no mask. Suggested and To check masks stay out.

Whole videos go to one part, so near-identical stills never sit on both sides. The page starts from what Add media chose
(usefor.py, D220), a video cut into stretches there included; without that, under 3 videos each video is cut by time. The
page (web/templates/_split.js) suggests the parts from the two handles and posts what it shows; `place` checks it and gives
every still its part.

A video that was Test before stays Test or Off, so a score never comes from stills a model trained on: one named in
<data folder>/benchmark.json (Benchmark; app/datasets/benchmark.py), one whose stills were all Test in this project's frozen datasets, or a
new one of a dive that was all Test in the newest of them that holds it (D226). The other way round, a
video that was Train in one is never suggested for Test: Train starts from a model that may have learned from it.

A benchmark.json that can't be read stops Create dataset; a missing one, or a name no project's video has, is a line on
the page."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from app.annotate import phone, spotcheck, usefor
from app.datasets import benchmark, versions
from app.export.splits import _when

PARTS = ("train", "valid", "test", "off", "cut")      # cut: by time, in stretches with a gap between (D220)
FEW = 3             # fewer videos than this: each one is cut by time
BY_VIDEO, BY_TIME = "video", "time in each video"


class SplitError(ValueError):
    pass


def standing(folder: Path, rows: dict[str, tuple[str, int | None]]) -> dict:
    """What earlier datasets and benchmark.json say about these stills ({still: (source, ms)}): {"stills": {still: 1 (was
    Test before) | 2 (was Train)}, "videos": {key: (bench, why)} as in `view`, "test" / "validate": benchmark.json's
    names}."""
    folder = Path(folder)
    before: dict[str, dict[str, str]] = {}
    dives: dict[str, tuple[set[str], str]] = {}           # {dive: (its parts, the dataset)}, the newest that holds it
    for v in versions.list_versions(folder):
        named, now = v.get("dataset_id") or f"version {v.get('number', '')}", {}
        alone = {g["group"] for g in v.get("groups", []) if g.get("carried") == "benchmark"}
        for f in v["frames"]:
            before.setdefault(f["file"], {}).setdefault(f["split"], named)
            if f.get("group") not in alone and (d := usefor.dive(f.get("source") or "")):
                now.setdefault(d, set()).add(f["split"])
        dives.update({d: (s, named) for d, s in now.items()})
    known = benchmark.read(folder.parents[1]) or {"test": {}, "validate": {}}
    names: dict[str, str] = {}
    dive: dict[str, str] = {}
    old: dict[str, list[dict]] = {}
    for f, (src, ms) in rows.items():
        key, names[key] = (got := benchmark.source(src, ms))[0], got[1]
        dive[key] = usefor.dive(src)
        if f in before:
            old.setdefault(key, []).append(before[f])
    videos = {}
    for key, name in names.items():
        o = old.get(key, [])
        mark, tested = benchmark.norm(name) in known["test"], bool(o) and all("test" in x for x in o)
        parts, where = dives.get(dive[key], (set(), "")) if not o else (set(), "")
        if tested:
            where = o[0]["test"]
        tested = tested or parts == {"test"}
        videos[key] = (2 if mark or tested else 3 if any("train" in x for x in o)
                       else 1 if benchmark.norm(name) in known["validate"] or o and all("valid" in x for x in o) else 0,
                       "Benchmark" if mark else f"Was Test in {where}" if tested else "")
    return {"stills": {f: 1 if "test" in x else 2 for f, x in before.items() if "test" in x or "train" in x},
            "videos": videos, "test": known["test"], "validate": known["validate"]}


def view(folder: Path, conn, files: list[str], class_list: list[dict]) -> dict:
    """What the page shows and the job needs: {"videos": [{"key", "name", "masks", "bench": 0 | 1 (was Validate) |
    2 (Test or Off only) | 3 (was Train: never suggested for Test), "why" (bench 2: the words beside its name),
    "stills": [{"file", "masks", "was": 0 | 1 (was Test before) | 2 (was Train), "at": its seconds or place}] in time
    order, "dive", "video": it is one, "length" (seconds, or stills), "mark": its part from Add media or None}], "from":
    {"a", "b"} (Add media's slider), "approved": {still: [mask ids]}, "masks" (in the dataset), "left" (masks not in it), "blank" (scenes nobody looked at), "seen" (changes
    with anything above, so a page left open is noticed)}."""
    folder = Path(folder)
    got, empty = spotcheck.masks(folder, conn, files, class_list)
    fix = {*phone.to_fix(folder, conn), *spotcheck.to_fix(folder, conn, files)}
    looked = spotcheck.read_blank(folder)["blank"]
    accepted = {r[0] for r in conn.execute("SELECT frame FROM frame_review WHERE accepted = 1")} - spotcheck.unseen(conn)
    approved: dict[str, list[int]] = {f: [] for f in empty if (f in looked or f in accepted) and f not in fix}
    for m in got:
        if m["kind"] == "approved" and m["class_id"] is not None and m["file"] not in fix:
            approved.setdefault(m["file"], []).append(m["mask"])
    rows = {f: (src or "", ms) for f, src, ms in conn.execute("SELECT file, video, timestamp_ms FROM frames")}
    was, at, chosen = standing(folder, {f: rows[f] for f in approved}), usefor.places(conn), usefor.read(folder)
    long = {p: float(d or 0) for p, d in conn.execute("SELECT path, duration_s FROM videos")}
    many: dict[str, int] = {}
    for src, ms in rows.values():
        k = benchmark.source(src, ms)[0]
        many[k] = many.get(k, 0) + 1
    videos: dict[str, dict] = {}
    for f in sorted(approved, key=lambda f: _when({"file": f, "timestamp_ms": rows[f][1]})):
        key, name = benchmark.source(*rows[f])
        video = rows[f][1] is not None
        videos.setdefault(key, {"key": key, "name": name, "dive": usefor.dive(rows[f][0]) or key, "video": video,
                                "length": long.get(key, 0.0) if video else many[key], "mark": chosen["videos"].get(key),
                                "stills": []})["stills"].append(
            {"file": f, "masks": len(approved[f]), "was": was["stills"].get(f, 0), "at": at[f]})
    named = [v["name"] for v in videos.values()]
    for v in videos.values():
        v["masks"] = sum(s["masks"] for s in v["stills"])
        v["bench"], v["why"] = was["videos"][v["key"]]
        v["length"] = max(v["length"], v["stills"][-1]["at"] + 1)
    for v in videos.values():
        if named.count(v["name"]) > 1:
            v["name"] = f"{Path(v['key']).parent.name}/{v['name']}"
    n = sum(v["masks"] for v in videos.values())
    b = spotcheck.read_blank(folder)
    shown = sorted(videos.values(), key=lambda v: (v["name"], v["key"]))
    said = [[{k: x for k, x in v.items() if k != "mark"} for v in shown], sorted(approved.items())]
    seen = hashlib.sha256(json.dumps(said, sort_keys=True).encode()).hexdigest()[:16]
    return {"videos": shown, "from": {"a": chosen["a"], "b": chosen["b"]}, "approved": approved, "masks": n, "seen": seen,
            "left": len(got) - n, "blank": sum(f not in b["blank"] | b["not_blank"] and f not in approved for f in empty)}


def page_data(v: dict) -> list[dict]:
    """The videos as _split.js reads them: k key, n name, m masks, b bench, w why, s [[masks, was], ...], d dive, v is a
    video, l length, t [[0, seconds or place], ...] per still, u / c / hand: the part and the stretches from Add media."""
    return [{"k": x["key"], "n": x["name"], "m": x["masks"], "b": x["bench"], "w": x["why"],
             "s": [[s["masks"], s["was"]] for s in x["stills"]], "d": x["dive"], "v": x["video"], "l": x["length"],
             "t": [[0, s["at"]] for s in x["stills"]],
             **({"u": x["mark"]["use"], "c": x["mark"].get("cut"), "hand": x["mark"]["hand"]} if x["mark"] else {})}
            for x in v["videos"]]


def cut(n: int, a: int, b: int) -> tuple[int, int]:
    """A video of n stills cut at a % and b %: (stills to train, stills to train or validate). Every part gets one
    when there are 3. The same sum is in _split.js."""
    test = min(max(1, (2 * n * (100 - b) + 100) // 200), n - 2) if n >= 3 else 0
    valid = min(max(1, (2 * n * (b - a) + 100) // 200), n - 1 - test) if n >= 2 else 0
    return n - valid - test, n - test


def place(v: dict, posted: str) -> dict:
    """{"grouped_by", "files": {still: [split, group]}} from what the page posted: {"a", "b" (the two handles, %),
    "use": {video key: a part}, "cuts": {video key: its stretches (usefor.stretches), when its part is "cut"}, "seen"}. No
    "use" with under 3 videos: each is cut by time. A still that was Test before stays Test, unless its video is Off; cut by time, one
    that was Train goes to Validate where the cut says Test."""
    try:
        d = json.loads(posted)
        a, b, use, cuts = int(d["a"]), int(d["b"]), dict(d.get("use") or {}), dict(d.get("cuts") or {})
    except (ValueError, KeyError, TypeError):
        raise SplitError("The split could not be read. Reload the page.") from None
    if not 0 < a < b < 100:
        raise SplitError("Each part needs a share.")
    if d.get("seen") != v["seen"]:
        raise SplitError("The masks changed. Look again.")
    by_time = len(v["videos"]) < FEW and not use
    if not by_time and (set(use) != {x["key"] for x in v["videos"]} or not set(use.values()) <= set(PARTS)):
        raise SplitError("The masks changed. Look again.")
    files: dict[str, list[str]] = {}
    for x in v["videos"]:
        part = use.get(x["key"])
        if not by_time and x["bench"] == 2 and part not in ("test", "off"):
            raise SplitError(f"{x['name']} is Test or Off only ({x['why']}).")
        t, val = cut(len(x["stills"]), a, b)
        try:
            strips = usefor.stretches(cuts.get(x["key"])) if part == "cut" else None
        except usefor.UseError as e:
            raise SplitError(str(e)) from None
        for i, s in enumerate(x["stills"]):
            p = ("train" if i < t else "valid" if i < val else "test") if by_time else part
            if strips:
                p = usefor.part_at(strips, s["at"])
            if by_time and x["bench"] == 2 or s["was"] == 1 and p != "off":
                p = "test"
            elif (by_time or strips) and s["was"] == 2 and p == "test":
                p = "valid"
            if p != "off":
                files[s["file"]] = [p, f"{x['name']} [{p}]" if by_time or strips or s["was"] == 1 and part != "test" else x["name"]]
    have = {p for p, _ in files.values()}
    if not {"train", "valid"} <= have:
        raise SplitError("Train and Validate each need a still.")
    return {"grouped_by": BY_TIME if by_time else BY_VIDEO, "files": files}
