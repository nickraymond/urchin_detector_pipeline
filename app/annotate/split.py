"""Dataset's split (D216; Nick approved the page 2026-12-29 3:52 PM PT): which videos train, validate and test.

What goes in: every mask a person approved (spotcheck.masks "approved", with a class). A still with other masks still on
it goes in too: those places are written down as `ignore_boxes`, so training never learns "nothing here" from them
(D214). Blank scenes a person called blank go in with no mask. Suggested and To check masks stay out.

Whole videos go to one part, so near-identical stills never sit on both sides. Under 3 videos each video is cut by
time. The page (web/templates/_split.js) suggests the parts from the two handles and posts what it shows; `place`
checks it and gives every still its part.

A video that was Test before stays Test or Off, so a score never comes from stills a model trained on: one named in
<data folder>/benchmark.json (Benchmark; app/datasets/benchmark.py), or one whose stills were all Test in this project's frozen datasets. The other way round, a
video that was Train in one is never suggested for Test: Train starts from a model that may have learned from it.

A benchmark.json that can't be read stops Create dataset; a missing one, or a name no project's video has, is a line on
the page."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from app.annotate import phone, spotcheck
from app.datasets import benchmark, versions
from app.export.splits import _when

PARTS = ("train", "valid", "test", "off")
FEW = 3             # fewer videos than this: each one is cut by time
BY_VIDEO, BY_TIME = "video", "time in each video"


class SplitError(ValueError):
    pass


def view(folder: Path, conn, files: list[str], class_list: list[dict]) -> dict:
    """What the page shows and the job needs: {"videos": [{"key", "name", "masks", "bench": 0 | 1 (was Validate) |
    2 (Test or Off only) | 3 (was Train: never suggested for Test), "why" (bench 2: the words beside its name),
    "stills": [{"file", "masks", "was": 0 | 1 (was Test before) | 2 (was Train)}] in time order}], "approved": {still:
    [mask ids]}, "masks" (in the dataset), "left" (masks not in it), "blank" (scenes nobody looked at), "seen" (changes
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
    before: dict[str, dict[str, str]] = {}          # {still: {split: the first dataset it had it in}}
    for v in versions.list_versions(folder):
        for f in v["frames"]:
            before.setdefault(f["file"], {}).setdefault(f["split"], v.get("dataset_id") or f"version {v.get('number', '')}")
    rows = {f: (src or "", ms) for f, src, ms in conn.execute("SELECT file, video, timestamp_ms FROM frames")}
    videos: dict[str, dict] = {}
    for f in sorted(approved, key=lambda f: _when({"file": f, "timestamp_ms": rows[f][1]})):
        key, name = benchmark.source(*rows[f])
        videos.setdefault(key, {"key": key, "name": name, "stills": []})["stills"].append(
            {"file": f, "masks": len(approved[f]), "was": 1 if "test" in before.get(f, ()) else 2 if "train" in before.get(f, ()) else 0})
    named = [v["name"] for v in videos.values()]
    known = benchmark.read(folder.parents[1]) or {"test": {}, "validate": {}}
    for v in videos.values():
        old = [before[s["file"]] for s in v["stills"] if s["file"] in before]
        v["masks"] = sum(s["masks"] for s in v["stills"])
        mark, tested = benchmark.norm(v["name"]) in known["test"], bool(old) and all("test" in o for o in old)
        v["bench"] = (2 if mark or tested else 3 if any("train" in o for o in old)
                      else 1 if benchmark.norm(v["name"]) in known["validate"] or old and all("valid" in o for o in old) else 0)
        v["why"] = "Benchmark" if mark else f"Was Test in {old[0]['test']}" if tested else ""
    for v in videos.values():
        if named.count(v["name"]) > 1:
            v["name"] = f"{Path(v['key']).parent.name}/{v['name']}"
    n = sum(v["masks"] for v in videos.values())
    b = spotcheck.read_blank(folder)
    shown = sorted(videos.values(), key=lambda v: (v["name"], v["key"]))
    seen = hashlib.sha256(json.dumps([shown, sorted(approved.items())], sort_keys=True).encode()).hexdigest()[:16]
    return {"videos": shown, "approved": approved, "masks": n, "seen": seen,
            "left": len(got) - n, "blank": sum(f not in b["blank"] | b["not_blank"] and f not in approved for f in empty)}


def page_data(v: dict) -> list[dict]:
    """The videos as _split.js reads them: k key, n name, m masks, b bench, w why, s [[masks, was], ...]."""
    return [{"k": x["key"], "n": x["name"], "m": x["masks"], "b": x["bench"], "w": x["why"],
             "s": [[s["masks"], s["was"]] for s in x["stills"]]} for x in v["videos"]]


def cut(n: int, a: int, b: int) -> tuple[int, int]:
    """A video of n stills cut at a % and b %: (stills to train, stills to train or validate). Every part gets one
    when there are 3. The same sum is in _split.js."""
    test = min(max(1, (2 * n * (100 - b) + 100) // 200), n - 2) if n >= 3 else 0
    valid = min(max(1, (2 * n * (b - a) + 100) // 200), n - 1 - test) if n >= 2 else 0
    return n - valid - test, n - test


def place(v: dict, posted: str) -> dict:
    """{"grouped_by", "files": {still: [split, group]}} from what the page posted: {"a", "b" (the two handles, %),
    "use": {video key: a part}, "seen"}. A still that was Test before stays Test, unless its video is Off; cut by time, one
    that was Train goes to Validate where the cut says Test."""
    try:
        d = json.loads(posted)
        a, b, use = int(d["a"]), int(d["b"]), dict(d.get("use") or {})
    except (ValueError, KeyError, TypeError):
        raise SplitError("The split could not be read. Reload the page.") from None
    if not 0 < a < b < 100:
        raise SplitError("Each part needs a share.")
    if d.get("seen") != v["seen"]:
        raise SplitError("The masks changed. Look again.")
    by_time = len(v["videos"]) < FEW
    if not by_time and (set(use) != {x["key"] for x in v["videos"]} or not set(use.values()) <= set(PARTS)):
        raise SplitError("The masks changed. Look again.")
    files: dict[str, list[str]] = {}
    for x in v["videos"]:
        part = use.get(x["key"])
        if not by_time and x["bench"] == 2 and part not in ("test", "off"):
            raise SplitError(f"{x['name']} is Test or Off only ({x['why']}).")
        t, val = cut(len(x["stills"]), a, b)
        for i, s in enumerate(x["stills"]):
            p = ("train" if i < t else "valid" if i < val else "test") if by_time else part
            if by_time and x["bench"] == 2 or s["was"] == 1 and p != "off":
                p = "test"
            elif by_time and s["was"] == 2 and p == "test":
                p = "valid"
            if p != "off":
                files[s["file"]] = [p, f"{x['name']} [{p}]" if by_time or s["was"] == 1 and part != "test" else x["name"]]
    have = {p for p, _ in files.values()}
    if not {"train", "valid"} <= have:
        raise SplitError("Train and Validate each need a still.")
    return {"grouped_by": BY_TIME if by_time else BY_VIDEO, "files": files}
