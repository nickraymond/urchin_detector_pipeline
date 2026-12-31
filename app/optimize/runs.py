"""Optimize's runs (D221): what can be tried, one queued run over the ticked types and sizes, its results, the picks.

`<project>/optimize/runs/<number>/`: run.json (what was asked), <model id>.jsonl (one line per scored still, so a stopped
job carries on), results_<type>.json (written when a type's sizes are all scored) and picks.json (the runs ticked for
Deploy). `<data folder>/optimize_speed.json` keeps how long this laptop took, for the next estimate."""

from __future__ import annotations

import functools
import hashlib
import json
import math
import os
import re
import statistics
from collections import Counter
from datetime import datetime
from itertools import zip_longest
from pathlib import Path

from app.datasets import correct, loaders, versions
from app.fit import convert, trained
from app.jobctl import JobError, Kind
from app.modeldefs import ModelDefError
from app.optimize import around
from app.optimize import settings as st
from app.studio import deploy
from app.train import models

KIND = "optimize"
TITLES = {"detector": "Detector", "instance": "Segmenter"}
MOST_STILLS, FEWEST_STILLS, FEWEST_ANIMALS = 60, 10, 30
ACTIVE = ("scheduled", "queued", "running", "pausing", "paused", "interrupted")
PREDICTOR_HOOK: str | None = None      # tests and the review copy: "module:Class", a stand-in for the 8-bit model
# Until this laptop has run each once: seconds a window as Nick's laptop took on 2026-12-30 (D224), and for the segmenter's
# Nano and Tiny, not run yet, the detector's times its Small over the detector's Small
GUESS = {"int8_s": 369.0, "detector/Nano": .0017, "detector/Tiny": .0034, "detector/Small": .0049,
         "instance/Nano": .0025, "instance/Tiny": .005, "instance/Small": .0072,
         "film_s": 6.0}                # reading the seconds of video around a still, not timed yet
LONGER = 1.5                           # after recording: a near tie may take this many times the best run's wait


class RunError(ValueError):
    """The run cannot start as asked; the message says why."""


def write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(data))
    os.replace(tmp, path)


def read(path: Path, other=None):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return other


def speeds(data_dir: Path) -> dict:
    had = read(Path(data_dir) / "optimize_speed.json", {})
    return {**GUESS, **{k: v for k, v in (had if isinstance(had, dict) else {}).items() if k in GUESS and type(v) is float and v > 0}}


def note_speed(data_dir: Path, key: str, seconds: float) -> None:
    p = Path(data_dir) / "optimize_speed.json"
    had = read(p, {})
    write(p, {**(had if isinstance(had, dict) else {}), key: round(float(seconds), 6)})


# ---- what can be tried

def _spread(samples: list[dict], source: dict[str, str]) -> list[dict]:
    """At most MOST_STILLS stills, as even over the videos, and over each video's length, as they allow."""
    by = {}
    for s in sorted(samples, key=lambda s: s["file"]):
        by.setdefault(source.get(s["file"], ""), []).append(s)
    if len(samples) <= MOST_STILLS:
        return [s for v in by.values() for s in v]
    room = dict.fromkeys(by, 0)
    turns = [k for turn in zip_longest(*([k] * len(v) for k, v in by.items())) for k in turn if k is not None]
    for k in turns[:MOST_STILLS]:
        room[k] += 1
    return [v[int((i + .5) * len(v) / room[k])] for k, v in by.items() for i in range(room[k])]


@functools.lru_cache(maxsize=64)
def _stills(folder: str, number: int, ids: tuple, split: str, mtime: float) -> dict:
    samples = loaders.detector_samples(Path(folder), number, split, ids)["samples"]
    whole = loaders.run_frames(samples, list(ids))[0]                    # every class fully checked: a miss is a miss
    source = {f["file"]: f.get("source") or "" for f in loaders.load(Path(folder), number)[0]["frames"]}
    used = _spread(whole, source)
    return {"samples": used, "videos": len({source.get(s["file"], "") for s in used}),
            "animals": dict(Counter(b[0] for s in used for b in s["boxes"])),
            "side": int(statistics.median(max(s["width"], s["height"]) for s in used)) if used else 0}


def stills(folder: Path, number: int, ids, split: str) -> dict:
    """The stills a run scores: {"samples", "videos", "animals" per class id, "side" their usual long side, px}."""
    p = versions.root(folder) / f"v{int(number)}" / "manifest.json"
    return _stills(str(folder), int(number), tuple(ids), split, p.stat().st_mtime)


def _day(iso: str) -> str:
    try:
        d = datetime.fromisoformat(iso)
        return f"{d:%b} {d.day}"
    except (TypeError, ValueError):
        return ""


def mask(factors) -> int:
    return sum(1 << i for i, f in enumerate(st.FACTORS) if f in factors)


def filmed(folder: Path, number: int, ids, split: str) -> list[dict]:
    """Of those stills the ones to count around (around.py); none when too few come from a video that can be read: then
    the stills alone decide."""
    got = around.filmed(folder, number, stills(folder, number, ids, split)["samples"])
    return got if len(got) >= FEWEST_STILLS or split == "test" else []


@functools.lru_cache(maxsize=64)
def _works(side: int) -> tuple[tuple[int, int], ...]:
    """Windows the laptop runs per still, and per look around it, for every choice of factors (bit i = FACTORS[i])."""
    grids = [st.grid(side, [f for i, f in enumerate(st.FACTORS) if m >> i & 1]) for m in range(16)]
    return tuple((st.work(g), st.few_work(g)) for g in grids)


def choices(folder: Path, rows: list[dict], data_dir: Path) -> list[dict]:
    """Per type its dataset versions, newest first, with the trained sizes of each: what the page offers. `rows` are the
    Models rows; of two models of one type, size and version the newest counts. A size with "from" was trained on that
    older version, which taught the same (D245); the newest version without a model has no "sizes". A model trained on outside data has no
    stills of this project to be scored on."""
    made = {m["number"]: m for m in versions.list_versions(folder)}
    speed, out = speeds(data_dir), []
    for kind, title in TITLES.items():
        by: dict[int, dict] = {}
        for r in rows:                                                    # newest first
            if r["kind"] != kind or not r.get("deployable") or r["arch_size"] not in st.SIZES:
                continue
            try:
                t = models.read_recipe(models.root(folder) / r["id"]).get("train") or {}
                number = int((t.get("dataset") or {}).get("version"))
            except (models.ModelError, TypeError, ValueError):
                continue
            if t.get("data") == "outside" or number not in made:
                continue
            by.setdefault(number, {}).setdefault(r["arch_size"], {
                "id": r["id"], "code": r["code"], "classes": [int(c) for c in t.get("class_ids") or []],
                "ready": convert.int8_ready(int8_file(folder, r["id"]).parents[1])})
        for number in sorted(made):                  # D245: corrected Validate and Test stills need no new training
            before = made.get((made[number].get("corrected_from") or {}).get("number"))
            if before and by.get(before["number"]) and correct.same_lessons(folder, before, made[number]):
                for size, s in by[before["number"]].items():
                    by.setdefault(number, {}).setdefault(size, {"from": before.get("dataset_id") or f"Dataset {before['number']:03d}", **s})
        got = []
        for number in sorted(by, reverse=True):
            m, names = made[number], {c["id"]: c["name"] for c in made[number]["classes"]}
            ids = sorted({c for s in by[number].values() for c in s["classes"]})
            try:
                v = stills(folder, number, ids, "valid")
                tested = stills(folder, number, ids, "test")
                films = len(filmed(folder, number, ids, "valid"))
            except (loaders.DatasetError, OSError):
                continue
            most = max(v["animals"].items(), key=lambda kv: kv[1], default=(ids[0] if ids else 0, 0))
            short = ""
            if len(v["samples"]) < FEWEST_STILLS:
                n = len(v["samples"])
                short = f"Validate has {n or 'no'} still{'' if n == 1 else 's'}. It needs {FEWEST_STILLS}."
            elif most[1] < FEWEST_ANIMALS:
                name = str(names.get(most[0], "animal"))
                short = f"Validate has {most[1] or 'no'} {name}{'' if most[1] == 1 else 's'}. It needs {FEWEST_ANIMALS}."
            got.append({"number": number, "name": m.get("dataset_id") or f"Dataset {number:03d}", "day": _day(m.get("created", "")),
                        "sizes": by[number], "stills": len(v["samples"]), "videos": v["videos"],
                        "test_videos": tested["videos"], "short": short, "side": v["side"],
                        "films": films, "work": list(_works(v["side"])) if v["side"] else []})
        top = max(made, default=0)
        if got and top not in by:                    # the newest dataset comes first also when no model is trained on it: the page says so
            got.insert(0, {"number": top, "name": made[top].get("dataset_id") or f"Dataset {top:03d}", "day": _day(made[top].get("created", "")),
                           "sizes": {}, "stills": 0, "videos": 0, "test_videos": 0, "short": "", "side": 0, "films": 0, "work": []})
        out.append({"type": kind, "title": title, "versions": got, "int8": speed["int8_s"], "film": speed["film_s"], "looks": around.LOOKS,
                    "second": {s: speed[f"{kind}/{s}"] for s in st.SIZES}})
    return out


def int8_file(folder: Path, model_id: str) -> Path:
    try:
        return convert.int8_path(trained.fit_folder(models.root(folder) / model_id, deploy.arch(folder, model_id)))
    except (JobError, models.ModelError, ModelDefError):
        return Path(folder) / "no such file"


# ---- one run

def root(folder: Path) -> Path:
    return Path(folder) / "optimize" / "runs"


def numbers(folder: Path) -> list[int]:
    top = root(folder)
    return sorted((int(p.name) for p in top.iterdir() if re.fullmatch(r"\d{3,}", p.name) and (p / "run.json").is_file())
                  if top.is_dir() else [], reverse=True)


def rdir(folder: Path, number: int) -> Path:
    return root(folder) / f"{int(number):03d}"


def busy(jc, folder: Path) -> dict | None:
    """The project's Optimize job that has not ended."""
    return next((j for j in jc.list() if j["kind"] == KIND and j.get("project") == str(folder) and j["state"] in ACTIVE), None)


def start(cfg, jc, folder: Path, groups: list[dict], asked: dict) -> int:
    """Check what the page asked for ({"moving", "types": {type: {"version", "sizes", "factors"}}}), write run.json and
    queue the job; the run's number."""
    if busy(jc, folder):
        raise RunError("Optimize is running. Stop it first.")
    parts, moving = [], asked.get("moving")
    wanted = asked.get("types")
    if type(moving) is not bool or not isinstance(wanted, dict):
        raise RunError("The run could not be read. Reload the page.")
    for g in groups:
        w = wanted.get(g["type"])
        if not w:
            continue
        v = next((v for v in g["versions"] if isinstance(w, dict) and v["number"] == w.get("version")), None)
        if v and not all(isinstance(w.get(k), list) for k in ("sizes", "factors")):
            v = None
        sizes = [s for s in st.SIZES if v and s in w["sizes"] and s in v["sizes"]]
        factors = [f for f in st.FACTORS if v and f in w["factors"]]
        if not v or not sizes or not factors:
            raise RunError("The run could not be read. Reload the page.")
        if v["short"]:
            raise RunError(v["short"])
        settings = st.grid(v["side"], factors)
        ids = sorted({c for s in sizes for c in v["sizes"][s]["classes"]})
        parts.append({"type": g["type"], "version": v["number"], "name": v["name"], "factors": factors, "side": v["side"],
                      "settings": settings, "classes": ids, "stills": v["stills"], "videos": v["videos"],
                      "test_videos": v["test_videos"], "films": v["films"], "work": st.work(settings), "few_work": st.few_work(settings),
                      "models": [{"size": s, "id": v["sizes"][s]["id"], "code": v["sizes"][s]["code"],
                                  "classes": v["sizes"][s]["classes"],
                                  "build": None if PREDICTOR_HOOK else trained.params(
                                      folder, v["sizes"][s]["id"], deploy.PX, "n6", cfg.tools_dir, cfg.outside_data_dir,
                                      fit=cfg.fit)} for s in sizes]})
    if not parts:
        raise RunError("Tick a model.")
    if not PREDICTOR_HOOK and not (Path(cfg.tools_dir) / "convert-venv" / "bin" / "python").is_file():
        raise RunError("The 8-bit tools are not set up. Set them up on What runs where.")
    number = (numbers(folder) or [0])[0] + 1
    d = rdir(folder, number)
    run = {"number": number, "created": datetime.now().isoformat(timespec="seconds"), "device": "n6", "moving": moving,
           "method": around.METHOD,
           "types": parts, "offered": {g["type"]: {"version": v["number"], "sizes": sorted(v["sizes"])}
                                       for g in groups for v in g["versions"][:1]}}
    for t in parts:
        for m in t["models"]:
            _carry(folder, d, t, m, moving)
    write(d / "run.json", run)
    try:
        run["job"] = int(jc.submit(KIND, {"folder": str(folder), "data_dir": str(cfg.data_dir), "run": number,
                                      "predictor_hook": PREDICTOR_HOOK}, project=str(folder)))
    except Exception:
        (d / "run.json").unlink(missing_ok=True)
        raise
    write(d / "run.json", run)
    return number


def _carry(folder: Path, d: Path, t: dict, m: dict, now_moving: bool) -> None:
    """What an earlier run already scored for this model with these settings is not run again (a stopped run, or one with
    the camera changed from Moving to Fixed). Counts on video are taken over only when they were counted the same way."""
    if m["build"] and convert.int8_damaged_path(m["build"]["folder"]).is_file():      # scored again with its new file
        return
    want, now = {s["key"] for s in t["settings"]}, int8_sum(m)
    for number in numbers(folder):
        with_ = (read(rdir(folder, number) / "int8.json", {}) or {}).get(m["id"])
        if with_ and with_ != now:               # scored with another 8-bit file, since made again or about to be
            continue
        old = read(rdir(folder, number) / "run.json") or {}
        for o in old.get("types", []):
            if (o["type"], o["version"], o["side"]) == (t["type"], t["version"], t["side"]) \
                    and want <= {s["key"] for s in o["settings"]} \
                    and any(x["id"] == m["id"] and x["classes"] == m["classes"] for x in o["models"]):
                have = lines(rdir(folder, number), m["id"])
                if have:
                    d.mkdir(parents=True, exist_ok=True)
                    (d / f'{m["id"]}.jsonl').write_text("".join(json.dumps(x) + "\n" for x in have))
                    if t.get("films") == o.get("films") and old.get("method") == around.METHOD and (old["moving"], want) == (now_moving, {s["key"] for s in o["settings"]}):
                        for x in lines(rdir(folder, number), f'{m["id"]}_film'):
                            add(d, f'{m["id"]}_film', x)
                    if with_:
                        note_int8(d, m["id"], with_)
                    return


def count_afresh(d: Path, run: dict) -> None:
    """A run that was stopped before an update of the app and goes on after it: video counts made another way go."""
    if run.get("method") != around.METHOD:
        for t in run["types"]:
            for m in t["models"]:
                (d / f'{m["id"]}_film.jsonl').unlink(missing_ok=True)
            if t.get("films"):                                          # else the type counts as finished and keeps its old result
                (d / f'results_{t["type"]}.json').unlink(missing_ok=True)
        run["method"] = around.METHOD
        write(d / "run.json", run)


def int8_sum(m: dict) -> str:
    """What the model's 8-bit file holds, as a checksum; "" without one."""
    f = convert.int8_path(m["build"]["folder"]) if m["build"] else None
    return hashlib.sha256(f.read_bytes()).hexdigest() if f and f.is_file() else ""


def note_int8(d: Path, model_id: str, sum_: str) -> None:
    """Remember which 8-bit file a run's stills are scored with. Runs from before 2026-12-30 have no note."""
    write(d / "int8.json", {**(read(d / "int8.json", {}) or {}), model_id: sum_})


def lines(d: Path, model_id: str) -> list[dict]:
    """A model's scored stills; a line cut short by a crash is dropped."""
    out = {}
    try:
        for x in (d / f"{model_id}.jsonl").read_text().splitlines():
            try:
                got = json.loads(x)
                out[got["file"]] = got
            except (ValueError, KeyError, TypeError):
                continue
    except OSError:
        pass
    return list(out.values())


def add(d: Path, name: str, line: dict) -> None:
    with open(d / f"{name}.jsonl", "a") as f:
        f.write(json.dumps(line) + "\n")


def _scored(d: Path, model_id: str) -> int:
    try:
        with open(d / f"{model_id}.jsonl", "rb") as f:
            return sum(1 for _ in f)
    except OSError:
        return 0


def progress(d: Path, run: dict, speed: dict) -> tuple[list[dict], float]:
    """Each model's bar, and the seconds left by this laptop's own pace: what is done is counted from the files."""
    bars, left, failed = [], 0.0, read(d / "failed.json", {}) or {}
    for t in run["types"]:
        for m in t["models"]:
            n, bad = min(_scored(d, m["id"]), t["stills"]), m["id"] in failed
            films = t.get("films", 0)
            seen, window = min(_scored(d, f'{m["id"]}_film'), films) if films else 0, speed[f'{t["type"]}/{m["size"]}']
            each, film = t["work"] * window, speed["film_s"] + around.LOOKS * t.get("few_work", 0) * window
            first = speed["int8_s"] if m["build"] and not n and not convert.int8_ready(m["build"]["folder"]) else 0
            whole = (speed["int8_s"] if m["build"] else 0) + each * t["stills"] + film * films
            rest = 0 if bad else first + each * (t["stills"] - n) + film * (films - seen)
            left += rest
            pct = 100 if n >= t["stills"] and seen >= films else min(99, int(100 * (1 - rest / whole))) if whole else 0
            bars.append({"type": t["type"], "size": m["size"], "pct": 0 if bad else pct, "failed": bad})
    return bars, left


def progress_items(params: dict) -> tuple[int, int]:
    d = rdir(Path(params["folder"]), params["run"])
    run = read(d / "run.json") or {"types": []}
    parts = [(_scored(d, name), n) for t in run["types"] for m in t["models"]
             for name, n in ((m["id"], t["stills"]), (f'{m["id"]}_film', t.get("films", 0)))]
    return sum(min(n, of) for n, of in parts), sum(of for _, of in parts)


# ---- results

def tally(got: list[dict], key: str, c: str, limit: float) -> tuple[int, int, int]:
    """(animals, how many were found, wrong detections) of one setting and class over the stills."""
    n = hit = bad = 0
    for x in got:
        n += x["n"].get(c, 0)
        for score, ok in (x["s"].get(key) or {}).get(c, []):
            if score >= limit:
                hit, bad = hit + ok, bad + (not ok)
    return n, hit, bad


def shares(got: list[dict], key: str, c: str, limit: float) -> tuple[float | None, float | None]:
    """(found of the animals, wrong of the detections); None without any."""
    n, hit, bad = tally(got, key, c, limit)
    return (hit / n if n else None), (bad / (hit + bad) if hit + bad else None)


def an_animal(got: list[dict], key: str, c: str, limit: float) -> tuple[float | None, float | None]:
    """(found, wrong detections), both per animal there, as st.net takes them: the share of the detections no longer says
    how many were wrong when none was right."""
    n, hit, bad = tally(got, key, c, limit)
    return (hit / n, bad / n) if n else (None, None)


def _mean(per: dict, share) -> float:
    """The mean over the classes that Validate has animals of."""
    vals = [share(f, w or 0.0) for f, w in per.values() if f is not None]
    return sum(vals) / len(vals) if vals else 0.0


def counted_shares(v: list[int]) -> tuple[float | None, float | None]:
    """[animals, found, wrong, twice] as shares() gives the stills': found of the animals, wrong of the IDs."""
    n, found, wrong, _twice = v
    return (found / n if n else None), (wrong / (found + wrong) if found + wrong else None)


def of_use(r: dict, k: int) -> dict:
    """A run's {class: (found, wrong)} live (0) or after a recording (1): as counted on video when it was."""
    c = (r.get("count") or {}).get(("live", "after")[k])
    return {i: counted_shares(v) for i, v in c.items()} if c else r["per"]


def _finds(r: dict, k: int) -> bool:
    return any(f for f, _ in of_use(r, k).values())


def noise(animals: dict, per: dict, share) -> float:
    """How far a run's score can be off by chance: its fall when every class's found share is one standard error lower,
    by the number of animals there ({class: n}). (n + 2) and (+ 1): all or none found is not certainty either."""
    falls = []
    for c, (found, wrong) in per.items():
        if found is not None:
            n = animals[c]
            p = (found * n + 1) / (n + 2)
            low = max(0.0, found - math.sqrt(p * (1 - p) / n))
            falls.append(share(found, wrong or 0.0) - share(low, wrong or 0.0))
    return math.sqrt(sum(f * f for f in falls)) / len(falls) if falls else 0.0


def best_first(rows: list[dict], order: list[int], k: int) -> list[int]:
    """The order by score, with the pick on top. A recording that costs video frames (st.slow) is picked only when it beats
    every other by more than the noise. Of the runs within noise of the best: one whose speed was timed on the camera (live
    only: afterwards none was), then the larger recording, then the fewest wrong; the better score names what is still a
    tie. Afterwards a run that takes much longer than the best is no tie."""
    def close(of: list[int]) -> list[int]:
        best = rows[of[0]]
        return [i for i in of if _finds(rows[i], k) == _finds(best, k) and rows[i]["rank"][k] >= best["rank"][k] - best["noise"][k]
                and (not k or rows[i]["wait"] <= best["wait"] * LONGER)]

    def wrong(r: dict) -> float:
        w = [w or 0.0 for f, w in of_use(r, k).values() if f is not None]
        return sum(w) / len(w) if w else 0.0
    if not order:
        return order
    quick = [i for i in order if not st.slow(rows[i]["res"])]
    top = rows[order[0]]
    near = close(quick if quick and _finds(rows[quick[0]], k) == _finds(top, k)
                 and rows[quick[0]]["rank"][k] >= top["rank"][k] - top["noise"][k] else order)
    pick = max(near, key=lambda i: (not k and not rows[i]["about"], rows[i]["res"], -round(wrong(rows[i]), 4)))
    return [pick] + [i for i in order if i != pick]


def limit_of(got: list[dict], key: str, classes: list[int]) -> float:
    """A model's own score limit: where found and right are best together with the usual setting, the same for all of the
    model's runs. Models of different sizes score the same animal differently, so one limit for all would favour a size."""
    best = (-1.0, 0.0)
    for i in range(5, 81):
        t = i / 100
        best = max(best, (round(_mean({c: shares(got, key, str(c), t) for c in classes}, st.f1), 6), t))
    return best[1]


def matter(rows: list[dict], settings: dict, factors: list[str], score: int) -> list[list]:
    """[[factor, 1 little .. 3 most]], most first: how far the runs' mean score moves over a factor's levels, within a
    model size. A factor with one level had nothing to try."""
    field, moved = dict(zip(st.FACTORS, ("res", "shrink", "over", "second"))), []
    for f in factors:
        spans = []
        for size in {r["size"] for r in rows}:
            by: dict = {}
            for r in rows:
                if r["size"] == size:
                    by.setdefault(settings[r["key"]][field[f]], []).append(r["stills"][score])
            means = [sum(v) / len(v) for v in by.values()]
            if len(means) > 1:
                spans.append(max(means) - min(means))
        if spans:
            moved.append((sum(spans) / len(spans), f))
    top = max((m for m, _ in moved), default=0)
    return [[f, 1 if top < .01 or m < top / 2 else 3 if m == top else 2] for m, f in sorted(moved, key=lambda x: -x[0])]


def scored(d: Path, run: dict, t: dict, m: dict) -> tuple[list[dict], float]:
    """(a model's runs by its stills, its score limit); no runs without stills."""
    got, rows = lines(d, m["id"]), []
    if not got:
        return [], 0.0
    limit = limit_of(got, st.base(t["settings"])["key"], m["classes"])
    animals = {c: sum(x["n"].get(str(c), 0) for x in got) for c in m["classes"]}
    for s in t["settings"]:
        per = {c: shares(got, s["key"], str(c), limit) for c in m["classes"]}
        a_second, about = st.pace(t["type"], m["size"], s, run["moving"])
        each = {c: an_animal(got, s["key"], str(c), limit) for c in m["classes"]}
        live = lambda f, w, a=a_second: st.f1(st.counted(f, a), w)                          # noqa: E731
        rank = [round(v, 4) for v in (_mean(per, live), _mean(each, st.net))]
        rows.append({"size": m["size"], "model": m["id"], "key": s["key"], "res": s["res"], "shrink": s["shrink"],
                     "windows": s["windows"], "second": s["second"],
                     "per": {str(c): [None if v is None else round(v, 4) for v in p] for c, p in per.items()},
                     "pace": round(a_second, 2), "about": about,
                     "wait": round(st.wait(t["type"], m["size"], s, run["moving"]), 1), "rank": rank, "stills": rank,
                     "noise": [round(noise(animals, per, u), 4) for u in (live, st.net_of_share)]})
    return rows, limit


def in_order(rows: list[dict], k: int, of: list[int] | None = None) -> list[int]:
    """The runs (all, or those in `of`) best first, live (0) or after a recording (1)."""
    of = range(len(rows)) if of is None else of
    if k:
        order = sorted(of, key=lambda i: (not _finds(rows[i], 1), -rows[i]["rank"][1], rows[i]["wait"]))
    else:
        order = sorted(of, key=lambda i: (-rows[i]["rank"][0], rows[i]["windows"]))
    return best_first(rows, order, k)


def few(rows: list[dict]) -> dict[str, list[str]]:
    """{"live" / "after": the keys of a model's best few settings by its stills}: the ones counted on video."""
    return {use: [rows[i]["key"] for i in in_order(rows, k)[:st.FEW]] for k, use in enumerate(("live", "after"))}


def count(rows: list[dict], films: list[dict]) -> None:
    """Give the runs of one model that were counted on video their counts, {"live" / "after": {class: [animals, found, wrong,
    twice]}}, and the rank and noise these say. Counted at the camera's own pace, so live nothing is left to work out."""
    used = [x for x in films if x.get("count")]
    for r in rows:
        r["count"] = {}
        for k, use in enumerate(("live", "after")):
            if not used or not all(r["key"] in x["count"][use] for x in used):
                continue
            r["count"][use] = c = around.together(used, use, r["key"])
            per, each = of_use(r, k), {i: (v[1] / v[0], v[2] / v[0]) if v[0] else (None, None) for i, v in c.items()}
            r["rank"], r["noise"] = [*r["rank"]], [*r["noise"]]
            r["rank"][k] = round(_mean(each, st.net) if k else _mean(per, st.f1), 4)
            r["noise"][k] = round(noise({i: v[0] for i, v in c.items()}, per, st.net_of_share if k else st.f1), 4)


def results(d: Path, run: dict, t: dict, failed: dict) -> dict:
    """Every run of one type with its scores and speeds, best first per use; the Test scores are added by the worker. The
    runs counted on video come first, unless too few stills could be counted around."""
    settings, rows, limits, seen = {s["key"]: s for s in t["settings"]}, [], {}, []
    for m in t["models"]:
        mine, limit = scored(d, run, t, m) if m["id"] not in failed else ([], 0.0)
        if mine:
            limits[m["size"]] = limit
            seen.append((mine, lines(d, f'{m["id"]}_film') if t.get("films") else []))
            rows += mine
    used = [sum(1 for x in films if x.get("count")) for _, films in seen]
    counted = bool(used) and min(used) >= FEWEST_STILLS
    if counted:
        for mine, films in seen:
            count(mine, films)
    order = []
    for k, use in enumerate(("live", "after")):
        first = [i for i, r in enumerate(rows) if counted and use in r["count"]]
        rest = [i for i in range(len(rows)) if i not in set(first)]
        order.append(in_order(rows, k, first) + (sorted(rest, key=lambda i, k=k: -rows[i]["rank"][k]) if counted else in_order(rows, k, rest)))
    return {"type": t["type"], "rows": rows, "live": order[0], "after": order[1], "limits": limits, "classes": t["classes"],
            "videos": t["videos"], "test_videos": 0, "test": None, "counted": counted, "used": min(used) if counted else 0,
            "stills": t.get("stills", 0),
            "matter": [matter(rows, settings, t["factors"], k) for k in (0, 1)]}


# ---- what the page shows

def finished(d: Path, kind: str) -> dict | None:
    """A type's results; runs made before D241 may promise more looks a second live than the camera makes."""
    got = read(d / f"results_{kind}.json")
    for r in (got or {}).get("rows", ()):
        r["pace"] = min(r["pace"], st.LOOKS_A_SECOND)
    return got


def classes(folder: Path, number: int, ids: list[int]) -> list[dict]:
    from app.sam import classes as sam_classes
    try:
        named = {c["id"]: c["name"] for c in loaders.load(folder, number)[0]["classes"]}
    except loaders.DatasetError:
        named = {}
    data = sam_classes.read(folder)["data"] or {}
    color = {c["name"]: c.get("color") for c in data.get("classes") or []}
    out = []
    for i, c in enumerate(ids):
        name = str(named.get(c, f"Class {c}"))
        out.append({"id": str(c), "name": name[:1].upper() + name[1:],
                    "color": color.get(name) or ("#e0218a", "#7c3aed", "#f59e0b", "#0b949e")[i % 4]})
    return out


def ticks(folder: Path, d: Path, done: dict[str, dict]) -> dict[str, bool]:
    """run key -> ticked. Until a person ticks: the best of each use, as long as their models fit on the board together."""
    from app.fit import n6, table
    room, held, out = n6.MODEL_AREA_BYTES - table.VENDOR_BYTES["n6"], set(), {}
    ids = sorted({r["model"] for g in done.values() for r in g["rows"]})
    size = deploy.sizes(folder, ids, "n6")
    for kind, g in done.items():
        for use in ("live", "after"):
            if not g[use]:
                continue
            r = g["rows"][g[use][0]]
            if not _finds(r, ("live", "after").index(use)):     # it finds nothing: not offered to the board by itself
                continue
            if r["model"] not in held:
                need = (size.get(r["model"]) or {}).get("bytes")
                if need is None:
                    f = int8_file(folder, r["model"])
                    need = f.stat().st_size if f.is_file() else 0
                if need > room:
                    continue
                room -= need
                held.add(r["model"])
            out[f'{kind}/{use}/{r["size"]}/{r["key"]}'] = True
    said = read(d / "picks.json", {})
    return {**out, **{k: bool(v) for k, v in (said if isinstance(said, dict) else {}).items()}}


def pick(folder: Path, number, key: str, on: bool) -> None:
    """Remember a tick; only a run that exists can be ticked."""
    if type(number) is not int or number not in numbers(folder) or not isinstance(key, str) or key.count("/") != 3:
        raise RunError("That run is gone. Reload the page.")
    kind, use, size, setting = key.split("/")
    d = rdir(folder, number)
    got = finished(d, kind) if kind in TITLES else None
    if use not in ("live", "after") or not got or not any(r["size"] == size and r["key"] == setting for r in got["rows"]):
        raise RunError("That run is gone. Reload the page.")
    had = read(d / "picks.json", {}) or {}
    write(d / "picks.json", {**had, key: bool(on)})


def asked(run: dict) -> dict:
    return {"moving": run["moving"], "types": {t["type"]: {"version": t["version"], "sizes": [m["size"] for m in t["models"]],
                                                           "factors": t["factors"]} for t in run["types"]},
            "offered": run.get("offered") or {}}


def view(cfg, jc, folder: Path) -> dict:
    """The newest run as the page shows it: {"state": "setup" | "run" | "done", ...}. A stopped or failed run without
    any finished type gives way to the one before it, so its results are not lost."""
    speed, job, error = speeds(cfg.data_dir), busy(jc, folder), ""
    last = None
    for i, number in enumerate(numbers(folder)):
        d = rdir(folder, number)
        run = read(d / "run.json")
        if not run:
            continue
        last = last or asked(run)
        on = job is not None and job["params"].get("run") == number
        done = {t["type"]: g for t in run["types"] if (g := finished(d, t["type"]))}
        if i == 0 and not on and run.get("job"):
            try:
                j = jc.status(run["job"])
                error = str(j.get("message") or j.get("stop_reason") or "") if j["state"] == "error" else ""
            except JobError:
                pass
        if not on and not done:
            continue
        bars, left = progress(d, run, speed)
        for t in run["types"]:
            if t["type"] in done:
                done[t["type"]]["class_list"] = classes(folder, t["version"], t["classes"])
        return {"state": "run" if on else "done", "run": number, "asked": asked(run), "last": last, "error": error,
                "types": [t["type"] for t in run["types"]], "bars": bars, "left": round(left),
                "paused": on and job["state"] in ("paused", "interrupted"), "queued": on and job["state"] == "queued",
                "job": job["id"] if on else None, "results": done, "ticks": ticks(folder, d, done)}
    return {"state": "setup", "last": last, "error": error}


def seconds_left(cfg, params: dict) -> float | None:
    """For the header's job bar: the page's own number."""
    d = rdir(Path(params["folder"]), params["run"])
    run = read(d / "run.json")
    return progress(d, run, speeds(cfg.data_dir))[1] if run else None


def kind() -> Kind:
    return Kind(KIND, module="app.optimize.worker", progress=progress_items, item="still")
