"""The `optimize` job (D221): python -m app.optimize.worker <job.json>. Per type and size: the 8-bit model if it is not
made yet (Deploy's own first step), then every setting on every Validate still, one jsonl line a still, and
each size's best few on the video around them (around.py). When a type's
sizes are done its results are written, with the two best settings scored again on the Test stills.

A model that cannot be made 8-bit, opened or run is left out and its bar says so; the others go on. Pause stops after the still in
progress; the same job carries on from the files."""

from __future__ import annotations

import importlib
import json
import re
import shutil
import time
import traceback
from pathlib import Path

import numpy as np

from app import images
from app.count import animals
from app.fit import convert, convert_worker, trained
from app.jobctl import JobError
from app.jobctl import worker as jw
from app.optimize import around, handoff, look, predict, runs
from app.optimize import settings as st
from app.studio import deploy


class Paused(Exception):
    pass


def reason(e: Exception) -> str:
    """One short line for the page, without folders; the whole error goes to the job's log."""
    traceback.print_exc()
    if not isinstance(e, (RuntimeError, JobError)) or not str(e).strip():      # an unforeseen one: its text helps nobody
        return "it stopped with an error. The job's log says why."
    return re.sub(r"(?<![\w.])/(?:[^\s:;,'\"]+/)*([^\s:;,'\"/]+)", r"\1", str(e).strip().splitlines()[0])[:200]


def picture(sample: dict) -> np.ndarray:
    return np.asarray(images.open_upright(Path(sample["image"])).convert("RGB"))


def settled(folder: Path) -> None:
    """End a rebuild: the new 8-bit file stays and what was compiled from another one goes, or the old folder comes back."""
    new, old = folder / "int8", folder / "int8.old"
    if not old.is_dir():
        return
    if convert.int8_path(folder).is_file():
        was = old / convert.int8_path(folder).name
        if not was.is_file() or was.read_bytes() != convert.int8_path(folder).read_bytes():
            shutil.rmtree(folder / "targets", ignore_errors=True)
        shutil.rmtree(old)
    else:
        shutil.rmtree(new, ignore_errors=True)
        old.rename(new)


def built(m: dict, ctl, data_dir: Path) -> str:
    """The model's 8-bit file: "" when it is there, else why it is not. One that did not run last time is made again; the
    old one is kept until the new one is there."""
    if not m["build"]:
        return ""
    job = convert.build_job(m["build"])
    folder = Path(job["folder"])
    settled(folder)                                                   # a rebuild cut short by a crash
    if convert.int8_ready(folder):
        return ""
    if convert.int8_damaged_path(folder).is_file():
        (folder / "int8").rename(folder / "int8.old")
    convert.int8_failed_path(folder).unlink(missing_ok=True)          # Run was pressed again: try again
    t = time.perf_counter()
    try:
        trained.prepare(job, folder)
        state = convert_worker.run_int8(job, folder, ctl)
        said = runs.read(convert.int8_failed_path(folder), {}) or {}
    finally:
        settled(folder)
    if state == "paused":
        raise Paused
    if state == "failed":
        why = str(said.get("error") or "").strip().splitlines()
        return why[-1][:300] if why else "the 8-bit step failed"
    runs.note_speed(data_dir, "int8_s", time.perf_counter() - t)
    return ""


def opened(job: dict, folder: Path, m: dict):
    if job.get("predictor_hook"):
        mod, name = job["predictor_hook"].split(":")
        return getattr(importlib.import_module(mod), name)(m)
    b = m["build"]
    python = Path(b["tools_dir"]) / "convert-venv" / "bin" / "python"
    return predict.Int8(convert.int8_path(Path(b["folder"])), deploy.arch(folder, m["id"]), python)


def main() -> None:
    job, ctl = jw.load_job(), jw.listen()
    folder, data_dir = Path(job["folder"]), Path(job["data_dir"])
    d = runs.rdir(folder, job["run"])
    run = json.loads((d / "run.json").read_text())
    total, at = sum((t["stills"] + t.get("films", 0)) * len(t["models"]) for t in run["types"]), 0
    failed = runs.read(d / "failed.json", {}) or {}
    runs.count_afresh(d, run)

    def left_out(m: dict, why: str) -> None:
        failed[m["id"]] = why
        runs.write(d / "failed.json", failed)
        jw.emit("warning", message=f'{m["code"]} was left out: {why}')

    def rest() -> None:
        if ctl.pause_requested():
            raise Paused

    try:
        for t in run["types"]:
            samples = runs.stills(folder, t["version"], t["classes"], "valid")["samples"]
            films = runs.filmed(folder, t["version"], t["classes"], "valid")[:t["films"]] if t.get("films") else []
            for m in t["models"]:
                todo, left = left_of(d, m["id"], samples), left_of(d, f'{m["id"]}_film', films)
                at += t["stills"] + t.get("films", 0) - len(todo) - len(left)
                if not todo + left or m["id"] in failed:
                    at += len(todo) + len(left)
                    continue
                rest()
                start = at
                try:
                    why = built(m, ctl, data_dir)
                    if not why:
                        if m["build"]:
                            runs.note_int8(d, m["id"], runs.int8_sum(m))
                        if todo:
                            at = scored(job, folder, d, t, m, todo, (at, total), rest)
                        if left:
                            at = counted(job, folder, d, run, t, m, left, (at, total), rest)
                except Paused:
                    raise
                except Exception as e:                      # this model's fault is not the others'
                    why = reason(e)
                    if isinstance(e, predict.Damaged) and m["build"]:
                        runs.write(convert.int8_damaged_path(Path(m["build"]["folder"])), {"error": why})
                if why:
                    left_out(m, why)
                    at = start + len(todo) + len(left)
            if (d / f'results_{t["type"]}.json').is_file():
                continue
            got = runs.results(d, run, t, failed)
            if got["rows"]:
                try:
                    if got["counted"]:
                        tested_on_video(job, folder, run, t, got, rest)
                    else:
                        tested(job, folder, t, got, rest)
                except Paused:
                    raise
                except Exception as e:                      # the scores on Validate stay
                    got.pop("test", None)
                    jw.emit("warning", message=f"Not scored on the Test stills: {reason(e)}")
                runs.write(d / f'results_{t["type"]}.json', got)
    except Paused:
        jw.emit("paused")
        return
    if len(failed) == sum(len(t["models"]) for t in run["types"]):
        jw.fail("No model could be run: " + "; ".join(sorted(set(failed.values()))))
        return
    jw.emit("done")


def left_of(d: Path, name: str, samples: list[dict]) -> list[dict]:
    """The stills without a line in <name>.jsonl yet; a line a crash cut short is taken out of the file."""
    have, path = runs.lines(d, name), d / f"{name}.jsonl"
    if have:
        tmp = path.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(x) + "\n" for x in have))
        tmp.replace(path)
    done = {x["file"] for x in have}
    return [s for s in samples if s["file"] not in done]


def scored(job: dict, folder: Path, d: Path, t: dict, m: dict, todo: list[dict], count: tuple[int, int], rest) -> int:
    """Every setting on the model's stills that have no line yet; how many stills of the run are done then."""
    (at, total), model, spent = count, opened(job, folder, m), []
    try:
        for s in todo:
            rest()
            a = time.perf_counter()
            got = look.still(model, picture(s), s, m["classes"], t["settings"])
            runs.add(d, m["id"], {"file": s["file"], **got})
            spent.append(time.perf_counter() - a)
            at += 1
            jw.emit("item", i=at, n=total, name=f'{m["code"]} {s["file"]}', seconds=round(spent[-1], 3))
    finally:
        model.close()
    runs.note_speed(Path(job["data_dir"]), f'{t["type"]}/{m["size"]}', sum(spent) / len(spent) / t["work"])
    return at


def _around(model, folder: Path, run: dict, t: dict, m: dict, s: dict, keys: dict[str, list[str]], limit: float, rest) -> tuple[dict | None, float]:
    """(the settings `keys` = {"live" / "after": [key]} counted around one still, {} when it cannot be used, None when its
    video cannot be read now; the seconds spent on reading its video)."""
    by = {x["key"]: x for x in t["settings"]}
    settings = [by[k] for k in dict.fromkeys(k for ks in keys.values() for k in ks)]
    a = time.perf_counter()
    try:
        film = around.read(s, picture(s), {x["res"] for x in settings}, rest)
    except animals.ClipError as e:
        jw.emit("warning", message=str(e))
        return None, time.perf_counter() - a
    spent = time.perf_counter() - a
    if not film:
        return {}, spent
    paces = {use: {k: st.pace(t["type"], m["size"], by[k], run["moving"])[0] if use == "live" else st.LOOKS_A_SECOND for k in ks}
             for use, ks in keys.items()}
    return around.count(model, film, s, m["classes"], settings, paces, handoff.tracker(folder, m["id"], limit), run["moving"], rest), spent


def counted(job: dict, folder: Path, d: Path, run: dict, t: dict, m: dict, todo: list[dict], count: tuple[int, int], rest) -> int:
    """The model's best few settings counted on the video around the stills that have no line yet; how many stills of the
    run are done then. A still that cannot be used has a line without a count; one whose video cannot be read has none, so the
    next run tries it again."""
    (at, total), (rows, limit), spent = count, runs.scored(d, run, t, m), []
    keys, model = runs.few(rows), opened(job, folder, m)
    try:
        for s in todo:
            rest()
            a = time.perf_counter()
            got, reading = _around(model, folder, run, t, m, s, keys, limit, rest)
            if got is not None:
                runs.add(d, f'{m["id"]}_film', {"file": s["file"], **({"count": got} if got else {})})
            spent.append(reading)
            at += 1
            jw.emit("item", i=at, n=total, name=f'{m["code"]} {s["file"]} video', seconds=round(time.perf_counter() - a, 3))
    finally:
        model.close()
    runs.note_speed(Path(job["data_dir"]), "film_s", sum(spent) / len(spent))
    return at


def _best(t: dict, got: dict):
    """(model, {"live" / "after": the best run, where it is this model's})."""
    best = {use: got["rows"][got[use][0]] for use in ("live", "after")}
    for m in t["models"]:
        mine = {use: r for use, r in best.items() if r["model"] == m["id"]}
        if mine:
            yield m, mine


def tested_on_video(job: dict, folder: Path, run: dict, t: dict, got: dict, rest) -> None:
    """The two best settings counted around the Test stills; nothing when none of those can be used."""
    films, out = runs.filmed(folder, t["version"], t["classes"], "test"), {}
    for m, mine in _best(t, got):
        model, seen = opened(job, folder, m), []
        try:
            for s in films:
                rest()
                c, _ = _around(model, folder, run, t, m, s, {use: [r["key"]] for use, r in mine.items()}, got["limits"][m["size"]], rest)
                if c:
                    seen.append({"count": c, "video": s["video"]})
        finally:
            model.close()
        if not seen:
            return
        for use, r in mine.items():
            out[use] = around.together(seen, use, r["key"])
        got["test_videos"], got["test_used"] = len({x["video"] for x in seen}), len(seen)
        got["test_stills"] = len(runs.stills(folder, t["version"], t["classes"], "test")["samples"])
    got["test"] = out


def tested(job: dict, folder: Path, t: dict, got: dict, rest) -> None:
    """The two best settings on the Test stills, which had no say in picking them; nothing when Test is empty."""
    test = runs.stills(folder, t["version"], t["classes"], "test")
    if not test["samples"]:
        return
    out, by = {}, {s["key"]: s for s in t["settings"]}
    for m, mine in _best(t, got):
        model, seen = opened(job, folder, m), []
        settings = list({r["key"]: by[r["key"]] for r in mine.values()}.values())
        try:
            for s in test["samples"]:
                rest()
                seen.append(look.still(model, picture(s), s, m["classes"], settings))
        finally:
            model.close()
        for use, r in mine.items():
            out[use] = {str(c): [None if v is None else round(v, 4) for v in
                                 runs.shares(seen, r["key"], str(c), got["limits"][m["size"]])] for c in m["classes"]}
    got["test"], got["test_videos"] = out, test["videos"]


if __name__ == "__main__":
    jw.run(main)
