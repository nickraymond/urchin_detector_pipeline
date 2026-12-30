"""The `optimize` job (D221): python -m app.optimize.worker <job.json>. Per type and size: the 8-bit model if it is not
made yet (Deploy's own first step), then every setting on every Validate still, one jsonl line a still. When a type's
sizes are done its results are written, with the two best settings scored again on the Test stills.

A model that cannot be made 8-bit, opened or run is left out and its bar says so; the others go on. Pause stops after the still in
progress; the same job carries on from the files."""

from __future__ import annotations

import importlib
import json
import re
import time
import traceback
from pathlib import Path

import numpy as np

from app import images
from app.fit import convert, convert_worker, trained
from app.jobctl import JobError
from app.jobctl import worker as jw
from app.optimize import look, predict, runs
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


def built(m: dict, ctl, data_dir: Path) -> str:
    """The model's 8-bit file: "" when it is there, else why it is not."""
    if not m["build"]:
        return ""
    job = convert.build_job(m["build"])
    folder = Path(job["folder"])
    if convert.int8_path(folder).is_file():
        return ""
    convert.int8_failed_path(folder).unlink(missing_ok=True)          # Run was pressed again: try again
    t = time.perf_counter()
    trained.prepare(job, folder)
    state = convert_worker.run_int8(job, folder, ctl)
    if state == "paused":
        raise Paused
    if state == "failed":
        why = str((runs.read(convert.int8_failed_path(folder), {}) or {}).get("error") or "").strip().splitlines()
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
    total, at = sum(t["stills"] * len(t["models"]) for t in run["types"]), 0
    failed = runs.read(d / "failed.json", {}) or {}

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
            for m in t["models"]:
                have = runs.lines(d, m["id"])
                runs_file = d / f'{m["id"]}.jsonl'
                if have:                                    # without a line a crash cut short
                    tmp = runs_file.with_suffix(".tmp")
                    tmp.write_text("".join(json.dumps(x) + "\n" for x in have))
                    tmp.replace(runs_file)
                todo = [s for s in samples if s["file"] not in {x["file"] for x in have}]
                at += len(samples) - len(todo)
                if not todo or m["id"] in failed:
                    at += len(todo)
                    continue
                rest()
                start = at
                try:
                    why = built(m, ctl, data_dir)
                    if not why:
                        at = scored(job, folder, d, t, m, todo, (at, total), rest)
                except Paused:
                    raise
                except Exception as e:                      # this model's fault is not the others'
                    why = reason(e)
                if why:
                    left_out(m, why)
                    at = start + len(todo)
            if (d / f'results_{t["type"]}.json').is_file():
                continue
            got = runs.results(d, run, t, failed)
            if got["rows"]:
                try:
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


def scored(job: dict, folder: Path, d: Path, t: dict, m: dict, todo: list[dict], count: tuple[int, int], rest) -> int:
    """Every setting on the model's stills that have no line yet; how many stills of the run are done then."""
    (at, total), model, spent = count, opened(job, folder, m), []
    try:
        for s in todo:
            rest()
            a = time.perf_counter()
            got = look.still(model, picture(s), s, m["classes"], t["settings"])
            with open(d / f'{m["id"]}.jsonl', "a") as f:
                f.write(json.dumps({"file": s["file"], **got}) + "\n")
            spent.append(time.perf_counter() - a)
            at += 1
            jw.emit("item", i=at, n=total, name=f'{m["code"]} {s["file"]}', seconds=round(spent[-1], 3))
    finally:
        model.close()
    runs.note_speed(Path(job["data_dir"]), f'{t["type"]}/{m["size"]}', sum(spent) / len(spent) / t["work"])
    return at


def tested(job: dict, folder: Path, t: dict, got: dict, rest) -> None:
    """The two best settings on the Test stills, which had no say in picking them; nothing when Test is empty."""
    test = runs.stills(folder, t["version"], t["classes"], "test")
    if not test["samples"]:
        return
    out, by = {}, {s["key"]: s for s in t["settings"]}
    best = {use: got["rows"][got[use][0]] for use in ("live", "after")}
    for m in t["models"]:
        mine = {use: r for use, r in best.items() if r["model"] == m["id"]}
        if not mine:
            continue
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
