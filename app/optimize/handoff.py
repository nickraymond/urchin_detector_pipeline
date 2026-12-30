"""The runs ticked on Optimize, on their way to Deploy and the camera (D222): the rows Deploy lists, and
`models/<model id>/camera_settings.json`, the file that says how the camera should use the model. Its format is written
down in docs/CAMERA_SETTINGS.md; change both together."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from app.datasets import loaders
from app.evaluate import golden
from app.optimize import runs
from app.optimize import settings as st
from app.train import models

FILE = "camera_settings.json"
FORMAT = 1
USES = ("live", "after")
CONTINUE = .15                       # a track goes on at this share of its start score, where nobody tested the pair (D234)
A_SECOND = (1, 5)                    # detections a second we ask for, whole numbers; the camera takes up to 10, but all our counts are at 5 or fewer


def path(folder: Path, model_id: str) -> Path:
    return models.root(folder) / model_id / FILE


def _view(folder: Path, number: int) -> tuple[dict, dict, dict]:
    """(run.json, results per type, run key -> ticked) of a run, or RunError."""
    if number not in runs.numbers(folder):
        raise runs.RunError("That run is gone. Run Optimize again.")
    d = runs.rdir(folder, number)
    run = runs.read(d / "run.json") or {"types": []}
    done = {t["type"]: g for t in run["types"] if (g := runs.finished(d, t["type"]))}
    return run, done, runs.ticks(folder, d, done)


def _rows(run: dict, done: dict) -> dict[str, dict]:
    """Every run of every type by its key, best first per use."""
    out = {}
    for t in run["types"]:
        g = done.get(t["type"])
        for use in USES if g else ():
            for i in g[use]:
                r = g["rows"][i]
                out[f'{t["type"]}/{use}/{r["size"]}/{r["key"]}'] = {**r, "type": t["type"], "use": use, "version": t["name"]}
    return out


def ticked(folder: Path, number: int) -> list[str]:
    run, done, on = _view(folder, number)
    return [k for k in _rows(run, done) if on.get(k)]


def opened(folder: Path) -> dict | None:
    """Deploy opened without a choice (the rail, the phone's tab): the newest finished run's ticks as Deploy's address
    has them, their files written; None when nothing is ticked."""
    for number in runs.numbers(folder):
        run, done, on = _view(folder, number)
        if done:
            keys = [k for k in _rows(run, done) if on.get(k)]
            if not keys:
                return None
            save(folder, number)
            return address(number, keys)
    return None


def address(number: int, keys: list[str]) -> dict:
    return {"device": "n6", "types": ",".join(dict.fromkeys(k.split("/")[0] for k in keys)), "run": number,
            "sets": ",".join(keys)}


def models_of(folder: Path) -> list[str]:
    """The models of the newest finished run's ticks: the usual lists start with them ticked."""
    for number in runs.numbers(folder):
        run, done, on = _view(folder, number)
        if done:
            return list(dict.fromkeys(r["model"] for k, r in _rows(run, done).items() if on.get(k)))
    return []


def listed(folder: Path, number: int, keys: list[str]) -> dict:
    """{"moving", "rows"}: the rows Deploy shows, in the order of Optimize's table; `keys` = what was ticked when Deploy
    was opened, so a row stays to be ticked again. "found" is All runs' share, over the classes when there are more."""
    run, done, on = _view(folder, number)
    want, out = set(keys), []
    for k, r in _rows(run, done).items():
        if k in want:
            found = [p[0] for p in _shares(r).values() if p[0] is not None]
            out.append({**r, "id": k, "on": bool(on.get(k)), "found": sum(found) / len(found) if found else None})
    return {"moving": run["moving"], "rows": out}


def _shares(r: dict) -> dict:
    """{class: (found, wrong)} as Optimize's table has them for the run's use."""
    return {c: [None if v is None else round(v, 4) for v in p] for c, p in runs.of_use(r, ("live", "after").index(r["use"])).items()}


def _pass(width: int, overlap: int) -> dict:
    tall = round(width * 9 / 16)
    return {"width": width, "height": tall, "overlap": overlap,
            "windows": [[x, y] for y in st.starts(tall, overlap) for x in st.starts(width, overlap)]}


def tracker(folder: Path, model_id: str, limit: float) -> dict:
    """{"start", "continue"}: the scores that start and continue a track. Scores of different models mean different things,
    so a tested pair belongs to one model: models/<id>/tracker.json, written by hand. Without one it is an estimate: start
    at the model's own score limit, go on at CONTINUE of it (the four tested pairs lie between .10 and .24)."""
    said = runs.read(models.root(folder) / model_id / "tracker.json")
    if isinstance(said, dict) and all(isinstance(said.get(k), (int, float)) for k in ("start", "continue")) \
            and 0 < said["continue"] <= said["start"] < 1:
        return {"start": said["start"], "continue": said["continue"], "estimate": False}
    return {"start": limit, "continue": max(.01, round(limit * CONTINUE, 3)), "estimate": True}


def _a_second(r: dict) -> int:
    low, high = A_SECOND
    return max(low, min(high, round(r["pace"]))) if r["use"] == "live" else st.LOOKS_A_SECOND


def one(folder: Path, number: int, key: str) -> dict:
    """The settings file for a camera that runs one model in one mode (Nick, 2026-12-30: "We either run a model live, or
    after recording but not both"): the run `key`, whose mode is default_use, and the same model's best run for the other
    mode, which only counts when the person switches the camera's mode."""
    run, done, _ = _view(folder, number)
    rows = _rows(run, done)
    if key not in rows:
        raise runs.RunError("That run is gone. Run Optimize again.")
    mine = rows[key]
    other = next((k for k, r in rows.items() if r["model"] == mine["model"] and r["use"] != mine["use"]
                  and any(p[0] for p in _shares(r).values())), None)
    t = next(t for t in run["types"] if t["type"] == mine["type"])
    m = next(m for m in t["models"] if m["id"] == mine["model"])
    return _file(folder, number, run, done, rows, t, m, [key] + ([other] if other else []))


def _file(folder: Path, number: int, run: dict, done: dict, rows: dict, t: dict, m: dict, keys: list[str]) -> dict:
    """A model's settings file with the runs `keys`; the first one's mode is the one the camera starts in."""
    try:
        names = {c["id"]: c["name"] for c in loaders.load(folder, t["version"])[0]["classes"]}
    except loaders.DatasetError:
        names = {}
    limit, over, setups = done[t["type"]]["limits"][m["size"]], {s["key"]: s["over"] for s in t["settings"]}, []
    for k in keys:
        r = rows[k]
        setups.append({
            "use": r["use"], "best": k == next(x for x, y in rows.items() if (y["type"], y["use"]) == (r["type"], r["use"])),
            "recording": {"width": st.WIDE[r["res"]], "height": r["res"]},
            "look": _pass(r["shrink"], over[r["key"]]), "second_look": _pass(r["second"], 64) if r["second"] else None,
            "score_limit": limit, "detections_per_s": _a_second(r),
            "speed": {"looks_per_s": r["pace"], "estimate": r["about"]} if r["use"] == "live" else
                     {"looks_per_video_s": st.LOOKS_A_SECOND, "wait_s_for_5_s": r["wait"], "estimate": True},
            "validate": {str(names.get(int(c), c)): {"found": p[0], "wrong": p[1]} for c, p in _shares(r).items()}})
    return {"format": FORMAT, "model": m["id"], "code": m["code"], "type": t["type"], "size": m["size"],
            "input": [st.TILE, st.TILE], "classes": [str(names.get(c, c)) for c in m["classes"]], "class_ids": m["classes"],
            "camera": run["device"], "compensation": run["moving"], "tracking": True, "tracker": tracker(folder, m["id"], limit),
            "dataset": t["name"], "optimize_run": number, "written": datetime.now().isoformat(timespec="seconds"),
            "merge": {"edge_px": golden.EDGE, "same_iou": golden.SAME, "inside_smaller": golden.INSIDE},
            "default_use": setups[0]["use"], "setups": setups}


def save(folder: Path, number: int) -> list[Path]:
    """Write every ticked model's file. A model of this run without a tick loses the file this run gave it; files of other
    runs and models stay."""
    run, done, on = _view(folder, number)
    rows, out = _rows(run, done), []
    for t in run["types"]:
        for m in t["models"] if t["type"] in done else ():
            if not (models.root(folder) / m["id"]).is_dir():
                continue
            keys, p = [k for k, r in rows.items() if r["model"] == m["id"] and on.get(k)], path(folder, m["id"])
            if keys:
                runs.write(p, _file(folder, number, run, done, rows, t, m, keys))
                out.append(p)
            elif (runs.read(p) or {}).get("optimize_run") == number:
                p.unlink(missing_ok=True)
    return out
