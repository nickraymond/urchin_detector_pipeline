"""The deploy station (S13 bites 6-7, D130, D132): the Pi 5 of a bench unit, with the device plugged into its USB.

Install and test is one bench run from a fixed card (D132), so it keeps every rule the bench has (backup and
read-back, stop rules, rig log, the board left as found at the end):

1. Found: the station's agent answers and the board answers `info` (read only).
2. Install and test: a card for the device's built file (targets/<device>/ of the model's 256 px fit), with the
   model's own training set's first 10 test frames (D123) and 3 timing windows. It is saved and reviewed as the
   station's fixed card (Lead call, D132a: the template is reviewed once, in its PR), then run as a `bench` job.
3. When the run is done, a `bench_score` job reads it on the laptop: the same int8 file on the same tiles.

The checks the page shows come from that run's files only: copied (the load verified), checksum (the read-back
matches), same results as this computer (per test frame: every laptop box matched and no extra), and ms per tile
(median of the windows). Per install: <project>/studio/installs.jsonl, one line per install, append-only."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from app.bench import card as cards
from app.bench import run as runs
from app.bench import units
from app.fit import convert, trained
from app.jobctl import JobError
from app.studio import deploy, firmware
from app.studio.models import DEVICES
from app.train import models

FRAMES, WINDOWS, N = 10, 3, 100        # D132: 10 test frames; D83: 3 windows; 100 inferences a window
WRITER, REVIEWER = "deploy station", "deploy station fixed card (D132a, reviewed in its PR)"
NO_N6 = "No N6 is set up for installing."
CAMERAS = ("n6", "ae3")                # the Pi Zero comes over USB gadget mode (bite 8)


class StationError(RuntimeError):
    pass


def unit(cfg, device: str) -> units.Unit:
    """The station for a device: the first bench unit in config.local.toml with it on its USB (D130)."""
    if device not in CAMERAS:
        raise StationError(f"{DEVICES.get(device, device)} installs through the station in a later step.")
    for name in cfg.bench.units:              # config.local.toml's order (D139), never sorted by name
        try:
            u = cfg.bench.unit(name)
        except units.Refused:
            continue
        if not u.fake and device in u.cameras:
            return u
    if device == "n6":                        # D239: the BM camera's models go as a package, so it is never one of these
        raise StationError(NO_N6)
    raise StationError(f"No station has the {DEVICES[device]}. Find station, below Install, adds one.")


def look(cfg, device: str, open_board=None, model_type: str = "") -> dict:
    """Ask the station whether the device answers (read only): {"found", "info" | "error"}."""
    from app.bench.board import NOT_STOCK, BoardError
    from app.bench.board import open_board as real_open
    try:
        u = unit(cfg, device)
        board = (open_board or real_open)(u, device, cfg.data_dir, bench=cfg.bench)
    except (StationError, units.Refused) as e:
        return {"found": False, "error": str(e)}
    except (BoardError, OSError, RuntimeError) as e:          # D149: the walkthrough's pre-check calls this on every view
        return {"found": False, "unit": u.name, "error": f"{DEVICES[device]} did not answer: {e}"}
    try:
        info = board.info()
        return {"found": True, "unit": u.name, "info": info, "firmware": firmware.check(device, info, model_type, cfg.data_dir)}
    except (BoardError, OSError, RuntimeError) as e:
        if getattr(e, "stop", "") == NOT_STOCK:           # D230: it is there, and nothing may be written to it
            info = {"write_refused": str(e)}
            return {"found": True, "unit": u.name, "info": info, "firmware": firmware.check(device, info)}
        return {"found": False, "unit": u.name, "error": f"{DEVICES[device]} did not answer: {e}"}
    finally:
        close = getattr(board, "close", None)
        if close:
            close()


def board_file(folder: Path, model_id: str, device: str) -> Path:
    fdir = trained.fit_folder(models.root(folder) / model_id, deploy.arch(folder, model_id))
    fit = convert.read_fit(fdir, device)
    if not fit or not fit.get("converts") or not fit.get("file"):
        raise StationError(f"{model_id} is not built for the {DEVICES[device]} yet: build it on the Deploy page.")
    if convert.build_again(fit):
        raise StationError(f"{model_id}'s file for the {DEVICES[device]} was built before the accuracy fix: build it again "
                           "on the Deploy page.")
    path = convert.fit_path(fdir, device).parent / fit["file"]
    if not path.is_file():
        raise StationError(f"{path} is missing: build it again on the Deploy page.")
    return path


def card_form(cfg, folder: Path, model_ids, device: str, unit_name: str, keep: bool = True) -> dict:
    """UI review 2 (QE on PR 290): every model ticked for the device goes on one card, so the image the board gets
    holds all of them beside OpenMV's own files (romfs.with_ours), as they would ship together."""
    ids = [model_ids] if isinstance(model_ids, str) else list(model_ids)
    if not ids:
        raise StationError("Tick at least one built model to install.")
    versions = {}
    for mid in ids:
        recipe = models.read_recipe(models.root(folder) / mid)
        versions[mid] = (recipe.get("train") or {}).get("dataset", {}).get("version")
        if versions[mid] is None:
            raise StationError(f"{mid} was not trained on a training set of this project: no test frames to check.")
    if len(set(versions.values())) > 1:
        raise StationError("The ticked models were trained on different training sets "
                           f"({', '.join(f'{m}: version {v}' for m, v in versions.items())}); install them separately.")
    version = versions[ids[0]]
    root = Path(cfg.data_dir).resolve()
    paths = [str(board_file(folder, mid, device).relative_to(root)) for mid in ids]
    names = ", ".join(ids)
    return {"question": f"Install check (D132): do {names} run on the {DEVICES[device]} together with the same results "
                        f"as this computer's int8 files on {FRAMES} test frames, and how many ms per tile?",
            "pass_bar": "the load reads back identical; every test frame has the same boxes as this computer; "
                        "3 timing windows finish",
            "written_by": WRITER, "unit": unit_name, "board": device, "windows": str(WINDOWS), "n": str(N),
            "cost_minutes": str(15 * len(ids)), "models": "\n".join(paths),
            "stop_rules": "\n".join(cards.DEFAULT_STOP_RULES), "input": "images",
            "images_source": f"{Path(folder).name} v{int(version)}", "images_split": "test", "images_n": str(FRAMES),
            # D146 (Nick, 2026-12-08: "deploy should leave it, if we need a test that is seperate"): Install leaves
            # the models on the device when the run ends well; Test puts the device back. Both clear a kept install first.
            "keep_on_board": "on" if keep else "", "clear_ours_first": "on",
            **({"end_in_exec": "off"} if keep and device == "ae3" else {})}


def _log(folder: Path) -> Path:
    return Path(folder) / "studio" / "installs.jsonl"


def installs(folder: Path) -> list[dict]:
    p = _log(folder)
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.is_file() else []


def start(cfg, jc, folder: Path, model_ids, device: str, keep: bool = True) -> dict:
    """Write, review and run the station's card for one model or several together; returns the install line. keep
    (D146): Install leaves them on the device; keep=False is Test, which puts the device back at the end."""
    ids = [model_ids] if isinstance(model_ids, str) else list(model_ids)
    u = unit(cfg, device)
    form = card_form(cfg, folder, ids, device, u.name, keep=keep)
    try:
        c = cards.build(cfg.data_dir, cfg.bench, form, outside_dir=cfg.outside_data_dir)
        number = cards.save(cfg.data_dir, c)
        cards.review(cfg.data_dir, number, REVIEWER)
    except cards.CardError as e:
        raise StationError(f"The station's card was refused: {e}") from None
    p = runs.params(cfg, number)
    job = jc.submit("bench", p, project=str(folder))
    types = {mid: (models.read_recipe(models.root(folder) / mid).get("train") or {}).get("model_type", "") for mid in ids}
    line = {"at": datetime.now(UTC).isoformat(timespec="seconds"), "model": ids[0], "models": ids, "device": device,
            "unit": u.name, "card": number, "run_id": p["run_id"], "job": job,
            "model_type": types[ids[0]], "model_types": types, "kept": bool(keep)}
    _log(folder).parent.mkdir(parents=True, exist_ok=True)
    with open(_log(folder), "a", encoding="utf-8") as f:
        f.write(json.dumps(line) + "\n")
    return line


def line_models(line: dict) -> list[str]:
    """The models of an install line: several since UI review 2, one before it."""
    return list(line.get("models") or [line["model"]])


def latest(folder: Path, model_id: str, device: str) -> dict | None:
    """The newest install of the device that held this model."""
    return next((x for x in reversed(installs(folder)) if model_id in line_models(x) and x["device"] == device), None)


def newest(folder: Path, device: str) -> dict | None:
    """The device's newest install: the set of models it last ran together (an install replaces the one before,
    since each builds its image from OpenMV's files plus ours)."""
    return next((x for x in reversed(installs(folder)) if x["device"] == device), None)


def _mine(entries: dict, model_id: str | None):
    """The entry of a run's per-model dict (keyed by the card's model name, a path under the data folder) that is
    this model's; the first entry when no model is named or none matches."""
    if model_id:
        for name, v in entries.items():
            if f"models/{model_id}/" in name or name.endswith(f"models/{model_id}"):
                return v
    return next(iter(entries.values()), None)


NEAR = 0.05    # D142: a box this close to the score threshold may fall either side of it from int8 rounding alone


def _boxes(x) -> list:
    return x.get("boxes", []) if isinstance(x, dict) else x


def _frames_same(score_model: dict) -> tuple[int, int]:
    """Test frames where the device's boxes and this computer's int8 boxes agree, of the frames scored (D138): every
    laptop box matched at IoU 0.5 and no extra board box. D142: a box within NEAR of the threshold on one side need
    not be found on the other, since the device's int8 rounding can move a score of 0.299 to 0.31 (card 13)."""
    from app.bench.score import box_agreement
    from app.evaluate import run as eruns
    preds = score_model.get("predictions") or {}
    board, laptop = preds.get("board") or {}, preds.get("laptop_int8") or {}
    low, high = eruns.THRESHOLD - NEAR, eruns.THRESHOLD + NEAR
    same = 0
    for f in laptop:
        b, lp = _boxes(board.get(f, [])), _boxes(laptop[f])
        found = box_agreement(b, [x for x in lp if x[5] >= high], low)           # each clear laptop box on the device
        extra = box_agreement([x for x in b if x[5] >= high], lp, low)           # no clear device box the laptop lacks
        same += int(found["matched"] == found["laptop_boxes"] and extra["board_only"] == 0)
    return same, len(laptop)


def checks(cfg, jc, install: dict, model_id: str | None = None) -> dict:
    """The page's state for one install: step, the checks so far, and done / failed. Submits the score job once
    the bench run is done (the page calls this as it reloads). With model_id, the times and results are that
    model's, of an install that ran several together."""
    folder = runs.run_dir(cfg.data_dir, install["run_id"])
    jobs = {j["id"]: j for j in jc.list()}
    bench = jobs.get(install["job"]) or {}
    run = json.loads((folder / "run.json").read_text()) if (folder / "run.json").is_file() else {}
    loaded = bool(runs.windows_done(folder)) or (run.get("route") is not None
                                                  and run.get("outcome") in ("running", "done", "paused"))
    rows = [{"check": "Copy model to device", "ok": loaded or None},
            {"check": "Model file matches", "ok": loaded or None, "result": "read back identical" if loaded else ""}]
    summ = runs.summary(folder) if folder.is_dir() else {"models": {}}
    ms = (_mine(summ["models"], model_id) or {}).get("median_ms")
    score_p, score = folder / "score.json", None
    if score_p.is_file():
        score = _mine(json.loads(score_p.read_text()).get("models", {}), model_id)
    same = _frames_same(score) if score else None
    rows.append({"check": "Same results as this computer", "ok": (same[0] == same[1] and same[1] > 0) if same else None,
                 "result": f"{same[0]} of {same[1]} test frames" if same else ""})
    rows.append({"check": "Inference time", "ok": True if ms else None,
                 "result": f"{ms:.1f} ms per tile" if ms else ""})
    state = bench.get("state", "")
    mtype = (install.get("model_types") or {}).get(model_id) or install.get("model_type", "")
    fw = firmware.check(install["device"], run.get("board_info") or {}, mtype, cfg.data_dir) \
        if run.get("board_info") else None
    out = _state(cfg, jc, install, jobs, bench, run, rows, score_p, state)
    out["firmware"] = fw
    out["kept"] = bool(install.get("kept"))       # D146: an Install (kept) or a Test (put back); older lines were tests
    return out


def _state(cfg, jc, install, jobs, bench, run, rows, score_p, state) -> dict:
    if state == "done" and not score_p.is_file():
        sj = install.get("score_job") or _score_job(jc, cfg, install)
        sstate = (jobs.get(sj) or {}).get("state", "queued")
        if sstate in ("failed", "error", "cancelled"):
            return {"step": "Failed", "rows": rows, "error": (jobs.get(sj) or {}).get("error") or "the score failed"}
        return {"step": "Comparing", "rows": rows}
    if state in ("failed", "error", "cancelled") or str(run.get("outcome", "")).startswith("stopped"):
        for r in rows:
            if r["ok"] is None:
                r["ok"] = False
                break
        return {"step": "Failed", "rows": rows, "error": run.get("error") or bench.get("error") or state}
    if state != "done":
        return {"step": "Testing" if state in ("running", "pausing") else "Queued", "rows": rows}
    ok = all(r["ok"] for r in rows)
    return {"step": "Done" if ok else "Failed", "rows": rows,
            "error": "" if ok else "a check did not pass: see the table"}


def _score_job(jc, cfg, install: dict) -> int:
    """Submit the score job once per install (kept on the install's own line by job lookup)."""
    for j in jc.list():
        if j["kind"] == "bench_score" and j["params"].get("run_id") == install["run_id"]:
            return j["id"]
    try:
        return jc.submit("bench_score", runs.score_params(cfg, install["card"], install["run_id"]))
    except JobError:
        return 0


def run_info(cfg, install: dict) -> dict:
    p = runs.run_dir(cfg.data_dir, install["run_id"]) / "run.json"
    return json.loads(p.read_text()) if p.is_file() else {}
