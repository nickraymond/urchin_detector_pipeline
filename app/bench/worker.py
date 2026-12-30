"""The `bench` job's worker (S7 bite 2b): `python -m app.bench.worker <job.json>`.

Checks the card again (reviewed, unchanged since submit, its unit allowed, its model files unchanged), saves
it with the run, opens the board, loads the models, then times each window and model, appending one line
per window to timing.jsonl. Pause is taken after a window; a new worker skips the windows already on disk
(after loading the models again). A stop rule (BoardError) ends the job with what to do next; the finished
windows stay."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

from app import config
from app.bench import card as cards
from app.bench import run as runs
from app.bench.board import (BAD_ANSWER, LOAD_FAILED, LOW_MEMORY, NO_ANSWER, NOT_BUILT, NOT_LOADED, READBACK,
                             BOARD_RESET, INPUT_DIFFERS, NO_ROOM, NOT_STOCK, RESTORE_FAILED, SCRIPT_FAILED, BoardError, Model,
                             open_board)
from app.bench.units import Refused
from app.jobctl import worker as jw

HINTS = {   # D84: what to do after each stop rule
    NO_ANSWER: "the board did not answer: check its cable and power, then run the card again",
    READBACK: "the model area's read-back differs: unless the message says the built-in restore already put it back "
              "(the N6), put that board back from the backup (RESTORE.md) before "
              "anything else, and note it in the rig log",
    LOAD_FAILED: "the load failed: check the rig log for this change and undo it before the next run",
    NOT_LOADED: "the model was not on the board when it was timed: run the card again; if it repeats, report it",
    BAD_ANSWER: "the bench agent printed something that is not its answer: read agent.log in the run folder and "
                "report it; nothing more runs until it is understood",
    LOW_MEMORY: "the Pi had under 50 MB free (D89): find what uses its memory (another process?) before running again",
    NOT_BUILT: "this board's route is not built yet: use the fake board or wait for its bite",
    NO_ROOM: "even one of the card's models alone does not fit in the board's memory, so they cannot run one after "
             "the other: on this camera only one kind runs at a time, with a smaller candidate (S7 bite 6)",
    NOT_STOCK: "this N6's own firmware keeps its files where our models go: use a board with the stock OpenMV v5.0.1 (D230)",
    BOARD_RESET: "the N6 reset itself during the timing (its port dropped or it showed its bootloader); the job put "
                 "ROMFS0 back. The message names the last stage that answered: report it; the next card isolates that "
                 "stage (a vendor model already in /rom needs no write)",
    SCRIPT_FAILED: "a statement on the N6 failed (the message names the stage and quotes the board): report it. A "
                   "failing stage 2 (ml.Model) means the model does not load on this firmware only when the board's "
                   "words are not a NameError or ImportError of the script's own names (that would be the stages "
                   "losing their state, not the model)",
    INPUT_DIFFERS: "the N6 timed another input than the laptop's (D83a): report it; the run's numbers are not used",
    RESTORE_FAILED: "the N6's model area is NOT known to be the backup's: run nothing more on the rig; put ROMFS0 "
                    "back by hand (RESTORE.md, \"N6: restore a partition\"), replugging the N6 if it shows neither "
                    "its serial port nor its bootloader, and read it back before the next card",
}


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _usb_resets(folder: Path) -> list:
    """D126: every board USB reset the run's records hold (timing.jsonl lines carry the time answer whole; images.jsonl
    lines get them from the transport), in order, for run.json (lead 8, card 62)."""
    out = []
    for name in ("timing.jsonl", "images.jsonl"):
        p = folder / name
        if p.is_file():
            for line in p.read_text().splitlines():
                try:
                    out += json.loads(line).get("usb_resets") or []
                except ValueError:
                    continue
    return out


def _write(path, body: dict) -> None:
    if path.name == "run.json":                   # D126: run.json says when a board needed a USB reset
        found = _usb_resets(path.parent) + [r for r in body.get("usb_resets_stopped") or []]
        if found:
            body = {**body, "usb_reset": True, "usb_resets": found}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(body, indent=1, sort_keys=True))
    os.replace(tmp, path)


def _sessions(board, c: dict, folder: Path, when: str) -> None:
    """The session-hang probe's short sessions, one line each in sessions.jsonl, also when one stalls."""
    rows: list = []
    try:
        rows = board.sessions(c["probe_sessions"])
    except BoardError as e:
        rows = e.detail.get("sessions", [])
        raise
    finally:
        with open(folder / "sessions.jsonl", "a", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps({"when": when, **r}) + "\n")


def board_settings(c: dict, unit) -> dict:
    """What the card fixes on the board itself: a real Pi runs the card's thread count (D83, D88) under the
    runtime its model files name (.tflite: LiteRT, .onnx: ONNX Runtime; D85); a real N6 takes the CSI snapshot
    first when the card says so (D83c)."""
    if unit.fake:
        return {}
    if c["board"] == "pi":
        return {"threads": c.get("threads", 1), "runtime": c.get("runtime", "litert")}
    if c["board"] == "ae3":
        return {**({"ae3_route": "romfs0"} if c.get("ae3_route") == "romfs0" else {}),   # bite 5b-ii-b
                **({"one_exec": True} if c.get("one_exec") else {}),
                **({"end_in_exec": True} if c.get("end_in_exec") else {}),      # the probe's Q3
                **({"free_first": True} if c.get("free_first") else {})}        # the probe's Q2
    if c["board"] != "n6":
        return {}
    # D82g: every N6 card ends on stock; a restore-only card may name the backup instead (QE PR 148)
    return {"restore_to": c.get("restore_to", "stock"), **({"csi_first": True} if c.get("csi_first") else {}),
            **({"one_exec": True} if c.get("one_exec") else {})}


AE3_HINTS = {   # S7 bite 5a: the AE3's way back is removing our /flash files, not a ROMFS0 write
    BOARD_RESET: "the AE3 reset itself during the timing (its port dropped or it showed its bootloader); the job removed "
                 "our file from /flash. The message names the last stage that answered: report it",
    RESTORE_FAILED: "our nb_*.tflite file is NOT known to be gone from the AE3's /flash: run nothing more on the rig; "
                    "remove it by hand (`mpremote rm :/flash/<name>` on the Pi) and check /flash's listing against the "
                    "backup (cameras/ae3/info_pass1.txt) before the next card",
    READBACK: "the file on the AE3's /flash is not the one sent (size or sha256 computed on the board): the job removed "
              "it; report it before the next card",
}


AE3_ROMFS_HINTS = {   # S7 bite 5b-ii-b: on the AE3's ROMFS0 route the way back is the backup's ROMFS0 (alt 6)
    BOARD_RESET: "the AE3 reset itself during the timing (its port dropped or it showed its bootloader); the job put the "
                 "backup's ROMFS0 back. The message names the last stage that answered: report it",
    RESTORE_FAILED: "the AE3's ROMFS0 is NOT known to be the backup's: run nothing more on the rig. A hung AE3 needs "
                    "RESTORE.md's power cycle first; then an AE3 restore-only card, reviewed by QE, before anything else "
                    "(RESTORE.md \"AE3: restore a partition\", alt ROMFS0)",
    READBACK: "the AE3's ROMFS0 read back differs from the image written: the job put the backup's ROMFS0 back; report "
              "it before the next card",
}


def hint(stop: str, run: dict) -> str:
    """What to do next (HINTS); a board reset says whether ROMFS0 was put back or nothing had been written (lead 2,
    card 7: a no-write card's text said "the job put ROMFS0 back")."""
    if run.get("board") == "ae3" and run.get("ae3_route") == "romfs0" and stop in AE3_ROMFS_HINTS:
        return AE3_ROMFS_HINTS[stop]
    if run.get("board") == "ae3" and stop in AE3_HINTS:
        return AE3_HINTS[stop]
    if stop == RESTORE_FAILED and "raw repl" in str(run.get("error", "")).lower():     # QE 11, card 10
        return ("the board is on USB but does not enter its raw REPL (it hung): nothing more can be asked of it. Run "
                "nothing more on the rig; replug its USB or power-cycle the Pi's USB (a physical step: Nick), then a "
                "restore-only card, reviewed by QE, before anything else")
    if stop == BOARD_RESET and not run.get("restores"):
        return ("the N6 reset itself during the timing (its port dropped or it showed its bootloader). Nothing had "
                "been written to it, so nothing was restored; the end step booted it and reset it. The message names "
                "the last stage that answered: report it")
    return HINTS.get(stop, "see the job log")


def _put_back(run: dict) -> str:
    """What the end of the card put back, per board (QE PR 145 nit 1): the N6's ROMFS0 target, the AE3's /flash files."""
    if not run.get("restores"):
        return ""
    if run.get("board") == "ae3" and run["restores"][-1].get("target"):       # the ROMFS0 route (bite 5b-ii-b)
        return " The AE3's ROMFS0 was put back from the backup."
    if run.get("board") == "ae3":
        return " Our files were removed from the AE3's /flash."
    return f" ROMFS0 was put back from {run['restores'][-1].get('target', 'the backup')}."


def _several(board, c: dict, folder: Path, run: dict, window: int) -> dict:
    """S7 bite 6: one window of a several-models card, one line in several.jsonl. Loaded together while they fit; the
    first `no_room` says why in run.json and every window from then on runs them one after the other."""
    names = [m["name"] for m in c["models"]]
    t = None
    if run.setdefault("several", {}).get("mode") != "one after the other":
        try:
            t = {"mode": "together", **board.together(names, c["n"])}
            run["several"]["mode"] = "together"
        except BoardError as e:
            if e.stop != NO_ROOM:
                raise
            run["several"] = {"mode": "one after the other", "why": str(e), "window": window}
            _write(folder / "run.json", run)
    if t is None:
        t = {"mode": "one after the other", **board.sequence(names, c["n"])}
    with open(folder / "several.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"window": window, "at": _now(), **t}) + "\n")
    return t


def _close(board) -> None:
    """End the agent's process on the Pi (a PiBoard); the fake board has nothing to close."""
    close = getattr(board, "close", None)
    if close:
        close()


def _clear_tiles(board, run: dict):
    """D116a (lead 6): the run's RAM tile folder removed, rig-logged (`clear_tiles`), on EVERY way out of a run, also
    when the camera's own restore already failed (unit 1, card 24: that path skipped the end step, so the removal was
    never asked or logged). Returns a BoardError when it was not removed, else None; asked at most once."""
    if not getattr(board, "tiles_dir", None):
        return None
    try:
        run["tiles_cleared"] = board.clear_tiles()
        return None
    except BoardError as e:
        board.tiles_dir = None                       # not asked again; the error says it is left
        run["tiles_cleared"] = {"removed": False, "error": str(e)}
        return BoardError(RESTORE_FAILED, f"the RAM tile folder was not removed: {e}")


def _end_restore(board, run: dict, keep: bool = False):
    """Lead call (lead 2, PR 123): every N6 card ends with ROMFS0 put back from the backup and read back, pass or
    fail, then a hard reset of the booted board so its own main.py runs again (lead 2, after PR 123): the board is
    left as found. Returns the BoardError of either step, or None."""
    if board is None or getattr(board, "kind", "") not in ("n6", "ae3"):     # the AE3: our /flash files (bite 5a)
        return None
    if not getattr(board, "reached", True) and not getattr(board, "image_on_board", False):
        return None                       # the board never answered: nothing to restore or reset (QE PR 126 nit 2)
    cleared = _clear_tiles(board, run)              # D116a (lead 6): the run's RAM tile folder goes first
    try:
        if keep and getattr(board, "image_on_board", False):
            # D146 (Nick: "deploy should leave it"): a kept card that ended well leaves our models on the board
            run["kept_on_board"] = sorted(getattr(board, "flash_names", {}).values()) or sorted(
                getattr(board, "loaded", {}) or getattr(board, "rom_names", {}) or [])
            from app.bench import riglog          # QE nit 1: the log says why no restore follows the load
            with riglog.change(board.data_dir, board.unit.name, board.kind,
                               f"kept on board (D146), restore skipped: {', '.join(run['kept_on_board'])}",
                               "a Test or another Install on the Deploy page (each clears ours first), or a restore-only "
                               "card", fake=board.unit.fake):
                pass
        elif getattr(board, "image_on_board", False):
            board.restore()
        if getattr(board, "ended_in_exec", False) and not keep:        # Q3 (QE PR 156): a fresh session lists /flash first
            run["end_listing"] = board.end_listing()
        run["finish"] = board.finish()
        return cleared
    except BoardError as e:
        if e.stop != RESTORE_FAILED:
            e = BoardError(e.stop, f"the end-of-card hard reset failed: {e}")
        return e
    finally:
        run["restores"] = list(getattr(board, "restores", []))


def _start_meter(job, cfg, unit, c, folder, run, board=None):
    """S7 bite 7 (D86): the unit's meter on the card's board, writing power.jsonl while the windows run; None (and
    why, in run.json) when it is not measured. A several-models card is not metered yet."""
    from app.bench import meter as meters
    mc = cfg.bench.meters.get(unit.name)
    why = "several-models runs are not metered yet" if c.get("several") else meters.why_not(mc, unit.name, c["board"])
    if why:
        run["meter_why"] = why
        return None
    if run.get("meter") and run["meter"] != mc.record(c["board"]):     # QE 13 (PR 176) nit 2: never mix two settings
        raise RuntimeError(f"the meter for {unit.name} changed since this run started ({run['meter']} then, "
                           f"{mc.record(c['board'])} now): not resumed, so its power.jsonl keeps one setting. Run the "
                           "card again as a new run.")
    try:                                  # a meter that cannot start is "not measured", never a failed card (D86)
        m = meters.open_meter(mc, board=board, **job.get("fake_meter", {}))
        m.start(folder / "power.jsonl", c["board"], mc.channels[c["board"]])
    except (BoardError, ValueError) as e:
        run["meter_why"] = f"the {mc.kind} meter did not start: {e}"
        run.pop("meter", None)
        _write(folder / "run.json", run)
        return None
    run["meter"] = mc.record(c["board"])
    _write(folder / "run.json", run)
    return m


def _fake_settings(job, cfg, unit, c) -> dict:
    """The fake board's settings from the job. With the fake meter on, a fake window lasts FAKE_WINDOW_S unless the
    job says otherwise: the fake board answers at once, and a window shorter than one sample has no power rows."""
    fake = dict(job.get("fake", {}))
    if unit.fake and c["board"] in getattr(cfg.bench.meters.get(unit.name), "channels", {}) and not c.get("several"):
        fake.setdefault("delay_s", FAKE_WINDOW_S)
    return fake


FAKE_WINDOW_S = 0.5


def _images_stage(board, c: dict, folder: Path, ctl) -> bool:
    """D116: after the seeded windows, each card image prepared for each model as the evaluate job does (D90:
    `app.evaluate.worker.cut`, the model's eval factor and overlap, its canvas), every tile through the board, the raw
    outputs saved on the laptop: outputs/<model>/<n>.npz (one array per output, tiles stacked) and a line in
    images.jsonl. An image already on disk is skipped (Resume); the image file must still be the card's (sha256).
    Returns True when Pause was asked (between images)."""
    import time

    import numpy as np

    from app.evaluate.worker import cut
    spec = c["images"]
    board.run_tag = folder.name                    # D116a: names the run's RAM tile folder on a camera's Pi
    done = {(x.get("model"), x.get("n")) for x in runs.windows_done(folder, "images.jsonl")}
    total, i = len(spec["images"]) * len(c["models"]), len(done)
    for m in c["models"]:
        prep = spec["prep"][m["name"]]
        (folder / "outputs" / m["name"]).mkdir(parents=True, exist_ok=True)
        for n, im in enumerate(spec["images"]):
            if (m["name"], n) in done:
                continue
            if ctl.pause_requested():
                return True
            if cards.sha256_file(im["path"]) != im["sha256"]:
                raise RuntimeError(f"image {im['path']} changed since card {c['number']} was written; write a new card")
            take = getattr(getattr(board, "transport", None), "take_usb_resets", lambda: [])
            take()                                     # D126: only this image's resets go on its line
            t0 = time.perf_counter()
            sample = cards.image_sample(im)            # D123: a project frame's own labels and greyed regions
            got, size, tiles_ = cut(sample, prep["factor"], prep["canvas"], prep["overlap"])
            outs = board.infer_tiles(m["name"], [tile for _, _, tile in tiles_])
            arrays = {f"out{k}": np.stack([o[k] for o in outs]) for k in range(len(outs[0]))}
            rel = f"outputs/{m['name']}/{n}.npz"
            tmp = folder / f"{rel}.tmp.npz"
            np.savez(tmp, **arrays)
            os.replace(tmp, folder / rel)
            line = {"model": m["name"], "n": n, "file": im["file"], "sha256": im["sha256"], "scale": got["scale"],
                    "resized": list(size), "tiles": [[ox, oy] for ox, oy, _ in tiles_], "outputs": rel,
                    "shapes": {k: list(v.shape) for k, v in arrays.items()}, "dtypes": {k: str(v.dtype) for k, v in
                                                                                   arrays.items()},
                    "seconds": round(time.perf_counter() - t0, 3), "at": _now()}
            resets = take()
            if resets:                                 # card 62: the reset happened inside an image step
                line.update(usb_reset=True, usb_resets=resets)
            with open(folder / "images.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(line) + "\n")
            i += 1
            jw.emit("item", i=i, n=total, name=f"image {n + 1}, {m['name']}", seconds=line["seconds"])
    return False


def _idle_then_busy(meter) -> dict:
    """Metered: wait for the idle baseline (10 s ending 1 s before the window), then stamp t0."""
    if meter is None:
        return {}
    import time
    time.sleep(meter.mc.idle_s + 1.0)
    if meter.mc.kind == "fake":              # only the fake meter has this switch (QE 14, PR 177)
        meter.busy = True                     # the fake meter shows the load while the window runs
    return {"t0": round(time.time(), 3)}


def _end_busy(meter, stamps: dict) -> dict:
    if meter is None:
        return stamps
    import time
    t1 = round(time.time(), 3)
    if meter.mc.kind == "fake":              # only the fake meter has this switch (QE 14, PR 177)
        meter.busy = False
    return {**stamps, "t1": t1}


def _stop_meter(meter) -> None:
    if meter is not None:
        meter.stop()


def _meter_check(job, cfg, unit, c, folder, run) -> None:
    """A known-load check card (D86): the meter on the board's channel for the card's seconds; pass or fail is saved
    in bench/meter_checks.jsonl, and only a pass makes later runs on that channel "validated"."""
    from app.bench import meter as meters
    mc, want = cfg.bench.meters.get(unit.name), c["meter_check"]
    why = meters.why_not(mc, unit.name, c["board"])
    if not why and mc.channels[c["board"]] != want["channel"]:
        why = f"the meter now lists channel {mc.channels[c['board']]} for the {c['board']}, not the card's {want['channel']}"
    if why:
        run.update(outcome="stopped: refused", ended=_now(), error=f"not run: {why}. Nothing was read.")
        _write(folder / "run.json", run)
        raise RuntimeError(f"the known-load check was not run: {why}. Write a new card.")
    jw.emit("progress", message=f"reading the meter for {want['seconds']:g} s with {want['load_what']}")
    session = None if mc.kind == "fake" else _agent_session(cfg, unit, folder)    # QE 14 (PR 194): the INA3221's
    try:
        result = meters.known_load(mc, c["board"], want["expected_mW"], want["tolerance_pct"], want["seconds"],
                                   folder, session=session, **job.get("fake_meter", {}))
    except (BoardError, ValueError) as e:
        run.update(outcome="stopped: meter_failed", ended=_now(), error=f"the {mc.kind} meter did not start: {e}")
        _write(folder / "run.json", run)
        raise RuntimeError(f"the known-load check did not run: the {mc.kind} meter did not start: {e}. Nothing was "
                           "saved as a check.") from None
    finally:
        _close(session)
    result.update(at=_now(), load_what=want["load_what"], load_source=want.get("load_source"), card=c["number"],
                  run_id=folder.name)
    meters.save_check(cfg.data_dir, result)
    run.update(outcome="done", ended=_now(), meter_check=result)
    _write(folder / "run.json", run)
    mean = "no rows" if result["mean_mW"] is None else f"{result['mean_mW']:.1f} mW"
    jw.emit("done", message=f"known-load check {'PASS' if result['passed'] else 'FAIL'}: mean {mean} against "
                            f"{want['expected_mW']:g} mW ± {want['tolerance_pct']:g} %")


def _agent_session(cfg, unit, folder):
    """The unit's bench agent alone (no board work, no runtime install), for a meter read on its Pi: a known-load
    check card. The agent is copied first if it changed (its own logged rig change, as on any card)."""
    from app.bench.pi_board import PiBoard
    from app.bench.transport import SshTransport
    session = PiBoard(unit, cfg.data_dir, SshTransport(unit, cfg.bench.field_units, log=folder / "agent.log"))
    if not session.transport.agent_current():
        session.install_agent()
    session.hello = session.transport.start()
    return session


def _power_cycle(job, cfg, unit, folder, run) -> None:
    """A power-cycle card: the cycle, its result in run.json; a stop rule ends the job with what to do next."""
    from app.bench import power
    fake = unit.fake
    ssh = power.FakeRig(**job.get("fake_rig", {})) if fake else power.Ssh(unit, cfg.bench.field_units)
    try:
        result = power.power_cycle(ssh, cfg.data_dir, unit, folder, emit=lambda m: jw.emit("progress", message=m),
                                   **({"sleep": lambda s: None, "every_s": 1.0} if fake else {}))
    except BoardError as e:
        run.update(outcome=f"stopped: {e.stop}", ended=_now(), error=str(e))
        _write(folder / "run.json", run)
        raise RuntimeError(f"stop rule {e.stop}: {e}.") from None
    except Refused as e:
        run.update(outcome="stopped: refused", ended=_now(), error=str(e))
        _write(folder / "run.json", run)
        raise RuntimeError(f"refused: {e} Nothing was done on the rig.") from None
    run.update(outcome="done" if not result["problems"] else "done with problems", ended=_now(), power=result)
    _write(folder / "run.json", run)
    jw.emit("done", message=f"the rig was back {result['back_s'] // 60} min {result['back_s'] % 60} s after the "
                            f"shutdown; services {'all active' if all(v == 'active' for v in result['services'].values()) else result['services']}; "
                            f"cameras {result['cameras']['ae3']} AE3, {result['cameras']['n6']} N6"
                            + (f". Check: {'; '.join(result['problems'])}" if result["problems"] else ""))


def main() -> None:
    job = jw.load_job()
    ctl = jw.listen()
    cfg = config.load(job["config"])
    if not cfg.ok:
        raise RuntimeError("the settings file has a problem: " + "; ".join(cfg.problems))
    data_dir, folder = cfg.data_dir, runs.run_dir(cfg.data_dir, job["run_id"])
    c = cards.load(data_dir, job["card"])
    if not c["reviewed"] or c["sha256"] != job["card_sha256"]:
        raise RuntimeError(f"card {job['card']} changed or lost its review after Run was pressed; write a new card")
    unit = cfg.bench.unit(c["unit"])                      # refused here too if [bench] changed meanwhile
    for m in c["models"]:
        if cards.sha256_file(m["path"]) != m["sha256"]:
            raise RuntimeError(f"model file {m['path']} changed since card {c['number']} was written; write a new card")
    img = c.get("romfs_image")
    if img and (not Path(img["path"]).is_file() or cards.sha256_file(img["path"]) != img["sha256"]):
        raise RuntimeError(f"ROMFS0 image {img['path']} changed or went missing since card {c['number']} was written; "
                           "write a new card")
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder / "card.json").is_file():
        _write(folder / "card.json", c)
    run = json.loads((folder / "run.json").read_text()) if (folder / "run.json").is_file() else {
        "card": c["number"], "card_sha256": c["sha256"], "unit": unit.name, "board": c["board"],
        "fake": unit.fake, "models": c["models"], "windows": c["windows"], "n": c["n"], "started": _now(),
        **({"ae3_route": c.get("ae3_route", "flash")} if c["board"] == "ae3" else {})}
    run["job_id"] = job.get("job_id")             # the page reads the job's state (a Cancel ends the worker at once)
    if c.get("power_cycle"):                          # the rig's power cycle (app/bench/power.py): no board is opened
        return _power_cycle(job, cfg, unit, folder, run)
    if c.get("meter_check"):                          # S7 bite 7b: the meter's known-load check; no board is opened
        return _meter_check(job, cfg, unit, c, folder, run)
    try:
        board = open_board(unit, c["board"], data_dir, bench=cfg.bench, log_dir=folder,
                           each_inference=bool(c.get("each_inference")),
                           **board_settings(c, unit), **_fake_settings(job, cfg, unit, c))
        run["board_info"] = board.info()
        if c.get("restore_only"):                         # the rehearsal card (N6; AE3, bite 5b-ii-b): the restore only
            r = board.restore_backup() if c["board"] == "ae3" else board.restore()
            failed = _end_restore(board, run)             # restored already: the hard reset only
            if failed:
                raise failed
            run.update(outcome="done", ended=_now(), restores=list(board.restores))
            _write(folder / "run.json", run)
            _close(board)
            jw.emit("done", message=f"ROMFS0 restored from {r.get('target', 'the backup')}: read back identical "
                                    f"({r['readback_sha256'][:16]}…), /rom lists {len(r['rom'])} entries")
            return
        if c.get("romfs_image"):                          # D82f: a whole given ROMFS0 image (OpenMV's stock one)
            img = c["romfs_image"]
            loaded = board.load_image(img["path"], img["sha256"], c.get("rom_models", []))
            run["image"] = {"path": img["path"], "sha256": img["sha256"], "bytes": img["bytes"],
                            "readback_sha256": loaded.get("readback_sha256"), "rom": loaded.get("rom")}
        elif c.get("rom_models"):                         # models already in /rom (N6 after card 6; AE3): no write
            loaded = board.use_rom(c["rom_models"])
        else:
            if c.get("clear_ours_first"):                 # D146: a kept install's files go first (AE3 /flash)
                run["cleared_first"] = board.clear_ours()["cleared"]
            loaded = board.load_several([Model(m["name"], m["path"]) for m in c["models"]])
        timed = c["models"] or [{"name": n, "rom": True} for n in c.get("rom_models", [])]
        run["route"] = loaded.get("route", "")
        run.update(outcome="running", ended=None)
        _write(folder / "run.json", run)
        done = {(w.get("window"), w.get("model")) for w in runs.windows_done(folder)}
        n_windows = c["windows"] + (1 if c.get("end_window") else 0)   # + the end window, timed apart (Lead call)
        total, i = n_windows * len(timed), len(done)
        if c.get("several"):                              # S7 bite 6: one line per window for all the models
            done = {(w.get("window"), m["name"]) for w in runs.several_done(folder) for m in timed}
            total, i = n_windows, len(runs.several_done(folder))
        if c.get("probe_sessions") and c.get("probe_when") == "before" and not done:
            _sessions(board, c, folder, "before")      # Q0: after the copy, before any model work
        meter = _start_meter(job, cfg, unit, c, folder, run, board)   # S7 bite 7 (D86): None = "not measured"
        for window in range(1, n_windows + 1):
            if ctl.pause_requested():                     # Pause after a window (D84)
                _stop_meter(meter)
                failed = _end_restore(board, run)         # an N6 is left as found; Resume loads again
                if failed:
                    raise failed
                run["outcome"] = "paused"
                _write(folder / "run.json", run)
                _close(board)
                jw.emit("paused")
                return
            if c.get("several"):
                if (window, timed[0]["name"]) not in done:
                    t = _several(board, c, folder, run, window)
                    i += 1
                    jw.emit("item", i=i, n=total, name=f"window {window}, {t['mode']}",
                            seconds=round(runs.several_ms(t) / 1000, 3))
                continue
            for m in timed:
                if (window, m["name"]) in done:
                    continue
                last = window == n_windows and m is timed[-1]
                stamps = _idle_then_busy(meter)               # metered: the idle baseline, then t0 (laptop clock)
                t = (board.time(m["name"], c["n"], last=True) if last and getattr(board, "end_in_exec", False)
                     else board.time(m["name"], c["n"]))       # Q3: the AE3's last timing also ends the card
                stamps = _end_busy(meter, stamps)
                each = t.pop("ms_each", None)                 # lead 6: the list apart, its figures in the line
                if each is not None:
                    t.update(runs.each_figures(each))
                    with open(folder / "inferences.jsonl", "a", encoding="utf-8") as f:
                        f.write(json.dumps({"window": window, "model": m["name"], "ms_each": each}) + "\n")
                with open(folder / "timing.jsonl", "a", encoding="utf-8") as f:
                    f.write(json.dumps({"window": window, "model": m["name"], "at": _now(), **t, **stamps,
                                        **({"end_window": True} if window > c["windows"] else {})}) + "\n")
                i += 1
                jw.emit("item", i=i, n=total, name=f"window {window}, {m['name']}",
                        seconds=round(t["ms_mean"] * t["n"] / 1000, 3))
        if c.get("probe_sessions") and c.get("probe_when") == "after":
            _sessions(board, c, folder, "after")       # Q1/Q2: after the windows, before the end step
        if c.get("images") and _images_stage(board, c, folder, ctl):     # D116: a stage of its own, after the windows
            _stop_meter(meter)
            failed = _end_restore(board, run)
            if failed:
                raise failed
            run["outcome"] = "paused"
            _write(folder / "run.json", run)
            _close(board)
            jw.emit("paused")
            return
        _stop_meter(locals().get("meter"))
    except BoardError as e:
        _stop_meter(locals().get("meter"))
        board = locals().get("board")
        if e.stop != RESTORE_FAILED:                      # a failed restore is not tried twice
            failed = _end_restore(board, run)
            if failed:
                e = BoardError(failed.stop, f"{e} — and then the end of the card did not finish: {failed}",
                               e.detail)          # QE 11, card 8: run.json keeps the first error's stage
        else:                                             # card 24: the tile folder still goes, logged
            left = _clear_tiles(board, run)
            if left:
                e = BoardError(e.stop, f"{e} — and {left}", e.detail)
        _close(board)
        if e.detail.get("stage_failed"):                  # the N6's stages: which one, and the last that answered
            run["stage"] = {k: e.detail[k] for k in ("stage_failed", "stage_name", "last_stage", "printed")
                            if k in e.detail}             # printed: its marker came, then it hung (QE 11, card 10)
        if e.detail.get("usb_resets"):                    # D126: a step that stopped after its USB reset
            run["usb_resets_stopped"] = e.detail["usb_resets"]
        run.update(outcome=f"stopped: {e.stop}", ended=_now(), error=str(e),
                   restores=getattr(locals().get("board"), "restores", []))     # the N6's built-in restore (bite 4b)
        _write(folder / "run.json", run)
        raise RuntimeError(f"stop rule {e.stop}: {e}. Next: {hint(e.stop, run)}. "
                           "The windows already timed are kept.") from None
    except Refused as e:                  # e.g. the alias now resolves to a field unit (QE PR 112 nit 2)
        _stop_meter(locals().get("meter"))
        try:
            _clear_tiles(locals().get("board"), run)
        except Refused:
            pass
        _close(locals().get("board"))
        run.update(outcome="stopped: refused", ended=_now(), error=str(e))
        _write(folder / "run.json", run)
        raise RuntimeError(f"refused: {e} Nothing more was done on the unit; the windows already timed are kept.") from None
    except Exception as e:                # QE PR 123: any other exit (a full disk, a bad answer) still ends restored (D82c)
        _stop_meter(locals().get("meter"))
        board = locals().get("board")
        failed = _end_restore(board, run)
        _close(board)
        note = (f" The end of the card did not finish: {failed}. Next: {hint(failed.stop, {**run, "error": str(failed)})}."
                if failed else _put_back(run))
        run.update(outcome=f"stopped: {failed.stop if failed else 'error'}", ended=_now(),
                   error=f"{type(e).__name__}: {e}.{note}")
        try:
            _write(folder / "run.json", run)
        except OSError:
            pass                          # the disk may be the fault; the job's error still says it all
        raise RuntimeError(f"the run stopped on an error the board did not report: {type(e).__name__}: {e}.{note} "
                           "The windows already timed are kept.") from None
    failed = _end_restore(board, run, keep=bool(c.get("keep_on_board")))
    _close(board)
    if failed:
        run.update(outcome=f"stopped: {failed.stop}", ended=_now(), error=str(failed))
        _write(folder / "run.json", run)
        raise RuntimeError(f"stop rule {failed.stop}: every window was timed, but the end of the card (restore, then "
                           f"hard reset) did not finish: {failed}. Next: {hint(failed.stop, {**run, "error": str(failed)})}.") from None
    run.update(outcome="done", ended=_now())
    _write(folder / "run.json", run)
    if c.get("several"):
        v = runs.several_summary(folder)
        return jw.emit("done", message=f"{v['mode']}: median {v['median_ms']:.2f} ms for one inference of each model over "
                                       f"{v['windows']} windows, peak {v['peak_bytes']} B" if v["median_ms"] is not None
                       else f"{v['mode']}: {v['windows']} windows")
    s = runs.summary(folder)["models"]
    jw.emit("done", message="; ".join(f"{k}: median {v['median_ms']:.2f} ms over {v['windows']} windows" + (
        f", {v['energy']['gross_mJ']:.2f} mJ gross per inference" if v["energy"].get("gross_mJ") is not None else "")
                                      for k, v in s.items() if v["median_ms"] is not None) or "done")


if __name__ == "__main__":
    jw.run(main)
