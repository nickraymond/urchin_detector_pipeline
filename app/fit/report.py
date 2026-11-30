"""The one-page "what runs where" report (S7 bite 8b; build2 spec §First result): which kinds run on which camera and
why not, and the several-models headline per camera. Built from the same table, measured numbers (bite 8a) and
stored-together check (S6 bite 4b) as the page; reads only.

Per kind and camera: the compiler headline (permissive candidates only, SPEC hard constraint 6) with the candidates
that run, each with its measured figure where the bench timed it, else its estimate; and every candidate that does not
run with its reason. "What it decides" (spec): a kind is trained for a camera only if it runs there (each camera says whether a
candidate of the kind was timed there or the compiler's result is all there is yet); a kind that runs
on no camera stays a laptop reference.

Several models per camera (spec: "both at once", "one after the other" or "one kind only"): a camera where fewer
than two kinds run is "one kind only" (or "no kind runs"), from the compiler results. Otherwise the headline comes
from the board (S7 bite 6c): the several-models runs of the camera's best of each kind (`several_runs`). A run
answers when it is done with a median (D83: 3 windows of its final mode), or stopped with `no_room` (even one alone
did not load in the script; QE 13: stage 2's, before any window). The headline is the better answer of the all-three
run and the detector + segmenter pair's (the MVP's two models), named by its set, with both sets' answers (D108);
where neither has one, it stays "not decided yet" (D107). Several runs of one set
(another method or AE3 route) are all listed; the best answer is the headline. It is never guessed."""

from __future__ import annotations

from pathlib import Path

from app import sidecars
from app.bench import run as bench_runs
from app.evaluate import combined
from app.fit import convert, table

RUNS = ("runs", "partly")


def _entry(c: dict) -> dict:
    m = c.get("measured") or {}
    fig = (m.get("figures") or [None])[0]
    return {"key": c["key"], "headline": c["headline"], "why": c["why"], "mark": c["mark"],
            "measured": fig, "estimate_ms": (c["fit"] or {}).get("estimate_ms")}


def kinds(rows: list[dict]) -> list[dict]:
    """Per kind: per camera the headline, the candidates that run and those that do not (with why), and the cameras it
    is trained for."""
    out = []
    for row in rows:
        cells = {}
        for cam in convert.CAMERA_ORDER:
            cell = row["cells"][cam]
            cands = [c for c in cell["candidates"] if c["mark"] is None]
            cells[cam] = {"code": cell["code"], "headline": cell["headline"],
                          "run": [_entry(c) for c in cands if c["code"] in RUNS],
                          "not": [_entry(c) for c in cands if c["code"] == "no"],
                          "untried": [c["key"] for c in cands if c["code"] == "not_tried"],
                          "marked": cell["best_marked"] and _entry(cell["best_marked"])}
        out.append({"kind": row["kind"], "label": row["label"], "cells": cells,
                    "trained_for": [cam for cam in convert.CAMERA_ORDER if cells[cam]["code"] in RUNS],
                    "timed_on": [cam for cam in convert.CAMERA_ORDER if any(e["measured"] for e in cells[cam]["run"])]})
    return out


# a several-models run's answer (S7 bite 6), best first, and the spec's headline for it
ANSWERS = ("together", "one after the other", "no_room")
HEADLINES = {"together": "both at once", "one after the other": "one after the other", "no_room": "one kind only"}
MVP_PAIR = ("Detector", "Segmenter")          # spec: "The MVP puts two models on a camera (detector + segmenter)"


def several_runs(dirs: list[Path], own: Path) -> list[dict]:
    """Every several-models run (S7 bite 6) on a real unit in these data folders that answers (D108): done with every
    window of the card complete and a median of its final mode (D83), or stopped with `no_room` (an answer, not a
    fault). A stall, restore_failed or any other stop, and fake units, are left out."""
    out = []
    for d in dirs:
        top = Path(d) / "bench"
        for p in sorted(sidecars.real(top.glob("*/run.json"))) if top.is_dir() else []:
            run, card = combined._read(p) or {}, combined._read(p.parent / "card.json") or {}
            if run.get("fake") or not card.get("several"):
                continue
            v = bench_runs.several_summary(p.parent)
            # QE 13 (PR 178): only "even one alone does not load" (the Pi: "alone does not load"; on a camera since card
            # 43b, the sequence's first load in its fresh exec), before any window completed, is the answer "one kind
            # only"; "did not load again" / "did not load after them" or a no_room after completed windows is not a
            # clean end, left out as a stall is
            if run.get("outcome") == "stopped: no_room":
                if "alone does not load" not in (run.get("error") or "") or bench_runs.several_done(p.parent):
                    continue
                answer = "no_room"
            elif (run.get("outcome") == "done" and v and v["median_ms"] is not None       # D108: ended clean,
                  and v["windows"] + ((v.get("earlier") or {}).get("windows") or 0) == card.get("windows")):  # all windows
                answer = "together" if v["mode"] == "together" else "one after the other"
            else:
                continue
            here = Path(d) == Path(own)
            out.append({"run": p.parent.name, "folder": str(d), "card": run.get("card"), "board": run.get("board"),
                        "method": combined.method(card), "answer": answer, "summary": v, "error": run.get("error"),
                        "keys": sorted(combined.speed_key(m["name"]) for m in card.get("models", [])),
                        "href": f"/bench/cards/{run['card']}#run-{p.parent.name}"
                                if here and run.get("card") is not None else None})
    return out


def _measured(combo: dict, best: dict, runs: list[dict], cam: str) -> list[dict]:
    """The runs of exactly this combination on this camera (a model is matched by its speed key, as the plain
    timing is: the class count does not change it), best answer first."""
    keys = sorted(combined.speed_key(best[label]["key"]) for label in combo["labels"])
    return sorted((r for r in runs if r["board"] == cam and r["keys"] == keys), key=lambda r: ANSWERS.index(r["answer"]))


def _why(r: dict, labels) -> str:
    v, what = r["summary"] or {}, " + ".join(labels)
    if r["answer"] == "together":
        return (f"{what} loaded together on the board ({r['method']}): one inference of each {v['median_ms']:.2f} ms, "
                f"peak memory {_bytes(v.get('peak_bytes'))}")
    if r["answer"] == "one after the other":
        return (f"{what} did not fit in memory together; one after the other in one wake-up ({r['method']}): "
                f"{v['wake_ms']:.2f} ms with loads and unloads" if v.get("wake_ms") is not None else
                f"{what} did not fit in memory together; one after the other ({r['method']})")
    return f"{what}: even one alone did not load in the several-models script ({r['method']}): {r['error'] or 'no_room'}"


def _set_name(combo: dict, n: int) -> str:
    """How the why line names a set: "all three", or its kinds ("detector + segmenter")."""
    return "all three" if n == 3 and len(combo["labels"]) == 3 else " + ".join(combo["labels"]).lower()


def _bytes(b) -> str:
    return "not read" if b is None else table.mib(b)


def several(rows: list[dict], together: dict, runs: list[dict] = ()) -> dict:
    """Per camera the several-models headline and why, beside the laptop's stored-together answer and each
    combination's runs on the board (S7 bite 6c)."""
    out = {}
    for cam in convert.CAMERA_ORDER:
        t = together[cam]
        n = len(t["best"])
        combos = [{**c, "runs": _measured(c, t["best"], runs, cam)} for c in t["combos"]]
        for c in combos:
            c["answer"] = c["runs"][0]["answer"] if c["runs"] else None
        src = None                          # D108: the run a measured headline came from, named beside it
        if n == 0:
            head, why = "no kind runs", "no candidate of any kind runs on this camera"
        elif n == 1:
            head, why = "one kind only", f"only {next(iter(t['best']))} has a candidate that runs here"
        else:
            full = next(c for c in combos if len(c["labels"]) == n)
            pair = next((c for c in combos if tuple(c["labels"]) == MVP_PAIR), None)
            # D108 as amended (lead 6): the better answer of the all-three run and the detector + segmenter pair run
            # (a tie: all three), named by its set; the why line names both sets' answers
            sets = [(c, _set_name(c, n)) for c in ([full, pair] if n == 3 and pair else [full])]
            measured = [(c, name) for c, name in sets if c["runs"]]
            pick, pick_name = min(measured, key=lambda x: ANSWERS.index(x[0]["answer"])) if measured else (None, None)
            if pick is None:
                head, src = "not decided yet", None
                why = ("no several-models run of these on the board yet (the rig cards, TRACKER S7 bite 6); "
                       "the headline needs one (D107)")
            else:
                head, src = HEADLINES[pick["answer"]], pick["runs"][0]
                others = [f"{name}: {HEADLINES[c['answer']] if c['runs'] else 'not run on the board yet'}"
                          for c, name in sets if c is not pick]
                why = "; ".join([f"{head} ({pick_name})"] + others) + ". " + _why(src, pick["labels"])
        fit = [c for c in t["combos"] if c["fits"]]
        out[cam] = {"headline": head, "why": why, "source": src, "best": t["best"], "combos": combos, "note": t["note"],
                    "stored": (None if not t["combos"] else
                               f"{len(fit)} of {len(t['combos'])} combinations fit side by side"
                               if all(c["fits"] is not None for c in t["combos"]) else "limit not known")}
    return out
