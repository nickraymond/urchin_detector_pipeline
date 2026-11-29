"""The one-page "what runs where" report (S7 bite 8b; build2 spec §First result): which kinds run on which camera and
why not, and the several-models headline per camera. Built from the same table, measured numbers (bite 8a) and
stored-together check (S6 bite 4b) as the page; reads only.

Per kind and camera: the compiler headline (permissive candidates only, SPEC hard constraint 6) with the candidates
that run, each with its measured figure where the bench timed it, else its estimate; and every candidate that does not
run with its reason. "What it decides" (spec): a kind is trained for a camera only if it runs there (each camera says whether a
candidate of the kind was timed there or the compiler's result is all there is yet); a kind that runs
on no camera stays a laptop reference.

Several models per camera (spec: "both at once", "one after the other" or "one kind only"): a camera where fewer
than two kinds run is "one kind only" (or "no kind runs"); otherwise loaded together and run in one wake-up are the
board half (TRACKER S7 bite 6), not built, so the headline is "not decided yet" with the laptop's stored-together
answer beside it. It is never guessed."""

from __future__ import annotations

from app.fit import convert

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


def several(rows: list[dict], together: dict) -> dict:
    """Per camera the several-models headline and why, beside the laptop's stored-together answer."""
    out = {}
    for cam in convert.CAMERA_ORDER:
        t = together[cam]
        n = len(t["best"])
        if n == 0:
            head, why = "no kind runs", "no candidate of any kind runs on this camera"
        elif n == 1:
            head, why = "one kind only", f"only {next(iter(t['best']))} has a candidate that runs here"
        else:
            head = "not decided yet"
            why = ("loaded together (peak memory) and run in one wake-up are measured on the board in S7 bite 6, "
                   "not built yet")
        fit = [c for c in t["combos"] if c["fits"]]
        out[cam] = {"headline": head, "why": why, "best": t["best"], "combos": t["combos"], "note": t["note"],
                    "stored": (None if not t["combos"] else
                               f"{len(fit)} of {len(t['combos'])} combinations fit side by side"
                               if all(c["fits"] is not None for c in t["combos"]) else "limit not known")}
    return out
