"""Suggested clips from the screen's index (sprint SC bite 2, D102). Pure rules plus the
screen's own class list; nothing here decodes a video or loads a model.

A screen class is a name, its prompts and a threshold. Its score on a still is the highest score
of its prompts. A near-duplicate window takes the scores of the screened still before it (QE PR
163), so a long still scene stays one stretch of hits. Clip rule (D102): stills at or above the
threshold are hits; hits less than 6 s apart are joined; each clip is padded by 2 s, made at
least 4 s long and kept inside the video.

The class list lives in <project>/screen_classes.json (outside screen/, so it stays when an index
made with other settings is moved aside); by default it is the
project's object classes, one per prompt set (purple, red and black urchin share "urchin").
"""

from __future__ import annotations

from pathlib import Path

from app.screen import index, jsonfile

THRESHOLD = 0.24          # D102: every class, new ones included
GAP_S, PAD_S, MIN_S = 6.0, 2.0, 4.0
MAX_NAME = 60


class SuggestError(ValueError):
    """A class list that cannot be saved; the message says what to fix."""


def classes_path(folder: Path) -> Path:
    return Path(folder) / "screen_classes.json"


def default_classes(folder: Path) -> list[dict]:
    """The project's object classes as screen classes: one per prompt set, named by the SAM
    group when classes share one (D18: the urchin types share the prompt "urchin")."""
    from app.sam import classes
    out: dict[tuple, dict] = {}
    for c in classes.ensure(Path(folder))["classes"]:
        if c.get("kind") != "object" or not c.get("prompts"):
            continue
        key = tuple(c["prompts"])
        if key not in out:
            out[key] = {"name": c.get("sam_group") or c["name"], "prompts": list(c["prompts"]),
                        "threshold": THRESHOLD}
    return list(out.values())


def check(rows: list[dict]) -> list[dict]:
    """The list as it will be saved, or SuggestError naming the row."""
    out, names = [], set()
    for i, r in enumerate(rows, 1):
        name = str(r.get("name") or "").strip()
        prompts = [p.strip() for p in (r.get("prompts") or []) if str(p).strip()]
        try:
            thr = float(r.get("threshold", THRESHOLD))
        except (TypeError, ValueError):
            thr = -1.0
        if not name or len(name) > MAX_NAME:
            raise SuggestError(f"Class {i}: give it a name of 1-{MAX_NAME} characters.")
        if name.lower() in names:
            raise SuggestError(f"Class {i}: the name {name!r} is used twice.")
        if not prompts:
            raise SuggestError(f"Class {name!r}: give at least one prompt (what to look for).")
        if not 0.0 <= thr <= 1.0:
            raise SuggestError(f"Class {name!r}: the threshold must be between 0 and 1.")
        names.add(name.lower())
        out.append({"name": name, "prompts": list(dict.fromkeys(prompts)), "threshold": round(thr, 3)})
    if not out:
        raise SuggestError("Keep at least one class to look for.")
    return out


def _check_file(data) -> list[dict]:
    return check(data["classes"])


def load_classes(folder: Path) -> list[dict]:
    """The saved list, or the defaults if none is saved. Raises jsonfile.Unreadable for a file
    that cannot be read (it is never replaced silently)."""
    rows = jsonfile.read(classes_path(folder), _check_file)
    return default_classes(folder) if rows is None else rows


def save_classes(folder: Path, rows: list[dict]) -> list[dict]:
    rows = check(rows)
    jsonfile.write(classes_path(folder), {"classes": rows}, _check_file)
    return rows


def prompts_of(rows: list[dict]) -> list[str]:
    return list(dict.fromkeys(p for r in rows for p in r["prompts"]))


def series(stills: list[dict], prompts: list[str]) -> list[tuple[float, float]] | None:
    """(time, class score) per decided window, duplicates carrying the previous screened
    still's scores; None if a screened still lacks one of the prompts (not screened for it)."""
    out, last = [], None
    for r in sorted(stills, key=lambda r: r["w"]):
        if r["status"] == "screened":
            sc = r.get("scores") or {}
            if any(p not in sc for p in prompts):
                return None
            last = max(sc[p] for p in prompts)
        if last is not None:
            out.append((float(r["t"]), last))
    return out


def clips_for(points: list[tuple[float, float]], threshold: float, duration_s: float) -> list[dict]:
    """D102's rule on one video's (time, score) points: [{start_s, end_s, score}], in order."""
    runs: list[list[float]] = []
    for t, s in sorted(points):
        if s < threshold:
            continue
        if runs and t - runs[-1][1] < GAP_S:
            runs[-1][1], runs[-1][2] = t, max(runs[-1][2], s)
        else:
            runs.append([t, t, s])
    dur = float(duration_s or 0) or (max((t for t, _ in points), default=0.0) + PAD_S)
    out: list[dict] = []
    for a, b, s in runs:
        a, b = max(0.0, a - PAD_S), min(dur, b + PAD_S)
        if b - a < MIN_S:                       # widen around the middle, inside the video
            c = (a + b) / 2
            a = min(max(0.0, c - MIN_S / 2), max(0.0, dur - MIN_S))
            b = min(dur, a + MIN_S)
        if out and a <= out[-1]["end_s"]:       # padding made two clips touch: one clip
            out[-1]["end_s"] = round(max(out[-1]["end_s"], b), 2)
            out[-1]["score"] = max(out[-1]["score"], round(s, 3))
            continue
        out.append({"start_s": round(a, 2), "end_s": round(b, 2), "score": round(s, 3)})
    return out


def suggest(folder: Path, videos: list[dict], rows: list[dict]) -> dict:
    """Per class: its clips per video code, and totals for the panel. `missing` counts the
    screened videos with no score for the class's prompts (a new or reworded class: Re-screen)."""
    folder = Path(folder)
    stills = {v["path_code"]: index.read_stills(folder, v["path_code"]) for v in videos}
    out = []
    for r in rows:
        per, n, secs, missing = {}, 0, 0.0, 0
        for v in videos:
            st = stills[v["path_code"]]
            if not st:
                continue
            pts = series(st, r["prompts"])
            if pts is None:
                missing += 1
                continue
            cl = clips_for(pts, r["threshold"], v["duration_s"])
            per[v["path_code"]] = cl
            n += len(cl)
            secs += sum(c["end_s"] - c["start_s"] for c in cl)
        out.append({**r, "clips": per, "n": n, "seconds": round(secs, 1), "missing": missing})
    return {"classes": out}


# --- bite 4: a threshold from accepts and rejects (D103) ---

KEEP = 0.90           # D103: the threshold that keeps 90 % of the accepted stills
MIN_ACCEPTED = 5      # never offer from a handful of stills (team rule: no recommendation from n = 1)


def offer(stills_by_code: dict[str, list[dict]], decisions: dict[str, list[dict]], row: dict) -> dict | None:
    """The threshold D103 offers for one class, or None until there are at least MIN_ACCEPTED
    accepted stills and one reject. Accepted / rejected stills: windows whose time lies in a span
    of this class that was accepted / rejected (a duplicate counts with its carried score).
    Returns {threshold, accepted, rejected, rejected_kept}."""
    acc, rej = [], []
    for code, decs in decisions.items():
        mine = [d for d in decs if d["class"] == row["name"]]
        if not mine:
            continue
        pts = series(stills_by_code.get(code, []), row["prompts"]) or []
        for t, s in pts:
            for d in mine:
                if d["start_s"] <= t <= d["end_s"]:
                    (acc if d["decision"] == "accept" else rej).append(s)
                    break
    if len(acc) < MIN_ACCEPTED or not any(d["class"] == row["name"] and d["decision"] == "reject"
                                          for decs in decisions.values() for d in decs):
        return None
    acc.sort()
    thr = acc[int(round((1 - KEEP) * len(acc), 6))]   # at least 90 % of accepted stills score >= thr
    return {"threshold": round(thr, 3), "accepted": len(acc), "rejected": len(rej),
            "rejected_kept": sum(s >= thr for s in rej)}
