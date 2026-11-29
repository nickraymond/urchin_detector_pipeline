"""Accept or reject a suggested clip (sprint SC bite 3, D102, D16).

An accepted suggestion becomes a normal clip in clips.json with the note `auto: <class> <score>`.
Where it overlaps any clip already there (hand-marked, or accepted earlier for any class) only
the parts outside are added, and parts shorter than D16's 0.5 s are dropped. Clips whose note does
not start with `auto:` are hand-marked and are never changed or removed: this module only adds.

Every decision is kept in <project>/screen_decisions.json ({video code: [{class, start_s, end_s,
score, decision}]}): a decided suggestion is no longer offered, and bite 4 reads the accepts and
rejects to offer a threshold (D103).
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from app.screen import jsonfile
from app.stages import clips as clip_stage

AUTO = "auto:"


def decisions_path(folder: Path) -> Path:
    return Path(folder) / "screen_decisions.json"


def _check(d) -> dict[str, list[dict]]:
    out = {}
    for k, v in d.items():
        rows = list(v)
        for r in rows:
            if not (isinstance(r, dict) and isinstance(r.get("class"), str)
                    and r.get("decision") in ("accept", "reject")
                    and all(isinstance(r.get(x), (int, float)) for x in ("start_s", "end_s"))):
                raise ValueError(f"video {k}: a decision without class, start_s, end_s and decision")
        out[str(k)] = rows
    return out


def load_decisions(folder: Path) -> dict[str, list[dict]]:
    """Raises jsonfile.Unreadable for a file that cannot be read (QE PR 165: never replaced)."""
    return jsonfile.read(decisions_path(folder), _check) or {}


def _save_decisions(folder: Path, d: dict) -> None:
    jsonfile.write(decisions_path(folder), d, _check)


def outside(a: float, b: float, taken: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """The parts of [a, b] outside every interval in `taken`, each at least MIN_CLIP_S long."""
    parts = [(a, b)]
    for x, y in sorted(taken):
        nxt = []
        for p, q in parts:
            if y <= p or x >= q:
                nxt.append((p, q))
                continue
            if x > p:
                nxt.append((p, x))
            if y < q:
                nxt.append((y, q))
        parts = nxt
    return [(round(p, 2), round(q, 2)) for p, q in parts
            if round(q, 2) - round(p, 2) >= clip_stage.MIN_CLIP_S]


def decided(decisions: list[dict], cls: str, start_s: float, end_s: float) -> str | None:
    """"accept" / "reject" if a decision on this class overlaps the span, else None."""
    for d in decisions:
        if d["class"] == cls and d["start_s"] < end_s and start_s < d["end_s"]:
            return d["decision"]
    return None


def note(cls: str, score: float) -> str:
    return f"{AUTO} {cls} {score:.2f}"


def decide(folder: Path, video: dict, cls: str, start_s: float, end_s: float, score: float,
           decision: str) -> list[dict]:
    """Record one decision; for "accept", add the parts outside existing clips to clips.json.
    Returns the clips added (may be empty when it lay inside clips already there). Raises
    clips.ClipError if the span is not inside the video."""
    if decision not in ("accept", "reject"):
        raise ValueError(f"decision must be accept or reject, not {decision!r}")
    d = load_decisions(folder)          # an unreadable file stops here, before any clip is added
    dur = float(video["duration_s"] or 0)
    a, b = round(max(0.0, float(start_s)), 2), round(min(dur, float(end_s)), 2)
    clip_stage.check_clips([{"start_s": a, "end_s": b}], dur)     # inside the video, >= 0.5 s
    added: list[dict] = []
    if decision == "accept":
        mine = [c for c in clip_stage.load_clips(folder) if c["video"] == video["path"]]
        added = [{"start_s": p, "end_s": q, "note": note(cls, score)}
                 for p, q in outside(a, b, [(c["start_s"], c["end_s"]) for c in mine])]
        if added:
            clip_stage.save_video_clips(folder, video["path"], dur,
                                        [{k: c[k] for k in ("start_s", "end_s", "note")}
                                         for c in mine] + added)
    d.setdefault(video["path_code"], []).append(
        {"class": cls, "start_s": a, "end_s": b, "score": round(float(score), 3),
         "decision": decision, "added_s": round(sum(c["end_s"] - c["start_s"] for c in added), 2),
         "at": datetime.now().isoformat(timespec="seconds")})
    _save_decisions(folder, d)
    return added
