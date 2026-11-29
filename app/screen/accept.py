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


COVERED = 0.5   # QE PR 165: a suggestion is decided once decisions of its class cover half of it


def decided(decisions: list[dict], cls: str, start_s: float, end_s: float) -> str | None:
    """"accept" / "reject" when decisions on this class cover at least half of the span (the
    one covering most of it wins), else None: after the threshold drops, a much larger
    suggestion that only touches a small earlier reject is offered again (QE PR 165)."""
    span = max(1e-6, end_s - start_s)
    # a decision covers the suggestion it was made on (before any trim), when it says which
    spans = [(d.get("of_start_s", d["start_s"]), d.get("of_end_s", d["end_s"]), d["decision"])
             for d in decisions if d["class"] == cls]
    mine = sorted((max(start_s, a), min(end_s, b), dec) for a, b, dec in spans if a < end_s and start_s < b)
    covered, reach, best = 0.0, start_s, {}
    for a, b, dec in mine:                    # length of the union of the overlaps
        covered += max(0.0, b - max(a, reach))
        reach = max(reach, b)
        best[dec] = best.get(dec, 0.0) + (b - a)
    if covered / span < COVERED:
        return None
    return max(best, key=best.get)


def note(cls: str, score: float) -> str:
    return f"{AUTO} {cls} {score:.2f}"


def decide(folder: Path, video: dict, cls: str, start_s: float, end_s: float, score: float,
           decision: str, of: tuple[float, float] | None = None) -> list[dict]:
    """Record one decision; for "accept", add the parts outside existing clips to clips.json.
    `of` is the suggestion's own span when it was trimmed first (it is then decided as a whole).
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
         **({"of_start_s": round(float(of[0]), 2), "of_end_s": round(float(of[1]), 2)} if of else {}),
         "decision": decision, "added_s": round(sum(c["end_s"] - c["start_s"] for c in added), 2),
         "at": datetime.now().isoformat(timespec="seconds")})
    _save_decisions(folder, d)
    return added
