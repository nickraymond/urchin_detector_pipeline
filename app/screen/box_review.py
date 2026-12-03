"""Review boxes (OWL_FLOW_SPEC step 4, D125): Nick's edits to OWL's boxes on screened stills.

OWL's own boxes stay as the screen wrote them in stills.jsonl (never rewritten here, so a re-screen or a bad
edit never loses them). A checked still's boxes are kept beside them in <project>/owl_review/<code>.json:
{"stills": {"<ms>": {"boxes": [[prompt, score, [x0, y0, x1, y1] fractions], ...]}}}. Make frames and SAM read
a still's boxes through `boxes()`: the checked list when there is one (as Nick left it, at any score; a box he
drew has score 1.0), else OWL's boxes at or above the threshold. Skip = never open the page: every still goes on
as OWL boxed it."""

from __future__ import annotations

from pathlib import Path

from app.screen import index, jsonfile

BOX_THRESHOLD = 0.30   # the same as videos.BOX_THRESHOLD (a still "has boxes" from this score)
ORDERS = ("most", "fewest", "name")
MAX_PROMPT_AREA = 0.10   # D125d: a box covering >= 10 % of the still is not sent to SAM (it fills the box: e2e test)


def area(b) -> float:
    x0, y0, x1, y1 = b[2]
    return (x1 - x0) * (y1 - y0)


def prompt_boxes(bx: list) -> list:
    """The boxes SAM is prompted with: those under MAX_PROMPT_AREA of the still."""
    return [b for b in bx if area(b) < MAX_PROMPT_AREA]


def path(folder: Path, code: str) -> Path:
    return Path(folder) / "owl_review" / f"{code}.json"


def _box(b) -> list:
    p, s, xy = b
    if not (isinstance(p, str) and p and isinstance(s, (int, float)) and len(xy) == 4
            and all(isinstance(v, (int, float)) for v in xy)):
        raise ValueError(f"not a box: {b!r}")
    x0, y0, x1, y1 = (min(max(float(v), 0.0), 1.0) for v in xy)
    if not (x1 > x0 and y1 > y0):
        raise ValueError(f"empty box: {b!r}")
    return [p, round(float(s), 4), [round(x0, 5), round(y0, 5), round(x1, 5), round(y1, 5)]]


def _check(d):
    if not isinstance(d, dict) or not isinstance(d.get("stills", {}), dict):
        raise ValueError("expected {\"stills\": {ms: {\"boxes\": [...]}}}")
    for k, v in d.get("stills", {}).items():
        int(k)
        if not isinstance(v, dict) or not isinstance(v.get("boxes"), list):
            raise ValueError(f"still {k}: expected {{\"boxes\": [...]}}")
        v["boxes"] = [_box(b) for b in v["boxes"]]
        if not isinstance(v.get("dropped", False), bool):
            raise ValueError(f"still {k}: dropped must be true or false")
    return d


def ms(t: float) -> str:
    return str(round(float(t) * 1000))


def read(folder: Path, code: str) -> dict:
    """{ms: {"boxes": [...]}} of the checked stills. Raises jsonfile.Unreadable on a damaged file."""
    data = jsonfile.read(path(folder, code), _check)
    return (data or {}).get("stills", {})


def owl_boxes(still: dict) -> list:
    return [b for b in still.get("boxes") or [] if b[1] >= BOX_THRESHOLD]


def boxes(still: dict, checked: dict) -> list:
    """The boxes a still goes on with: its checked list, else OWL's boxes >= BOX_THRESHOLD."""
    c = checked.get(ms(still["t"]))
    if c is not None and c.get("dropped"):   # dropped on Review boxes: no frame, not an empty example
        return []
    return list(c["boxes"]) if c is not None else owl_boxes(still)


def is_dropped(still: dict, checked: dict) -> bool:
    return bool((checked.get(ms(still["t"])) or {}).get("dropped"))


def save(folder: Path, code: str, t: float, new_boxes: list) -> list:
    """Check one still: its boxes are now `new_boxes` (all of them, as Nick left them). Returns them cleaned.
    Refuses a damaged file (it is shown, never overwritten)."""
    if not any(s.get("status") == "screened" and ms(s["t"]) == ms(t) for s in index.read_stills(folder, code)):
        raise ValueError(f"No screened still at {t} s in video {code}.")
    cleaned = [_box(b) for b in new_boxes]
    data = jsonfile.read(path(folder, code), _check) or {"stills": {}}
    data.setdefault("stills", {})[ms(t)] = {"boxes": cleaned}
    path(folder, code).parent.mkdir(parents=True, exist_ok=True)
    jsonfile.write(path(folder, code), data, _check)
    return cleaned


def drop(folder: Path, code: str, t: float) -> None:
    """Drop a still from the analysis (Review boxes' thumbnails, flow mock v5): no frame is made from it and it is
    never an empty example. Undo = uncheck."""
    if not any(s.get("status") == "screened" and ms(s["t"]) == ms(t) for s in index.read_stills(folder, code)):
        raise ValueError(f"No screened still at {t} s in video {code}.")
    data = jsonfile.read(path(folder, code), _check) or {"stills": {}}
    data.setdefault("stills", {})[ms(t)] = {"boxes": [], "dropped": True}
    path(folder, code).parent.mkdir(parents=True, exist_ok=True)
    jsonfile.write(path(folder, code), data, _check)


def uncheck(folder: Path, code: str, t: float) -> None:
    """Undo a check: the still goes back to OWL's boxes."""
    data = jsonfile.read(path(folder, code), _check)
    if data and data.get("stills", {}).pop(ms(t), None) is not None:
        jsonfile.write(path(folder, code), data, _check)


def stills(folder: Path, videos: list[dict], prompts: list[str], cls: str = "", order: str = "most") -> list[dict]:
    """The list: every screened still that goes on (a box for one of `prompts`), with its box count per prompt
    and status ("to check" / "checked"); `cls` keeps the stills with a box of that prompt."""
    want = set(prompts)
    out = []
    for v in videos:
        code = v["path_code"]
        checked = read(folder, code)
        for s in index.read_stills(folder, code):
            if s.get("status") != "screened":
                continue
            bx = [b for b in boxes(s, checked) if b[0] in want]
            dropped = is_dropped(s, checked)
            if dropped:   # shown greyed with Undo, unless a class filter is on
                if cls:
                    continue
                own = [b for b in owl_boxes(s) if b[0] in want]
                if not own:
                    continue
            elif not bx or (cls and not any(b[0] == cls for b in bx)):
                continue
            per = {}
            for b in bx:
                per[b[0]] = per.get(b[0], 0) + 1
            out.append({"code": code, "video": Path(v["path"]).name, "t": float(s["t"]), "n": len(bx),
                        "per": per, "checked": ms(s["t"]) in checked,
                        "big": len(bx) - len(prompt_boxes(bx)), "dropped": dropped, "boxes": bx})
    key = {"most": lambda r: (-r["n"], r["video"], r["t"]), "fewest": lambda r: (r["n"], r["video"], r["t"]),
           "name": lambda r: (r["video"], r["t"])}[order if order in ORDERS else "most"]
    return sorted(out, key=key)
