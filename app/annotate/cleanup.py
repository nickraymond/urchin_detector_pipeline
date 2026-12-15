"""Clean up (Annotate step 4, D184): after Label, every SAM object mask on a kept still is removed, accepted or left for
a person, so a person checks only what the tools cannot settle. Built on the auto-sort of D153 (PR 297, Nick's two
blind test sets of 2026-12-12), with Nick's changes of 2026-12-15: the rules always run when "Clean up" is pressed
(seconds); Gemma, now called "Pre-check", runs only when its tick is on (about 3 s a mask, so hours on a big set).

Steps per mask, in order (the first that applies decides):

1. same spot: an anemone mask whose box overlaps an urchin mask's box (IoU >= DUP_IOU) is that urchin again: removed.
2. tiny or edge-clipped: a mask whose box is under TINY_PX on a side (training drops such boxes too), or a mask
   from a SAM run before the seam fix (D23d) whose box ends on an inner tile edge (cut at a seam): removed.
3. TABLE "reject" rows (fish from a text find only = "bad fish groups"; anemone from a box only): removed.
4. OWL gate: a mask of a class in OWL_ONLY (fish) needs an OWL box of its class at or above the class's min score
   (Label's "Min score") over it; else removed. Skipped on a still OWL never ran on from Label.
5. TABLE: accept, review, or BY_JUDGE = Pre-check's yes accepts, its no / unsure leaves the mask for a person. With
   Pre-check off those masks are left for a person. A class the table does not name: left for a person.

Results per still: <project>/cleanup/<file>.json {"format", "rules", "masks": {mask id: {"unit", "source", "action",
"why", "rule"?, "verdict"?}}, "applied": [mask ids written to the review state]}. `apply` writes them into the review
state as one "auto-sort" action per still (Undo on the label review page takes it back): removed = deleted as X does,
accepted = marked reviewed. Masks a person already touched and accepted stills are left alone; sam_raw never changes.

Pre-check asks a model on this laptop only (an OpenAI-style endpoint on 127.0.0.1, mlx_vlm.server): images never
leave it (SPEC hard constraint 1)."""

from __future__ import annotations

import base64
import io
import json
import os
import re
import urllib.request
from pathlib import Path

import numpy as np

from app.jobctl import Kind
from app.sam import classes, results

FORMAT = 1
RULES = "2026-12-15"   # changes with any rule below: stills cleaned with other rules are cleaned again
DIR = "cleanup"
DUP_IOU = 0.7
DUP_OF = {"anemone": "urchin"}   # class: the class it doubles
TINY_PX = 8
OWL_ONLY = ("fish",)
BY_JUDGE = "pre-check"
# (class, source) -> action; source "both" = a text find and an OWL box agree, "box", "text"
TABLE = {
    ("urchin", "both"): BY_JUDGE, ("urchin", "text"): BY_JUDGE, ("urchin", "box"): "review",
    ("sea star", "both"): "accept", ("sea star", "box"): "review", ("sea star", "text"): "review",
    ("anemone", "box"): "reject", ("anemone", "text"): "review", ("anemone", "both"): "review",
    ("fish", "box"): "review", ("fish", "both"): "review", ("fish", "text"): "reject",
}
# the Rules fold's row per rule; "gate" is written per class with its min score
RULE_NAMES = {"same_spot": "Anemone on urchin (same spot)", "tiny": "Tiny or edge-clipped masks",
              ("fish", "text"): "Bad fish groups", ("anemone", "box"): "Anemone from a box only"}
RULE_S = 0.002        # seconds per mask for the rules (measured: ~5 s for 2,400 masks with file reads)
PRECHECK_S = 3.1      # seconds per mask for Gemma 4 26B on the M1 Max (vlm-judge run, Dec 11)
ENDPOINT = "http://127.0.0.1:8080/v1"
MODEL = "mlx-community/gemma-4-26B-A4B-it-qat-4bit"
MODEL_NAME = "Gemma 4 26B"
JUDGE_HOOK: str | None = None   # tests: "module:function", a stand-in for ask(img, mask, name)
CROP_PX = 512
OUTLINE = (255, 0, 255)
PROMPT = ("You check labels made by an automatic segmenter on underwater kelp-forest video frames.\n"
          "Image 1 is a crop of the frame. Image 2 is the same crop with the proposed mask outlined in magenta.\n"
          'Proposed label: "{name}".\n'
          "Answer two things: is the outlined object a {name} (not part of one, not two merged, not something\n"
          "else such as rock, kelp or a shadow), and does the outline cover that object reasonably well?\n"
          'Reply with JSON only: {{"verdict": "yes" | "no" | "unsure"}}')


def path(folder: Path, file: str) -> Path:
    return Path(folder) / DIR / f"{file}.json"


def read(folder: Path, file: str) -> dict | None:
    try:
        d = json.loads(path(folder, file).read_text())
    except (OSError, ValueError):
        return None
    return d if isinstance(d, dict) and d.get("format") == FORMAT and isinstance(d.get("masks"), dict) else None


def write(folder: Path, file: str, masks: dict, applied: list[int], precheck: bool) -> None:
    p = path(folder, file)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps({"format": FORMAT, "rules": RULES, "precheck": precheck,
                               "masks": {str(k): v for k, v in masks.items()}, "applied": sorted(applied)},
                              separators=(",", ":")))
    os.replace(tmp, p)


def iou(a, b) -> float:
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def object_masks(raw: dict) -> list[tuple[str, dict]]:
    """(unit key, mask) of every SAM object mask of a still (not areas, not masks added by hand)."""
    return [(k, m) for k, u in raw.get("units", {}).items() if u.get("kind") == "object"
            for m in u.get("masks", []) if not m.get("added_by_hand")]


def min_scores(class_list: list[dict]) -> dict[str, tuple[float, list[str]]]:
    """{class or sam_group name: (min score, prompts)} as Label sets them."""
    out: dict[str, tuple[float, list[str]]] = {}
    for c in class_list:
        key = c.get("sam_group") or c["name"]
        m = float(c.get("min_score", classes.MIN_SCORE))
        old = out.get(key)
        out[key] = (min(m, old[0]) if old else m, list(dict.fromkeys([*(old[1] if old else []), *c.get("prompts", [])])))
    return out


def clipped_ids(raw: dict) -> set[int]:
    """Masks of units from before the seam fix whose box ends on an inner tile edge (results.seam_cut, per mask)."""
    out: set[int] = set()
    W, H = raw.get("width"), raw.get("height")
    for unit in raw.get("units", {}).values():
        for m in unit.get("masks", []):
            if results.seam_cut({**unit, "masks": [{**m, "reviewed": False}]}, W, H):
                out.add(m["mask_id"])
    return out


def sort_still(raw: dict, mins: dict, owl_boxes: list | None, verdicts: dict[int, str], precheck: bool) -> dict:
    """Every object mask's verdict on one still. `owl_boxes`: the still's OWL boxes from Label ([prompt, score,
    fractions], every box from BOX_MIN) or None; `verdicts`: Pre-check's answers so far. Pure: no files, no model."""
    masks = object_masks(raw)
    W, H = raw.get("width") or 1, raw.get("height") or 1
    clipped = clipped_ids(raw)
    out = {}
    for unit, m in masks:
        source = m.get("source") or "text"
        row = {"unit": unit, "source": source}
        x0, y0, x1, y1 = m["box"]
        twin = DUP_OF.get(unit)       # QC PR 323: any mask of the doubled class at DUP_IOU, not only the best match
        if twin and any(u2 == twin and iou(m["box"], m2["box"]) >= DUP_IOU for u2, m2 in masks):
            out[m["mask_id"]] = {**row, "action": "reject", "rule": "same_spot", "why": f"on a {twin} mask"}
            continue
        if min(x1 - x0, y1 - y0) < TINY_PX or m["mask_id"] in clipped:
            out[m["mask_id"]] = {**row, "action": "reject", "rule": "tiny",
                                 "why": "cut at a tile seam" if m["mask_id"] in clipped else f"under {TINY_PX} px"}
            continue
        rule = TABLE.get((unit, source), "review")
        if rule == "reject":
            out[m["mask_id"]] = {**row, "action": "reject", "rule": f"{unit}|{source}", "why": f"{unit}, {source} only"}
            continue
        if unit in OWL_ONLY and owl_boxes is not None:
            lowest, prompts = mins.get(unit, (classes.MIN_SCORE, [unit]))
            frac = [x0 / W, y0 / H, x1 / W, y1 / H]
            hit = max((b[1] for b in owl_boxes if b[0] in prompts and iou(frac, b[2]) > 0.3), default=0.0)
            if hit < lowest:
                out[m["mask_id"]] = {**row, "action": "reject", "rule": f"gate|{unit}",
                                     "why": f"OWL {hit:.2f} under {lowest:.2f}"}
                continue
        if rule == BY_JUDGE:
            v = verdicts.get(m["mask_id"])
            if v is not None:
                out[m["mask_id"]] = {**row, "action": "accept" if v == "yes" else "review", "verdict": v,
                                     "why": f"Pre-check {v}"}
            else:
                out[m["mask_id"]] = {**row, "action": "pending" if precheck else "review",
                                     "why": "waits for Pre-check" if precheck else "Pre-check off"}
        else:
            out[m["mask_id"]] = {**row, "action": rule,
                                 "why": f"{unit}, {source}" if (unit, source) in TABLE else "no rule for this class"}
    return out


def rule_name(key: str, mins: dict) -> str:
    if key.startswith("gate|"):
        unit = key[5:]
        return f"{unit.capitalize()} below OWL {mins.get(unit, (classes.MIN_SCORE,))[0]:.2f}"
    if "|" in key:
        return RULE_NAMES.get(tuple(key.split("|", 1)), key.replace("|", ", ") + " only")
    return RULE_NAMES.get(key, key)


# --- Pre-check: one yes / no per mask, on this laptop -------------------------------------------------------------

def crops(img, m: dict, side: int = CROP_PX, margin: float = 0.75):
    """The mask's box with margin (at least 160 px across), plain and with the mask outlined, longest side `side`."""
    from PIL import Image
    x0, y0, x1, y1 = m["box"]
    half = max(x1 - x0, y1 - y0, 107) * margin
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    bx = [int(max(0, cx - half)), int(max(0, cy - half)), int(min(img.width, cx + half)), int(min(img.height, cy + half))]
    plain = img.crop(bx)
    sub = results.decode_box(m["rle"], bx)
    edge = sub & ~_shift_all(sub, np.logical_and)
    edge = _shift_all(edge, np.logical_or)
    drawn = np.asarray(plain).copy()
    drawn[edge] = OUTLINE
    drawn = Image.fromarray(drawn)
    scale = side / max(plain.size)
    if scale < 1:
        size = (round(plain.width * scale), round(plain.height * scale))
        plain, drawn = plain.resize(size, Image.LANCZOS), drawn.resize(size, Image.LANCZOS)
    return plain, drawn


def _shift_all(a, op):
    p = np.pad(a, 1, constant_values=op is np.logical_and)
    out = a.copy()
    h, w = a.shape
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            out = op(out, p[dy:dy + h, dx:dx + w])
    return out


def _data_url(im) -> str:
    buf = io.BytesIO()
    im.convert("RGB").save(buf, "JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def check_local(endpoint: str) -> None:
    if not endpoint.startswith(("http://127.0.0.1:", "http://127.0.0.1/", "http://localhost:", "http://localhost/")):
        raise ValueError("The Pre-check model must be on this laptop (http://127.0.0.1:...): images never leave it.")


def parse_verdict(text: str) -> str | None:
    for blob in reversed(re.findall(r"\{[^{}]*\}", text or "")):
        try:
            v = str(json.loads(blob).get("verdict", "")).lower()
        except (ValueError, AttributeError):
            continue
        if v in ("yes", "no", "unsure"):
            return v
    return None


def reachable(endpoint: str = ENDPOINT, timeout: float = 3) -> bool:
    try:
        with urllib.request.urlopen(endpoint.rstrip("/") + "/models", timeout=timeout):
            return True
    except Exception:  # noqa: BLE001  any failure: not there
        return False


def ask(img, m: dict, name: str, endpoint: str = ENDPOINT, model: str = MODEL) -> str:
    """Gemma's "yes" / "no" / "unsure" on one mask. Raises on no answer (the mask is left for a person)."""
    check_local(endpoint)
    plain, drawn = crops(img, m)
    body = {"model": model, "temperature": 0, "max_tokens": 40, "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": _data_url(plain)}},
        {"type": "image_url", "image_url": {"url": _data_url(drawn)}},
        {"type": "text", "text": PROMPT.format(name=name)}]}]}
    req = urllib.request.Request(endpoint.rstrip("/") + "/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        text = json.load(r)["choices"][0]["message"]["content"]
    v = parse_verdict(text)
    if v is None:
        raise ValueError(f"no verdict in the model's reply: {text[:120]!r}")
    return v


# --- one still, the review state ---------------------------------------------------------------------------------

def owl_boxes_of(folder: Path, file: str) -> list | None:
    from app.annotate import owl_stills
    d = owl_stills.read(folder, file)
    return None if d is None else d["boxes"]


def run_still(folder: Path, conn, file: str, mins: dict, precheck: bool, judge=None, log=print) -> dict:
    """Clean one still and apply it. Pre-check's earlier answers (same rules) are reused, so a rerun asks only for
    what is missing. Returns its masks' verdicts."""
    raw = results.read(folder, file)
    if raw is None:
        return {}
    old = read(folder, file)
    same = old is not None and old.get("rules") == RULES
    verdicts = {int(k): v["verdict"] for k, v in (old["masks"] if same else {}).items() if v.get("verdict")}
    boxes = owl_boxes_of(folder, file)
    got = sort_still(raw, mins, boxes, verdicts, precheck)
    todo = [i for i, v in got.items() if v["action"] == "pending"]
    if todo and judge is not None:
        from app import images
        from app.stages import extract
        p = extract.find_file(folder, file)
        if p is not None:
            img = images.open_upright(Path(p)).convert("RGB")
            by_id = {m["mask_id"]: m for _, m in object_masks(raw)}
            for i in todo:
                try:
                    verdicts[i] = judge(img, by_id[i], got[i]["unit"])
                except Exception as e:  # noqa: BLE001  one mask's failure leaves it for a person
                    log(f"[cleanup] {file} mask {i}: no answer ({type(e).__name__}: {e})")
            got = sort_still(raw, mins, boxes, verdicts, precheck)
    for v in got.values():          # a mask Pre-check could not answer is a person's
        if v["action"] == "pending":
            v.update(action="review", why="no Pre-check answer")
    applied = set(old.get("applied") or []) if old else set()
    applied |= apply(conn, folder, file, got, applied)
    write(folder, file, got, sorted(applied), precheck)
    return got


def apply(conn, folder: Path, file: str, got: dict, applied: set[int]) -> set[int]:
    """Write a still's removals and accepts into the review state; returns the mask ids written. Masks a person or an
    earlier clean-up already touched (also one whose clean-up was undone) are left alone, and so is an accepted still."""
    from app.review import state
    if state.frame_state(conn, file).get("accepted"):
        return set()
    have = set(state.mask_rows(conn, file)) | set(applied)    # QC PR 323: a mask whose clean-up was undone stays
    dele = [i for i, v in got.items() if v["action"] == "reject" and i not in have]   # the person's
    acc = [i for i, v in got.items() if v["action"] == "accept" and i not in have]
    state.auto_sort(conn, folder, file, dele, acc)
    return set(dele) | set(acc)


# --- the page's numbers ------------------------------------------------------------------------------------------

def summary(folder: Path, conn, files: list[str], class_list: list[dict]) -> dict:
    """{"masks", "removed", "precheck", "to_check", "cleaned", "stills", "rules": [(name, n)], "classes": [rows]}
    over the stills in `files` that have SAM results, from the review state as it is now: a mask Clean up deleted is
    removed, one it marked reviewed is accepted (by Pre-check when it has a verdict), any other review row or an
    accepted still is checked by a person, the rest is to check."""
    from app.review import state
    mins = min_scores(class_list)
    by_unit: dict[str, dict] = {}
    rules: dict[str, int] = {}
    tot = {"masks": 0, "removed": 0, "precheck": 0, "to_check": 0, "cleaned": 0, "stills": 0}
    for f in files:
        raw = results.read(folder, f)
        if raw is None:
            continue
        tot["stills"] += 1
        d = read(folder, f)
        cur = d if d is not None and d.get("rules") == RULES and _newer(folder, f) else None
        tot["cleaned"] += cur is not None
        rows = state.mask_rows(conn, f)
        accepted = state.frame_state(conn, f).get("accepted")
        mine = set((cur or {}).get("applied") or [])
        for unit, m in object_masks(raw):
            i = m["mask_id"]
            v = (cur or {}).get("masks", {}).get(str(i), {})
            row = by_unit.setdefault(unit, {"name": unit, "masks": 0, "accepted": 0, "to_check": 0, "checked": 0})
            r = rows.get(i)
            tot["masks"] += 1
            row["masks"] += 1
            if r is not None and i in mine and not accepted:      # Clean up's own action (Undo removes the row)
                if r["deleted"]:
                    tot["removed"] += 1
                    key = v.get("rule", "")
                    rules[key] = rules.get(key, 0) + 1
                else:
                    row["accepted"] += 1
                    tot["precheck"] += bool(v.get("verdict"))
            elif r is not None or accepted:                       # a person's action, or a still they accepted
                row["checked"] += 1
            else:
                row["to_check"] += 1
                tot["to_check"] += 1
    colour = {}
    for c in class_list:
        colour.setdefault(c.get("sam_group") or c["name"], classes.colour(c["id"], class_list))
    order = {c.get("sam_group") or c["name"]: k for k, c in enumerate(sorted(class_list, key=lambda c: c["id"]))}
    out_rows = sorted(by_unit.values(), key=lambda r: (order.get(r["name"], 1 << 30), r["name"]))
    for r in out_rows:
        r["colour"] = colour.get(r["name"], "#6b6b70")
    return {**tot, "classes": out_rows,
            "rules": sorted(((rule_name(k, mins), n) for k, n in rules.items()), key=lambda x: -x[1])}


def _newer(folder: Path, file: str) -> bool:
    """The still's clean-up is not older than its SAM results (QC PR 323: SAM may add masks after a clean-up)."""
    try:
        return path(folder, file).stat().st_mtime_ns >= results.raw_path(folder, file).stat().st_mtime_ns
    except OSError:
        return False


def seconds(n_masks: int, n_judge: int, precheck: bool) -> float:
    return n_masks * RULE_S + (n_judge * PRECHECK_S if precheck else 0)


def judge_count(folder: Path, files: list[str]) -> int:
    """Masks Pre-check would be asked about (urchin masks from text, or text and box), not yet answered."""
    n = 0
    for f in files:
        raw = results.read(folder, f)
        if raw is None:
            continue
        d = read(folder, f)
        done = {k for k, v in (d or {}).get("masks", {}).items() if v.get("verdict")} if d and d.get("rules") == RULES else set()
        n += sum(1 for u, m in object_masks(raw)
                 if TABLE.get((u, m.get("source") or "text")) == BY_JUDGE and str(m["mask_id"]) not in done)
    return n


# --- the job -----------------------------------------------------------------------------------------------------

def job_params(folder: Path, files: list[str], precheck: bool) -> dict:
    if not files:
        raise ValueError("No masks yet: label with SAM first.")
    return {"folder": str(folder), "files": list(files), "precheck": bool(precheck), "endpoint": ENDPOINT,
            "model": MODEL, "judge_hook": JUDGE_HOOK}


def build_job(p: dict) -> dict:
    check_local(p.get("endpoint") or ENDPOINT)
    if p.get("precheck") and not p.get("judge_hook") and not reachable(p.get("endpoint") or ENDPOINT):
        from app.stages import label
        raise label.LabelError(f"Pre-check needs {MODEL_NAME} running on this Mac ({p.get('endpoint') or ENDPOINT}). "
                               "Start it, or untick Pre-check.")
    return dict(p)


def progress(p: dict) -> tuple[int, int]:
    folder = Path(p["folder"])
    done = 0
    for f in p["files"]:
        d = read(folder, f)
        done += d is not None and d.get("rules") == RULES and (d.get("precheck") or not p.get("precheck")) \
            and _newer(folder, f)
    return done, len(p["files"])


def kind() -> Kind:
    return Kind("cleanup", module="app.annotate.cleanup_worker", prepare=build_job, progress=progress, item="still")
