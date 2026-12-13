"""Auto-sort (D153): after SAM, each object mask is accepted, rejected or left for a person, so a person sees
only the masks the tools cannot settle.

The rules come from Nick's two blind test sets (690 masks, 2026-12-12, 4 videos; doc "Urchin labeling: critical
review and fast experiment plan"): picked on the first set, graded on the second. One mask's verdict depends on
its class, on how SAM got it (`source`: "both" = text and an OWL box agree, "box", "text"), and for the two
urchin groups in JUDGE on a yes / no from a local vision model (Gemma). Steps, in order:

1. duplicate: an anemone mask whose box overlaps an urchin mask's box (IoU >= DUP_IOU) is the urchin again.
2. a class in classes.yaml's `owl_boxes_only` (fish) keeps only masks made from an OWL box at or above the
   class's `owl_gate`; with D152 on in SAM every such mask already is one, on older results the rest go.
3. TABLE: (class, source) -> accept / reject / review, or by Gemma's answer. Anything not in it: review.

Results: <project>/autosort/<frame>.json, {"format", "frame", "rules", "masks": {mask id: {"unit", "source",
"action", "why", "verdict"?}}}; action "pending" = waits for Gemma (a run with --no-judge). `apply` writes
them into the review state (state.auto_sort): rejected and duplicate masks are deleted as X does, accepted masks
are marked reviewed, and Undo on the label review page takes a frame's auto-sort back. sam_raw is never changed.

The model is reached on this laptop only (an OpenAI-style endpoint on 127.0.0.1, e.g. mlx_vlm.server): images
never leave it (SPEC hard constraint 1).

    uv run python -m app.sam.autosort <project folder> [--no-judge] [--apply] [--model NAME]
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

from app import sidecars
from app.sam import results

FORMAT = 1
RULES = "2026-12-12"   # changes with TABLE / DUP_IOU / PROMPT: frames sorted with other rules are sorted again
DUP_IOU = 0.7
DUP_OF = {"anemone": "urchin"}   # class: the class it doubles
BY_JUDGE = {"yes": "accept", "no": "review"}
# (class, source) -> action, or BY_JUDGE where Gemma's yes / no decides
TABLE = {
    ("urchin", "both"): BY_JUDGE, ("urchin", "text"): BY_JUDGE, ("urchin", "box"): "review",
    ("sea star", "both"): "accept", ("sea star", "box"): "review", ("sea star", "text"): "review",
    ("anemone", "box"): "reject", ("anemone", "text"): "review", ("anemone", "both"): "review",
    ("fish", "box"): "review", ("fish", "both"): "review", ("fish", "text"): "reject",
}
ENDPOINT = "http://127.0.0.1:8080/v1"
MODEL = "mlx-community/gemma-4-26B-A4B-it-qat-4bit"
CROP_PX = 512
OUTLINE = (255, 0, 255)
PROMPT = ("You check labels made by an automatic segmenter on underwater kelp-forest video frames.\n"
          "Image 1 is a crop of the frame. Image 2 is the same crop with the proposed mask outlined in magenta.\n"
          'Proposed label: "{name}".\n'
          "Answer two things: is the outlined object a {name} (not part of one, not two merged, not something\n"
          "else such as rock, kelp or a shadow), and does the outline cover that object reasonably well?\n"
          'Reply with JSON only: {{"verdict": "yes" | "no" | "unsure"}}')


def out_dir(folder: Path) -> Path:
    return Path(folder) / "autosort"


def out_path(folder: Path, frame: str) -> Path:
    return out_dir(folder) / f"{frame}.json"


def iou(a, b) -> float:
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def object_masks(raw: dict) -> list[tuple[str, dict]]:
    """(unit key, mask) of every SAM object mask of a frame (not areas, not masks added by hand)."""
    return [(k, m) for k, u in raw.get("units", {}).items() if u.get("kind") == "object"
            for m in u["masks"] if not m.get("added_by_hand")]


def needs_judge(unit: str, source: str) -> bool:
    return TABLE.get((unit, source)) is BY_JUDGE


def sort_frame(raw: dict, settings: dict, still_boxes: list | None, verdicts: dict[int, str]) -> dict[int, dict]:
    """Every object mask's verdict on one frame: {mask id: {"unit", "source", "action", "why", "verdict"?}}.
    `settings`: classes.yaml's (owl_gate, owl_boxes_only); `still_boxes`: videos.still_boxes of the frame;
    `verdicts`: Gemma's answers so far, {mask id: "yes" | "no" | "unsure"}. Pure: no files, no model."""
    masks = object_masks(raw)
    W, H = raw.get("width") or 1, raw.get("height") or 1
    gates, boxes_only = settings.get("owl_gate") or {}, settings.get("owl_boxes_only") or []
    out = {}
    for unit, m in masks:
        source = m.get("source") or "text"
        row = {"unit": unit, "source": source}
        best = max(((iou(m["box"], m2["box"]), u2, m2["mask_id"]) for u2, m2 in masks if u2 != unit),
                   default=(0.0, None, None))
        if best[0] >= DUP_IOU and DUP_OF.get(unit) == best[1]:
            out[m["mask_id"]] = {**row, "action": "reject", "why": f"duplicate of {best[1]} mask {best[2]}"}
            continue
        if unit in boxes_only and still_boxes is not None:
            lowest = gates.get(unit, gates.get("default", 0.0))
            frac = [m["box"][0] / W, m["box"][1] / H, m["box"][2] / W, m["box"][3] / H]
            hit = max(((iou(frac, b[2]), b[1]) for b in still_boxes if b[0] in _prompts(raw, unit)),
                      default=(0.0, 0.0))
            if source == "text" or hit[0] <= 0 or hit[1] < lowest:
                out[m["mask_id"]] = {**row, "action": "reject",
                                     "why": f"no OWL box at {lowest} or more ({'text only' if source == 'text' else hit[1]})"}
                continue
        rule = TABLE.get((unit, source), "review")
        if rule is BY_JUDGE:
            v = verdicts.get(m["mask_id"])
            if v is None:
                out[m["mask_id"]] = {**row, "action": "pending", "why": "waits for Gemma"}
            else:
                out[m["mask_id"]] = {**row, "action": BY_JUDGE["yes" if v == "yes" else "no"], "verdict": v,
                                     "why": f"{unit}, {source}, Gemma {v}"}
        else:
            known = (unit, source) in TABLE
            out[m["mask_id"]] = {**row, "action": rule, "why": f"{unit}, {source}" if known else "no rule for this class"}
    return out


def _prompts(raw: dict, unit: str) -> list[str]:
    return (raw["units"][unit].get("settings") or {}).get("prompts") or [unit]


# --- Gemma: one yes / no per mask, on this laptop ---

def crops(img: Image.Image, m: dict, side: int = CROP_PX, margin: float = 0.75) -> tuple[Image.Image, Image.Image]:
    """The mask's box with margin (at least 160 px across), plain and with the mask outlined, longest side `side`."""
    x0, y0, x1, y1 = m["box"]
    half = max(x1 - x0, y1 - y0, 107) * margin
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    bx = [int(max(0, cx - half)), int(max(0, cy - half)), int(min(img.width, cx + half)), int(min(img.height, cy + half))]
    plain = img.crop(bx)
    sub = results.decode_box(m["rle"], bx)
    edge = sub & ~_shift_all(sub, np.logical_and)               # the mask's border pixels
    edge = _shift_all(edge, np.logical_or)                      # 3 px wide, so it shows after resizing
    drawn = np.asarray(plain).copy()
    drawn[edge] = OUTLINE
    drawn = Image.fromarray(drawn)
    scale = side / max(plain.size)
    if scale < 1:
        size = (round(plain.width * scale), round(plain.height * scale))
        plain, drawn = plain.resize(size, Image.LANCZOS), drawn.resize(size, Image.LANCZOS)
    return plain, drawn


def _shift_all(a, op):
    """op of a with its 8 neighbours (np.logical_and = erode, np.logical_or = dilate)."""
    p = np.pad(a, 1, constant_values=op is np.logical_and)
    out = a.copy()
    h, w = a.shape
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            out = op(out, p[dy:dy + h, dx:dx + w])
    return out


def _data_url(im: Image.Image) -> str:
    buf = io.BytesIO()
    im.convert("RGB").save(buf, "JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def check_local(endpoint: str) -> None:
    if not endpoint.startswith(("http://127.0.0.1:", "http://127.0.0.1/", "http://localhost:", "http://localhost/")):
        raise ValueError("The model endpoint must be on this laptop (http://127.0.0.1:...): images never leave it.")


def parse_verdict(text: str) -> str | None:
    for blob in reversed(re.findall(r"\{[^{}]*\}", text or "")):
        try:
            v = str(json.loads(blob).get("verdict", "")).lower()
        except (ValueError, AttributeError):
            continue
        if v in ("yes", "no", "unsure"):
            return v
    return None


def ask(img: Image.Image, m: dict, name: str, endpoint: str = ENDPOINT, model: str = MODEL) -> str:
    """Gemma's "yes" / "no" / "unsure" on one mask. Raises on no answer (the mask stays pending)."""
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


# --- files ---

def read(folder: Path, frame: str) -> dict | None:
    try:
        d = json.loads(out_path(folder, frame).read_text())
    except (OSError, ValueError):
        return None
    return d if isinstance(d, dict) and d.get("format") == FORMAT and isinstance(d.get("masks"), dict) else None


def write(folder: Path, frame: str, masks: dict[int, dict]) -> None:
    out_dir(folder).mkdir(parents=True, exist_ok=True)
    p = out_path(folder, frame)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps({"format": FORMAT, "frame": frame, "rules": RULES,
                               "masks": {str(k): v for k, v in masks.items()}}, separators=(",", ":")))
    os.replace(tmp, p)


def labeled_frames(folder: Path) -> list[str]:
    return sorted(p.name[:-5] for p in sidecars.real(results.raw_dir(folder).glob("*.json"))
                  if p.name != "class_ids.json")


def run_frame(folder: Path, frame: str, settings: dict, judge=None, log=print) -> dict[int, dict]:
    """Sort one frame and save it. Gemma's earlier answers in the frame's file are reused (same rules), so a rerun
    asks only for what is missing; `judge(img, mask, name)` is None with --no-judge (those masks stay pending)."""
    from app import images
    from app.screen import videos
    from app.stages import extract
    raw = results.read(folder, frame)
    if raw is None:
        return {}
    old = read(folder, frame)
    verdicts = {int(k): v["verdict"] for k, v in (old["masks"] if old and old.get("rules") == RULES else {}).items()
                if v.get("verdict")}
    boxes = videos.still_boxes(folder, frame)
    got = sort_frame(raw, settings, boxes, verdicts)
    todo = [i for i, v in got.items() if v["action"] == "pending"]
    if judge is not None and todo:
        p = extract.find_file(folder, frame)
        if p is None:
            log(f"[autosort] {frame}: frame file missing, {len(todo)} masks stay pending")
        else:
            img = images.open_upright(Path(p)).convert("RGB")
            by_id = {m["mask_id"]: m for _, m in object_masks(raw)}
            for i in todo:
                try:
                    verdicts[i] = judge(img, by_id[i], got[i]["unit"])
                except Exception as e:  # noqa: BLE001  one mask's failure leaves it pending; the rest go on
                    log(f"[autosort] {frame} mask {i}: no answer ({type(e).__name__}: {e}); stays pending")
            got = sort_frame(raw, settings, boxes, verdicts)
    write(folder, frame, got)
    return got


def apply(conn, folder: Path, frame: str, got: dict[int, dict]) -> tuple[int, int]:
    """Write a frame's verdicts into the review state; returns (deleted, accepted). Masks a person or an earlier
    apply already touched are left alone, and so is an accepted frame."""
    from app.review import state
    if state.frame_state(conn, frame).get("accepted"):
        return 0, 0
    have = state.mask_rows(conn, frame)
    dele = [i for i, v in got.items() if v["action"] == "reject" and i not in have]
    acc = [i for i, v in got.items() if v["action"] == "accept" and i not in have]
    state.auto_sort(conn, folder, frame, dele, acc)
    return len(dele), len(acc)


def summary(folder: Path) -> dict:
    """Counts over every sorted frame: {"frames", "masks", "accept", "reject", "review", "pending"}."""
    out = {"frames": 0, "masks": 0, "accept": 0, "reject": 0, "review": 0, "pending": 0}
    for frame in labeled_frames(folder):
        d = read(folder, frame)
        if d is None:
            continue
        out["frames"] += 1
        for v in d["masks"].values():
            out["masks"] += 1
            out[v["action"]] += 1
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Auto-sort a project's SAM masks (D153).")
    ap.add_argument("project", type=Path)
    ap.add_argument("--no-judge", action="store_true", help="no model: the masks that need Gemma stay pending")
    ap.add_argument("--apply", action="store_true", help="write the verdicts into the review state")
    ap.add_argument("--endpoint", default=ENDPOINT)
    ap.add_argument("--model", default=MODEL)
    a = ap.parse_args(argv)
    from app import db
    from app.sam import classes
    folder = a.project.resolve()
    try:
        check_local(a.endpoint)
        data = classes.read(folder)["data"]
        if not data:
            raise ValueError(f"{folder / classes.FILE_NAME} is missing or has problems; fix it on the Classes page.")
    except ValueError as e:
        print(f"[autosort] {e}", file=sys.stderr)
        return 2
    judge = None if a.no_judge else (lambda img, m, name: ask(img, m, name, a.endpoint, a.model))
    conn = db.connect(folder / "state.sqlite") if a.apply else None
    frames, t0, asked = labeled_frames(folder), time.time(), 0
    for n, frame in enumerate(frames, 1):
        t = time.time()
        got = run_frame(folder, frame, data["settings"], judge)
        applied = apply(conn, folder, frame, got) if conn is not None else None
        c = {k: sum(v["action"] == k for v in got.values()) for k in ("accept", "reject", "review", "pending")}
        print(f"[autosort] {n}/{len(frames)} {frame}: {c}" + (f" applied {applied}" if applied else "")
              + f" ({time.time() - t:.1f} s)", flush=True)
    if conn is not None:
        conn.close()
    s = summary(folder)
    (out_dir(folder) / "summary.json").write_text(json.dumps({**s, "rules": RULES, "seconds": round(time.time() - t0)}))
    print(f"[autosort] done: {s}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
