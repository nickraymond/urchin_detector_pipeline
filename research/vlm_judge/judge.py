"""VLM judge PoC (thread "Test a VLM judge for SAM labels", 2026-12-10).

Asks a local vision-language model, one SAM mask at a time, whether the mask is a correct
`<class>` with a usable outline. Ground truth is the reviewer's own decision in the project's
state.sqlite: on an accepted frame a mask is `kept`, `deleted`, or `reclassed` (moved to a
class outside its SAM group). Object masks only; areas (kelp, rock) are left out of this PoC.

Read-only on the project: state.sqlite is opened `mode=ro` and nothing under the project folder
is written. Results go to --out as one JSON line per mask (resumable: masks already in the file
are skipped). The model is reached through an OpenAI-compatible endpoint on this machine
(e.g. `mlx_vlm.server`), so images never leave the laptop.

    uv run python research/vlm_judge/judge.py --project <data>/projects/test_04 \
        --out <data>/research/vlm_judge/test_04.jsonl --model <local model name>
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import re
import sqlite3
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from app.sam import results  # noqa: E402  (decode_box: one mask's pixels without the full frame)

PROMPT = """You check labels made by an automatic segmenter on underwater kelp-forest video frames.
Image 1 is a crop of the frame. Image 2 is the same crop with the proposed mask outlined in magenta.
Proposed label: "{name}".
Answer two things: is the outlined object a {name} (not part of one, not two merged, not something
else such as rock, kelp or a shadow), and does the outline cover that object reasonably well?
Reply with JSON only: {{"verdict": "yes" | "no" | "unsure", "confidence": 0-100, "reason": "<= 12 words"}}"""

OUTLINE = (255, 0, 255)


def connect_ro(folder: Path) -> sqlite3.Connection:
    conn = sqlite3.connect((folder / "state.sqlite").absolute().as_uri() + "?mode=ro", uri=True, timeout=10)
    conn.row_factory = sqlite3.Row
    return conn


def object_classes(folder: Path) -> dict[int, dict]:
    doc = yaml.safe_load((folder / "classes.yaml").read_text())
    return {c["id"]: c for c in doc["classes"] if c.get("kind", "object") == "object"}


def ground_truth(raw_cid, review_cid, deleted, group_ids: set[int]) -> str:
    if deleted:
        return "deleted"
    if review_cid is None or review_cid == raw_cid or review_cid in group_ids:
        return "kept"           # tagging an untagged urchin as purple/red is not a correction
    return "reclassed"


def masks(folder: Path, frames: list[str] | None, all_frames: bool = False):
    """Yield one dict per object mask on an accepted frame, with its ground truth."""
    conn = connect_ro(folder)
    if all_frames:   # the new workflow: every frame SAM labeled, before any review (gt = "unreviewed")
        accepted = sorted(p.name[:-5] for p in results.raw_dir(folder).glob("*.json")
                          if not p.name.startswith("._") and p.name != "class_ids.json")
    else:
        accepted = [r[0] for r in conn.execute("SELECT frame FROM frame_review WHERE accepted = 1 ORDER BY frame")]
    if frames:
        accepted = [f for f in accepted if f in set(frames)]
    for frame in accepted:
        if not (folder / "frames" / frame).is_file():
            print(f"[judge] skip {frame}: accepted but no longer in frames/ (dropped later)", file=sys.stderr)
            continue
        raw = json.loads(results.raw_path(folder, frame).read_text())
        rev = {r["mask_id"]: r for r in conn.execute(
            "SELECT mask_id, class_id, deleted FROM mask_review WHERE frame = ?", (frame,))}
        for unit_name, unit in raw["units"].items():
            if unit.get("kind") != "object":
                continue
            unit_ids = {int(k) for k in unit.get("classes", {})}
            for m in unit["masks"]:
                r = rev.get(m["mask_id"])
                if m.get("added_by_hand"):
                    continue    # drawn by the reviewer: nothing to judge
                yield {"frame": frame, "mask_id": m["mask_id"], "unit": unit_name,
                       "class_id": m.get("class_id"), "score": m.get("score"), "area": m.get("area"),
                       "source": m.get("source"), "box": m["box"], "rle": m["rle"],
                       "gt": "unreviewed" if all_frames and not r else ground_truth(m.get("class_id"), r["class_id"] if r else None,
                                          bool(r and r["deleted"]), unit_ids)}
    conn.close()


def crops(img: Image.Image, m: dict, side: int, margin: float = 0.75) -> tuple[Image.Image, Image.Image]:
    """The mask's box with 50 % margin (at least 160 px across), plain and outlined, longest side `side`."""
    x0, y0, x1, y1 = m["box"]
    w, h = x1 - x0, y1 - y0
    half = max(w, h, 107) * margin
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    bx = [int(max(0, cx - half)), int(max(0, cy - half)), int(min(img.width, cx + half)), int(min(img.height, cy + half))]
    plain = img.crop(bx)
    sub = results.decode_box(m["rle"], bx)                     # bool, crop-sized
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


def data_url(im: Image.Image) -> str:
    buf = io.BytesIO()
    im.convert("RGB").save(buf, "JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


CONTEXT_PROMPT = """You check labels made by an automatic segmenter on underwater kelp-forest video frames.
Image 1 is the whole frame, with a magenta box around the object in question; use it for scene context
(lighting, distance, what this kind of object looks like elsewhere in the frame).
Image 2 is a crop around the object. Image 3 is the same crop with the proposed mask outlined in magenta.
Proposed label: "{name}".
Answer two things: is the outlined object a {name} (not part of one, not two merged, not something
else such as rock, kelp or a shadow), and does the outline cover that object reasonably well?
Small, distant or blurry objects still count if they are recognisably a {name} in this scene.
Reply with JSON only: {{"verdict": "yes" | "no" | "unsure", "confidence": 0-100, "reason": "<= 12 words"}}"""


def frame_view(img: Image.Image, box, width: int = 768) -> Image.Image:
    """The whole frame at `width` px with the mask's box drawn (scene context)."""
    s = width / img.width
    out = img.resize((width, round(img.height * s)), Image.LANCZOS)
    x0, y0, x1, y1 = [v * s for v in box]
    pad = 4
    ImageDraw.Draw(out).rectangle([x0 - pad, y0 - pad, x1 + pad, y1 + pad], outline=OUTLINE, width=3)
    return out


def ask(endpoint: str, model: str, name: str, plain, drawn, timeout: float, whole=None) -> tuple[str, float]:
    images = ([whole] if whole is not None else []) + [plain, drawn]
    prompt = (CONTEXT_PROMPT if whole is not None else PROMPT).format(name=name)
    body = {"model": model, "temperature": 0, "max_tokens": 400,
            "messages": [{"role": "user", "content": [
                *[{"type": "image_url", "image_url": {"url": data_url(im)}} for im in images],
                {"type": "text", "text": prompt}]}]}
    req = urllib.request.Request(endpoint.rstrip("/") + "/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        text = json.load(r)["choices"][0]["message"]["content"]
    return text, time.time() - t


def parse(text: str) -> dict:
    """The last {...} in the reply (a thinking model may write before it); unparsable -> unsure, 0."""
    found = re.findall(r"\{[^{}]*\}", text or "")
    for blob in reversed(found):
        try:
            d = json.loads(blob)
            v = str(d.get("verdict", "")).lower()
            if v in ("yes", "no", "unsure"):
                return {"verdict": v, "confidence": float(d.get("confidence", 0)), "reason": d.get("reason", "")}
        except (ValueError, TypeError):
            continue
    return {"verdict": "unsure", "confidence": 0.0, "reason": "unparsable reply"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--project", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--endpoint", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--side", type=int, default=512, help="longest side of each crop sent, px")
    ap.add_argument("--all-frames", action="store_true",
                    help="judge every frame with SAM results, not only accepted ones (no review yet)")
    ap.add_argument("--context", action="store_true",
                    help="variant B: also send the whole frame with the box, a wider crop (margin 1.5) and CONTEXT_PROMPT")
    ap.add_argument("--limit", type=int, default=0, help="stop after this many new masks (0 = all)")
    ap.add_argument("--timeout", type=float, default=300)
    a = ap.parse_args()

    folder = a.project.resolve()
    if not a.endpoint.startswith(("http://127.0.0.1", "http://localhost")):
        sys.exit("The judge must run on this laptop (images never leave it): --endpoint must be 127.0.0.1 or localhost.")
    names = {cid: c["name"] for cid, c in object_classes(folder).items()}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if a.out.is_file():
        done = {(d["frame"], d["mask_id"]) for d in map(json.loads, a.out.read_text().splitlines()) if d}
    n, cur_frame, img = 0, None, None
    with a.out.open("a") as out:
        for m in masks(folder, None, a.all_frames):
            if (m["frame"], m["mask_id"]) in done:
                continue
            if m["frame"] != cur_frame:
                cur_frame = m["frame"]
                img = Image.open(folder / "frames" / cur_frame).convert("RGB")
            name = names.get(m["class_id"]) if m["class_id"] is not None else m["unit"]
            plain, drawn = crops(img, m, a.side, 1.5 if a.context else 0.75)
            whole = frame_view(img, m["box"]) if a.context else None
            try:
                text, secs = ask(a.endpoint, a.model, name, plain, drawn, a.timeout, whole)
            except Exception as e:  # noqa: BLE001 — logged per mask, the run goes on
                text, secs = f"ERROR {type(e).__name__}: {e}", 0.0
                print(f"[judge] {cur_frame} #{m['mask_id']}: {text}", file=sys.stderr)
            row = {k: m[k] for k in ("frame", "mask_id", "unit", "class_id", "score", "area", "source", "gt")}
            row.update(name=name, model=a.model, variant="context" if a.context else "crop", seconds=round(secs, 2), raw=text, **parse(text))
            out.write(json.dumps(row) + "\n")
            out.flush()
            n += 1
            print(f"[judge] {n} {cur_frame} #{m['mask_id']} {name}: gt={m['gt']} judge={row['verdict']} "
                  f"{row['confidence']:.0f} ({secs:.1f} s)", flush=True)
            if a.limit and n >= a.limit:
                break


if __name__ == "__main__":
    main()
