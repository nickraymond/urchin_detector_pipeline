"""Judge OWL's boxes before SAM (Nick, 2026-12-11: "test this new order").

For every OWL box (score >= 0.30, the screen's own threshold; Nick's later box edits are NOT used, so this is
what the judge would see in place of box review) on an accepted frame, the local VLM sees the whole frame with
the box drawn plus a crop, and names what is in the box from the project's classes or "none". Ground truth
comes from Nick's final reviewed masks on that frame (plus his corrections from the review page): the box is
matched to the kept mask whose bounding box overlaps it most (IoU >= 0.3); that mask's class is the truth,
"none" if no kept mask matches. Every real urchin counts, small or blurry (Nick, 2026-12-11).

Read-only on the project. One JSON line per box in --out (resumable). Then:
    python research/vlm_judge/box_judge.py --summary <out>.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
import zlib
from collections import Counter
from pathlib import Path

import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from app.screen import box_review, index  # noqa: E402
from app.screen.videos import FRAME  # noqa: E402
import judge  # noqa: E402  (crops' helpers, data_url, endpoint rules)

PROMPT = """You check object boxes proposed by a fast detector on underwater kelp-forest video frames.
Image 1 is the whole frame with the proposed box in magenta (for scene context: lighting, distance, what
things look like elsewhere). Image 2 is a crop around the box.
The detector says the box holds: "{prompt}".
What is the main object inside the box? Choose exactly one of: {choices}, none.
"none" means rock, kelp, sand, a shadow, water, or something not in the list. Small, distant or blurry
objects still count if they are recognisable in this scene.
Reply with JSON only: {{"label": "<one choice>", "confidence": 0-100, "reason": "<= 12 words"}}"""


def iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def class_names(folder: Path) -> tuple[dict, dict]:
    """{id: name} of object classes, and {prompt: name} (a sam_group's shared prompt maps to the group name)."""
    doc = yaml.safe_load((folder / "classes.yaml").read_text())
    objs = [c for c in doc["classes"] if c.get("kind", "object") == "object"]
    names = {c["id"]: (c.get("sam_group") or c["name"]) for c in objs}
    prompts = {p: (c.get("sam_group") or c["name"]) for c in objs for p in c["prompts"]}
    return names, prompts


def truth_masks(folder: Path, frame: str, conn, names: dict, flips: dict) -> list[tuple[list, str]]:
    """(box in pixels, class name) of every mask that is right on the reviewed frame."""
    raw = json.loads((folder / "sam_raw" / f"{frame}.json").read_text())
    rev = {r[0]: (r[1], r[2]) for r in conn.execute(
        "SELECT mask_id, class_id, deleted FROM mask_review WHERE frame = ?", (frame,))}
    out = []
    for unit, u in raw["units"].items():
        if u.get("kind") != "object":
            continue
        for m in u["masks"]:
            cid, deleted = rev.get(m["mask_id"], (None, 0))
            keep = not deleted
            keep = flips.get((frame, m["mask_id"]), keep)
            if keep:
                c = cid if cid is not None else m.get("class_id")
                out.append((m["box"], names.get(c, unit) if c is not None else unit))
    return out


def load_flips(path) -> dict:
    """Nick's review-page answers -> {(frame, mask_id): kept?} for the masks whose label he called wrong."""
    if not path:
        return {}
    out = {}
    for a in json.load(open(path)):
        if a.get("answer") in ("my_label_wrong", "both_wrong"):
            was_kept = a["section"].startswith("kept")
            out[(a["frame"], a["mask_id"])] = not was_kept
    return out


def run(a) -> None:
    folder = a.project.resolve()
    if not a.endpoint.startswith(("http://127.0.0.1", "http://localhost")):
        sys.exit("--endpoint must be 127.0.0.1 or localhost: images never leave the laptop.")
    names, prompts = class_names(folder)
    choices = ", ".join(sorted(set(names.values())))
    flips = load_flips(a.corrections)
    conn = sqlite3.connect((folder / "state.sqlite").absolute().as_uri() + "?mode=ro", uri=True)
    frames = [r[0] for r in conn.execute("SELECT frame FROM frame_review WHERE accepted = 1 ORDER BY frame")]
    done = set()
    if a.out.is_file():
        done = {(d["frame"], d["box_i"]) for d in map(json.loads, a.out.read_text().splitlines()) if d
                and not str(d.get("raw", "")).startswith("ERROR")}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with a.out.open("a") as out:
        for frame in frames:
            fm = FRAME.match(frame)
            if not fm or not (folder / "frames" / frame).is_file():
                continue
            still = next((s for s in index.read_stills(folder, fm["code"]) if s.get("status") == "screened"
                          and round(float(s["t"]) * 1000) == int(fm["ms"])), None)
            if still is None:
                continue
            boxes = box_review.owl_boxes(still)
            if not boxes:
                continue
            img = Image.open(folder / "frames" / frame).convert("RGB")
            truth = truth_masks(folder, frame, conn, names, flips)
            for i, (prompt, score, xy) in enumerate(boxes):
                if (frame, i) in done:
                    continue
                px = [xy[0] * img.width, xy[1] * img.height, xy[2] * img.width, xy[3] * img.height]
                best = max(truth, key=lambda t: iou(px, t[0]), default=None)
                gt = best[1] if best and iou(px, best[0]) >= 0.3 else "none"
                m = {"box": [int(v) for v in px]}
                crop = img.crop(_pad(px, img, 0.75))
                if max(crop.size) > a.side:
                    s = a.side / max(crop.size)
                    crop = crop.resize((round(crop.width * s), round(crop.height * s)), Image.LANCZOS)
                whole = judge.frame_view(img, m["box"])
                proposed = prompts.get(prompt, prompt)
                text, secs = _ask(a, PROMPT.format(prompt=proposed, choices=choices), [whole, crop])
                row = {"frame": frame, "box_i": i, "prompt": prompt, "proposed": proposed, "owl": score,
                       "area_frac": round((xy[2] - xy[0]) * (xy[3] - xy[1]), 5), "prompt_box": box_review.area([0, 0, xy]) < box_review.MAX_PROMPT_AREA,
                       "gt": gt, "seconds": round(secs, 2), "raw": text, **_parse(text, set(names.values()))}
                out.write(json.dumps(row) + "\n")
                out.flush()
                n += 1
                print(f"[box] {n} {frame} #{i} {proposed} owl={score:.2f}: gt={gt} judge={row['label']} "
                      f"{row['confidence']:.0f} ({secs:.1f} s)", flush=True)
                if a.limit and n >= a.limit:
                    return


def _pad(px, img, margin):
    w, h = px[2] - px[0], px[3] - px[1]
    half = max(w, h, 107) * margin
    cx, cy = (px[0] + px[2]) / 2, (px[1] + px[3]) / 2
    return [int(max(0, cx - half)), int(max(0, cy - half)), int(min(img.width, cx + half)), int(min(img.height, cy + half))]


def _ask(a, prompt, images):
    import time
    import urllib.request
    body = {"model": a.model, "temperature": 0, "max_tokens": 400, "messages": [{"role": "user", "content": [
        *[{"type": "image_url", "image_url": {"url": judge.data_url(im)}} for im in images],
        {"type": "text", "text": prompt}]}]}
    req = urllib.request.Request(a.endpoint.rstrip("/") + "/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t = time.time()
    try:
        with urllib.request.urlopen(req, timeout=a.timeout) as r:
            return json.load(r)["choices"][0]["message"]["content"], time.time() - t
    except Exception as e:  # noqa: BLE001 — logged per box; a re-run retries it
        print(f"[box] ERROR {type(e).__name__}: {e}", file=sys.stderr)
        return f"ERROR {type(e).__name__}: {e}", 0.0


def _parse(text, labels):
    for blob in reversed(re.findall(r"\{[^{}]*\}", text or "")):
        try:
            d = json.loads(blob)
        except ValueError:
            continue
        lab = str(d.get("label", "")).strip().lower()
        if lab in labels or lab == "none":
            return {"label": lab, "confidence": float(d.get("confidence", 0) or 0), "reason": d.get("reason", "")}
    return {"label": "unparsable", "confidence": 0.0, "reason": ""}


def summary(paths) -> None:
    rows = [json.loads(l) for p in paths for l in open(p) if l.strip()]
    rows = [r for r in rows if not str(r.get("raw", "")).startswith("ERROR")]
    ok = lambda r: r["gt"] == r["proposed"]                       # OWL's box is a right box
    print(f"OWL boxes judged: {len(rows)} on {len({r['frame'] for r in rows})} frames; "
          f"{sum(map(ok, rows))} right ({sum(map(ok, rows)) / max(1, len(rows)):.0%}); "
          f"mean {sum(r['seconds'] for r in rows) / max(1, len(rows)):.1f} s per box\n")
    print("Truth (rows) vs judge's label (columns):\n")
    labs = sorted({r["label"] for r in rows} | {r["gt"] for r in rows})
    c = Counter((r["gt"], r["label"]) for r in rows)
    print("| truth \\ judge | " + " | ".join(labs) + " |\n|" + "---|" * (len(labs) + 1))
    for g in sorted({r["gt"] for r in rows}):
        print(f"| {g} | " + " | ".join(str(c[(g, l)]) for l in labs) + " |")
    print("\n| OWL said | truth | boxes | judge agreed with OWL | judge named the truth |\n|---|---|---|---|---|")
    for (p, g), rs in sorted(Counter((r["proposed"], r["gt"]) for r in rows).items()):
        sub = [r for r in rows if r["proposed"] == p and r["gt"] == g]
        print(f"| {p} | {g} | {rs} | {sum(r['label'] == p for r in sub)} | {sum(r['label'] == g for r in sub)} |")
    # rule: auto-accept a box when the judge names OWL's class with confidence >= c; held-out halves by frame
    def stats(rs, cc):
        acc = [r for r in rs if r["label"] == r["proposed"] and r["confidence"] >= cc]
        bad = sum(not ok(r) for r in acc)
        return len(acc), bad
    half = lambda r: zlib.crc32(f'{r["frame"]}#{r["box_i"]}'.encode()) % 2   # by box: 18 frames are too few to split
    A, B = [r for r in rows if half(r) == 0], [r for r in rows if half(r) == 1]
    print("\n| target wrong | conf cut (picked on half A) | half B auto-accepted | half B wrong among them | half B to review |\n|---|---|---|---|---|")
    for t in (0.02, 0.05):
        cut = next((cc for cc in range(0, 101, 5) if stats(A, cc)[0] and stats(A, cc)[1] / stats(A, cc)[0] <= t), None)
        if cut is None:
            print(f"| {t:.0%} | none reaches it | - | - | - |")
            continue
        n, bad = stats(B, cut)
        print(f"| {t:.0%} | >= {cut} | {n} of {len(B)} ({n / max(1, len(B)):.0%}) | {bad / max(1, n):.1%} | {len(B) - n} |")
    pb = [r for r in rows if r.get("prompt_box")]
    rej = [r for r in pb if r["label"] != r["proposed"]]
    print(f"\nSAM prompt boxes (< 10 % of the frame): {len(pb)}; judge would hold back {len(rej)} "
          f"({sum(not ok(r) for r in rej)} of them really wrong, {sum(ok(r) for r in rej)} real objects held back).")
    fr = {}
    for r in pb:
        fr.setdefault(r["frame"], []).append(r["label"] == r["proposed"])
    print(f"Frames where the judge passes no box (SAM's box run could be skipped): {sum(not any(v) for v in fr.values())} of {len(fr)}.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--summary", nargs="+")
    ap.add_argument("--project", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--corrections", help="Nick's review-page export (answers JSON)")
    ap.add_argument("--endpoint", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--model", default="mlx-community/gemma-4-26B-A4B-it-qat-4bit")
    ap.add_argument("--side", type=int, default=512)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--timeout", type=float, default=300)
    a = ap.parse_args()
    if a.summary:
        summary(a.summary)
    else:
        run(a)


if __name__ == "__main__":
    main()
