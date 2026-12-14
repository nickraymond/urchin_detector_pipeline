"""Try new OWL prompts on a project's frames (Nick, 2026-12-12: "lets see how OWL does with a few kelp prompts").

Runs OWLv2 (the screen's model, google/owlv2-base-patch16-ensemble, Apache-2.0) once per frame at the screen's
size (long side 960 px), computes every prompt's score per patch from the same image features, and keeps each
prompt's boxes on its own (prompts do not compete), after a plain NMS (IoU 0.5) so a reviewer sees one box per
object. Read-only on the project. Writes, for viewing on this laptop only:
  <out>/boxes.jsonl   one line per frame: {frame, prompt: [[score, [x0, y0, x1, y1] fractions], ...]}
  <out>/index.html + <out>/img/   per prompt: counts, then example frames with that prompt's boxes drawn.

    uv run python research/owl_prompts/prompt_probe.py --project <p> --out <dir> --prompts "kelp" "giant kelp"
"""

from __future__ import annotations

import argparse
import html
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from app.screen import index, owl  # noqa: E402

SIZE = 960
COLOURS = ["#c026d3", "#16a34a", "#2563eb", "#ea580c", "#0891b2", "#ca8a04", "#dc2626", "#7c3aed"]


def nms(boxes: list, iou_max: float = 0.5) -> list:
    out = []
    for s, b in sorted(boxes, key=lambda x: -x[0]):
        if all(_iou(b, o[1]) < iou_max for o in out):
            out.append([s, b])
    return out


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def boxes_per_prompt(m: owl.Owl, image: Image.Image, box_min: float) -> dict[str, list]:
    torch = m.torch
    pix = m.proc(images=image, return_tensors="pt")["pixel_values"].to(m.device)
    with torch.no_grad():
        fmap = m.model.image_embedder(pixel_values=pix)[0]
        feats = fmap.reshape(1, -1, fmap.shape[-1])
        mask = torch.ones(1, len(m.prompts), dtype=torch.bool, device=m.device)
        logits, _ = m.model.class_predictor(feats, m._q, mask)
        sc = torch.sigmoid(logits[0].float()).cpu().numpy()                 # (P, Q)
        pb = m.model.box_predictor(feats, fmap)[0].float().cpu().numpy()     # (P, 4) cx cy w h
    W, H = image.size
    side = max(W, H)
    out = {}
    for q, p in enumerate(m.prompts):
        keep = []
        for i in np.nonzero(sc[:, q] >= box_min)[0]:
            cx, cy, w, h = pb[i]
            x0, y0, x1, y1 = (cx - w / 2) * side, (cy - h / 2) * side, (cx + w / 2) * side, (cy + h / 2) * side
            keep.append([round(float(sc[i, q]), 4), [round(max(0.0, x0) / W, 4), round(max(0.0, y0) / H, 4),
                                                     round(min(W, x1) / W, 4), round(min(H, y1) / H, 4)]])
        out[p] = nms(keep)
    return out


def draw(image: Image.Image, boxes: list, colour: str, cut: float) -> Image.Image:
    im = image.copy()
    d = ImageDraw.Draw(im)
    W, H = im.size
    for s, b in boxes:
        if s < cut:
            continue
        xy = [b[0] * W, b[1] * H, b[2] * W, b[3] * H]
        d.rectangle(xy, outline=colour, width=3)
        d.text((xy[0] + 3, xy[1] + 2), f"{s:.2f}", fill=colour)
    return im


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--project", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--prompts", nargs="+", required=True)
    ap.add_argument("--box-min", type=float, default=0.10, help="boxes kept in boxes.jsonl")
    ap.add_argument("--show", type=float, default=0.30, help="boxes drawn and counted (the screen's own 0.30)")
    ap.add_argument("--examples", type=int, default=12)
    ap.add_argument("--device", default="mps")
    a = ap.parse_args()
    folder = a.project.resolve()
    frames = sorted(p.name for p in (folder / "frames").glob("*.jpg") if not p.name.startswith("._"))
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "img").mkdir(exist_ok=True)
    m = owl.Owl(index.MODEL_ID, a.device)
    m.set_prompts(a.prompts)
    res_path = a.out / "boxes.jsonl"
    done = {}
    if res_path.is_file():
        done = {d["frame"]: d for d in map(json.loads, res_path.read_text().splitlines()) if d}
    with res_path.open("a") as f:
        for n, fr in enumerate(frames, 1):
            if fr in done:
                continue
            im = Image.open(folder / "frames" / fr).convert("RGB")
            im.thumbnail((SIZE, SIZE))
            row = {"frame": fr, **boxes_per_prompt(m, im, a.box_min)}
            f.write(json.dumps(row) + "\n")
            f.flush()
            done[fr] = row
            if n % 20 == 0:
                print(f"[probe] {n}/{len(frames)} frames", flush=True)
    rows = [done[fr] for fr in frames if fr in done]
    # the page
    parts, summary = [], []
    for pi, p in enumerate(a.prompts):
        colour = COLOURS[pi % len(COLOURS)]
        best = {r["frame"]: max([s for s, _ in r.get(p, [])], default=0.0) for r in rows}
        with_box = [fr for fr, s in best.items() if s >= a.show]
        nbox = sum(sum(s >= a.show for s, _ in r.get(p, [])) for r in rows)
        summary.append(f"<tr><td style='color:{colour}'><b>{html.escape(p)}</b></td><td>{len(with_box)} of {len(rows)}</td>"
                       f"<td>{nbox}</td><td>{np.median([best[f] for f in with_box]) if with_box else 0:.2f}</td></tr>")
        top = sorted(with_box, key=lambda fr: -best[fr])[:a.examples]
        rnd = [fr for fr in random.Random(pi).sample(with_box, min(len(with_box), a.examples)) if fr not in top][:a.examples // 2]
        tiles = []
        for label, group in (("highest scores", top), ("random frames with a box", rnd)):
            tiles.append(f"<h3>{label}</h3>")
            for fr in group:
                im = Image.open(folder / "frames" / fr).convert("RGB")
                im.thumbnail((SIZE, SIZE))
                r = next(r for r in rows if r["frame"] == fr)
                name = f"{pi}_{Path(fr).stem}.jpg"
                draw(im, r.get(p, []), colour, a.show).save(a.out / "img" / name, quality=85)
                tiles.append(f"<figure><img src='img/{name}'><figcaption>{html.escape(fr)} · best {best[fr]:.2f}</figcaption></figure>")
        parts.append(f"<h2 id='p{pi}' style='color:{colour}'>{html.escape(p)}</h2>" + "".join(tiles))
    page = (f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>OWL prompt probe</title><style>"
            "body{font-family:system-ui,sans-serif;margin:16px} td,th{border:1px solid #ccc;padding:2px 8px}"
            "table{border-collapse:collapse} figure{display:inline-block;margin:4px;width:480px}"
            "img{width:480px} figcaption{font-size:11px;color:#666}</style></head><body>"
            f"<h1>OWL prompts on {html.escape(folder.name)}</h1><p>{len(rows)} frames, boxes at score &ge; {a.show} "
            f"(the screen's cutoff), one box per object after NMS. Each prompt is scored on its own.</p>"
            "<table><tr><th>prompt</th><th>frames with a box</th><th>boxes</th><th>median best score</th></tr>"
            + "".join(summary) + "</table>" + "".join(parts) + "</body></html>")
    (a.out / "index.html").write_text(page)
    print(f"[probe] done: {a.out / 'index.html'}")
    for s in summary:
        print("[probe]", s)


if __name__ == "__main__":
    main()
