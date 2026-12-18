"""The score threshold for a flywheel round (D194 Lead call b): the F1-best threshold on the model's own held-out test
stills (its evaluate job's predictions against the dataset's boxes, IoU >= 0.5), so the round's stills play no part.

    python -m app.flywheel.threshold <model folder> <dataset folder (datasets/vN)>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

STEPS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def _iou(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    i = ix * iy
    return i / (aw * ah + bw * bh - i) if i else 0.0


def table(preds: list[dict], truth: dict[str, list]) -> list[dict]:
    """Per threshold: tp, fp, objects, precision, recall, F1 (greedy match, highest score first)."""
    out = []
    for t in STEPS:
        tp = fp = n = 0
        for p in preds:
            g = truth.get(p["file"], [])
            n += len(g)
            used: set[int] = set()
            for b in sorted((b for b in p["boxes"] if b[5] >= t), key=lambda b: -b[5]):
                best, j = max(((_iou(b[1:5], x), k) for k, x in enumerate(g) if k not in used), default=(0.0, -1))
                if best >= 0.5:
                    tp += 1
                    used.add(j)
                else:
                    fp += 1
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / n if n else 0.0
        out.append({"t": t, "tp": tp, "fp": fp, "objects": n, "p": round(pr, 4), "r": round(rc, 4),
                    "f1": round(2 * pr * rc / (pr + rc), 4) if pr + rc else 0.0})
    return out


def best(model_dir: Path, dataset_dir: Path) -> dict:
    evals = sorted((Path(model_dir) / "eval").glob("v*/predictions.jsonl"), key=lambda p: p.stat().st_mtime)
    if not evals:
        raise SystemExit(f"No evaluate results in {model_dir}/eval: run Evaluate on the model first.")
    preds = [json.loads(x) for x in evals[-1].read_text().splitlines() if x.strip()]
    coco = json.loads((Path(dataset_dir) / "detector_coco.json").read_text())
    names = {i["id"]: i["file_name"].split("/")[-1] for i in coco["images"]}
    truth: dict[str, list] = {}
    for a in coco["annotations"]:
        truth.setdefault(names[a["image_id"]], []).append(a["bbox"])
    rows = table(preds, truth)
    top = max(rows, key=lambda r: (r["f1"], r["t"]))
    return {"threshold": top["t"], "best": top, "table": rows, "eval": str(evals[-1].parent)}


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    print(json.dumps(best(Path(sys.argv[1]), Path(sys.argv[2]))))
