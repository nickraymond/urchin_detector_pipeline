"""Partly covered masks the small model drew go back through OWL + SAM (Nick, 2026-12-18: "take the partials and
re-run through sam and owl if they came from the small model, then pass them back to me for fixes").

For each such mask on the training project's fix list: the OWL box of that still that covers it most (OWL already ran on
every still; its boxes are in owl_stills/) joined with the mask's own box give one box prompt; with no OWL box
overlapping, the mask's box grows by 10 % each side and 40 % upwards (a ship's missed part is its superstructure). Each
still gets one "Add a missed object" job (SAM 3 with a box, the app's own job), so the new masks land unreviewed in
the still's labels and show on the phone review; the old mask stays until the review decides. Partly covered masks
SAM drew are left for the Fix list as they are.

    python -m app.flywheel.refix <app url> <project folder> <round json of the round that added model masks>...
"""

from __future__ import annotations

import json
import sys
import time
import urllib.request
from pathlib import Path

from app import db
from app.annotate import phone
from app.sam import classes

MIN_COVER = 0.3   # an OWL box counts when it covers this much of the mask's box
MAX_GROW = 2.5    # ... and is at most this many times the mask's box


def _cover(a, b) -> float:
    """How much of box a (x0, y0, x1, y1) box b covers."""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = (a[2] - a[0]) * (a[3] - a[1])
    return ix * iy / area if area else 0.0


def prompt_box(box: list[int], owl: list[list[float]], w: int, h: int) -> tuple[list[int], int]:
    """The box prompt for one partly covered mask and how many OWL boxes went into it."""
    # the one OWL box that covers the mask most (two ships side by side must not become one prompt)
    area = (box[2] - box[0]) * (box[3] - box[1])
    owl = [o for o in owl if (o[2] - o[0]) * (o[3] - o[1]) <= MAX_GROW * area]   # not a box around a whole fleet
    best = max(owl, key=lambda o: (_cover(box, o), -abs((o[2] - o[0]) * (o[3] - o[1]))), default=None)
    near = [best] if best is not None and _cover(box, best) >= MIN_COVER else []
    if near:
        x0, y0 = min([box[0]] + [o[0] for o in near]), min([box[1]] + [o[1] for o in near])
        x1, y1 = max([box[2]] + [o[2] for o in near]), max([box[3]] + [o[3] for o in near])
    else:
        bw, bh = box[2] - box[0], box[3] - box[1]
        x0, x1, y0, y1 = box[0] - 0.1 * bw, box[2] + 0.1 * bw, box[1] - 0.4 * bh, box[3]
    return [max(0, int(x0)), max(0, int(y0)), min(w - 1, int(x1)), min(h - 1, int(y1))], len(near)


def plan(folder: Path, model_masks: set[tuple[str, int]]) -> list[dict]:
    conn = db.connect(folder / "state.sqlite")
    try:
        fix = phone.to_fix(folder, conn)
        cls = {(r[0], r[1]): r[2] for r in conn.execute("select frame, mask_id, class_id from mask_review")}
    finally:
        conn.close()
    data = classes.read(folder)["data"] or {}
    by_prompt = {pr: c["id"] for c in data.get("classes", []) if c.get("kind") == "object" for pr in c.get("prompts", [])}
    out = []
    for f, ids in fix.items():
        mine = [m for m in ids if (f, m) in model_masks]
        if not mine:
            continue
        raw = json.loads((folder / "sam_raw" / f"{f}.json").read_text())
        w, h = raw["width"], raw["height"]
        masks = {m["mask_id"]: m for u in raw["units"].values() for m in u["masks"]}
        owl_p = folder / "owl_stills" / f"{f}.json"
        owl = [[b[2][0] * w, b[2][1] * h, b[2][2] * w, b[2][3] * h]
               for b in (json.loads(owl_p.read_text()).get("boxes", []) if owl_p.exists() else [])]
        items = []
        for m in mine:
            box, n = prompt_box(masks[m]["box"], owl, w, h)
            cid = cls.get((f, m)) or by_prompt.get(masks[m].get("prompt"))
            items.append({"mask": m, "class_id": cid, "box": box, "owl_boxes": n})
        out.append({"file": f, "items": items})
    return out


def submit(url: str, project: str, todo: list[dict]) -> list[dict]:
    for t in todo:
        body = json.dumps({"items": [{"class_id": i["class_id"], "box": i["box"]} for i in t["items"]]}).encode()
        req = urllib.request.Request(f"{url}/p/{project}/labels/add/{t['file']}", data=body, method="POST",
                                     headers={"Origin": url, "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            t["job_id"] = json.loads(r.read())["job_id"]
    return todo


if __name__ == "__main__":
    if len(sys.argv) < 4:
        raise SystemExit(__doc__)
    url, folder = sys.argv[1].rstrip("/"), Path(sys.argv[2])
    model_masks = set()
    for p in sys.argv[3:]:
        rec = json.loads(Path(p).read_text())
        model_masks |= {(f, m["mask_id"]) for f, s in rec["stills"].items() for m in s["model_added"]}
    todo = plan(folder, model_masks)
    log = folder / "flywheel" / "refix.json"
    todo = submit(url, folder.name, todo)
    log.write_text(json.dumps({"at": time.strftime("%Y-%m-%dT%H:%M:%S"), "stills": todo}, indent=1))
    print(f"{sum(len(t['items']) for t in todo)} masks on {len(todo)} stills queued; {log}")
