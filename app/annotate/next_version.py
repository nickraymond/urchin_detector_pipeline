"""Dataset's other way out (D244): when a project's stills all belong to a dataset of another project, Create makes that
dataset's next version instead of a new dataset. What the page shows and what the job needs; the writing is
app/datasets/correct.py."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from app import project
from app.annotate import dataset, missing
from app.datasets import correct, versions
from app.review import state
from app.stages import extract


def seen(folder: Path, conn, approved: dict[str, list[int]]) -> str:
    """Changes with every mask and every ignored area that would go into the version."""
    away = {f: b for f, b in missing.unlabeled(folder, conn).items() if f in approved}
    return hashlib.sha256(json.dumps([sorted(approved.items()), sorted(away.items())]).encode()).hexdigest()[:16]


def holder(data_dir: Path, folder: Path, files: list[str], class_list: list[dict]) -> tuple[Path, dict] | None:
    """(project folder, manifest) of the newest dataset with an ID, of another project, that holds all these stills."""
    if not files:
        return None
    found = []
    for name in project.list_projects(data_dir):
        other = project.project_path(data_dir, name)
        if name == Path(folder).name:
            continue
        for m in versions.list_versions(other):
            if not dataset.ID_RULE.match(m.get("dataset_id") or "") or any(c.get("project") == Path(folder).name for c in m.get("combined_from") or []):
                continue
            has = {f["file"]: f for f in m["frames"]}
            if all(f in has for f in files) and correct.object_classes(m["classes"]) == correct.object_classes(class_list):
                found.append((m.get("created") or "", m["number"], other, m, has))
    for _, _, other, m, has in sorted(found, key=lambda x: x[:2], reverse=True):
        if all(correct.same_picture(extract.find_file(folder, f), has[f]) for f in files):
            return other, m
    return None


def _now(folder: Path, conn, approved: dict[str, list[int]], class_list: list[dict], old: dict, had: dict) -> dict:
    """The project's stills as the export would write them, as correct.labels."""
    away, objects, ignored = missing.unlabeled(folder, conn), {}, {}
    for f, ids in approved.items():
        now = [[x0, y0, x1 - x0, y1 - y0] for x0, y0, x1, y1 in away.get(f, [])]
        for o in state.final(folder, conn, f, class_list)["objects"]:
            if o["mask_id"] in ids:
                objects[o["class_id"]] = objects.get(o["class_id"], 0) + 1
            else:
                x0, y0, x1, y1 = o["box"]
                now.append([x0, y0, x1 - x0, y1 - y0])
        ignored[f] = correct.left_out(old, had.get(f), f, Path(folder).name, now)[0]
    return {"objects": objects, "ignored": ignored}


def view(data_dir: Path, folder: Path, conn, v: dict, class_list: list[dict]) -> dict | None:
    """What the page shows, from split.view's `v`: {"name" (the dataset's own name), "old", "new" (their IDs), "into": "<project>:<number>", "seen", "made": the new
    one is there, "stills", "rows": [(name, old n, new n)] on the project's stills, "parts": [(part, stills)] of all};
    None when the stills belong to no dataset."""
    files = sorted(v["approved"])
    got = holder(data_dir, folder, files, class_list)
    if got is None:
        return None
    other, m = got
    now, at = seen(folder, conn, v["approved"]), m.get("corrected_from") or {}
    before = next((x for x in versions.list_versions(other) if x["number"] == at.get("number")), None)
    made = at.get("project") == Path(folder).name and at.get("seen") == now and before is not None
    old = before if made else m
    was = correct.labels(other, old, files)
    have = correct.labels(other, m, files) if made else _now(folder, conn, v["approved"], class_list, old, was["ignored"])
    areas = [sum(len(b) for b in x["ignored"].values()) for x in (was, have)]
    rows = [(c["name"], was["objects"].get(c["id"], 0), have["objects"].get(c["id"], 0))
            for c in class_list if c.get("kind", "object") == "object" and (was["objects"].get(c["id"]) or have["objects"].get(c["id"]))]
    return {"name": old.get("name") or "", "old": old["dataset_id"] or f"version {old['number']}", "new": m["dataset_id"] if made else dataset.next_id(data_dir, m["dataset_id"][0]),
            "into": f"{other.name}:{m['number']}", "seen": now, "made": made, "stills": len(files),
            "rows": [*rows, ("Ignored areas", *areas)],
            "parts": [(p, sum(1 for f in m["frames"] if f["split"] == p)) for p in ("train", "valid", "test")]}
