"""A dataset's next version from a project that corrected some of its stills (D244; Nick, 2026-12-30: "Let's add that
feature first so I test a live demo with all the working parts").

The project's stills are the dataset's own pictures (same file name, same SHA-256). `write` copies the dataset's newest
files into the next version of the project that holds it and changes only those stills: their objects, class map,
checked classes and metrics row come from the project's export. Every still keeps its part, group and name, also in a
dataset made by a script, and the version it follows is only read. The places the older version left out on a still stay
left out, together with the new ones: an animal that got its mask since is put back over them (samples.painted).

The manifest says where it came from: "corrected_from" {"project", "number" and "dataset_id" of the version it follows,
"stills", "seen": what the project held then, "ignored": {still: the places it left out}, which a later version from the
same project may take back}."""

from __future__ import annotations

import csv
import functools
import io
import json
import os
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

from app.datasets import versions
from app.datasets.versions import FreezeError, _counts, _sha, content_hash, sha256_file
from app.export.splits import SPLITS

BY_HAND = "{} of {} was changed by hand: no next version can be made of it."

KEPT = ("frame", "seg_mask", "split", "source", "timestamp_ms")      # of a corrected still's metrics row


def object_classes(class_list: list[dict]) -> set[tuple[int, str]]:
    return {(c["id"], c["name"]) for c in class_list if c.get("kind", "object") == "object"}


@functools.lru_cache(maxsize=4096)
def _image(path: str, mtime: int, size: int) -> str:
    return sha256_file(Path(path)) + Path(path).suffix.lower()


def same_picture(path: Path | None, frame: dict) -> bool:
    if path is None:
        return False
    st = path.stat()
    return _image(str(path), st.st_mtime_ns, st.st_size) == frame["image"]


def labels(folder: Path, manifest: dict, files) -> dict:
    """What a version has on these stills: {"objects": {class id: n}, "ignored": {still: places left out}}."""
    coco = json.loads((versions.root(folder) / f"v{manifest['number']}" / "detector_coco.json").read_text())
    ids = {i["id"]: i for i in coco["images"] if i["file_name"] in set(files)}
    objects: dict[int, int] = {}
    for a in coco["annotations"]:
        if a["image_id"] in ids:
            objects[a["category_id"]] = objects.get(a["category_id"], 0) + 1
    return {"objects": objects, "ignored": {i["file_name"]: i.get("ignore_boxes") or [] for i in ids.values()}}


@functools.lru_cache(maxsize=64)
def _lessons(top: str, number: int, content: str) -> str:
    v = Path(top) / f"v{number}"
    m, coco = (json.loads((v / n).read_text()) for n in ("manifest.json", "detector_coco.json"))
    of = {i["id"]: i for i in coco["images"]}
    learned = {f["file"]: [{k: x for k, x in f.items() if k != "group"}, m["files"].get(f"seg_masks/{f.get('seg_mask')}")]
               for f in m["frames"] if f["split"] == "train"}
    for a in coco["annotations"]:
        f = of[a["image_id"]]["file_name"]
        if f in learned:
            learned[f].append({k: x for k, x in a.items() if k not in ("id", "image_id")})
    for i in coco["images"]:
        if i["file_name"] in learned:
            learned[i["file_name"]].append({k: x for k, x in i.items() if k != "id"})
    parts = sorted((f["file"], f["image"], f["split"]) for f in m["frames"])
    return _sha(json.dumps([m["classes"], m.get("outside"), parts, sorted(learned.items())], sort_keys=True).encode())


def same_lessons(folder: Path, a: dict, b: dict) -> bool:
    """Whether two versions (manifests) of a project teach a model the same: their Train stills with everything on them, and
    every still in the same part. Validate only picks a training's best step, so its labels may differ, as Test's may."""
    try:
        return len({_lessons(str(versions.root(folder)), m["number"], m["hash"]) for m in (a, b)}) == 1
    except (OSError, ValueError, KeyError):
        return False


def left_out(old: dict, had: list | None, file: str, source: str, now: list) -> tuple[list, list]:
    """(a still's places to leave out, those of them that `source` adds): what the older version left out, but for what
    this same project added to it earlier, and what the project leaves out now."""
    at = old.get("corrected_from") or {}
    mine = (at.get("ignored") or {}).get(file, []) if at.get("project") == source else []
    kept = [b for b in had or [] if b not in mine]
    adds = [b for b in now if b not in kept]
    return kept + adds, adds


def write(dest: Path, number: int, source: Path, files: list[str], dataset_id: str, seen: str = "") -> dict:
    """The next version of `dest`'s version `number`, with the stills `files` as `source`'s export/ has them. Returns
    {"number", "new", "manifest"}; new is False when nothing changed (none is written)."""
    dest, source = Path(dest), Path(source)
    versions.export_ready(source)
    top, out = versions.root(dest), source / "export"
    old_dir = top / f"v{int(number)}"
    have = versions.list_versions(dest)
    old = next((v for v in have if v["number"] == int(number)), None)
    if old is None:
        raise FreezeError(f"{dest.name} has no version {number} any more: open the Dataset page again.")
    later = next((v for v in have if (v.get("corrected_from") or {}).get("number") == old["number"]), None)
    if later:                                # two projects at once: the second would lose the first one's labels
        raise FreezeError(f"{later['dataset_id']} was made of {old.get('dataset_id') or old['name']} in the meantime: open the Dataset page again.")
    for rel in ("detector_coco.json", "frame_metrics.csv"):      # written anew below, so an edit by hand would get in unseen
        if rel in old["files"] and sha256_file(old_dir / rel) != old["files"][rel]:
            raise FreezeError(BY_HAND.format(rel, old.get('dataset_id') or old['name']))
    coco = json.loads((old_dir / "detector_coco.json").read_text())
    fresh = json.loads((out / "detector_coco.json").read_text())
    if object_classes(old["classes"]) != object_classes(json.loads((out / "seg_masks" / "classes.json").read_text())["classes"]):
        raise FreezeError(f"{old.get('dataset_id') or old['name']} has other classes than {source.name}.")
    frames = {f["file"]: dict(f) for f in old["frames"]}
    images, new_images = ({i["file_name"]: i for i in c["images"]} for c in (coco, fresh))
    for f in files:
        img = out / "images" / f
        if f not in frames or f not in images or f not in new_images or sha256_file(img) + img.suffix.lower() != frames[f]["image"]:
            raise FreezeError(f"{f} is not the same still as in {old.get('dataset_id') or old['name']}.")

    with (old_dir / "frame_metrics.csv").open(newline="") as fh:
        reader = csv.DictReader(fh)
        head, rows = list(reader.fieldnames or []), list(reader)
    with (out / "frame_metrics.csv").open(newline="") as fh:
        new_rows = {r["frame"]: r for r in csv.DictReader(fh)}
    changed = {images[f]["id"] for f in files}
    coco["annotations"] = [a for a in coco["annotations"] if a["image_id"] not in changed]
    last = max((a["id"] for a in coco["annotations"]), default=0)
    ids = {c["id"] for c in old["classes"]}
    known = np.array([i if i in ids else 0 for i in range(256)], np.uint8)
    masks: dict[str, bytes] = {}
    ours: dict[str, list] = {}
    for f in files:
        i, n = images[f], new_images[f]
        i["checked_classes"] = frames[f]["checked_classes"] = [c for c in n["checked_classes"] if c in ids]      # not another set's
        left, ours[f] = left_out(old, frames[f].get("ignore_boxes") or i.get("ignore_boxes"), f, source.name, n.get("ignore_boxes") or [])
        for d in (i, frames[f]):
            d.pop("ignore_boxes", None)
            if left:
                d["ignore_boxes"] = left
        for a in fresh["annotations"]:
            if a["image_id"] == n["id"]:
                last += 1
                coco["annotations"].append({**a, "id": last, "image_id": i["id"]})
        name = frames[f].get("seg_mask") or n["seg_mask"]
        if not frames[f].get("seg_mask") and any(x.get("seg_mask") == name for x in old["frames"]):
            name = f"{f}.png"
        with Image.open(out / "seg_masks" / n["seg_mask"]) as m:
            buf = io.BytesIO()
            Image.fromarray(known[np.asarray(m.convert("L"))], mode="L").save(buf, "PNG")
        masks[name], frames[f]["seg_mask"], i["seg_mask"] = buf.getvalue(), name, name
    for r in rows:
        if r["frame"] in files:
            r.update({k: v for k, v in new_rows[r["frame"]].items() if k in head and k not in KEPT}, seg_mask=frames[r["frame"]]["seg_mask"])
            if "checked_classes" in head:
                r["checked_classes"] = " ".join(map(str, frames[r["frame"]]["checked_classes"]))
    coco_bytes = json.dumps(coco, separators=(",", ":")).encode()
    text = io.StringIO(newline="")
    w = csv.DictWriter(text, fieldnames=head, restval="")
    w.writeheader()
    w.writerows(rows)
    writes = {"detector_coco.json": coco_bytes, "frame_metrics.csv": text.getvalue().encode(),
              **{f"seg_masks/{k}": v for k, v in masks.items()}}

    listed = [frames[f["file"]] for f in old["frames"]]
    lost = next((f for f in listed if f.get("seg_mask") and f"seg_masks/{f['seg_mask']}" not in {**old["files"], **writes}), None)
    if lost:
        raise FreezeError(f"{old.get('dataset_id') or old['name']} does not list the mask of {lost['file']}: no next version can be made of it.")
    m = {**old, "number": have[-1]["number"] + 1, "created": datetime.now().isoformat(timespec="seconds"), "previous": old["number"],
         "export": {}, "frames": listed, "files": {**old["files"], **{k: _sha(v) for k, v in writes.items()}},
         "counts": _counts(coco, {f["file"]: f["split"] for f in listed}, {c["id"]: c["name"] for c in old["classes"]}),
         "dataset_id": dataset_id,
         "corrected_from": {"project": source.name, "number": old["number"], "dataset_id": old.get("dataset_id") or "",
                            "stills": len(files), "seen": seen, "ignored": {f: b for f, b in ours.items() if b}}}
    m["hash"] = content_hash(m)
    if m["hash"] == content_hash(old):
        return {"number": old["number"], "new": False, "manifest": old}
    for stale in top.glob("v*.new"):
        shutil.rmtree(stale)
    new, final = top / f"v{m['number']}.new", top / f"v{m['number']}"
    if final.exists():
        raise FreezeError(f"{final} already exists without a manifest: move it aside first.")
    (new / "seg_masks").mkdir(parents=True)
    for rel in old["files"]:
        if rel not in writes:
            shutil.copyfile(old_dir / rel, new / rel)
    if (old_dir / "outside").is_dir():
        shutil.copytree(old_dir / "outside", new / "outside")
    for rel, data in writes.items():
        (new / rel).write_bytes(data)
    (new / "splits").mkdir()
    for s in SPLITS:
        (new / "splits" / f"{s}.txt").write_text("".join(f"{f['file']}\n" for f in listed if f["split"] == s))
    for rel, want in m["files"].items():
        if sha256_file(new / rel) != want:
            raise FreezeError(BY_HAND.format(rel, old.get('dataset_id') or old['name']))
    (new / "manifest.json").write_text(json.dumps(m, indent=1) + "\n")
    os.replace(new, final)
    return {"number": m["number"], "new": True, "manifest": m}
