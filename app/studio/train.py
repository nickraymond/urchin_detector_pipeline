"""Train new (S12 bite 2, D134): the user picks a training set and Boxes, Outlines or both; everything else is a
fixed recipe. Boxes = m2's recipe, Outlines = m3's (docs/MILESTONE_1.md), each from the newest finished model
trained on outside data that fits it, else from scratch. Both = two train jobs, one after the other (the job
queue runs them in turn)."""

from __future__ import annotations

from pathlib import Path

from app.datasets import loaders, versions
from app.train import job as train_job
from app.train import models
from app.web import train_pages

# what the user picks -> (model type key, plain name)
CHOICES = {"boxes": ("yolox-nano-relu6-conv", "Object detection"), "outlines": ("yoloxproto-nano-conv", "Instance segmentation")}
EPOCHS = 300                   # m2's and m3's runs (D134)


class _Form(dict):
    """The fixed recipe as the form `train_pages.plan` reads (it calls getlist for classes)."""

    def getlist(self, key):
        v = self.get(key, [])
        return list(v) if isinstance(v, (list, tuple)) else [v]


def sets(folder: Path) -> list[dict]:
    """Training sets, newest first: {"number", "label"} with frames and urchins counted."""
    out = []
    for m in versions.list_versions(folder)[::-1]:
        counts = m.get("counts") or {}
        frames = sum((counts.get("frames") or {}).values())
        ids = set(loaders.default_class_ids(m))
        objects = sum(sum((c.get("objects") or {}).values()) for c in counts.get("classes", []) if c.get("id") in ids)
        out.append({"number": m["number"],
                    "label": f"Version {m['number']} · {frames:,} frames · {objects:,} urchins"})
    return out


def _start(folder: Path, recipe: dict, model_type: str) -> str:
    """The newest finished model trained on outside data whose weights fit this recipe (same rule as plan's
    check), or "" for scratch."""
    a = recipe["arch"]
    families = train_job.MODEL_TYPES[model_type].get("start_families") or (a.get("family"),)
    if "pretrained" not in train_job.MODEL_TYPES[model_type].get("starts", ()):
        return ""
    found = [(mid, r) for mid, r in train_pages.start_records(folder).items() if r["outside"]]
    for mid, r in sorted(found, key=lambda x: _newest(x[0]), reverse=True):
        b = r["arch"]
        if b.get("family") in families and all(a.get(k) == b.get(k) for k in ("size", "variant")):
            return mid
    return ""


def _newest(mid: str) -> tuple:
    """Order "m12-..." after "m3-...", and this project's models after other projects' of the same number."""
    name = mid.rsplit("/", 1)[-1]
    head = name.split("-", 1)[0][1:]
    return (int(head) if head.isdigit() else -1, "/" not in mid)


def plans(folder: Path, version: int, picked: list[str], cfg_outside=lambda: None) -> list[tuple[str, dict]]:
    """[(arch key, recipe)] for each picked choice, in the order Boxes, Outlines. Raises ValueError (or the
    loaders' and starting's errors) with a message for the page before any model is made."""
    picked = [p for p in CHOICES if p in picked]
    if not picked:
        raise ValueError("Pick object detection, instance segmentation or both.")
    manifest = next((m for m in versions.list_versions(folder) if m["number"] == version), None)
    if manifest is None:
        raise ValueError(f"Training set {version} cannot be read.")
    out = []
    for p in picked:
        mtype = CHOICES[p][0]
        if mtype not in train_job.MODEL_TYPES:
            raise ValueError(f"{CHOICES[p][1]} cannot be trained here: model type {mtype} is missing.")
        form = _Form(data="project", epochs=str(EPOCHS), classes=[str(i) for i in loaders.default_class_ids(manifest)])
        _, recipe = train_pages.plan(folder, version, form, mtype, "scratch", "", cfg_outside)
        start = _start(folder, recipe, mtype)
        out.append(train_pages.plan(folder, version, form, mtype, "pretrained", start, cfg_outside) if start
                   else train_pages.plan(folder, version, form, mtype, "scratch", "", cfg_outside))
    return out


def _seconds(mdir: Path) -> float:
    return sum(float(r.get("seconds") or 0) for r in models.read_metrics(mdir))


def estimate_one(folder: Path, key: str) -> float:
    """Seconds a run of this choice takes here: the newest finished run of the same model type in this project
    (its epochs' own times, scaled to EPOCHS), else 0 (unknown). UI review 2: the button shows its cost."""
    mtype = CHOICES[key][0]
    for mid in models.list_ids(folder)[::-1]:
        mdir = models.root(folder) / mid
        try:
            t = models.read_recipe(mdir).get("train") or {}
        except models.ModelError:
            continue
        rows = models.read_metrics(mdir)
        if t.get("model_type") == mtype and rows and len(rows) >= int(t.get("epochs") or 1e9):
            return _seconds(mdir) * EPOCHS / len(rows)
    return 0.0


def estimate(folder: Path, picked: list[str]) -> float:
    """Seconds for the picked choices one after the other; 0 if any is unknown."""
    each = [estimate_one(folder, k) for k in CHOICES if k in picked]
    return sum(each) if each and all(each) else 0.0


def preview(folder: Path, version: int | None) -> dict[str, dict]:
    """UI review 2 (lineage): per choice, where a run would start ("Urchinbot" or "" for scratch) and its time."""
    out = {}
    manifest = next((m for m in versions.list_versions(folder) if m["number"] == version), None) if version else None
    for key, (mtype, _) in CHOICES.items():
        start = ""
        if manifest is not None and mtype in train_job.MODEL_TYPES:
            try:
                form = _Form(data="project", epochs=str(EPOCHS),
                             classes=[str(i) for i in loaders.default_class_ids(manifest)])
                _, recipe = train_pages.plan(folder, version, form, mtype, "scratch", "", lambda: None)
                start = _start(folder, recipe, mtype)
            except Exception:            # noqa: BLE001 - the page then says scratch; plans() gives the real error on Train
                start = ""
        src = ""
        if start:
            rec = train_pages.start_records(folder).get(start) or {}
            src = ((rec.get("outside") or [{}])[0].get("key") or start.split("/")[0]).replace("_", " ").capitalize()
        out[key] = {"start": src, "secs": estimate_one(folder, key)}
    return out
