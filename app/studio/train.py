"""Train new (S12 bite 2, D134): the user picks a training set and Boxes, Outlines or both; everything else is a
fixed recipe. Boxes = m2's recipe, Outlines = m3's (docs/MILESTONE_1.md), each from the newest finished model
trained on outside data that fits it, else from scratch. Both = two train jobs, one after the other (the job
queue runs them in turn)."""

from __future__ import annotations

from pathlib import Path

from app.datasets import loaders, versions
from app.train import job as train_job
from app.train import clean, models, starting
from app.web import train_pages

# what the user picks -> (model type key, plain name)
CHOICES = {"boxes": ("yolox-nano-relu6-conv", "Object detection"), "outlines": ("yoloxproto-nano-conv", "Instance segmentation")}
# D211, D219 (Nick, 2026-12-29: "my urchin training should have all three sizes as options", "support the three different
# segmenter sizes as standard"): one Size line for both kinds, (form value, name on the page, {choice: model type}). Nano
# is the one verified on both cameras, so it is ticked by default
SIZES = [("nano", "Nano", {k: t for k, (t, _) in CHOICES.items()}),
         ("tiny", "Tiny", {"boxes": "yolox-tiny-conv", "outlines": "yoloxproto-tiny-conv"}),
         ("s", "Small", {"boxes": "yolox-s-conv", "outlines": "yoloxproto-s-conv"}),
         ("l", "Large", {"outlines": "rfdetr-seg-large"})]         # D257: RF-DETR, masks only, for a computer only
MASKS_ONLY = "Large finds masks only: tick Instance segmentation, or another size."
EPOCHS = 300                   # m2's and m3's runs (D134)

# Nick, 2026-12-08 6:02 PM: Train new's Advanced fold (closed by default) trains several models on the same set to
# compare them. Only model types the trainer has; the two verified on the cameras (m2, m3: docs/MILESTONE_1.md) are
# ticked. (model type, kind on the page, what is known on hardware)
COMPARE = [
    ("yolox-nano-relu6-conv", "detector", "verified on the N6 and AE3 (m2)"),
    ("yolox-nano-conv", "detector", "not verified: lost about 40 % of its mAP50 in 8-bit (m1: 0.558 to 0.332)"),
    ("yolox-tiny-conv", "detector", "not verified on hardware"),
    ("yolox-s-conv", "detector", "N6 only: 50.6 ms per tile, too big for the AE3"),
    ("yoloxproto-nano-conv", "instance", "verified on the N6 and AE3 (m3)"),
    ("yoloxproto-tiny-conv", "instance", "not verified on hardware; too big for the AE3"),
    ("yoloxproto-s-conv", "instance", "not verified on hardware; too big for the AE3"),
    ("rfdetr-seg-large", "instance", "computer only"),
]
VERIFIED = [CHOICES["boxes"][0], CHOICES["outlines"][0]]


class _Form(dict):
    """The fixed recipe as the form `train_pages.plan` reads (it calls getlist for classes)."""

    def getlist(self, key):
        v = self.get(key, [])
        return list(v) if isinstance(v, (list, tuple)) else [v]


def trainable(folder: Path, manifest: dict) -> list[dict]:
    """The set's object classes that give training at least one object, each with that count: a box counts only on
    a train frame where its class is fully checked (the same rule the trainer uses, D66)."""
    objs = loaders.object_classes(manifest)
    try:
        samples = loaders.detector_samples(folder, manifest["number"], "train", [c["id"] for c in objs],
                                           outlines=True)["samples"]
    except (loaders.DatasetError, OSError, KeyError, ValueError):
        return []
    n: dict[int, int] = {}
    o: dict[int, int] = {}            # QE: instance segmentation learns from outlines, so those are counted too
    for smp in samples:
        for b, poly in zip(smp["boxes"], smp.get("polygons") or [[]] * len(smp["boxes"])):
            n[b[0]] = n.get(b[0], 0) + 1
            if poly:
                o[b[0]] = o.get(b[0], 0) + 1
    return [{"id": c["id"], "name": c["name"], "objects": n[c["id"]], "outlines": o.get(c["id"], 0)}
            for c in objs if n.get(c["id"])]


def urchinbot(folder: Path) -> dict | None:
    """Nick, 2026-12-08: Urchinbot is picked like a training set, next to the project's own. The newest dataset
    version that holds outside data, in this project or else in another project of the data folder (where the
    Urchinbot pre-training lives, lead 8): {"value", "folder", "number", "label", "classes", "default"}."""
    folder = Path(folder)
    others = sorted(p for p in folder.parent.iterdir() if p.is_dir() and p != folder and (p / "project.json").is_file())
    for f in [folder, *others]:
        for m in versions.list_versions(f)[::-1]:
            out = m.get("outside") or []
            if not out:
                continue
            name = " + ".join(o.get("name", o["key"]).split(" (")[0] for o in out)
            images = sum(((o.get("counts") or {}).get("train") or {}).get("images", 0) for o in out)
            boxes = sum(((o.get("counts") or {}).get("train") or {}).get("boxes", 0) for o in out)
            return {"value": f"outside:{f.name}:{m['number']}", "folder": f, "number": m["number"],
                    "label": f"{name} · {images:,} images", "outside": True,
                    "classes": [{"id": 0, "name": "urchin", "objects": boxes, "outlines": 0}], "default": [0]}
    return None


def default_classes(manifest: dict, classes: list[dict]) -> list[int]:
    """The classes Train new ticks first: every class with labels to learn from (D145 ee; Nick, 2026-12-08 4:52 PM:
    Accept checks every class, so every class is trained by default)."""
    return [c["id"] for c in classes]


def sets(folder: Path) -> list[dict]:
    """Training sets: the project's own versions, newest first, then Urchinbot (see urchinbot). Each is {"value",
    "number", "label", "classes", "default"}. Nick, 2026-12-08: the label is the set's ID ("Dataset 001", or its
    name) and its frames; "classes" are the object classes with valid labels in the set (see trainable), the only
    ones step 3 offers; "default" the ones ticked first."""
    from app.studio import ids as studio_ids
    out = []
    for m in versions.list_versions(folder)[::-1]:
        frames = sum(((m.get("counts") or {}).get("frames") or {}).values())
        classes = trainable(folder, m)
        name = studio_ids.dataset_name(folder, m["number"]) or studio_ids.dataset_code(m["number"])
        out.append({"value": str(m["number"]), "number": m["number"], "label": f"{name} · {frames:,} frames",
                    "classes": classes, "outside": False,
                    "default": default_classes(m, classes)})
    u = urchinbot(folder)
    return out + ([u] if u else [])


def _fits(a: dict, b: dict, families) -> bool:
    return b.get("family") in families and all(a.get(k) == b.get(k) for k in ("size", "variant"))


def _start(folder: Path, recipe: dict, model_type: str, scores: dict | None = None, records: dict | None = None) -> str:
    """Nick, 2026-12-08: the start is automatic, the best valid weights of the type: this project's best scored
    model of the same type whose weights fit (`scores`: model id -> headline score, trained and not archived
    models only), else the newest finished model trained on outside data that fits (Urchinbot), else the size's
    published COCO weights if their file is in the data folder (D211; a key of starting.PUBLISHED), else "" for
    scratch. A model that has seen a dive or picture the set holds in Test or Validate is passed over (D229: its
    scores would read too well). Train (all settings) still lets a person pick another."""
    a = recipe["arch"]
    families = train_job.MODEL_TYPES[model_type].get("start_families") or (a.get("family"),)
    if "pretrained" not in train_job.MODEL_TYPES[model_type].get("starts", ()):
        return ""
    records = train_pages.start_records(folder) if records is None else records
    version = recipe["train"]["dataset"]["version"]
    own = [(sc, mid) for mid, sc in (scores or {}).items()
           if sc is not None and mid in records and (records[mid]["arch"] or {}).get("family") == a.get("family")
           and _fits(a, records[mid]["arch"], families)]
    for _, mid in sorted(own, reverse=True):
        if clean.clean(folder, version, mid):
            return mid
    found = [(mid, r) for mid, r in records.items() if r["outside"]]
    for mid, r in sorted(found, key=lambda x: _newest(x[0]), reverse=True):
        if _fits(a, r["arch"], families) and clean.clean(folder, version, mid):
            return mid
    if "published" in train_job.MODEL_TYPES[model_type].get("starts", ()):
        needs = train_job.MODEL_TYPES[model_type].get("needs_weights")       # D255: without the file the plan says what to do
        for name, pub in starting.PUBLISHED.items():     # the plan checks the file's sha256 before any run is made
            if pub["family"] in families and pub["size"] == a.get("size") and (
                    needs or (Path(folder).parents[1] / "weights" / "published" / pub["file"]).is_file()):
                return name
    return ""


def _planned(folder: Path, version: int, ids: list[int], mtype: str, start: str, cfg_outside,
             own: dict | None = None) -> tuple[str, dict]:
    form = _Form(data="project", **{"epochs": str(epochs_of(mtype)), **(own or {})}, classes=[str(i) for i in ids], start_published=start)
    kind = "scratch" if not start else "published" if start in starting.PUBLISHED else "pretrained"
    return train_pages.plan(folder, version, form, mtype, kind, start, cfg_outside)


def epochs_of(mtype: str) -> int:
    """The epochs Train new gives a type: EPOCHS, or the type's own (D255: RF-DETR-Seg Large)."""
    t = train_job.MODEL_TYPES.get(mtype) or {}
    return t["defaults"]["epochs"] if t.get("own_epochs") else EPOCHS


def _newest(mid: str) -> tuple:
    """Order "m12-..." after "m3-...", and this project's models after other projects' of the same number."""
    name = mid.rsplit("/", 1)[-1]
    head = name.split("-", 1)[0][1:]
    return (int(head) if head.isdigit() else -1, "/" not in mid)


def size_types(choice: str, sizes: list[str] | None) -> list[str]:
    """The choice's model types of the sizes ticked (D211, D219); None (a form without sizes) = Nano."""
    if sizes is None:
        return [CHOICES[choice][0]]
    bad = [s for s in sizes if s not in [k for k, _, _ in SIZES]]
    if bad:
        raise ValueError(f"Not a size this page trains: {', '.join(bad)}.")
    if not sizes:
        raise ValueError("Pick at least one size.")
    return [t[choice] for k, _, t in SIZES if k in sizes and choice in t]


def size_list(folder: Path) -> list[dict]:
    """The sizes, each with its time here per choice (0 = not known yet): Nano ticked."""
    return [{"key": k, "name": name, "ticked": k == SIZES[0][0], "note": "computer only" if k == "l" else "",
             "for": list(t), "secs": {c: estimate_one(folder, x) for c, x in t.items()}}
            for k, name, t in SIZES if any(x in train_job.MODEL_TYPES for x in t.values())]


def compare_list(folder: Path) -> list[dict]:
    """The Advanced fold's rows: each model type of COMPARE the trainer has, its name, kind, hardware note, whether
    it is ticked by default (verified) and its time here (0 = not known yet)."""
    return [{"type": t, "name": train_job.MODEL_TYPES[t]["name"], "kind": k, "note": note, "verified": t in VERIFIED,
             "secs": estimate_one(folder, t)} for t, k, note in COMPARE if t in train_job.MODEL_TYPES]


def plans(folder: Path, version: int, picked: list[str], cfg_outside=lambda: None,
          class_ids=None, scores: dict | None = None, model_types: list[str] | None = None,
          sizes: list[str] | None = None) -> list[tuple[str, dict]]:
    """[(arch key, recipe)] for each picked choice, in the order Boxes, Outlines; or, from the Advanced fold, for
    each model type of `model_types` in COMPARE's order. Raises ValueError (or the loaders' and starting's errors)
    with a message for the page before any model is made."""
    if model_types is not None:
        known = [t for t, _, _ in COMPARE]
        bad = [t for t in model_types if t not in known]
        if bad:
            raise ValueError(f"Not a model this page trains: {', '.join(bad)}.")
        types = [t for t in known if t in model_types]
        if not types:
            raise ValueError("Tick at least one model under Advanced.")
    else:
        picked = [p for p in CHOICES if p in picked]
        if not picked:
            raise ValueError("Pick object detection, instance segmentation or both.")
        types = [t for p in picked for t in size_types(p, sizes)]
        if not types:
            raise ValueError(MASKS_ONLY)
    manifest = next((m for m in versions.list_versions(folder) if m["number"] == version), None)
    if manifest is None:
        raise ValueError(f"Training set {version} cannot be read.")
    if class_ids is not None:                 # Nick, 2026-12-08: step 3 picks the classes
        if not class_ids:
            raise ValueError("Pick at least one class to train on.")
        ids = loaders.check_classes(manifest, class_ids)
    else:
        ids = loaders.default_class_ids(manifest)
    out = []
    for mtype in types:
        if mtype not in train_job.MODEL_TYPES:
            raise ValueError(f"{mtype} cannot be trained here: that model type is missing.")
        _, recipe = _planned(folder, version, ids, mtype, "", cfg_outside)
        out.append(_planned(folder, version, ids, mtype, _start(folder, recipe, mtype, scores), cfg_outside))
    return out


def plan_set(folder: Path, value: str, picked: list[str], cfg_outside=lambda: None, class_ids=None,
             scores: dict | None = None, model_types: list[str] | None = None,
             sizes: list[str] | None = None) -> tuple[Path, list[tuple[str, dict]]]:
    """(project folder the models go in, plans) for a set picked on Train new: a version number of this project,
    or Urchinbot ("outside:<project>:<version>"). An Urchinbot run is pre-training: one class, urchin, the model
    type's own epochs (as m4), from scratch, in the project that holds the version; only object detection learns
    from it (the segmenter has no outlines there; it starts from that detector instead)."""
    value = str(value or "")
    if not value.startswith("outside:"):
        try:
            version = int(value)
        except ValueError:
            raise ValueError("Pick a training set.") from None
        return Path(folder), plans(folder, version, picked, cfg_outside, class_ids, scores, model_types, sizes)
    if model_types is not None:
        raise ValueError("Advanced compares models on a training set of this project, not on Urchinbot.")
    u = urchinbot(folder)
    if u is None or u["value"] != value:
        raise ValueError("Urchinbot is not in any training set of this data folder any more.")
    picked = [p for p in CHOICES if p in picked]
    if not picked:
        raise ValueError("Pick object detection, instance segmentation or both.")
    if "outlines" in picked:
        raise ValueError("Instance segmentation cannot learn from Urchinbot: it has boxes only. Train object "
                         "detection on it; instance segmentation then starts from that model.")
    types = size_types("boxes", sizes)
    if not types:
        raise ValueError(MASKS_ONLY)
    for mtype in types:
        if mtype not in train_job.MODEL_TYPES:
            raise ValueError(f"{CHOICES['boxes'][1]} cannot be trained here: model type {mtype} is missing.")
    form = _Form(data="outside", classes=[])
    return u["folder"], [train_pages.plan(u["folder"], u["number"], form, mtype, "scratch", "", cfg_outside) for mtype in types]


def _own(train: dict) -> dict:
    """The settings of a recipe as the form fields `train_job.build_recipe` reads."""
    keys = {"input": "tile", "epochs": "epochs", "augment": "augment", "seed": "seed", "val_every": "val_every",
            "mosaic": "mosaic"}
    return {k: str(train[r]) for k, r in keys.items() if train.get(r) is not None}


def again(folder: Path, rec: dict, cfg_outside=lambda: None, scores: dict | None = None) -> list[tuple[str, dict]]:
    """Restart: the plan of a stopped run's recipe, made today: its own model type, set and classes. A type Train new
    does not offer (RF-DETR) and an Urchinbot run keep the stopped run's own settings (`_own`), an Urchinbot run its
    own start too; Train new's types get its fixed recipe. Raises ValueError (or the loaders' and starting's errors) with a message."""
    t = rec["train"]
    mtype, version = t.get("model_type"), int(t["dataset"]["version"])
    if mtype not in train_job.MODEL_TYPES:
        raise ValueError(f"{mtype or 'This model type'} cannot be trained here any more.")
    if t.get("data") == "outside":
        began = t.get("start") or {}
        form = _Form(data="outside", classes=[], start_published=began.get("name", ""), **_own(t))
        start = began.get("model") or began.get("name") or ""
        if began.get("project"):                     # the record splits "<project>/<model id>" (starting.record)
            start = f"{began['project']}/{start}"
        return [train_pages.plan(folder, version, form, mtype, began.get("kind") or "scratch", start, cfg_outside)]
    if mtype in [x for x, _, _ in COMPARE]:
        return plans(folder, version, [], cfg_outside, t.get("class_ids"), scores, [mtype])
    manifest = next((m for m in versions.list_versions(folder) if m["number"] == version), None)
    if manifest is None:
        raise ValueError(f"Training set {version} cannot be read.")
    ids = loaders.check_classes(manifest, t.get("class_ids") or [])
    _, recipe = _planned(folder, version, ids, mtype, "", cfg_outside, _own(t))
    return [_planned(folder, version, ids, mtype, _start(folder, recipe, mtype, scores), cfg_outside, _own(t))]


def starts(folder: Path, sets_: list[dict], scores: dict | None = None) -> dict[str, dict[str, str]]:
    """For the grey line under Train: per set value, per choice and "<choice>:<size>", what the run starts from: a model's ID ("d-001"),
    "Urchinbot", "COCO", or "scratch". D235: each dataset is checked once for all types
    (whether it can train boxes or outlines does not depend on the size), as this is worked out at every page load."""
    from app.studio import ids as studio_ids
    records = train_pages.start_records(folder)
    manifests = {m["number"]: m for m in versions.list_versions(folder)}
    keys = [*((k, t) for k, (t, _) in CHOICES.items()), *((f"{c}:{k}", x) for k, _, t in SIZES for c, x in t.items())]

    def label(mid: str) -> str:
        if mid in starting.PUBLISHED:
            return "COCO"
        if mid and "/" not in mid:
            return studio_ids.code(folder, mid)
        if mid:
            rec = records.get(mid) or {}
            return ((rec.get("outside") or [{}])[0].get("key") or mid.split("/")[0]).replace("_", " ").capitalize()
        return "scratch"

    out = {}
    for st in sets_:
        said: dict[str, str] = {}           # model type -> label
        types = [t for t in dict.fromkeys(t for _, t in keys) if t in train_job.MODEL_TYPES] if not st["outside"] else []
        try:
            if types:                       # reads the labels, once: a set that can't train has no start
                manifest = manifests[st["number"]]
                ids = loaders.default_class_ids(manifest)
                form = _Form(data="project", epochs=str(EPOCHS), classes=[str(i) for i in ids])
                train_pages.plan(folder, st["number"], form, types[0], "scratch", "", lambda: None)
        except Exception:                   # noqa: BLE001 - the line then says scratch; Train gives the real error
            types = []
        for mtype in types:
            try:
                _, recipe = train_job.build_recipe(mtype, dict(form), manifest, ids, {"kind": "scratch"})
                said[mtype] = label(_start(folder, recipe, mtype, scores, records))
            except Exception:               # noqa: BLE001 - as above
                continue
        out[st["value"]] = {key: said.get(t, "scratch") for key, t in keys}
    return out


def _seconds(mdir: Path) -> float:
    return sum(float(r.get("seconds") or 0) for r in models.read_metrics(mdir))


def estimate_one(folder: Path, key: str) -> float:
    """Seconds a run of this choice (or model type) takes here: the newest finished run of the same model type in
    this project (its epochs' own times, scaled to EPOCHS), else 0 (unknown). UI review 2: the button shows its cost."""
    mtype = CHOICES[key][0] if key in CHOICES else key
    for mid in models.list_ids(folder)[::-1]:
        mdir = models.root(folder) / mid
        try:
            t = models.read_recipe(mdir).get("train") or {}
        except models.ModelError:
            continue
        rows = models.read_metrics(mdir)
        if t.get("model_type") == mtype and rows and len(rows) >= int(t.get("epochs") or 1e9):
            return _seconds(mdir) * epochs_of(mtype) / len(rows)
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
