"""The `evaluate` job (S9 bite 1, D90): one trained model × one test set → models/<id>/eval/<version>-<test hash>/.

    predictions.jsonl   one line per test frame: its boxes [class id, x, y, w, h, score] in native pixels, every
                        score down to SCORE_FLOOR (mAP50 needs them all, D91); appended frame by frame
    eval.json           written last: the model file and its sha256, version, test-set hash, the eval scale and
                        tiling used, the threshold, code version, times; its presence means "evaluated"

The test set is the model's dataset version's test split, frames fully checked for the run's classes (D66). An
eval is keyed by version and the test set's hash and never overwritten. App side only (no torch): what can be
evaluated, the params, progress. The worker is app/evaluate/worker.py."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

from app.datasets import loaders, versions
from app.jobctl import JobError, Kind
from app.train import models, tiles

PREDICTORS = {"yolox": "app.evaluate.yolox:Predictor",      # recipe train.trainer -> its predictor
              "rfdetr": "app.evaluate.rfdetr:Predictor",    # S9 bite 6b: runs in RF-DETR's tool environment
              "rfdetr-det": "app.evaluate.rfdetr:GpuPredictor",    # D259: the sizes trained from published weights
              "rfdetr-seg": "app.evaluate.rfdetr_seg:Predictor",   # D255: boxes + masks, in its own tool environment
              "yoloxproto": "app.evaluate.instance:Predictor"}   # S10: the instance segmenter, boxes + masks
THRESHOLD = 0.3          # D91: the figures' score threshold (the trainer's validation one); never tuned on test
SCORE_FLOOR = 0.01       # predictions are kept down to this score, for mAP50 over all scores (D91)
NMS_IOU = 0.45           # the trainer's (app/train/yolox.py)
SENSOR_WIDTHS = (1280, 1920, 2560, 3840)   # D96: simulated sensor widths in px (and the source's, if wider)
TEST_SET = re.compile(r"^v(\d+)-([0-9a-f]{12})(?:-w(\d+))?$")     # a test set: an eval key without -b<sha>


def eval_dir(folder: Path, model_id: str, key: str) -> Path:
    return models.root(folder) / model_id / "eval" / key


def test_frames(folder: Path, version: int, class_ids: list[int], outlines: bool = False) -> list[dict]:
    """The test split's frames fully checked for every class of the run (D66); with outlines for an instance
    segmenter (S10)."""
    full, _ = loaders.run_frames(loaders.detector_samples(folder, version, "test", class_ids, outlines=outlines)
                                 ["samples"], class_ids)
    return full


def outside_label(key: str) -> str:
    """D115: what every page says such figures are of."""
    return f"{key.capitalize()} test split, not your frames"


def outside_frames(outside_dir, key: str) -> list[dict]:
    """D115 (Lead call, lead 6; Nick, in lead 6's chat, 2026-11-29: "Yes, you can test split Urchinbot."): an outside
    source's own test split as test samples, one class (index 0, "urchin"), boxes in the image's pixels."""
    from app.datasets import outside
    try:
        rows = outside.split_rows(Path(outside_dir).expanduser(), key, "test")
    except outside.OutsideError as e:
        raise JobError(str(e)) from None
    return [{"file": r["file"], "image": r["image"], "width": r["w"], "height": r["h"],
             "boxes": [[0, *b] for b in r["boxes"]]} for r in rows]


def outside_key(key: str, frames: list[dict]) -> str:
    return f"o-{key}-test-{test_hash(frames, [0])}"


def test_groups(folder: Path, version: int) -> dict[str, str] | None:
    """file -> the frame's site-and-date group (D43) for D92's bootstrap; None when the version was split by video
    or by time in each video (fewer than 3 dives), as those groups are not dives."""
    manifest, _ = loaders.load(folder, version)
    if manifest.get("grouped_by") in ("video", "time in each video"):
        return None
    return {f["file"]: f["group"] for f in manifest["frames"] if f.get("group")}


def test_hash(frames: list[dict], class_ids: list[int]) -> str:
    body = json.dumps({"classes": sorted(class_ids), "frames": sorted([f["file"], f.get("sha256", "")] for f in frames)})
    return hashlib.sha256(body.encode()).hexdigest()[:12]


def scale_for(folder: Path, train: dict) -> dict:
    """The eval factor, overlap and whether it was capped: the recipe's (stored at the run's first start, S8
    Fixes 2), or for a model trained before that, worked out the same way from its version's training split."""
    if train.get("eval_scale"):
        return {"eval_scale": train["eval_scale"], "eval_overlap": int(train.get("eval_overlap", 0)),
                "eval_overlap_capped": bool(train.get("eval_overlap_capped", False)), "source": "recipe"}
    ids, canvas = list(train["class_ids"]), int(train["tile"])
    full, boxes_only = loaders.run_frames(
        loaders.detector_samples(folder, int(train["dataset"]["version"]), "train", ids)["samples"], ids)
    scale = tiles.eval_scale(full + boxes_only)
    f = scale["factor"]
    return {"eval_scale": scale, "eval_overlap": tiles.overlap(full + boxes_only, f, canvas) if f else 0,
            "eval_overlap_capped": bool(f and tiles.wanted_overlap(full + boxes_only, f) > tiles.overlap(
                full + boxes_only, f, canvas)),
            "source": f"worked out from version {train['dataset']['version']}'s training split (the recipe predates it)"}


def sensor_widths(frames: list[dict]) -> list[int]:
    """D96: the simulated widths that a test set can show: SENSOR_WIDTHS up to its widest frame, then
    that frame's own width when it is wider than all of them. A width above the source would be upsampling,
    which is not a smaller sensor."""
    widest = max((int(f["width"]) for f in frames), default=0)
    return [w for w in SENSOR_WIDTHS if w <= widest] + ([widest] if widest > max(SENSOR_WIDTHS) else [])


def sensor_factor(sample: dict, width: int) -> float:
    """D96: a frame resampled to `width` px across (never enlarged): the model then sees it at native pixels."""
    return min(1.0, width / float(sample["width"]))


def sensor_overlap(folder: Path, train: dict, width: int) -> tuple[int, bool]:
    """The tiles' overlap at a simulated width (D90's rule at D96's scale): the training split's largest box,
    each box at its own frame's factor for this width, plus the edge margin; at most half a canvas."""
    ids, canvas = list(train["class_ids"]), int(train["tile"])
    full, boxes_only = loaders.run_frames(
        loaders.detector_samples(folder, int(train["dataset"]["version"]), "train", ids)["samples"], ids)
    scaled = [{"boxes": [[*b[:3], b[3] * sensor_factor(s, width), b[4] * sensor_factor(s, width)]
                         for b in s["boxes"]]} for s in full + boxes_only]
    return tiles.overlap(scaled, 1.0, canvas), tiles.wanted_overlap(scaled, 1.0) > tiles.overlap(scaled, 1.0, canvas)


def set_classes(folder: Path, key: str) -> list[int] | None:
    """The class ids of test set `key`, from any model's eval keyed by it (eval.json class_ids), or None."""
    for p in sorted(models.root(folder).glob(f"*/eval/{key}*/eval.json")):
        if re.sub(r"-b[0-9a-f]{8}$", "", p.parent.name) == key:
            try:
                return [int(c) for c in json.loads(p.read_text())["class_ids"]]
            except (OSError, ValueError, KeyError):
                continue
    return None


def _on_set(folder: Path, model_id: str, key: str, ids: list[int]) -> dict:
    """S9 bite 5b (D93's "Evaluate on this test set"): the version, the set's classes and the classes scored (the
    set's that the model has) for test set `key`, which another model was evaluated on. Refused with the reason."""
    m = TEST_SET.match(key or "")
    if not m:
        raise JobError(f"{key!r} is not a test set of this app (expected v<version>-<test hash>, as on the "
                       "Compare page).")
    test_ids = set_classes(folder, key)
    if test_ids is None:
        raise JobError(f"No model has an eval on test set {key}: there is nothing to evaluate against.")
    scored = sorted(set(test_ids) & set(ids))
    if not scored:
        raise JobError(f"Model {model_id} has none of test set {key}'s classes (ids {test_ids}; the model's: "
                       f"{ids}): it cannot be scored there.")
    version = int(m.group(1))
    try:
        frames = test_frames(folder, version, test_ids)
    except loaders.DatasetError as e:
        raise JobError(str(e)) from None
    if not frames or test_hash(frames, test_ids) != m.group(2):
        raise JobError(f"Version {version}'s test split is no longer the one test set {key} scored (it was changed "
                       "by hand): it cannot be evaluated on again.")
    return {"version": version, "test_class_ids": test_ids, "scored_class_ids": scored, "frames": frames,
            "sensor_width": int(m.group(3)) if m.group(3) else None}


def params(folder: Path, model_id: str, predictor: str | None = None, sensor_width: int | None = None,
           test_set: str | None = None, outside_dir=None) -> dict:
    """What the page submits for one model. Refused (JobError) with the reason when it cannot be evaluated.
    With `sensor_width` (D96, S9 bite 7) the test frames are resampled to that width and tiled at its native
    pixels, in place of the model's eval factor; the eval's key ends in -w<width>, beside the plain one.
    With `test_set` (S9 bite 5b, D93) the model is scored on another test set (one another model was evaluated on,
    e.g. of another dataset version): that set's frames, on the set's classes that the model has, at the model's
    own eval scale; the eval is keyed by the set's key, so the Compare page lines it up with the others."""
    folder, mdir = Path(folder), models.root(folder) / model_id
    try:
        recipe = models.read_recipe(mdir)
    except models.ModelError as e:
        raise JobError(str(e)) from None
    train = recipe.get("train", {})
    if not (mdir / "checkpoints" / "best.pt").is_file():     # QE PR 111: the Train page's reason
        every = int(train.get("val_every") or 1)
        raise JobError(f"Model {model_id} has no best.pt: it is taken only from validated epochs, and this run "
                       f"stopped before its first one (after epoch {min(every, int(train.get('epochs', every)))}). "
                       "Resume it past that epoch, or train again.")
    if train.get("data") == "outside":                # D115: on its source's own test split, never a version's
        if sensor_width is not None or test_set:
            raise JobError(f"Model {model_id} is trained on outside data: it is scored on its source's own test split "
                           "only (D115), not at a sensor width or on a project's test set.")
        return _outside_params(folder, model_id, mdir, train, outside_dir, predictor)
    if recipe.get("arch", {}).get("kind") == "segmenter":          # S10 bite 2b: its own figures (D114)
        if sensor_width is not None or test_set:
            raise JobError("A segmenter is evaluated on its own test set at its own scale for now: sensor widths and "
                           "another model's test set are not built for one.")
        from app.evaluate import segment
        return segment.params(folder, model_id, recipe)
    instance = recipe.get("arch", {}).get("kind") == "instance"
    if instance and sensor_width is not None:     # S10: the smallest path to the boards first
        raise JobError("An instance segmenter is evaluated at its own scale for now: sensor widths are not built for one.")
    if not predictor and train.get("trainer") not in PREDICTORS:
        raise JobError(f"No evaluation is built for trainer {train.get('trainer')!r} yet.")
    version, ids = int(train["dataset"]["version"]), list(train["class_ids"])
    on = {}
    if test_set:
        on = _on_set(folder, model_id, test_set, ids)
        version, frames = on.pop("version"), on.pop("frames")
        set_width = on.pop("sensor_width")
        if sensor_width is not None and sensor_width != set_width:      # QE PR 173 nit: never silently replaced
            raise JobError(f"Test set {test_set} is {'at a ' + str(set_width) + ' px sensor' if set_width else 'at full frames'}: "
                           f"its width is part of the set, so a sensor width of {sensor_width} px cannot be added. "
                           "Pick the test set with that width instead.")
        if instance and set_width:
            raise JobError("An instance segmenter is evaluated at its own scale for now: sensor widths are not built for one.")
        sensor_width = set_width
        if sorted(on["test_class_ids"]) == sorted(ids):
            on = {}                            # the model's own classes: the plain eval, keyed the same
    else:
        try:
            frames = test_frames(folder, version, ids)
        except loaders.DatasetError as e:
            raise JobError(str(e)) from None
    if not frames:
        raise JobError(f"Version {version}'s test split has no frame with every class of model {model_id} fully "
                       "checked: there is nothing to score (the Datasets page shows what is skipped).")
    key = f"v{version}-{test_hash(frames, on.get('test_class_ids', ids))}"
    sensor = {}
    if sensor_width is not None:
        widths = sensor_widths(frames)
        if int(sensor_width) not in widths:
            raise JobError(f"Sensor width {sensor_width} px is not one this test set can show: its widest frame is "
                           f"{max(int(f['width']) for f in frames)} px, and widths above it would be upsampling. "
                           f"Widths it can show: {', '.join(map(str, widths)) or 'none'}.")
        key += f"-w{int(sensor_width)}"
        ov, capped = sensor_overlap(folder, train, int(sensor_width))
        sensor = {"sensor_width": int(sensor_width), "eval_overlap": ov, "eval_overlap_capped": capped,
                  "eval_scale": {"factor": None, "sensor_width": int(sensor_width),
                                 "rule": "each frame resampled to the sensor width (never enlarged), native pixels"},
                  "source": f"D96: simulated {int(sensor_width)} px sensor (a downsampled frame; optics, noise and "
                            "compression are not simulated)"}
    key = _fresh_key(folder, model_id, mdir, key)
    return {"folder": str(folder), "model_id": model_id, "version": version, "class_ids": ids, "key": key,
            "frames": len(frames), "predictor": predictor or PREDICTORS[train["trainer"]],
            "trainer": train.get("trainer"), **({"kind": "instance"} if instance else {}),
            **on, **(sensor or scale_for(folder, train))}


def _outside_params(folder: Path, model_id: str, mdir: Path, train: dict, outside_dir, predictor) -> dict:
    keys = [s["key"] for s in (train.get("dataset") or {}).get("outside") or []]
    if len(keys) != 1:
        raise JobError(f"Model {model_id} was trained on {len(keys)} outside sources ({', '.join(keys) or 'none'}): "
                       "an outside test split is scored for a model of one source only (D115).")
    if not outside_dir:
        raise JobError("outside_data_dir is not set in config.local.toml: the outside test split is read from it.")
    if not predictor and train.get("trainer") not in PREDICTORS:
        raise JobError(f"No evaluation is built for trainer {train.get('trainer')!r} yet.")
    frames = outside_frames(outside_dir, keys[0])
    if not frames:
        raise JobError(f"{keys[0]}'s test split has no image: nothing to score.")
    key = _fresh_key(folder, model_id, mdir, outside_key(keys[0], frames))
    return {"folder": str(folder), "model_id": model_id, "version": None, "class_ids": [0], "key": key,
            "frames": len(frames), "predictor": predictor or PREDICTORS[train["trainer"]], "trainer": train.get("trainer"),
            "outside": {"key": keys[0], "split": "test", "label": outside_label(keys[0]),
                        "dir": str(Path(outside_dir).expanduser())}, **scale_for(folder, train)}


def _fresh_key(folder: Path, model_id: str, mdir: Path, key: str) -> str:
    """The eval's key, with -b<sha> when an eval of other weights holds it; refused when today's weights have one."""
    done = eval_dir(folder, model_id, key) / "eval.json"
    if done.is_file():
        # S9 bite 4: an eval of other weights (a run resumed after it was evaluated) is stale; the new weights get
        # their own eval beside it, keyed by best.pt's sha256 (first 8 hex). The old one is never overwritten.
        sha = versions.sha256_file(mdir / "checkpoints" / "best.pt")
        if json.loads(done.read_text()).get("weights_sha256") != sha:
            key += f"-b{sha[:8]}"
            done = eval_dir(folder, model_id, key) / "eval.json"
    if done.is_file():
        raise JobError(f"Model {model_id} is already evaluated on this test set ({key}) with today's best.pt; "
                       "evals are never overwritten.")
    return key


def _lines(folder: Path) -> list[tuple[str, dict]]:
    """predictions.jsonl's whole, readable lines (text, parsed): a line cut by a crash is not one."""
    p = Path(folder) / "predictions.jsonl"
    if not p.is_file():
        return []
    out = []
    for text in p.read_text(encoding="utf-8").splitlines(keepends=True):
        try:
            line = json.loads(text)
            if text.endswith("\n") and isinstance(line, dict) and "file" in line:
                out.append((text, line))
        except ValueError:
            continue            # a line cut by a crash: that frame is scored again
    return out


def done_files(folder: Path) -> list[str]:
    return [line["file"] for _, line in _lines(folder)]


def trim(folder: Path) -> int:
    """QE PR 121: on every start, cut predictions.jsonl back to its whole lines, one per frame (the first), so a
    new line never lands on a cut one. Returns how many lines were dropped."""
    p = Path(folder) / "predictions.jsonl"
    if not p.is_file():
        return 0
    kept, seen = [], set()
    for text, line in _lines(folder):
        if line["file"] not in seen:
            seen.add(line["file"])
            kept.append(text)
    dropped = len(p.read_text(encoding="utf-8").splitlines()) - len(kept)
    if dropped:
        tmp = p.with_name(".predictions.jsonl.tmp")
        tmp.write_text("".join(kept), encoding="utf-8")
        os.replace(tmp, p)
    return dropped


def read_predictions(folder: Path, files: list[str]) -> dict[str, list]:
    """file -> boxes, refused unless every test frame is in the file exactly once (QE PR 121)."""
    lines = [line for _, line in _lines(folder)]
    got = [line["file"] for line in lines]
    missing, extra = set(files) - set(got), set(got) - set(files)
    twice = {f for f in got if got.count(f) > 1}
    if missing or extra or twice:
        raise RuntimeError(f"predictions.jsonl does not hold every test frame once ({len(missing)} missing, "
                           f"{len(twice)} twice, {len(extra)} not in the test set, e.g. "
                           f"{sorted(missing | twice | extra)[:3]}): no eval.json written. Start the evaluation again.")
    return {line["file"]: line["boxes"] for line in lines}


def progress(p: dict) -> tuple[int, int]:
    return len(set(done_files(eval_dir(p["folder"], p["model_id"], p["key"])))), int(p["frames"])


def prepare(p: dict) -> dict:
    """The job file; a model whose trainer lives in a tool environment (S9 bite 6b: RF-DETR) is evaluated on that
    environment's python, as it was trained (app/train/job.py TOOL_ENVS)."""
    from app.train import job as train_job
    python = None if p.get("predictor") != PREDICTORS.get(p.get("trainer")) else \
        train_job.tool_python(p.get("trainer"), p.get("tools_dir"))
    return {**p, **({"python": python} if python else {})}


def evaluate_kind() -> Kind:
    return Kind("evaluate", module="app.evaluate.worker", prepare=prepare, progress=progress, item="frame")
