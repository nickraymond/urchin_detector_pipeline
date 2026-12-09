"""Test cards (D84): a bench run's question and rules, written before the run and saved with it.

    <data_dir>/bench/cards/<n>.json          the card; never changed once saved (a change is a new card)
    <data_dir>/bench/cards/<n>.review.json   who reviewed it, against the card file's sha256

The lead writes a card, QE reviews it, and only a reviewed card can be run (bite 2b refuses the rest).
Model files must lie under the data folder; their sha256 is taken when the card is saved, so a file that
changes afterwards is caught before the run.
"""

from __future__ import annotations

import hashlib
import json
import re
import os
from datetime import datetime, timezone
from pathlib import Path

from app import sidecars
from app.bench import units
from app.bench.agent.bench_agent import SUFFIX_RUNTIME

MIN_WINDOWS, DEFAULT_WINDOWS, DEFAULT_N = 3, 3, 300           # D83: never a cell from one window
THREADS, DEFAULT_THREADS = range(1, 5), 1                    # the Pi's four cores; D88: the first card runs 1
DEFAULT_METRIC = "ms per inference (median and spread over the windows); free memory before load, after load, after"
DEFAULT_STOP_RULES = [                                          # D84, D87
    "a board that does not answer in 60 s stops the run",
    "a load whose read-back differs stops the run; that board is put back from the backup before anything else",
    "on the AE3: one operation per call, no retries",
    "RESTORE.md matches the rig log",
]
FRAMES_N6 = ("one pseudo-random image at each model's input size, made on the N6 from seed 0; the run stops unless "
             "the board's sha256 of it equals the laptop's (D83a)")
RESTORE_RULE = DEFAULT_STOP_RULES[-1]
ROM_NAME = __import__("re").compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}\.tflite$")                         # D87: required on every card for a real unit
TEXT_MAX = 2000


class CardError(ValueError):
    """A card that cannot be saved or reviewed; the message lists every problem."""


def folder(data_dir) -> Path:
    return Path(data_dir) / "bench" / "cards"


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


IMAGE_SOURCES = ("urchinbot",)     # D116: the public outside source
# D123 (Lead call, lead 8; Nick approved sending his frames to the bench boards): a project's own dataset version, as
# "<project> v<n>", its test split only; the frames go to the bench units only (SPEC constraint 1's bench exception)
PROJECT_SOURCE = re.compile(r"^([A-Za-z0-9_.-]+) v(\d+)$")
DEFAULT_IMAGES_N, IMAGES_MAX = 20, 200
# D116: Nick, in lead 6's chat (2026-11-29, 8:50 PM): "Yes, you can test split Urchinbot." The test split is the
# default; it is Urchinbot's own test split, never Nick's frames
IMAGE_SPLITS, DEFAULT_IMAGE_SPLIT = ("test", "valid", "train"), "test"


def _images(data_dir, outside_dir, form: dict, models: list[dict], problems: list) -> dict | None:
    """D116: the card's images from an outside source's split (its own labels; a dataset version never holds the
    test split), the first `images_n` in the labels' order, each frozen by path, size and sha256; and each model's
    preparation as the evaluate job does it (D90): its canvas, eval factor and overlap, from its recipe."""
    from app.datasets import outside
    source = str(form.get("images_source", "") or "urchinbot").strip()
    split = str(form.get("images_split", "") or DEFAULT_IMAGE_SPLIT).strip()
    n = _int(form.get("images_n"), DEFAULT_IMAGES_N)
    if PROJECT_SOURCE.match(source):
        return _project_images(data_dir, source, split, n, models, problems)
    if source not in IMAGE_SOURCES:
        problems.append(f"images come from {', '.join(IMAGE_SOURCES)} or a project version as \"<project> v<n>\" "
                        f"(D116, D123), not {source!r}")
    if split not in IMAGE_SPLITS:
        problems.append(f"the split is {', '.join(IMAGE_SPLITS)}, not {split!r}")
    if n is None or not 1 <= n <= IMAGES_MAX:
        problems.append(f"the number of images is a whole number from 1 to {IMAGES_MAX}")
    if not outside_dir:
        problems.append("outside_data_dir is not set in config.local.toml: images need it")
    if not models:
        problems.append("an images card sends them through model files: list at least one")
    if problems:
        return None
    root = Path(outside_dir).expanduser().resolve()
    try:
        rows = outside.split_rows(root, source, split)[:n]
    except outside.OutsideError as e:
        problems.append(str(e))
        return None
    if not rows:
        problems.append(f"{source}'s {split} split has no image")
    images = []
    for r in rows:
        p = Path(r["image"]).resolve()
        if not p.is_relative_to(root) or not p.is_file():      # SPEC constraint 1: only the outside folder's images
            problems.append(f"{r['image']} is not a file inside outside_data_dir ({root}): not sent")
            continue
        images.append({"file": r["file"], "path": str(p), "bytes": p.stat().st_size, "sha256": sha256_file(p),
                       "width": r["w"], "height": r["h"], "boxes": r["boxes"]})
    prep = _prep(models, problems)
    return {"source": source, "split": split, "n": len(images), "images": images, "prep": prep}


def _project_images(data_dir, source: str, split: str, n, models: list[dict], problems: list) -> dict | None:
    """D123: the first `images_n` test frames of a project's dataset version (fully checked for the first model's
    classes, D66; with outlines for an instance segmenter), each frozen by path, size and sha256, with its labels; only
    files inside that project's datasets/images are sent."""
    from app.evaluate import run as eruns
    name, version = PROJECT_SOURCE.match(source).groups()
    if split != "test":
        problems.append("a project's images come from its test split only (D123)")
    if n is None or not 1 <= n <= IMAGES_MAX:
        problems.append(f"the number of images is a whole number from 1 to {IMAGES_MAX}")
    if not models:
        problems.append("an images card sends them through model files: list at least one")
    folder = Path(data_dir) / "projects" / name
    if not (folder / "project.json").is_file():
        problems.append(f"no project {name!r} in the data folder")
    prep = _prep(models, problems)
    if problems:
        return None
    recipe = json.loads(Path(next(iter(prep.values()))["recipe"]).read_text())
    ids = [int(i) for i in recipe["train"].get("class_ids") or []]
    if not ids:                  # Lead call, lead 8 (cards 53, 54): a recipe without class ids, by its class names
        ids = _ids_by_name(folder, int(version), recipe["arch"].get("classes") or [], next(iter(prep)), problems)
    if not ids:
        if not problems:
            problems.append(f"{next(iter(prep))}: its recipe names no classes of {name!r} (trained on outside data?)")
        return None
    try:
        frames = eruns.test_frames(folder, int(version), ids, outlines=True)[:n]
    except Exception as e:                       # a missing or changed version: said, not a stack trace
        problems.append(f"{source}: {e}")
        return None
    root = (folder / "datasets" / "images").resolve()
    images = []
    for f in frames:
        p = Path(f["image"]).resolve()
        if not p.is_relative_to(root) or not p.is_file():          # SPEC constraint 1: only the version's own frames
            problems.append(f"{f['image']} is not a file inside {root}: not sent")
            continue
        images.append({"file": f["file"], "path": str(p), "bytes": p.stat().st_size, "sha256": sha256_file(p),
                       "width": f["width"], "height": f["height"], "labels": f["boxes"],
                       "polygons": f.get("polygons"), "ignore": f.get("ignore", [])})
    if not images:
        problems.append(f"{source}'s test split has no frame fully checked for {ids}")
    return {"source": source, "project": name, "version": int(version), "class_ids": ids, "split": "test",
            "n": len(images), "images": images, "prep": prep}


def _ids_by_name(folder: Path, version: int, names: list[str], model: str, problems: list) -> list[int]:
    """The model's class names as the version's class ids (its frozen manifest: ids never change, D6); every name must
    be there, or nothing is sent."""
    from app.datasets import loaders
    try:
        manifest, _ = loaders.load(folder, version)
    except loaders.DatasetError as e:
        problems.append(str(e))
        return []
    by_name = {c["name"]: int(c["id"]) for c in manifest["classes"]}
    missing = [n for n in names if n not in by_name]
    if missing:
        problems.append(f"{model}: its classes {', '.join(missing)} are not classes of {folder.name} v{version} "
                        f"({', '.join(sorted(by_name))}): its images cannot be labelled")
        return []
    return [by_name[n] for n in names]


def image_sample(im: dict) -> dict:
    """One frozen card image as the evaluate job's sample, the same for the run (worker) and the score, so the board and
    the laptop get the same tiles: an outside image's boxes as class 0; a project frame's own labels, outlines and
    not-fully-checked regions (D123), which the cut greys out."""
    base = {"file": im["file"], "image": im["path"], "width": im["width"], "height": im["height"]}
    if "labels" in im:
        return {**base, "boxes": im["labels"], "polygons": im.get("polygons") or [], "ignore": im.get("ignore") or []}
    return {**base, "boxes": [[0, *b] for b in im["boxes"]]}


def _prep(models: list[dict], problems: list) -> dict:
    prep = {}
    for m in models:
        recipe = next((d / "recipe.json" for d in Path(m["path"]).parents if (d / "recipe.json").is_file()), None)
        t = json.loads(recipe.read_text()).get("train", {}) if recipe else {}
        if not t.get("eval_scale") or not t.get("tile"):
            problems.append(f"{m['name']}: not a model trained in this app (no recipe with an eval scale above its "
                            "file), so its images cannot be prepared as the evaluate job does (D90)")
            continue
        prep[m["name"]] = {"canvas": int(t["tile"]), "factor": t["eval_scale"]["factor"],
                           "overlap": int(t.get("eval_overlap", 0)), "recipe": str(recipe)}
    return prep


def build(data_dir, bench: units.Bench, form: dict, outside_dir=None) -> dict:
    """A card from the page's form, checked; raises CardError with every problem at once."""
    problems = []
    text = {k: " ".join(str(form.get(k, "")).split()) for k in ("question", "pass_bar", "written_by", "metric")}
    for k, label in (("question", "the question"), ("pass_bar", "the pass bar"), ("written_by", "who wrote it")):
        if not text[k]:
            problems.append(f"{label} is empty")
    if any(len(v) > TEXT_MAX for v in text.values()):
        problems.append(f"a text field is longer than {TEXT_MAX} characters")
    unit_name, board, unit = str(form.get("unit", "")).strip(), str(form.get("board", "")).strip(), None
    try:
        unit = bench.unit(unit_name)
        if board not in unit.kinds:
            problems.append(f"unit {unit_name} has no {board or '(none)'} board (it has {', '.join(unit.kinds)})")
    except units.Refused as e:
        problems.append(str(e))
    windows, n = _int(form.get("windows"), DEFAULT_WINDOWS), _int(form.get("n"), DEFAULT_N)
    if windows is None or windows < MIN_WINDOWS:
        problems.append(f"windows must be a whole number of at least {MIN_WINDOWS} (D83: no cell from one window)")
    if n is None or n < 1:
        problems.append("N (inferences per window) must be a whole number of at least 1")
    threads = _int(form.get("threads"), DEFAULT_THREADS)
    if board == "pi" and threads not in THREADS:
        problems.append(f"threads must be a whole number from {THREADS[0]} to {THREADS[-1]} (the Pi Zero 2W has four cores)")
    cost = _int(form.get("cost_minutes"), None)
    if cost is None or cost < 1:
        problems.append("the cost (minutes on the rig) must be a whole number of at least 1")
    # Lead call (lead 2, PR 123): an N6 card may be restore-only: it writes the backup's ROMFS0, reads it back, boots
    # and lists /rom, and times nothing (the rehearsal before card 4)
    restore_only = str(form.get("restore_only", "")).strip().lower() in ("on", "1", "true", "yes")
    if restore_only and board not in ("n6", "ae3"):
        problems.append("only an N6 or AE3 card can be restore-only (it puts a ROMFS0 image back)")
    if restore_only and str(form.get("models", "")).strip():
        problems.append("a restore-only card lists no model files")
    # QE PR 148 (SPEC hard constraint 9: "restores the rig to the backup"): a restore-only card names its target, the
    # stock v5.0.1 image (D82g, the default) or the rig backup's ROMFS0 (the October state)
    restore_to = str(form.get("restore_to", "") or "stock").strip()
    if restore_only and board == "ae3" and str(form.get("restore_to", "")).strip() not in ("", "backup"):
        problems.append("an AE3 restore-only card puts the rig backup's ROMFS0 back (there is no stock AE3 image here)")
    if board == "ae3":
        restore_to = "backup"                           # the AE3 has one way back: the rig backup's ROMFS0
    # S7, card 37 (Lead call, lead 6): a unit with its own N6 base ([bench.units.<unit>.n6_base]) builds on it and
    # ends on exactly it; the stock v5.0.1 image (D82g) is never written to it
    n6_base = unit.n6_base if unit and board == "n6" else None
    if n6_base and str(form.get("restore_to", "")).strip() == "stock":
        problems.append(f"{unit_name}'s N6 ends on its own base ({n6_base.firmware}), not the stock v5.0.1 image")
    if n6_base:
        restore_to = "backup"
    if restore_to not in ("stock", "backup"):
        problems.append(f"the restore target is stock or backup, not {restore_to!r}")
    if restore_to == "backup" and not restore_only and board == "n6" and not n6_base:
        problems.append("only a restore-only card can name the backup as its target (every other N6 card ends on "
                        "stock, D82g)")
    # Nick, 2026-12-08 6:28 PM ("deploy should leave it, if we need a test that is seperate", D146): a card that loads
    # model files on the N6 or AE3 may leave them on the board when it ends well (keep_on_board); a stop rule still puts
    # the board back. clear_ours_first: our own files a kept card left on the AE3's /flash go before the load.
    keep = str(form.get("keep_on_board", "")).strip().lower() in ("on", "1", "true", "yes")
    clear_first = str(form.get("clear_ours_first", "")).strip().lower() in ("on", "1", "true", "yes")
    if (keep or clear_first) and (board not in ("n6", "ae3") or restore_only or not str(form.get("models", "")).strip()):
        problems.append("only an N6 or AE3 card that loads model files can keep them on the board or clear ours first")
    # Lead call (lead 2, after card 6): an N6 card may time models already in /rom (a vendor's), with no write at all
    rom_models = [l.strip() for l in str(form.get("rom_models", "")).splitlines() if l.strip()]
    if rom_models and board not in ("n6", "ae3"):
        problems.append("only an N6 or AE3 card can time models already in /rom")
    if rom_models and (restore_only or str(form.get("models", "")).strip()):
        problems.append("a card times either model files (written to the model area) or models already in /rom, not both")
    bad = [r for r in rom_models if not ROM_NAME.match(r)]
    if bad:
        problems.append(f"{', '.join(bad)}: a /rom model is a file name ending in .tflite, as /rom lists it")
    if len(set(rom_models)) != len(rom_models):
        problems.append("a /rom model is listed twice")
    # S7 bite 5b-ii-b (D82): an AE3 card's route. /flash (the default, bite 5a) copies each file under the heap check;
    # ROMFS0 writes the backup's entries plus our /rom compiles (bite 5b-i) to alt 6. Models already in /rom, and a
    # restore-only card, go by ROMFS0 (no write, and the backup's ROMFS0 back, respectively)
    ae3_route = str(form.get("ae3_route", "") or "flash").strip()
    if ae3_route not in ("flash", "romfs0"):
        problems.append(f"the AE3's route is flash or romfs0, not {ae3_route!r}")
    if ae3_route == "romfs0" and board != "ae3":
        problems.append("only an AE3 card has a ROMFS0 route choice (the N6 always loads by ROMFS0)")
    if board == "ae3" and (restore_only or rom_models):
        ae3_route = "romfs0"
    # D82f (Lead call, lead 2): an N6 card may write a whole given ROMFS0 image (OpenMV's stock romfs0.img) in place
    # of building one; its /rom models are then timed in that image, and the card ends with the backup restored
    romfs_image = None
    if str(form.get("romfs_image", "")).strip():
        if board != "n6" or restore_only:
            problems.append("only an N6 card that is not restore-only can write a whole ROMFS0 image")
        elif str(form.get("models", "")).strip():
            problems.append("a card writes either model files (in our built image) or a whole ROMFS0 image, not both")
        else:
            romfs_image = _romfs_image(data_dir, form["romfs_image"], rom_models, problems)
    given = bool(str(form.get("romfs_image", "")).strip())
    # Nick, 2026-11-28 (lead 2's chat): the rig's power cycle as a tool (app/bench/power.py), on a reviewed Pi card
    power_cycle = str(form.get("power_cycle", "")).strip().lower() in ("on", "1", "true", "yes")
    if power_cycle and (board != "pi" or restore_only or rom_models or given or str(form.get("models", "")).strip()):
        problems.append("a power-cycle card is a Pi card with no models, no /rom models, no image and no restore")
    # S7 bite 7b (D86): the meter's known-load check, on a reviewed card: no models; the load and its expected mW
    meter_check = str(form.get("meter_check", "")).strip().lower() in ("on", "1", "true", "yes")
    check = _meter_check(form, unit_name, board, bench, problems) if meter_check else None
    if meter_check and (restore_only or rom_models or given or power_cycle or str(form.get("models", "")).strip()):
        problems.append("a known-load check card has no models, no /rom models, no image, no restore and no power cycle")
    models = [] if restore_only or rom_models or given or power_cycle or meter_check else _models(data_dir, form.get("models", ""),
                                                                                   problems)
    if board == "ae3" and ae3_route == "romfs0" and models:      # only the AE3 step's /rom compiles (bite 5b-i)
        from app.bench.ae3_board import rom_file_checked
        from app.bench.board import BoardError
        for m in models:
            try:
                rom_file_checked(Path(m["path"]))
            except BoardError as e:
                problems.append(str(e).replace(". Nothing was sent", ""))
    runtime = None
    if board == "pi" and models:                        # D85: the Pi's runtime follows the model files' kind
        kinds = {SUFFIX_RUNTIME.get(Path(m["path"]).suffix) for m in models}
        if None in kinds:
            problems.append(f"a Pi model file must end in {' or '.join(SUFFIX_RUNTIME)} (LiteRT or ONNX Runtime)")
        elif len(kinds) > 1:
            problems.append("a Pi card times one runtime: its model files are all .tflite or all .onnx")
        else:
            runtime = kinds.pop()
    # Lead call D83c (lead 2): an N6 card may take a CSI snapshot before ml.Model, as ml/deploy_probe.py did
    csi_first = str(form.get("csi_first", "")).strip().lower() in ("on", "1", "true", "yes")
    if csi_first and (board != "n6" or restore_only):
        problems.append("only an N6 card that times something can take the CSI snapshot first")
    # D83e (lead 2, the hang probe), then D83f (lead 2, after P1 and P2 ran clean): an N6 or AE3 card times in ONE
    # exec by default, as the earlier work did; "per stage" (one mpremote session per stage) stays for diagnosis
    on = lambda key: str(form.get(key, "")).strip().lower() in ("on", "1", "true", "yes")
    per_stage = on("per_stage")
    camera = board in ("n6", "ae3") and not restore_only and not power_cycle and not meter_check
    if per_stage and not camera:
        problems.append("only an N6 or AE3 card that times something can time per stage")
    one_exec = camera and not per_stage
    # The session-hang probe's Q3 (lead 2, QE 12): an AE3 /flash card in one exec may end inside its last timing exec
    # Lead call (lead 2, after Q3 passed 3 of 3 on mechanics): the end in the last exec is the DEFAULT for an AE3
    # /flash card in one exec; "off" ends in a new session as before. Asked for ("on") where it cannot be, it is refused
    end_raw = str(form.get("end_in_exec", "") or "").strip().lower()
    end_in_exec, end_off = end_raw in ("on", "1", "true", "yes"), end_raw in ("off", "0", "false", "no")
    if end_raw and not (end_in_exec or end_off):
        problems.append(f"the end is on (in the last exec) or off (a new session), not {end_raw!r}")
    flash_route = board == "ae3" and ae3_route == "flash"
    if end_in_exec and (not flash_route or not one_exec or str(form.get("rom_models", "")).strip()):
        problems.append("only an AE3 card that times its /flash file in one exec can end inside its last exec")
    if keep and flash_route and one_exec and not end_off:     # QE on a7bef69 nit 4: an end in exec lists /flash
        problems.append("an AE3 card that keeps its files on the board ends in a new session (end_in_exec off)")
    # The probe's Q0-Q2 (lead 2, QE 12): k short soft-resetting sessions before the windows (Q0) or after them (Q1),
    # and each window's exec freeing its model first (Q2); AE3, /flash, one exec only
    probe_raw = str(form.get("probe_sessions", "") or "").strip()
    probe = int(probe_raw) if probe_raw.isdigit() else None
    probe_when = str(form.get("probe_when", "") or "after").strip()
    free_first = on("free_first")
    flash_card = flash_route and one_exec and not str(form.get("rom_models", "")).strip()
    if probe_raw and (probe is None or not 1 <= probe <= 30):
        problems.append("short sessions are a whole number from 1 to 30")
    if (probe or free_first) and not flash_card:
        problems.append("short sessions and freeing the model first are for an AE3 card that times its /flash file "
                        "in one exec")
    if probe and probe_when not in ("before", "after"):
        problems.append(f"short sessions run before or after the windows, not {probe_when!r}")
    if probe and probe_when == "after" and end_in_exec:
        problems.append("short sessions after the windows cannot follow an end in the last exec (the board is reset)")
    if free_first and end_in_exec:
        problems.append("freeing the model first cannot go with an end in the last exec (its end stage already frees "
                        "the model, so the last window would not)")
    # S7 bite 6 (spec "More than one model at once"): 2 or 3 model files loaded together in one script, or, if they do
    # not fit, loaded, run and unloaded one after the other in one script; the plain timing script's options only
    several = on("several")
    if several and not 2 <= len(models) <= 3:
        problems.append("several models together needs 2 or 3 model files (a pair, or all three kinds)")
    if several and (end_in_exec or free_first or probe or csi_first or per_stage):
        problems.append("several models together runs the plain script only: no end in the last exec, free first, "
                        "short sessions, CSI first or per stage")
    # Lead 6 (after QE 13's card 40 checks): each inference's time kept on the board, with p50, p95, p99 and the slow
    # ones per window. Off by default: the plain one-exec numbers stay comparable (D83i); a camera card with it on is
    # a diagnostic until its overhead is measured on a rig card
    each_inference = on("each_inference")
    if each_inference and (several or restore_only or power_cycle or meter_check):
        problems.append("each inference kept is for a card that times one model at a time (not several models, "
                        "restore only, a power cycle or a known-load check)")
    # D116 (Lead call, lead 6): after the seeded windows (unchanged, D83i), the card's models also run on real public
    # images, prepared as the evaluate job does, and their raw outputs come back to the laptop
    input_kind = str(form.get("input", "") or "seeded").strip()
    # D141: the images stage runs after the windows and needs the model still on /flash, so an images card never ends
    # inside its last timing exec (card 12, 2026-12-07: the end removed nb_* and the images stage found /flash empty)
    if end_in_exec and input_kind == "images":
        problems.append("an images card cannot end inside its last timing exec: its images stage runs after the "
                        "windows and needs the model still on the AE3")
    if not end_raw:                                     # the default: in the last exec wherever it can be
        end_in_exec = (flash_card and not free_first and not (probe and probe_when == "after") and not several
                       and input_kind != "images")
    if input_kind not in ("seeded", "images"):
        problems.append(f"the input is seeded or images, not {input_kind!r}")
    images = None
    if input_kind == "images":
        if several or restore_only or power_cycle or meter_check or rom_models or given:
            problems.append("images go through the card's own model files, one at a time (not several models, /rom "
                            "models, an image, a restore, a power cycle or a known-load check)")
        else:
            images = _images(data_dir, outside_dir, form, models, problems)
    rules = [" ".join(r.split()) for r in str(form.get("stop_rules", "")).splitlines() if r.strip()]
    if not rules:
        problems.append("a card needs at least one stop rule")
    if unit and not unit.fake and not has_restore_rule(rules):
        problems.append(f'a card for a real unit keeps the stop rule "{RESTORE_RULE}" (D87)')
    if problems:
        raise CardError("; ".join(problems) + ".")
    return {"question": text["question"], "unit": unit_name, "board": board, "models": models,
            "frames": ("none: a restore-only card times nothing; the AE3's ROMFS0 goes back to the rig backup"
                       if restore_only and board == "ae3"
                       else f"none: a restore-only card times nothing; ROMFS0 goes back to {unit_name}'s own N6 base "
                       f"({n6_base.firmware})" if restore_only and n6_base
                       else f"none: a restore-only card times nothing; ROMFS0 goes back to "
                       f"{'the rig backup (the October state)' if restore_to == 'backup' else 'the stock v5.0.1 image'}"
                       if restore_only
                       else "none: the card power-cycles the rig (app/bench/power.py) and times nothing" if power_cycle
                       else "none: the card reads the meter with a known load attached and times nothing" if meter_check
                       else "none: the card writes the image, lists /rom and restores" if given and not rom_models
                       else FRAMES_N6 if board == "n6" else FRAMES_N6.replace("N6", "AE3") if board == "ae3"
                       else "one seeded synthetic image at each model's input size, sent as a file (D83)"),
            "windows": windows, "n": n, "metric": text["metric"] or DEFAULT_METRIC, "pass_bar": text["pass_bar"],
            "stop_rules": rules, "cost_minutes": cost, "written_by": text["written_by"], "written_at": _now(),
            **({"threads": threads} if board == "pi" else {}),    # fixed for the run and recorded (D83, D88)
            **({"runtime": runtime} if runtime else {}),
            **({"restore_only": True} if restore_only else {}),
            **({"rom_models": rom_models} if rom_models else {}),
            **({"csi_first": True} if csi_first else {}),
            **({"several": True} if several else {}),
            **({"each_inference": True} if each_inference else {}),
            **({"one_exec": one_exec} if camera else {}),
            # the end window (Lead call, lead 2; QE 12: it ran 0.44 ms faster): one more window than `windows`, the
            # last, timed and shown apart and never in the median, so the card's windows still give D83's median
            **({"end_in_exec": True, "end_window": True} if end_in_exec
               else {"end_in_exec": False} if flash_card and end_off else {}),
            **({"probe_sessions": probe, "probe_when": probe_when} if probe else {}),
            **({"free_first": True} if free_first else {}),       # recorded either way on a camera card (D83f)
            **({"restore_to": restore_to} if restore_only else {}),
            **({"keep_on_board": True} if keep else {}),
            **({"clear_ours_first": True} if clear_first else {}),
            **({"ae3_route": ae3_route} if board == "ae3" and not power_cycle and not meter_check else {}),
            **({"power_cycle": True} if power_cycle else {}),
            **({"n6_base": n6_base.record()} if n6_base else {}),     # reviewed with the card; checked again at Run
            **({"meter_check": check} if meter_check else {}),
            **({"romfs_image": romfs_image} if romfs_image else {}),
            **({"input": "images", "images": images} if images else {})}


def _meter_check(form, unit_name, board, bench, problems) -> dict | None:
    """The known-load check's settings: the load (what it is), its expected mW, the tolerance and the seconds. The
    unit's meter must list a channel for the board (never guessed)."""
    from app.bench import meter
    mc = bench.meters.get(unit_name) if bench else None
    why = meter.why_not(mc, unit_name, board)
    if why:
        problems.append(f"a known-load check needs a meter channel: {why}")
    what = " ".join(str(form.get("load_what", "")).split())
    if not what:
        problems.append("a known-load check names its load (e.g. the resistor and the supply voltage)")
    source = " ".join(str(form.get("load_source", "")).split())
    if not source:          # D86b: the expected mW is never a guess
        problems.append("a known-load check names where its expected mW comes from (the resistor's measured value, or "
                        "a reference supply's reading)")
    nums = {}
    for key, default, lo, hi in (("load_mW", None, 0.0, 1e6), ("tolerance_pct", meter.TOLERANCE_PCT, 0.1, 50.0),
                                 ("check_s", meter.CHECK_S, 1.0, 600.0)):
        raw = str(form.get(key, "") or "").strip()
        try:
            v = float(raw) if raw else default
        except ValueError:
            v = None
        low_ok = v is not None and (v > lo if key == "load_mW" else v >= lo)
        if not (low_ok and v <= hi):
            problems.append(f"{key} must be a number from {lo:g} to {hi:g}" + (" (the load's expected mW)"
                                                                              if key == "load_mW" else ""))
        nums[key] = v
    if why or not what or not source or None in nums.values():
        return None
    return {"load_what": what, "load_source": source, "expected_mW": nums["load_mW"], "tolerance_pct": nums["tolerance_pct"],
            "seconds": nums["check_s"], "channel": mc.channels[board]}


def has_restore_rule(rules) -> bool:
    return any(" ".join(r.split()).lower() == RESTORE_RULE.lower() for r in rules)


def _int(value, default):
    if value in (None, ""):
        return default
    try:
        return int(str(value).strip())
    except ValueError:
        return None


def _models(data_dir, lines: str, problems: list) -> list[dict]:
    root, out, names = Path(data_dir).resolve(), [], set()
    for line in str(lines).splitlines():
        if not line.strip():
            continue
        p = Path(line.strip()).expanduser()
        p = (p if p.is_absolute() else root / p).resolve()
        if not p.is_relative_to(root):
            problems.append(f"{line.strip()} is not under the data folder {root}")
        elif not p.is_file():
            problems.append(f"model file not found: {p}")
        elif _name(root, p) in names:
            problems.append(f"two model files are named {_name(root, p)}")
        else:
            names.add(_name(root, p))
            out.append({"name": _name(root, p), "path": str(p), "bytes": p.stat().st_size, "sha256": sha256_file(p)})
    if not out and not any("model file" in x or "data folder" in x for x in problems):
        problems.append("list at least one model file, one path per line")
    return out


def _romfs_image(data_dir, line: str, rom_models: list, problems: list) -> dict | None:
    """A whole ROMFS0 image under the data folder, checked as the N6 board checks it before a write (D82f)."""
    from app.bench.board import BoardError
    from app.bench.n6_board import image_entries
    root = Path(data_dir).resolve()
    p = Path(str(line).strip()).expanduser()
    p = (p if p.is_absolute() else root / p).resolve()
    if not p.is_relative_to(root):
        problems.append(f"the ROMFS0 image {line.strip()} is not under the data folder {root}")
        return None
    if not p.is_file():
        problems.append(f"ROMFS0 image not found: {p}")
        return None
    try:
        rom = {e.name: len(e.data) for e in image_entries(p.read_bytes())}
    except BoardError as e:
        problems.append(f"the ROMFS0 image {p.name}: {e}")
        return None
    missing = [n for n in rom_models if n not in rom]
    if missing:
        problems.append(f"{', '.join(missing)} is not in the ROMFS0 image {p.name} (it holds {', '.join(rom)})")
    return {"path": str(p), "bytes": p.stat().st_size, "sha256": sha256_file(p), "rom": rom}


def _name(root: Path, p: Path) -> str:
    """A model's name on the card: the candidate's folder for S6's files (`fit/<arch key>/int8/model_int8.tflite`
    is "<arch key>", since every candidate's file has the same name), else its path under the data folder."""
    rel = p.relative_to(root)
    return rel.parts[1] if len(rel.parts) > 2 and rel.parts[0] == "fit" else str(rel.with_suffix(""))


def save(data_dir, card: dict) -> int:
    """Write the card under the next number; never overwrites (O_EXCL)."""
    d = folder(data_dir)
    d.mkdir(parents=True, exist_ok=True)
    n = max([int(p.stem) for p in sidecars.real(d.glob("*.json")) if p.stem.isdigit()] + [0]) + 1
    while True:
        try:
            fd = os.open(d / f"{n}.json", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
            break
        except FileExistsError:
            n += 1
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump({**card, "number": n}, f, indent=1, sort_keys=True)
    return n


def load(data_dir, number: int) -> dict:
    """The card with its review state: `sha256` of the card file, `review` (or None), `reviewed` (bool)."""
    p = folder(data_dir) / f"{int(number)}.json"
    if not p.is_file():
        raise CardError(f"No test card {number}.")
    card = json.loads(p.read_text(encoding="utf-8"))
    card["sha256"] = sha256_file(p)
    r = folder(data_dir) / f"{int(number)}.review.json"
    card["review"] = json.loads(r.read_text(encoding="utf-8")) if r.is_file() else None
    card["reviewed"] = bool(card["review"] and card["review"].get("card_sha256") == card["sha256"])
    return card


def list_cards(data_dir) -> list[dict]:
    d = folder(data_dir)
    nums = sorted((int(p.stem) for p in sidecars.real(d.glob("*.json")) if p.stem.isdigit()),
                  reverse=True) if d.is_dir() else []
    out = []
    for n in nums:                       # one unreadable file must not hide the others (QE PR 101 nit 4)
        try:
            out.append(load(data_dir, n))
        except (ValueError, KeyError, OSError) as e:
            out.append({"number": n, "unreadable": f"{type(e).__name__}: {e}"})
    return out


def review(data_dir, number: int, reviewed_by: str) -> dict:
    """Record a review of the card as it is on disk now. The writer cannot review their own card."""
    card, who = load(data_dir, number), " ".join(str(reviewed_by).split())
    if not who:
        raise CardError("Say who reviewed it.")
    if who.lower() == card["written_by"].lower():
        raise CardError("A card is reviewed by someone other than its writer (D84: the lead writes, QE reviews).")
    if card["review"]:
        raise CardError(f"Card {number} is already reviewed by {card['review']['reviewed_by']}.")
    body = {"reviewed_by": who, "reviewed_at": _now(), "card_sha256": card["sha256"]}
    fd = os.open(folder(data_dir) / f"{int(number)}.review.json", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(body, f, indent=1, sort_keys=True)
    return load(data_dir, number)
