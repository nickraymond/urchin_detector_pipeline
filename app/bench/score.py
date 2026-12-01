"""D116 part 2: the laptop's reading of an images run (S7 bench; Lead call D116, lead 6). A job of its own
(`bench_score`), after the run: for each model and image in images.jsonl,

1. the board's raw outputs (outputs/<model>/<n>.npz) are dequantised with the model file's own output scale and zero
   point, put in the trainer's NCHW order by size (stride 8 first), and decoded by the trainer's own `decode`;
2. the tiles are merged and scaled back to the image exactly as the evaluate job does (`app.evaluate.worker.frame`,
   fed the decoded tiles in place of a model);
3. the same int8 file runs on the laptop under the same runtime and the same input code (the bench agent itself, in
   the conversion environment: `bench_agent.tile_input`), tile by tile on the same tiles;
4. agreement: per output, the largest |board - laptop| in the file's own integer steps and the share of values that
   differ; boxes: the share of the laptop's boxes (at the figures' threshold) matched by a board box of the same
   class at IoU 0.5 (a gap means a runtime bug, spec S11);
5. S9's figures (`metrics.figures`) against the images' own labels, for the board and for the laptop's int8, when
   the model has one class ("urchin", as the outside labels). The test split is Urchinbot's own (Nick, in lead 6's
   chat, 2026-11-29: "Yes, you can test split Urchinbot."): labeled "Urchinbot test split, not your frames", never
   mixed into a dataset version's test figures.

Everything is written to <run>/score.json; nothing goes to the board.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np

from app.bench import card as cards
from app.bench import run as runs

SCORE_NAME = "score.json"
MATCH_IOU = 0.5
CONVERT_PY = "convert-venv/bin/python"  # under tools_dir (D51): the laptop's LiteRT and ONNX Runtime


class ScoreError(RuntimeError):
    pass


def dequant(q: np.ndarray, quant) -> np.ndarray:
    if q.dtype.kind == "f":
        return q.astype(np.float32)
    scale, zero = quant or (0.0, 0)
    if not scale:
        raise ScoreError("an integer output has no quantisation scale in the model file")
    return (q.astype(np.float32) - float(zero)) * float(scale)


def nchw_maps(outs: list[np.ndarray], quants: list, channels: int, strides) -> list[np.ndarray]:
    """One tile's outputs -> the trainer's raw maps: (1, channels, h, w) float, largest map (stride 8) first."""
    maps = []
    for q, quant in zip(outs, quants):
        x = dequant(np.asarray(q), quant)
        x = x.reshape((1, *x.shape[-3:]))
        if x.shape[3] == channels:
            x = x.transpose(0, 3, 1, 2)
        elif x.shape[1] != channels:
            raise ScoreError(f"an output of shape {list(q.shape)} has no axis of {channels} channels (4 + 1 + classes)")
        maps.append(np.ascontiguousarray(x))
    if len(maps) != len(strides):
        raise ScoreError(f"{len(maps)} outputs, the model's strides are {list(strides)}")
    return sorted(maps, key=lambda m: -m.shape[2])


def decode_tile(outs, quants, arch: dict) -> np.ndarray:
    """[cx, cy, w, h, score, class index] in tile pixels, as the evaluate job's YOLOX predictor returns them."""
    import torch

    from app.evaluate import run as eruns
    from app.modeldefs import yolox as ydef
    from app.train import yolox as trainer
    strides = ydef.strides(arch)
    maps = nchw_maps(outs, quants, 5 + len(arch["classes"]), strides)
    return trainer.decode([torch.from_numpy(m) for m in maps], strides=strides, score=eruns.SCORE_FLOOR)[0]


def is_instance(arch: dict) -> bool:
    return arch.get("family") == "yoloxproto"


def decode_instance_tile(outs, quants, arch: dict):
    """D123: a yoloxproto tile's board outputs -> (detections, masks) as `app.evaluate.instance.Predictor` returns them:
    the three maps (4 + 1 + classes + K coefficients) and the K prototype masks, told apart by their channel count."""
    import torch

    from app.evaluate import instance
    from app.evaluate import run as eruns
    k = int(arch["outputs"]["protos"])
    width = 5 + len(arch["classes"]) + k
    maps, protos = [], None
    for q, quant in zip(outs, quants):
        x = dequant(np.asarray(q), quant)
        x = x.reshape((1, *x.shape[-3:]))
        # NHWC (LiteRT) or NCHW (ONNX): the reading whose two sides are equal and whose channels are a map's or K
        nhwc = x.shape[1] == x.shape[2] and x.shape[3] in (width, k)
        nchw = x.shape[2] == x.shape[3] and x.shape[1] in (width, k)
        if nhwc == nchw:
            raise ScoreError(f"an output of shape {list(q.shape)} is neither a map ({width} channels) nor the "
                             f"prototypes ({k}), or it reads both ways")
        if nhwc:
            x = x.transpose(0, 3, 1, 2)
        c = x.shape[1]
        if c == width:
            maps.append(np.ascontiguousarray(x))
        elif c == k:
            protos = np.ascontiguousarray(x)
        else:
            raise ScoreError(f"an output of shape {list(q.shape)} is neither a map ({width} channels) nor the "
                             f"prototypes ({k})")
    if protos is None or len(maps) != len(arch["outputs"]["strides"]):
        raise ScoreError(f"{len(maps)} maps and {'no' if protos is None else 'the'} prototypes: not a yoloxproto output")
    maps = [torch.from_numpy(m) for m in sorted(maps, key=lambda m: -m.shape[2])]
    return instance.decode(maps, torch.from_numpy(protos), len(arch["classes"]), arch["outputs"]["strides"],
                           eruns.SCORE_FLOOR, eruns.NMS_IOU, 100)[0]


def image_instances(sample: dict, prep: dict, dets: list, ids: list[int]):
    """D123: the tiles' (detections, masks) through the evaluate job's own frame step: ({"boxes", "mask_iou"} in export
    class ids, the drawing data of app/evaluate/overlays.py)."""
    from app.evaluate import instance
    from app.evaluate import run as eruns
    boxes, ious, _, pic = instance.found(sample, prep["factor"], prep["canvas"], prep["overlap"], Replay(dets),
                                         eruns.NMS_IOU)
    return {"boxes": [[ids[int(b[0])], *b[1:]] for b in boxes], "mask_iou": ious}, pic


def overlay(path: Path, sample: dict, line: dict, pic: dict) -> None:
    """D123: the board's masks (yellow) over the true outlines (white), as app/evaluate/overlays.py draws them."""
    from app.evaluate import overlays
    from app.evaluate import run as eruns
    sc = pic["image"].shape[1] / sample["width"]
    drawn = [[b[0], b[1] * sc, b[2] * sc, b[3] * sc, b[4] * sc, b[5]] for b in line["boxes"]]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    overlays.picture(pic["image"], pic["truth"], pic["masks"], drawn, eruns.THRESHOLD).save(tmp, format="PNG")
    os.replace(tmp, path)


class Replay:
    """Stands in for the evaluate job's predictor: the tiles' detections, already decoded, in tile order."""

    def __init__(self, dets: list[np.ndarray]):
        self.dets, self.batch = dets, max(1, len(dets))

    def predict(self, stack) -> list[np.ndarray]:
        if len(stack) != len(self.dets):
            raise ScoreError(f"the image cuts into {len(stack)} tiles now, the run sent {len(self.dets)}")
        return self.dets


def image_boxes(sample: dict, prep: dict, dets: list[np.ndarray]) -> list:
    """The tiles' detections merged, cut at seams and scaled back as the evaluate job does: [[class, x, y, w, h, score]]."""
    from app.evaluate.worker import frame
    boxes, _ = frame(sample, prep["factor"], prep["canvas"], prep["overlap"], Replay(dets))
    return boxes


def box_agreement(board: list, laptop: list, threshold: float) -> dict:
    """Of the laptop's boxes at the threshold, how many a board box of the same class matches at IoU 0.5."""
    from app.evaluate import metrics
    matched = total = extra = 0
    for c in {int(b[0]) for b in board + laptop}:
        b = np.array([x[1:6] for x in board if int(x[0]) == c and x[5] >= threshold], np.float64).reshape(-1, 5)
        l_ = np.array([x[1:5] for x in laptop if int(x[0]) == c and x[5] >= threshold], np.float64).reshape(-1, 4)
        hit, found = metrics.match(b, l_)
        matched, total, extra = matched + int(found.sum()), total + len(l_), extra + int((~hit).sum())
    return {"laptop_boxes": total, "matched": matched, "board_only": extra}


def quants_of(io: dict) -> list:
    return [o.get("quant") for o in io["outputs"]]


def laptop_board(data_dir: Path, python: Path, model_path: Path, name: str, work: Path):
    """The laptop's int8 reference: the bench agent itself on the laptop (fake unit, local transport), under the
    runtime the model's file asks for, in the conversion environment."""
    from app.bench.agent.bench_agent import SUFFIX_RUNTIME
    from app.bench.board import Model
    from app.bench.pi_board import PiBoard
    from app.bench.transport import LocalTransport
    from app.bench.units import Bench
    runtime = SUFFIX_RUNTIME.get(Path(model_path).suffix)
    if runtime is None:
        raise ScoreError(f"{model_path.name}: no laptop runtime for this kind of file")
    board = PiBoard(Bench().unit("fake"), work, LocalTransport(work / "agent", runtime=runtime, python=str(python)))
    loaded = board.load(Model(name, model_path))
    return board, loaded["io"][name]


def label(images: dict) -> str:
    """What every page says the figures are of: an outside source's split, not Nick's frames (D115, D116); or a
    project version's own test split (D123)."""
    if images.get("project"):
        return f"{images['project']} v{images['version']} test split (your own frames)"
    return f"{images['source'].capitalize()} {images['split']} split, not your frames"


def _sample(im: dict) -> dict:
    if "labels" in im:                       # D123: a project frame, with its own class ids and outlines
        return {"file": im["file"], "image": im["path"], "width": im["width"], "height": im["height"],
                "boxes": im["labels"], "polygons": im.get("polygons") or [], "ignore": im.get("ignore") or []}
    return {"file": im["file"], "image": im["path"], "width": im["width"], "height": im["height"],
            "boxes": [[0, *b] for b in im["boxes"]]}


def score_model(folder: Path, c: dict, m: dict, lines: list[dict], board, io: dict, emit, done: list,
                ctl=None) -> dict | None:
    """One model of the card: decode both sides per image, agreement, and the figures. `done`: [items so far, items
    in all] for the job's progress. None when Pause came."""
    from app.evaluate import metrics
    from app.evaluate import run as eruns
    from app.evaluate.worker import cut
    prep, quants = c["images"]["prep"][m["name"]], quants_of(io)
    recipe = json.loads(Path(prep["recipe"]).read_text())
    arch = recipe["arch"]
    inst = is_instance(arch)
    ids = list(c["images"].get("class_ids") or [0])          # D123: a project's own class ids; outside data: 0
    by_n = {x["n"]: x for x in lines if x["model"] == m["name"]}
    images = c["images"]["images"]
    diff = {}                                   # output k -> [max |board - laptop| in steps, values differing, values]
    preds = {"board": {}, "laptop_int8": {}}
    agree = {"laptop_boxes": 0, "matched": 0, "board_only": 0}
    # lead 6 (unit 1, card 24: an AE3 stall after 7 of 20 images): only the images whose outputs are complete (their
    # images.jsonl line is written after the outputs file) are scored, and every figure says "k of n"; none is padded
    scored = [n for n in range(len(images)) if n in by_n and (folder / by_n[n]["outputs"]).is_file()]
    if not scored:
        raise ScoreError(f"{m['name']} has no image with complete outputs in this run: nothing to score")
    for n in scored:
        im = images[n]
        if ctl is not None and ctl.pause_requested():
            return None
        if cards.sha256_file(im["path"]) != im["sha256"]:
            raise ScoreError(f"image {im['path']} changed since card {c['number']} was written")
        line, sample = by_n[n], _sample(im)
        saved = np.load(folder / line["outputs"])
        board_outs = [saved[f"out{k}"] for k in range(len(saved.files))]
        _, _, tiles_ = cut(sample, prep["factor"], prep["canvas"], prep["overlap"])
        if [[ox, oy] for ox, oy, _ in tiles_] != line["tiles"]:
            raise ScoreError(f"image {n + 1}: its tiles are not the ones the run sent (the preparation changed)")
        bd, ld = [], []
        dec = decode_instance_tile if inst else decode_tile
        for t, (_, _, tile) in enumerate(tiles_):
            mine = board.infer(m["name"], tile)
            theirs = [o[t] for o in board_outs]
            for k, (a, b) in enumerate(zip(theirs, mine)):
                a, b = np.asarray(a).reshape(b.shape), np.asarray(b)
                d = np.abs(a.astype(np.float64) - b.astype(np.float64))
                old = diff.get(k, [0.0, 0, 0])
                diff[k] = [max(old[0], float(d.max()) if d.size else 0.0), old[1] + int((d > 0).sum()), old[2] + d.size]
            bd.append(dec(theirs, quants, arch))
            ld.append(dec(mine, quants, arch))
        if inst:                             # D123: masks, scored as the evaluate job does, and the board's picture
            preds["board"][im["file"]], pic = image_instances(sample, prep, bd, ids)
            preds["laptop_int8"][im["file"]], _ = image_instances(sample, prep, ld, ids)
            overlay(folder / "overlays" / _safe(m["name"]) / (Path(im["file"]).stem + ".png"), sample,
                    preds["board"][im["file"]], pic)
            boards, laptops = preds["board"][im["file"]]["boxes"], preds["laptop_int8"][im["file"]]["boxes"]
        else:
            preds["board"][im["file"]] = [[ids[int(b[0])], *b[1:]] for b in image_boxes(sample, prep, bd)]
            preds["laptop_int8"][im["file"]] = [[ids[int(b[0])], *b[1:]] for b in image_boxes(sample, prep, ld)]
            boards, laptops = preds["board"][im["file"]], preds["laptop_int8"][im["file"]]
        got = box_agreement(boards, laptops, eruns.THRESHOLD)
        agree = {k: agree[k] + got[k] for k in agree}
        done[0] += 1
        emit("item", i=done[0], n=done[1], name=f"image {n + 1}, {m['name']}")
    out = {"images": len(scored), "of": len(images), "agreement": {
        "outputs": [{"output": k, "max_abs_diff": v[0], "differing": v[1], "values": v[2],
                     "unit": "steps" if quants[k] else "float"} for k, v in sorted(diff.items())],
        "boxes": {**agree, "match_rate": agree["matched"] / agree["laptop_boxes"] if agree["laptop_boxes"] else None,
                  "iou": MATCH_IOU, "threshold": eruns.THRESHOLD}},
        "predictions": preds}
    if len(arch["classes"]) != len(ids):
        out["not_scored"] = (f"the model has {len(arch['classes'])} classes; the labels have {len(ids)}: "
                             "agreement only")
        return out
    frames = [_sample(images[n]) for n in scored]
    if inst:
        from app.evaluate import instance
        out["figures"] = {side: {**metrics.figures(frames, {f: v["boxes"] for f, v in p.items()}, ids, prep["factor"],
                                                   eruns.THRESHOLD, None),
                                 "masks": instance.figures(frames, p, ids, eruns.THRESHOLD, None)}
                          for side, p in preds.items()}
        out["overlays"] = str((folder / "overlays" / _safe(m["name"])).relative_to(folder))
    else:
        out["figures"] = {side: metrics.figures(frames, p, ids, prep["factor"], eruns.THRESHOLD, None)
                          for side, p in preds.items()}
    return out


def _safe(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in name)


def reference_file(board: str, model_path) -> tuple[Path, str]:
    """The laptop's int8 reference for a board's model file (lead 6, after unit 1's card 21 on the AE3: LiteRT cannot
    run a Vela file, "unresolved custom op: ethos-u"). The Pi runs the plain int8 file itself, so that file is the
    reference. An N6 or AE3 file is compiled from the plain int8 file of its fit folder: the reference is that
    file, `<fit folder>/int8/model_int8.tflite`, found by the `targets/<camera>/fit.json` above the board file and
    checked against the sha256 that fit.json records for it (`int8.tflite_sha256`)."""
    path = Path(model_path)
    if board == "pi":
        return path, "the board's own file"
    fit = next((d / "fit.json" for d in path.parents if (d / "fit.json").is_file() and d.parent.name == "targets"), None)
    if fit is None:
        raise ScoreError(f"{path.name} on the {board} has no targets/<camera>/fit.json above it: the plain int8 file it "
                         "was compiled from cannot be found, so there is no laptop reference")
    want = (json.loads(fit.read_text()).get("int8") or {}).get("tflite_sha256")
    ref = fit.parent.parent.parent / "int8" / "model_int8.tflite"
    if not ref.is_file() or not want or cards.sha256_file(ref) != want:
        raise ScoreError(f"{ref} is missing or not the int8 file {fit} records (sha256 {str(want)[:16]}…): the "
                         "laptop reference would not be what the board file was compiled from")
    return ref, f"{ref.relative_to(fit.parents[4])} (the int8 file the {fit.parent.name.upper()} file was compiled from)"


def run(job: dict, ctl, emit) -> None:
    folder, data_dir = Path(job["folder"]), Path(job["data_dir"])
    c = json.loads((folder / "card.json").read_text())
    if not c.get("images"):
        raise ScoreError(f"run {folder.name} has no images stage: nothing to score")
    if c["images"]["split"] not in cards.IMAGE_SPLITS:
        raise ScoreError(f"the card's images come from the {c['images']['split']!r} split, which is not one of "
                         f"{', '.join(cards.IMAGE_SPLITS)}")
    lines = runs.windows_done(folder, "images.jsonl")
    python = Path(job["laptop_python"])
    if not python.exists():
        raise ScoreError(f"no conversion environment at {python}: open What runs where and press \"Set up the tools\"")
    result = {"card": c["number"], "run": folder.name, "split": c["images"]["split"], "label": label(c["images"]),
              "source": c["images"]["source"], "models": {}, "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    names = {m["name"] for m in c["models"]}
    ready = {(x["model"], x["n"]) for x in lines if x.get("model") in names and (folder / x["outputs"]).is_file()}
    every = len(c["images"]["images"]) * len(c["models"])
    done = [0, len(ready)]
    for m in c["models"]:
        if cards.sha256_file(m["path"]) != m["sha256"]:
            raise ScoreError(f"{m['name']} changed since card {c['number']} was written: its laptop reference "
                             "would not be the file the board ran")
        ref, ref_note = reference_file(c["board"], m["path"])
        with tempfile.TemporaryDirectory(prefix="bench-score-") as work:
            board, io = laptop_board(data_dir, python, ref, m["name"], Path(work))
            try:
                got = score_model(folder, c, m, lines, board, io, emit, done, ctl)
            finally:
                board.close()
        if got is None:
            emit("paused")
            return
        result["models"][m["name"]] = {**got, "runtime": io.get("runtime"), "reference": ref_note}
    result["ended"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    tmp = folder / f".{SCORE_NAME}.tmp"
    tmp.write_text(json.dumps(result, indent=1))
    os.replace(tmp, folder / SCORE_NAME)
    emit("done", message=f"scored {done[1]} of {every} model × image runs ({result['label']}); results in "
                         f"{folder / SCORE_NAME}")


def main() -> None:
    from app.jobctl import worker as jw
    job = jw.load_job()
    run(job, jw.listen(), jw.emit)


if __name__ == "__main__":
    from app.jobctl import worker as jw
    jw.run(main)
