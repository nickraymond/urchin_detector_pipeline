"""Training samples for the detector (S8 bite 4b, first part): one frame -> one square canvas with
its boxes, with the recipe's augmentation preset. numpy + Pillow + scipy only (no torch, no
OpenCV), so it is tested on synthetic images.

Adapted from Nick's earlier trainer, `ADIN_SPI_OpenMV/ml/yolox_urchin/data.py` @ 994b8c2
(`_pick_scale`, `_single`, `_clip_boxes`, `_hsv`, the blur step and its own random stream):

- scale: a training frame is resized so that its median box's shorter side lands in the 24-64 px
  band the cameras see (BAND), never above 1.5x; a frame without boxes is only shrunk to fit the
  canvas. Validation does not use `make`: it takes the whole frame at the model's eval factor
  (`frame_at`, app/train/tiles.py, D90) and cuts it into tiles;
- crop: a canvas-sized window aimed at a random box with jitter (15 % of the time anywhere, so
  backgrounds are seen); outside the frame the canvas is grey (114);
- a box cut by the canvas edge is clipped; one left under 8 px (MIN_BOX) on a side is no target, and the part of it
  on the canvas becomes an ignore region (QE PR 71: painted grey by the trainer, so it never teaches "nothing here");
- flip left-right half the time; colour jitter in HSV;
- blur (a Gaussian, sigma 0.3-2.5 px) and, new in Build 2, haze (the frame fades toward one
  veil colour and loses contrast, as in turbid water) each use their own random stream, so
  turning one on or off never changes where the boxes of a given seed end up.
  The earlier work left haze out on purpose (it hurt YOLOX-Nano in its test); TRACKER S8 bite 4b
  asks for a preset with blur and haze, so it is a preset, and its effect is to be measured.

- mosaic (TRACKER S8; a recipe option, off by default until measured): with probability `mosaic`, four frames
  (this one and three drawn from `pool`, the frames of the same kind) are each band-scaled, quilted on a 2C x 2C board
  around a jittered centre, and one C crop is cut, aimed at a box (15 % anywhere). Box sizes are kept (no shrink
  after), so the 24-64 px band holds. Reused from the same file's `CorpusDataset._mosaic` (stage1_v2: mosaic 0.75,
  off for the last 10 epochs), with its own random stream: a recipe without mosaic gives exactly the canvases it gave
  before. One change: each box is cut to the part of its frame that was pasted (the earlier code kept it whole).

A sample is what app/datasets/loaders.py gives: {"image": path, "boxes": [[class id, x, y, w, h]],
"ignore": [[x, y, w, h]]}, boxes in frame pixels, x / y the top-left corner. Outside-data
samples (one class) are passed with class id 0. Everything is repeatable: the same (seed, epoch,
index) always gives the same canvas and boxes, so a run resumed mid-epoch continues exactly.

Outlines (S10, the instance segmenter): a sample may carry "polygons", one list of COCO polygons per box (frame
pixels). Each is moved with its box (scale, crop or mosaic paste, flip) and `make` returns them as "polys":
{key: [(N, 2) arrays in canvas pixels]}; each returned box's class is then a (class id, key) pair, so a box that
was dropped or clipped still names its own outline. No random draw depends on them: with or without outlines the
same (seed, epoch, index) gives the same canvas and boxes.
"""

from __future__ import annotations

import os
import random

import numpy as np
from PIL import Image
from scipy import ndimage

from app import images

BAND = (24, 64)          # px: the shorter side of a typical target on the cameras (earlier work)
MIN_BOX = 8              # px: a box under this on a side after cropping is dropped
GREY = 114
# QE PR 71: a recipe records its preset by display name ("augment") and by this stable key ("augment_key")
PRESET_KEYS = {"none": "none", "crop only": "crop_only", "standard": "standard",
               "standard + blur + haze": "standard_blur_haze"}
PRESETS = {              # name -> which steps are on
    "none": {"geometry": False, "colour": False, "blur": 0.0, "haze": 0.0},
    "crop only": {"geometry": True, "colour": False, "blur": 0.0, "haze": 0.0},   # validation views
    "standard": {"geometry": True, "colour": True, "blur": 0.0, "haze": 0.0},
    "standard + blur + haze": {"geometry": True, "colour": True, "blur": 0.3, "haze": 0.3},
}
DEFAULT_PRESET = "standard + blur + haze"
BLUR_SIGMA = (0.3, 2.5)
HAZE_STRENGTH = (0.15, 0.55)   # share of the veil colour mixed in
HAZE_VEILS = ((70, 120, 110), (60, 105, 125), (95, 125, 95))   # green, blue-green, yellow-green


def order(n: int, seed: int, epoch: int) -> list[int]:
    """The order of the n samples in one epoch: a shuffle fixed by (seed, epoch)."""
    idx = list(range(n))
    random.Random(f"order-{seed}-{epoch}").shuffle(idx)
    return idx


def _load(path: str, size: tuple[int, int], cache: str | None = None) -> np.ndarray:
    """The upright frame as RGB uint8 at `size` (w, h). A JPEG that is shrunk a lot is decoded
    at a reduced size first (the earlier work's fast path for 4000 px frames). With `cache` (a
    folder; outside data only, TRACKER S8), a shrunk copy at least as large as `size` is read
    instead of the original when there is one, and one is written when there is not."""
    if cache:
        hit = _cached(path, size, cache)
        if hit is not None:
            try:
                with Image.open(hit) as im:
                    im = im.convert("RGB")
                    return np.asarray(im if im.size == size else im.resize(size, Image.BOX))
            except OSError as e:                 # QE PR 120 (4): an unreadable copy never ends the run
                _forget(cache, hit)
                try:
                    os.unlink(hit)               # our own copy (the cache is safe to delete): made again below
                    again = "it is made again"
                except OSError:
                    _BAD.add(str(hit))           # QE 14 (PR 187): never indexed again in this process
                    again = "it could not be removed, so it is not used again in this process"
                _note(f"shrunk copy {hit} could not be read ({type(e).__name__}: {e}); using the original {path}; "
                      + again)
    with Image.open(path) as im:
        stored = im.size                                     # the original's own size, before any draft
        if im.format == "JPEG":
            im.draft("RGB", (size[0] * 2, size[1] * 2))   # never below twice the target
        drafted = im.size
        im = images.upright(im).convert("RGB")
        if cache and cache not in _NO_WRITES:
            turned = im.size != drafted                        # upright() swapped the sides
            try:
                _store(path, im, size, cache, stored[::-1] if turned else stored)
            except OSError as e:                 # QE PR 120 (4): e.g. a full disk; the run goes on without copies
                _NO_WRITES.add(cache)
                _note(f"no more shrunk copies are written to {cache} in this process: writing one for {path} failed "
                      f"({type(e).__name__}: {e}); originals are read instead")
        if im.size != size:
            im = im.resize(size, Image.BOX if size[0] < im.size[0] else Image.BILINEAR)
        return np.asarray(im)


CACHE_MARGIN = 2.0      # a copy is made at twice the size asked for, so later scales mostly fit in it
CACHE_QUALITY = 95      # JPEG quality of a copy (the project's own frames are written at 95, D17)


def cache_key(path: str) -> str:
    """The original's identity: its path, size in bytes and modification time (a changed file gets new copies)."""
    import hashlib
    import os
    st = os.stat(path)
    return hashlib.sha1(f"{os.path.abspath(path)}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()[:20]


# QE PR 120 (1): the cache folder is listed once per process, not globbed on every load (7 ms per call with names for
# all 9,872 Urchinbot photos, more than a warm read). cache folder -> key -> [(w, h, path)]; copies this process writes
# are added; a copy another process wrote meanwhile is found the next time this one lists the folder (a new process).
_INDEX: dict[str, dict[str, list[tuple[int, int, object]]]] = {}
_NO_WRITES: set[str] = set()      # cache folders whose writes failed in this process (QE PR 120 (4))
_BAD: set[str] = set()            # copies that could not be read nor removed (QE 14, PR 187)
# Two loader threads that start at once may both list a folder and build its index; harmless (the same listing, the
# last one kept), so there is no lock (QE 14 nit, PR 187).


def _note(line: str) -> None:
    """One line in the job's log (the worker's stderr)."""
    import sys
    print(f"cache: {line}", file=sys.stderr, flush=True)


def _index(cache: str) -> dict:
    if cache not in _INDEX:
        import os
        from pathlib import Path
        from app import sidecars
        found: dict[str, list] = {}
        names = os.listdir(cache) if os.path.isdir(cache) else []
        for p in sidecars.real(Path(cache) / n for n in names if n.endswith(".jpg")):
            _add(found, p)
        _INDEX[cache] = found
    return _INDEX[cache]


def _add(found: dict, p) -> None:
    if str(p) in _BAD:
        return
    try:
        key, wh = p.stem.rsplit("_", 1)
        w, h = (int(v) for v in wh.split("x"))
    except ValueError:
        return
    if (w, h, p) not in found.get(key, []):
        found.setdefault(key, []).append((w, h, p))


def _forget(cache: str, p) -> None:
    for copies in _INDEX.get(cache, {}).values():
        copies[:] = [c for c in copies if c[2] != p]


def _cached(path: str, size: tuple[int, int], cache: str):
    """The smallest stored copy of `path` that is at least `size` on both sides, or None."""
    best = None
    for w, h, p in _index(cache).get(cache_key(path), []):
        if w >= size[0] and h >= size[1] and (best is None or w < best[0]):
            best = (w, p)
    return best[1] if best else None


def _store(path: str, im: Image.Image, size: tuple[int, int], cache: str, original: tuple[int, int]) -> None:
    """Write a copy of the upright image `im` at CACHE_MARGIN x `size` (never larger than `im`); a copy as
    large as the `original` (upright w, h) is not made: it would save no decoding."""
    import os
    from pathlib import Path
    w = min(im.size[0], round(size[0] * CACHE_MARGIN))
    h = min(im.size[1], round(w * im.size[1] / im.size[0]))
    if w >= original[0] and h >= original[1]:
        return
    folder = Path(cache)
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / f"{cache_key(path)}_{w}x{h}.jpg"
    if not out.exists():
        tmp = folder / f".{out.name}.{os.getpid()}.{id(im)}.tmp"
        try:
            im.resize((w, h), Image.BOX).save(tmp, format="JPEG", quality=CACHE_QUALITY)
            os.replace(tmp, out)        # whole files only: threads and a second worker may race
        finally:
            if tmp.exists():
                tmp.unlink()            # a failed write leaves no part file behind
    _add(_index(cache), out)


def _scale(sample: dict, canvas: int, rng: random.Random, train: bool, full: tuple[int, int]) -> float:
    boxes = sample["boxes"]
    if not train or not boxes:
        return min(1.0, canvas / max(full))
    sides = sorted(min(b[3], b[4]) for b in boxes)
    return max(0.03, min(rng.uniform(*BAND) / max(sides[len(sides) // 2], 1), 1.5))


def _clip(boxes: list[list[float]], canvas: int, min_side: float, small: list | None = None) -> list[list[float]]:
    """[..., x0, y0, w, h] -> the part inside the canvas as [..., cx, cy, w, h]; small ones dropped. With `small`
    (a list), each dropped box that still shows on the canvas is added to it as [cx, cy, w, h] (QE PR 71): the caller
    makes it an ignore region, so its pixels never teach "nothing here"."""
    out = []
    for *head, x0, y0, w, h in boxes:
        x1, y1 = max(0.0, x0), max(0.0, y0)
        x2, y2 = min(float(canvas), x0 + w), min(float(canvas), y0 + h)
        if x2 - x1 >= min_side and y2 - y1 >= min_side:
            out.append([*head, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1])
        elif small is not None and x2 > x1 and y2 > y1:
            small.append([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1])
    return out


def _hsv(img: np.ndarray, rng: random.Random, gains=(0.010, 0.4, 0.3)) -> np.ndarray:
    r = [1 + rng.uniform(-1, 1) * g for g in gains]
    hsv = np.asarray(Image.fromarray(img).convert("HSV")).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] * r[0]) % 256
    hsv[..., 1] = np.clip(hsv[..., 1] * r[1], 0, 255)
    hsv[..., 2] = np.clip(hsv[..., 2] * r[2], 0, 255)
    return np.asarray(Image.fromarray(hsv.astype(np.uint8), "HSV").convert("RGB"))


def haze(img: np.ndarray, strength: float, veil=(70, 120, 110)) -> np.ndarray:
    """Fade toward the veil colour: out = img * (1 - strength) + veil * strength."""
    out = img.astype(np.float32) * (1 - strength) + np.asarray(veil, np.float32) * strength
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def _piece(sample: dict, canvas: int, rng: random.Random, geometry: bool, piece: int = 0):
    """The frame resized by `_scale`, with its boxes [[class, x0, y0, w, h]], ignore [[x0, y0, w, h]] and outlines
    {(piece, box index): [(N, 2) arrays]} in its pixels (outlines only for a sample with "polygons")."""
    full = (sample["width"], sample["height"])
    s = _scale(sample, canvas, rng, geometry, full)
    img = _load(sample["image"], (max(1, round(full[0] * s)), max(1, round(full[1] * s))), sample.get("cache"))
    th, tw = img.shape[:2]
    sx, sy = tw / full[0], th / full[1]
    boxes = [[b[0], b[1] * sx, b[2] * sy, b[3] * sx, b[4] * sy] for b in sample["boxes"]]
    ignore = [[b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy] for b in sample.get("ignore", [])]
    polys = {}
    if sample.get("polygons") is not None:
        for i, (b, outline) in enumerate(zip(boxes, sample["polygons"])):
            b[0] = (b[0], (piece, i))
            polys[(piece, i)] = [np.asarray(p, np.float32).reshape(-1, 2) * (sx, sy) for p in outline]
    return img, boxes, ignore, s, polys


def _shift(polys: dict, dx: float, dy: float) -> dict:
    return {k: [p + (dx, dy) for p in v] for k, v in polys.items()}


def _mosaic(sample: dict, pool: list[dict], canvas: int, rng: random.Random):
    """Four frames on a 2C x 2C board, then one C crop (the earlier `CorpusDataset._mosaic`, its placement and crop
    unchanged). Returns (canvas image, boxes [[class, x0, y0, w, h]], ignore [[x0, y0, w, h]], first frame's scale)
    in canvas pixels before clipping."""
    C = canvas
    big = np.full((2 * C, 2 * C, 3), GREY, np.uint8)
    xc, yc = int(rng.uniform(0.6 * C, 1.4 * C)), int(rng.uniform(0.6 * C, 1.4 * C))
    every, ignored, first, outlines = [], [], None, {}
    for k, smp in enumerate([sample] + [pool[rng.randrange(len(pool))] for _ in range(3)]):
        img, raw, ign, s, polys = _piece(smp, C, rng, True, k)
        first = s if first is None else first
        h, w = img.shape[:2]
        if k == 0:      # top-left: the image's bottom-right corner at the centre
            x1, y1, x2, y2 = max(xc - w, 0), max(yc - h, 0), xc, yc
            sx, sy = w - (x2 - x1), h - (y2 - y1)
        elif k == 1:    # top-right: bottom-left corner at the centre
            x1, y1, x2, y2 = xc, max(yc - h, 0), min(xc + w, 2 * C), yc
            sx, sy = 0, h - (y2 - y1)
        elif k == 2:    # bottom-left: top-right corner at the centre
            x1, y1, x2, y2 = max(xc - w, 0), yc, xc, min(yc + h, 2 * C)
            sx, sy = w - (x2 - x1), 0
        else:           # bottom-right: top-left corner at the centre
            x1, y1, x2, y2 = xc, yc, min(xc + w, 2 * C), min(yc + h, 2 * C)
            sx, sy = 0, 0
        if x2 <= x1 or y2 <= y1:
            continue
        big[y1:y2, x1:x2] = img[sy:sy + (y2 - y1), sx:sx + (x2 - x1)]
        dx, dy = x1 - sx, y1 - sy
        outlines.update(_shift(polys, dx, dy))     # an outline's part outside the pasted piece is cut by its box
        # each box is cut to the part of its frame that was pasted (the earlier code kept whole boxes, which then
        # could label a neighbouring frame's pixels); one left under MIN_BOX goes at the crop's `_clip`
        for c, bx, by, bw, bh in raw:
            a, b = max(bx + dx, x1), max(by + dy, y1)
            e, f = min(bx + dx + bw, x2), min(by + dy + bh, y2)
            if e > a and f > b:
                every.append([c, a, b, e - a, f - b])
        ignored += [[ix + dx, iy + dy, iw, ih] for ix, iy, iw, ih in ign]     # kept whole: they only grey out more
    seen = [b for b in every if b[1] + b[3] > 0 and b[2] + b[4] > 0 and b[1] < 2 * C and b[2] < 2 * C]
    if seen and rng.random() > 0.15:          # the crop, aimed at a box that made it onto the board
        _, bx, by, bw, bh = rng.choice(seen)
        cx, cy = bx + bw / 2 + rng.uniform(-C / 3, C / 3), by + bh / 2 + rng.uniform(-C / 3, C / 3)
    else:
        cx, cy = xc, yc
    ox, oy = int(round(min(max(cx - C / 2, 0), C))), int(round(min(max(cy - C / 2, 0), C)))
    out = np.ascontiguousarray(big[oy:oy + C, ox:ox + C])
    return (out, [[c, x - ox, y - oy, w, h] for c, x, y, w, h in every],
            [[x - ox, y - oy, w, h] for x, y, w, h in ignored], first, _shift(outlines, -ox, -oy))


def make(sample: dict, canvas: int, seed: int, epoch: int, index: int,
         preset: str = DEFAULT_PRESET, train: bool = True, mosaic: float = 0.0,
         pool: list[dict] | None = None) -> dict:
    """One training (or evaluation) example. Returns {"image": canvas x canvas x 3 uint8 RGB,
    "boxes": [[class id, cx, cy, w, h]] in canvas pixels, "ignore": [[cx, cy, w, h]],
    "scale": the resize factor used, "mosaic": True when four frames were quilted}. `mosaic`: the chance of a
    mosaic (geometry presets only), its other three frames drawn from `pool`."""
    steps = PRESETS[preset] if train else PRESETS["none"]
    rng = random.Random(f"sample-{seed}-{epoch}-{index}")
    blur_rng = random.Random(f"blur-{seed}-{epoch}-{index}")
    haze_rng = random.Random(f"haze-{seed}-{epoch}-{index}")
    geometry = train and steps["geometry"]
    C = canvas
    if geometry and mosaic > 0 and pool:
        mosaic_rng = random.Random(f"mosaic-{seed}-{epoch}-{index}")     # its own stream: off = as before
        if mosaic_rng.random() < mosaic:
            out, boxes, ignore, s, polys = _mosaic(sample, pool, C, mosaic_rng)
            small = []
            return _finish(out, _clip(boxes, C, MIN_BOX, small), _clip(ignore, C, 1) + small, s, C, steps, train, geometry,
                           rng, blur_rng, haze_rng, True, polys)
    img, boxes, ignore, s, polys = _piece(sample, canvas, rng, geometry)
    th, tw = img.shape[:2]
    ox = oy = 0
    if geometry:
        if boxes and rng.random() > 0.15:
            _, bx, by, bw, bh = rng.choice(boxes)
            ox = int(round(bx + bw / 2 + rng.uniform(-C / 3, C / 3) - C / 2))
            oy = int(round(by + bh / 2 + rng.uniform(-C / 3, C / 3) - C / 2))
        else:
            ox = rng.randint(min(0, tw - C), max(0, tw - C))
            oy = rng.randint(min(0, th - C), max(0, th - C))
        ox = max(-C // 2, min(ox, tw - C // 2))
        oy = max(-C // 2, min(oy, th - C // 2))
    out = np.full((C, C, 3), GREY, np.uint8)
    x0, y0, dx, dy = max(0, ox), max(0, oy), max(0, -ox), max(0, -oy)
    cw, ch = min(tw - x0, C - dx), min(th - y0, C - dy)
    if cw > 0 and ch > 0:
        out[dy:dy + ch, dx:dx + cw] = img[y0:y0 + ch, x0:x0 + cw]
    small = []                  # QE PR 71: a box left under MIN_BOX (cut by the edge, or small) is ignored, not dropped
    boxes = _clip([[c, x - ox, y - oy, w, h] for c, x, y, w, h in boxes], C, MIN_BOX, small)
    ignore = _clip([[x - ox, y - oy, w, h] for x, y, w, h in ignore], C, 1) + small
    return _finish(out, boxes, ignore, s, C, steps, train, geometry, rng, blur_rng, haze_rng, False,
                   _shift(polys, -ox, -oy))


def _finish(out, boxes, ignore, s, C, steps, train, geometry, rng, blur_rng, haze_rng, quilted: bool,
            polys: dict) -> dict:
    """Flip, colour, blur and haze, the same for a single frame and a mosaic."""
    if geometry and rng.random() < 0.5:
        out = out[:, ::-1]
        polys = {k: [np.column_stack([C - p[:, 0], p[:, 1]]) for p in v] for k, v in polys.items()}
        for b in boxes:
            b[1] = C - b[1]
        for b in ignore:
            b[0] = C - b[0]
    if train and steps["colour"]:
        out = _hsv(np.ascontiguousarray(out), rng)
    if train and steps["blur"] and blur_rng.random() < steps["blur"]:
        sigma = blur_rng.uniform(*BLUR_SIGMA)
        out = ndimage.gaussian_filter(out, sigma=(sigma, sigma, 0))
    if train and steps["haze"] and haze_rng.random() < steps["haze"]:
        out = haze(out, haze_rng.uniform(*HAZE_STRENGTH), haze_rng.choice(HAZE_VEILS))
    return {"image": np.ascontiguousarray(out), "boxes": boxes, "ignore": ignore, "scale": s, "mosaic": quilted,
            **({"polys": polys} if polys else {})}


def frame_at(sample: dict, factor: float | None, canvas: int) -> dict:
    """A whole frame for evaluation (D90): resized by the model's eval factor (with no factor, only shrunk to
    fit the canvas, as validation did before). Returns {"image": h x w x 3 uint8 RGB, "boxes": [[class id,
    cx, cy, w, h]], "ignore": [[cx, cy, w, h]], "scale"} in resized-frame pixels; no augmentation."""
    full = (sample["width"], sample["height"])
    s = factor if factor else min(1.0, canvas / max(full))
    img = _load(sample["image"], (max(1, round(full[0] * s)), max(1, round(full[1] * s))), sample.get("cache"))
    sx, sy = img.shape[1] / full[0], img.shape[0] / full[1]
    boxes = [[c, (x + w / 2) * sx, (y + h / 2) * sy, w * sx, h * sy] for c, x, y, w, h in sample["boxes"]]
    ignore = [[(x + w / 2) * sx, (y + h / 2) * sy, w * sx, h * sy] for x, y, w, h in sample.get("ignore", [])]
    return {"image": img, "boxes": boxes, "ignore": ignore, "scale": s}


def painted(got: dict) -> np.ndarray:
    """The image of `make` or `frame_at` with its ignore regions grey: no lesson and no score from what is not fully
    checked. The boxes to find are put back over them (D214), so a target is never painted out."""
    img = got["image"].copy()

    def part(cx, cy, w, h):
        return (slice(max(0, int(cy - h / 2)), int(cy + h / 2) + 1), slice(max(0, int(cx - w / 2)), int(cx + w / 2) + 1))
    for b in got["ignore"]:
        img[part(*b)] = GREY
    for _, *b in got["boxes"] if got["ignore"] else []:
        img[part(*b)] = got["image"][part(*b)]
    return img
