"""Tile layout, merging tile masks into frame coordinates, tile-edge duplicates (D23), and the
S1 drawing helper. Pure numpy: no torch here, so tests stay fast."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

# One colour per prompt, in prompt order (RGB). Readable on blue-green water.
COLOURS = [
    (255, 64, 160), (170, 60, 255), (255, 60, 40), (255, 170, 0),
    (255, 235, 60), (0, 230, 255), (120, 255, 90), (255, 255, 255),
]


def tile_grid(width: int, height: int, tile: int = 1008, overlap: float = 0.2):
    """Square tiles of `tile` px covering the frame, about `overlap` shared between neighbours.

    Returns a list of (x0, y0, x1, y1). The last tile in each row/column is pushed back so it
    ends exactly at the frame edge. A side shorter than `tile` gets one tile of that length.
    """
    if not 0 <= overlap < 1:
        raise ValueError(f"overlap must be in [0, 1), got {overlap}")
    step = max(1, int(tile * (1 - overlap)))

    def starts(length):
        if length <= tile:
            return [0]
        out = list(range(0, length - tile, step))
        out.append(length - tile)
        return out

    return [
        (x, y, min(x + tile, width), min(y + tile, height))
        for y in starts(height)
        for x in starts(width)
    ]


def draw_overlay(image: Image.Image, detections: list[dict], prompts: list[str],
                 max_width: int = 1920) -> Image.Image:
    """Colour each mask and outline its box. A detection is a dict with
    prompt, score, box [x0, y0, x1, y1] in frame pixels and mask (bool array for that box)."""
    base = np.asarray(image.convert("RGB")).astype(np.float32)
    for det in detections:
        colour = np.array(COLOURS[prompts.index(det["prompt"]) % len(COLOURS)], np.float32)
        x0, y0 = int(det["box"][0]), int(det["box"][1])
        mask = det.get("mask")
        if mask is None or mask.size == 0:
            continue
        h, w = mask.shape
        region = base[y0:y0 + h, x0:x0 + w]
        m = mask[: region.shape[0], : region.shape[1]]
        region[m] = region[m] * 0.45 + colour * 0.55
    out = Image.fromarray(base.clip(0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(out)
    width = max(2, out.width // 640)
    for det in detections:
        colour = COLOURS[prompts.index(det["prompt"]) % len(COLOURS)]
        draw.rectangle([float(v) for v in det["box"]], outline=colour, width=width)
    if out.width > max_width:
        out = out.resize((max_width, round(out.height * max_width / out.width)))
    return out


# --- S3: tile masks -> frame masks, duplicates at tile edges (D23) ---
# A detection is a dict: prompt, score, box [x0, y0, x1, y1] in frame pixels (x1, y1 exclusive),
# mask (bool array the size of the box), region (the tile it came from, frame pixels).

EDGE_PX = 2  # a mask this close to an inner tile edge counts as cut off by it


def from_region(mask: np.ndarray, score: float, prompt: str,
                region: tuple[int, int, int, int]) -> dict | None:
    """One SAM mask over a whole region (tile or frame) -> a detection cropped to its tight
    box in frame pixels; None if the mask is empty."""
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    rx, ry = region[0], region[1]
    return {"prompt": prompt, "score": float(score), "region": tuple(region),
            "box": [x0 + rx, y0 + ry, x1 + rx, y1 + ry],
            "mask": np.ascontiguousarray(mask[y0:y1, x0:x1], dtype=bool)}


def area(det: dict) -> int:
    return int(det["mask"].sum())


def intersection(a: dict, b: dict) -> int:
    """Pixels two detections share."""
    x0, y0 = max(a["box"][0], b["box"][0]), max(a["box"][1], b["box"][1])
    x1, y1 = min(a["box"][2], b["box"][2]), min(a["box"][3], b["box"][3])
    if x0 >= x1 or y0 >= y1:
        return 0
    ma = a["mask"][y0 - a["box"][1]:y1 - a["box"][1], x0 - a["box"][0]:x1 - a["box"][0]]
    mb = b["mask"][y0 - b["box"][1]:y1 - b["box"][1], x0 - b["box"][0]:x1 - b["box"][0]]
    return int((ma & mb).sum())


def area_in(det: dict, region) -> int:
    """Pixels of a detection inside a region (x0, y0, x1, y1), frame pixels."""
    x0, y0 = max(det["box"][0], region[0]), max(det["box"][1], region[1])
    x1, y1 = min(det["box"][2], region[2]), min(det["box"][3], region[3])
    if x0 >= x1 or y0 >= y1:
        return 0
    return int(det["mask"][y0 - det["box"][1]:y1 - det["box"][1], x0 - det["box"][0]:x1 - det["box"][0]].sum())


def relook_region(det: dict, width: int, height: int, tile: int, grow: float = 1.5) -> tuple[int, int, int, int]:
    """D23b: the square region a mask cut at a tile seam is looked at again in: the tile size, or `grow` × the
    mask's longer side if bigger, never bigger than the frame's shorter side. On an axis where the mask was cut
    on one side only, its uncut edge sits a tenth of the region in from the region's edge, so the room is on
    the cut side, where the object goes on; otherwise it is centred. Moved inside the frame."""
    x0, y0, x1, y1 = det["box"]
    rx0, ry0, rx1, ry1 = det["region"]
    side = min(max(tile, round(grow * max(x1 - x0, y1 - y0))), width, height)
    pad = side // 10

    def start(lo, hi, rlo, rhi, length):
        low = rlo > 0 and lo - rlo <= EDGE_PX            # cut by the tile's low edge (not the frame's)
        high = rhi < length and rhi - hi <= EDGE_PX
        s = hi + pad - side if low and not high else lo - pad if high and not low else (lo + hi - side) / 2
        return int(min(max(0, s), length - side))

    sx, sy = start(x0, x1, rx0, rx1, width), start(y0, y1, ry0, ry1, height)
    return (sx, sy, sx + side, sy + side)


def seam_lines(width: int, height: int, tile: int, overlap: float) -> tuple[list[int], list[int]]:
    """The inner tile edges of a frame: x of every vertical one, y of every horizontal one."""
    grid = tile_grid(width, height, tile, overlap)
    xs = sorted({e for r in grid for e in (r[0], r[2])} - {0, width})
    ys = sorted({e for r in grid for e in (r[1], r[3])} - {0, height})
    return xs, ys


SEAM_SHARE = 0.4   # D23e: a mask outline this share of the mask's height (width) straight on a seam line is cut


def seam_edge(det: dict, xs: list[int], ys: list[int], share: float = SEAM_SHARE) -> int:
    """D23e (Nick 2026-12-08, still straight lines): the most outline pixels the mask has lying exactly on one inner
    tile edge, inside the mask or at its box edge, when that is at least `share` of the mask's extent along that
    edge (and 12 px); else 0. Unlike touches_inner_edge it also sees a cut piece that a merge or a re-look unioned
    with a smaller piece past the seam: the box goes on past the line, but the outline still runs straight on it."""
    x0, y0, x1, y1 = det["box"]
    m = np.pad(np.asarray(det["mask"], bool), 1)
    rows, cols = int(m.any(1).sum()), int(m.any(0).sum())
    best = 0
    for X in xs:
        c = X - x0 + 1                          # padded column of frame x = X
        if 1 <= c < m.shape[1]:
            n = int((m[:, c - 1] ^ m[:, c]).sum())
            best = max(best, n if n >= max(12, share * rows) else 0)
    for Y in ys:
        r = Y - y0 + 1
        if 1 <= r < m.shape[0]:
            n = int((m[r - 1] ^ m[r]).sum())
            best = max(best, n if n >= max(12, share * cols) else 0)
    return best


def past_cut_box(det: dict, xs: list[int], ys: list[int]) -> list[int]:
    """D23e: the box prompt for a cut mask: its box, pushed on each side that ends on a seam line out to the mask's
    longer side (the object goes on past the cut; urchins are about round). A straight line inside the box (a
    piece past the seam is already joined) leaves the box as it is."""
    x0, y0, x1, y1 = det["box"]
    side = max(x1 - x0, y1 - y0)
    near = lambda v, lines: any(abs(v - L) <= EDGE_PX for L in lines)
    if near(x1, xs):
        x1 = max(x1, x0 + side)
    elif near(x0, xs):
        x0 = min(x0, x1 - side)
    if near(y1, ys):
        y1 = max(y1, y0 + side)
    elif near(y0, ys):
        y0 = min(y0, y1 - side)
    return [x0, y0, x1, y1]


def iou(a: dict, b: dict) -> float:
    i = intersection(a, b)
    return i / (area(a) + area(b) - i) if i else 0.0


def touches_inner_edge(det: dict, width: int, height: int) -> bool:
    """True if the mask reaches an edge of its tile that is not an edge of the frame."""
    rx0, ry0, rx1, ry1 = det["region"]
    x0, y0, x1, y1 = det["box"]
    return ((rx0 > 0 and x0 - rx0 <= EDGE_PX) or (ry0 > 0 and y0 - ry0 <= EDGE_PX)
            or (rx1 < width and rx1 - x1 <= EDGE_PX) or (ry1 < height and ry1 - y1 <= EDGE_PX))


def remove_duplicates(dets: list[dict], width: int, height: int,
                      iou_above: float = 0.5, cover: float = 0.5) -> list[dict]:
    """D23, per prompt: (1) a mask cut off by an inner tile edge is merged into a mask of the
    same prompt from another tile, at least as big, that covers at least `cover` of it: the
    pieces are unioned (an object wider than the tile overlap is cut in both tiles, and each
    tile holds only part of it, QE PR 21), smallest first. (2) Then of masks with IoU above
    `iou_above` the higher score stays. Returns the kept detections, highest score first."""
    kept: list[dict] = []
    for prompt in dict.fromkeys(d["prompt"] for d in dets):
        mine = [d for d in dets if d["prompt"] == prompt]
        dropped: set[int] = set()
        order = sorted(range(len(mine)), key=lambda i: area(mine[i]))
        for i in order:
            a = mine[i]
            if not touches_inner_edge(a, width, height):
                continue
            need = cover * area(a)
            for j, b in enumerate(mine):
                if (j != i and j not in dropped and b["region"] != a["region"]
                        and area(b) >= area(a) and intersection(a, b) >= need):
                    merged = union_by_prompt([b, a])[0]
                    mine[j] = {**merged, "score": b["score"]}
                    dropped.add(i)
                    break
        left = sorted((d for i, d in enumerate(mine) if i not in dropped),
                      key=lambda d: -d["score"])
        out: list[dict] = []
        for d in left:
            if all(iou(d, k) <= iou_above for k in out):
                out.append(d)
        kept += out
    return sorted(kept, key=lambda d: -d["score"])


def union_by_prompt(dets: list[dict]) -> list[dict]:
    """Area classes (rock, kelp): an area cut into pieces by tiles is one area, so all masks
    of one prompt become one mask with the best score. Prompts stay apart in sam_raw; the
    class map unions them later (D22 rule 2)."""
    out = []
    for prompt in dict.fromkeys(d["prompt"] for d in dets):
        mine = [d for d in dets if d["prompt"] == prompt]
        x0 = min(d["box"][0] for d in mine)
        y0 = min(d["box"][1] for d in mine)
        x1 = max(d["box"][2] for d in mine)
        y1 = max(d["box"][3] for d in mine)
        mask = np.zeros((y1 - y0, x1 - x0), bool)
        for d in mine:
            bx0, by0, bx1, by1 = d["box"]
            mask[by0 - y0:by1 - y0, bx0 - x0:bx1 - x0] |= d["mask"]
        out.append({"prompt": prompt, "score": max(d["score"] for d in mine),
                    "box": [x0, y0, x1, y1], "mask": mask, "region": mine[0]["region"]})
    return out
