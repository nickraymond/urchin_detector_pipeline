"""UI review 1 (Nick, 2026-12-08): Train new shows the difference between object detection and instance segmentation
on one of the project's own frames, zoomed in on a few clear animals: once with boxes, once with outlines filled.
Read at request time from the project's newest dataset version on this computer; never written to the repo (SPEC: no
real frames in git). None when the project has no frame with outlines."""

from __future__ import annotations

import io
from pathlib import Path

from PIL import Image, ImageDraw

from app.datasets import loaders, versions

OUT_W, OUT_H = 480, 288                       # 5:3, the tile's picture
COLOURS = {"urchin": "#e0218a", "sea star": "#7c3aed", "fish": "#0f9f8c", "kelp": "#f59e0b"}   # STYLE_GUIDE §1
OTHER = ("#1e3a8a", "#3b1f6b", "#0f9f8c", "#f59e0b", "#c026d3")


def colour(name: str, cid: int) -> str:
    n = name.lower()
    return next((c for k, c in COLOURS.items() if k in n), OTHER[cid % len(OTHER)])


def _crop(sample: dict) -> tuple[float, float, float, float] | None:
    """A 5:3 window around the biggest animal and its close neighbours, so they fill the picture."""
    boxes = sorted(sample["boxes"], key=lambda b: -b[3] * b[4])
    if not boxes:
        return None
    _, x, y, w, h = boxes[0]
    reach = 2.0 * max(w, h)
    cx, cy = x + w / 2, y + h / 2
    near = [b for b in boxes if abs(b[1] + b[3] / 2 - cx) < reach and abs(b[2] + b[4] / 2 - cy) < reach][:6]
    x0 = min(b[1] for b in near)
    x1 = max(b[1] + b[3] for b in near)
    big = max(w, h)
    cw = min(max((x1 - x0) * 1.15, 1.8 * big), 2.2 * big)       # close up: the biggest fills about half the width
    ch = max(cw * OUT_H / OUT_W, h * 1.3)
    cw = ch * OUT_W / OUT_H
    W, H = sample["width"], sample["height"]
    cw, ch = min(cw, W), min(ch, H)
    # the middle of the close animals (review: centring on the biggest cut its neighbours in half), kept so that the
    # biggest one stays whole in the picture
    mx = sum(b[1] + b[3] / 2 for b in near) / len(near)
    my = sum(b[2] + b[4] / 2 for b in near) / len(near)
    mx = min(max(mx, x + w - cw / 2), x + cw / 2)
    my = min(max(my, y + h - ch / 2), y + ch / 2)
    left, top = min(max(0, mx - cw / 2), W - cw), min(max(0, my - ch / 2), H - ch)
    return left, top, left + cw, top + ch


def pick(folder: Path) -> dict | None:
    """The frame to show: the most kinds of animal, then the biggest animal (clear, close up)."""
    vs = versions.list_versions(folder)
    if not vs:
        return None
    manifest = vs[-1]
    classes = loaders.object_classes(manifest)
    names = {c["id"]: c["name"] for c in classes}
    best, key = None, None
    for split in ("train", "valid", "test"):
        try:
            got = loaders.detector_samples(folder, manifest["number"], split, [c["id"] for c in classes], outlines=True)
        except loaders.DatasetError:
            continue
        for s in got["samples"]:
            if not s["boxes"] or not any(s.get("polygons") or []):
                continue
            k = (len({b[0] for b in s["boxes"]}), max(b[3] * b[4] for b in s["boxes"]) / (s["width"] * s["height"]))
            if key is None or k > key:
                best, key = s, k
    if best is None:
        return None
    return {**best, "names": names, "crop": _crop(best)}


def render(frame: dict, kind: str) -> bytes:
    """The cropped frame as a JPEG, with boxes (kind "boxes") or filled outlines (kind "outlines")."""
    left, top, right, bottom = frame["crop"]
    sx, sy = OUT_W / (right - left), OUT_H / (bottom - top)
    im = Image.open(frame["image"]).convert("RGB").crop((round(left), round(top), round(right), round(bottom)))
    im = im.resize((OUT_W, OUT_H), Image.LANCZOS)
    over = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(over)
    for (cid, x, y, w, h), polys in zip(frame["boxes"], frame.get("polygons") or [[]] * len(frame["boxes"]), strict=False):
        rgb = tuple(int(colour(frame["names"].get(cid, ""), cid)[i:i + 2], 16) for i in (1, 3, 5))
        if kind == "boxes" or not polys:
            d.rectangle([(x - left) * sx, (y - top) * sy, (x + w - left) * sx, (y + h - top) * sy],
                        outline=(*rgb, 255), width=3)
            continue
        for p in (q for q in polys if isinstance(q, list)):
            pts = [((p[i] - left) * sx, (p[i + 1] - top) * sy) for i in range(0, len(p) - 1, 2)]
            if len(pts) >= 3:
                d.polygon(pts, fill=(*rgb, 70), outline=(*rgb, 255), width=3)
    im = Image.alpha_composite(im.convert("RGBA"), over).convert("RGB")
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=88)
    return buf.getvalue()


def legend(frame: dict) -> list[dict]:
    """The classes in the picture: name and colour, for the chips under the tiles."""
    ids = sorted({b[0] for b in frame["boxes"]})
    return [{"name": frame["names"].get(i, str(i)), "colour": colour(frame["names"].get(i, ""), i)} for i in ids]
