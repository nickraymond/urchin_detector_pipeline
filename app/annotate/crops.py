"""One crop per camera (D199; Nick, 2026-12-20: "add the crop to the source images ... since that should cut down
compute"): the part of a fixed camera's picture where OWL and SAM look. The stills stay whole; only what the models
are given is cut, and their boxes and masks are saved in whole-picture pixels as before.

<data folder>/crops.json: {"<customer id>/<camera id>": [{"from", "name", "box": [x0, y0, x1, y1] fractions}, ...]},
oldest first. It belongs to the camera, not to a project, so the next round's project has it too. A camera gets turned
or moved to another place (CAM_0003 looked at urchins, then at ships, and was turned on Dec 12), so each crop counts
for the stills captured at or after its `from`, until the next one's; stills before the first are looked at whole. A
camera is known for stills Import fetched (nereus_media); any other still is looked at whole.

A still can have its own crop too (D203; Nick, 2026-12-21: "a crop option before you label ... one at a time or apply
the same crop to many images"): <project>/crops.json {"stills": {"<still>": box}}, set on the phone app's Crop step for
one still or for every kept still at once. A still's own crop wins over its camera's; [0, 0, 1, 1] there means the
whole picture, even when its camera has a crop."""

from __future__ import annotations

import json
import math
import sqlite3
import threading
from pathlib import Path

from app.project import write_json_atomic
from app.stages import nereus_media

FILE = "crops.json"
WHOLE = [0.0, 0.0, 1.0, 1.0]
MIN_SIDE = 0.05      # of the picture: a smaller crop is a slip of the finger
RECENT = 40          # the newest stills: the first crop offered is made from them
MARGIN = 0.05        # of the picture's height, round the masks so far, for the first crop offered
_lock = threading.Lock()


def data_dir(folder: Path) -> Path:
    """The data folder of a project folder (<data>/projects/<name>)."""
    return Path(folder).parent.parent


def read(data: Path) -> dict[str, list[dict]]:
    """A missing file is no crop. A damaged one raises: the models must not quietly go back to whole pictures."""
    p = Path(data) / FILE
    if not p.is_file():
        return {}
    try:
        d = json.loads(p.read_text())
        return {str(k): sorted(({"from": str(e["from"]), "name": str(e["name"]), "box": checked(e["box"])} for e in v),
                               key=lambda e: e["from"]) for k, v in d.items()}
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        raise ValueError(f"{p} cannot be read ({e}). Move it aside and set the crop again.") from e


def checked(box) -> list[float]:
    """The box inside the picture, or ValueError."""
    if not all(math.isfinite(float(v)) for v in box):
        raise ValueError("The crop is not a box.")
    x0, y0, x1, y1 = (min(1.0, max(0.0, float(v))) for v in box)
    if not (x1 - x0 >= MIN_SIDE and y1 - y0 >= MIN_SIDE):
        raise ValueError("The crop is too small.")
    return [round(v, 5) for v in (x0, y0, x1, y1)]


def save(data: Path, camera: str, name: str, box: list[float] | None, first: str, last: str) -> None:
    """Set a camera's crop for the stills captured from `first` on; None = the whole picture. It replaces what was
    set for the same stretch of stills (`first` to `last`, the newest the person was shown)."""
    box = checked(box) if box is not None else list(WHOLE)
    with _lock:
        d = read(data)
        d[camera] = [e for e in d.get(camera, []) if not first <= e["from"] <= last]
        d[camera].append({"from": first, "name": name, "box": box})
        write_json_atomic(Path(data) / FILE, d)


def at_time(entries: list[dict], at: str) -> list[float] | None:
    """The crop for a still captured `at`; None = the whole picture."""
    box = None
    for e in entries:
        if at and e["from"] <= at:
            box = e["box"]
    return None if box == WHOLE else box


def cameras(folder: Path, files: list[str]) -> dict[str, tuple[str, str, str]]:
    """{still: (camera, its name, captured at)} for the stills whose camera is known."""
    conn = sqlite3.connect(f"file:{Path(folder) / 'state.sqlite'}?mode=ro", uri=True)
    try:
        src = dict(conn.execute("SELECT file, video FROM frames"))
    finally:
        conn.close()
    out = {}
    for f in files:
        cam = nereus_media.camera(src[f]) if src.get(f) else None
        if cam:
            out[f] = cam
    return out


def read_stills(folder: Path) -> dict[str, list[float]]:
    """{still: its own crop} of a project (D203). A damaged file raises, as read does."""
    p = Path(folder) / FILE
    if not p.is_file():
        return {}
    try:
        return {str(k): checked(v) for k, v in json.loads(p.read_text()).get("stills", {}).items()}
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        raise ValueError(f"{p} cannot be read ({e}). Move it aside and set the crop again.") from e


def save_stills(folder: Path, files: list[str], box: list[float] | None) -> None:
    """Give these stills their own crop (None = the whole picture, whatever their camera's crop is)."""
    box = checked(box) if box is not None else list(WHOLE)
    with _lock:
        d = read_stills(folder)
        d.update({f: box for f in files})
        write_json_atomic(Path(folder) / FILE, {"stills": d})


def for_files(folder: Path, files: list[str]) -> dict[str, list[float]]:
    """{still: its crop}: its own (D203), else its camera's; a still looked at whole is not in it."""
    own = read_stills(folder)
    saved = read(data_dir(folder))
    out = {f: at_time(saved.get(cam, []), at) for f, (cam, _, at) in cameras(folder, files).items()} if saved else {}
    out.update({f: (None if own[f] == WHOLE else own[f]) for f in files if f in own})
    return {f: box for f, box in out.items() if box}


def covers(seen: list[float] | None, now: list[float] | None) -> bool:
    """Whether a look at `seen` (None = the whole picture) holds everything the crop `now` asks for. A smaller crop
    never makes old results stale; a larger one does."""
    if seen is None:
        return True
    now = now or WHOLE
    return seen[0] <= now[0] and seen[1] <= now[1] and seen[2] >= now[2] and seen[3] >= now[3]


def pixels(box: list[float], width: int, height: int) -> tuple[int, int, int, int]:
    return (math.floor(box[0] * width), math.floor(box[1] * height),
            min(width, math.ceil(box[2] * width)), min(height, math.ceil(box[3] * height)))


def grown(px: tuple[int, int, int, int], side: int, width: int, height: int) -> tuple[int, int, int, int]:
    """The crop, at least `side` px each way where the picture allows. SAM squeezes what it is given into a square, so
    a low, wide crop would be stretched; a full tile round it costs the same."""
    def grow(a, b, limit):
        need = min(side, limit)
        if b - a >= need:
            return a, b
        a = max(0, min(limit - need, (a + b - need) // 2))
        return a, a + need
    (x0, x1), (y0, y1) = grow(px[0], px[2], width), grow(px[1], px[3], height)
    return x0, y0, x1, y1


def out_of(boxes: list, px: tuple[int, int, int, int], width: int, height: int) -> list:
    """Boxes [prompt, score, fractions of the crop] -> fractions of the whole picture."""
    x0, y0, x1, y1 = px
    w, h = x1 - x0, y1 - y0
    return [[p, s, [round((x0 + b[0] * w) / width, 5), round((y0 + b[1] * h) / height, 5),
                    round((x0 + b[2] * w) / width, 5), round((y0 + b[3] * h) / height, 5)]] for p, s, b in boxes]


def into(boxes: list, px: tuple[int, int, int, int], width: int, height: int) -> list:
    """Boxes in fractions of the whole picture -> fractions of the crop; a box whose centre is outside is dropped,
    one that sticks out is cut at the edge."""
    x0, y0, x1, y1 = px
    w, h = x1 - x0, y1 - y0
    out = []
    for p, s, b in boxes:
        a = [(b[0] * width - x0) / w, (b[1] * height - y0) / h, (b[2] * width - x0) / w, (b[3] * height - y0) / h]
        if 0 <= (a[0] + a[2]) / 2 < 1 and 0 <= (a[1] + a[3]) / 2 < 1:
            out.append([p, s, [min(1.0, max(0.0, v)) for v in a]])
    return out


def since(folder: Path, conn: sqlite3.Connection, stills: list[tuple[str, str]], box: list[float]) -> str:
    """From when a crop counts (QE PR 336: not only the newest stills): `stills` = [(captured at, file)] oldest first;
    back from the newest, as long as every object mask not removed is centred inside `box`, and only over stills SAM has
    labelled. The first still with one outside is from before the camera was turned or moved (CAM_0003 on
    Dec 12), so the crop starts after it."""
    from app.review import state
    from app.sam import results
    first = stills[-1][0]
    for at, f in reversed(stills):
        try:
            data = results.read(folder, f)
        except ValueError:
            data = None
        if not data or not data.get("width"):      # QE PR 336: no SAM results, no evidence: stop here
            return first
        rows = state.mask_rows(conn, f)
        for u in data["units"].values():
            for m in u["masks"] if u.get("kind") == "object" else []:
                b = m["box"]
                cx, cy = (b[0] + b[2]) / 2 / data["width"], (b[1] + b[3]) / 2 / data["height"]
                if not (rows.get(m["mask_id"]) or {}).get("deleted") and \
                        not (box[0] <= cx <= box[2] and box[1] <= cy <= box[3]):
                    return first
        first = at
    return first


def example(folder: Path, conn: sqlite3.Connection, files: list[str]) -> tuple[str, list[float]]:
    """(the still with the most masks, the first crop to offer), from these stills: the crop holds every object mask not removed, plus MARGIN; the whole picture when there are none."""
    from app.review import state
    from app.sam import results
    best, most, x0, y0, x1, y1 = files[-1], 0, 1.0, 1.0, 0.0, 0.0
    for f in files:
        try:
            data = results.read(folder, f)
        except ValueError:
            continue
        if not data or not data.get("width"):
            continue
        rows = state.mask_rows(conn, f)
        bs = [m["box"] for u in data["units"].values() if u.get("kind") == "object" for m in u["masks"]
              if not (rows.get(m["mask_id"]) or {}).get("deleted")]
        if len(bs) > most:
            best, most = f, len(bs)
        for b in bs:
            x0, y0 = min(x0, b[0] / data["width"]), min(y0, b[1] / data["height"])
            x1, y1 = max(x1, b[2] / data["width"]), max(y1, b[3] / data["height"])
    if not most:
        return best, list(WHOLE)
    return best, checked([x0 - MARGIN, y0 - MARGIN, x1 + MARGIN, y1 + MARGIN])


def picture(folder: Path, path: Path, box: list[float] | None, full: bool, size: int) -> bytes:
    """A JPEG of a still for the phone (D203): the part inside its crop, or (`full`) the whole picture with the part
    outside the crop greyed a little and the crop outlined. `size` px on the longer side. Kept in
    <project>/cache/crop_pictures/, by still, crop, view and size."""
    import hashlib
    import io

    from PIL import Image, ImageDraw

    from app import images
    key = hashlib.sha256(json.dumps([path.name, path.stat().st_mtime_ns, box, full, size]).encode()).hexdigest()[:20]
    cache = Path(folder) / "cache" / "crop_pictures" / f"{key}.jpg"
    if cache.is_file():
        return cache.read_bytes()
    im = images.open_upright(path).convert("RGB")
    w, h = im.size
    px = pixels(box or WHOLE, w, h)
    if not full and box:
        im = im.crop(px)
    im.thumbnail((size, size))
    if full and box:
        s = im.size[0] / w
        x0, y0, x1, y1 = (round(v * s) for v in px)
        grey = Image.new("RGB", im.size, (128, 128, 134))
        keep = Image.new("L", im.size, 110)                    # outside: 43 % grey over the picture
        ImageDraw.Draw(keep).rectangle([x0, y0, x1 - 1, y1 - 1], fill=0)
        im = Image.composite(grey, im, keep)
        ImageDraw.Draw(im).rectangle([x0, y0, x1 - 1, y1 - 1], outline=(192, 38, 211), width=max(1, size // 300))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=85)
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_name(f".{cache.name}.tmp")
    tmp.write_bytes(buf.getvalue())
    tmp.replace(cache)
    return buf.getvalue()
