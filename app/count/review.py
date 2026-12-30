"""Animals in video (D231; Nick approved the pages 2026-12-29 11:51 PM and 2026-12-30 9:35 AM PT): one 20 s clip of every
video that validates or tests, its animals one by one, and what a person said about each.

The animals are the masks SAM drew on the clip's stills, followed through every frame (animals.py); no model runs here.
An animal is named by its masks, "<mask id>:<still>": an answer holds for the animal that has the mask, also after
Clean up took other masks off. Nothing here changes a mask, a still or a dataset.

<project>/animals/
  <clip>.mp4, .npy, .json   the clip as the page plays it, the camera's motion into each frame, and {"id", "video", "part",
                            "start", "fps", "frames", "times", "size"}; made by review_worker, the .json last
  answers.jsonl             one line per answer, only ever added to; {"undo": id} takes a line back

An answer line: {"id", "clip", "what", ...} with what = one of ANSWERS or "same" (+ "key", "keys", "as", "as_keys"), "missed" (+ "class",
"frame", "box": an animal no mask shows) or "done" (+ "class": nothing of that class is missing any more)."""

from __future__ import annotations

import json
import os
import subprocess
import threading
import uuid
from bisect import bisect_left
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from app import sidecars
from app.annotate import spotcheck, usefor
from app.count import animals
from app.sam import classes, results
from app.stages import ingest

DIR, LOG = "animals", "answers.jsonl"
PARTS = ("valid", "test")
ANSWERS = {"yes": "yes", "partial": "yes", "no": "no", "cant": "leave", "merged": "leave"}     # as animals.settle reads them
GREY = "#6b6b70"
_LOCK = threading.Lock()


def home(folder: Path) -> Path:
    return Path(folder) / DIR


def clock(t: float) -> str:
    return f"{int(t) // 60}:{int(t) % 60:02d}"


# --- The clips -------------------------------------------------------------------------------------------------------

def spans(mark: dict, length: float) -> dict[str, list[tuple[float, float]]]:
    """{"valid" / "test": the stretches of a video used for it}."""
    if mark["use"] in PARTS:
        return {mark["use"]: [(0.0, length)]}
    out: dict[str, list[tuple[float, float]]] = {}
    for x, y, p in mark.get("cut") or []:
        if p in PARTS and min(y, length) > x:
            out.setdefault(p, []).append((x, min(y, length)))
    return out


def wanted(folder: Path, conn, files: list[str], found: list[dict]) -> list[dict]:
    """The clips a project needs: per labeled video and part, {"video", "part", "spans", "start", "seconds"}, the stretch
    with the most animals a still. `found` = spotcheck.masks of `files`."""
    marks = usefor.read(folder)["videos"]
    count: dict[str, int] = {}
    for m in found:
        count[m["file"]] = count.get(m["file"], 0) + 1
    keep, stills = set(files), {}
    for f, src, ms in conn.execute("SELECT file, video, timestamp_ms FROM frames WHERE timestamp_ms IS NOT NULL"):
        if f in keep and src in marks and results.raw_path(folder, f).is_file():
            stills.setdefault(src, []).append((ms / 1000, count.get(f, 0)))
    out = []
    for v in ingest.added(conn):
        for part, where in spans(marks.get(v["path"], {"use": "off"}), float(v["duration_s"] or 0)).items():
            best = None
            for a, b in where:
                here = [(t - a, n) for t, n in stills.get(v["path"], ()) if a <= t < b]
                if here:
                    start = animals.stretch(here, b - a)
                    inside = [n for t, n in here if start <= t <= start + animals.SECONDS]
                    mean = sum(inside) / max(1, len(inside))
                    if best is None or mean > best[0]:
                        best = (mean, a + start, min(animals.SECONDS, b - a - start))
            if best:
                out.append({"video": v["path"], "code": v["path_code"], "fps": v["fps"], "part": part, "spans": where,
                            "start": best[1], "seconds": best[2]})
    return out


def clips(folder: Path) -> list[dict]:
    """The clips made so far."""
    out = []
    for p in sorted(sidecars.real(home(folder).glob("*.json"))):
        try:
            out.append(json.loads(p.read_text()))
        except (OSError, ValueError):                        # half a disk copy: made again
            continue
    return [c for c in out if "times" in c and _whole(home(folder) / c["id"], c["frames"])]


def _whole(at: Path, frames: int) -> bool:
    """The clip's other two files are there, the motion (6 numbers a frame) not cut short; else the clip is made again."""
    try:
        return at.with_suffix(".mp4").stat().st_size > 0 and at.with_suffix(".npy").stat().st_size >= 48 * frames
    except OSError:
        return False


def end(clip: dict) -> float:
    """Where a clip ends in its video, s."""
    return clip["times"][-1] + 1 / clip["fps"]


def frame_at(clip: dict, t: float) -> int:
    """The clip's frame nearest to a moment of the video: a phone does not film at an even pace, so by the frames' own times."""
    times = clip["times"]
    i = min(len(times) - 1, bisect_left(times, t))
    return i - 1 if i and t - times[i - 1] <= times[i] - t else i


def current(want: list[dict], made: list[dict], lines: list[dict]) -> tuple[list[dict], list[dict]]:
    """(the clips to review, in the videos' order; what still has to be made). A clip with an answer stays the video's
    clip while it lies in the part's stretches, wherever the most animals are now."""
    used, ready, missing = {x["clip"] for x in lines}, [], []
    for w in want:
        mine = [c for c in made if c["video"] == w["video"]
                and any(a - .01 <= c["start"] and end(c) <= b + .5 for a, b in w["spans"])]
        got = next((c for c in mine if c["id"] in used), None) or next((c for c in mine if abs(c["start"] - w["start"]) < .01), None)
        if got:
            ready.append({**got, "part": w["part"]})
        else:
            missing.append(w)
    return ready, missing


def make(folder: Path, w: dict) -> dict:
    """Read one clip from its video: the motion, and an H.264 copy with exactly the same frames, so frame i on the page is
    frame i of the motion."""
    out = home(folder)
    out.mkdir(exist_ok=True)
    cid = f"{w['code']}_{round(1000 * w['start']):08d}"
    fps = float(w["fps"] or 0) or 30.0
    camera, motions, times, proc, size, tmp = animals.Camera(), [], [], None, None, out / f"{cid}.tmp.mp4"
    try:
        for t, f in animals.frames(Path(w["video"]), w["start"], w["seconds"]):
            if proc is None:
                size = [f.shape[1], f.shape[0]]
                proc = subprocess.Popen(
                    ["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{size[0]}x{size[1]}",
                     "-r", f"{fps:.6f}", "-i", "-", "-an", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-c:v", "libx264",
                     "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-g", str(max(1, round(fps / 2))),
                     "-movflags", "+faststart", str(tmp)], stdin=subprocess.PIPE, stderr=subprocess.PIPE)
            motions.append(camera.step(f))
            times.append(round(t, 4))
            try:
                proc.stdin.write(f.tobytes())
            except BrokenPipeError:
                break
        _, err = proc.communicate()
        if proc.returncode:
            raise animals.ClipError(f"{Path(w['video']).name}: {err.decode(errors='replace').strip()[-300:]}")
        proc = None
        with open(out / f"{cid}.npy", "wb") as f:
            np.save(f, np.array(motions))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, out / f"{cid}.mp4")
    finally:
        if proc is not None:
            proc.kill()
            proc.communicate()
        tmp.unlink(missing_ok=True)
    clip = {"id": cid, "video": w["video"], "part": w["part"], "start": w["start"], "fps": fps, "frames": len(motions),
            "times": times, "size": size}
    part = out / f"{cid}.tmp"
    part.write_text(json.dumps(clip))
    os.replace(part, out / f"{cid}.json")
    return clip


# --- The animals of a clip -------------------------------------------------------------------------------------------

def outline(mask: dict) -> list[list[float]]:
    """A mask's outline as places in its box (0 to 1)."""
    x0, y0, x1, y1 = mask["box"]
    if x1 <= x0 or y1 <= y0 or not mask.get("rle", {}).get("counts"):
        return []
    sub = results.decode_box(mask["rle"], [x0, y0, x1, y1]).astype(np.uint8)
    found = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    if not found:
        return []
    line = cv2.approxPolyDP(max(found, key=cv2.contourArea), .008 * max(sub.shape), True).reshape(-1, 2)
    return [[round(float(x) / sub.shape[1], 3), round(float(y) / sub.shape[0], 3)] for x, y in line]


def load(folder: Path, conn, clip: dict, found: list[dict], class_list: list[dict]) -> dict:
    """{"motions", "names": the classes, "animals": animals.follow's, each with "name", "colour", "keys" {frame: its mask
    there}, "shapes" {frame: outline} and "best", the frame of its best mask}. `found` = spotcheck.masks."""
    motions, (w, h) = list(np.load(home(folder) / f"{clip['id']}.npy")), clip["size"]
    at = {f: ms / 1000 for f, ms in conn.execute("SELECT file, timestamp_ms FROM frames WHERE video = ? AND timestamp_ms IS NOT NULL",
                                                 (clip["video"],))}
    mine: dict[str, dict[int, dict]] = {}
    for m in found:
        if m["file"] in at and clip["start"] - .5 / clip["fps"] <= at[m["file"]] < end(clip):
            mine.setdefault(m["file"], {})[m["mask"]] = m
    names = sorted({m["name"] for ms in mine.values() for m in ms.values()})
    names += sorted({x["class"] for x in answers(folder) if x["clip"] == clip["id"] and "class" in x} - set(names))   # its masks went
    if not names and found:                                  # no animal seen: still asked if one was missed, of the usual class
        names = [Counter(m["name"] for m in found).most_common(1)[0][0]]
    looks, source = {}, {}
    for f in sorted(mine, key=at.get):
        raw = results.read(folder, f)
        i = frame_at(clip, at[f])
        sx, sy = w / raw["width"], h / raw["height"]
        for m in (m for u in raw["units"].values() for m in u.get("masks", []) if m["mask_id"] in mine[f]):
            c = names.index(mine[f][m["mask_id"]]["name"])
            box = [round(float(v), 1) for v in np.array(m["box"], float) * [sx, sy, sx, sy]]
            looks.setdefault(i, []).append([*box, float(m.get("score") or 1), c])         # drawn by hand: no score
            source[i, c, *box] = (f, m)
    colour = {k: classes.colour(c["id"], class_list) for c in class_list for k in (c.get("sam_group"), c["name"]) if k}
    out = []
    for a in animals.follow(looks, motions, (w, h)):
        src = {i: source[i, a["class"], *b] for i, b in a["marks"].items()}
        best = max(src, key=lambda i: (src[i][1].get("score") or 0, -i))
        out.append({**a, "name": names[a["class"]], "colour": colour.get(names[a["class"]], GREY),
                    "keys": {i: f"{m['mask_id']}:{f}" for i, (f, m) in src.items()}, "best": best,
                    "sam": src[best][1].get("score"), "shapes": {i: outline(m) for i, (f, m) in src.items()}})
    return {"motions": motions, "names": names, "colours": {n: colour.get(n, GREY) for n in names}, "animals": out}


# --- The answers -----------------------------------------------------------------------------------------------------

def answers(folder: Path) -> list[dict]:
    """The lines that stand, oldest first. A line cut short by a power cut is no answer: its animal is asked again."""
    try:
        text = (home(folder) / LOG).read_text(errors="replace")
    except FileNotFoundError:
        return []
    rows = []
    for x in text.splitlines():
        try:
            row = json.loads(x)
        except ValueError:
            continue
        if isinstance(row, dict) and ("undo" in row or {"id", "clip", "what"} <= row.keys()):
            rows.append(row)
    gone = {r["undo"] for r in rows if "undo" in r}
    return [r for r in rows if "undo" not in r and r["id"] not in gone]


def _write(folder: Path, line: dict) -> None:
    with _LOCK, open(home(folder) / LOG, "ab+") as f:
        if f.seek(0, os.SEEK_END):
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":                            # the last line was cut short: this one starts afresh
                f.write(b"\n")
        f.write((json.dumps(line) + "\n").encode())
        f.flush()
        os.fsync(f.fileno())


def add(folder: Path, line: dict) -> str:
    line = {"id": uuid.uuid4().hex[:12], **line}
    _write(folder, line)
    return line["id"]


def undo(folder: Path, line_id: str | None = None) -> dict | None:
    """Take back a line, the newest one without an id; the line, None when there is none."""
    lines = answers(folder)
    last = next((x for x in reversed(lines) if line_id in (None, x["id"])), None)
    if last:
        _write(folder, {"undo": last["id"]})
    return last


def answer(found: list[dict], clip_id: str, key: str, what: str, other: str = "") -> dict:
    """The line for the animal that has the mask `key`; `other` = a mask of the one it is the same as. Every mask of both
    is written down, so the answer holds as long as one of them is left. ValueError without such an animal."""
    owner = {k: a for a in found for k in a["keys"].values()}
    if key not in owner or what not in (*ANSWERS, "same") or what == "same" and owner.get(other) in (None, owner[key]):
        raise ValueError("Reload the page.")
    line = {"clip": clip_id, "key": key, "keys": list(owner[key]["keys"].values()), "what": what}
    return {**line, "as": other, "as_keys": list(owner[other]["keys"].values())} if what == "same" else line


def _held(owner: dict[str, int], key: str, keys: list[str]) -> list[int]:
    """The animals that have a line's masks now, the one with its first mask first: more than one when masks in between
    went and the animal is no longer followed as one."""
    return list(dict.fromkeys(owner[k] for k in (key, *keys) if k in owner))


def _standing(found: list[dict], lines: list[dict]) -> tuple[dict[int, dict], dict[int, int]]:
    """({place of the animal: the newest line that holds for it}, {place: the animal it is the same as})."""
    owner = {k: n for n, a in enumerate(found) for k in a["keys"].values()}
    out: dict[int, dict] = {}
    for x in lines:
        if "key" not in x:
            continue
        others = _held(owner, x["as"], x.get("as_keys", [])) if x["what"] == "same" else []
        for n in _held(owner, x["key"], x.get("keys", [])):
            if x["what"] != "same" or any(k != n for k in others):
                out[n] = x
            elif not others:                                 # the other one has no mask left: asked again
                out.pop(n, None)                             # (followed as one animal by now: the other one's answer is its answer)
    same, first = {}, {}
    for n in sorted(out):
        x = out[n]
        if x["what"] == "same":
            same[n] = next(k for k in _held(owner, x["as"], x.get("as_keys", [])) if k != n)
        elif first.setdefault(x["id"], n) != n:              # one answer, one animal, however it is followed now
            same[n] = first[x["id"]]
    return out, same


def said(found: list[dict], lines: list[dict]) -> dict[int, dict]:
    """{place of the animal: its newest answer}; an answer on any of its masks is its answer."""
    return _standing(found, lines)[0]


def settled(found: list[dict], lines: list[dict]) -> dict[int, object]:
    """The answers as animals.settle takes them."""
    have, same = _standing(found, lines)
    return {n: {"same": same[n]} if n in same else ANSWERS[x["what"]] for n, x in have.items()}


def missed(clip: dict, got: dict, lines: list[dict]) -> tuple[list[dict], dict[int, dict]]:
    """(the animals a person added to a clip, as `animals` has them; {place of an animal: the line that added it before it had
    a mask}). Such an animal is asked no more and is counted once."""
    have, names = said(got["animals"], lines), got["names"]
    size, at, out, masked = tuple(clip["size"]), None, [], {}
    for x in lines:
        if x["what"] != "missed" or x["clip"] != clip["id"] or x["class"] not in names:
            continue
        a = {"id": x["id"], "name": x["class"], "class": names.index(x["class"]), "score": None, "marks": {x["frame"]: x["box"]}}
        new = [n for n, b in enumerate(got["animals"]) if b["class"] == a["class"] and n not in have and n not in masked]
        if new and at is None:
            at = animals.places(got["motions"])
        cx, cy = (x["box"][0] + x["box"][2]) / 2, (x["box"][1] + x["box"][3]) / 2
        near = []
        for n in new:
            b = animals._box(got["animals"][n]["marks"], x["frame"], at, size)
            if b and b[0] <= cx <= b[2] and b[1] <= cy <= b[3]:
                near.append((float(np.hypot((b[0] + b[2]) / 2 - cx, (b[1] + b[3]) / 2 - cy)), n))
        if near:
            masked[min(near)[1]] = x
        else:
            out.append(a)
    return out, masked


def truth(clip: dict, got: dict, lines: list[dict]) -> tuple[list[dict], list[dict]]:
    """(the animals to count in a clip, the ones nobody could name), each {"class": place in got["names"], "marks"}."""
    added, masked = missed(clip, got, lines)
    keep, leave = animals.settle(got["animals"], {**dict.fromkeys(masked, "yes"), **settled(got["animals"], lines)})
    return [*keep.values(), *added], list(leave.values())


def open_steps(clip: dict, got: dict, lines: list[dict]) -> tuple[list[int], list[str]]:
    """(the animals without an answer, the classes nobody looked for missed ones of)."""
    have = {*said(got["animals"], lines), *missed(clip, got, lines)[1]}
    done = {x["class"] for x in lines if x["what"] == "done" and x["clip"] == clip["id"]}
    return [n for n in range(len(got["animals"])) if n not in have], [c for c in got["names"] if c not in done]


def page(clip: dict, got: dict, lines: list[dict]) -> dict:
    """What the page's script needs: every animal's box on every frame it is in view, its outlines, its answer."""
    size, (added, masked) = tuple(clip["size"]), missed(clip, got, lines)
    have = {**dict.fromkeys(masked, {"what": "yes"}), **said(got["animals"], lines)}
    every = {**dict(enumerate(got["animals"])), **{f"+{a['id']}": a for a in added}}
    boxes: dict = {n: {} for n in every}
    for i, here in animals.through(every, got["motions"], size).items():
        for n, b in here.items():
            boxes[n][i] = [round(v) for v in b]
    todo, classes_left = open_steps(clip, got, lines)
    return {"clip": clip["id"], "fps": clip["fps"], "frames": clip["frames"], "size": clip["size"], "name": Path(clip["video"]).stem,
            "todo": todo, "classes": [{"name": c, "colour": got["colours"][c], "done": c not in classes_left} for c in got["names"]],
            "animals": [{"name": a["name"], "colour": a["colour"], "key": a["keys"][a["best"]], "best": a["best"], "sam": a["sam"],
                         "shapes": a["shapes"], "boxes": boxes[n], "what": have.get(n, {}).get("what"),
                         "alone": sum(b["class"] == a["class"] for b in got["animals"]) < 2}
                        for n, a in enumerate(got["animals"])],
            "added": [{"id": a["id"], "name": a["name"], "boxes": boxes[f"+{a['id']}"]} for a in added]}


def tap(clip: dict, got: dict, name: str, frame: int, x: float, y: float) -> tuple[dict, dict]:
    """(the answer line of a tapped animal, its boxes)."""
    if name not in got["names"] or not 0 <= frame < clip["frames"] or not (0 <= x <= clip["size"][0] and 0 <= y <= clip["size"][1]):
        raise ValueError("Reload the page.")
    a = animals.tapped((x, y), frame, got["names"].index(name), got["animals"], tuple(clip["size"]))
    boxes = {i: [round(v) for v in here[0]] for i, here in animals.through({0: a}, got["motions"], tuple(clip["size"])).items() if here}
    return {"clip": clip["id"], "what": "missed", "class": name, "frame": frame, "box": [round(float(v), 1) for v in a["marks"][frame]]}, boxes


def needs(folder: Path, conn, files: list[str], class_list: list[dict]) -> tuple[list[dict], list[dict]]:
    """(`wanted`, spotcheck.masks of the stills of the videos that validate or test)."""
    videos = {k for k, m in usefor.read(folder)["videos"].items() if m["use"] in PARTS or any(p in PARTS for _, _, p in m.get("cut") or [])}
    if not videos:
        return [], []
    of = {f for f, v in conn.execute("SELECT file, video FROM frames WHERE timestamp_ms IS NOT NULL") if v in videos}
    mine = [f for f in files if f in of]
    found = spotcheck.masks(folder, conn, mine, class_list)[0]
    return wanted(folder, conn, mine, found), found


def kind():
    from app.jobctl import Kind
    return Kind("animals", module="app.count.review_worker", item="video")
