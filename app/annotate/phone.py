"""Phone review (Annotate step 4, Clean up; D185): the masks Clean up leaves for a person, one at a time on a phone on
the same Wi-Fi, as Nick's approved Phone board draws it (and the swipe page he liked on 2026-12-12).

The project's link carries a random token kept in <project>/phone/token; the phone server (app/annotate/phone_server.py)
answers only /m/<token>/... and only for a project whose token matches. Answers go into the review state like any other
review action, so Undo on the label review page also takes them back:

- Yes: the mask is right (state.keep, marked reviewed).
- No, Can't tell, Several merged: the mask leaves the labels (state.delete, as X). The gold-set meanings
  (Nick, 2026-12-12): can't tell = unidentifiable; several merged = a cluster.
- Partly covered (Nick, 2026-12-16, in place of "Not an animal": ships are no animals, and No already covers a wrong
  find): the object is right but the mask covers only part of it. The mask is kept (reviewed) and the still is listed to
  fix (`to_fix`): Clean up's Fix opens those stills in the label review, where a box drawn round the object gives SAM a
  new mask; deleting the partial one takes the still off the list. Dataset leaves a still to fix out.
- Other class: the mask gets the class picked (state.set_class).

Each answer is also written to <project>/phone/answers.jsonl ({file, mask, answer, class_id?, at}); Undo writes
{"undo": true} and takes back the newest answer's action."""

from __future__ import annotations

import io
import json
import secrets
import socket
import time
from pathlib import Path

import numpy as np

from app.annotate import cleanup
from app.sam import classes, results

DIR = "phone"
ANSWERS = {"yes": "Yes", "no": "No", "cant": "Can't tell", "merged": "Several merged", "partial": "Partly covered",
           "other": "Other class"}
DELETES = ("no", "cant", "merged")


def token(folder: Path) -> str:
    """The project's phone token, made on first use (12 random URL-safe characters)."""
    p = Path(folder) / DIR / "token"
    try:
        t = p.read_text().strip()
        if len(t) >= 12:
            return t
    except OSError:
        pass
    p.parent.mkdir(parents=True, exist_ok=True)
    t = secrets.token_urlsafe(9)
    p.write_text(t + "\n")
    return t


def find_project(data_dir: Path, tok: str) -> Path | None:
    """The project folder whose token is `tok` (constant-time compare), else None."""
    from app import project
    for name in project.list_projects(data_dir):
        p = project.projects_dir(data_dir) / name / DIR / "token"
        try:
            have = p.read_text().strip()
        except OSError:
            continue
        if have and secrets.compare_digest(have, tok):
            return p.parent.parent
    return None


def lan_address() -> str:
    """This Mac's address on the local network (the route a packet would take; nothing is sent), else 127.0.0.1."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def listen_addresses() -> list[str]:
    """Where the phone server listens (QC PR 324): this Mac's home-network address, then its Tailscale address
    (100.64.0.0/10, Nick's phone reaches the Mac over Tailscale too); 127.0.0.1 when there is neither."""
    import ipaddress

    import psutil
    out = []
    lan = lan_address()
    if lan != "127.0.0.1" and not ipaddress.ip_address(lan) in ipaddress.ip_network("100.64.0.0/10"):
        out.append(lan)
    for addrs in psutil.net_if_addrs().values():
        for a in addrs:
            if a.family == socket.AF_INET and ipaddress.ip_address(a.address) in ipaddress.ip_network("100.64.0.0/10"):
                if a.address not in out:
                    out.append(a.address)
    return out or ["127.0.0.1"]


def new_token(folder: Path) -> str:
    """A new link; the old one stops working at once (each Clean up run, and a restart after the idle stop)."""
    (Path(folder) / DIR / "token").unlink(missing_ok=True)
    return token(folder)


def queue(folder: Path, conn, files: list[str]) -> list[dict]:
    """The masks left for a person, in Review's still order then mask id: no review row, still not accepted."""
    from app.review import state
    out = []
    for f in files:
        raw = results.read(folder, f)
        if raw is None or state.frame_state(conn, f).get("accepted"):
            continue
        rows = state.mask_rows(conn, f)
        d = cleanup.read(folder, f) or {}
        for unit, m in cleanup.object_masks(raw):
            if m["mask_id"] in rows:
                continue
            v = (d.get("masks") or {}).get(str(m["mask_id"]), {})
            out.append({"file": f, "mask": m["mask_id"], "unit": unit, "score": m.get("score"),
                        "verdict": v.get("verdict")})
    return out


def answered(folder: Path) -> int:
    """Answers given on the phone, less the ones undone."""
    n = 0
    for line in _lines(folder):
        n += -1 if line.get("undo") else 1
    return max(0, n)


def to_fix(folder: Path, conn) -> dict[str, list[int]]:
    """{still: [mask ids]} answered Partly covered (not undone) whose mask is still in the labels, in answer order.
    An accepted still is done (QC PR 329: Dataset already takes it), so it is left out."""
    from app.export import writers
    from app.review import state
    done = {r["file"] for r in writers.accepted_frames(conn)}
    open_: list[dict] = []
    for line in _lines(folder):
        if line.get("undo"):
            if open_:
                open_.pop()
        else:
            open_.append(line)
    out: dict[str, list[int]] = {}
    rows: dict[str, dict] = {}
    for a in open_:
        if a.get("answer") != "partial":
            continue
        f = a["file"]
        if f in done:
            continue
        if f not in rows:
            rows[f] = state.mask_rows(conn, f)
        r = rows[f].get(a["mask"])
        if r is not None and not r["deleted"] and a["mask"] not in out.get(f, []):
            out.setdefault(f, []).append(a["mask"])
    return out


def _lines(folder: Path) -> list[dict]:
    try:
        return [json.loads(x) for x in (Path(folder) / DIR / "answers.jsonl").read_text().splitlines() if x.strip()]
    except (OSError, ValueError):
        return []


def _append(folder: Path, row: dict) -> None:
    p = Path(folder) / DIR / "answers.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a") as fh:
        fh.write(json.dumps({**row, "at": time.strftime("%Y-%m-%dT%H:%M:%S")}) + "\n")


def answer(conn, folder: Path, file: str, mask_id: int, what: str, class_id: int | None = None) -> None:
    from app.review import state
    if what not in ANSWERS:
        raise state.ReviewError("Unknown answer.")
    if mask_id in state.mask_rows(conn, file):
        return                              # answered already (a second tap, or the laptop got there first)
    if what in ("yes", "partial"):
        state.keep(conn, folder, file, [mask_id])
    elif what == "other":
        cls = classes.read(folder)["data"]
        if class_id is None or not cls:
            raise state.ReviewError("Pick a class.")
        state.set_class(conn, folder, file, [mask_id], class_id, cls["classes"])
    else:
        state.delete(conn, folder, file, [mask_id])
    _append(folder, {"file": file, "mask": mask_id, "answer": what,
                     **({"class_id": class_id} if what == "other" else {})})


def undo(conn, folder: Path) -> bool:
    """Take back the newest phone answer that is not undone yet (its still's newest review action)."""
    from app.review import state
    open_ = []
    for line in _lines(folder):
        if line.get("undo"):
            if open_:
                open_.pop()
        else:
            open_.append(line)
    if not open_:
        return False
    last = open_[-1]
    r = conn.execute("SELECT before FROM label_review_log WHERE frame = ? ORDER BY id DESC LIMIT 1",
                     (last["file"],)).fetchone()
    if r is None or list(json.loads(r[0]).get("masks", {})) != [str(last["mask"])]:
        return False        # QC PR 324: the still's newest action is not this answer (the laptop acted since)
    state.undo(conn, last["file"])
    _append(folder, {"undo": True, "file": open_[-1]["file"], "mask": open_[-1]["mask"]})
    return True


def closeup(folder: Path, file: str, mask_id: int, colour: str) -> bytes:
    """A JPEG close-up of one mask: its box with margin, the mask tinted and outlined in its class colour."""
    from PIL import Image

    from app import images
    from app.stages import extract
    raw = results.read(folder, file)
    m = next((m for _, m in cleanup.object_masks(raw or {}) if m["mask_id"] == mask_id), None)
    p = extract.find_file(folder, file)
    if m is None or p is None:
        raise FileNotFoundError(f"{file} mask {mask_id}")
    img = images.open_upright(Path(p)).convert("RGB")
    x0, y0, x1, y1 = m["box"]
    half = int(max(x1 - x0, y1 - y0, 107) * 0.75)
    cx, cy = int((x0 + x1) / 2), int((y0 + y1) / 2)
    # UI review PR 324: a square centred on the mask; past the picture's edge the square is filled, not shifted
    want = [cx - half, cy - half, cx + half, cy + half]
    bx = [max(0, want[0]), max(0, want[1]), min(img.width, want[2]), min(img.height, want[3])]
    plain = Image.new("RGB", (want[2] - want[0], want[3] - want[1]), (53, 81, 79))
    plain.paste(img.crop(bx), (bx[0] - want[0], bx[1] - want[1]))
    sub = np.zeros((plain.height, plain.width), dtype=bool)
    part = results.decode_box(m["rle"], bx)
    sub[bx[1] - want[1]:bx[1] - want[1] + part.shape[0], bx[0] - want[0]:bx[0] - want[0] + part.shape[1]] = part
    scale = 720 / max(plain.size)       # a phone-sized picture, small masks scaled up, so the outline stays thin
    size = (max(1, round(plain.width * scale)), max(1, round(plain.height * scale)))
    plain = plain.resize(size, Image.LANCZOS)
    sub = np.asarray(Image.fromarray(sub.astype(np.uint8) * 255).resize(size, Image.NEAREST)) > 0
    crop = np.asarray(plain).astype(np.float32)
    rgb = np.array([int(colour[i:i + 2], 16) for i in (1, 3, 5)], dtype=np.float32)
    crop[sub] = crop[sub] * 0.7 + rgb * 0.3
    edge = sub & ~cleanup._shift_all(sub, np.logical_and)
    crop[cleanup._shift_all(edge, np.logical_or)] = rgb
    out = Image.fromarray(crop.clip(0, 255).astype(np.uint8))
    buf = io.BytesIO()
    out.save(buf, "JPEG", quality=88)
    return buf.getvalue()


def qr_svg(url: str) -> str:
    """The link as an inline SVG QR code (segno, BSD-3-Clause), dark on white with its quiet zone."""
    import segno
    return segno.make(url, error="m", micro=False).svg_inline(scale=5, border=2, dark="#141414", light="#ffffff",
                                                               omitsize=False)
