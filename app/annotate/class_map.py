"""The class map (D251; Nick, 2026-12-31: "a visual map of all the classes ... so I can see how the classes are clustering or
not", on Clean up and Dataset): a dot per mask in its class's color, masks that look alike close together.

The "class_map" job (`python -m app.annotate.class_map <job.json>`) lays the look-alike vectors (look.py) out flat: PCA to
50, then t-SNE (scikit-learn, BSD-3-Clause), saved as <project>/look/map.f32, two float32 (0 to SPAN) per row of the vectors.
The classes play no part in it, so an answer recolors a dot and never moves one. It is a job of its own because
scikit-learn and torch in one process can clash over OpenMP on a Mac, and so Review never waits for it."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from app.annotate import look
from app.jobctl import Kind
from app.sam import results

SPAN = 10000
SEED = 0


def layout(e: np.ndarray, threads: int | None = None) -> np.ndarray:
    """(n, 2) places, 0 to SPAN, the same scale both ways."""
    n = len(e)
    if n < 5:                                   # too few for neighbours: side by side
        return np.stack([(np.arange(n) + .5) * SPAN / max(n, 1), np.full(n, SPAN / 2)], 1).astype(np.float32)
    if float(np.ptp(e, axis=0).max()) < 1e-6:                  # all the same
        return np.full((n, 2), SPAN / 2, np.float32)
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    x = PCA(min(50, n - 1, e.shape[1]), random_state=SEED).fit_transform(e)
    if n >= 10:
        x = TSNE(2, init="pca", perplexity=min(40, (n - 1) / 3), random_state=SEED, n_jobs=threads).fit_transform(x)
    x = x[:, :2] - x[:, :2].min(0)
    side = float(x.max()) or 1.0
    return ((x + (side - x.max(0)) / 2) * SPAN / side).astype(np.float32)


def _path(folder: Path) -> Path:
    return Path(folder) / look.DIR / "map.f32"


def read(folder: Path) -> np.ndarray | None:
    """The places, one per row of the vectors the map was made with; None without a map."""
    try:
        got = np.fromfile(_path(folder), dtype="<f4")
    except FileNotFoundError:
        return None
    return got.reshape(-1, 2) if len(got) and len(got) % 2 == 0 else None


def points(folder: Path, conn, files: list[str], class_list: list[dict], approved: bool = False) -> dict:
    """What the page draws: {"classes": [{"name", "colour"}], "files", "p": [[x, y, class, 1 = approved, file, mask]],
    "off": masks with no place yet}. `approved`: only those (Dataset)."""
    from app.annotate import spotcheck
    xy, at = read(folder), look.store(folder).at
    n = 0 if xy is None else len(xy)
    colour = spotcheck.colours(class_list)
    names = [c["name"] for c in sorted(class_list, key=lambda c: c["id"]) if c.get("kind", "object") == "object"]
    code = {x: i for i, x in enumerate(names)}
    nth: dict[str, int] = {}
    p, off = [], 0
    for m in spotcheck.masks(folder, conn, files, class_list)[0]:
        if approved and m["kind"] != "approved":
            continue
        r = at.get((m["file"], m["mask"]))
        if r is None or r >= n:
            off += 1
            continue
        p.append([int(xy[r, 0]), int(xy[r, 1]), code.setdefault(m["name"], len(code)), int(m["kind"] == "approved"),
                  nth.setdefault(m["file"], len(nth)), m["mask"]])
    return {"classes": [{"name": x, "colour": colour.get(x, "#6b6b70")} for x in code], "files": list(nth), "p": p, "off": off}


def one(folder: Path, conn, files: list[str], class_list: list[dict], file: str, mask: int) -> dict | None:
    """The box of a dot: {"file", "mask", "name", "colour", "kind": approved, suggested, to_check or removed, "status": the
    line under the name, "alike": masks still to check in its group, "ask": the review's buttons (phone.answer_set), "was":
    the button of the person's answer, "" without one, "undo": it was given here or alone, and is the newest one}. None: no such mask."""
    from app.annotate import phone, spotcheck
    from app.review import state
    raw = results.light(folder, file) if file in files else None
    unit, m = next(((u, m) for u, m in look._objects(raw or {}) if m["mask_id"] == mask), (None, None))
    if m is None:
        return None
    now = next((x for x in spotcheck.masks(folder, conn, [file], class_list)[0] if x["mask"] == mask), None)
    row, said = state.mask_rows(conn, file).get(mask) or {}, phone.newest(folder)
    mine = phone.given(folder).get((file, mask))
    by_id = {c["id"]: c["name"] for c in class_list}
    cid = row["class_id"] if row.get("class_id") is not None else m.get("class_id")
    name = now["name"] if now else by_id.get(cid, unit)
    ask = phone.answer_set({"masks": [{"unit": name}]}, class_list, pick=True)
    was, words = "", ""
    if now is None:
        what = mine["answer"] if mine and mine["answer"] in phone.DELETES else "no"
        was, words = what, dict(phone.STANDARD)[what] + " · taken off"
    elif now["kind"] == "approved":
        fix = mask in phone.to_fix(folder, conn).get(file, [])
        was = next((b["value"] for b in (ask["standard"] if fix else ask["classes"])
                    if (b["value"].startswith("partial") if fix else b["name"] == name)), "")
        words = "partly covered · to fix" if fix else "approved"
    else:
        words = {"suggested": "suggested", "to_check": "to check"}[now["kind"]]
    alike = 0
    if now and now["kind"] == "to_check":
        g = next((g for g in look.saved(folder) if (file, mask) in g), [])
        no = phone.refused(folder)
        for f in {f for f, _ in g}:
            rows, done = state.mask_rows(conn, f), state.frame_state(conn, f)["accepted"]
            alike += 0 if done else sum(x == f and i not in rows and (f, i) not in no for x, i in g)
        if (file, mask) in no:
            alike = 0
    return {"file": file, "mask": mask, "name": name, "colour": ask["colour"], "kind": now["kind"] if now else "removed",
            "status": words, "alike": alike, "ask": ask, "was": was, "undo": bool(said) and (said["file"], said["mask"]) == (file, mask) and not said.get("group")}


# --- the job -----------------------------------------------------------------------------------------------------

def active(jobs, folder: Path) -> dict | None:
    return next((j for j in (jobs.list() if jobs else []) if j["kind"] == "class_map" and j.get("project") == str(folder)
                 and j["state"] in ("queued", "running", "pausing", "paused")), None)


def submit(jobs, folder: Path) -> None:
    """After the look-alike job in the queue; one that still waits will see the new vectors too."""
    if not any(j["kind"] == "class_map" and j.get("project") == str(folder) and j["state"] == "queued" for j in jobs.list()):
        jobs.submit("class_map", {"folder": str(folder)}, project=str(folder))


def behind(jobs, job: dict) -> bool:
    """The map waits for a job that is not its own look-alike job: another project's, or a pause."""
    alike = look.active(jobs, Path(job["project"]))
    return look.blocked(jobs, alike) if alike else look.blocked(jobs, job)


def make(folder: Path, conn, files: list[str], jobs) -> None:
    """"Make map" was pressed: the vectors that are missing first, then the map."""
    if active(jobs, folder):
        return
    if look.installed() and not look.active(jobs, folder) and look.todo(folder, conn, files):
        jobs.submit("look", look.job_params(folder, files), project=str(folder))
    submit(jobs, folder)


def kind() -> Kind:
    return Kind("class_map", module="app.annotate.class_map", item="map", pausable=False,
                progress=lambda p: (int(fresh(Path(p["folder"]))), 1))


def fresh(folder: Path) -> bool:
    xy = read(folder)
    return xy is not None and len(xy) == len(look.store(folder).e)


def main() -> None:
    import time

    from app.jobctl import worker as jw
    job = jw.load_job()
    jw.listen()
    folder, t = Path(job["folder"]), time.perf_counter()
    e = look.store(folder).e
    if not len(e):
        raise RuntimeError("No look-alike vectors to make the map from: the Look-alikes job before this one made none. "
                           "Its message on Jobs says why.")
    if not fresh(folder):
        xy = layout(e, (job.get("limits") or {}).get("threads"))
        if xy.shape != (len(e), 2) or not np.isfinite(xy).all():
            raise RuntimeError(f"The layout came out wrong: {xy.shape} for {len(e)} masks, or numbers that are not finite.")
        p = _path(folder)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_bytes(np.ascontiguousarray(xy, dtype="<f4").tobytes())
        os.replace(tmp, p)
    jw.emit("item", i=1, n=1, name="map", seconds=round(time.perf_counter() - t, 1), counts={"masks": len(e)})
    jw.emit("done", message=f"Class map: {len(e)} masks")


if __name__ == "__main__":
    from app.jobctl import worker
    worker.run(main)
