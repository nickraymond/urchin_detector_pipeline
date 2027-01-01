"""Look-alike groups (D250; Nick, 2026-12-31: grouping by look "really helps speed up review", "make this a part of the
typical work flow"). The masks left to check are asked about in groups of up to SIZE that look alike.

1. **Vectors.** The "look" job (look_worker.py) runs DINOv2 (facebook/dinov2-base, Apache-2.0) once per mask on a square
   close-up of it, and keeps the mean of the patch features: <project>/look/vectors.f32 (DIM float32 a mask) and
   rows.jsonl ({"file", "ids", "boxes"}, one line per batch of a still, the same order). Label queues the job after SAM;
   Review starts it for a project labeled before. Weights are read from the Hugging Face cache on this laptop only.
2. **Guess.** Which answer a mask will probably get: the K settled masks that look most like it vote, a class with few
   examples counting more per vote; the mask's own label has a say while that class has few examples (`Voter`).
   Every answer counts for the next group.
3. **Groups.** The masks the examples give one guess, and those they give none, are split by look until a group has SIZE at
   most (`split`), whatever their labels are, and kept in
   groups.json, so the count on the page holds and only answered masks leave a group. Masks tapped out of a group come
   back at once, together, with a guess that leaves out the answer they were just refused.
4. **Move.** Suggested masks that clearly look like another class go to To check (`move`), when a person presses Review or
   Spot check. Nothing is ever accepted without a person."""

from __future__ import annotations

import json
import os
import threading
from collections import Counter
from pathlib import Path

import numpy as np

from app.jobctl import Kind
from app.sam import results

DIR = "look"
MODEL_ID = "facebook/dinov2-base"
MODEL_HOOK: str | None = None    # tests: "module:Class", a stand-in for DINOv2
DIM = 768
SIZE = 20          # masks in a group (5 x 4 squares)
TINY = 5           # a group under this joins the one it looks most like, when there is room
K = 15             # settled masks that vote
LIKE = 0.5         # neighbours this alike (cosine) on average count in full
OWN = 0.9          # the vote of the mask's own label while its class has no example; halved at 5 examples
SURE = 0.5         # masks the examples guess at least this surely are split apart by guess first, then by look
# The one place of this limit: a suggested mask goes to To check when another answer has this share of the vote. Measured
# 2026-12-31 (tools/look_measure.py, 3,652 approved masks, each guessed from other videos): 0.6 catches 848 of 976 wrong labels
# and moves 80 of 2,676 right ones (0.8: 771 and 41). A mask moved for nothing costs one more look.
MOVE = 0.6
KNOWN = 20         # approved examples both classes need before a suggested mask is moved
MANY = 20          # masks without a vector that are worth a job; fewer are asked about by place
GUESSED = ("no",)   # answers besides the classes that are guessed: Can't tell and Several merged never came out right (0 of 24)
MASK_S = 0.012     # seconds a mask (measured on the M1 Max: 18,421 in 225 s)
LOAD_S = 8
_stores: dict[str, tuple] = {}
_lock = threading.Lock()


def installed() -> bool:
    """The model can run here: its weights are in the Hugging Face cache (or a test's stand-in is set)."""
    if MODEL_HOOK:
        return True
    try:
        from huggingface_hub import try_to_load_from_cache
        return isinstance(try_to_load_from_cache(MODEL_ID, "config.json"), str)
    except Exception:  # noqa: BLE001  no library, no cache: not installed
        return False


# --- the vectors -------------------------------------------------------------------------------------------------

def _paths(folder: Path) -> tuple[Path, Path]:
    d = Path(folder) / DIR
    return d / "vectors.f32", d / "rows.jsonl"


def _rows(folder: Path) -> list[dict]:
    """The whole lines of rows.jsonl (a crash can leave half a line at the end)."""
    out = []
    try:
        for line in _paths(folder)[1].read_text().splitlines():
            out.append(json.loads(line))
    except FileNotFoundError:
        pass
    except ValueError:
        pass
    return out


def repair(folder: Path) -> None:
    """Before a job appends: both files end after the last whole line (a job that was killed can leave more)."""
    vec, rows = _paths(folder)
    vec.parent.mkdir(parents=True, exist_ok=True)
    got = _rows(folder)
    size = vec.stat().st_size // (4 * DIM) if vec.exists() else 0
    n, keep = 0, []
    for r in got:
        if n + len(r["ids"]) > size:
            break
        n += len(r["ids"])
        keep.append(r)
    with vec.open("ab") as fh:
        fh.truncate(n * 4 * DIM)
    text = "".join(json.dumps(r) + "\n" for r in keep)
    if not rows.exists() or rows.read_text() != text:
        tmp = rows.with_name(rows.name + ".tmp")
        tmp.write_text(text)
        os.replace(tmp, rows)


def append(folder: Path, file: str, ids: list[int], boxes: list, vectors: np.ndarray) -> None:
    vec, rows = _paths(folder)
    v = np.ascontiguousarray(vectors, dtype="<f4")
    if v.shape != (len(ids), DIM) or not np.isfinite(v).all():
        raise ValueError(f"{file}: the model gave {v.shape} for {len(ids)} masks, or numbers that are not finite.")
    with vec.open("ab") as fh:
        fh.write(v.tobytes())
    with rows.open("a") as fh:         # after its vectors: a line stands for vectors that are there
        fh.write(json.dumps({"file": file, "ids": ids, "boxes": boxes}) + "\n")


class Store:
    """The vectors of a project: `at` {(still, mask): row}, `box` per row, `e` centred and at length 1."""

    def __init__(self, folder: Path):
        self.at: dict[tuple[str, int], int] = {}
        self.box: list[list[int]] = []
        for r in _rows(folder):
            for i, b in zip(r["ids"], r["boxes"]):
                self.at[(r["file"], int(i))] = len(self.box)
                self.box.append([int(v) for v in b])
        try:
            e = np.fromfile(_paths(folder)[0], dtype="<f4")
        except FileNotFoundError:
            e = np.zeros(0, np.float32)
        n = min(len(e) // DIM, len(self.box))
        e = e[:n * DIM].reshape(n, DIM)
        if n < len(self.box):          # a job is writing just now
            self.at = {k: v for k, v in self.at.items() if v < n}
        if n:
            e = e - e.mean(0)
            e /= np.linalg.norm(e, axis=1, keepdims=True) + 1e-9
        self.e = e

    def row(self, file: str, mask: int, box) -> int | None:
        """The mask's row; None without one, or when the mask was drawn again since."""
        n = self.at.get((file, mask))
        return n if n is not None and self.box[n] == [int(v) for v in box] else None


def store(folder: Path) -> Store:
    stamp = []
    for p in _paths(folder):
        try:
            st = p.stat()
            stamp.append((st.st_mtime_ns, st.st_size))
        except OSError:
            stamp.append(None)
    old = _stores.get(str(folder))
    if old and old[0] == stamp:
        return old[1]
    got = Store(folder)
    _stores[str(folder)] = (stamp, got)
    return got


def _objects(raw: dict) -> list[tuple[str, dict]]:
    return [(k, m) for k, u in raw.get("units", {}).items() for m in u.get("masks", [])
            if u.get("kind") == "object" or m.get("added_by_hand")]


def todo(folder: Path, conn, files: list[str]) -> dict[str, list[dict]]:
    """{still: its masks without a vector}. A mask the rules took off is left out; one an answer took off is an
    example."""
    from app.annotate import phone
    from app.review import state
    st, said = store(folder), phone.removed(folder)
    out = {}
    for f in files:
        raw = results.light(folder, f)
        if raw is None:
            continue
        rows = state.mask_rows(conn, f)
        left = [m for _, m in _objects(raw) if st.row(f, m["mask_id"], m["box"]) is None
                and not ((rows.get(m["mask_id"]) or {}).get("deleted") and (f, m["mask_id"]) not in said)]
        if left:
            out[f] = left
    return out


# --- the guess ---------------------------------------------------------------------------------------------------

class Voter:
    """What a mask probably is, from the settled masks that look most like it."""

    def __init__(self, folder: Path, conn, files: list[str], class_list: list[dict], st: Store | None = None,
                 got: list[dict] | None = None):
        """`got`: spotcheck.masks' own list when the caller has it."""
        from app.annotate import phone, spotcheck
        self.st = st or store(folder)
        self.names = {c["name"]: c for c in class_list if c.get("kind", "object") == "object"}
        pool: dict[int, str] = {}
        for m in got if got is not None else spotcheck.masks(folder, conn, files, class_list)[0]:
            n = self.st.at.get((m["file"], m["mask"]))
            if n is not None and m["kind"] == "approved" and m["name"] in self.names:
                pool[n] = m["name"]
        have = set(files)
        for (f, m), what in phone.removed(folder, conn).items():
            n = self.st.at.get((f, m))
            if n is not None and f in have and what in GUESSED:
                pool.setdefault(n, what)
        self.count = Counter(pool.values())
        self.labels = [*self.names, *GUESSED]
        self.rows = np.array(list(pool), dtype=np.int64)
        self.code = np.array([self.labels.index(x) for x in pool.values()], dtype=np.int64)
        self.weight = np.array([1 / np.sqrt(self.count[x]) if self.count[x] else 0.0 for x in self.labels], np.float32)

    def shares(self, rows: list[int], own: list[str]) -> np.ndarray:
        """(masks, labels): each label's vote. `own`: the masks' labels now."""
        out = np.zeros((len(rows), len(self.labels)), np.float32)
        if len(self.rows) and rows:
            pool, k = self.st.e[self.rows].T, min(K, len(self.rows))
            for c in range(0, len(rows), 1024):
                s = self.st.e[rows[c:c + 1024]] @ pool
                top = np.argpartition(-s, k - 1, axis=1)[:, :k]
                s = np.take_along_axis(s, top, 1).clip(0)
                code = self.code[top]
                w = s * self.weight[code]
                v = np.stack([(w * (code == n)).sum(1) for n in range(len(self.labels))], 1)
                v /= v.sum(1, keepdims=True) + 1e-9
                out[c:c + 1024] = v * (s.sum(1) / K / LIKE).clip(0, 1)[:, None]
        for i, x in enumerate(own):
            if x in self.names:
                out[i, self.labels.index(x)] += OWN / (1 + self.count[x] / 5)
        return out

    def ask(self, rows: list[int], own: list[str], refused=()) -> tuple[str | None, float]:
        """One guess for masks asked about together: (a class name or an answer that takes a mask off, its share).
        (None, 0) when only refused answers are left, or their label names no class (an urchin without its type)."""
        v = self.shares(rows, own).sum(0)
        for x in refused:
            if x in self.labels:
                v[self.labels.index(x)] = 0
        n = int(v.argmax())
        return (self.labels[n], float(v[n] / v.sum())) if v[n] > 0 else (None, 0.0)


# --- the groups --------------------------------------------------------------------------------------------------

def _two(x: np.ndarray) -> np.ndarray:
    """Which of two halves each row is in (2-means, started along the direction they differ most in)."""
    d = x - x.mean(0)
    v = d[int(np.linalg.norm(d, axis=1).argmax())]
    for _ in range(8):
        v = d.T @ (d @ v)
        n = np.linalg.norm(v)
        if n < 1e-12:                    # all the same: any halves do
            return np.arange(len(x)) < len(x) // 2
        v = v / n
    side = d @ v > 0
    for _ in range(12):
        if side.all() or not side.any():
            break
        a, b = x[side].mean(0), x[~side].mean(0)
        new = ((x - a) ** 2).sum(1) < ((x - b) ** 2).sum(1)
        if (new == side).all():
            break
        side = new
    return np.arange(len(x)) < len(x) // 2 if side.all() or not side.any() else side


def split(e: np.ndarray, size: int = SIZE) -> list[list[int]]:
    """The rows of `e` in groups of `size` at most that look alike; one under TINY joins the closest with room."""
    if not len(e):
        return []
    done, stack = [], [np.arange(len(e))]
    while stack:
        g = stack.pop()
        if len(g) <= size:
            done.append(g)
            continue
        side = _two(e[g])
        stack += [g[~side], g[side]]
    big, tiny = [g for g in done if len(g) >= TINY], sorted((g for g in done if len(g) < TINY), key=len)
    for i, g in enumerate(tiny):
        others = [*((big, n) for n in range(len(big))), *((tiny, n) for n in range(i + 1, len(tiny)))]
        others = [(li, n) for li, n in others if len(li[n]) + len(g) <= size]
        if not others:
            big.append(g)
            continue
        li, n = max(others, key=lambda x: float(e[x[0][x[1]]].mean(0) @ e[g].mean(0)))
        li[n] = np.concatenate([li[n], g])
    return [[int(n) for n in g] for g in big]


def _groups_path(folder: Path) -> Path:
    return Path(folder) / DIR / "groups.json"


def saved(folder: Path) -> list[list[tuple[str, int]]]:
    try:
        return [[(f, int(m)) for f, m in g] for g in json.loads(_groups_path(folder).read_text())["groups"]]
    except (OSError, ValueError, KeyError):
        return []


def _usable(folder: Path, q: list[dict], class_list: list[dict]) -> tuple[Store, dict[tuple[str, int], int]]:
    """The masks of the queue that can be in a group: with a vector, of a class still on the list."""
    st = store(folder)
    units = {n for c in class_list if c.get("kind", "object") == "object" for n in (c["name"], c.get("sam_group")) if n}
    rows = {(x["file"], x["mask"]): st.row(x["file"], x["mask"], x["box"]) for x in q if x["unit"] in units}
    return st, {k: n for k, n in rows.items() if n is not None}


def groups(folder: Path, q: list[dict], rows: dict[tuple[str, int], int], voter: Voter) -> list[list[tuple[str, int]]]:
    """The project's groups; masks of the queue in none get new ones after them. The class with the fewest examples comes
    first, the surest group of a class first, and guesses that take masks off last."""
    with _lock:
        have = saved(folder)
        known = {x for g in have for x in g}
        new = [x for x in q if (x["file"], x["mask"]) in rows and (x["file"], x["mask"]) not in known]
        if not new:
            return have
        at = [rows[(x["file"], x["mask"])] for x in new]
        v = voter.shares(at, [])            # by the examples only: the labels now are what is being checked
        guess = np.where(v.max(1) >= SURE, v.argmax(1), -1)
        made = []
        for n in sorted(set(guess.tolist())):
            mine = np.flatnonzero(guess == n)
            for g in split(voter.st.e[[at[i] for i in mine]]):
                g = [int(mine[i]) for i in g]
                name, sure = voter.ask([at[i] for i in g], [new[i]["unit"] for i in g])
                made.append(((name is None, name not in voter.names, voter.count.get(name, 0), str(name), -sure),
                             [(new[i]["file"], new[i]["mask"]) for i in g]))
        made = [g for _, g in sorted(made, key=lambda x: x[0])]
        left = {(x["file"], x["mask"]) for x in q}
        have = [*(have if any(x in left for g in have for x in g) else []), *made]     # all answered: the count starts anew
        p = _groups_path(folder)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(json.dumps({"format": 1, "groups": have}))
        os.replace(tmp, p)
        return have


def _first(folder: Path) -> tuple[str, int] | None:
    try:
        f, m = json.loads((Path(folder) / DIR / "first.json").read_text())
        return f, int(m)
    except (OSError, ValueError):
        return None


def put_first(folder: Path, mask: tuple[str, int]) -> None:
    """Review asks about this mask's group first ("Review group" on the class map)."""
    if any(mask in g for g in saved(folder)):
        p = Path(folder) / DIR / "first.json"
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(json.dumps(mask))
        os.replace(tmp, p)


def count(folder: Path, left: set[tuple[str, int]]) -> tuple[int, int]:
    """(groups answered, groups) of the ones made; `left`: the masks to check."""
    gs = saved(folder)
    return sum(not any(x in left for x in g) for g in gs), len(gs)


def ready(folder: Path, q: list[dict]) -> bool:
    """The queue can be asked about in groups: at most MANY of its masks have no vector yet."""
    st = store(folder)
    if not len(st.e) or not q:
        return False
    n = sum(st.row(x["file"], x["mask"], x["box"]) is None for x in q)
    return n < MANY and n < len(q)


def cards(folder: Path, conn, files: list[str], q: list[dict], class_list: list[dict], only: str = "",
          top: tuple[str, int] | None = None) -> list[dict] | None:
    """The queue as cards {"kind": "look" or "one", "masks", "again": tapped out before, "guess", "sure"}, the masks tapped
    out of a group first; None without vectors. Only the first card has its guess: the ones after it are guessed when their
    turn comes, with the answers given by then. A mask that can be in no group is left to the caller. `only`: the masks
    with this label alone, in the same groups (D254). `top`: the mask an Undo brought back; its card comes before all."""
    from app.annotate import phone
    if not ready(folder, q):
        return None
    st, rows = _usable(folder, q, class_list)
    if not rows:
        return None
    voter = Voter(folder, conn, files, class_list, st)
    made = groups(folder, q, rows, voter)
    by = {(x["file"], x["mask"]): x for x in phone.of_class(q, only, class_list) if (x["file"], x["mask"]) in rows}
    no = {k: v for k, v in phone.refused(folder).items() if k in by}

    def guess(keys) -> tuple[str | None, float]:
        return voter.ask([rows[k] for k in keys], [by[k]["unit"] for k in keys],
                         {x for k in keys if k in no for x in no[k]["not"]})
    back: dict[str | None, list] = {}
    for k, r in no.items():
        if not r["alone"]:
            back.setdefault(guess([k])[0], []).append(k)
    out = [("look", g[n:n + SIZE], True) for g in back.values() for n in range(0, len(g), SIZE)]
    out += [("one", [k], True) for k, r in no.items() if r["alone"]]
    out += [("look", g, False) for g in ([k for k in g if k in by and k not in no] for g in made) if g]
    first = _first(folder)                 # "Review group" on the class map
    out.sort(key=lambda x: (top not in x[1], x[2] or first not in x[1]))      # the rest keep their order
    done = [{"kind": "one" if len(g) == 1 else kind, "masks": [by[k] for k in g], "again": again, "inside": False,
             "look": True} for kind, g, again in out]
    if done:
        done[0]["guess"], done[0]["sure"] = guess(out[0][1])
    return done


# --- suggested masks that look like another class -----------------------------------------------------------------

def _moved_path(folder: Path) -> Path:
    return Path(folder) / DIR / "moved.json"


def _moved(folder: Path) -> set[tuple[str, int]]:
    try:
        return {(f, int(m)) for f, m in json.loads(_moved_path(folder).read_text())}
    except (OSError, ValueError):
        return set()


def move(folder: Path, conn, files: list[str], class_list: list[dict]) -> int:
    """Suggested masks that clearly look like something else go to To check; returns how many. Once per mask: one that was
    put back (Undo) stays."""
    from app.annotate import spotcheck
    from app.review import state
    if not len(store(folder).e):
        return 0
    conn.execute("BEGIN IMMEDIATE")        # an answer given meanwhile waits, as in the spot check
    try:
        got = spotcheck.masks(folder, conn, files, class_list)[0]
        voter, before = Voter(folder, conn, files, class_list, got=got), _moved(folder)
        cand = [(m, voter.st.at[(m["file"], m["mask"])]) for m in got if m["kind"] == "suggested"
                and (m["file"], m["mask"]) in voter.st.at and (m["file"], m["mask"]) not in before
                and voter.count.get(m["name"], 0) >= KNOWN]
        if not cand:
            return 0
        v = voter.shares([n for _, n in cand], [m["name"] for m, _ in cand])
        v /= v.sum(1, keepdims=True) + 1e-9
        out: dict[str, list[int]] = {}
        for (m, _), s in zip(cand, v):
            n = int(s.argmax())
            if voter.labels[n] != m["name"] and s[n] >= MOVE and voter.count.get(voter.labels[n], 0) >= KNOWN:
                out.setdefault(m["file"], []).append(m["mask"])
        if not out:
            return 0
        p = _moved_path(folder)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(json.dumps(sorted(before | {(f, i) for f, ids in out.items() for i in ids})))
        os.replace(tmp, p)
        state.unsuggest(conn, out, spotcheck.unseen(conn))
        return sum(map(len, out.values()))
    finally:
        if conn.in_transaction:
            conn.rollback()


# --- the job -----------------------------------------------------------------------------------------------------

def job_params(folder: Path, files: list[str]) -> dict:
    return {"folder": str(folder), "files": list(files), "model_id": MODEL_ID, "model_hook": MODEL_HOOK}


def _of(jobs, folder: Path) -> list[dict]:
    return [j for j in jobs.list() if j["kind"] == "look" and j.get("project") == str(folder)] if jobs else []


def active(jobs, folder: Path) -> dict | None:
    return next((j for j in _of(jobs, folder) if j["state"] in ("queued", "running", "pausing", "paused")), None)


def blocked(jobs, job: dict) -> bool:
    """The job is not being done and is not next: paused, or behind another job (one runs at a time in all projects)."""
    if job["state"] in ("running", "pausing"):
        return False
    return job["state"] != "queued" or any(j["state"] in ("running", "pausing") or j["state"] == "queued" and j["id"] < job["id"]
                                           for j in jobs.list() if j["id"] != job["id"])


def waits(jobs, folder: Path) -> dict | None:
    """The job Review waits for: only one that is being done now. Behind a training run it could take hours, so the review
    asks by place until the groups are there (QC, PR 385)."""
    job = active(jobs, folder)
    return job if job and not blocked(jobs, job) else None


def start(folder: Path, conn, files: list[str], class_list: list[dict], jobs, review: bool) -> bool:
    """Review (or Spot check) was pressed. True: a job is making the vectors, look at Clean up until it is done. False: go
    on, also while that job waits for another one. A job that failed is not tried again for the same masks: the review then
    asks by place, as before."""
    from app.annotate import class_map, phone
    from app.stages import extract
    if any(j["kind"] in ("owl_stills", "sam", "cleanup") and j["state"] in ("queued", "running", "pausing", "paused")
           for j in (jobs.list() if jobs else []) if j.get("project") == str(folder)):
        return False                       # its masks change under us; Label queues the job itself
    if waits(jobs, folder):
        return review
    if review and jobs and installed() and not active(jobs, folder):
        lack = todo(folder, conn, files)
        q = {(x["file"], x["mask"]) for x in phone.queue(folder, conn, files)}
        n = sum((f, m["mask_id"]) in q for f, ms in lack.items() if extract.find_file(folder, f) for m in ms)
        last = max(_of(jobs, folder), key=lambda j: j["id"], default=None)
        gave_up = last and last["state"] in ("error", "cancelled") and set(lack) <= set(last["params"]["files"])
        if n >= MANY and not gave_up:
            jobs.submit("look", job_params(folder, files), project=str(folder))
            class_map.submit(jobs, folder)
            if waits(jobs, folder):
                return True
    move(folder, conn, files, class_list)
    return False


def build_job(p: dict) -> dict:
    from app.stages import extract, label
    folder = Path(p["folder"])
    paths = {f: str(fp) for f in p["files"] if (fp := extract.find_file(folder, f)) is not None}
    dev = "cpu" if p.get("model_hook") else label.pick_device(p.get("limits") or {})
    return {**p, "paths": paths, "device": p.get("device") or dev}


def progress(p: dict) -> tuple[int, int]:
    from app import db
    conn = db.connect(Path(p["folder"]) / "state.sqlite")
    try:
        return len(p["files"]) - len(todo(Path(p["folder"]), conn, p["files"])), len(p["files"])
    finally:
        conn.close()


def seconds(masks: int) -> float:
    return LOAD_S + masks * MASK_S


def kind() -> Kind:
    return Kind("look", module="app.annotate.look_worker", prepare=build_job, progress=progress, item="still",
                env={"PYTORCH_ENABLE_MPS_FALLBACK": "1", "HF_HUB_OFFLINE": "1"})
