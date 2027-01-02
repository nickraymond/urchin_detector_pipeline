"""Has a model already seen what a training set scores with? (D229)

Train new starts a run from an earlier model by itself. One that learned from a dive the new set holds in Test or
Validate would make those scores read too well, so such a model is no start (studio.train._start):

- a model has learned from the Train stills of its own dataset, and from those of every model up its chain of starts;
  the stills it was validated on picked its best checkpoint, so they count against the new Test too;
- the same picture (content hash); any still of a video, or of a dive (combine.dive_of), that the new set has in its
  scored part only. A dive the new set also trains on goes by its videos, a video it also trains on (split by time)
  by pictures;
- a model whose recipe or dataset can no longer be read, or whose dataset changed since, can't be shown to be clean, so it is no start either.
  Outside data (Urchinbot) holds no dive of a project and never counts.
"""

from __future__ import annotations

import csv
import json
from functools import lru_cache
from pathlib import Path

from app.datasets import benchmark, versions
from app.datasets.combine import dive_of
from app.train import models


class Unknown(Exception):
    """What the model learned from can't be read."""


def _video(f: dict, row: dict) -> str:
    """The still's video by name, so the same video in another folder is the same; other stills by camera and day, or folder."""
    src, ms = f.get("source") or "", str(row.get("timestamp_ms") or "")
    if not src:
        return f["group"]
    key, name = benchmark.source(src, int(float(ms)) if ms else None)
    return benchmark.norm(name) if ms else key


@lru_cache(maxsize=64)
def _read(vdir: str, _stamp: int) -> tuple[str, dict[str, tuple[frozenset, ...]]]:
    m = json.loads((Path(vdir) / "manifest.json").read_text())
    with (Path(vdir) / "frame_metrics.csv").open(newline="") as fh:
        rows = {r["frame"]: r for r in csv.DictReader(fh)}
    parts: dict[str, tuple[set, ...]] = {}
    for f in m["frames"]:
        row = rows.get(f["file"], {})
        for have, x in zip(parts.setdefault(f["split"], (set(), set(), set())), (f["image"], _video(f, row), dive_of(f, row))):
            have.add(x)
    return m["hash"], {s: tuple(map(frozenset, p)) for s, p in parts.items()}


def _parts(folder: Path, number) -> tuple[str, dict[str, tuple[frozenset, ...]]]:
    """(content hash, {split: (its pictures, its videos, its dives)}) of a dataset version; a frozen version is read once."""
    try:
        vdir = versions.root(folder) / f"v{int(number)}"
        return _read(str(vdir), (vdir / "manifest.json").stat().st_mtime_ns)
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise Unknown(f"dataset {number} of {Path(folder).name}: {e}") from None


def _chain(folder: Path, mid: str):
    """(project folder, the recipe's train part) of a model ("m3-..." or "<project>/m3-...") and of every model it started from."""
    folder, seen = Path(folder), set()
    while mid:
        if "/" in mid:
            other, mid = mid.split("/", 1)
            folder = folder.parent / other
        if (folder, mid) in seen:
            raise Unknown(f"{mid} starts from itself")
        seen.add((folder, mid))
        try:
            t = models.read_recipe(models.root(folder) / mid)["train"]
        except (models.ModelError, KeyError) as e:
            raise Unknown(str(e)) from None
        yield folder, t
        began = t.get("start") or {}
        mid = (began.get("model") or "") if began.get("kind") == "pretrained" else ""
        if mid and began.get("project"):
            mid = f"{began['project']}/{mid}"


SCORED = (("test", ("train", "valid")), ("valid", ("train",)))      # what a run is scored with, and what may not have taught it


def learned_from(folder: Path, number: int, mid: str, scored=SCORED) -> bool:
    """Has the model, or one it started from, learned from what version `number` of `folder` scores with? Raises Unknown."""
    none = (frozenset(),) * 3
    new = _parts(folder, number)[1]
    trained = new.get("train", none)
    for where, t in _chain(folder, mid):
        if t.get("data") == "outside":
            continue
        digest, old = _parts(where, (t.get("dataset") or {}).get("version"))
        if digest != t["dataset"].get("hash"):
            raise Unknown("its dataset changed")
        for part, saw in scored:
            if any((mine - learned) & seen for s in saw
                   for mine, learned, seen in zip(new.get(part, none), trained, old.get(s, none))):
                return True
    return False


def clean(folder: Path, number: int, mid: str) -> bool:
    """True when neither the model nor one it started from has seen what version `number` of `folder` scores with."""
    try:
        return not learned_from(folder, number, mid)
    except Unknown:
        return False
