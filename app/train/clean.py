"""Has a model already seen what a training set scores with? (D229)

Train new starts a run from an earlier model by itself. One that learned from a dive the new set holds in Test or
Validate would make those scores read too well, so such a model is no start (studio.train._start):

- a model has learned from the Train stills of its own dataset, and from those of every model up its chain of starts;
  the stills it was validated on picked its best checkpoint, so they count against the new Test too;
- the same picture (content hash), or any still of the same dive (combine.dive_of) when the new set has that dive in
  its scored part only. A dive the new set also trains on (a set split by time in each video) goes by pictures;
- a model whose recipe or dataset can no longer be read, or whose dataset changed since, can't be shown to be clean, so it is no start either.
  Outside data (Urchinbot) holds no dive of a project and never counts.
"""

from __future__ import annotations

import csv
import json
from functools import lru_cache
from pathlib import Path

from app.datasets import versions
from app.datasets.combine import dive_of
from app.train import models


class Unknown(Exception):
    """What the model learned from can't be read."""


@lru_cache(maxsize=64)
def _read(vdir: str, _stamp: int) -> tuple[str, dict[str, tuple[frozenset, frozenset]]]:
    m = json.loads((Path(vdir) / "manifest.json").read_text())
    with (Path(vdir) / "frame_metrics.csv").open(newline="") as fh:
        rows = {r["frame"]: r for r in csv.DictReader(fh)}
    parts: dict[str, tuple[set, set]] = {}
    for f in m["frames"]:
        pictures, dives = parts.setdefault(f["split"], (set(), set()))
        pictures.add(f["image"])
        dives.add(dive_of(f, rows.get(f["file"], {})))
    return m["hash"], {s: (frozenset(p), frozenset(d)) for s, (p, d) in parts.items()}


def _parts(folder: Path, number) -> tuple[str, dict[str, tuple[frozenset, frozenset]]]:
    """(content hash, {split: (its pictures, its dives)}) of a dataset version; a frozen version is read once."""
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


def clean(folder: Path, number: int, mid: str) -> bool:
    """True when neither the model nor one it started from has seen what version `number` of `folder` scores with."""
    none = (frozenset(), frozenset())
    try:
        new = _parts(folder, number)[1]
        trained = new.get("train", none)[1]
        for where, t in _chain(folder, mid):
            if t.get("data") == "outside":
                continue
            digest, old = _parts(where, (t.get("dataset") or {}).get("version"))
            if digest != t["dataset"].get("hash"):
                raise Unknown("its dataset changed")
            for scored, saw in (("test", ("train", "valid")), ("valid", ("train",))):
                pictures, dives = new.get(scored, none)
                for s in saw:
                    if pictures & old.get(s, none)[0] or (dives - trained) & old.get(s, none)[1]:
                        return False
    except Unknown:
        return False
    return True
