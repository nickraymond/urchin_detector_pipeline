"""How long a run takes, from its epochs' own times (D268). An epoch that validates takes longer than one that doesn't, so the
two kinds are counted apart. The median: an epoch that was paused has only the time since its resume."""

from __future__ import annotations

from pathlib import Path
from statistics import median

from app.train import models


def validates(epoch: int, epochs: int, val_every: int) -> bool:
    """The trainer's rule (yolox.Trainer.validates): every val_every-th epoch and the last one."""
    return (epoch + 1) % max(1, val_every) == 0 or epoch + 1 >= epochs


def of_epochs(rows: list[dict], epochs: int, val_every: int) -> tuple[float | None, float | None]:
    """(an epoch without validation, one with), in seconds; None = none of this kind was timed."""
    kinds: tuple[list[float], list[float]] = ([], [])
    for r in rows:
        if r.get("seconds"):
            kinds[validates(r["epoch"], epochs, val_every)].append(float(r["seconds"]))
    return tuple(median(k) if k else None for k in kinds)


def newest(folder: Path, mtype: str | None, but: str = "") -> tuple[float | None, float | None] | None:
    """`of_epochs` of the project's newest run of this model type (`but` = a model id to pass over) that finished or at least
    validated once. A model brought in says nothing: another program trained it, and its rounds are not this app's epochs."""
    for mid in models.list_ids(folder)[::-1]:
        mdir = models.root(folder) / mid
        try:
            t = models.read_recipe(mdir).get("train") or {}
        except models.ModelError:
            continue
        if mid == but or t.get("model_type") != mtype or "brought_in" in t or not t.get("epochs"):
            continue
        each = of_epochs(models.read_metrics(mdir), int(t["epochs"]), int(t.get("val_every") or 1))
        if each[1] is not None:
            return each
    return None


def total(each: tuple[float | None, float | None], done: int, epochs: int, val_every: int) -> float | None:
    """Seconds of the epochs from `done` on; None when nothing was timed. A kind nobody timed counts as the other one."""
    plain, val = each
    if plain is None and val is None:
        return None
    n = sum(validates(e, epochs, val_every) for e in range(done, epochs))
    return n * (plain if val is None else val) + (epochs - done - n) * (val if plain is None else plain)
