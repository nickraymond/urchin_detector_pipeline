"""Nick, 2026-12-08 (UI review 2, second round): models and training sets get a plain incrementing ID for tracking,
and a person may give one a name of their own. "d-001" is an object detector, "s-001" an instance segmenter, "p-001"
is kept for a panoptic model; a training set is "Dataset 001" (its version number). Tables sort and track by the ID
and show the name when there is one.

The IDs live in <project>/studio/ids.json, given out oldest model first the first time a page reads them and never
changed or reused after that (an archived model keeps its ID). Names are optional, one line, up to 40 characters."""

from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path

from app.train import models

PREFIX = {"detector": "d", "instance": "s", "panoptic": "p"}
OTHER = "m"                      # any other kind (semantic segmentation): not in the customer pages today
MAX_NAME = 40
_ID = re.compile(r"^([a-z])-(\d+)$")


def _path(folder) -> Path:
    return Path(folder) / "studio" / "ids.json"


def _read(folder) -> dict:
    try:
        data = json.loads(_path(folder).read_text())
    except (OSError, ValueError):
        data = {}
    data.setdefault("models", {})
    data.setdefault("datasets", {})
    return data


def _write(folder, data: dict) -> None:
    p = _path(folder)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=p.parent, prefix=".ids-", suffix=".json")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1, sort_keys=True)
    os.replace(tmp, p)


def _kind(folder, mid: str) -> str:
    try:
        return (models.read_recipe(models.root(folder) / mid).get("arch") or {}).get("kind", "")
    except models.ModelError:
        return ""


def ensure(folder) -> dict:
    """{model folder id: {"id": "d-001", "name": ""}}, giving the next ID of its type to any model without one."""
    data = _read(folder)
    have = data["models"]
    top: dict[str, int] = {}
    for v in have.values():
        m = _ID.match(v.get("id", ""))
        if m:
            top[m[1]] = max(top.get(m[1], 0), int(m[2]))
    changed = False
    for mid in models.list_ids(folder):           # oldest first
        if mid in have:
            continue
        p = PREFIX.get(_kind(folder, mid), OTHER)
        top[p] = top.get(p, 0) + 1
        have[mid] = {"id": f"{p}-{top[p]:03d}", "name": ""}
        changed = True
    if changed:
        _write(folder, data)
    return have


def code(folder, mid: str) -> str:
    return (ensure(folder).get(mid) or {}).get("id", mid)


def _clean(name: str) -> str:
    name = " ".join(str(name or "").split())
    if len(name) > MAX_NAME:
        raise ValueError(f"A name is at most {MAX_NAME} characters.")
    return name


def set_model_name(folder, mid: str, name: str) -> None:
    ensure(folder)
    data = _read(folder)
    if mid not in data["models"]:
        raise ValueError(f"No model {mid}.")
    data["models"][mid]["name"] = _clean(name)
    _write(folder, data)


def dataset_code(version) -> str:
    return f"Dataset {int(version):03d}" if version is not None else ""


def dataset_name(folder, version) -> str:
    return (_read(folder)["datasets"].get(str(version)) or {}).get("name", "") if version is not None else ""


def set_dataset_name(folder, version: int, name: str) -> None:
    data = _read(folder)
    data["datasets"][str(int(version))] = {"name": _clean(name)}
    _write(folder, data)


def sort_key(code_: str) -> tuple:
    """d-001 < d-002 < … < d-010, by type letter then number."""
    m = _ID.match(code_ or "")
    return (m[1], int(m[2])) if m else ("~", 0)
