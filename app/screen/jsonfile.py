"""The screen's own small JSON files (screen_classes.json, screen_decisions.json): read, write, and what
happens when one cannot be read (QE PR 164 / PR 165, engineering value 6: partial failure never
destroys good data).

A file that cannot be read (bad JSON, or contents that fail the caller's check) is never replaced
silently: reading raises Unreadable, which the page shows, and writing over it is refused. The user
acts with "Set it aside": the file is moved to <name>.bad-<stamp> beside it (kept, never erased), and
from then on the defaults apply as if it had never been written.
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Callable


class Unreadable(ValueError):
    """A screen file the app will not read or write over; the message says what to do."""

    def __init__(self, path: Path, why: str):
        self.path = Path(path)
        super().__init__(f"{self.path.name} cannot be read ({why}). Nothing will be saved over it. "
                         f"Fix it in a text editor, or press \"Set it aside\": it is kept as "
                         f"{self.path.name}.bad-<time> and the defaults apply.")


def read(path: Path, check: Callable[[object], object]):
    """check(parsed) returns the cleaned contents or raises ValueError. None if there is no file."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    try:
        return check(json.loads(text))
    except (ValueError, KeyError, TypeError, AttributeError) as e:
        raise Unreadable(path, str(e) or type(e).__name__) from None


def write(path: Path, data, check: Callable[[object], object]) -> None:
    """Atomic write; refused while the file on disk is unreadable (read() raises first)."""
    path = Path(path)
    read(path, check)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def set_aside(path: Path) -> Path | None:
    """Move the file to <name>.bad-<stamp> (kept); None if there was no file."""
    path = Path(path)
    if not path.exists():
        return None
    target = path.with_name(f"{path.name}.bad-{datetime.now().strftime('%Y%m%d-%H%M%S')}")
    os.replace(path, target)
    return target
