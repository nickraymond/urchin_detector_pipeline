"""Saved class sets (Nick, 2026-12-01; docs/OWL_FLOW_SPEC.md step 1): a named copy of a classes.yaml,
saved from one project and loaded into another. Built-in sets ship in app/sam/class_sets/ (read only);
sets Nick saves live in <data_dir>/class_sets/, outside every project and outside git. Loading a set goes
through classes.save, so its ids are checked against the project's used ids (never renumbered or reused)."""

from __future__ import annotations

import re
from pathlib import Path

from app import sidecars
from app.sam import classes

BUILT_IN = Path(__file__).with_name("class_sets")
NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 ._-]{0,59}$")


class SetError(ValueError):
    """A set that cannot be saved or loaded; the message says what to fix."""


def saved_dir(data_dir: Path) -> Path:
    return Path(data_dir) / "class_sets"


def list_sets(data_dir: Path) -> list[dict]:
    """[{name, built_in, edited}], built-in sets first, each group by name. A built-in set Nick edited (saved under
    its name, D125k) is listed once, as edited: the saved copy is the one loaded."""
    d = saved_dir(data_dir)
    saved = [p.stem for p in sorted(sidecars.real(d.glob("*.yaml")))] if d.is_dir() else []
    built = [p.stem for p in sorted(sidecars.real(BUILT_IN.glob("*.yaml")))]
    return ([{"name": n, "built_in": True, "edited": n in saved} for n in built]
            + [{"name": n, "built_in": False, "edited": False} for n in saved if n not in built])


def _path(data_dir: Path, name: str) -> Path:
    if not NAME.match(name or ""):
        raise SetError("A set name is 1-60 letters, digits, spaces, dots, dashes or underscores.")
    for p in (saved_dir(data_dir) / f"{name}.yaml", BUILT_IN / f"{name}.yaml"):   # an edited built-in set first
        if p.is_file():
            return p
    raise SetError(f"No class set named {name!r}.")


def reset_built_in(data_dir: Path, name: str) -> Path:
    """QE 14's nit on 252: an edited built-in set (D125k) goes back to the built-in one. Nothing is erased: the edited
    copy moves to <data_dir>/class_sets/replaced/<name>.<time>.yaml, where it can be copied back. Projects keep their
    own classes.yaml (a set is used only when loaded). Returns where the edited copy went."""
    import time
    if not NAME.match(name or ""):   # QE 14 on 271: the name is checked before any path is built from it
        raise SetError("A set name is 1-60 letters, digits, spaces, dots, dashes or underscores.")
    if not (BUILT_IN / f"{name}.yaml").is_file():
        raise SetError(f"{name!r} is not a built-in set: only an edited built-in set can be reset.")
    edited = saved_dir(data_dir) / f"{name}.yaml"
    if not edited.is_file():
        raise SetError(f"Set {name!r} is not edited: it is the built-in one already.")
    dest = saved_dir(data_dir) / "replaced" / f"{name}.{time.strftime('%Y%m%d-%H%M%S')}.yaml"
    dest.parent.mkdir(parents=True, exist_ok=True)
    edited.replace(dest)
    return dest


def save_set(data_dir: Path, folder: Path, name: str, shown: str | None = None) -> Path:
    """Save set `name` (a saved set of that name is replaced): the classes as shown on the Classes page when
    `shown` is given (the class form's JSON {settings, classes}, checked as a save would be), else the project's
    classes.yaml. The project's own file is not changed. A built-in set's name is allowed (Nick 2026-12-02, "do
    not lock them, just let me edit and modify them", D125k): the copy goes to the data dir and is the one listed
    and loaded from then on; the built-in file in the app is never changed."""
    if not NAME.match(name or ""):
        raise SetError("A set name is 1-60 letters, digits, spaces, dots, dashes or underscores.")
    if shown is not None:
        import json
        try:
            form = json.loads(shown)
            text = classes.dump({"settings": form["settings"], "classes": form["classes"]})
            data = classes.parse(text)   # the same checks as saving the project's file
        except (ValueError, KeyError, TypeError) as e:
            msg = "; ".join(m for _, m in e.errors) if isinstance(e, classes.ClassesError) else str(e)
            raise SetError(f"The classes on the page have problems, not saved as a set: {msg}") from e
    else:
        cls = classes.read(folder)
        if not cls["data"]:
            raise SetError("This project's classes.yaml has problems; fix them before saving it as a set.")
        data = cls["data"]
    p = saved_dir(data_dir) / f"{name}.yaml"
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(classes.dump(data))
    tmp.replace(p)
    return p


CURRENT = "class_set.json"   # D125k: the set this project's classes came from (loaded or saved), shown selected


def current(folder: Path) -> str:
    import json
    try:
        return str(json.loads((Path(folder) / CURRENT).read_text()).get("name") or "")
    except (OSError, ValueError, AttributeError):
        return ""


def remember(folder: Path, name: str) -> None:
    import json
    p = Path(folder) / CURRENT
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps({"name": name}))
    tmp.replace(p)


def in_use(folder: Path) -> bool:
    """The project already has SAM results or label review state: its classes are in use."""
    import sqlite3

    from app.sam import results
    raw = results.raw_dir(folder)
    if raw.is_dir() and sidecars.real(raw.glob("*.json")):
        return True
    p = Path(folder).absolute() / "state.sqlite"
    if not p.is_file():
        return False
    conn = sqlite3.connect(p.as_uri() + "?mode=ro", uri=True, timeout=10)
    try:
        for table in ("mask_review", "frame_review"):
            if conn.execute("SELECT 1 FROM sqlite_master WHERE name = ?", (table,)).fetchone() and \
                    conn.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone():
                return True
        return False
    finally:
        conn.close()


def load_set(data_dir: Path, folder: Path, name: str) -> None:
    """Make set `name` this project's classes.yaml. Refused on a project whose classes are in use (D125a, Lead call
    on QE 14's PR 228 FAIL: a set renames and drops classes, so tagged masks would leave review and export;
    the spec loads a set "into a new project"). Nothing is written when it is refused."""
    path = _path(data_dir, name)
    if in_use(folder):
        raise SetError("This project already has SAM results or reviewed labels, so a set cannot replace its "
                       "classes (tagged masks would drop out of review and export). Load the set into a new "
                       "project, or edit the classes below.")
    classes.save(folder, path.read_text())
    remember(folder, name)
