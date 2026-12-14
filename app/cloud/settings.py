"""The [cloud] table of config.local.toml (Build 4, D161, D165).

    [cloud]
    dashboard_url = "https://<the dashboard's host>"
    staff_key_file = "~/.nereus/staff_key"      # one line: the staff API key; chmod 600

The key itself is never written in config.local.toml or anywhere in the repo (SPEC hard constraint 2): the file
named here holds it, outside the repo, readable by its owner only. Nothing here raises: problems are plain
messages with a fix, as in app/config.py.
"""

from __future__ import annotations

import os
import stat
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

LOCAL_HOSTS = ("127.0.0.1", "localhost", "::1")
REPO = Path(__file__).resolve().parents[2]
OWNER_MODES = os.name != "nt"      # Windows has no owner / group / other bits: st_mode says nothing there


@dataclass
class Cloud:
    dashboard_url: str | None = None
    staff_key_file: Path | None = None
    auto_convert: bool = True      # D174: convert waiting uploads while the app is open
    problems: list[str] = field(default_factory=list)

    @property
    def configured(self) -> bool:
        return bool(self.dashboard_url and self.staff_key_file) and not self.problems


def url_problem(url: str) -> str | None:
    """Why this base URL is refused, or None. The staff key rides on every call, so plain http is taken for
    this laptop's own addresses only (the stand-in)."""
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return f"dashboard_url {url!r} is not a web address. Fix: write it as https://<host>."
    if parts.scheme == "http" and parts.hostname not in LOCAL_HOSTS:
        return (f"dashboard_url {url!r} is plain http, which would send the staff key unprotected. "
                "Fix: use https:// (http is taken for 127.0.0.1 and localhost only).")
    if parts.query or parts.fragment or parts.username or parts.password:
        return f"dashboard_url {url!r} must be only the address, with no ?query, #part or user:password@."
    return None


def parse(raw) -> Cloud:
    """The [cloud] table as tomllib gave it (None when the table is absent: cloud is then simply off)."""
    cloud = Cloud()
    if raw is None:
        return cloud
    if not isinstance(raw, dict):
        cloud.problems.append("[cloud] in config.local.toml must be a table; see config.example.toml.")
        return cloud
    url, key_file = raw.get("dashboard_url"), raw.get("staff_key_file")
    if "staff_key" in raw:
        cloud.problems.append("[cloud] staff_key is not taken: a key must not sit in config.local.toml. Fix: put the "
                              "key in its own file outside the repo and name that file as staff_key_file.")
    if not isinstance(url, str) or not url.strip():
        cloud.problems.append("[cloud] has no dashboard_url. Fix: set it to the dashboard's https address.")
    elif problem := url_problem(url.strip()):
        cloud.problems.append("[cloud] " + problem)
    else:
        cloud.dashboard_url = url.strip().rstrip("/")
    if not isinstance(key_file, str) or not key_file.strip():
        cloud.problems.append("[cloud] has no staff_key_file. Fix: set it to a file outside the repo that holds "
                              "the staff API key on one line.")
    else:
        cloud.staff_key_file = Path(key_file).expanduser()
    if not isinstance(raw.get("auto_convert", True), bool):
        cloud.problems.append("[cloud] auto_convert must be true or false.")
    else:
        cloud.auto_convert = raw.get("auto_convert", True)
    return cloud


def read_key(path: Path, repo: Path = REPO) -> tuple[str | None, str | None]:
    """(key, None) or (None, problem with a fix). Refuses a key file inside the repo (it could be committed) and,
    where the system has owner / group / other permissions, one that other users can read."""
    path = Path(path).expanduser()
    try:
        inside = path.resolve().is_relative_to(Path(repo).resolve())
    except OSError:
        inside = False
    if inside:
        return None, (f"The staff key file {path} is inside the repo folder. Fix: move it outside the repo, for "
                      "example to ~/.nereus/staff_key, and name it there as staff_key_file.")
    try:
        mode = path.stat().st_mode
        text = path.read_text().strip()
    except (OSError, UnicodeDecodeError) as e:
        return None, (f"Cannot read the staff key file {path}: {getattr(e, 'strerror', None) or e}. Fix: create it "
                      "with the staff API key on one line, then `chmod 600` it.")
    if OWNER_MODES and mode & (stat.S_IRWXG | stat.S_IRWXO):
        return None, f"The staff key file {path} can be read by other users. Fix: run `chmod 600 {path}`."
    if not text or len(text.split()) != 1:
        return None, f"The staff key file {path} must hold the key alone, on one line."
    return text, None
