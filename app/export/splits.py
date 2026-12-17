"""Train / valid / test by site and dive date (spec §Outputs, Lead call D43).

Site and dive date come from the source file name, ReefCheck style `<site>-<yy>-<mm>-<dd>-…`
(SPEC facts; a site may itself contain dashes), else from its folder's name, else the group is
the source file itself. Whole groups go to one split, so near-identical frames never leak
between sets. Groups are assigned largest first to the split furthest below its share of
70 / 20 / 10 frames; the same input always gives the same answer. With fewer than 3 groups a
fair split is impossible: each video is split by time instead (Nick, 2026-12-08: first 70 % of
its frames train, next 20 % valid, last 10 % test) and a warning says scores may read a little
high, as frames either side of a cut look alike.
"""

from __future__ import annotations

import re
from pathlib import Path

SPLITS = ("train", "valid", "test")
SHARES = {"train": 0.7, "valid": 0.2, "test": 0.1}
BY_TIME = "time in each video"
SITE_DATE = re.compile(r"^(?P<site>.+?)-(?P<yy>\d{2})-(?P<mm>\d{2})-(?P<dd>\d{2})(?:-|$)")


def site_date(source: str) -> str | None:
    """'<site> 20yy-mm-dd' from a file name, else from its folder's name, else None."""
    p = Path(source)
    for name in (p.stem, p.parent.name):
        m = SITE_DATE.match(name)
        if m:
            return f"{m['site']} 20{m['yy']}-{m['mm']}-{m['dd']}"
    return None


def assign(groups: dict[str, int]) -> dict[str, str]:
    """{group: split} for {group: frame count}: largest group first, each to the split with
    the largest shortfall against its share; then every split gets at least one group when
    there are 3 or more (the smallest group of the split with the most groups moves)."""
    total = sum(groups.values())
    have = dict.fromkeys(SPLITS, 0)
    out: dict[str, str] = {}
    for g in sorted(groups, key=lambda g: (-groups[g], g)):
        s = max(SPLITS, key=lambda s: (SHARES[s] * total - have[s], -SPLITS.index(s)))
        out[g], have[s] = s, have[s] + groups[g]
    if len(groups) >= 3:
        for empty in [s for s in reversed(SPLITS) if s not in out.values()]:
            donor = max(SPLITS, key=lambda s: sum(1 for v in out.values() if v == s))
            g = min((g for g in out if out[g] == donor), key=lambda g: (groups[g], g))
            out[g] = empty
    return out


def _when(f: dict) -> tuple:
    """A frame's place in its video: its time, else the number that ends its file name."""
    if f.get("timestamp_ms") is not None:
        return (0, f["timestamp_ms"], f["file"])
    m = re.search(r"(\d+)$", Path(f["file"]).stem)
    return (1, int(m[1]) if m else 0, f["file"])


def by_time(frames: list[dict]) -> dict[str, str]:
    """{file: split} cutting each video in time order: the first 70 % of its frames train, the next 20 % valid,
    the last 10 % test (rounded; a video of 3 frames or more gives valid and test at least one each, a video of
    2 gives train and valid, a still or a 1-frame video goes to train)."""
    videos: dict[str, list[dict]] = {}
    for f in frames:
        videos.setdefault(f["source"] or f["file"], []).append(f)
    out: dict[str, str] = {}
    for fs in videos.values():
        fs = sorted(fs, key=_when)
        n = len(fs)
        test = max(1, round(SHARES["test"] * n)) if n >= 3 else 0
        valid = max(1, round(SHARES["valid"] * n)) if n >= 2 else 0
        cut = n - valid - test
        for i, f in enumerate(fs):
            out[f["file"]] = "train" if i < cut else "valid" if i < cut + valid else "test"
    return out


def split(frames: list[dict]) -> dict:
    """frames: [{"file", "source", "timestamp_ms" (optional)}]. Returns {"by_frame": {file: split}, "groups":
    [{group, split, frames}], "grouped_by": "site and dive date" | BY_TIME, "warning": str | None}. Split by
    time, a group is "<video> [<split>]"."""
    by_site = {f["file"]: site_date(f["source"]) or f["source"] for f in frames}
    n_site = len(set(by_site.values()))
    if n_site < 3:
        where_f = by_time(frames)
        key = {f["file"]: f"{f['source'] or f['file']} [{where_f[f['file']]}]" for f in frames}
        counts: dict[str, int] = {}
        for g in key.values():
            counts[g] = counts.get(g, 0) + 1
        warning = (f"Only {n_site} site and dive date group(s): a fair split needs at least 3, so each video is "
                   "split by time (first 70 % train, next 20 % valid, last 10 % test). Frames either side of a cut "
                   "look alike, so scores may read a little high.")
        return {"by_frame": where_f,
                "groups": [{"group": g, "split": g.rsplit(" [", 1)[1][:-1], "frames": counts[g]}
                           for g in sorted(counts)],
                "grouped_by": BY_TIME, "warning": warning}
    counts = {}
    for g in by_site.values():
        counts[g] = counts.get(g, 0) + 1
    where = assign(counts)
    return {"by_frame": {f: where[g] for f, g in by_site.items()},
            "groups": [{"group": g, "split": where[g], "frames": counts[g]}
                       for g in sorted(counts)],
            "grouped_by": "site and dive date", "warning": None}
