"""Dataset (Annotate step 5, D189): the checked stills become one frozen dataset with its own ID, the input of Train.

The page (D216, app/annotate/split.py) hands the job the approved masks and each still's part; nothing is accepted then.
A call without a split (the flywheel) works as D189 did:

Which stills: every kept still with SAM results and nothing left to check (Clean up's own count, spotcheck.masks).
A still with a mask still to check is left out until it is checked. Create dataset is one job (`dataset`):

1. accept each of those stills for export, as Review's Enter does (state.accept); a still with an urchin that has no
   type (D18, sets with urchin types) is left out until it is typed (Review here instead), so Review never refuses one;
2. the export (app/export/writers.run) with its checks;
3. freeze (app/datasets/versions.freeze) with the ID in the manifest.

IDs (Nick, 2026-12-08): "s-004" for masks from SAM ("d-" is kept for box-only sets, which the export cannot make yet),
numbered across every project of this data folder, one counter per letter. Frozen versions made before this step have
no ID and are not listed here (they stay on Advanced > Datasets).
"""

from __future__ import annotations

import re
from pathlib import Path

from app import project
from app.datasets import versions
from app.jobctl import Kind
from app.sam import classes, results

ID_RULE = re.compile(r"^([ds])-(\d{3,})$")
ACCEPT_S, EXPORT_S, FREEZE_S = 0.05, 0.25, 0.05      # per still; Lead call, to be measured on the Mac


def included(folder: Path, conn, files: list[str], class_list: list[dict]) -> list[str]:
    """The stills of `files` that go into the dataset: SAM results, nothing left to check and no urchin without its
    type (Review refuses to accept such a still, D18; Review here instead can type it)."""
    from app.export import writers
    from app.review import state
    # QC PR 326: the export takes every accepted kept still, so those count too (the page's total = the manifest's)
    done = {r["file"] for r in writers.accepted_frames(conn)}
    from app.annotate import phone, spotcheck
    # Partly covered on the phone: out until its box is redrawn (a still a person accepted since stays in, as the
    # export takes it)
    fix = {*phone.to_fix(folder, conn), *spotcheck.to_fix(folder, conn, files)}      # D215: an animal nobody drew yet
    waiting = {m["file"] for m in spotcheck.masks(folder, conn, files, class_list)[0] if m["kind"] == "to_check"}
    out = []
    for f in list(files) + sorted(done - set(files)):
        if f in fix:
            continue
        if f in done:
            out.append(f)
            continue
        if results.read(folder, f) is None:
            continue
        if f not in waiting and not state.final(folder, conn, f, class_list)["untagged"]:
            out.append(f)
    return out


def made(data_dir: Path, every: str = "") -> list[dict]:
    """Every dataset with an ID in this data folder, newest ID first: {"id", "name", "date", "created", "stills",
    "objects", "classes", "project", "number", "corrected_by" (D244)}. `every`: a project whose datasets without an ID are listed too, last,
    newest first, with "" for the ID."""
    out = []
    for name in project.list_projects(data_dir):
        for m in versions.list_versions(project.project_path(data_dir, name)):
            named = ID_RULE.match(m.get("dataset_id") or "")
            if not named and name != every:
                continue
            per = [sum(c["objects"].values()) for c in m["counts"]["classes"]]
            out.append({"id": m["dataset_id"] if named else "", "name": m.get("name") or "",
                        "date": (m.get("created") or "")[:10], "created": m.get("created") or "",
                        "stills": len(m["frames"]), "objects": sum(per), "classes": sum(1 for x in per if x),
                        "project": name, "number": m["number"], "corrected_by": (m.get("corrected_from") or {}).get("project", "")})
    return sorted(out, key=lambda d: (d["id"][:1], int(d["id"][2:] or 0), d["number"]), reverse=True)


def next_id(data_dir: Path, letter: str = "s") -> str:
    used = [int(ID_RULE.match(d["id"])[2]) for d in made(data_dir) if d["id"][0] == letter]
    return f"{letter}-{max(used, default=0) + 1:03d}"


def mine(data_dir: Path, folder: Path) -> list[dict]:
    """This project's datasets, and the versions it made of another project's (for the step strip's line)."""
    name = Path(folder).name
    return [d for d in made(data_dir) if name in (d["project"], d["corrected_by"])]


def seconds(n: int) -> float:
    return n * (ACCEPT_S + EXPORT_S + FREEZE_S)


def job_params(folder: Path, files: list[str], name: str, approved: dict | None = None,
               placed: dict | None = None, into: dict | None = None) -> dict:
    """The ID is not chosen here: the job takes the next one just before it freezes (QC PR 326: two jobs queued
    from two projects would otherwise get the same one; jobs run one at a time). So a name that is just an ID (the page fills in the next one) is no name. With `approved`
    and `placed` (the page, D216) the job takes those masks and that split and accepts nothing.
    With `into` (D244: {"project", "number", "letter", "seen"}) the stills go into that dataset's next version instead."""
    name = " ".join((name or "").split())
    if ID_RULE.match(name):
        name = ""
    if not files:
        raise ValueError("No still is fully checked yet: finish Clean up first.")
    if len(name) > versions.NAME_MAX:
        raise ValueError(f"The name is too long (at most {versions.NAME_MAX} characters).")
    return {"folder": str(folder), "files": list(files), "name": name, "letter": "s",
            **({"approved": approved, "placed": placed} if placed else {}),
            **({"approved": approved, "into": into} if into else {})}


def kind() -> Kind:
    return Kind("dataset", module="app.annotate.dataset_worker", item="still", pausable=False)

