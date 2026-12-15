"""Build 4, SI bite 4b: Publish a project's labels to Nereus as one result set, as a job (D175).

`what` is "auto" (every kept frame with SAM results, as unreviewed auto-labels: `app/export/rawlabels.py`) or
"reviewed" (the project's dataset export of accepted frames: `resultset.from_export`; review spot_checked, or full
when the person says they checked every class). Frames are matched to the
dashboard's media through Import's records in the folders the frames came from (D170). The set is first written
under `<project>/published/` and then sent over signed links (`app/cloud/publish.py`, D172); a stopped publish
carries on with the same set, and unchanged labels are never sent twice. The job file names the staff key file,
never the key.
"""

from __future__ import annotations

import json
import subprocess
from importlib import metadata
from pathlib import Path

from app import db
from app.cloud import publish, resultset, settings
from app.cloud.client import Client, CloudError
from app.jobctl import worker as jw

WHAT = {"auto": "none",             # nobody accepted these frames
        # Accept marks every class of a frame as checked by itself, so an accepted frame was not necessarily looked
        # at class by class (D170): spot_checked, unless the person publishing says they checked every class.
        "reviewed": "spot_checked"}
DIR = "published"
# What a result set says made it. Nothing about the person or the Mac: no login, no host name (Nick, 2026-12-14; D180).
PRODUCED_BY = "Nereus labeling machine"


def job_params(folder: Path, cloud: settings.Cloud, what: str, full: bool = False) -> dict:
    if what not in WHAT:
        raise ValueError(f"{what!r} is not something Publish sends")
    return {"folder": str(folder), "what": what, "review": "full" if full and what == "reviewed" else WHAT[what],
            "dashboard_url": cloud.dashboard_url,
            "staff_key_file": str(cloud.staff_key_file)}


def import_folders(conn) -> list[Path]:
    """The folders this project's frames came from that hold an Import record."""
    parents = {Path(r[0]).parent for r in conn.execute("SELECT DISTINCT video FROM frames WHERE video IS NOT NULL "
                                                       "AND video != ''")}
    return sorted(p for p in parents if (p / resultset.RECORD).is_file())


def generator(sam_model: str) -> dict:
    from app.screen import index        # the OWL model's id; needs numpy only
    return {"owl": index.MODEL_ID, "sam": sam_model, "rules": rules_version()}


def rules_version() -> str:
    """What tells one version of the app's label rules from another: the repo's commit, else the package version."""
    repo = Path(__file__).resolve().parents[2]
    try:
        r = subprocess.run(["git", "-C", str(repo), "rev-parse", "--short=12", "HEAD"], capture_output=True, text=True,
                           timeout=10)
        if r.returncode == 0 and r.stdout.strip():
            return f"urchin_detector_pipeline@{r.stdout.strip()}"
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        return f"urchin-detector-pipeline {metadata.version('urchin-detector-pipeline')}"
    except metadata.PackageNotFoundError:
        return "urchin-detector-pipeline, version unknown"


def labels_for(folder: Path, conn, what: str) -> tuple[dict, str]:
    """(labels for resultset.build, the SAM model's name)."""
    from app.sam import classes
    data = classes.read(folder)["data"]
    if data is None:
        raise resultset.ResultSetError("The project's classes file has errors. Fix it on the Classes page first.")
    if what == "reviewed":
        if not (folder / "export" / "detector_coco.json").is_file():
            raise resultset.ResultSetError("No dataset export yet. Press Export on this page first.")
        return resultset.from_export(folder / "export"), data["settings"]["model"]
    from app.export import rawlabels
    return rawlabels.from_project(folder, conn, data["classes"]), data["settings"]["model"]


def area_classes(folder: Path) -> list[str]:
    from app.sam import classes
    data = classes.read(folder)["data"] or {"classes": []}
    return [c["name"] for c in data["classes"] if c["kind"] == "area"]


def count(n: int, thing: str) -> str:
    return f"{n} {thing}" + ("" if n == 1 else "s")


def history(folder: Path) -> list[dict]:
    """The sets under published/, newest first, as the page lists them."""
    out = []
    for state_file in (folder / DIR).glob(f"*/{publish.STATE}"):
        try:
            state = json.loads(state_file.read_text())
            manifest = json.loads((state_file.parent / publish.MANIFEST).read_text())
            out.append({"result_set_id": state.get("result_set_id"), "state": state.get("state"),
                        "key": state_file.parent.name, "withdrawn": state.get("withdrawn") or [],
                        "review": manifest.get("review"),
                        "produced_at": state.get("sent_at") or manifest.get("produced_at", ""),
                        "media": len(manifest.get("media_ids") or []), "folder": str(state_file.parent)})
        except (OSError, ValueError, AttributeError):
            continue
    return sorted(out, key=lambda r: r["produced_at"], reverse=True)


def main() -> None:
    job = jw.load_job()
    folder, what = Path(job["folder"]), job["what"]
    source, review = "auto_label", job["review"]
    key, problem = settings.read_key(Path(job["staff_key_file"]))
    if problem:
        jw.fail(problem)
    client = Client(job["dashboard_url"], key)
    jw.emit("loaded", seconds=0.0)
    conn = db.connect(folder / "state.sqlite")
    try:
        folders = import_folders(conn)
        if not folders:
            jw.fail("None of this project's frames came from Nereus, so there is nothing to publish. "
                    "Import media on Media Ingest first.")
        labels, sam_model = labels_for(folder, conn, what)
        doc, manifest, left_out = resultset.build(
            labels, resultset.load_records(folders), source=source, review=review, generator=generator(sam_model),
            produced_by=PRODUCED_BY)
    except resultset.ResultSetError as e:
        jw.fail(str(e))
    finally:
        conn.close()
    jw.emit("item", i=1, n=2, name="result set written", seconds=0.0)
    try:
        prepared = publish.prepare(folder / DIR, doc, manifest, doc["info"]["org_id"])
        before = json.loads((prepared / publish.STATE).read_text()).get("state")
        state = publish.publish(client, prepared)
    except CloudError as e:
        jw.fail(f"{e} Press Publish again: it carries on with the same result set.")
    jw.emit("item", i=2, n=2, name="sent", seconds=0.0)
    try:        # trust the stored files, not the answer: read the set back and compare (D181)
        checked = f"read back and matched ({count(publish.check(client, prepared), 'file')})"
    except CloudError as e:
        if e.code == "not_same":
            jw.fail(f"Published as {state['result_set_id']}, but it does not read back the same: {e} "
                    "Delete it from Nereus below and publish again.")
        checked = f"not read back ({e.code})"       # a dashboard without call 12, or no connection: said, not fatal
    notes = [f"{count(len(doc['images']), 'frame')}, {count(len(doc['annotations']), 'object')}"]
    if left_out:
        notes.append(f"{count(len(left_out), 'frame')} left out (not imported from Nereus)")
    if what == "reviewed" and area_classes(folder):
        # the dataset's label file holds objects only; its areas live in the mask PNGs, which are not sent
        notes.append("area classes (" + ", ".join(area_classes(folder)) + ") are not in the reviewed label file "
                     "and were not sent; Publish auto-labels sends them")
    if labels.get("untagged"):
        notes.append(f"{count(labels['untagged'], 'object')} with no class left out")
    head = (f"Already published as {state['result_set_id']}; nothing was sent" if before == "ready"
            else f"Published as {state['result_set_id']}")
    jw.emit("done", message=f"{head}: " + "; ".join([*notes, checked]))


def publish_kind():
    from app.jobctl import Kind
    return Kind("nereus_publish", module="app.stages.nereus_publish_worker", item="step", pausable=False)


if __name__ == "__main__":
    jw.run(main)
