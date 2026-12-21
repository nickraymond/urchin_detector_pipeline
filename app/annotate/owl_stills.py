"""OWL on stills (Annotate step 3, Label; D183): OWLv2's boxes for one project still, whatever made it (a Nereus
photo, a local photo, a sliced video still). This is what lets imported stills reach OWL and SAM at all: the older
screen (D100) only ever saw videos.

Each still's boxes are kept in <project>/owl_stills/<file>.json: {"prompts": [...], "box_min", "model_id",
"boxes": [[prompt, score, [x0, y0, x1, y1] fractions], ...], "crop": the camera's crop OWL saw (D199; absent = the
whole picture)}, every box from BOX_MIN (0.1), so a class's min score can
be changed on the page without running OWL again. A class counts a box when the box's prompt is one of its prompts and
the score is at least its min score (classes.yaml `min_score`, else classes.MIN_SCORE). SAM reads the same boxes
through app.screen.videos.boxes_for_frame. Nothing here imports torch."""

from __future__ import annotations

import json
import os
from pathlib import Path

from app.annotate import crops
from app.jobctl import Kind
from app.sam import classes
from app.screen import index

DIR = "owl_stills"
MODEL_HOOK: str | None = None   # tests: "module:Class", a stand-in for OWLv2 with a box head
OWL_S = 0.65     # seconds per still on the Apple GPU (D100: 0.63 s)
SAM_S = 14.4     # seconds per still for SAM 3 on the Apple GPU (D100: ~14 s per frame)


def path(folder: Path, file: str) -> Path:
    return Path(folder) / DIR / f"{file}.json"


def read(folder: Path, file: str) -> dict | None:
    try:
        d = json.loads(path(folder, file).read_text())
    except (OSError, ValueError):
        return None
    return d if isinstance(d, dict) and isinstance(d.get("boxes"), list) else None


def write(folder: Path, file: str, prompts: list[str], boxes: list, model_id: str,
          crop: list[float] | None = None) -> None:
    p = path(folder, file)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps({"prompts": list(prompts), "box_min": index.BOX_MIN, "model_id": model_id,
                               "boxes": boxes, **({"crop": crop} if crop else {})}))
    os.replace(tmp, p)


def prompt_min(class_list: list[dict]) -> dict[str, float]:
    """{prompt: the lowest min score of the classes that hold it} (a prompt shared by a sam_group counts once)."""
    out: dict[str, float] = {}
    for c in class_list:
        m = float(c.get("min_score", classes.MIN_SCORE))
        for p in c.get("prompts") or []:
            out[p] = min(out.get(p, m), m)
    return out


def kept_boxes(data: dict | None, class_list: list[dict]) -> list:
    """The saved boxes that some class counts (its prompt, at or above its min score)."""
    if not data:
        return []
    mins = prompt_min(class_list)
    return [b for b in data["boxes"] if b[0] in mins and b[1] >= mins[b[0]]]


def boxes(folder: Path, file: str) -> list | None:
    """This still's boxes for SAM and the page, by the project's classes; None when OWL never ran on it."""
    data = read(folder, file)
    if data is None:
        return None
    cls = classes.read(folder)
    return kept_boxes(data, cls["data"]["classes"]) if cls["data"] else []


def found(data: dict | None, class_list: list[dict]) -> dict[int, int]:
    """{class id: boxes it counts on this still}."""
    out = {}
    for c in class_list:
        m, ps = float(c.get("min_score", classes.MIN_SCORE)), set(c.get("prompts") or [])
        out[c["id"]] = sum(1 for b in (data or {}).get("boxes", []) if b[0] in ps and b[1] >= m)
    return out


def prompts_of(class_list: list[dict]) -> list[str]:
    return list(dict.fromkeys(p for c in class_list for p in c.get("prompts") or []))


def job_params(folder: Path, files: list[str], prompts: list[str]) -> dict:
    if not prompts:
        raise ValueError("Add a class first.")
    if not files:
        raise ValueError("No stills to label.")
    return {"folder": str(folder), "files": list(files), "prompts": list(prompts), "model_id": index.MODEL_ID,
            "model_hook": MODEL_HOOK}


def build_job(p: dict) -> dict:
    from app.stages import extract, label
    folder = Path(p["folder"])
    paths = {}
    for f in p["files"]:
        fp = extract.find_file(folder, f)
        if fp is None:
            raise label.LabelError(f"The file of still {f} is missing from the project folder.")
        paths[f] = str(fp)
    dev = "cpu" if p.get("model_hook") else label.pick_device(p.get("limits") or {})
    return {**p, "paths": paths, "device": p.get("device") or dev}


def todo(p: dict) -> list[str]:
    """The stills of the job that have no boxes yet for all of its prompts (a resumed job skips the rest), or
    whose boxes are from a crop that does not hold the camera's crop of now."""
    folder, want = Path(p["folder"]), set(p["prompts"])
    out, crop = [], crops.for_files(folder, p["files"])
    for f in p["files"]:
        d = read(folder, f)
        if d is None or not want <= set(d.get("prompts") or []) or d.get("model_id") != p["model_id"] \
                or not crops.covers(d.get("crop"), crop.get(f)):
            out.append(f)
    return out


def progress(p: dict) -> tuple[int, int]:
    return len(p["files"]) - len(todo(p)), len(p["files"])


def kind() -> Kind:
    return Kind("owl_stills", module="app.annotate.owl_stills_worker", prepare=build_job, progress=progress,
                env={"PYTORCH_ENABLE_MPS_FALLBACK": "1", "HF_HUB_OFFLINE": "1"}, item="still")


def seconds(n: int, sam: bool) -> float:
    return n * (OWL_S + (SAM_S if sam else 0))


CHAIN = ("owl_stills", "sam")


def chain_left(jobs: list[dict], job: dict) -> float | None:
    """Seconds left for Label's OWL + SAM pair that `job` belongs to: this job's own measured time left (else the
    estimate) plus the jobs queued after it in the same project. The header's job bar and Label's line both show
    this one number (Nick, 2026-12-16: "they should be the same thing ... the total time for the compute")."""
    if not job or job.get("kind") not in CHAIN:
        return None
    per = {"owl_stills": OWL_S, "sam": SAM_S}
    done, total = job.get("done") or 0, job.get("total") or len((job.get("params") or {}).get("files") or [])
    left_n = max(0, total - done)
    if job.get("state") in ("running", "pausing") and job.get("eta_s") and left_n:
        left = float(job["eta_s"])
        per[job["kind"]] = left / left_n            # the measured rate, for a later job of the same kind too
    else:
        left = per[job["kind"]] * left_n
    for j in jobs:
        if (j is not job and j.get("project") == job.get("project") and j.get("kind") in CHAIN
                and j.get("state") == "queued" and (j.get("id") or 0) > (job.get("id") or 0)):
            n = len((j.get("params") or {}).get("files") or []) or (j.get("total") or 0)
            left += per[j["kind"]] * n
    return left


def time_text(s: float) -> str:
    """"~1 s", "~15 s", "~2 min", "~3 h"."""
    if s < 60:
        return f"~{max(1, round(s))} s"
    if s < 5400:
        return f"~{max(1, round(s / 60))} min"
    return f"~{round(s / 3600)} h"
