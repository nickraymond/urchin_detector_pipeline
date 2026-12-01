"""The "screen" job kind on app/jobctl (D100): pause, resume, cancel and schedule come from the
job module. Params are plain data: the project folder, its videos, the prompts and the settings.
Progress is counted from the index on disk (D33), in windows of `every_s` seconds."""

from __future__ import annotations

from pathlib import Path

from app.jobctl import Kind
from app.screen import index

MODEL_HOOK: str | None = None   # tests: "module:Class", a stand-in for OWLv2


def params(folder: Path, videos: list[dict], prompts: list[str], every_s: float = index.EVERY_S,
           duplicate_distance: int = 4) -> dict:
    prompts = [p.strip() for p in prompts if p and p.strip()]
    if not prompts:
        raise ValueError("Give at least one class to look for.")
    if not videos:
        raise ValueError("This project has no videos to screen; add some on the Ingest page.")
    if not 0.5 <= float(every_s) <= 60:
        raise ValueError("One still per window: the window must be 0.5 to 60 s.")
    return {"folder": str(folder),
            "videos": [{"path": v["path"], "path_code": v["path_code"],
                        "duration_s": float(v["duration_s"] or 0)} for v in videos],
            "prompts": list(dict.fromkeys(prompts)),
            "settings": {"model_id": index.MODEL_ID, "size": index.SIZE,
                         "every_s": float(every_s), "top_k": index.TOP_K,
                         "box_min": index.BOX_MIN},
            "duplicate_distance": int(duplicate_distance),
            "model_hook": MODEL_HOOK}


def build_job(p: dict) -> dict:
    """The worker's job file: the params plus the device from the job's limits (D36)."""
    from app.stages import label
    dev = "cpu" if p.get("model_hook") else label.pick_device(p.get("limits") or {})
    return {**p, "model_id": p["settings"]["model_id"], "device": p.get("device") or dev}


def progress(p: dict) -> tuple[int, int]:
    folder = Path(p["folder"])
    idx = index.read_index(folder)
    if idx is not None and idx.get("key") != index.settings_key(p["settings"]):
        return 0, sum(index.windows(v["duration_s"], p["settings"]["every_s"]) for v in p["videos"])
    return index.progress(folder, p["videos"], p["settings"]["every_s"])


def rescreen_params(folder: Path, videos: list[dict], prompts: list[str]) -> dict:
    """Bite 4: score these prompts on every saved still from the index (no decode)."""
    p = params(folder, videos, prompts)
    return {k: p[k] for k in ("folder", "videos", "prompts", "settings", "model_hook")}


def rescreen_progress(p: dict) -> tuple[int, int]:
    folder = Path(p["folder"])
    vids = [v for v in p["videos"] if index.read_stills(folder, v["path_code"])]
    done = sum(all(all(q in (r.get("scores") or {}) for q in p["prompts"])
                   for r in index.read_stills(folder, v["path_code"]) if r["status"] == "screened")
               for v in vids)
    return done, len(vids)


def rescreen_kind() -> Kind:
    return Kind("rescreen", module="app.screen.rescreen_worker", prepare=build_job,
                progress=rescreen_progress, env={"PYTORCH_ENABLE_MPS_FALLBACK": "1", "HF_HUB_OFFLINE": "1"},
                item="video")


def screen_kind() -> Kind:
    return Kind("screen", module="app.screen.worker", prepare=build_job, progress=progress,
                env={"PYTORCH_ENABLE_MPS_FALLBACK": "1", "HF_HUB_OFFLINE": "1"}, item="still")
