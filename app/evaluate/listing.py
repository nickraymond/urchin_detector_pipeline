"""The model list (S9 bite 4; DESIGN §Planned for S9): one row per trained model of a project, read from its files.

    status      from the files, never a stored field: training (no best.pt yet) -> trained (checkpoints/best.pt)
                -> evaluated (an eval/*/eval.json) -> converted (int8/model_int8.tflite and a targets/*/fit.json)
                -> bench tested (a bench run on a real unit, ended "done", whose models include a file of this
                model's folder). "picked" is S11's.
    evals       every eval of the model, newest first, with its key scores and whether it is stale: eval.json's
                weights_sha256 is not best.pt's sha256 any more (QE PR 121: a paused run resumed after it was
                evaluated). "own" marks an eval on the model's own test set (its dataset version and all its
                classes); one on another model's test set (S9 bite 5b, D93) is not the model's own score, so the
                list's headline and its stale line use own evals only (QE PR 173)
    notes       notes.txt, in Nick's words; archived: state.json {"archived": true}. Archive hides a row; nothing is
                ever removed.

App side only, no torch. The page is app/web/models_pages.py."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from app.datasets import versions
from app.fit.convert import build_again
from app.train import models

NOTES_MAX = 2000
KEY_SCORES = ("recall", "precision", "ap50", "within_20")   # D91's figures shown in the list, per class
SEG_SCORES = ("iou", "cover_within_10", "cover_error_mean_abs")   # S10 bite 2b: a segmenter's, per class


def _read_json(p: Path) -> dict | None:
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def notes(mdir: Path) -> str:
    p = Path(mdir) / "notes.txt"
    return p.read_text(encoding="utf-8").rstrip("\n") if p.is_file() else ""


def write_notes(mdir: Path, text: str) -> None:
    text = text.replace("\r\n", "\n").strip()
    if len(text) > NOTES_MAX:
        raise ValueError(f"Notes are at most {NOTES_MAX} characters ({len(text)} given).")
    tmp = Path(mdir) / ".notes.txt.tmp"
    tmp.write_text(text + ("\n" if text else ""), encoding="utf-8")
    os.replace(tmp, Path(mdir) / "notes.txt")


def archived(mdir: Path) -> bool:
    return bool((_read_json(Path(mdir) / "state.json") or {}).get("archived"))


def set_archived(mdir: Path, value: bool) -> None:
    state = _read_json(Path(mdir) / "state.json") or {}
    state["archived"] = bool(value)
    models.write_json(Path(mdir) / "state.json", state)


def evals(mdir: Path, best_sha: str | None, version: int | None = None) -> list[dict]:
    """Every finished eval (eval.json present), newest first, with its key scores per class, staleness and whether
    it is on the model's own test set (eval.json's version is the model's and it has no model_class_ids)."""
    out = []
    for d in sorted((Path(mdir) / "eval").glob("*/eval.json")) if (Path(mdir) / "eval").is_dir() else []:
        ev = _read_json(d)
        if ev is None:
            continue
        m = _read_json(d.parent / "metrics.json") or {}
        keys = SEG_SCORES if ev.get("kind") == "segmenter" else KEY_SCORES
        scores = {c: {k: (fig.get(k) or {}).get("value") for k in keys}
                  for c, fig in (m.get("classes") or {}).items()}
        out.append({"key": d.parent.name, "ended": ev.get("ended", ""), "frames": ev.get("frames"),
                    "sensor_width": ev.get("sensor_width"), "scores": scores, "kind": ev.get("kind", "detector"),
                    "stale": bool(best_sha and ev.get("weights_sha256") != best_sha),
                    "own": ev.get("version") == version and "model_class_ids" not in ev and not ev.get("outside"),
                    "outside": (ev.get("outside") or {}).get("label")})      # D115: never a version's test figures
    return sorted(out, key=lambda e: (e["ended"], e["key"]), reverse=True)    # a -b re-eval sorts after its base


def stale_sets(ev: list[dict]) -> list[str]:
    """Test sets none of whose evals scored today's best.pt (newest stale key of each): re-evaluating one adds an
    eval keyed -b<sha> beside the stale one (run.params), after which that test set is no longer listed here."""
    sets: dict[str, list[dict]] = {}
    for e in (e for e in ev if e["own"]):          # newest first; another set's is re-run from Compare
        sets.setdefault(re.sub(r"-b[0-9a-f]{8}$", "", e["key"]), []).append(e)
    return [group[0]["key"] for group in sets.values() if all(e["stale"] for e in group)]


def bench_tested(data_dir, mdir: Path) -> list[str]:
    """Run ids of bench runs on a real unit that ended "done" and timed a file of this model's folder."""
    top = Path(data_dir) / "bench" if data_dir else None
    if not top or not top.is_dir():
        return []
    mine, out = Path(mdir).resolve(), []
    for p in sorted(top.glob("*/run.json")):
        run = _read_json(p) or {}
        if run.get("fake") or run.get("outcome") != "done":
            continue
        if any(Path(m.get("path", "")).resolve().is_relative_to(mine) for m in run.get("models") or []):
            out.append(p.parent.name)
    return out


def fitted(mdir: Path) -> list[dict]:
    """S11: the model's 8-bit files per export size and camera (app/fit/trained.py), Pi / N6 / AE3 order."""
    order = {"pi": 0, "n6": 1, "ae3": 2}
    out = []
    for f in Path(mdir).glob("fit/*/targets/*/fit.json"):
        try:
            fit = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        out.append({"px": (fit.get("input") or [0])[0], "camera": f.parent.name, "converts": bool(fit.get("converts")),
                    "again": build_again(fit),
                    "folder": str(f.parents[2])})
    return sorted(out, key=lambda r: (r["px"], order.get(r["camera"], 9), r["camera"]))


def _last_round(mdir: Path, t: dict) -> str:
    """When the last round of a run brought in (D258) ended; such a model has no run record of the app's own."""
    lines = models.read_lines(mdir / "rounds.jsonl") if t.get("brought_in") else []
    return str(lines[-1].get("at") or "") if lines else ""


def row(folder: Path, mid: str, data_dir=None) -> dict:
    mdir = models.root(folder) / mid
    try:
        rec = models.read_recipe(mdir)
    except models.ModelError as e:
        return {"id": mid, "error": str(e), "archived": archived(mdir), "notes": notes(mdir)}
    arch, t = rec.get("arch", {}), rec.get("train", {})
    best = mdir / "checkpoints" / "best.pt"
    best_sha = versions.sha256_file(best) if best.is_file() else None
    version = (t.get("dataset") or {}).get("version")
    ev = evals(mdir, best_sha, int(version) if version is not None else None)
    fits = fitted(mdir)
    converted = bool(fits) or ((mdir / "int8" / "model_int8.tflite").is_file()
                               and any((mdir / "targets").glob("*/fit.json")))
    benched = bench_tested(data_dir, mdir)
    status = ("bench tested" if benched else "converted" if converted else "evaluated" if ev
              else "trained" if best_sha else "training")
    recorded = t.get("recorded") or [{}]
    return {"id": mid, "kind": arch.get("kind", ""), "type": t.get("model_type", arch.get("family", "")),
            "size": arch.get("size", ""), "input": t.get("tile"), "classes": arch.get("classes", []),
            # a segmenter's classes are "other" + the run's, and its scores are keyed by name (S10 bite 2b)
            "class_names": ({n: n for n in arch.get("classes", [])} if arch.get("kind") == "segmenter" else
                            {str(c): n for c, n in zip(t.get("class_ids") or [], arch.get("classes", []))}),
            "data": t.get("data", "project"), "version": version,
            "date": (recorded[0].get("at") or _last_round(mdir, t))[:16].replace("T", " "),
            "epochs": t.get("epochs"), "done": len(models.read_metrics(mdir)),
            "bytes": best.stat().st_size if best_sha else None, "status": status, "evals": ev,
            "stale": stale_sets(ev), "converted": converted, "fits": fits, "bench_runs": benched,
            "notes": notes(mdir), "archived": archived(mdir), "attributions": model_attributions(t)}


def model_attributions(t: dict) -> list[dict]:
    """QE PR 90: the outside sources the model owes attribution to; an unknown one says so instead of failing."""
    from app.datasets import outside
    try:
        return outside.attributions(t)
    except ValueError as e:
        return [{"key": "?", "licence": "?", "attribution": str(e)}]


def rows(folder: Path, data_dir=None, show_archived: bool = False) -> list[dict]:
    """Newest model first; archived ones only when asked."""
    out = [row(folder, mid, data_dir) for mid in models.list_ids(folder)[::-1]]
    return out if show_archived else [r for r in out if not r["archived"]]
