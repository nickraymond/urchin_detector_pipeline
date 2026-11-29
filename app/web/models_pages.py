"""The model list (S9 bite 4): /p/<name>/models. Every trained model with kind, type, size, dataset version, date,
key scores, file size and status from its files (app/evaluate/listing.py); a stale eval is called out (QE PR 121);
notes in Nick's words; archive hides a model (never removes it); Evaluate starts the `evaluate` job (D90).
Bite 3: /p/<name>/models/<id>/eval/<key> shows one eval's test frames, worst first, in the large viewer.
Bite 7b: /p/<name>/sizes is the combined view (D96, D99): sensor width x tile size, ms per frame per board, the
share within +/-20 % and recall by urchin size; it starts the sensor-width evals.
`register` gets the helpers of create_app it needs."""

from __future__ import annotations

from urllib.parse import quote, urlencode

from fastapi import Form, Request
from fastapi.responses import HTMLResponse, PlainTextResponse, RedirectResponse, Response

from app.evaluate import combined
from app.evaluate import frames as eval_frames
from app.evaluate import listing
from app.evaluate import run as eval_runs
from app.jobctl import JobError
from app.train import models

BUSY = ("scheduled", "queued", "running", "pausing", "paused", "interrupted")


def register(app, templates, with_project, jobctl, job_view) -> None:
    def page_url(name: str, **query) -> str:
        return f"/p/{name}/models" + ("?" + urlencode({k: v for k, v in query.items() if v}) if query else "")

    @app.get("/p/{name}/models", response_class=HTMLResponse)
    def models_page(request: Request, name: str, error: str = "", archived: int = 0):
        def work(cfg, info, conn):
            rows = listing.rows(info["folder"], cfg.data_dir, show_archived=bool(archived))
            hidden = sum(1 for _ in models.list_ids(info["folder"])) - len(rows) if not archived else 0
            return templates.TemplateResponse(request, "models.html", {
                "cfg": cfg, "info": info, "error": error, "models": rows, "show_archived": bool(archived),
                "hidden": hidden, "notes_max": listing.NOTES_MAX, "key_scores": listing.KEY_SCORES,
                "job": job_view(jobctl(cfg).latest("evaluate", str(info["folder"])))})
        return with_project(request, name, work)

    def model_or_back(name: str, folder, model_id: str):
        try:
            return models.model_dir(folder, model_id), None
        except models.ModelError as e:
            return None, RedirectResponse(page_url(name, error=str(e)), status_code=303)

    @app.post("/p/{name}/models/{model_id}/notes")
    def models_notes(request: Request, name: str, model_id: str, notes: str = Form("")):
        def work(cfg, info, conn):
            mdir, back = model_or_back(name, info["folder"], model_id)
            if back:
                return back
            try:
                listing.write_notes(mdir, notes)
            except ValueError as e:
                return RedirectResponse(page_url(name, error=f"{model_id}: {e}"), status_code=303)
            return RedirectResponse(page_url(name) + f"#{model_id}", status_code=303)
        return with_project(request, name, work)

    @app.post("/p/{name}/models/{model_id}/archive")
    def models_archive(request: Request, name: str, model_id: str, archive: str = Form("1")):
        """Archive hides the model from the list (and later from compare); it never removes a file."""
        def work(cfg, info, conn):
            mdir, back = model_or_back(name, info["folder"], model_id)
            if back:
                return back
            listing.set_archived(mdir, archive == "1")
            return RedirectResponse(page_url(name, archived=0 if archive == "1" else 1), status_code=303)
        return with_project(request, name, work)

    def sizes_url(name: str, **query) -> str:
        return f"/p/{name}/sizes" + ("?" + urlencode({k: v for k, v in query.items() if v}) if query else "")

    @app.get("/p/{name}/sizes", response_class=HTMLResponse)
    def sizes_page(request: Request, name: str, error: str = ""):
        """S9 bite 7b (D96, D99): the combined view; reads files only."""
        def work(cfg, info, conn):
            data = combined.pairs(info["folder"], cfg.bench_dirs)
            by_class = {c: combined.sorted_for(data["rows"], c) for c in sorted(
                {c for r in data["rows"] for c in r["within_20"]}, key=int)}
            return templates.TemplateResponse(request, "sizes.html", {
                "cfg": cfg, "info": info, "error": error, "data": data, "by_class": by_class,
                "bench_dirs": cfg.bench_dirs, "widths_min": min(eval_runs.SENSOR_WIDTHS),
                "job": job_view(jobctl(cfg).latest("evaluate", str(info["folder"])))})
        return with_project(request, name, work)

    @app.post("/p/{name}/models/{model_id}/evaluate")
    def models_evaluate(request: Request, name: str, model_id: str, sensor_width: str = Form(""),
                        back_to: str = Form(""), test_set: str = Form("")):
        """Evaluate on the model's own version's test split (D90), or at a simulated sensor width (D96, from the
        combined view); refused with the reason params gives."""
        def work(cfg, info, conn):
            folder, jc = info["folder"], jobctl(cfg)
            sizes = back_to == "sizes"
            to = (lambda **q: sizes_url(name, **q)) if sizes else (lambda **q: page_url(name, **q))
            _, back = model_or_back(name, folder, model_id)
            if back:
                return back
            if job_view(jc.latest("evaluate", str(folder))).get("state") in BUSY:
                return RedirectResponse(to(error="An evaluation of this project is waiting or "
                                                 "running: let it finish, or cancel it, first."),
                                        status_code=303)
            if sensor_width and not sensor_width.isdigit():
                return RedirectResponse(to(error=f"Sensor width {sensor_width!r} is not a whole number of px."),
                                        status_code=303)
            try:
                p = eval_runs.params(folder, model_id, sensor_width=int(sensor_width) if sensor_width else None,
                                     test_set=test_set or None)
            except JobError as e:
                return RedirectResponse(to(error=str(e)), status_code=303)
            jc.submit("evaluate", p, project=str(folder))
            return RedirectResponse(to() + ("" if sizes else f"#{model_id}"), status_code=303)
        return with_project(request, name, work)

    @app.get("/p/{name}/models/{model_id}/eval/{key}", response_class=HTMLResponse)
    def eval_frames_page(request: Request, name: str, model_id: str, key: str, sort: str = "count"):
        """S9 bite 3: every test frame of one eval with its true and predicted boxes, worst first."""
        def work(cfg, info, conn):
            try:
                data = eval_frames.load(info["folder"], model_id, key)
            except (models.ModelError, eval_frames.FramesError) as e:
                return RedirectResponse(page_url(name, error=str(e)), status_code=303)
            sort_by = sort if sort in eval_frames.SORTS else "count"
            rows = eval_frames.rows(data, sort_by)
            base = f"/p/{name}/models/{model_id}/eval/{key}/frame/"
            viewer = [{"file": r["file"], "src": base + quote(r["file"]),
                       "caption": f"{r['file']} · count error {r['count_error']} · missed {r['missed']} · "
                                  f"false {r['false']}"} for r in rows]
            return templates.TemplateResponse(request, "eval_frames.html", {
                "cfg": cfg, "info": info, "model_id": model_id, "key": key, "ev": data["eval"], "rows": rows,
                "sort": sort_by, "sorts": {k: v[0] for k, v in eval_frames.SORTS.items()}, "viewer": viewer,
                "colours": {k: "#%02x%02x%02x" % v for k, v in eval_frames.COLOURS.items()}})
        return with_project(request, name, work)

    @app.get("/p/{name}/models/{model_id}/eval/{key}/frame/{file}")
    def eval_frame_image(request: Request, name: str, model_id: str, key: str, file: str):
        def work(cfg, info, conn):
            try:
                data = eval_frames.load(info["folder"], model_id, key)
                return Response(eval_frames.overlay(data, file), media_type="image/jpeg")
            except (models.ModelError, eval_frames.FramesError, OSError) as e:
                return PlainTextResponse(str(e), status_code=404)
        return with_project(request, name, work)
