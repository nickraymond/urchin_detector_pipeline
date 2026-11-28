"""The model list (S9 bite 4): /p/<name>/models. Every trained model with kind, type, size, dataset version, date,
key scores, file size and status from its files (app/evaluate/listing.py); a stale eval is called out (QE PR 121);
notes in Nick's words; archive hides a model (never removes it); Evaluate starts the `evaluate` job (D90).
`register` gets the helpers of create_app it needs."""

from __future__ import annotations

from urllib.parse import urlencode

from fastapi import Form, Request
from fastapi.responses import HTMLResponse, RedirectResponse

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

    @app.post("/p/{name}/models/{model_id}/evaluate")
    def models_evaluate(request: Request, name: str, model_id: str):
        """Evaluate on the model's own version's test split (D90); refused with the reason params gives."""
        def work(cfg, info, conn):
            folder, jc = info["folder"], jobctl(cfg)
            _, back = model_or_back(name, folder, model_id)
            if back:
                return back
            if job_view(jc.latest("evaluate", str(folder))).get("state") in BUSY:
                return RedirectResponse(page_url(name, error="An evaluation of this project is waiting or "
                                                             "running: let it finish, or cancel it, first."),
                                        status_code=303)
            try:
                p = eval_runs.params(folder, model_id)
            except JobError as e:
                return RedirectResponse(page_url(name, error=str(e)), status_code=303)
            jc.submit("evaluate", p, project=str(folder))
            return RedirectResponse(page_url(name) + f"#{model_id}", status_code=303)
        return with_project(request, name, work)
