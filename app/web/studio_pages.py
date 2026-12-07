"""Build 3 pages (S12): /p/<name>/studio/models, the start of Train (D135). Later bites add Train new, Training,
the Model page and Deploy. `register` gets the helpers of create_app it needs."""

from __future__ import annotations

from fastapi import Request
from fastapi.responses import HTMLResponse

from app.studio import models as studio_models


def register(app, templates, with_project) -> None:
    @app.get("/p/{name}/studio/models", response_class=HTMLResponse)
    def studio_models_page(request: Request, name: str):
        def work(cfg, info, conn):
            rows = studio_models.rows(info["folder"], cfg.data_dir)
            return templates.TemplateResponse(request, "studio_models.html", {"cfg": cfg, "info": info, "rows": rows})
        return with_project(request, name, work)
