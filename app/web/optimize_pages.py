"""Optimize (D221), step 03 between Train and Deploy: one page on the laptop and the phone, drawn by static/optimize.js
from `view`. The work is in app/optimize/."""

from __future__ import annotations

import time
from urllib.parse import urlencode

from fastapi import Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse, JSONResponse

from app.jobctl import JobError
from app.optimize import handoff, runs
from app.train import models


def register(app, templates, with_project, jobctl, model_rows) -> None:
    def state(cfg, info, have: str = "", groups: bool = False) -> dict:
        folder = info["folder"]
        v = runs.view(cfg, jobctl(cfg), folder)
        if v["state"] != "run" or groups:             # during a run only when "Change" asks for the choices
            v["groups"] = runs.choices(folder, model_rows(cfg, folder), cfg.data_dir)
        for t in have.split(","):                       # results never change once written: not sent twice
            if v.get("results", {}).get(t) and have.startswith(f'{v["run"]},'):
                v["results"][t] = None
        return v

    @app.get("/p/{name}/studio/optimize", response_class=HTMLResponse)
    def optimize_page(request: Request, name: str):
        def work(cfg, info, conn):
            return templates.TemplateResponse(request, "optimize.html", {"cfg": cfg, "info": info, "view": state(cfg, info)},
                                              headers={"Cache-Control": "no-store"})
        return with_project(request, name, work)

    @app.get("/p/{name}/studio/optimize/state")
    def optimize_state(request: Request, name: str, have: str = "", groups: int = 0):
        def work(cfg, info, conn):
            return JSONResponse(state(cfg, info, have, bool(groups)), headers={"Cache-Control": "no-store"})
        return with_project(request, name, work)

    async def said(request: Request, name: str, do):
        """One JSON order from the page: the new state, or {"error"}."""
        try:
            body = await request.json()
        except ValueError:
            body = None

        def work(cfg, info, conn):
            try:
                if not isinstance(body, dict):
                    raise runs.RunError("The page could not be read. Reload it.")
                return JSONResponse(do(cfg, info, body) or state(cfg, info))
            except (runs.RunError, JobError, models.ModelError) as e:
                return JSONResponse({"error": str(e)}, 400)
        return await run_in_threadpool(with_project, request, name, work)

    @app.post("/p/{name}/studio/optimize/run")
    async def optimize_run(request: Request, name: str):
        def do(cfg, info, body):
            folder = info["folder"]
            runs.start(cfg, jobctl(cfg), folder, runs.choices(folder, model_rows(cfg, folder), cfg.data_dir), body)
        return await said(request, name, do)

    @app.post("/p/{name}/studio/optimize/stop")
    async def optimize_stop(request: Request, name: str):
        def do(cfg, info, body):
            jc = jobctl(cfg)
            job = runs.busy(jc, info["folder"])
            if job:
                try:
                    jc.cancel(job["id"])
                except JobError:                          # it ended in the same moment
                    if runs.busy(jc, info["folder"]):
                        raise
            late = time.monotonic() + 15                  # the page goes on to the next run: wait until this one is gone
            while runs.busy(jc, info["folder"]):
                if time.monotonic() > late:
                    raise runs.RunError("The run is still stopping. Press Stop again in a moment.")
                time.sleep(.1)
        return await said(request, name, do)

    @app.post("/p/{name}/studio/optimize/resume")
    async def optimize_resume(request: Request, name: str):
        def do(cfg, info, body):
            jc = jobctl(cfg)
            job = runs.busy(jc, info["folder"])
            if job and job["state"] in ("paused", "interrupted"):
                jc.resume(job["id"])
        return await said(request, name, do)

    @app.post("/p/{name}/studio/optimize/pick")
    async def optimize_pick(request: Request, name: str):
        def do(cfg, info, body):
            runs.pick(info["folder"], body.get("run"), body.get("key"), body.get("on") is True)
            if body.get("deploy") is True:                  # ticked on Deploy: the models' settings files follow (D222)
                handoff.save(info["folder"], body["run"])
            return {"ok": True}
        return await said(request, name, do)

    @app.post("/p/{name}/studio/optimize/deploy")
    async def optimize_deploy(request: Request, name: str):
        """"Deploy N →": the ticked runs' settings are saved with their models, and Deploy opens on them (D222)."""
        def do(cfg, info, body):
            number = body.get("run")
            if type(number) is not int:
                raise runs.RunError("The page could not be read. Reload it.")
            keys = handoff.ticked(info["folder"], number)
            if not keys:
                raise runs.RunError("Tick a run.")
            handoff.save(info["folder"], number)
            kinds = ",".join(dict.fromkeys(k.split("/")[0] for k in keys))
            return {"to": "/studio/deploy?" + urlencode({"device": "n6", "types": kinds, "step": 3, "run": number,
                                                          "sets": ",".join(keys)})}
        return await said(request, name, do)
