"""Deploy for the BM camera (D238): its Model and Package steps inside the Deploy page, and the package's download. The
work is in app/studio/camera.py."""

from __future__ import annotations

from urllib.parse import urlencode

from fastapi import Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

from app.jobctl import JobError
from app.modeldefs import ModelDefError
from app.optimize import handoff, runs
from app.studio import camera
from app.studio import deploy as studio_deploy
from app.train import models


def page(templates, request, jc, folder, ctx: dict, step: int, number: int, key: str):
    """The Deploy page with the camera chosen: 2 Model types when asked for (it has one, so it is chosen already), 3 one
    of the runs ticked on Optimize, 4 its package."""
    name, by_id = ctx["info"]["name"], {r["id"]: r for r in ctx["rows"]}
    got = {"run": 0, "moving": None, "rows": []}
    try:
        got = camera.rows(folder, number)
    except runs.RunError as e:
        ctx["error"] = ctx["error"] or str(e)
    rows = [{**r, "m": by_id[r["model"]]} for r in got["rows"] if r["model"] in by_id]
    size = studio_deploy.sizes(folder, list({r["model"] for r in rows}), camera.BOARD)
    for r in rows:
        r["file"] = size.get(r["model"]) or {}
        if not r["file"].get("bytes") and (f := runs.int8_file(folder, r["model"])).is_file():
            r["file"] = {"bytes": f.stat().st_size, "estimated": True}
        r["too_big"] = camera.too_big(r["file"])
    one = camera.pick(rows, key)
    step = 2 if step == 2 else 4 if step == 4 and one and one["id"] == key else 3
    q = {"device": camera.KEY, "run": got["run"], "key": one["id"] if one else ""}
    here = f"/p/{name}/studio/deploy?" + urlencode({k: v for k, v in q.items() if v})
    pack = {}
    if step == 4:
        settings = handoff.one(folder, got["run"], one["id"])
        try:
            f = camera.built(folder, one["model"])
            title = camera.name_of(folder, one["model"], settings, f.read_bytes() if f else None)[0]
        except camera.PackError as e:
            title, ctx["error"] = "", str(e)
        pack = {"name": title, "state": camera.state(jc, folder, one["model"]), "run": got["run"], "key": one["id"]}
    return templates.TemplateResponse(request, "studio_deploy.html", {
        **ctx, "device": camera.KEY, "step": step, "types": list(camera.KINDS), "kinds": list(camera.KINDS),
        "runs": rows, "one": one, "moving": got["moving"], "pack": pack, "here": here},
        headers={"Cache-Control": "no-store"})


def register(app, with_project, jobctl) -> None:
    @app.post("/p/{name}/studio/deploy/package")
    async def camera_package(request: Request, name: str):
        """Download: the package's file, or its model's build started or going on (`camera.order`)."""
        try:
            body = await request.json()
        except ValueError:
            body = None

        def work(cfg, info, conn):
            try:
                if not isinstance(body, dict) or type(body.get("run")) is not int or not isinstance(body.get("key"), str):
                    raise camera.PackError("The page could not be read. Reload it.")
                return JSONResponse(camera.order(jobctl(cfg), cfg, info["folder"], body["run"], body["key"]))
            except (camera.PackError, runs.RunError, JobError, models.ModelError, ModelDefError) as e:
                return JSONResponse({"error": str(e)}, 400)
        return await run_in_threadpool(with_project, request, name, work)

    @app.get("/p/{name}/studio/deploy/package")
    def camera_package_state(request: Request, name: str, model: str = ""):
        def work(cfg, info, conn):
            if model not in models.list_ids(info["folder"]):
                return JSONResponse({"error": "That model is gone."}, 404)
            return JSONResponse(camera.state(jobctl(cfg), info["folder"], model), headers={"Cache-Control": "no-store"})
        return with_project(request, name, work)

    @app.get("/p/{name}/studio/deploy/package/file")
    def camera_package_file(request: Request, name: str, model: str = "", file: str = ""):
        def work(cfg, info, conn):
            p = camera.package(info["folder"], model, file)
            if p is None:
                return HTMLResponse("No such package.", 404)
            return FileResponse(p, filename=p.name, headers={"Cache-Control": "no-store"})
        return with_project(request, name, work)
