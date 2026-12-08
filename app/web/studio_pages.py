"""Build 3 pages (S12): /p/<name>/studio/models, the start of Train (D135); Train new (bite 2, D134; its progress is on the Models list, UI review 1).
Deploy and Building (bite 4, D136). Later bites add the Model page and the station. `register` gets the helpers of create_app it needs."""

from __future__ import annotations

from pathlib import Path
from urllib.parse import urlencode

from fastapi import Form, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response

from app.datasets import loaders
from app.jobctl import JobError
from app.studio import deploy as studio_deploy
from app.studio import example as studio_example
from app.studio import firmware as studio_firmware
from app.studio import models as studio_models
from app.studio import station as studio_station
from app.studio import train as studio_train
from app.train import job as train_job
from app.train import models, starting

BUSY = ("scheduled", "queued", "running", "pausing", "paused", "interrupted")


def register(app, templates, with_project, jobctl, job_view) -> None:
    @app.get("/p/{name}/studio/models", response_class=HTMLResponse)
    def studio_models_page(request: Request, name: str):
        def work(cfg, info, conn):
            rows = model_rows(cfg, info["folder"])
            busy = training(cfg, info["folder"])
            return templates.TemplateResponse(request, "studio_models.html", {
                "cfg": cfg, "info": info, "rows": rows, "active": any(j["state"] in BUSY for j in busy.values()),
                "back": f"/p/{name}/studio/models"}, headers={"Cache-Control": "no-store"})
        return with_project(request, name, work)

    examples: dict = {}

    def example(folder: Path):
        """The example frame of the project's newest version, picked once per version (UI review 1)."""
        vs = studio_train.sets(folder)
        key = (str(folder), vs[0]["number"] if vs else None)
        if key not in examples:
            try:
                examples[key] = studio_example.pick(folder)
            except (OSError, ValueError, KeyError, loaders.DatasetError):
                examples[key] = None
        return examples[key]

    @app.get("/p/{name}/studio/new", response_class=HTMLResponse)
    def studio_new_page(request: Request, name: str, error: str = ""):
        def work(cfg, info, conn):
            ex = example(info["folder"])
            return templates.TemplateResponse(request, "studio_new.html", {
                "cfg": cfg, "info": info, "error": error, "sets": studio_train.sets(info["folder"]),
                "choices": studio_train.CHOICES, "example": bool(ex),
                "legend": studio_example.legend(ex) if ex else []})
        return with_project(request, name, work)

    @app.get("/p/{name}/studio/example/{kind}.jpg")
    def studio_example_image(request: Request, name: str, kind: str):
        def work(cfg, info, conn):
            ex = example(info["folder"])
            if ex is None or kind not in ("boxes", "outlines"):
                return Response(status_code=404)
            return Response(studio_example.render(ex, kind), media_type="image/jpeg",
                            headers={"Cache-Control": "private, max-age=3600"})
        return with_project(request, name, work)

    @app.post("/p/{name}/studio/new")
    async def studio_new_run(request: Request, name: str, version: int = Form(0)):
        picked = (await request.form()).getlist("types")

        def work(cfg, info, conn):
            folder, jc = info["folder"], jobctl(cfg)

            def back(problem: str):
                return RedirectResponse(f"/p/{name}/studio/new?" + urlencode({"error": problem}), status_code=303)
            if job_view(jc.latest("train", str(folder))).get("state") in BUSY:
                return back("A model is still training. Wait for it, or cancel it on the Models list.")
            try:
                planned = studio_train.plans(folder, version, picked, lambda: cfg.outside_data_dir)
                for _, recipe in planned:          # refused before any model exists
                    train_job.tool_python(recipe["train"]["trainer"], cfg.tools_dir)
            except (loaders.DatasetError, starting.StartError, models.ModelError, ValueError) as e:
                return back(str(e))
            for key, recipe in planned:
                mdir = models.create(folder, key, recipe)
                jc.submit("train", {"model_dir": str(mdir), "trainer": recipe["train"]["trainer"],
                                    "tools_dir": str(cfg.tools_dir)}, project=str(folder))
            return RedirectResponse(f"/p/{name}/studio/models", status_code=303)    # the new rows show at the top
        return with_project(request, name, work)

    def training(cfg, folder: Path) -> dict:
        """UI review 1 (Nick, 2026-12-08): training shows on the Models list, not a page of its own. Each model's
        newest train job as pages show it (state, buttons, time left); a cancelled one marks its model Stopped."""
        jobs = {}
        for j in reversed(jobctl(cfg).list()):       # oldest first, so the newest job of a model wins
            if j["kind"] == "train" and j.get("project") == str(folder) and not j["params"].get("estimate"):
                jobs[Path(j["params"].get("model_dir", "")).name] = j
        return {mid: job_view(j) for mid, j in jobs.items()}

    def model_rows(cfg, folder: Path) -> list[dict]:
        """The Models rows with each model's training job applied: a stopped or unfinished model is not deployable."""
        rows, jobs = studio_models.rows(folder, cfg.data_dir), training(cfg, folder)
        for r in rows:
            r.update(studio_models.progress(r, jobs.get(r["id"]), templates.env.globals["minutes"]))
        return rows

    @app.get("/p/{name}/studio/training")
    def studio_training_page(request: Request, name: str):
        return RedirectResponse(f"/p/{name}/studio/models", status_code=303)     # the old page's links still land

    @app.get("/p/{name}/studio/deploy", response_class=HTMLResponse)
    def studio_deploy_page(request: Request, name: str, model: str = "", error: str = ""):
        def work(cfg, info, conn):
            folder = info["folder"]
            choices = [r for r in model_rows(cfg, folder) if r["deployable"]]
            picked = next((r for r in choices if r["id"] == model), choices[0] if choices else None)
            ms = studio_deploy.speeds(folder, picked["id"], cfg.bench_dirs) if picked else {}
            return templates.TemplateResponse(request, "studio_deploy.html", {
                "cfg": cfg, "info": info, "error": error, "choices": choices, "picked": picked,
                "devices": [{"key": d, "name": n, "ms": ms.get(d)} for d, n in studio_models.DEVICES.items()],
                "px": studio_deploy.PX})
        return with_project(request, name, work)

    @app.post("/p/{name}/studio/deploy")
    async def studio_deploy_run(request: Request, name: str, model: str = Form("")):
        devices = (await request.form()).getlist("devices")

        def work(cfg, info, conn):
            folder = info["folder"]
            if model not in {r["id"] for r in model_rows(cfg, folder) if r["deployable"]}:
                return RedirectResponse(f"/p/{name}/studio/deploy?" + urlencode(
                    {"error": "Pick a trained model."}), status_code=303)
            try:
                studio_deploy.submit(jobctl(cfg), cfg, folder, model, devices)
            except (JobError, models.ModelError) as e:
                return RedirectResponse(f"/p/{name}/studio/deploy?" + urlencode(
                    {"model": model, "error": str(e)}), status_code=303)
            return RedirectResponse(f"/p/{name}/studio/building?" + urlencode(
                {"model": model, "devices": ",".join(d for d in studio_models.DEVICES if d in devices)}),
                status_code=303)
        return with_project(request, name, work)

    @app.get("/p/{name}/studio/building", response_class=HTMLResponse)
    def studio_building_page(request: Request, name: str, model: str = "", devices: str = ""):
        def work(cfg, info, conn):
            folder = info["folder"]
            row = next((r for r in model_rows(cfg, folder) if r["id"] == model), None)
            if row is None:
                return RedirectResponse(f"/p/{name}/studio/models", status_code=303)
            rows = studio_deploy.building(jobctl(cfg), folder, model, [d for d in devices.split(",") if d])
            return templates.TemplateResponse(request, "studio_building.html", {
                "cfg": cfg, "info": info, "model": row, "rows": rows, "devices": devices,
                "active": any(r["active"] for r in rows), "built": [r for r in rows if r["step"] == "Built"]},
                headers={"Cache-Control": "no-store"})
        return with_project(request, name, work)

    @app.post("/p/{name}/studio/building/stop")
    def studio_building_stop(request: Request, name: str, model: str = Form(""), devices: str = Form("")):
        def work(cfg, info, conn):
            jc = jobctl(cfg)
            for r in studio_deploy.building(jc, info["folder"], model, [d for d in devices.split(",") if d]):
                if r["active"] and r["job"]:
                    jc.cancel(r["job"])
            return RedirectResponse(f"/p/{name}/studio/building?" + urlencode({"model": model, "devices": devices}),
                                    status_code=303)
        return with_project(request, name, work)

    # S13 bites 6-7 (D130, D132): the deploy station
    def built_devices(folder: Path, model_id: str) -> list[dict]:
        out = []
        for d in studio_station.CAMERAS:
            try:
                studio_station.board_file(folder, model_id, d)
                out.append({"key": d, "name": studio_models.DEVICES[d]})
            except (studio_station.StationError, JobError, models.ModelError):
                continue
        return out

    @app.get("/p/{name}/studio/station", response_class=HTMLResponse)
    def studio_station_page(request: Request, name: str, model: str = "", device: str = "", looked: str = "",
                            error: str = ""):
        def work(cfg, info, conn):
            folder = info["folder"]
            row = next((r for r in model_rows(cfg, folder) if r["id"] == model), None)
            if row is None:
                return RedirectResponse(f"/p/{name}/studio/deploy", status_code=303)
            devices = built_devices(folder, model)
            mtype = (models.read_recipe(models.root(folder) / model).get("train") or {}).get("model_type", "")
            found = studio_station.look(cfg, device, model_type=mtype) if looked and device else None
            return templates.TemplateResponse(request, "studio_station.html", {
                "cfg": cfg, "info": info, "model": row, "devices": devices, "device": device,
                "device_name": studio_models.DEVICES.get(device, ""), "found": found, "error": error},
                headers={"Cache-Control": "no-store"})
        return with_project(request, name, work)

    @app.post("/p/{name}/studio/station/install")
    def studio_station_install(request: Request, name: str, model: str = Form(""), device: str = Form("")):
        def work(cfg, info, conn):
            try:
                studio_station.start(cfg, jobctl(cfg), info["folder"], model, device)
            except (studio_station.StationError, JobError, models.ModelError) as e:
                return RedirectResponse(f"/p/{name}/studio/station?" + urlencode(
                    {"model": model, "device": device, "error": str(e)}), status_code=303)
            return RedirectResponse(f"/p/{name}/studio/install?" + urlencode({"model": model, "device": device}),
                                    status_code=303)
        return with_project(request, name, work)

    @app.get("/p/{name}/studio/install", response_class=HTMLResponse)
    def studio_install_page(request: Request, name: str, model: str = "", device: str = ""):
        def work(cfg, info, conn):
            folder = info["folder"]
            row = next((r for r in model_rows(cfg, folder) if r["id"] == model), None)
            line = studio_station.latest(folder, model, device) if row else None
            if line is None:
                return RedirectResponse(f"/p/{name}/studio/station?" + urlencode({"model": model}), status_code=303)
            state = studio_station.checks(cfg, jobctl(cfg), line)
            return templates.TemplateResponse(request, "studio_install.html", {
                "cfg": cfg, "info": info, "model": row, "device": device,
                "device_name": studio_models.DEVICES.get(device, device), "state": state, "line": line},
                headers={"Cache-Control": "no-store"})
        return with_project(request, name, work)

    @app.post("/p/{name}/studio/firmware/mark")
    def studio_firmware_mark(request: Request, name: str, model: str = Form(""), device: str = Form("")):
        """Nick, 2026-12-07: a simple way to say which firmware works with which model, after a passed install."""
        def work(cfg, info, conn):
            back = f"/p/{name}/studio/install?" + urlencode({"model": model, "device": device})
            line = studio_station.latest(info["folder"], model, device)
            if line is None:
                return RedirectResponse(back, status_code=303)
            state = studio_station.checks(cfg, jobctl(cfg), line)
            run = studio_station.run_info(cfg, line)
            if state["step"] == "Done" and run.get("board_info"):
                try:
                    studio_firmware.mark(cfg.data_dir, device, run["board_info"], line.get("model_type", ""),
                                         f"install {line['run_id']} ({model}): every check passed")
                except ValueError as e:
                    return RedirectResponse(f"/p/{name}/studio/station?" + urlencode(
                        {"model": model, "device": device, "error": str(e)}), status_code=303)
            return RedirectResponse(back, status_code=303)
        return with_project(request, name, work)
