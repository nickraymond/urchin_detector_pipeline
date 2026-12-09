"""Build 3 pages (S12): /p/<name>/studio/models, the start of Train (D135); Train new (bite 2, D134; its progress is on the Models list, UI review 1).
Deploy and Building (bite 4, D136). Later bites add the Model page and the station. `register` gets the helpers of create_app it needs."""

from __future__ import annotations

from pathlib import Path
from urllib.parse import urlencode

from fastapi import Form, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response

from app.datasets import loaders
from app.evaluate import listing as studio_listing
from app.fit import table as fit_table
from app.jobctl import JobError
from app.studio import deploy as studio_deploy
from app.studio import example as studio_example
from app.studio import ids as studio_ids
from app.studio import firmware as studio_firmware
from app.studio import models as studio_models
from app.studio import score as studio_score
from app.studio import setup as studio_setup
from app.studio import station as studio_station
from app.studio import train as studio_train
from app.train import job as train_job
from app.train import models, starting

BUSY = ("scheduled", "queued", "running", "pausing", "paused", "interrupted")


def register(app, templates, with_project, jobctl, job_view) -> None:
    @app.get("/p/{name}/studio/models", response_class=HTMLResponse)
    def studio_models_page(request: Request, name: str, sort: str = "date", stopped: str = "", error: str = ""):
        def work(cfg, info, conn):
            folder, jc = info["folder"], jobctl(cfg)
            rows = model_rows(cfg, folder)
            scored_now(cfg, jc, folder, rows)
            busy = training(cfg, folder)
            installed = installed_on(cfg, jc, folder)
            for r in rows:
                r["devices"] = [{"name": d, "installed": d in installed.get(r["id"], ())} for d in r["built"]]
            secs = studio_train.estimate(folder, list(studio_train.CHOICES))
            sections = studio_models.sections(rows, sort, bool(stopped))
            # QE on PR 290 (03b4520): an Urchinbot run lives in the project that holds Urchinbot (lead 8); it is listed
            # here too, in its own block, so a run started from Train new never seems to vanish
            u = studio_train.urchinbot(folder)
            if u and Path(u["folder"]) != Path(folder):
                urows = model_rows(cfg, u["folder"])
                busy = {**busy, **{f"u/{k}": v for k, v in training(cfg, u["folder"]).items()}}
                if urows:
                    sections.append({"kind": "pretrain", "title": "Urchinbot pre-training", "rows": urows,
                                     "count": len(urows), "hidden": 0, "foreign": True})
            return templates.TemplateResponse(request, "studio_models.html", {
                "cfg": cfg, "info": info, "error": error, "total": len(rows), "sort": sort, "stopped": bool(stopped),
                "sections": sections, "notes": studio_score.notes(jc, folder, rows),
                "test_frames": next((r["scores"].get("frames") for r in rows if r["scores"].get("frames")), None),
                "train_est": f"both types · ~{templates.env.globals['minutes'](secs)}" if secs else "",
                "active": any(j["state"] in BUSY for j in busy.values()) or any(r.get("scoring") for r in rows),
                # Nick, 2026-12-08: an action in a table never changes the view (sort, stopped shown): it comes back here
                "back": f"/p/{name}/studio/models" + (f"?{urlencode(q)}" if (q := {k: v for k, v in
                        {"sort": sort if sort != "date" else "", "stopped": "1" if stopped else ""}.items() if v}) else "")},
                headers={"Cache-Control": "no-store"})
        return with_project(request, name, work)

    def back_to(name: str, back: str) -> str:
        """Nick, 2026-12-08: an action in a table never changes the view: return to the page as it was (its sort, its
        stopped rows shown), only ever a page of this project."""
        return back if back.startswith(f"/p/{name}/studio/") and "//" not in back else f"/p/{name}/studio/models"

    def with_error(url: str, error: str) -> str:
        base = url.split("?", 1)
        q = [kv for kv in (base[1].split("&") if len(base) > 1 else []) if not kv.startswith("error=")]
        return base[0] + "?" + "&".join(q + [urlencode({"error": error})])

    @app.post("/p/{name}/studio/name")
    def studio_model_name(request: Request, name: str, model: str = Form(""), label: str = Form("", alias="name"),
                          back: str = Form("")):
        """Nick, 2026-12-08: a person may give a model a name of their own; the ID stays what tables track."""
        def work(cfg, info, conn):
            to = back_to(name, back)
            try:
                studio_ids.set_model_name(info["folder"], model, label)
            except ValueError as e:
                return RedirectResponse(with_error(to, str(e)), status_code=303)
            return RedirectResponse(to, status_code=303)
        return with_project(request, name, work)

    @app.post("/p/{name}/studio/restart")
    def studio_restart(request: Request, name: str, model: str = Form(""), back: str = Form("")):
        """Nick, 2026-12-08: a stopped run's ⋯ menu. Restart trains a new model as Train new would, same training set and type (a new ID; IDs
        are never reused) and hides the stopped one, as Delete does."""
        def work(cfg, info, conn):
            folder, jc = info["folder"], jobctl(cfg)
            to = back_to(name, back)
            row = next((r for r in model_rows(cfg, folder) if r["id"] == model), None)
            if row is None or row["status"] not in ("Stopped", "Failed"):
                return RedirectResponse(with_error(to, "Only a stopped or failed run can be restarted."),
                                        status_code=303)
            if job_view(jc.latest("train", str(folder))).get("state") in BUSY:
                return RedirectResponse(with_error(to, "A model is still training. Wait for it, or cancel it."),
                                        status_code=303)
            old = models.root(folder) / model
            try:                          # as Train new would plan it today (same set and type, today's start)
                rec = models.read_recipe(old)
                choice = "outlines" if (rec.get("arch") or {}).get("kind") == "instance" else "boxes"
                planned = studio_train.plans(folder, int(rec["train"]["dataset"]["version"]), [choice],
                                             lambda: cfg.outside_data_dir, rec["train"].get("class_ids"),
                                             best_scores(cfg, folder))      # QE: the stopped run's own classes
                for _, recipe in planned:
                    train_job.tool_python(recipe["train"]["trainer"], cfg.tools_dir)
            except (loaders.DatasetError, models.ModelError, starting.StartError, ValueError, KeyError, TypeError) as e:
                return RedirectResponse(with_error(to, str(e)), status_code=303)
            for key, recipe in planned:
                mdir = models.create(folder, key, recipe)
                jc.submit("train", {"model_dir": str(mdir), "trainer": recipe["train"]["trainer"],
                                    "tools_dir": str(cfg.tools_dir)}, project=str(folder))
            studio_listing.set_archived(old, True)
            return RedirectResponse(to, status_code=303)
        return with_project(request, name, work)

    @app.post("/p/{name}/studio/delete")
    def studio_delete(request: Request, name: str, model: str = Form(""), back: str = Form("")):
        """Nick, 2026-12-08: Delete in a stopped run's ⋯ menu hides the model (archive: nothing is removed from disk,
        Advanced › Models shows archived models and can bring one back)."""
        def work(cfg, info, conn):
            folder, to = info["folder"], back_to(name, back)
            row = next((r for r in model_rows(cfg, folder) if r["id"] == model), None)
            if row is None or row["status"] not in ("Stopped", "Failed"):
                return RedirectResponse(with_error(to, "Only a stopped or failed run can be deleted here."), status_code=303)
            studio_listing.set_archived(models.root(folder) / model, True)
            return RedirectResponse(to, status_code=303)
        return with_project(request, name, work)

    def scored_now(cfg, jc, folder: Path, rows: list[dict]) -> None:
        """UI review 2: queue a missing score (app/studio/score.py) and mark the rows being scored."""
        queued = studio_score.queue(cfg, jc, folder, rows)
        busy = studio_score.scoring(jc, folder) | ({queued} if queued else set())
        for r in rows:
            r["scoring"] = r["id"] in busy and not r["scores"]

    def installed_on(cfg, jc, folder: Path) -> dict[str, set[str]]:
        """model id -> short names of the devices whose newest install held it and passed every check for it (D132;
        QE on PR 290: an install replaces the one before, so only the newest install of a device counts). D146: only an
        Install leaves models on the device; a Test (kept false) puts it back, so it counts for none."""
        out: dict[str, set[str]] = {}
        for dev in studio_station.CAMERAS:
            line = studio_station.newest(folder, dev)
            if line and not line.get("kept", False):
                continue
            for mid in studio_station.line_models(line) if line else []:
                if (install_state(cfg, jc, folder, mid, dev) or {}).get("step") == "Done":
                    out.setdefault(mid, set()).add(studio_models.SHORT.get(dev, dev))
        return out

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
            folder = info["folder"]
            ex = example(folder)
            sets = studio_train.sets(folder)
            own = [st for st in sets if not st["outside"]]
            pre = studio_train.preview(folder, own[0]["number"] if own else None)
            return templates.TemplateResponse(request, "studio_new.html", {
                "cfg": cfg, "info": info, "error": error, "sets": sets,
                "starts": studio_train.starts(folder, sets, best_scores(cfg, folder)),
                "choices": studio_train.CHOICES, "example": bool(ex), "pre": pre,
                "compare": studio_train.compare_list(folder)})
        return with_project(request, name, work)

    @app.get("/p/{name}/studio/example/{kind}.jpg")
    def studio_example_image(request: Request, name: str, kind: str):
        def work(cfg, info, conn):
            ex = example(info["folder"])
            if ex is None or kind not in ("boxes", "outlines"):
                return Response(status_code=404)
            return Response(studio_example.render(ex, kind), media_type="image/jpeg",
                            headers={"Cache-Control": "no-store"})
        return with_project(request, name, work)

    @app.post("/p/{name}/studio/new")
    async def studio_new_run(request: Request, name: str, version: str = Form("")):
        form_ = await request.form()
        picked = form_.getlist("types")
        classes = form_.getlist("classes") if "classes_shown" in form_ else None
        # Nick, 2026-12-08 6:02 PM: with the Advanced fold open, the ticked models are trained instead of the tiles'
        mtypes = form_.getlist("models") if form_.get("advanced") == "1" else None

        def work(cfg, info, conn):
            folder, jc = info["folder"], jobctl(cfg)

            def back(problem: str):
                return RedirectResponse(f"/p/{name}/studio/new?" + urlencode({"error": problem}), status_code=303)
            if job_view(jc.latest("train", str(folder))).get("state") in BUSY:
                return back("A model is still training. Wait for it, or cancel it on the Models list.")
            try:
                where, planned = studio_train.plan_set(folder, version, picked, lambda: cfg.outside_data_dir,
                                                       classes, best_scores(cfg, folder), mtypes)
                if where != folder and job_view(jc.latest("train", str(where))).get("state") in BUSY:
                    raise ValueError("Urchinbot is still training. Wait for it, or cancel it.")
                for _, recipe in planned:          # refused before any model exists
                    train_job.tool_python(recipe["train"]["trainer"], cfg.tools_dir)
            except (loaders.DatasetError, starting.StartError, models.ModelError, ValueError) as e:
                return back(str(e))
            for key, recipe in planned:     # an Urchinbot run lives in the project that holds it (lead 8)
                mdir = models.create(where, key, recipe)
                jc.submit("train", {"model_dir": str(mdir), "trainer": recipe["train"]["trainer"],
                                    "tools_dir": str(cfg.tools_dir)}, project=str(where))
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

    def best_scores(cfg, folder: Path) -> dict:
        """model id -> headline score of every trained, unarchived model: Train new starts from the best (Nick,
        2026-12-08)."""
        return {r["id"]: studio_models.headline(r) for r in model_rows(cfg, folder) if r["status"] == "Trained"}

    @app.get("/p/{name}/studio/training")
    def studio_training_page(request: Request, name: str):
        return RedirectResponse(f"/p/{name}/studio/models", status_code=303)     # the old page's links still land

    # UI review 2 (Nick, 2026-12-08): Deploy is one page per device type: pick the device, tick models (sorted by
    # score or date, in their type's block), watch the space they take, build and install in place. The old Building
    # and Install-station pages redirect here.
    def deploy_url(name: str, device: str = "", **q) -> str:
        q = {k: v for k, v in {"device": device, **q}.items() if v}
        return f"/p/{name}/studio/deploy" + ("?" + urlencode(q) if q else "")

    def install_state(cfg, jc, folder: Path, model_id: str, device: str) -> dict | None:
        """The model's checks in the device's newest install, or None when that install did not hold it."""
        line = studio_station.newest(folder, device) if device in studio_station.CAMERAS else None
        if line is None or model_id not in studio_station.line_models(line):
            return None
        try:
            return studio_station.checks(cfg, jc, line, model_id)
        except (OSError, ValueError, KeyError) as e:
            return {"step": "Failed", "rows": [], "error": str(e)}

    @app.get("/p/{name}/studio/deploy", response_class=HTMLResponse)
    def studio_deploy_page(request: Request, name: str, device: str = "", model: str = "", sort: str = "date",
                           error: str = "", find: int = 0, host: str = ""):
        def work(cfg, info, conn):
            folder, jc = info["folder"], jobctl(cfg)
            device_ = device if device in studio_models.DEVICES else studio_deploy.default_device(jc, folder)
            # Nick, 2026-12-08: the station is set up here, never by editing config.local.toml (app/studio/setup.py)
            unit_, found, setup_error = "", None, ""
            if device_ in studio_station.CAMERAS:
                try:
                    unit_ = studio_station.unit(cfg, device_).name
                except studio_station.StationError:
                    unit_ = ""
                if find:
                    try:
                        found = studio_setup.find(cfg, host)
                    except studio_setup.SetupError as e:
                        setup_error = str(e)
            rows = [r for r in model_rows(cfg, folder) if r["deployable"]]
            scored_now(cfg, jc, folder, rows)
            size = studio_deploy.sizes(folder, [r["id"] for r in rows], device_)
            typical = studio_deploy.typical_seconds(jc, device_)
            mins = templates.env.globals["minutes"]
            jobs = {j["id"]: job_view(j) for j in jc.list() if j["kind"] == "convert"}
            busy = False
            for r in rows:
                r["ms"] = studio_deploy.speeds(folder, r["id"], cfg.bench_dirs).get(device_)
                r["size"] = size.get(r["id"]) or {}
                b = studio_deploy.building(jc, folder, r["id"], [device_])[0]
                r["build"] = b
                r["build_job"] = jobs.get(b["job"]) if b["active"] else None
                left = studio_deploy.time_left(r["build_job"], typical) if r["build_job"] else None
                r["build_left"] = f"~{mins(left)}" if left else ("estimating" if r["build_job"] else "")
                r["install"] = install_state(cfg, jc, folder, r["id"], device_) if b["step"] == "Built" else None
                busy = busy or b["active"] or (r["install"] or {}).get("step") in ("Queued", "Testing", "Comparing")
                r["ticked"] = r["id"] == model or b["step"] == "Built" or bool(r["build_job"])   # building counts in the space bar
            return templates.TemplateResponse(request, "studio_deploy.html", {
                "cfg": cfg, "info": info, "error": error, "device": device_, "devices": studio_models.DEVICES,
                "sections": studio_models.sections(rows, sort), "sort": sort, "rows": rows,
                "limit": size["_limit"], "station": device_ in studio_station.CAMERAS,
                "unit": unit_, "found": found, "setup_error": setup_error, "typed": host,
                "vendor": fit_table.VENDOR_BYTES.get(device_, 0), "notes": studio_score.notes(jc, folder, rows),
                "build_est": f"~{mins(typical)} each" if typical else "",
                "built_on": {d: sum(1 for r in rows if studio_models.SHORT[d] in r["built"])      # the rows the tab shows
                             for d in studio_models.DEVICES},
                "active": busy or any(r.get("scoring") for r in rows),
                "back": deploy_url(name, device_, sort=sort if sort != "date" else "")},
                headers={"Cache-Control": "no-store"})
        return with_project(request, name, work)

    @app.post("/p/{name}/studio/station/use")
    async def studio_station_use(request: Request, name: str, device: str = Form(""), host: str = Form("")):
        cams = (await request.form()).getlist("cameras")

        def work(cfg, info, conn):
            try:
                studio_setup.save(cfg, host, cams)
            except (studio_setup.SetupError, OSError) as e:
                return RedirectResponse(deploy_url(name, device, error=str(e)) + "#station", status_code=303)
            return RedirectResponse(deploy_url(name, device) + "#station", status_code=303)
        return with_project(request, name, work)

    @app.post("/p/{name}/studio/deploy")
    async def studio_deploy_run(request: Request, name: str, device: str = Form("")):
        picked = (await request.form()).getlist("models")

        def work(cfg, info, conn):
            folder = info["folder"]
            ok = {r["id"] for r in model_rows(cfg, folder) if r["deployable"]}
            todo = [m for m in picked if m in ok]
            if device not in studio_models.DEVICES or not todo:
                return RedirectResponse(deploy_url(name, device, error="Tick at least one trained model."),
                                        status_code=303)
            try:
                for m in todo:
                    studio_deploy.submit(jobctl(cfg), cfg, folder, m, [device])
            except (JobError, models.ModelError) as e:
                return RedirectResponse(deploy_url(name, device, error=str(e)), status_code=303)
            return RedirectResponse(deploy_url(name, device), status_code=303)
        return with_project(request, name, work)

    @app.get("/p/{name}/studio/building")
    def studio_building_page(request: Request, name: str, model: str = "", devices: str = ""):
        first = next((d for d in devices.split(",") if d in studio_models.DEVICES), "")
        return RedirectResponse(f"/p/{name}/studio/deploy?" + urlencode({"device": first} if first else {}),
                                status_code=303)                       # the old page's links still land

    @app.get("/p/{name}/studio/station")
    def studio_station_page(request: Request, name: str, model: str = "", device: str = ""):
        return RedirectResponse(f"/p/{name}/studio/deploy?" + urlencode({"device": device} if device else {}),
                                status_code=303)

    @app.post("/p/{name}/studio/station/install")
    async def studio_station_install(request: Request, name: str, device: str = Form(""), test: str = Form("")):
        form = await request.form()
        picked = [m for m in form.getlist("models") or [form.get("model", "")] if m]

        def work(cfg, info, conn):
            folder = info["folder"]
            built = {r["id"] for r in model_rows(cfg, folder) if r["deployable"]
                     and studio_models.SHORT.get(device) in r["built"]}
            todo = [m for m in picked if m in built]       # ticked but not built: the Build button's work, not this one's
            if not todo and picked:
                todo = picked[:1]                           # so the station names why (not built yet)
            try:
                studio_station.start(cfg, jobctl(cfg), folder, todo, device, keep=test != "1")
            except (studio_station.StationError, JobError, models.ModelError) as e:
                return RedirectResponse(deploy_url(name, device, error=str(e)), status_code=303)
            return RedirectResponse(deploy_url(name, device), status_code=303)     # the checks show in the row
        return with_project(request, name, work)

    @app.get("/p/{name}/studio/install", response_class=HTMLResponse)
    def studio_install_page(request: Request, name: str, model: str = "", device: str = ""):
        def work(cfg, info, conn):
            folder = info["folder"]
            row = next((r for r in model_rows(cfg, folder) if r["id"] == model), None)
            line = studio_station.latest(folder, model, device) if row else None
            if line is None:
                return RedirectResponse(deploy_url(name, device), status_code=303)
            state = studio_station.checks(cfg, jobctl(cfg), line, model)
            names = studio_models.names(folder)
            return templates.TemplateResponse(request, "studio_install.html", {
                "with": [names.get(m, m) for m in studio_station.line_models(line) if m != model],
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
            state = studio_station.checks(cfg, jobctl(cfg), line, model)
            run = studio_station.run_info(cfg, line)
            if state["step"] == "Done" and run.get("board_info"):
                try:
                    studio_firmware.mark(cfg.data_dir, device, run["board_info"],
                                         (line.get("model_types") or {}).get(model) or line.get("model_type", ""),
                                         f"install {line['run_id']} ({model}): every check passed")
                except ValueError as e:
                    return RedirectResponse(f"/p/{name}/studio/station?" + urlencode(
                        {"model": model, "device": device, "error": str(e)}), status_code=303)
            return RedirectResponse(back, status_code=303)
        return with_project(request, name, work)
