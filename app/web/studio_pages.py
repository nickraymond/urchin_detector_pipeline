"""Build 3 pages (S12): /p/<name>/studio/models, the start of Train (D135); Train new (bite 2, D134; its progress is on the Models list, UI review 1).
Deploy and Building (bite 4, D136). Later bites add the Model page and the station. `register` gets the helpers of create_app it needs."""

from __future__ import annotations

from pathlib import Path
from urllib.parse import urlencode

from fastapi import Form, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response

from app.datasets import combine as ds_combine
from app.datasets import loaders
from app.datasets import versions as ds_versions
from app.evaluate import listing as studio_listing
from app.fit import table as fit_table
from app.jobctl import JobError
from app.optimize import handoff, runs
from app.studio import camera
from app.studio import compare as studio_compare
from app.studio import deploy as studio_deploy
from app.studio import example as studio_example
from app.studio import ids as studio_ids
from app.studio import firmware as studio_firmware
from app.studio import models as studio_models
from app.studio import score as studio_score
from app.studio import plot as studio_plot
from app.studio import setup as studio_setup
from app.studio import station as studio_station
from app.studio import train as studio_train
from app.train import job as train_job
from app.train import models, starting
from app.web import camera_pages, mobile

BUSY = ("scheduled", "queued", "running", "pausing", "paused", "interrupted")


def _per_model_bytes() -> dict[str, int]:
    from app.fit import ae3 as fit_ae3
    return {"ae3": fit_ae3.MEMORY_REFERENCE["bytes"]}


PER_MODEL_BYTES = _per_model_bytes()


def register(app, templates, with_project, jobctl, job_view):
    """The Studio pages; returns model_rows, which Optimize reads too."""
    camera_pages.register(app, with_project, jobctl)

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
            points = studio_plot.points(folder, rows)
            size = (358, 300) if mobile.is_mobile(request) else (1004, 340)
            return templates.TemplateResponse(request, "studio_models.html", {
                "plot": {"legend": studio_plot.legend(points), "chart": studio_plot.chart(points, *size)} if points else None,
                "cfg": cfg, "info": info, "error": error, "total": len(rows), "sort": sort, "stopped": bool(stopped),
                "sections": sections, "datasets": studio_models.datasets(folder, rows), "notes": studio_score.notes(jc, folder, rows),
                "test_frames": next((r["scores"].get("frames") for r in rows if r["scores"].get("frames")), None),
                "active": any(j["state"] in BUSY for j in busy.values()) or any(r.get("scoring") for r in rows),
                # Nick, 2026-12-08: an action in a table never changes the view (sort, stopped shown): it comes back here
                "back": f"/p/{name}/studio/models" + (f"?{urlencode(q)}" if (q := {k: v for k, v in
                        {"sort": sort if sort != "date" else "", "stopped": "1" if stopped else ""}.items() if v}) else "")},
                headers={"Cache-Control": "no-store"})
        return with_project(request, name, work)

    @app.get("/p/{name}/studio/compare", response_class=HTMLResponse)
    def studio_compare_page(request: Request, name: str, kind: str = "", test: str = "", score: str = "map50", error: str = ""):
        """How the models did over their runs, on one test set at a time (D269); reads only."""
        def work(cfg, info, conn):
            rows = model_rows(cfg, info["folder"], True)
            if not kind:                           # picked once: an open page that looks for news never changes its type (QC on PR 399)
                q = {"kind": studio_compare.KINDS[studio_score.compare_kind(cfg, info["folder"], rows)], "test": test, "error": error,
                     "score": score if score != "map50" else ""}
                return RedirectResponse(f"/p/{name}/studio/compare?" + urlencode({k: v for k, v in q.items() if v}), status_code=303)
            sort = "instance" if kind == "segmentation" else "detector"
            page = studio_score.compare_page(cfg, jobctl(cfg), info["folder"], rows, sort, test, score)
            small = mobile.is_mobile(request)
            at = page["at"]["key"] if page["at"] else ""
            return templates.TemplateResponse(request, "studio_compare.html", {
                "cfg": cfg, "info": info, "error": error, "score_names": studio_compare.SCORES, **page,
                "legend": studio_compare.legend(page), "chart": studio_compare.runs_chart(page, *((358, 260) if small else (1004, 320))),
                "speed": studio_compare.n6_chart(page, *((358, 330) if small else (1004, 380))) if page["n6"] else "",
                "here": lambda **q: "?" + urlencode({k: v for k, v in {"kind": studio_compare.KINDS[sort], "test": at, "score": page["score"], **q}.items()
                                                     if v and (k, v) != ("score", "map50")})}, headers={"Cache-Control": "no-store"})
        return with_project(request, name, work)

    @app.post("/p/{name}/studio/compare/score")
    def studio_compare_score(request: Request, name: str, kind: str = Form(""), test: str = Form("")):
        """Score the runs that have no score on the picked test set."""
        def work(cfg, info, conn):
            sort = "instance" if kind == "segmentation" else "detector"
            n, why = studio_score.score_all(cfg, jobctl(cfg), info["folder"], model_rows(cfg, info["folder"], True), sort, test)
            q = {k: v for k, v in {"kind": studio_compare.KINDS[sort], "test": test, "error": "" if n else why}.items() if v}
            return RedirectResponse(f"/p/{name}/studio/compare" + (f"?{urlencode(q)}" if q else ""), status_code=303)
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
                planned = studio_train.again(folder, rec, lambda: cfg.outside_data_dir, best_scores(cfg, folder))
                for _, recipe in planned:
                    train_job.tool_python(recipe["train"]["trainer"], cfg.tools_dir)
            except (loaders.DatasetError, models.ModelError, starting.StartError, ValueError, KeyError, TypeError) as e:
                return RedirectResponse(with_error(to, str(e)), status_code=303)
            train_job.submit_weights(jc, cfg, [recipe for _, recipe in planned])
            for key, recipe in planned:
                mdir = models.create(folder, key, recipe)
                jc.submit("train", train_job.job_params(cfg, mdir, recipe), project=str(folder))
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

    def scored_now(cfg, jc, folder: Path, rows: list[dict], queue: bool = True) -> None:
        """UI review 2: queue a missing score (app/studio/score.py) and mark the rows being scored. queue=False (v2
        Deploy, 2026-12-17): only mark the rows; opening Deploy starts no job (it queued evaluations on a page load)."""
        queued = studio_score.queue(cfg, jc, folder, rows) if queue else ""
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
            if mobile.is_mobile(request):     # D203: the phone lists every dataset of the data folder, to pick one (D260)
                sets = all_sets(cfg, name)
            return templates.TemplateResponse(request, "studio_new.html", {
                "cfg": cfg, "info": info, "error": error, "sets": sets,
                "choices": studio_train.CHOICES, "example": bool(ex), "picker": studio_train.picker(folder)})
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

    def all_sets(cfg, name: str) -> list[dict]:
        """D203 (Nick, 2026-12-21, phone test: Train showed "No dataset yet" while s-001 to s-003 were in other
        projects): every dataset with an ID in the data folder as Train's sets; value "<project>:<n>". D225: the open
        project's come first, newest first and with those without an ID, so the one ticked is the laptop's ("mine");
        another project's are offered below, never ticked."""
        from app import project as app_project
        from app.annotate import dataset as annotate_dataset
        out = []
        listed = annotate_dataset.made(cfg.data_dir, every=name)
        mine = sorted((d for d in listed if d["project"] == name), key=lambda d: -d["number"])
        for d in mine + [d for d in listed if d["project"] != name]:
            f = app_project.project_path(cfg.data_dir, d["project"])
            m = next((v for v in ds_versions.list_versions(f) if v["number"] == d["number"]), None)
            if m is None:
                continue
            classes = studio_train.trainable(f, m)
            code = d["id"] or studio_ids.dataset_code(d["number"])
            out.append({"value": f"{d['project']}:{d['number']}", "number": d["number"], "id": code,
                        "mine": d["project"] == name, "label": code, "name": d["name"], "project": d["project"], "stills": d["stills"],
                        "classes": classes, "outside": False, "default": studio_train.default_classes(m, classes)})
        return out

    def picked_sets(cfg, name: str, values: list[str]) -> tuple[Path, int, int]:
        """(project folder, version to train on, stills seen twice) for the datasets sent by the phone: one is
        used as it is; several are combined into a new version of the project holding the newest (D203). The page sends
        one only since D260; combining is kept for later."""
        from app import project as app_project
        from app.annotate import dataset as annotate_dataset
        known = {f"{d['project']}:{d['number']}": d for d in annotate_dataset.made(cfg.data_dir, every=name)}
        ticked = [known[v] for v in dict.fromkeys(values) if v in known]
        if not ticked:
            raise ValueError("Pick a dataset to train on.")
        rank = list(known).index      # same second: by ID
        order = sorted(ticked, key=lambda d: (d["created"], -rank(f"{d['project']}:{d['number']}")))     # oldest first
        newest = order[-1]
        dest = app_project.project_path(cfg.data_dir, newest["project"])
        if len(order) == 1:
            return dest, newest["number"], 0
        try:
            r = ds_combine.combine(dest, [(app_project.project_path(cfg.data_dir, d["project"]), d["number"])
                                          for d in order], annotate_dataset.next_id(cfg.data_dir))
        except ds_versions.FreezeError as e:
            raise ValueError(str(e)) from None
        return dest, r["number"], r["repeats"]

    @app.post("/p/{name}/studio/new")
    async def studio_new_run(request: Request, name: str, version: str = Form("")):
        form_ = await request.form()
        mtypes = form_.getlist("models")             # D259: the ticked sizes of every architecture, as model types
        ticked_sets = form_.getlist("sets")          # D203, the phone: a dataset of the data folder (D260: one)
        classes = form_.getlist("classes") if "classes_shown" in form_ else None

        def work(cfg, info, conn):
            folder, jc = info["folder"], jobctl(cfg)

            def back(problem: str):
                return RedirectResponse(f"/p/{name}/studio/new?" + urlencode({"error": problem}), status_code=303)
            if job_view(jc.latest("train", str(folder))).get("state") in BUSY:
                return back("A model is still training. Wait for it, or cancel it on the Models list.")
            try:
                if ticked_sets:
                    studio_train.check_types(mtypes)         # before datasets are combined
                    where, number, _ = picked_sets(cfg, name, ticked_sets)
                    if where != folder and job_view(jc.latest("train", str(where))).get("state") in BUSY:
                        raise ValueError(f"A model is still training in {where.name}. Wait for it, or cancel it.")
                    planned = studio_train.plans(where, number, mtypes, lambda: cfg.outside_data_dir, classes,
                                                 best_scores(cfg, where))
                else:
                    where, planned = studio_train.plan_set(folder, version, mtypes, lambda: cfg.outside_data_dir,
                                                           classes, best_scores(cfg, folder))
                if where != folder and job_view(jc.latest("train", str(where))).get("state") in BUSY:
                    raise ValueError("Urchinbot is still training. Wait for it, or cancel it.")
                for _, recipe in planned:          # refused before any model exists
                    train_job.tool_python(recipe["train"]["trainer"], cfg.tools_dir)
            except (loaders.DatasetError, starting.StartError, models.ModelError, ValueError) as e:
                return back(str(e))
            train_job.submit_weights(jc, cfg, [recipe for _, recipe in planned])
            for key, recipe in planned:     # an Urchinbot run lives in the project that holds it (lead 8)
                mdir = models.create(where, key, recipe)
                jc.submit("train", train_job.job_params(cfg, mdir, recipe), project=str(where))
            # the new rows show at the top; on the phone, of the project the models went in (D203)
            return RedirectResponse(f"/p/{where.name if ticked_sets else name}/studio/models", status_code=303)
        return with_project(request, name, work)

    def training(cfg, folder: Path) -> dict:
        """UI review 1 (Nick, 2026-12-08): training shows on the Models list, not a page of its own. Each model's
        newest train job as pages show it (state, buttons, time left); a cancelled one marks its model Stopped."""
        jobs = {}
        for j in reversed(jobctl(cfg).list()):       # oldest first, so the newest job of a model wins
            if j["kind"] == "train" and j.get("project") == str(folder) and not j["params"].get("estimate"):
                jobs[Path(j["params"].get("model_dir", "")).name] = j
        return {mid: job_view(j) for mid, j in jobs.items()}

    def model_rows(cfg, folder: Path, archived: bool = False) -> list[dict]:
        """The Models rows with each model's training job applied: a stopped or unfinished model is not deployable."""
        rows, jobs = studio_models.rows(folder, cfg.data_dir, archived), training(cfg, folder)
        for r in rows:
            r.update(studio_models.progress(r, jobs.get(r["id"]), templates.env.globals["minutes"]))
            r["results"] = r["status"] == "Trained" and r["kind"] in ("detector", "instance") and not r["outside"]      # D264
        return rows

    def best_scores(cfg, folder: Path) -> dict:
        """model id -> headline score of every trained, unarchived model: Train new starts from the best (Nick,
        2026-12-08)."""
        return {r["id"]: studio_models.headline(r) for r in model_rows(cfg, folder) if r["status"] == "Trained"}

    @app.get("/p/{name}/studio/training")
    def studio_training_page(request: Request, name: str):
        return RedirectResponse(f"/p/{name}/studio/models", status_code=303)     # the old page's links still land

    # D149 (Nick, 2026-12-09): Deploy is one walkthrough page (hardware, types, models on the board, install); builds
    # and installs run in place. The old Building and Install-station pages redirect here.
    def walk_back(name: str, device: str, back: str) -> str:
        """D149: an action in the walkthrough comes back to the same step (its device, types and ticks); only ever
        this project's Deploy page."""
        if back.startswith(f"/p/{name}/studio/deploy?") and "//" not in back:
            return back
        return deploy_url(name, device)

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

    def expected_firmware(device: str, data_dir) -> str:
        """The newest firmware marked compatible for the device (app/bench/firmware_compat.toml, then this laptop's
        marks): what the walkthrough's pre-check expects (Nick, 2026-12-09: stock v5.0.1 on OpenMV, warn if not)."""
        def ver(e):
            return tuple(int(x) if x.isdigit() else 0 for x in str(e["openmv"]).lstrip("vV").split("."))
        ok = [e for e in studio_firmware.entries(device, data_dir) if e.get("status") == "compatible" and e.get("openmv")]
        return f"v{str(max(ok, key=ver)['openmv']).lstrip('vV')}" if ok else ""

    def prechecks(cfg, device: str, picked: list[dict], unit_: str, used: int, limit: int | None) -> list[dict]:
        """Step 4's pre-checks (D149): station, board, firmware, space. Each {"check", "ok" (True / False / "warn"),
        "result"}. Only the board and firmware ask the station (read only, station.look); nothing is written."""
        out = [{"check": "Station", "ok": bool(unit_), "result": unit_ or (studio_station.NO_N6 if device == "n6" else "none for this board: Find station below")}]
        if device not in studio_station.CAMERAS:
            out[0] = {"check": "Station", "ok": False,
                      "result": f"{studio_models.DEVICES[device]} installs through the station in a later step"}
        elif unit_:
            seen = studio_station.look(cfg, device)
            out.append({"check": "Board", "ok": bool(seen.get("found")),
                        "result": f"{studio_models.DEVICES[device]} on USB" if seen.get("found") else seen.get("error", "")})
            if seen.get("found"):
                info, want = seen.get("info") or {}, expected_firmware(device, cfg.data_dir)
                fws = [studio_firmware.check(device, info, r["model_type"], cfg.data_dir) for r in picked] or [seen["firmware"]]
                good, no = all(f["status"] == "compatible" for f in fws), info.get("write_refused")
                out.append({"check": "Firmware", "ok": False if no else True if good else "warn",      # D230: `no` blocks
                            "result": no or fws[0]["label"] + ("" if good else f" · {want or 'a marked firmware'} expected")})
        if limit:
            out.append({"check": "Space", "ok": used <= limit,
                        "result": f"{used / 1048576:.1f} MB of {limit / 1048576:.1f} MB"})
        return out

    @app.get("/p/{name}/studio/deploy", response_class=HTMLResponse)
    def studio_deploy_page(request: Request, name: str, device: str = "", model: str = "", sort: str = "date",
                           error: str = "", find: int = 0, host: str = "", types: str = "", step: int = 0,
                           pick: str = "", run: int = 0, sets: str = "", off: str = "", key: str = ""):
        """Nick, 2026-12-09 (D149): Deploy walks through an install on one page: 1 hardware, 2 model types (one or
        both), 3 the models the board should hold (ticked = on the board after Install; untick one on it to remove
        it), with the space bar, 4 pre-checks, then Build / Install with progress and the final check."""
        def work(cfg, info, conn):
            folder, jc = info["folder"], jobctl(cfg)
            # D222 (Nick, 2026-12-29: the settings "follow me to the deploy tab"): opened from the rail, it starts on them
            if not request.query_params and (to := handoff.opened(folder)):
                return RedirectResponse(deploy_url(name, **to), status_code=303)
            device_ = device if device in studio_models.DEVICES else ""
            all_rows = [r for r in model_rows(cfg, folder) if r["deployable"]]
            scored_now(cfg, jc, folder, all_rows, queue=False)
            installed = installed_on(cfg, jc, folder)      # a passed Install, the device's newest (D146)
            for r in all_rows:
                r["on"] = installed.get(r["id"], set())
            kinds = [k for k in studio_models.KIND_ORDER if any(r["kind"] == k for r in all_rows)]
            ctx = {"cfg": cfg, "info": info, "error": error, "device": device_, "devices": studio_models.DEVICES,
                   "kinds": kinds, "titles": studio_models.SECTION, "rows": all_rows, "active": False,
                   "on_now": {d: sum(1 for r in all_rows if studio_models.SHORT[d] in r["on"]) for d in studio_models.DEVICES}}
            ctx["cam"], ctx["no_n6"] = camera, studio_station.NO_N6
            if device == camera.KEY and all_rows:            # D238: one run, handed over as a package
                return camera_pages.page(templates, request, jc, folder, ctx, step, run, key)
            if not device_:
                return templates.TemplateResponse(request, "studio_deploy.html", {**ctx, "step": 1},
                                                  headers={"Cache-Control": "no-store"})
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
            size = studio_deploy.sizes(folder, [r["id"] for r in all_rows], device_)
            typical = studio_deploy.typical_seconds(jc, device_)
            mins = templates.env.globals["minutes"]
            jobs = {j["id"]: job_view(j) for j in jc.list() if j["kind"] == "convert"}
            busy, short = False, studio_models.SHORT[device_]
            for r in all_rows:
                r["ms"] = studio_deploy.speeds(folder, r["id"], cfg.bench_dirs).get(device_)
                r["size"] = size.get(r["id"]) or {}
                # D222: no build of its kind yet, but Optimize made its 8-bit file: about that file's size
                if device_ == "n6" and not r["size"].get("bytes") and (f := runs.int8_file(folder, r["id"])).is_file():
                    r["size"] = {"bytes": f.stat().st_size, "estimated": True}
                b = studio_deploy.building(jc, folder, r["id"], [device_])[0]
                r["build"] = b
                r["build_job"] = jobs.get(b["job"]) if b["active"] else None
                r["install"] = install_state(cfg, jc, folder, r["id"], device_) if b["step"] == "Built" else None
                busy = busy or b["active"] or (r["install"] or {}).get("step") in ("Queued", "Testing", "Comparing")
                r["on_board"] = short in r["on"]
            line = studio_station.newest(folder, device_) if device_ in studio_station.CAMERAS else None
            chosen = None                                    # D222: the runs ticked on Optimize, instead of the model lists
            if run and device_ == "n6" and step != 2:
                try:
                    chosen = handoff.listed(folder, run, sets.split(","))
                except runs.RunError as e:
                    ctx["error"] = error or str(e)
            by_id = {r["id"]: r for r in all_rows}
            if chosen:
                chosen["rows"] = [{**x, "m": by_id[x["model"]]} for x in chosen["rows"] if x["model"] in by_id]
                chosen = chosen if chosen["rows"] else None
            if chosen:                                       # QC on 358: what is on the board is never removed unseen
                off_, listed_ = set(off.split(",")), {x["model"] for x in chosen["rows"]}
                chosen["others"] = [r for r in all_rows if r["on_board"] and r["id"] not in listed_]
            want = [k for k in types.split(",") if k in kinds]
            if chosen:
                want = [k for k in kinds if any(x["type"] == k for x in chosen["rows"]) or any(r["kind"] == k for r in chosen["others"])]
            if not want and (step >= 3 or (busy and not step) or model or pick):
                want = kinds                                 # a link straight to the models (or a running job) shows both
            vendor = fit_table.VENDOR_BYTES.get(device_, 0)
            # UI review PR 330: the AE3 runs one model at a time in its free memory (~4.1 MB, the earlier work's
            # reference; Dec 9: 5.3 MB tiny models did not run), so a larger model is never offered there either
            per_model = PER_MODEL_BYTES.get(device_)
            for r in all_rows:                               # D149: a model larger than the board's room is never offered
                b_ = r["size"].get("bytes") or 0
                r["too_big"] = bool(b_ and not r["on_board"] and (
                    (size["_limit"]["bytes"] and b_ > size["_limit"]["bytes"] - vendor) or (per_model and b_ > per_model)))
            ids = {r["id"] for r in all_rows if not r["too_big"]}
            if chosen:
                ticked = list(dict.fromkeys(x["model"] for x in chosen["rows"] if x["on"] and x["model"] in ids))
                ticked += [r["id"] for r in chosen["others"] if r["id"] not in off_]
            elif pick:
                ticked = [m for m in pick.split(",") if m in ids]
            elif busy and line:
                ticked = [m for m in studio_station.line_models(line) if m in ids]
            else:
                ticked = [r["id"] for r in all_rows if r["on_board"]] + ([model] if model in ids else [])
                if device_ == "n6" and not model:            # Optimize's ticks count in the usual lists too
                    ticked += [m for m in handoff.models_of(folder) if m in ids and m not in ticked]
            for r in all_rows:                               # a build in progress counts until the ticks say otherwise
                r["ticked"] = r["id"] in ticked or (bool(r["build_job"]) and not pick and not chosen and r["id"] in ids)
            rows = [r for r in all_rows if r["kind"] in want]
            # a running job opens step 4, unless a Change link asked for an earlier step
            step_ = 2 if not want or step == 2 else (4 if (step >= 4 or (busy and not step)) and ticked else 3)
            picked = [r for r in all_rows if r["ticked"]]
            used = vendor + sum(r["size"].get("bytes") or 0 for r in picked)
            todo = [r for r in picked if r["build"]["step"] != "Built"]
            checks_ = prechecks(cfg, device_, picked, unit_, used, size["_limit"]["bytes"]) \
                if step_ == 4 and not busy and not todo else []
            q = {"device": device_, "types": ",".join(want), "step": "4", "pick": ",".join(r["id"] for r in picked),
                 "sort": sort if sort != "date" else "", **({"run": run, "sets": sets, "off": off} if chosen else {})}
            here = f"/p/{name}/studio/deploy?" + urlencode({k: v for k, v in q.items() if v})
            last = [{"row": r, "state": install_state(cfg, jc, folder, r["id"], device_)
                     or {"step": "Failed", "rows": [], "error": "not in the newest install"}} for r in all_rows
                    if line and r["id"] in studio_station.line_models(line)] if step_ == 4 and line else []
            secs = [s for s in studio_models.sections(rows, sort) if s["rows"]]
            for s in secs:                                   # QE on 293: what is on the board comes first
                s["rows"] = sorted(s["rows"], key=lambda r: not r["on_board"])
            return templates.TemplateResponse(request, "studio_deploy.html", {**ctx,
                "step": step_, "types": want, "sections": secs, "chosen": chosen, "run_no": run,
                # QE on 293 (must fix): ticked models of a type not shown stay ticked, so picking one type never
                # removes the other type's models from the board
                "hidden_keep": [r for r in picked if r["kind"] not in want],
                "hidden_bytes": sum(r["size"].get("bytes") or 0 for r in picked if r["kind"] not in want),
                "sort": sort, "picked": picked, "todo": todo, "checks": checks_, "line": line, "last": last,
                "blocked": any(c["ok"] is False for c in checks_), "here": here,
                "limit": size["_limit"], "station": device_ in studio_station.CAMERAS,
                "unit": unit_, "found": found, "setup_error": setup_error, "typed": host,
                "vendor": vendor, "notes": studio_score.notes(jc, folder, rows),
                "build_est": f"~{mins(typical)} each" if typical else "",
                "active": busy or any(r.get("scoring") for r in rows),
                "back": here}, headers={"Cache-Control": "no-store"})
        return with_project(request, name, work)

    @app.post("/p/{name}/studio/station/use")
    async def studio_station_use(request: Request, name: str, device: str = Form(""), host: str = Form(""),
                                 back: str = Form("")):
        cams = (await request.form()).getlist("cameras")

        def work(cfg, info, conn):
            to = walk_back(name, device, back)
            try:
                studio_setup.save(cfg, host, cams)
            except (studio_setup.SetupError, OSError) as e:
                return RedirectResponse(with_error(to, str(e)) + "#station", status_code=303)
            return RedirectResponse(to + "#station", status_code=303)
        return with_project(request, name, work)

    @app.post("/p/{name}/studio/deploy")
    async def studio_deploy_run(request: Request, name: str, device: str = Form(""), back: str = Form("")):
        picked = (await request.form()).getlist("models")

        def work(cfg, info, conn):
            folder = info["folder"]
            ok = {r["id"] for r in model_rows(cfg, folder) if r["deployable"]}
            todo = [m for m in picked if m in ok]
            to = walk_back(name, device, back)
            if device not in studio_models.DEVICES or not todo:
                return RedirectResponse(with_error(to, "Tick at least one trained model."), status_code=303)
            try:
                queued = [m for m in todo if studio_deploy.submit(jobctl(cfg), cfg, folder, m, [device])]
            except (JobError, models.ModelError) as e:
                return RedirectResponse(with_error(to, str(e)), status_code=303)
            if not queued:              # a build that failed keeps its fit.json, so nothing is queued again
                return RedirectResponse(with_error(to, "Nothing to build: the ticked models are built, building, or "
                                                       "their build failed (its reason is in the row)."), status_code=303)
            return RedirectResponse(to, status_code=303)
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
    async def studio_station_install(request: Request, name: str, device: str = Form(""), test: str = Form(""),
                                     back: str = Form("")):
        form = await request.form()
        picked = [m for m in form.getlist("models") or [form.get("model", "")] if m]

        def work(cfg, info, conn):
            folder = info["folder"]
            built = {r["id"] for r in model_rows(cfg, folder) if r["deployable"]
                     and studio_models.SHORT.get(device) in r["built"]}
            todo = [m for m in picked if m in built]       # ticked but not built: the Build button's work, not this one's
            if not todo and picked:
                todo = picked[:1]                           # so the station names why (not built yet)
            to = walk_back(name, device, back)
            per_model = PER_MODEL_BYTES.get(device)         # QC PR 330: the walkthrough's Too big, also here
            if per_model and todo:
                size = studio_deploy.sizes(folder, todo, device)
                big = [m for m in todo if ((size.get(m) or {}).get("bytes") or 0) > per_model]
                if big:
                    return RedirectResponse(with_error(to, f"Too big for the {studio_models.DEVICES[device]}: "
                                                       f"{', '.join(big)} (over ~{per_model / 1e6:.1f} MB a model)"),
                                            status_code=303)
            try:
                studio_station.start(cfg, jobctl(cfg), folder, todo, device, keep=test != "1")
            except (studio_station.StationError, JobError, models.ModelError) as e:
                return RedirectResponse(with_error(to, str(e)), status_code=303)
            return RedirectResponse(to, status_code=303)     # step 4 shows the progress and the final check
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

    return model_rows
