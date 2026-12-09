"""The model list (S9 bite 4): /p/<name>/models. Every trained model with kind, type, size, dataset version, date,
key scores, file size and status from its files (app/evaluate/listing.py); a stale eval is called out (QE PR 121);
notes in Nick's words; archive hides a model (never removes it); Evaluate starts the `evaluate` job (D90).
Bite 3: /p/<name>/models/<id>/eval/<key> shows one eval's test frames, worst first, in the large viewer.
Bite 5c: /p/<name>/compare compares models on one test set (D92, D93; app/evaluate/compare.py).
Bite 7b: /p/<name>/sizes is the combined view (D96, D99): sensor width x tile size, ms per frame per board, the
share within +/-20 % and recall by urchin size; it starts the sensor-width evals.
`register` gets the helpers of create_app it needs."""

from __future__ import annotations

from urllib.parse import quote, urlencode

from fastapi import Form, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse, Response

from app.evaluate import combined
from app.evaluate import compare as cmp
from app.evaluate import frames as eval_frames
from app.evaluate import listing
from app.evaluate import run as eval_runs
from app.fit import convert as fit_convert
from app.fit import trained as fit_trained
from app.jobctl import JobError
from app.train import models

BUSY = ("scheduled", "queued", "running", "pausing", "paused", "interrupted")


def register(app, templates, with_project, jobctl, job_view) -> None:
    def page_url(name: str, **query) -> str:
        return f"/p/{name}/models" + ("?" + urlencode({k: v for k, v in query.items() if v}) if query else "")

    @app.get("/p/{name}/models", response_class=HTMLResponse)
    def models_page(request: Request, name: str, error: str = "", archived: int = 0, note: str = ""):
        def work(cfg, info, conn):
            folder = info["folder"]
            rows = listing.rows(folder, cfg.data_dir, show_archived=bool(archived))
            hidden = sum(1 for _ in models.list_ids(folder)) - len(rows) if not archived else 0
            job = job_view(jobctl(cfg).latest("evaluate", str(folder)))
            return templates.TemplateResponse(request, "models.html", {
                "cfg": cfg, "info": info, "error": error, "note": note, "models": rows, "show_archived": bool(archived),
                "hidden": hidden, "notes_max": listing.NOTES_MAX, "groups": record_groups(folder, rows),
                # Nick, 2026-12-08: no finished-job banner (with its long path); a running evaluation still shows
                "job": job if job and job.get("state") in BUSY else None})
        return with_project(request, name, work)

    def record_groups(folder, rows: list[dict]) -> list[dict]:
        """Nick, 2026-12-08: the record of every model, one block per type (Object detection, Instance segmentation,
        then any other), ID / Name / Date first and one item per column; the headline eval is the newest on the
        model's own test set (or, for an outside-data model, on its source's), never a sensor-width one."""
        from app.studio import ids as studio_ids
        from app.datasets import versions as ds_versions
        from app.export.splits import BY_TIME
        reg = studio_ids.ensure(folder)
        by_time = {m["number"] for m in ds_versions.list_versions(folder) if m.get("grouped_by") == BY_TIME}
        for r in rows:
            got = reg.get(r["id"]) or {}
            r["code"], r["label"] = got.get("id", r["id"]), got.get("name", "")
            evs = r.get("evals") or []
            r["headline"] = next((e for e in evs if e["own"] and e["sensor_width"] is None), None) or \
                next((e for e in evs if e.get("outside")), None)
            r["set_name"] = ("Urchinbot" if r.get("data") == "outside" else
                             studio_ids.dataset_name(folder, r.get("version")) or studio_ids.dataset_code(r.get("version")))
            r["day"] = (r.get("date") or "")[:10]
            # Nick, 2026-12-08: a dataset with fewer than 3 dives is split by time in each video; say so by its scores
            r["by_time"] = r.get("data") != "outside" and r.get("version") in by_time
        titles = {"detector": "Object detection", "instance": "Instance segmentation", "segmenter": "Area segmentation"}
        order = ["detector", "instance"] + sorted({r.get("kind", "") for r in rows} - {"detector", "instance"})
        out = []
        for kind in order:
            rs = [r for r in rows if r.get("kind", "") == kind]
            if rs:
                rs.sort(key=lambda r: studio_ids.sort_key(r["code"]), reverse=True)
                out.append({"kind": kind, "title": titles.get(kind, kind or "Other"), "rows": rs})
        return out

    @app.get("/p/{name}/models/{model_id}/frames.json")
    def model_frames(request: Request, name: str, model_id: str):
        """Nick, 2026-12-08: a row opens the test frames that scored it (its headline eval), worst first, in the
        full-screen viewer: labels and the model's finds drawn on each."""
        def work(cfg, info, conn):
            try:
                models.model_dir(info["folder"], model_id)
                r = listing.row(info["folder"], model_id, cfg.data_dir)
                evs = r.get("evals") or []
                e = next((e for e in evs if e["own"] and e["sensor_width"] is None), None) or \
                    next((e for e in evs if e.get("outside")), None) or (evs[0] if evs else None)
                if e is None:
                    return JSONResponse({"frames": [], "why": f"{model_id} has no evaluation yet: ⋯ › Evaluate."})
                data = eval_frames.load(info["folder"], model_id, e["key"])
                base = f"/p/{name}/models/{model_id}/eval/{e['key']}/frame/"
                return JSONResponse({"frames": [
                    {"file": x["file"], "src": base + quote(x["file"]),
                     "caption": f"{x['file']} · count error {x['count_error']} · missed {x['missed']} · false {x['false']}"}
                    for x in eval_frames.rows(data, "count")], "key": e["key"]})
            except (models.ModelError, eval_frames.FramesError, OSError) as ex:
                return JSONResponse({"frames": [], "why": str(ex)})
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

    def compare_url(name: str, key: str = "", ids=(), **query) -> str:
        q = [("key", key)] * bool(key) + [("m", m) for m in ids] + [(k, v) for k, v in query.items() if v]
        return f"/p/{name}/compare" + ("?" + urlencode(q) if q else "")

    @app.get("/p/{name}/compare", response_class=HTMLResponse)
    def compare_page(request: Request, name: str, key: str = "", m: list[str] = Query([]), error: str = ""):
        """S9 bite 5c (D92, D93): pick models and one test set; reads files only."""
        def work(cfg, info, conn):
            folder = info["folder"]
            rows = cmp.candidates(folder)
            sets = cmp.test_sets(folder, rows)
            chosen = key or (sets[0]["key"] if sets else "")
            ids = list(dict.fromkeys(m)) or next((s["models"] for s in sets if s["key"] == chosen), [])
            result, frames, problem = None, [], error
            if chosen and ids:
                try:
                    result = cmp.compare(folder, chosen, ids)
                    frames = cmp.side_by_side(folder, result)
                except (cmp.CompareError, models.ModelError, eval_frames.FramesError, RuntimeError) as e:
                    problem = problem or str(e)
            charts = {}
            if result:
                for c in result["class_ids"]:
                    charts[str(c)] = {f: cmp.chart(f, [(x["id"], (x["figures"].get(str(c), {}).get(f) or {}).get(
                        "value"), (x["figures"].get(str(c), {}).get(f) or {}).get("interval"))
                        for x in result["models"] if x["eval"]]) for f in cmp.FIGURES}
            base = f"/p/{name}/compare/frame/"
            pairs = [(x["id"], x["eval"]["key"]) for x in result["models"] if x["eval"]] if result else []
            q = urlencode([("key", chosen)] + [("m", f"{a}:{k}") for a, k in pairs])
            viewer = [{"file": r["file"], "src": base + quote(r["file"]) + "?" + q,
                       "caption": f"{r['file']} · " + " · ".join(
                           f"{mid}: count error {c['count_error']}, missed {c['missed']}, false {c['false']}"
                           for mid, c in r["models"].items())} for r in frames]
            return templates.TemplateResponse(request, "compare.html", {
                "cfg": cfg, "info": info, "error": problem, "rows": rows, "sets": sets, "key": chosen,
                "picked": ids, "result": result, "frames": frames,
                "shared": cmp.shared_classes(result) if result else ([], []), "viewer": viewer, "charts": charts,
                "figures": cmp.FIGURES, "ranked": cmp.RANKED, "back": compare_url(name, chosen, ids),
                "names": {str(c): n for r in rows for c, n in r["row"]["class_names"].items()},
                "job": job_view(jobctl(cfg).latest("evaluate", str(folder)))})
        return with_project(request, name, work)

    @app.get("/p/{name}/compare/frame/{file}")
    def compare_frame(request: Request, name: str, file: str, key: str = "", m: list[str] = Query([])):
        """One test frame with each model's boxes side by side (m = "<model id>:<eval key>")."""
        def work(cfg, info, conn):
            try:
                pairs = [tuple(x.split(":", 1)) for x in m]
                if not pairs or any(len(p) != 2 or cmp.test_set(p[1]) != key for p in pairs):
                    raise eval_frames.FramesError("Each model must name its eval on this test set.")
                return Response(cmp.frame_image(info["folder"], pairs, file), media_type="image/jpeg")
            except (models.ModelError, eval_frames.FramesError, OSError, RuntimeError) as e:
                return PlainTextResponse(str(e), status_code=404)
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
            if back_to.startswith(f"/p/{name}/compare"):           # bite 5c: back to the same comparison
                to = lambda **q: back_to + ("&" if "?" in back_to else "?") + urlencode(q) if q else back_to  # noqa: E731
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
                                     test_set=test_set or None, outside_dir=cfg.outside_data_dir)
                p["tools_dir"] = str(cfg.tools_dir)
                eval_runs.prepare(p)                  # S9 bite 6b: a missing tool environment, refused here
            except (JobError, ValueError) as e:
                return RedirectResponse(to(error=str(e)), status_code=303)
            jc.submit("evaluate", p, project=str(folder))
            return RedirectResponse(to() + ("" if sizes or back_to.startswith("/p/") else f"#{model_id}"),
                                    status_code=303)
        return with_project(request, name, work)

    @app.post("/p/{name}/models/{model_id}/fit")
    def models_fit(request: Request, name: str, model_id: str):
        """S11: the trained model through the convert job at every export size, for the Pi, N6 and AE3; only the
        cells with no result and none waiting are queued (as /fit's Run all)."""
        def work(cfg, info, conn):
            folder, jc = info["folder"], jobctl(cfg)
            _, back = model_or_back(name, folder, model_id)
            if back:
                return back
            waiting = {(j["params"].get("folder"), j["params"].get("camera")) for j in jc.list()
                       if j["kind"] == "convert" and j["state"] in BUSY}
            queued = 0
            try:
                for px in fit_trained.SIZES:
                    for camera in fit_convert.CAMERA_ORDER:
                        p = fit_trained.params(folder, model_id, px, camera, cfg.tools_dir, cfg.outside_data_dir,
                                               fit=cfg.fit)
                        if (p["folder"], camera) in waiting or fit_convert.read_fit(p["folder"], camera):
                            continue
                        jc.submit("convert", p)
                        queued += 1
            except (JobError, models.ModelError) as e:
                return RedirectResponse(page_url(name, error=str(e)), status_code=303)
            return RedirectResponse(page_url(name, note=f"{model_id}: {queued} conversions queued (Jobs page)"
                                             if queued else f"{model_id}: every size and camera has a result or "
                                             "is already waiting.") + f"#{model_id}", status_code=303)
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

    @app.get("/p/{name}/models/{model_id}/eval/{key}/frame/{file:path}")   # D115: outside files sit in images/
    def eval_frame_image(request: Request, name: str, model_id: str, key: str, file: str):
        def work(cfg, info, conn):
            try:
                data = eval_frames.load(info["folder"], model_id, key)
                return Response(eval_frames.overlay(data, file), media_type="image/jpeg")
            except (models.ModelError, eval_frames.FramesError, OSError) as e:
                return PlainTextResponse(str(e), status_code=404)
        return with_project(request, name, work)
