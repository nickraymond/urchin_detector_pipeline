"""The Datasets page (S8 bite 2a): freeze a dataset version from the export, list the versions.
Kept out of server.py so Build 2's pages do not all land in one file; `register` gets the few
helpers of create_app it needs."""

from __future__ import annotations

import subprocess
from pathlib import Path
from urllib.parse import urlencode

from fastapi import Form, Query, Request
from fastapi.responses import HTMLResponse, RedirectResponse

from app.datasets import benchmark, loaders, outside, versions, view
from app.export.splits import SPLITS


def _open_in_finder(path) -> None:
    subprocess.run(["open", str(path)], check=False, timeout=10)


OPENER = _open_in_finder     # tests put a stand-in here


def register(app, templates, with_project, jobctl, job_view, export_context) -> None:
    def page_url(name: str, **query) -> str:
        return f"/p/{name}/datasets" + ("?" + urlencode(query) if query else "")

    @app.get("/p/{name}/datasets", response_class=HTMLResponse)
    def datasets_page(request: Request, name: str, error: str = "",
                      classes: list[int] = Query(default=[])):
        def work(cfg, info, conn):
            try:
                export, why_not = versions.export_ready(info["folder"]), ""
            except versions.FreezeError as e:
                export, why_not = None, str(e)
            found = versions.list_versions(info["folder"])
            from app.sam import classes as sam_classes
            from app.studio import ids as studio_ids
            from app.studio import train as studio_train
            cls_list = (sam_classes.read(info["folder"])["data"] or {}).get("classes") or []
            for v in found:     # Nick, 2026-12-08: each dataset by its ID (Dataset NNN) and name, as Models picks it,
                v["code"] = studio_ids.dataset_code(v["number"])          # what it holds and the classes it can train
                v["label"] = studio_ids.dataset_name(info["folder"], v["number"]) or v.get("name") or ""
                use = studio_train.trainable(info["folder"], v)
                v["usable"] = [{**c, "colour": sam_classes.colour(c["id"], cls_list)} for c in use]
                v["holds"] = ("—" if not use else "boxes + masks" if all(c["outlines"] for c in use)
                              else "boxes, some masks" if any(c["outlines"] for c in use) else "boxes")
                v["video_names"] = [Path(p).name for p in (v.get("videos") or sorted(
                    {f["source"] for f in v["frames"] if f.get("source")}))]
                v["colours"] = {c["id"]: sam_classes.colour(c["id"], cls_list) for c in v["counts"]["classes"]}
            for v in found:     # bite 2b: what a detector run would get from this version
                try:
                    v["view"] = view.cached_view(info["folder"], v, classes or None)     # QE PR 65: once per version
                except loaders.DatasetError as e:
                    v["view"], v["view_error"] = None, str(e)
            return templates.TemplateResponse(request, "datasets.html", {
                "cfg": cfg, "info": info, "error": error, "export": export, "why_not": why_not,
                # Nick, 2026-12-08: only the sources that are found and allowed
                "outside": [o for o in outside.catalogue(outside.folder(cfg)) if o["can_add"]],
                "outside_dir": outside.folder(cfg),
                "versions": found[::-1], "splits": SPLITS, "name_max": versions.NAME_MAX,
                "job": job_view(jobctl(cfg).latest("freeze", str(info["folder"]))),
                **export_context(cfg, info, conn)})
        return with_project(request, name, work)

    @app.post("/p/{name}/datasets/outside-folder")
    def outside_folder(request: Request, name: str):
        """Nick, 2026-12-08: "Give me a way to open finder to the locaton where I should add resources": the outside
        data folder (outside_data_dir, else <data_dir>/outside_data) is made if missing and opened in Finder."""
        def work(cfg, info, conn):
            root = outside.folder(cfg)
            try:
                root.mkdir(parents=True, exist_ok=True)
                OPENER(root)
            except OSError as e:
                return RedirectResponse(page_url(name, error=f"Could not open {root} ({e}).") + "#outside",
                                        status_code=303)
            return RedirectResponse(page_url(name) + "#outside", status_code=303)
        return with_project(request, name, work)

    def benchmark_problem(cfg) -> str:
        """Why benchmark.json can't be kept (it can't be read), before a job starts; "" when it can."""
        try:
            benchmark.read(cfg.data_dir)
        except benchmark.BenchmarkError as e:
            return str(e)
        return ""

    @app.post("/p/{name}/datasets/create")
    def datasets_create(request: Request, name: str, version_name: str = Form(""),
                        outside_keys: list[str] = Form(default=[])):
        """Nick, 2026-12-08 5:19 PM ("if I want to export I want to freeze for this tool"): one button exports the
        accepted frames and, when every export check passes, freezes them as the next dataset, in one job."""
        def work(cfg, info, conn):
            jc, folder = jobctl(cfg), str(info["folder"])
            problem = ""
            if any(job_view(jc.latest(k, folder)).get("active") for k in ("export", "freeze")):
                problem = "A dataset is already being made: wait for it to end."
            elif not conn.execute("SELECT 1 FROM frame_review WHERE accepted = 1").fetchone():
                problem = "No accepted frames yet: accept frames on the Review labels page."
            elif len(" ".join(version_name.split())) > versions.NAME_MAX:
                problem = f"The name is too long (at most {versions.NAME_MAX} characters)."
            elif [k for k in outside_keys if not any(
                    c["key"] == k and c["can_add"] for c in outside.catalogue(cfg.outside_data_dir))]:
                problem = "That outside source cannot be added (the list says why)."
            problem = problem or benchmark_problem(cfg)
            if problem:
                return RedirectResponse(page_url(name, error=problem) + "#create", status_code=303)
            jc.submit("export", {"folder": folder, "freeze": {
                "name": version_name, "outside": sorted(set(outside_keys)),
                "outside_dir": str(cfg.outside_data_dir or "")}}, project=folder)
            return RedirectResponse(page_url(name) + "#create", status_code=303)
        return with_project(request, name, work)

    @app.post("/p/{name}/datasets/freeze")
    def datasets_freeze(request: Request, name: str, version_name: str = Form(""),
                        outside_keys: list[str] = Form(default=[])):
        def work(cfg, info, conn):
            jc, folder = jobctl(cfg), str(info["folder"])
            problem = ""
            if job_view(jc.latest("freeze", folder)).get("active"):
                problem = "A freeze is already queued or running."
            elif job_view(jc.latest("export", folder)).get("active"):
                problem = "An export is queued or running: wait for it, then freeze."
            elif len(" ".join(version_name.split())) > versions.NAME_MAX:
                problem = f"The name is too long (at most {versions.NAME_MAX} characters)."
            elif [k for k in outside_keys if not any(
                    c["key"] == k and c["can_add"]
                    for c in outside.catalogue(cfg.outside_data_dir))]:
                problem = "That outside source cannot be added (the list says why)."
            else:
                try:
                    versions.export_ready(info["folder"])
                except versions.FreezeError as e:
                    problem = str(e)
            problem = problem or benchmark_problem(cfg)
            if problem:
                return RedirectResponse(page_url(name, error=problem), status_code=303)
            jc.submit("freeze", {"folder": folder, "name": version_name,
                                 "outside": sorted(set(outside_keys)),
                                 "outside_dir": str(cfg.outside_data_dir or "")},
                      project=folder)
            return RedirectResponse(page_url(name), status_code=303)
        return with_project(request, name, work)
