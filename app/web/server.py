"""The labeling tool's web pages. Start with `uv run app`; it listens on 127.0.0.1 only
(SPEC constraint 1) and opens the dashboard in the default browser.

The settings file is re-read on every page load, so plugging in the SSD or fixing
config.local.toml only needs a browser reload, not a restart.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import socket
import sqlite3
import sys
import threading
import webbrowser
from datetime import date, datetime
from pathlib import Path
from urllib.parse import urlencode, urlsplit

import jinja2
import markupsafe
import uvicorn
from fastapi import FastAPI, Form, Query, Request
from fastapi.exception_handlers import http_exception_handler
from fastapi.responses import Response, FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.exceptions import HTTPException
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.routing import Match

from app import config, db, project, sidecars
from app.annotate import class_map, look, owl_stills, phone, review_view
from app.modelresults import find as results_find
from app.modelresults import match as results_match
from app.optimize import runs as optimize_runs
from app.train import job as train_job
from app.studio import score as studio_score
from app.web import back as back_button
from app.web import mobile
from app.web import (annotate_pages, datasets_pages, flywheel_pages, job_columns, models_pages, optimize_pages, results_pages,
                     ssd_guard, studio_pages, train_pages)
from app.jobctl import JobControl, JobError
from app.jobctl import limits as job_limits
from app.jobctl import awake, schedule
from app.jobctl.runner import GUARD_REASON
from app.datasets import loaders as dataset_loaders
from app.datasets import worker as datasets_worker
from app.export import worker as export_worker
from app.fit import convert as fit_convert
from app.fit import pages as fit_pages
from app.bench import pages as bench_pages
from app.bench import run as bench_run
from app.evaluate import golden
from app.evaluate import run as evaluate_run
from app.fit import setup as fit_setup
from app.sam import add, class_sets, classes
from app.sam import results as sam_results
from app.screen import index as screen_index
from app.screen import job as screen_job
from app.screen import suggest as screen_suggest
from app.screen import jsonfile as screen_files
from app.screen import accept as screen_accept
from app.screen import videos as screen_videos
from app.screen import box_review
from app.review import state as review_state
from app.review import tagging as review_tagging
from app.cloud import publish as cloud_publish
from app.cloud import settings as cloud_settings
from app.cloud.client import Client as CloudClient, CloudError
from app.stages import (clips, extract, ingest, label, nereus_convert_worker, nereus_import_worker, nereus_media,
                        nereus_publish_worker, review, review_labels)

HOST = "127.0.0.1"  # never 0.0.0.0: images never leave the laptop (SPEC constraint 1)
# Host and origin rule (DESIGN D14): pages answer only to these host names, and a POST is
# accepted only from a page this app served. Stops other web pages in the browser (and DNS
# rebinding) from reading pages or changing projects.
ALLOWED_HOSTS = ["127.0.0.1", "localhost"]
WEB = Path(__file__).parent
templates = mobile.Templates(directory=WEB / "templates")   # D201: a phone request gets templates/m/<name>


def static_url(name: str) -> str:
    """/static/<name>?v=<content hash>: the address changes whenever the file does, so the
    browser never keeps using an old saved copy of a script or the stylesheet (Nick 2026-11-25)."""
    data = (WEB / "static" / name).read_bytes()
    return f"/static/{name}?v={hashlib.sha1(data).hexdigest()[:8]}"


templates.env.globals["static"] = static_url
templates.env.globals["back_to"] = back_button.parent       # D253: the back button of every page
templates.env.filters["file_exists"] = lambda p: Path(str(p)).is_file()   # D194: the rail's Flywheel link
templates.env.filters["log10"] = lambda v: math.log10(max(float(v), 1e-9))   # D194: Speed bars


@jinja2.pass_context
def _job_bar(ctx) -> str:
    """The header's job bar (UI_BRIEF §1) for any page: the app that renders the page fills it in."""
    req = ctx.get("request")
    fn = getattr(getattr(getattr(req, "app", None), "state", None), "job_bar", None)
    return fn() if fn else ""


templates.env.globals["job_bar"] = _job_bar


@jinja2.pass_context
def _m_job_bar(ctx) -> str:
    """The phone app's job bar (D201): the same job as the laptop's header bar, one line."""
    req = ctx.get("request")
    fn = getattr(getattr(getattr(req, "app", None), "state", None), "job_bar_view", None)
    bar = fn() if fn else None
    if not bar:
        return ""
    return markupsafe.Markup(templates.env.get_template("m/_jobbar.html").render(bar=bar, base=mobile.base(req)))


templates.env.globals["m_job_bar"] = _m_job_bar
templates.env.globals["nereus_note"] = nereus_media.note     # camera and capture time of an imported file
JOB_NAMES = {"sam": "SAM labeling", "extract": "Extraction", "playback": "Playback copy",
             "export": "Create dataset", "sam_add": "Add a missed object",
             "freeze": "Freeze a dataset version", "train": "Training",
             "screen": "OWL screen", "rescreen": "Re-screen (Suggest clips)", "nereus_import": "Import from Nereus",
             "nereus_convert": "Convert an uploaded video", "nereus_publish": "Publish to Nereus", "slice": "Slicing", "owl_stills": "OWL on stills", "cleanup": "Clean up", "look": "Look-alikes", "class_map": "Class map", "results": "Results", "results_map": "Results map", "dataset": "Create dataset",
             "golden": "Golden score", "optimize": "Optimize"}
AWAKE_CMD: list[str] | None = None   # tests: a fake keep-awake command (D38); None = the real one
# A duration as the pages show it: "7 min", or "2.5 h" from 90 min on.
templates.env.globals["cos"] = lambda deg: round(math.cos(math.radians(deg)), 4)   # Train new's picture tiles
templates.env.globals["sin"] = lambda deg: round(math.sin(math.radians(deg)), 4)
templates.env.globals["minutes"] = lambda s: (
    f"{max(1, math.ceil(s / 60))} min" if s < 5400 else f"{s / 3600:.1f} h")


def create_app(config_path: Path = config.DEFAULT_PATH) -> FastAPI:
    app = FastAPI(title="Urchin labeling tool", docs_url=None, redoc_url=None, openapi_url=None)
    app.mount("/static", StaticFiles(directory=WEB / "static"), name="static")

    @app.middleware("http")
    async def same_origin_only(request: Request, call_next):
        response = None
        if request.method not in ("GET", "HEAD"):
            source = request.headers.get("origin") or request.headers.get("referer") or ""
            parts = urlsplit(source)
            if parts.scheme != "http" or parts.netloc != request.headers.get("host"):
                response = PlainTextResponse(
                    "Refused: this action can only come from the app's own pages "
                    f"(got origin {source or 'none'!r}).", status_code=403)
        response = response or await call_next(request)
        # Other web pages in the browser may not embed anything this app serves, e.g. a
        # thumbnail or frame in an <img> (D14).
        response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
        if request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache"  # ask the app before reusing a copy
        return response

    # ssd_guard (Nick, 2026-12-18): the SSD unplugged shows one plain screen on every page, not a failure
    @app.middleware("http")
    async def ssd_present(request: Request, call_next):
        if not request.url.path.startswith("/static/"):
            gone = ssd_guard.missing_ssd(config_path)
            if gone:
                if request.method in ("GET", "HEAD"):
                    return templates.TemplateResponse(request, "ssd.html", {"kind": "ssd", **gone}, status_code=503)
                return PlainTextResponse(f"SSD not connected: plug in {gone['volume']}.", status_code=503)
        return await call_next(request)

    @app.exception_handler(HTTPException)
    async def no_page(request: Request, e: HTTPException):
        """The address of a button, opened or reloaded (after a lost connection, say), goes to the nearest page above it,
        as on the phone (D252), which does its own."""
        if e.status_code == 405 and request.method == "GET" and not mobile.is_mobile(request):
            up = request.url.path.rstrip("/")
            while up:
                up = up.rpartition("/")[0]
                if any(r.matches({"type": "http", "method": "GET", "path": up or "/", "headers": [], "root_path": ""})[0] == Match.FULL for r in app.routes):
                    return RedirectResponse(up or "/", status_code=303)
        return await http_exception_handler(request, e)

    @app.exception_handler(Exception)
    async def any_error(request: Request, exc: Exception):
        gone = ssd_guard.missing_ssd(config_path)          # first: with the SSD gone, nothing else is safe
        log = ssd_guard.log_error(request.url.path, exc)
        ctx = {"kind": "ssd", **gone} if gone else {
            "kind": "error", "error": f"{type(exc).__name__}: {exc}"[:400], "log": str(log or "not written")}
        return templates.TemplateResponse(request, "ssd.html", ctx, status_code=503 if gone else 500)

    @app.post("/app/restart")
    def restart_app(request: Request):
        cfg = config.load(config_path)
        try:
            busy = [j for j in jobctl(cfg).list() if j["state"] in ("running", "pausing")] if cfg.ok else []
        except Exception:   # the job list itself on a stale SSD: nothing can be running then
            busy = []
        if busy:
            return PlainTextResponse(f"Not restarted: job {busy[0]['id']} is running. Wait for it, or pause it "
                                     "on the Jobs page, then press Restart again.", status_code=409)
        ssd_guard.restart_soon()
        return HTMLResponse('<!doctype html><meta http-equiv="refresh" content="4;url=/">'
                            '<p style="font-family:sans-serif">Restarting…</p>')

    # Added last so it runs first: a request with a foreign Host never reaches a page.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=ALLOWED_HOSTS)

    # --- Job control (S4, D32): one JobControl per data folder, made at app start ---
    controls: dict[str, JobControl] = {}

    def jobctl(cfg) -> JobControl:
        """The job module for this data folder; creating it marks jobs left running by a quit
        or crash as interrupted (D34). Only called when cfg.ok (data_dir exists, D13)."""
        key = str(cfg.data_dir)
        if key not in controls:
            # not started yet: every kind is registered first, so a job that is queued or due at
            # app start never meets a runner that does not know its kind (TRACKER S8 Fixes)
            jc = JobControl(cfg.data_dir / "jobs", start=False, awake_cmd=AWAKE_CMD)
            jc.register(label.sam_kind())
            jc.register(label.add_kind())
            jc.register(export_worker.export_kind())
            jc.register(datasets_worker.freeze_kind())
            jc.register(train_job.train_kind())
            jc.register(extract.extract_kind())
            jc.register(clips.playback_kind())
            jc.register(annotate_pages.slice_kind())   # AN (D182): slice videos into stills, one video at a time
            jc.register(annotate_pages.owl_stills_kind())   # AN (D183): OWL on any still (Label)
            jc.register(annotate_pages.cleanup_kind())      # AN (D184): Clean up (rules, opt-in Pre-check)
            jc.register(look.kind())                        # D250: look-alike groups for Review
            jc.register(class_map.kind())                   # D251: a dot per mask
            jc.register(results_find.kind())                # D264: a model on its Validate stills
            jc.register(results_match.kind())               # D264: its finds next to the labels, and their map
            jc.register(annotate_pages.dataset_kind())      # AN (D189): Create dataset (accept, export, freeze)
            jc.register(nereus_import_worker.import_kind())   # Build 4 (SI bite 2b): Import from Nereus
            jc.register(nereus_convert_worker.convert_kind())  # Build 4 (SI bite 2e): one waiting upload
            jc.register(nereus_publish_worker.publish_kind())  # Build 4 (SI bite 4b): one result set
            jc.register(screen_job.screen_kind())     # sprint SC: Suggest clips (D100)
            jc.register(screen_job.rescreen_kind())   # sprint SC bite 4: re-score from the index (D101)
            jc.register(fit_convert.convert_kind())   # Build 2 (S6): one model x one camera
            jc.register(bench_run.bench_kind())       # Build 2 (S7): one test card on one board
            jc.register(bench_run.score_kind())       # D116 part 2: the laptop scores an images run
            jc.register(evaluate_run.evaluate_kind())  # Build 2 (S9): one model x one test set
            jc.register(golden.golden_kind())         # D218: one model on the golden set, when its evaluation could not
            jc.register(optimize_runs.kind())         # D221: camera settings tried on the Validate stills
            jc.register(fit_setup.setup_kind())       # Build 2 (S6): the tool environments
            # QE on PR 290: a finished training run is scored at once, so it counts as a start right away
            jc.runner.on_end.append(lambda job, cfg=cfg, jc=jc: studio_score.after_train(cfg, jc, job))
            jc.runner.on_done.append(lambda job, jc=jc: results_match.after_find(jc, job))
            jc.start()
            controls[key] = jc
            if cfg.cloud.configured:    # SI bite 2e (D174): waiting uploads, asked once a minute while the app is open
                pollers[key] = nereus_convert_worker.Poller(jc, cfg.data_dir, cfg.cloud)
                pollers[key].start()
        return controls[key]

    pollers: dict[str, nereus_convert_worker.Poller] = {}

    def close_jobs() -> None:
        """Release the job module (tests that start a second app in the same process)."""
        for poller in pollers.values():
            poller.stop()
        pollers.clear()
        for jc in controls.values():
            jc.close()
        controls.clear()

    app.state.nereus_pollers = pollers
    app.state.nereus_delete_errors = {}     # result-set folder -> why its delete was refused, shown once

    app.state.jobctl = jobctl
    app.state.close_jobs = close_jobs
    first = config.load(config_path)
    if first.ok:
        jobctl(first)

    def finish_time(seconds: float, start: str | None = None) -> str:
        """Clock time `seconds` after `start` (ISO; default now), as the page shows it (e.g.
        "6:42 PM", or with the weekday when it is not today)."""
        from datetime import datetime, timedelta
        at = (schedule.parse(start) or datetime.now()) + timedelta(seconds=seconds)
        return schedule.show(schedule.iso(at))

    def job_view(job: dict | None) -> dict:
        """A job record as pages and status calls show it; {} when there is none."""
        if not job:
            return {}
        total = job.get("total") or 0
        eta = job.get("eta_s") if job["state"] in ("running", "pausing") else None
        line = job.get("message") or ""
        if eta and job["state"] == "running":   # bite 6: time, finish, then what
            line = (f"about {templates.env.globals['minutes'](eta)} left, done by "
                    f"{finish_time(eta)} · {line}")
        params = job.get("params") or {}
        guard = job["state"] == "paused" and (job.get("stop_reason") or "").startswith(
            GUARD_REASON)
        return {**job, "line": line, "project_name": Path(job["project"]).name if job.get("project") else "",
                "what": JOB_NAMES.get(job["kind"], job["kind"]) + (
                    " (preview)" if params.get("preview") else
                    " (estimate)" if params.get("estimate") else ""),
                "item": ("frame" if job["kind"] in ("sam", "extract", "export", "freeze")
                         else "epoch" if job["kind"] == "train"
                         else "window" if job["kind"] == "screen" else "item"),
                # False for a kind that cannot pause (a conversion): the Pause button is not shown for it
                "pausable": next((jc.kinds[job["kind"]].pausable for jc in controls.values() if job["kind"] in jc.kinds),
                                 True),
                "guard_paused": guard,   # D36c: resumes by itself at twice the limit
                "guard_resume_gb": f"{2 * float((job.get('limits') or {}).get('memory_guard_gb') or 0):g}",
                "percent": round(100 * job["done"] / total, 1) if total else 0.0,
                "active": job["state"] in ("queued", "running", "pausing"),
                "start_show": schedule.show(job.get("start_at")),
                # the summary's counts, urchins first (the number the morning summary is for)
                "found": sorted(((job.get("summary") or {}).get("counts") or {}).items(),
                                key=lambda kv: ("urchin" not in kv[0], -kv[1], kv[0])),
                "stop_show": schedule.show(job.get("stop_by")),
                "stop_passed": bool(job.get("stop_by")) and schedule.parse(job["stop_by"]) <= datetime.now(),
                # UI review 1: the Jobs table's columns
                "cols": job_columns.columns({**job, "line": line}),
                "created_show": job_columns.when(job.get("created")), "ended_show": job_columns.when(job.get("ended"))}

    def read_schedule(start: str, stop: str):
        """(start_at, stop_by, problem) from the two optional clock-time fields (D37)."""
        try:
            return (*schedule.plan(start, stop), "")
        except schedule.ScheduleError as e:
            return None, None, str(e)

    def waiting_jobs(cfg, project_name: str = "") -> list[dict]:
        """Jobs waiting for Nick (bite 6b item 4): paused, pausing or interrupted; optionally
        of one project only."""
        return [v for v in (job_view(j) for j in jobctl(cfg).list())
                if v["state"] in ("pausing", "paused", "interrupted")
                and (not project_name or v["project_name"] == project_name)]

    def project_row(cfg, name: str) -> dict:
        """D125p: one row of the Projects table (read only; a project that cannot be read says so)."""
        row = {"name": name, "set": "", "classes": None, "videos": None, "frames": None, "labeled": None, "created": ""}
        try:
            info = project.open_project(cfg.data_dir, name)
            row["created"] = str(info.get("created", ""))[:10]
            row["set"] = class_sets.current(info["folder"])
            row["classes"] = len(review_classes(info) or [])
            conn = db.connect(info["folder"] / "state.sqlite")
            try:
                files = label.frames_to_label(conn, info["folder"])
                row.update(videos=len(ingest.added(conn)), frames=len(files),
                           labeled=len(label.labeled_frames(info["folder"], files)))
            finally:
                conn.close()
        except (project.ProjectError, OSError, sqlite3.Error, ValueError):
            row["problem"] = True
        return row

    def dashboard(request: Request, error: str = "", name: str = "", status: int = 200):
        cfg = config.load(config_path)
        projects = project.list_projects(cfg.data_dir) if cfg.ok else []
        return templates.TemplateResponse(request, "dashboard.html", {
            "cfg": cfg, "projects": projects, "error": error, "name": name,
            "rows": [project_row(cfg, n) for n in projects],
            "sets": class_sets.list_sets(cfg.data_dir) if cfg.ok else [],
            "waiting": waiting_jobs(cfg) if cfg.ok else [], "name_help": project.NAME_HELP,
            "last": job_view(jobctl(cfg).last_summary()) if cfg.ok else {}},
            status_code=status)

    def awake_view(jc) -> dict:
        """Keep-awake state for the pages (D38)."""
        return {"pid": jc.awake.pid(), "error": jc.awake.error, "battery": awake.on_battery()}

    @app.get("/jobs/{job_id}/log")
    def job_log(request: Request, job_id: int):
        """The job's log (reads only): a page with the menu and the way back for a browser, plain text for anything else."""
        cfg = config.load(config_path)
        if not cfg.ok:
            return PlainTextResponse("Setup problem; open the dashboard.", status_code=503)
        p = jobctl(cfg).root / f"{job_id}.log"
        if not p.is_file():
            return PlainTextResponse(f"No log for job {job_id}.", status_code=404)
        text = p.read_text(errors="replace")
        if "text/html" in request.headers.get("accept", ""):
            return templates.TemplateResponse(request, "job_log.html", {"cfg": cfg, "job_id": job_id, "text": text})
        return PlainTextResponse(text)

    # --- Live fragments (bite 6b item 6): pages poll these and swap only what changed ---
    LIVE = {
        "panel": templates.env.from_string(
            '{% from "_job.html" import job_panel %}{{ job_panel(j, back, compact) }}'),
        "banner": templates.env.from_string(
            '{% from "_job.html" import waiting_banner %}{{ waiting_banner(jobs, back) }}')}

    def live_html(text: str) -> HTMLResponse:
        return HTMLResponse(text, headers={"Cache-Control": "no-store"})

    def job_bar_view(cfg) -> dict:
        """UI_BRIEF §1: the running job (or the first queued one) and how many wait behind it."""
        jobs = [job_view(j) for j in jobctl(cfg).list()]
        running = [j for j in jobs if j["state"] in ("running", "pausing")]
        queued = sorted((j for j in jobs if j["state"] == "queued"), key=lambda j: j["id"])   # first in line first
        paused = [j for j in jobs if j["state"] in ("paused", "interrupted")]
        newest = max(running + queued, key=lambda j: j["id"], default=None)
        # mock v5: the job just pressed answers at once with its place in line, behind the running one
        just = ({"what": newest["what"], "place": queued.index(newest) + 1} if running and newest in queued else None)
        now = (running or queued or [None])[0]
        if now:     # Label's OWL + SAM: the whole pair's time left, as Label's line shows it (Nick, 2026-12-16)
            left = owl_stills.chain_left(jobs, now)
            now = {**now, "left_text": owl_stills.time_text(max(1.0, left)) if left is not None else ""}
        if now and now["kind"] == "optimize" and now["state"] == "running":      # the page's own number (D221)
            left = optimize_runs.seconds_left(cfg, now["params"])
            now = {**now, "left_text": owl_stills.time_text(max(1.0, left)) if left is not None else ""}
        if now and now["kind"] == "convert" and not now.get("eta_s") and now["state"] == "running":
            # Nick, 2026-12-08: the header bar is the one place for a build's progress and time left
            from app.studio import deploy as studio_deploy
            jc = jobctl(cfg)
            left = studio_deploy.time_left(now, studio_deploy.typical_seconds(jc, (now.get("params") or {}).get("camera")))
            now = {**now, "eta_s": left} if left else now
        ended = [j for j in jobs if j["state"] in ("done", "error", "cancelled")]
        last = max(ended, key=lambda j: j["id"], default=None) if not (running or queued or paused) else None
        return {"now": now, "running": len(running),
                "queued": len(queued) - (0 if running else 1 if queued else 0),
                "just": just, "paused": paused[0] if paused and not (running or queued) else None,
                # Nick, 2026-12-08 (review rank 6, cut e): the idle bar says the last job, so Projects is just the list
                "last": last}

    def job_bar_html() -> str:
        cfg = config.load(config_path)
        if not cfg.ok:
            return ""
        return markupsafe.Markup(templates.env.get_template("_job_bar.html").render(bar=job_bar_view(cfg)))

    app.state.job_bar = job_bar_html

    def job_bar_view_now():
        cfg = config.load(config_path)
        return job_bar_view(cfg) if cfg.ok else None

    app.state.job_bar_view = job_bar_view_now

    @app.get("/live/jobbar", response_class=HTMLResponse)
    def live_job_bar(request: Request):
        if mobile.is_mobile(request):     # D201: the phone app's bar
            return live_html(templates.env.get_template("m/_jobbar.html").render(bar=job_bar_view_now() or {},
                                                                                  base=mobile.base(request)))
        return live_html(str(job_bar_html()))

    @app.get("/live/jobs", response_class=HTMLResponse)
    def live_jobs(request: Request):
        cfg = config.load(config_path)
        if not cfg.ok:
            return live_html("")
        return templates.TemplateResponse(request, "_jobs_table.html", {
            "jobs": [job_view(j) for j in jobctl(cfg).list()]},
            headers={"Cache-Control": "no-store"})

    @app.get("/live/banner", response_class=HTMLResponse)
    def live_banner(project: str = "", back: str = "/jobs"):
        cfg = config.load(config_path)
        if not cfg.ok:
            return live_html("")
        return live_html(LIVE["banner"].render(jobs=waiting_jobs(cfg, project),
                                               back=safe_back(back)))

    @app.get("/p/{name}/live/{kind}", response_class=HTMLResponse)
    def live_panel(request: Request, name: str, kind: str, back: str = "", compact: str = ""):
        """The latest job of this kind in this project, as the pages show it."""
        if kind not in ("sam", "extract", "export", "freeze", "train", "evaluate", "screen", "rescreen",
                        "nereus_import", "nereus_convert", "nereus_publish"):
            return PlainTextResponse(f"No job kind {kind!r}.", status_code=404)
        return with_project(request, name, lambda cfg, info, conn: live_html(
            LIVE["panel"].render(j=publish_job(cfg, info["folder"]) if kind == "nereus_publish" else job_view(
                train_job.at_work(jobctl(cfg), info["folder"]) if kind == "train" else
                jobctl(cfg).latest(     # a conversion belongs to no project (D174)
                    kind, None if kind == "nereus_convert" else str(info["folder"]))),
                                 back=safe_back(back or f"/p/{name}"), compact=bool(compact))))

    def publish_job(cfg, folder: Path) -> dict:
        """The project's latest Publish job as the Export page and its live panel both show it: a line that
        names a result set deleted from Nereus since says so (QC PR 318)."""
        job = job_view(jobctl(cfg).latest("nereus_publish", str(folder)))
        gone = {i for h in nereus_publish_worker.history(folder) for i in h["withdrawn"]}
        if gone & set(re.split(r"[^A-Za-z0-9_-]+", job.get("line", ""))):      # the whole id, not a part of one
            job["line"] += " · since deleted from Nereus"
        return job

    @app.get("/jobs", response_class=HTMLResponse)
    def jobs_page(request: Request, note: str = "", error: str = "", p: str = ""):
        cfg = config.load(config_path)
        if not cfg.ok:
            return dashboard(request, status=503)
        jc = jobctl(cfg)
        info = None
        if p:   # Nick, 2026-12-08 (review rank 6): Jobs opened from a project keeps that project's rail
            try:
                info = project.open_project(cfg.data_dir, p)
            except (project.ProjectError, OSError):
                info = None
        return templates.TemplateResponse(request, "jobs.html", {
            "cfg": cfg, "info": info, "note": note, "error": error, "jobs": [job_view(j) for j in jc.list()],
            "limits": job_limits.load(jc.root), "devices": job_limits.DEVICES,
            "cores": os.cpu_count() or 1, "free_gb": round(job_limits.free_gb(), 1),
            "awake": awake_view(jc), "waiting": waiting_jobs(cfg), **phone_app_links(cfg)})

    def phone_app_links(cfg) -> dict:
        """D201: the phone app's links (home network, Tailscale) and a QR code of the first, when its server runs."""
        from app.annotate import phone_server
        if phone_server._state.get("status") is not True or not phone_server._state.get("main"):
            return {"phone_links": [], "phone_qr": ""}
        tok = mobile.app_token(cfg.data_dir)
        links = [{"where": "Tailscale" if a.startswith("100.") else "Home Wi-Fi",
                  "link": f"http://{a}:{phone_server.PORT}/a/{tok}/"}
                 for a in phone.listen_addresses() if a != "127.0.0.1"]
        return {"phone_links": links, "phone_qr": phone.qr_svg(links[0]["link"]) if links else ""}

    @app.post("/jobs/settings")
    def jobs_settings(request: Request, device: str = Form("auto"), threads: str = Form(""),
                      low_priority: str = Form(""), pause_s: str = Form("0"),
                      memory_guard: str = Form(""), memory_guard_gb: str = Form("")):
        """Save the limits (D36); they apply to jobs that start from now on."""
        cfg = config.load(config_path)
        if not cfg.ok:
            return dashboard(request, status=503)
        try:
            job_limits.save(jobctl(cfg).root, {
                "device": device, "threads": threads, "low_priority": low_priority,
                "pause_s": pause_s, "memory_guard": memory_guard,
                "memory_guard_gb": memory_guard_gb})
        except job_limits.LimitsError as e:
            return RedirectResponse("/jobs?" + urlencode({"error": str(e)}), status_code=303)
        return RedirectResponse("/jobs?" + urlencode(
            {"note": "Saved. Jobs that start from now on use these limits; a running job "
                     "keeps the ones it started with."}), status_code=303)

    def safe_back(back: str) -> str:
        """Only a path on this app: "/..." but not "//host"."""
        return back if back.startswith("/") and not back.startswith("//") else "/jobs"

    @app.post("/jobs/{job_id}/{action}")
    def job_action(request: Request, job_id: int, action: str, back: str = Form("/jobs"),
                   stop: str = Form("")):
        """Pause / Resume / Cancel any job (D34), or set its Stop by (a clock time, empty
        clears it); back to the page the button was on."""
        cfg = config.load(config_path)
        if not cfg.ok:
            return dashboard(request, status=503)
        do = {"pause": "pause", "resume": "resume", "cancel": "cancel",
              "start-now": "start_now", "stop-by": "set_stop_by"}.get(action)
        if do is None:
            return PlainTextResponse(f"No job action {action!r}.", status_code=404)
        back, note = safe_back(back), ""
        try:
            jc = jobctl(cfg)
            if do == "set_stop_by":
                start = schedule.parse(jc.status(job_id).get("start_at"))
                after = max(start, datetime.now()) if start else datetime.now()
                jc.set_stop_by(job_id, schedule.next_time(stop, after) if stop.strip() else None)
            else:
                getattr(jc, do)(job_id)
        except (JobError, schedule.ScheduleError) as e:
            note = str(e)
        sep = "&" if "?" in back else "?"
        return RedirectResponse(back + (sep + urlencode({"note": note}) if note else ""),
                                status_code=303)

    fit_pages.register(app, templates, config_path, jobctl, dashboard)   # Build 2: "What runs where"
    bench_pages.register(app, templates, config_path, dashboard)          # Build 2 (S7): the rig log
    bench_pages.register_cards(app, templates, config_path, dashboard, jobctl)   # Build 2 (S7): test cards, runs

    @app.get("/", response_class=HTMLResponse)
    def home(request: Request):
        return dashboard(request)

    @app.post("/projects")
    def new_project(request: Request, name: str = Form(""), set_name: str = Form("")):
        cfg = config.load(config_path)
        if not cfg.ok:
            return dashboard(request, status=503)
        name = name.strip()
        try:
            project.create(cfg.data_dir, name)
        except project.ProjectError as e:
            return dashboard(request, error=str(e), name=name, status=400)
        except OSError as e:
            return dashboard(request, error=f"Could not create the project folder: {e}. "
                             "Check that the SSD is plugged in and not full.", name=name,
                             status=500)
        if set_name:   # D125p: a new project can start from a class set (it has nothing in use yet)
            try:
                class_sets.load_set(cfg.data_dir, project.project_path(cfg.data_dir, name), set_name)
            except (class_sets.SetError, classes.ClassesError) as e:
                return RedirectResponse(f"/p/{name}/classes?" + urlencode({"error": str(e)}), status_code=303)
        return RedirectResponse(f"/p/{name}/annotate/media", status_code=303)

    def with_project(request: Request, name: str, work):
        """Open the project, run work(cfg, info, conn), always close the database.
        Settings or project problems go back to the dashboard with the message."""
        cfg = config.load(config_path)
        if not cfg.ok:
            return dashboard(request, status=503)
        try:
            info = project.open_project(cfg.data_dir, name)
            conn = db.connect(info["folder"] / "state.sqlite")
        except (project.ProjectError, OSError, sqlite3.Error) as e:
            return dashboard(request, error=str(e), status=404)
        try:
            return work(cfg, info, conn)
        finally:
            conn.close()

    def owl_status(info, conn) -> dict:
        """The OWL screen row (D125d): the latest screen job's state, else what the index holds; {} when OWL never ran."""
        cfg = config.load(config_path)
        j = job_view(jobctl(cfg).latest("screen", str(info["folder"]))) if cfg.ok else {}
        try:
            rows = [screen_videos.counts(info["folder"], v["path_code"]) for v in ingest.added(conn)]
        except (OSError, ValueError):
            rows = []
        stills = sum(r["stills"] or 0 for r in rows)
        boxed = sum(r["with_boxes"] or 0 for r in rows)
        if not j and not stills:
            return {}
        state = ("done" if j.get("state") in (None, "done") else j["state"]) if stills or j else "not started"
        if j.get("active"):
            state = "in progress"
        return {"state": state, "counts": f"{stills} stills · {boxed} with boxes" if stills else ""}

    def stages_with_labels(info, conn) -> list[dict]:
        """The stage table, with SAM labeling counted from the results on disk (bite 6c, Nick:
        a finished run still said "not started"): a kept frame counts once it has a results
        file. "done" = every kept frame has one; a class added later still shows on the
        Labeling page's Run plan."""
        stages = db.stage_statuses(conn)
        files = label.frames_to_label(conn)
        n = len(label.labeled_frames(info["folder"], files))
        owl = owl_status(info, conn)
        for s in stages:
            if s["stage"] == "clips" and owl:   # e2e test: the OWL screen row said "not started" after a run
                s.update(owl)
            if s["stage"] == "labeling" and files and n:
                s.update(state="done" if n == len(files) else "in progress",
                         counts=f"{n} of {len(files)} frames labeled")
        return stages

    def overview(cfg, info, conn) -> dict:
        """D125p (Nick 2026-12-02: the project page repeated the rail): the project's numbers in one row, and the one
        next step (its page and the button's words)."""
        cl = review_classes(info) or []
        vids = ingest.added(conn)
        on = included_videos(info, conn)
        try:
            counts = [screen_videos.counts(info["folder"], v["path_code"]) for v in vids]
        except (OSError, ValueError):
            counts = []
        stills = sum(c["stills"] or 0 for c in counts)
        boxed = sum(c["with_boxes"] or 0 for c in counts)
        try:
            rb = box_review.stills(info["folder"], on, owl_prompts(info))
        except (OSError, ValueError):
            rb = []
        files = label.frames_to_label(conn)
        labeled = len(label.labeled_frames(info["folder"], files))
        ex = next((s for s in db.stage_statuses(conn) if s["stage"] == "export"), {})
        n = info["name"]
        if not classes.file_path(info["folder"]).is_file():
            nxt = ("Set classes", f"/p/{n}/classes")
        elif not vids:
            nxt = ("Add videos", f"/p/{n}/owl")
        elif not stills:
            nxt = ("Run OWL", f"/p/{n}/owl")
        elif any(not r["checked"] for r in rb):
            nxt = ("Review boxes", f"/p/{n}/owl/boxes")
        elif files and labeled < len(files):
            nxt = ("Run SAM", f"/p/{n}/labeling")
        elif labeled:
            nxt = ("Review masks", f"/p/{n}/labels") if ex.get("state") != "done" else ("Export", f"/p/{n}/export")
        else:
            nxt = ("Run OWL", f"/p/{n}/owl")
        return {"classes": len(cl), "set": class_sets.current(info["folder"]), "videos": len(vids), "included": len(on),
                "stills": stills, "boxed": boxed, "to_check": sum(not r["checked"] for r in rb), "frames": len(files),
                "labeled": labeled, "export": ex.get("state") or "not started", "next": nxt}

    @app.get("/p/{name}")
    def project_home(name: str):
        """Nick, 2026-12-15: opening a project goes straight to Annotate (the old overview page is not linked)."""
        return RedirectResponse(f"/p/{name}/annotate", status_code=303)

    @app.get("/p/{name}/overview", response_class=HTMLResponse)
    def project_page(request: Request, name: str):
        return with_project(request, name, lambda cfg, info, conn: templates.TemplateResponse(
            request, "project.html", {
                "cfg": cfg, "info": info, "stages": stages_with_labels(info, conn), "o": overview(cfg, info, conn),
                "class_names": [c["name"] for c in (review_classes(info) or [])],
                "classes_saved": classes.file_path(info["folder"]).is_file(),
                "waiting": waiting_jobs(cfg, info["name"]), "nereus": cfg.cloud.configured,
                # bite 6b item 8: each job stage row shows its latest job, live
                "jobs": {k: job_view(jobctl(cfg).latest(k, str(info["folder"])))
                         for k in ("sam", "extract")}}))

    def ingest_url(name: str, folder: str) -> str:
        return f"/p/{name}/ingest?" + urlencode({"folder": folder})

    def folder_view(cfg, conn, folder: str) -> dict:
        """A folder's videos to add (Ingest; Nick 2026-12-02 also on Videos + OWL, D125n): here, error, subfolders,
        videos (with thumbnails), added_paths, added_elsewhere."""
        start = folder.strip() or next((str(r) for r in cfg.video_roots if r.is_dir()), "")
        here = Path(start).expanduser() if start else None
        error, subfolders, videos = "", [], []
        if here is None:
            error = "No video folder found. Paste a folder path."
        elif not here.is_dir():
            error = f"Folder not found: {here}. Check the path, or plug in the SSD."
        else:
            subfolders = sorted(p for p in here.iterdir() if p.is_dir() and not p.name.startswith("."))
            try:
                videos = ingest.scan(here)
            except ingest.IngestError as e:
                error = str(e)
        for v in videos:
            ingest.thumbnail(v, cfg.data_dir / "thumbs")
        keys = ingest.added_keys(conn)
        added_paths = set(keys.values())
        elsewhere = {str(v.path): keys[(v.path.name, v.size)] for v in videos
                     if (v.path.name, v.size) in keys and keys[(v.path.name, v.size)] != str(v.path)}
        return {"here": here, "error": error, "subfolders": subfolders, "videos": videos,
                "added_paths": added_paths, "added_elsewhere": elsewhere,
                # Nick, 2026-12-08: Media Ingest's picker lists only the videos not in the project yet
                "fresh": [v for v in videos if str(v.path) not in added_paths and str(v.path) not in elsewhere],
                "meta": {str(v.path): screen_videos.meta(str(v.path)) for v in videos}}

    NEREUS_ERRORS = {      # fixed text by code: nothing from the address bar is shown (QC PR 306)
        "not_connected": "The app is not connected to Nereus: set [cloud] in config.local.toml.",
        "busy": "An import for this customer is already queued or running.",
        "date_from": "From must be a date like 2026-12-01.",
        "date_to": "To must be a date like 2026-12-01.",
        "date_order": "To is earlier than From.",
        "no_customer": "Choose a customer first."}

    def nereus_view(cfg, info, org: str, error: str) -> dict:
        """Import from Nereus (SI bite 2b) as the Media Ingest page shows it at once: nothing here asks the
        dashboard, so the page opens the same with the laptop offline (QC PR 306). The customers and cameras come
        in a second request (`nereus_form`)."""
        view = {"configured": cfg.cloud.configured, "error": NEREUS_ERRORS.get(error, ""), "org": org,
                "job": job_view(jobctl(cfg).latest("nereus_import", str(info["folder"]))),
                "waiting": [], "convert_error": "", "convert_held": "", "convert_job": job_view(jobctl(cfg).latest("nereus_convert"))}
        if poller := pollers.get(str(cfg.data_dir)):    # SI bite 2e: what the last round saw; no call from here
            view.update(waiting=poller.waiting, convert_error=poller.error, convert_held=poller.held)
        return view

    def nereus_lists(cfg, org: str) -> dict:
        """The customers, and the chosen customer's cameras, asked from the dashboard with a short wait. The key
        never reaches a page."""
        view = {"error": "", "orgs": [], "cameras": [], "org": ""}
        key, problem = cloud_settings.read_key(cfg.cloud.staff_key_file)
        if problem:
            return {**view, "error": problem}
        try:
            client = CloudClient(cfg.cloud.dashboard_url, key, timeout=5)
            view["orgs"] = sorted(client.orgs(), key=lambda o: str(o.get("name", "")).lower())
            if org in {o.get("org_id") for o in view["orgs"]}:
                view["org"], view["cameras"] = org, list(client.cameras(org))
        except CloudError as e:
            view["error"] = str(e)
        return view

    @app.get("/p/{name}/ingest/nereus", response_class=HTMLResponse)
    def nereus_form(request: Request, name: str, folder: str = "", org: str = ""):
        """The Import form, loaded by the page after it is shown."""
        def work(cfg, info, conn):
            if not cfg.cloud.configured:
                return live_html("")
            return templates.TemplateResponse(request, "_nereus.html", {
                "info": info, "here": folder, "nereus": {
                    **nereus_lists(cfg, org),
                    "job": job_view(jobctl(cfg).latest("nereus_import", str(info["folder"])))}},
                headers={"Cache-Control": "no-store"})
        return with_project(request, name, work)

    @app.post("/p/{name}/ingest/nereus")
    def ingest_nereus(request: Request, name: str, folder: str = Form(""), org: str = Form(""),
                      camera: str = Form(""), date_from: str = Form(""), date_to: str = Form("")):
        """Queue an Import from Nereus job for one customer (optionally one camera and a span of days)."""
        def work(cfg, info, conn):
            def back(**q):
                return RedirectResponse(ingest_url(name, folder) + "&" + urlencode({"org": org, **q}) + "#nereus",
                                        status_code=303)
            jc = jobctl(cfg)
            if not cfg.cloud.configured:
                return back(nereus_error="not_connected")
            if any(j["kind"] == "nereus_import" and j["state"] in ("queued", "running", "pausing")
                   and (j.get("params") or {}).get("org_id") == org for j in jc.list()):
                return back(nereus_error="busy")    # in any project: they share the customer's folder (D173)
            days = []
            for code, day, end in (("date_from", date_from, "T00:00:00Z"), ("date_to", date_to, "T23:59:59Z")):
                if day:
                    try:
                        date.fromisoformat(day)
                    except ValueError:
                        return back(nereus_error=code)
                days.append(day + end if day else "")
            if date_from and date_to and date_to < date_from:
                return back(nereus_error="date_order")
            try:
                params = nereus_import_worker.job_params(info["folder"], cfg.data_dir, cfg.cloud, org, camera, *days)
            except ValueError:
                return back(nereus_error="no_customer")
            jc.submit("nereus_import", params, project=str(info["folder"]))
            return back()
        return with_project(request, name, work)

    @app.get("/p/{name}/ingest", response_class=HTMLResponse)
    def ingest_page(request: Request, name: str, folder: str = "", note: str = "", org: str = "",
                    nereus_error: str = ""):
        def work(cfg, info, conn):
            start = folder.strip() or next((str(r) for r in cfg.video_roots if r.is_dir()), "")
            here = Path(start).expanduser() if start else None
            error, subfolders, videos = "", [], []
            if here is None:
                error = "No video folder found. Paste a folder path below."
            elif not here.is_dir():
                error = f"Folder not found: {here}. Check the path, or plug in the SSD."
            else:
                subfolders = sorted(p for p in here.iterdir()
                                    if p.is_dir() and not p.name.startswith("."))
                try:
                    videos = ingest.scan(here)
                except ingest.IngestError as e:
                    error = str(e)
            for v in videos:
                ingest.thumbnail(v, cfg.data_dir / "thumbs")
            stills = ingest.find_stills(here) if here is not None and here.is_dir() else []
            have = ingest.added_stills(conn)
            keys = ingest.added_keys(conn)
            return templates.TemplateResponse(request, "ingest.html", {
                "cfg": cfg, "info": info, "here": here, "error": error,
                "subfolders": subfolders, "videos": videos, "added": ingest.added(conn),
                "stills": len(stills), "stills_new": sum(
                    1 for p in stills if (p.name, p.stat().st_size) not in have),
                "stills_added": len(have), "max_stills": ingest.MAX_STILLS, "note": note,
                "nereus": nereus_view(cfg, info, org, nereus_error),
                "added_paths": set(keys.values()),
                # a copy of this video from another folder is already in the project (D13)
                "added_elsewhere": {str(v.path): keys[(v.path.name, v.size)] for v in videos
                                    if (v.path.name, v.size) in keys
                                    and keys[(v.path.name, v.size)] != str(v.path)}})
        return with_project(request, name, work)

    @app.get("/thumbs/{code}.jpg")
    def thumb(code: str):
        """Video thumbnails made by the ingest page; only names like 3fa9c1.jpg, only from
        <data_dir>/thumbs/ (no path from the request reaches the disk)."""
        cfg = config.load(config_path)
        path = cfg.data_dir / "thumbs" / f"{code}.jpg" if cfg.ok else None
        if not ingest.THUMB_CODE.match(code) or path is None or not path.is_file():
            return PlainTextResponse("no thumbnail", status_code=404)
        return FileResponse(path, media_type="image/jpeg")

    @app.post("/p/{name}/ingest/add")
    def ingest_add(request: Request, name: str, folder: str = Form(""),
                   paths: list[str] = Form([]), back: str = Form("")):
        def work(cfg, info, conn):
            # Only videos the scan of this folder found can be added, never an arbitrary path.
            picked = set(paths)
            try:
                videos = ingest.scan(Path(folder))
            except ingest.IngestError:
                videos = []
            ingest.add(conn, [v for v in videos if str(v.path) in picked])
            if back == "owl":   # D125n: added from Videos + OWL, back there with the same folder open
                return RedirectResponse(f"/p/{name}/owl?" + urlencode({"folder": folder, "add": 1}) + "#add",
                                        status_code=303)
            return RedirectResponse(ingest_url(name, folder), status_code=303)
        return with_project(request, name, work)

    @app.post("/p/{name}/ingest/stills")
    def ingest_stills(request: Request, name: str, folder: str = Form("")):
        """Copy the still images under this folder into the project (bite 5). Only a folder
        that exists; the images are only read."""
        def work(cfg, info, conn):
            here = Path(folder)
            if not folder or not here.is_dir():
                note = f"Folder not found: {folder}."
            else:
                try:
                    n = ingest.add_stills(conn, here, extract.frames_dir(info["folder"]))
                    def many(k, one, more):  # "1 was", "2 were" (QE nit, PR 16)
                        return f"{n[k]} {one if n[k] == 1 else more}"
                    note = (f"Added {many('added', 'still image', 'still images')}" +
                            (f"; {many('skipped', 'was', 'were')} already in the project"
                             if n["skipped"] else "") +
                            (f"; {many('unreadable', 'could not be read and was',
                                       'could not be read and were')} left out"
                             if n["unreadable"] else "") + ". They are in Review frames.")
                except ingest.IngestError as e:
                    note = str(e)
            return RedirectResponse(ingest_url(name, folder) + "&" + urlencode({"note": note}),
                                    status_code=303)
        return with_project(request, name, work)

    @app.post("/p/{name}/ingest/remove")
    def ingest_remove(request: Request, name: str, folder: str = Form(""), path: str = Form("")):
        def work(cfg, info, conn):
            ingest.remove(conn, path)
            return RedirectResponse(ingest_url(name, folder), status_code=303)
        return with_project(request, name, work)

    def playback_jobs(cfg, info) -> dict[str, dict]:
        """The newest playback job per video code of this project."""
        out: dict[str, dict] = {}
        for j in jobctl(cfg).list():   # newest first
            if j["kind"] == "playback" and j["project"] == str(info["folder"]):
                out.setdefault(j["params"].get("code"), job_view(j))
        return out

    strip_file = re.compile(r"^\d{4}\.jpg$")

    def clip_status(cfg, info, videos) -> dict:
        found = playback_jobs(cfg, info)
        out = {}
        for v in videos:
            code = v["path_code"]
            st = found.get(code, {})
            out[code] = {**st, "ready": clips.ready(info["folder"], code)}
        return out

    def screen_view(cfg, info, videos) -> dict:
        """Sprint SC bite 1: the screen's job, its summary and the prompts it would use."""
        job = job_view(jobctl(cfg).latest("screen", str(info["folder"])))
        rejob = job_view(jobctl(cfg).latest("rescreen", str(info["folder"])))
        idx = screen_index.read_index(info["folder"])
        problem = ""
        try:
            rows = screen_suggest.load_classes(info["folder"])
        except classes.ClassesError as e:   # the Labeling page shows where
            rows, problem = [], f"classes.yaml has a problem ({e}); add the classes here."
        except screen_files.Unreadable as e:   # QE PR 164: shown, never replaced silently
            rows, problem = [], str(e)
        try:
            screen_accept.load_decisions(info["folder"])
        except screen_files.Unreadable as e:   # QE PR 165
            problem = problem or str(e)
        summary = screen_index.summary(info["folder"], videos)
        # QE PR 163: the job's own wall time, model load included, beside the per-video sum
        if job.get("state") == "done" and job.get("started") and job.get("ended"):
            summary["job_s"] = (schedule.parse(job["ended"]) - schedule.parse(job["started"])).total_seconds()
            # the footage this job finished: videos whose done.json it wrote
            mine = sum(float(v["duration_s"] or 0) for v in videos
                       if (d := screen_index.read_done(info["folder"], v["path_code"]))
                       and d.get("finished", "") >= job["started"][:19])
            summary["job_ratio"] = round(summary["job_s"] / mine, 3) if mine else None
        return {"screen_job": job, "rescreen_job": rejob, "screen": summary, "screen_classes": rows,
                "screen_unreadable": problem if problem and not problem.startswith("classes.yaml") else "",
                "screen_prompts": screen_suggest.prompts_of(rows), "screen_problem": problem,
                "screen_every": (idx or {}).get("every_s", screen_index.EVERY_S)}

    @app.get("/p/{name}/clips", response_class=HTMLResponse)
    def clips_page(request: Request, name: str, v: str = "", screen_error: str = ""):
        def work(cfg, info, conn):
            videos = ingest.added(conn)
            current = next((r for r in videos if r["path_code"] == v), videos[0] if videos else None)
            status = clip_status(cfg, info, videos)
            strip = (clips.strip_frames(info["folder"], current["path_code"])
                     if current and status[current["path_code"]]["ready"] else [])
            every = info["settings"]["seconds_between_samples"]
            try:
                all_clips, clip_error = clips.load_clips(info["folder"]), ""
            except clips.ClipError as e:
                all_clips, clip_error = [], str(e)
            mine = [c for c in all_clips if current and c["video"] == current["path"]]
            return templates.TemplateResponse(request, "clips.html", {
                "cfg": cfg, "info": info, "videos": videos, "current": current,
                "clips": mine, "clip_error": clip_error, "every": every,
                "cap": info["settings"]["frame_cap"],
                "summary": clips.summary(videos, all_clips, every),
                "status": status, "strip": [p.name for p in strip],
                # videos with no copy and no job queued or running: what the button starts
                "idle": sum(1 for st in status.values() if not st["ready"]
                            and st.get("state") not in ("queued", "running")),
                "strip_every": clips.STRIP_EVERY_S, "screen_error": screen_error,
                **screen_view(cfg, info, videos)})
        return with_project(request, name, work)

    @app.post("/p/{name}/clips/screen")
    def clips_screen(request: Request, name: str, v: str = Form(""), prompts: str | None = Form(None),
                     start: str = Form(""), stop: str = Form(""), keep_awake: str = Form("")):
        """Sprint SC bite 1 (D100): queue a screen job over every video of the project. A paused
        or interrupted screen is replaced; its stills stay in the index and are not redone."""
        def back(error: str = ""):
            q = {"v": v, **({"screen_error": error} if error else {})}
            return RedirectResponse(f"/p/{name}/clips?" + urlencode(q), status_code=303)

        def work(cfg, info, conn):
            start_at, stop_by, problem = read_schedule(start, stop)
            if problem:
                return back(problem)
            jc = jobctl(cfg)
            old = job_view(jc.latest("screen", str(info["folder"])))
            if old.get("active") or old.get("state") == "scheduled":
                return back("A screen is already queued, scheduled or running.")
            st = {**project.DEFAULT_SETTINGS, **info["settings"]}
            try:
                # bite 2: the panel's classes' prompts unless the form gives its own
                wanted = (prompts.split(",") if prompts is not None else
                          screen_suggest.prompts_of(screen_suggest.load_classes(info["folder"])))
            except (screen_files.Unreadable, classes.ClassesError) as e:
                return back(str(e))
            try:
                p = screen_job.params(info["folder"], ingest.added(conn), wanted,
                                      duplicate_distance=st["duplicate_distance"])
            except ValueError as e:
                return back(str(e))
            if old.get("state") in ("paused", "interrupted"):
                try:
                    jc.cancel(old["id"])
                except JobError:
                    pass
            jc.submit("screen", p, project=str(info["folder"]), start_at=start_at,
                      stop_by=stop_by, keep_awake=bool(keep_awake))
            return back()
        return with_project(request, name, work)

    # ---- OWL screen page (OWL_FLOW_SPEC step 3, D125): classes, video list, include / exclude, Run ----

    def owl_prompts(info) -> list[str]:
        cl = review_classes(info) or []
        return list(dict.fromkeys(p for c in cl if c["kind"] == "object" for p in c["prompts"]))

    @app.get("/p/{name}/owl", response_class=HTMLResponse)
    def owl_page(request: Request, name: str, sort: str = "site", error: str = "", folder: str = "", add: int = 0):
        def work(cfg, info, conn):
            vids = ingest.added(conn)
            # D125n (Nick 2026-12-02): the video picker is on this page: open when there are no videos yet, or
            # after Add videos / a folder was opened here; no separate Ingest page in the flow
            picker = folder_view(cfg, conn, folder) if (add or folder or not vids) else None
            try:
                rows = screen_videos.rows(info["folder"], vids, sort)
            except screen_files.Unreadable as e:
                rows, error2 = [dict(v, **screen_videos.meta(v["path"]), included=True, stills=None,
                                     with_boxes=None, name=Path(v["path"]).name) for v in vids], str(e)
            else:
                error2 = ""
            on = [r for r in rows if r["included"]]
            cl = review_classes(info) or []
            n_frames = len(screen_videos.frame_samples(info["folder"], on, owl_prompts(info)))
            try:   # Review's "left to check" (flow mock v5)
                rb = box_review.stills(info["folder"], on, owl_prompts(info))
            except screen_files.Unreadable:
                rb = []
            todo = [r for r in on if r["stills"] is None]
            return templates.TemplateResponse(request, "owl.html", {
                "to_check": sum(not r["checked"] for r in rb), "n_review": len(rb),
                "minutes_todo": screen_videos.estimate_min(todo) if todo else 0, "n_todo": len(todo),
                "cfg": cfg, "info": info, "rows": rows, "sort": sort if sort in screen_videos.SORTS else "site",
                "sorts": screen_videos.SORTS, "n_on": len(on), "minutes": screen_videos.estimate_min(on) if on else 0,
                "classes": [c for c in cl if c["kind"] == "object"], "error": error or error2,
                "box_threshold": screen_videos.BOX_THRESHOLD, "n_frames": n_frames,
                "extract": extract_job(cfg, info),
                "job": job_view(jobctl(cfg).latest("screen", str(info["folder"]))),
                "colours": {c["id"]: classes.colour(c["id"], [c]) for c in cl}, "picker": picker})
        return with_project(request, name, work)

    def included_videos(info, conn) -> list[dict]:
        off = screen_videos.excluded(info["folder"])
        return [v for v in ingest.added(conn) if v["path_code"] not in off]

    @app.get("/p/{name}/owl/boxes", response_class=HTMLResponse)
    def owl_boxes_page(request: Request, name: str, cls: str = "", order: str = "most"):
        """Review boxes (OWL_FLOW_SPEC step 4): the stills that go on to Make frames, to check or checked."""
        def work(cfg, info, conn):
            prompts = owl_prompts(info)
            error, rows = "", []
            try:
                rows = box_review.stills(info["folder"], included_videos(info, conn), prompts,
                                         cls if cls in prompts else "", order)
            except screen_files.Unreadable as e:
                error = str(e)
            return templates.TemplateResponse(request, "review_boxes.html", {
                "cfg": cfg, "info": info, "rows": rows, "prompts": prompts, "cls": cls if cls in prompts else "",
                "order": order if order in box_review.ORDERS else "most", "orders": box_review.ORDERS,
                "n_checked": sum(r["checked"] for r in rows), "error": error,
                "n_big": sum(r["big"] for r in rows),
                "box_threshold": box_review.BOX_THRESHOLD,
                "names": {p: c["name"] for c in reversed(review_classes(info) or [])
                          if c["kind"] == "object" for p in c["prompts"]},
                "colours": {p: classes.colour(c["id"], [c]) for c in reversed(review_classes(info) or [])
                            if c["kind"] == "object" for p in c["prompts"]}})
        return with_project(request, name, work)

    @app.get("/p/{name}/owl/boxes/still")
    def owl_boxes_still(request: Request, name: str, code: str, t: float):
        """One still's boxes for the viewer: OWL's (every score, for the slider) and the ones it goes on with."""
        def work(cfg, info, conn):
            s = next((s for s in screen_index.read_stills(info["folder"], code)
                      if s.get("status") == "screened" and box_review.ms(s["t"]) == box_review.ms(t)), None)
            if s is None:
                return JSONResponse({"error": f"No screened still at {t} s in video {code}."}, 404)
            try:
                checked = box_review.read(info["folder"], code)
            except screen_files.Unreadable as e:
                return JSONResponse({"error": str(e)}, 409)
            return JSONResponse({"owl": s.get("boxes") or [], "boxes": box_review.boxes(s, checked),
                                 "checked": box_review.ms(t) in checked, "threshold": box_review.BOX_THRESHOLD})
        return with_project(request, name, work)

    @app.get("/p/{name}/owl/boxes/image")
    def owl_boxes_image(request: Request, name: str, code: str, t: float, w: int = 0):
        """The still at full size from the original video (read only), for the viewer; only a screened still
        of an added video, cached in owl_review/img/ (so a web page cannot make the app decode any time)."""
        def work(cfg, info, conn):
            video = next((v for v in ingest.added(conn) if v["path_code"] == code), None)
            ok = video and any(s.get("status") == "screened" and box_review.ms(s["t"]) == box_review.ms(t)
                               for s in screen_index.read_stills(info["folder"], code))
            if not ok:
                return PlainTextResponse("not found", status_code=404)
            out = box_review.path(info["folder"], code).parent / "img" / f"{code}_{box_review.ms(t)}.jpg"
            # D125q (Nick: thumbnails took 3-7 s each): the frame Run OWL made from this still is the same picture
            # at full size, already on disk; use it instead of decoding the 4K video again
            frame = extract.find_file(info["folder"], extract.frame_name(video["path"], code, float(t)))
            if w == 320:   # the thumbnail grid (flow mock v5): a small copy, cached beside the full one
                small = out.with_name(out.stem + "_320.jpg")
                if not small.is_file():
                    from PIL import Image
                    src = frame or (out if out.is_file() else None)
                    try:
                        if src:
                            with Image.open(src) as im:
                                im.draft("RGB", (320, 320))   # JPEG decodes at 1/8 size: ~0.02 s for 4K
                                im = im.convert("RGB")
                        else:
                            im = extract.grab_small(video["path"], float(t))
                    except (OSError, RuntimeError) as e:
                        return PlainTextResponse(str(e), status_code=500)
                    im.thumbnail((320, 320))
                    small.parent.mkdir(parents=True, exist_ok=True)
                    tmp = small.with_name(small.stem + ".tmp.jpg")
                    im.save(tmp, quality=80)
                    os.replace(tmp, small)
                return FileResponse(small, media_type="image/jpeg")
            if frame and not out.is_file():
                return FileResponse(frame, media_type="image/jpeg")
            if not out.is_file():
                try:
                    im = extract.grab(video["path"], float(t))
                except RuntimeError as e:
                    return PlainTextResponse(str(e), status_code=500)
                out.parent.mkdir(parents=True, exist_ok=True)
                tmp = out.with_name(out.stem + ".tmp.jpg")
                im.save(tmp, quality=90)
                os.replace(tmp, out)
            return FileResponse(out, media_type="image/jpeg")
        return with_project(request, name, work)

    @app.post("/p/{name}/owl/boxes/still")
    async def owl_boxes_save(request: Request, name: str, code: str, t: float):
        """Accept a still: body {"boxes": [[prompt, score, [x0, y0, x1, y1]], ...]} (fractions); {"uncheck": true}
        puts it back to OWL's boxes."""
        body = await request.json()
        if not isinstance(body, dict):   # QE nit on PR 236: a non-object body is a 400, not a 500
            return JSONResponse({"error": "expected a JSON object"}, 400)

        def work(cfg, info, conn):
            try:
                # D125i (lead 8 on QE 14's PR 244 FAIL): the frame Run OWL made from this still follows the drop:
                # rejected (moved to rejected/, never erased) so SAM never sees it; Undo keeps it again
                video = next((v for v in ingest.added(conn) if v["path_code"] == code), None)
                made = extract.frame_name(video["path"], code, t) if video else ""
                row = conn.execute("SELECT status FROM frames WHERE file = ?", (made,)).fetchone() if made else None
                if body.get("drop"):   # QE nit: the frame first, so a failed reject leaves the still un-dropped
                    if row:
                        review.act(conn, info["folder"], made, "D")
                    box_review.drop(info["folder"], code, t)
                    return JSONResponse({"checked": True, "dropped": True, "frame": made if row else None})
                if body.get("uncheck"):
                    was_dropped = any(box_review.is_dropped(s, box_review.read(info["folder"], code))
                                      for s in screen_index.read_stills(info["folder"], code)
                                      if box_review.ms(s["t"]) == box_review.ms(t))
                    box_review.uncheck(info["folder"], code, t)
                    if row and was_dropped and row[0] == "rejected":
                        review.act(conn, info["folder"], made, "K")
                    return JSONResponse({"checked": False})
                return JSONResponse({"checked": True, "boxes": box_review.save(info["folder"], code, t, body.get("boxes"))})
            except (ValueError, TypeError, review.ReviewError) as e:   # jsonfile.Unreadable is a ValueError
                return JSONResponse({"error": str(e)}, 400)
        return with_project(request, name, work)

    @app.post("/p/{name}/owl/include")
    async def owl_include(request: Request, name: str):
        """The include boxes: every video not ticked is left out (kept in the list, greyed)."""
        form = await request.form()
        on = set(form.getlist("on"))

        def work(cfg, info, conn):
            codes = {v["path_code"] for v in ingest.added(conn)}
            try:
                screen_videos.set_excluded(info["folder"], codes - on)
            except screen_files.Unreadable as e:
                return RedirectResponse(f"/p/{name}/owl?" + urlencode({"error": str(e)}), status_code=303)
            return RedirectResponse(f"/p/{name}/owl?" + urlencode({"sort": form.get("sort", "site")}), status_code=303)
        return with_project(request, name, work)

    @app.post("/p/{name}/owl/run")
    def owl_run(request: Request, name: str):
        """Run OWL (with boxes) on the included videos, for the project's object classes (Classes page)."""
        def back(error: str = ""):
            return RedirectResponse(f"/p/{name}/owl" + ("?" + urlencode({"error": error}) if error else ""),
                                    status_code=303)

        def work(cfg, info, conn):
            jc = jobctl(cfg)
            old = job_view(jc.latest("screen", str(info["folder"])))
            if old.get("active") or old.get("state") == "scheduled":
                return back("OWL is already queued, scheduled or running.")
            try:
                off = screen_videos.excluded(info["folder"])
            except screen_files.Unreadable as e:
                return back(str(e))
            vids = [v for v in ingest.added(conn) if v["path_code"] not in off]
            # Nick, 2026-12-08: Run OWL adds a new batch of frames in a project that has frames already (no longer
            # refused, D125a): the worker adds only frames the project does not have and leaves every other as it is
            st = {**project.DEFAULT_SETTINGS, **info["settings"]}
            try:
                p = screen_job.params(info["folder"], vids, owl_prompts(info),
                                      duplicate_distance=st["duplicate_distance"])
            except ValueError as e:
                return back(str(e))
            if old.get("state") in ("paused", "interrupted"):
                try:
                    jc.cancel(old["id"])
                except JobError:
                    pass
            jc.submit("screen", {**p, "make_frames": True}, project=str(info["folder"]))   # D125g: frames too
            return back()
        return with_project(request, name, work)

    @app.post("/p/{name}/owl/frames")
    def owl_frames(request: Request, name: str):
        """D125: the stills with boxes become the project's frames, through the Extract job (full size from the
        original video, the saved blur / duplicate filters, resume). Its plan replaces a clip-based one."""
        def back(error: str = ""):
            return RedirectResponse(f"/p/{name}/owl" + ("?" + urlencode({"error": error}) if error else ""),
                                    status_code=303)

        def work(cfg, info, conn):
            # D125a (Lead call on QE 14's PR 231 FAIL): Extract's plan would replace this project's frames (moved to
            # dropped/unplanned/ with their reviews). Only on a project with no frames, labels or Extract job.
            n_frames = conn.execute("SELECT COUNT(*) FROM frames").fetchone()[0]
            raw = sam_results.raw_dir(info["folder"])
            labels = (raw.is_dir() and bool(sidecars.real(raw.glob("*.json")))) or any(
                conn.execute(f"SELECT 1 FROM {t} LIMIT 1").fetchone() for t in ("mask_review", "frame_review")
                if conn.execute("SELECT 1 FROM sqlite_master WHERE name = ?", (t,)).fetchone())
            if n_frames or extract_job(cfg, info) or labels:
                return back("This project already has frames, labels or an Extract job, and Make frames would "
                            "replace them. Make frames in a new project (add the same videos there).")
            try:
                off = screen_videos.excluded(info["folder"])
            except screen_files.Unreadable as e:
                return back(str(e))
            vids = [v for v in ingest.added(conn) if v["path_code"] not in off]
            samples = screen_videos.frame_samples(info["folder"], vids, owl_prompts(info))
            if not samples:
                return back("No still has a box for these classes yet: run OWL first.")
            jobctl(cfg).submit("extract", {**extract.job_params(info["folder"], samples), "owl": True},
                               project=str(info["folder"]))
            return back()
        return with_project(request, name, work)

    def suggest_answer(info, videos, rows, code: str, extra: dict | None = None) -> JSONResponse:
        """Per class its totals and video `code`'s suggestions still open (bite 3: a decided
        one is no longer offered; an accepted one is a clip now)."""
        s = screen_suggest.suggest(info["folder"], videos, rows)
        try:
            dec = screen_accept.load_decisions(info["folder"])
        except screen_files.Unreadable as e:     # QE PR 165: shown, never replaced
            return JSONResponse({"error": str(e)}, 409)
        stills = {v["path_code"]: screen_index.read_stills(info["folder"], v["path_code"]) for v in videos}
        out = []
        for c in s["classes"]:
            left = {k: [x for x in cl if not screen_accept.decided(dec.get(k, []), c["name"],
                                                                  x["start_s"], x["end_s"])]
                    for k, cl in c["clips"].items()}
            out.append({**{k: c[k] for k in ("name", "prompts", "threshold", "n", "seconds", "missing")},
                        "open": sum(len(v) for v in left.values()), "here": left.get(code, []),
                        "offer": screen_suggest.offer(stills, dec, c)})
        return JSONResponse({"classes": out, **(extra or {})})

    @app.post("/p/{name}/clips/suggest/decide")
    async def clips_suggest_decide(request: Request, name: str):
        """Bite 3: accept (A) or reject (X) one suggestion, maybe trimmed with I / O first. JSON
        {video: <path code>, class, start_s, end_s, score, decision: accept | reject}."""
        try:
            b = await request.json()
            code, cls, dec = str(b["video"]), str(b["class"]), str(b["decision"])
            a, e, score = float(b["start_s"]), float(b["end_s"]), float(b.get("score") or 0)
            of = ((float(b["of_start_s"]), float(b["of_end_s"])) if "of_start_s" in b else None)
        except (ValueError, KeyError, TypeError):
            return JSONResponse({"error": "Bad request: expected {video, class, start_s, end_s, "
                                          "score, decision}."}, 400)

        def work(cfg, info, conn):
            videos = ingest.added(conn)
            video = next((r for r in videos if r["path_code"] == code), None)
            if video is None:
                return JSONResponse({"error": "That video is not in this project."}, 404)
            try:
                added = screen_accept.decide(info["folder"], video, cls, a, e, score, dec, of)
            except screen_files.Unreadable as err:
                return JSONResponse({"error": str(err)}, 409)
            except (clips.ClipError, ValueError) as err:
                return JSONResponse({"error": str(err)}, 400)
            clips_stage_line(conn, clips.summary(videos, clips.load_clips(info["folder"]),
                                                 info["settings"]["seconds_between_samples"]))
            return suggest_answer(info, videos, screen_suggest.load_classes(info["folder"]), code,
                                  {"added": added})
        return with_project(request, name, work)

    @app.post("/p/{name}/clips/suggest/accept-all")
    async def clips_suggest_accept_all(request: Request, name: str, v: str = ""):
        """Bite 3: accept every open suggestion of one class, in every video. JSON {class}."""
        try:
            cls = str((await request.json())["class"])
        except (ValueError, KeyError, TypeError):
            return JSONResponse({"error": "Bad request: expected {class}."}, 400)

        def work(cfg, info, conn):
            videos = ingest.added(conn)
            try:
                rows = screen_suggest.load_classes(info["folder"])
                screen_accept.load_decisions(info["folder"])
            except (classes.ClassesError, screen_files.Unreadable) as e:
                return JSONResponse({"error": str(e)}, 409)
            row = next((r for r in rows if r["name"] == cls), None)
            if row is None:
                return JSONResponse({"error": f"No class {cls!r} in the list."}, 404)
            found = screen_suggest.suggest(info["folder"], videos, [row])["classes"][0]["clips"]
            n = 0
            for video in videos:
                for x in found.get(video["path_code"], []):
                    dec = screen_accept.load_decisions(info["folder"]).get(video["path_code"], [])
                    if screen_accept.decided(dec, cls, x["start_s"], x["end_s"]):
                        continue
                    n += len(screen_accept.decide(info["folder"], video, cls, x["start_s"],
                                                  x["end_s"], x["score"], "accept"))
            clips_stage_line(conn, clips.summary(videos, clips.load_clips(info["folder"]),
                                                 info["settings"]["seconds_between_samples"]))
            return suggest_answer(info, videos, rows, v, {"accepted_clips": n})
        return with_project(request, name, work)

    @app.get("/p/{name}/clips/suggest")
    def clips_suggest(request: Request, name: str, v: str = ""):
        """Sprint SC bite 2 (D102): per class its suggested clips in video v and its totals."""
        def work(cfg, info, conn):
            try:
                rows = screen_suggest.load_classes(info["folder"])
            except (classes.ClassesError, screen_files.Unreadable) as e:   # QE PR 164
                return JSONResponse({"error": str(e)}, 409)
            return suggest_answer(info, ingest.added(conn), rows, v)
        return with_project(request, name, work)

    @app.post("/p/{name}/clips/suggest/set-aside")
    def clips_suggest_set_aside(request: Request, name: str, v: str = Form("")):
        """QE PR 164: move an unreadable screen file to <name>.bad-<stamp> (kept); defaults apply."""
        def work(cfg, info, conn):
            moved = []
            for path, check in ((screen_suggest.classes_path(info["folder"]), screen_suggest._check_file),
                                (screen_accept.decisions_path(info["folder"]), screen_accept._check)):
                try:
                    screen_files.read(path, check)
                except screen_files.Unreadable:   # only an unreadable file is moved
                    moved.append(screen_files.set_aside(path).name)
            note = f"Set aside as {', '.join(moved)}." if moved else ""
            return RedirectResponse(f"/p/{name}/clips?" + urlencode({"v": v, "screen_error": note}),
                                    status_code=303)
        return with_project(request, name, work)

    @app.post("/p/{name}/clips/suggest/classes")
    async def clips_suggest_classes(request: Request, name: str, v: str = ""):
        """Save the screen's classes (names, prompts, thresholds) and answer the new totals.
        JSON {classes: [{name, prompts, threshold}]}; 400 with a message if a row is wrong."""
        try:
            rows = list((await request.json())["classes"])
        except (ValueError, KeyError, TypeError):
            return JSONResponse({"error": "Bad request: expected {classes: [...]}."}, 400)

        def work(cfg, info, conn):
            try:
                saved = screen_suggest.save_classes(info["folder"], rows)
            except screen_suggest.SuggestError as e:
                return JSONResponse({"error": str(e)}, 400)
            except screen_files.Unreadable as e:     # QE PR 164: never saved over
                return JSONResponse({"error": str(e)}, 409)
            return suggest_answer(info, ingest.added(conn), saved, v)
        return with_project(request, name, work)

    @app.post("/p/{name}/clips/rescreen")
    def clips_rescreen(request: Request, name: str, v: str = Form("")):
        """Bite 4 (D101): score the classes' prompts on every saved still from the index."""
        def back(error: str = ""):
            q = {"v": v, **({"screen_error": error} if error else {})}
            return RedirectResponse(f"/p/{name}/clips?" + urlencode(q), status_code=303)

        def work(cfg, info, conn):
            jc = jobctl(cfg)
            for kind in ("screen", "rescreen"):
                old = job_view(jc.latest(kind, str(info["folder"])))
                if old.get("active") or old.get("state") == "scheduled":
                    return back("A screen or re-screen is already queued or running.")
            try:
                p = screen_job.rescreen_params(info["folder"], ingest.added(conn), screen_suggest.prompts_of(
                    screen_suggest.load_classes(info["folder"])))
            except ValueError as e:
                return back(str(e))
            jc.submit("rescreen", p, project=str(info["folder"]))
            return back()
        return with_project(request, name, work)

    @app.get("/p/{name}/clips/screen/status")
    def clips_screen_status(request: Request, name: str):
        def work(cfg, info, conn):
            view = screen_view(cfg, info, ingest.added(conn))
            return JSONResponse({"job": view["screen_job"], "summary": view["screen"]})
        return with_project(request, name, work)

    @app.post("/p/{name}/clips/prepare")
    def clips_prepare(request: Request, name: str, v: str = Form("")):
        """Queue a playback copy for every video that has none yet, in order. A POST, so only
        the app's own page can start this CPU work (D14)."""
        def work(cfg, info, conn):
            found = playback_jobs(cfg, info)
            for row in ingest.added(conn):
                code = row["path_code"]
                if not clips.ready(info["folder"], code) and \
                        not found.get(code, {}).get("active"):
                    jobctl(cfg).submit("playback", clips.playback_params(info["folder"], row),
                                       project=str(info["folder"]))
            return RedirectResponse(f"/p/{name}/clips?" + urlencode({"v": v}), status_code=303)
        return with_project(request, name, work)

    def clips_stage_line(conn, total: dict) -> None:
        if total["clips"]:
            db.set_stage(conn, "clips", "done", f"{total['clips']} clip"
                         f"{'s' * (total['clips'] != 1)}, "
                         f"{int(total['marked_s'] // 60)}:{int(total['marked_s'] % 60):02d} marked")
        else:
            db.set_stage(conn, "clips", "not started")

    @app.post("/p/{name}/clips/save")
    async def clips_save(request: Request, name: str):
        """Replace one video's clips: JSON {video: <path code>, clips: [{start_s, end_s, note}]}.
        Answers the checked clips and new counts, or 400 with a message to show."""
        try:
            body = await request.json()
            code, new = str(body["video"]), list(body["clips"])
        except (ValueError, KeyError, TypeError):
            return JSONResponse({"error": "Bad request: expected {video, clips}."}, 400)

        def work(cfg, info, conn):
            videos = ingest.added(conn)
            video = next((r for r in videos if r["path_code"] == code), None)
            if video is None:
                return JSONResponse({"error": "That video is not in this project."}, 404)
            try:
                saved = clips.save_video_clips(info["folder"], video["path"],
                                               video["duration_s"], new)
                total = clips.summary(videos, clips.load_clips(info["folder"]),
                                      info["settings"]["seconds_between_samples"])
            except clips.ClipError as e:
                return JSONResponse({"error": str(e)}, 400)
            clips_stage_line(conn, total)
            return JSONResponse({"clips": saved, "summary": total})
        return with_project(request, name, work)

    # --- Extract frames (bite 3a) ---

    def extract_plan(info, conn, every: float, cap: int):
        videos = ingest.added(conn)
        try:
            all_clips = clips.load_clips(info["folder"])
        except clips.ClipError:
            all_clips = []
        return extract.sample_plan(videos, all_clips, every, cap)

    def check_settings(every: float, cap: int) -> str:
        if not (math.isfinite(every) and 0.1 <= every <= 600):
            return "Seconds between frames must be between 0.1 and 600."
        if not 1 <= cap <= 100_000:
            return "The frame cap must be between 1 and 100000."
        return ""

    def filter_settings(info) -> tuple[float, int]:
        st = {**project.DEFAULT_SETTINGS, **info["settings"]}  # older projects lack blur_percent
        return st["blur_percent"], st["duplicate_distance"]

    def check_filters(blur: str, dup: str) -> tuple[str, float, int]:
        """(problem, blur, dup): the slider values as numbers, or a message (400, not 422)."""
        try:
            b, d = float(blur), float(dup)
        except ValueError:
            return "The filter values must be numbers.", 0.0, 0
        if not (math.isfinite(b) and 0 <= b <= 50):
            return "The blur filter must be between 0 and 50 %.", 0.0, 0
        if not (d.is_integer() and 0 <= d <= 64):
            return "The duplicate filter must be a whole number from 0 to 64.", 0.0, 0
        return "", b, int(d)

    def planned_names(samples) -> set[str]:
        return {extract.frame_name(s["video"]["path"], s["video"]["path_code"], s["t"])
                for s in samples}

    def current_plan(info, conn) -> set[str]:
        """File names of the plan for the saved settings (D20: counts add up to it)."""
        st = info["settings"]
        samples, _ = extract_plan(info, conn, st["seconds_between_samples"], st["frame_cap"])
        return planned_names(samples)

    def extract_job(cfg, info) -> dict:
        return job_view(jobctl(cfg).latest("extract", str(info["folder"])))

    def extract_busy(cfg, info) -> bool:
        return bool(extract_job(cfg, info).get("active"))

    @app.get("/p/{name}/extract", response_class=HTMLResponse)
    def extract_page(request: Request, name: str, error: str = "", note: str = ""):
        def work(cfg, info, conn):
            st = info["settings"]
            blur, dup = filter_settings(info)
            samples, live = extract_plan(info, conn, st["seconds_between_samples"], st["frame_cap"])
            # every kept frame, for the viewer's arrows; the grid shows the first 12
            # kept frames, also by hand (D20); still images are not extracted (bite 5)
            frames = [f for f in review.frames(conn) if f["t"] is not None]
            return templates.TemplateResponse(request, "extract.html", {
                "cfg": cfg, "info": info, "every": st["seconds_between_samples"],
                "cap": st["frame_cap"], "live": live, "planned": len(samples),
                "videos": len(ingest.added(conn)), "counts": extract.counts(conn, planned_names(samples)),
                "job": extract_job(cfg, info), "frames": frames, "battery": awake.on_battery(),
                "waiting": waiting_jobs(cfg, info["name"]),
                "blur": blur, "dup": dup, "error": error, "note": note,
                "stage": next(s for s in db.stage_statuses(conn) if s["stage"] == "extract")})
        return with_project(request, name, work)

    @app.get("/p/{name}/extract/filter")
    def extract_filter_preview(request: Request, name: str, blur: str = "10", dup: str = "4"):
        """What Apply would do with these slider values: counts and examples (reads only)."""
        def work(cfg, info, conn):
            problem, b, d = check_filters(blur, dup)
            if problem:
                return JSONResponse({"error": problem}, 400)
            return JSONResponse(extract.preview(conn, b, d, planned=current_plan(info, conn)))
        return with_project(request, name, work)

    @app.post("/p/{name}/extract/filter")
    def extract_filter_apply(request: Request, name: str, blur: str = Form("10"),
                             dup: str = Form("4")):
        """Apply the filters: move files between frames/ and dropped/, save the values."""
        def work(cfg, info, conn):
            problem, b, d = check_filters(blur, dup)
            if not problem and extract_busy(cfg, info):
                problem = "Extraction is running; apply the filters when it has finished."
            if not problem:
                project.update_settings(info["folder"], blur_percent=b, duplicate_distance=d)
                extract.apply_filters(conn, info["folder"], b, d)
            return RedirectResponse(f"/p/{name}/extract" + (
                "?" + urlencode({"error": problem}) if problem else ""), status_code=303)
        return with_project(request, name, work)

    @app.get("/p/{name}/extract/plan")
    def extract_plan_json(request: Request, name: str, every: float = 2.0, cap: int = 300):
        """The live count for the page while settings are typed (reads only)."""
        def work(cfg, info, conn):
            problem = check_settings(every, cap)
            if problem:
                return JSONResponse({"error": problem}, 400)
            samples, live = extract_plan(info, conn, every, cap)
            return JSONResponse({"live": live, "planned": len(samples)})
        return with_project(request, name, work)

    @app.post("/p/{name}/extract/start")
    def extract_start(request: Request, name: str, every: float = Form(2.0),
                      cap: int = Form(300), start: str = Form(""), stop: str = Form(""),
                      keep_awake: str = Form("")):
        def work(cfg, info, conn):
            problem = check_settings(every, cap)
            start_at, stop_by, when = read_schedule(start, stop)
            problem = problem or when
            if not problem and extract_job(cfg, info).get("state") == "scheduled":
                problem = "An extraction is scheduled; use its Start now or Cancel first."
            if problem:
                return RedirectResponse(f"/p/{name}/extract?" + urlencode({"error": problem}),
                                        status_code=303)
            project.update_settings(info["folder"], seconds_between_samples=every, frame_cap=cap)
            if extract_busy(cfg, info):
                return RedirectResponse(f"/p/{name}/extract?" + urlencode(
                    {"error": "Extraction is already queued or running."}), status_code=303)
            samples, _ = extract_plan(info, conn, every, cap)
            jc = jobctl(cfg)
            old = extract_job(cfg, info)
            if old.get("state") in ("paused", "interrupted"):   # the new plan replaces it
                try:
                    jc.cancel(old["id"])
                except JobError:
                    pass
            jc.submit("extract", extract.job_params(info["folder"], samples),
                      project=str(info["folder"]), start_at=start_at, stop_by=stop_by,
                      keep_awake=bool(keep_awake))
            return RedirectResponse(f"/p/{name}/extract", status_code=303)
        return with_project(request, name, work)

    @app.get("/p/{name}/extract/status")
    def extract_status(request: Request, name: str):
        return with_project(request, name, lambda cfg, info, conn: JSONResponse({
            "job": extract_job(cfg, info),
            "counts": extract.counts(conn, current_plan(info, conn))}))

    # --- Review frames (bite 4, DESIGN D20) ---

    @app.get("/p/{name}/review", response_class=HTMLResponse)
    def review_page(request: Request, name: str, dropped: int = 0):
        def work(cfg, info, conn):
            st = info["settings"]
            samples, _ = extract_plan(info, conn, st["seconds_between_samples"], st["frame_cap"])
            return templates.TemplateResponse(request, "review.html", {
                "cfg": cfg, "info": info, "dropped": bool(dropped),
                "frames": review.frames(conn, bool(dropped)),
                "counts": extract.counts(conn, planned_names(samples)),
                "stage": next(s for s in db.stage_statuses(conn) if s["stage"] == "review"),
                "busy": extract_busy(cfg, info)})
        return with_project(request, name, work)

    @app.post("/p/{name}/review/act")
    async def review_act(request: Request, name: str):
        """JSON {file, key: "D" | "K" | "Z"}: reject, keep, or undo the last action
        (Z with a file: that frame's last action only; Z with no file: the last of any frame). Answers {file, status, label, changed} or {error}."""
        try:
            body = await request.json()
            file, key = str(body.get("file", "")), str(body["key"])
        except (ValueError, KeyError, TypeError, AttributeError):
            return JSONResponse({"error": "Bad request: expected {file, key}."}, 400)

        def work(cfg, info, conn):
            if extract_busy(cfg, info):
                return JSONResponse({"error": "Extraction is running; review when it has "
                                              "finished."}, 409)
            try:
                if key == "Z":
                    done = review.undo(conn, info["folder"], file) or {"error": "Nothing to undo."}
                else:
                    done = review.act(conn, info["folder"], file, key)
            except review.ReviewError as e:
                return JSONResponse({"error": str(e), "summary": review.summary(conn)}, 400)
            return JSONResponse({**done, "summary": review.summary(conn)})
        return with_project(request, name, work)

    @app.post("/p/{name}/review/finish")
    def review_finish(request: Request, name: str, state: str = Form("")):
        """The Done and Skip buttons (review page and dashboard)."""
        def work(cfg, info, conn):
            try:
                review.finish(conn, state)
            except review.ReviewError as e:
                return PlainTextResponse(str(e), status_code=400)
            return RedirectResponse(f"/p/{name}", status_code=303)
        return with_project(request, name, work)

    # --- SAM labeling (S3): classes.yaml (bite 1, D25) ---

    def class_form(info, cls) -> dict | None:
        """The class form's data (S3 bite 6), for the Labeling and Classes pages."""
        data = cls["data"]
        if not data:
            return None
        ids = [c["id"] for c in data["classes"]] + list(cls["used"]) + [0]
        return {"settings": data["settings"], "classes": data["classes"],
                "used": {str(k): v for k, v in cls["used"].items()},
                "next_id": max(ids) + 1, "kinds": list(classes.KINDS),
                "models": list(classes.MODELS), "untagged": classes.UNTAGGED_COLOUR,
                "palette": classes.PALETTE, "brand": classes.BRAND, "save": f"/p/{info['name']}/labeling/classes/form"}

    def classes_page_for(request, cfg, info, text=None, errors=None, note="", error="", status=200, part="classes"):
        """Nick 2026-12-01 (OWL_FLOW_SPEC step 1): classes on their own page, before videos, with saved sets.
        Nick 2026-12-08: "SAM settings should move to advanced": part "classes" shows the classes, part "sam" (Advanced
        › SAM settings) the SAM settings; one form and one Save keep both in classes.yaml."""
        cls = classes.read(info["folder"])
        if text is not None:
            cls = {**cls, "text": text, "errors": errors or []}
        data = cls["data"]
        units = classes.run_units(data["classes"]) if data else []
        ids = [c["id"] for c in (data["classes"] if data else [])] + list(cls["used"]) + [0]
        form = class_form(info, cls)
        chosen = class_sets.current(info["folder"])
        if form and chosen:   # D125k: Save also saves the classes under the set shown in the list
            form = {**form, "save": form["save"] + "?" + urlencode({"set": chosen})}
        if form:
            form = {**form, "part": part}
        return templates.TemplateResponse(request, "classes.html", {
            "cfg": cfg, "info": info, "cls": cls, "form": form, "units": units, "chosen": chosen, "part": part,
            "next_id": max(ids) + 1, "untagged": classes.UNTAGGED_COLOUR, "refused": text is not None,
            "note": note, "error": error, "sets": class_sets.list_sets(cfg.data_dir)}, status_code=status)

    @app.get("/p/{name}/classes", response_class=HTMLResponse)
    def classes_page(request: Request, name: str, note: str = "", error: str = ""):
        return with_project(request, name, lambda cfg, info, conn: classes_page_for(
            request, cfg, info, note=note, error=error))

    @app.get("/p/{name}/sam-settings", response_class=HTMLResponse)
    def sam_settings_page(request: Request, name: str, note: str = "", error: str = ""):
        return with_project(request, name, lambda cfg, info, conn: classes_page_for(
            request, cfg, info, note=note, error=error, part="sam"))

    @app.post("/p/{name}/classes/sets/save")
    def classes_set_save(request: Request, name: str, set_name: str = Form(""), data: str = Form("")):
        """Save as set: the classes as shown on the page (`data`, the class form's edits, saved or not; D125e),
        else the project's classes.yaml."""
        def work(cfg, info, conn):
            try:
                class_sets.save_set(cfg.data_dir, info["folder"], set_name.strip(), data or None)
                class_sets.remember(info["folder"], set_name.strip())   # D125k: the list shows it from now on
            except class_sets.SetError as e:
                return RedirectResponse(f"/p/{name}/classes?" + urlencode({"error": str(e)}), status_code=303)
            return RedirectResponse(f"/p/{name}/classes?" + urlencode(
                {"note": f"Saved as set {set_name.strip()!r}."}), status_code=303)
        return with_project(request, name, work)

    @app.post("/p/{name}/classes/sets/reset")
    def classes_set_reset(request: Request, name: str, set_name: str = Form("")):
        """QE 14's nit on 252: an edited built-in set back to the built-in one; the edited copy is kept aside."""
        def work(cfg, info, conn):
            try:
                kept = class_sets.reset_built_in(cfg.data_dir, set_name)
            except class_sets.SetError as e:
                return RedirectResponse(f"/p/{name}/classes?" + urlencode({"error": str(e)}), status_code=303)
            return RedirectResponse(f"/p/{name}/classes?" + urlencode(
                {"note": f"Set {set_name!r} reset to built-in. Your edits: class_sets/replaced/{kept.name}"}),
                status_code=303)
        return with_project(request, name, work)

    @app.post("/p/{name}/classes/sets/load")
    def classes_set_load(request: Request, name: str, set_name: str = Form("")):
        def work(cfg, info, conn):
            try:
                class_sets.load_set(cfg.data_dir, info["folder"], set_name)
            except class_sets.SetError as e:
                return RedirectResponse(f"/p/{name}/classes?" + urlencode({"error": str(e)}), status_code=303)
            except classes.ClassesError as e:   # ids that clash with this project's SAM results
                return classes_page_for(request, cfg, info, status=400, error=f"Set {set_name!r} not loaded, nothing "
                                        "changed: " + "; ".join(m for _, m in e.errors))
            return RedirectResponse(f"/p/{name}/classes?" + urlencode(
                {"note": f"Loaded set {set_name!r}."}), status_code=303)
        return with_project(request, name, work)

    def labeling_page_for(request, cfg, info, conn, text=None, errors=None, note="",
                          status=200, n_labeled: int = 48):
        cls = classes.read(info["folder"])
        if text is not None:  # a refused save: show what was typed, with its problems
            cls = {**cls, "text": text, "errors": errors or []}
        data = cls["data"]
        rows = [{**c, "colour": classes.colour(c["id"], [c])} for c in data["classes"]] if data else []
        ids = [c["id"] for c in rows] + list(cls["used"]) + [0]
        units = classes.run_units(data["classes"]) if data else []
        prev = label.read_preview(info["folder"])
        shown = []
        if prev and data:
            for f in prev["files"]:
                ev = next((e for e in prev["frames"] if e["file"] == f), {})
                try:  # an unreadable sam_raw file: say so for that frame, keep the page (QE PR 22)
                    c, problem = label.frame_counts(info["folder"], f, units, data["settings"]), ""
                except ValueError as e:
                    c, problem = {}, str(e)
                shown.append({"file": f, "counts": c, "seconds": ev.get("seconds"),
                              "problem": problem})
        colours = {u["key"]: label.unit_colour(u) for u in units}
        legend_units = [{"key": u["key"], "colour": colours[u["key"]], "kind": u["kind"],
                         "untagged": bool(u["group"])} for u in units]
        legend_frames = [{"file": f["file"], "caption": f["file"] + (
                              f" · {f['seconds']} s" if f["seconds"] else ""),
                          "counts": {k: c["masks"] for k, c in f["counts"].items()}}
                         for f in shown if not f["problem"]]
        files = label.frames_to_label(conn, info["folder"])
        estimate = label.read_estimate(info["folder"])
        try:
            plan = (label.run_plan(info["folder"], files, sam_results.active_units(info["folder"], units), data["settings"], prev,
                                   estimate)
                    if data else None)
        except ValueError:
            plan = None
        return templates.TemplateResponse(request, "labeling.html", {
            "cfg": cfg, "info": info, "cls": cls, "rows": rows, "note": note, "plan": plan,
            "units": units, "preview": prev, "shown": shown,
            "colours": colours, "legend_units": legend_units, "legend_frames": legend_frames,
            "form": class_form(info, cls),
            "job": sam_job(cfg, info), "estimate": estimate, "battery": awake.on_battery(),
            "waiting": waiting_jobs(cfg, info["name"]),
            "finish": (finish_time(plan["estimate_s"], sam_job(cfg, info).get("start_at")
                                   if sam_job(cfg, info).get("state") == "scheduled" else None)
                       if plan and plan.get("estimate_s") else None),
            "n_label": len(files),
            "labeled": labeled_view(info, conn, n_labeled),
            # handoff item: Review's line says how many masks are left to check (to_check_total)
            "to_check": review_labels.to_check_total(info["folder"], conn, label.frames_to_label(conn, info["folder"]),
                                                     data["classes"]) if data else 0,
            "next_id": max(ids) + 1, "untagged": classes.UNTAGGED_COLOUR,
            "kept": review.summary(conn), "refused": text is not None,
            "sources": sam_results.sources(info["folder"])}, status_code=status)

    @app.get("/p/{name}/labeling", response_class=HTMLResponse)
    def labeling_page(request: Request, name: str, note: str = "", n: int = 48):
        """Reads classes.yaml every time, so Reload shows edits made in a text editor."""
        return with_project(request, name, lambda cfg, info, conn: labeling_page_for(
            request, cfg, info, conn, note=note, n_labeled=max(1, min(n, 5000))))

    @app.post("/p/{name}/labeling/classes")
    def labeling_save(request: Request, name: str, text: str = Form("")):
        """Check the edited classes.yaml and save it; on a problem nothing is written and the
        page shows the typed text with each problem's line."""
        def work(cfg, info, conn):
            try:
                classes.save(info["folder"], text)
            except classes.ClassesError as e:   # D125p: the class editor lives on the Classes page only
                return classes_page_for(request, cfg, info, text=text, errors=e.errors, status=400)
            return RedirectResponse(f"/p/{name}/classes?" + urlencode(
                {"note": "Saved classes.yaml."}), status_code=303)
        return with_project(request, name, work)

    @app.post("/p/{name}/labeling/classes/form")
    async def labeling_form(request: Request, name: str, check: str = "", set: str = ""):
        """The class form (bite 6, SPEC Q17): JSON {settings, classes}. ?check=1 only checks
        (the form asks after every change); else it saves classes.yaml when every check
        passes. Answers {"errors": [{row, setting, msg}]}, 400 when there are any. ?set=<name> (the Classes
        page, D125k): a save also saves the classes as that set, so an edited set loads as edited."""
        try:
            body = await request.json()
        except ValueError:
            body = None

        def work(cfg, info, conn):
            if check:
                errors = classes.form_check(info["folder"], body)[1]
            else:
                errors = classes.form_save(info["folder"], body)
                if not errors and set:
                    try:
                        class_sets.save_set(cfg.data_dir, info["folder"], set, json.dumps(body))
                    except class_sets.SetError as e:   # classes.yaml is saved; say the set was not
                        return JSONResponse({"errors": [], "note": f"Saved classes.yaml; set {set!r} not saved: {e}"})
                    return JSONResponse({"errors": [], "note": f"Saved classes.yaml and set {set!r}."})
            return JSONResponse({"errors": errors}, 400 if errors else 200)
        return with_project(request, name, work)

    # ---- Label review (S5 bite 3a): frames list, viewer picture, click to select, actions ----

    def review_classes(info) -> list[dict] | None:
        cls = classes.read(info["folder"])
        return cls["data"]["classes"] if cls["data"] else None

    def review_frame_ok(conn, file: str) -> bool:
        row = conn.execute("SELECT status FROM frames WHERE file = ?", (file,)).fetchone()
        return bool(extract.FRAME_NAME.match(file) and row and row[0] in label.LABELED)

    # ---- Export (S5 bite 6): a job that rebuilds export/, then the checks and counts ----

    def export_report(folder: Path) -> dict | None:
        """The last export's summary and checks: export/ (passed) or a newer export.failed/."""
        found = []
        for sub in ("export", "export.failed"):
            p = folder / sub / "summary.json"
            if p.is_file():
                try:
                    rep = json.loads(p.read_text())
                    rep["checks"] = json.loads((folder / sub / "checks.json").read_text())
                except (ValueError, OSError):
                    continue
                found.append({**rep, "folder": str(folder / sub), "failed": sub != "export"})
        return max(found, key=lambda r: r.get("at", "")) if found else None

    def export_context(cfg, info, conn) -> dict:
        """What the Dataset page's Export step shows (Nick, 2026-12-08: Export and Dataset are one page)."""
        from app.export import writers as export_writers
        try:   # Nick, 2026-12-08: the export takes the accepted frames in use (label.in_use), as Label shows them
            ok = label.in_use(info["folder"], conn)
        except screen_files.Unreadable:
            ok = None
        acc = sum(1 for f in export_writers.accepted_frames(conn)
                  if ok is None or f["timestamp_ms"] is None or ok(f["file"], f["source"]))
        return {"accepted": acc, "export_job": job_view(jobctl(cfg).latest("export", str(info["folder"]))),
                "report": export_report(info["folder"])}


    @app.get("/p/{name}/export", response_class=HTMLResponse)
    def export_page(request: Request, name: str, error: str = "", publish_error: str = ""):
        def work(cfg, info, conn):
            acc = conn.execute("SELECT COUNT(*) FROM frame_review WHERE accepted = 1").fetchone()[0]
            return templates.TemplateResponse(request, "export.html", {
                "cfg": cfg, "info": info, "accepted": acc, "error": error,
                "job": job_view(jobctl(cfg).latest("export", str(info["folder"]))),
                "report": export_report(info["folder"]), "publish": publish_view(cfg, info, conn, publish_error)})
        return with_project(request, name, work)

    PUBLISH_ERRORS = {
        "not_connected": "The app is not connected to Nereus: set [cloud] in config.local.toml.",
        "busy": "A publish is already queued or running.",
        "what": "Choose what to publish.",
        "no_import": "None of this project's frames came from Nereus. Import media on Media Ingest first.",
        "no_export": "No dataset export yet. Press Export first.",
        "no_set": "That result set is not one of this project's."}

    def publish_view(cfg, info, conn, error: str) -> dict:
        """Publish to Nereus (SI bite 4b) as the Export page shows it. Local facts only: no dashboard call."""
        folder = info["folder"]
        sam_frames = sum(1 for (f,) in conn.execute("SELECT file FROM frames WHERE status IN ('kept', 'kept_hand')")
                         if sam_results.raw_path(folder, f).is_file()) if cfg.cloud.configured else 0
        report = export_report(folder)
        if error.startswith("delete:"):     # the dashboard's own words, kept for one page load (never from the URL)
            error_text = app.state.nereus_delete_errors.pop(error[len("delete:"):], "")
        else:
            error_text = PUBLISH_ERRORS.get(error, "")
        history, job = nereus_publish_worker.history(folder), publish_job(cfg, folder)
        return {"configured": cfg.cloud.configured, "error": error_text,
                "imported": bool(nereus_publish_worker.import_folders(conn)), "sam_frames": sam_frames,
                "export_frames": report["coco_images"] if report and not report["failed"] else 0,
                "history": history, "job": job}

    @app.post("/p/{name}/export/publish")
    def publish_start(request: Request, name: str, what: str = Form(""), full: str = Form("")):
        """Queue a Publish to Nereus job: the unreviewed auto-labels, or the reviewed dataset export."""
        def work(cfg, info, conn):
            def back(code: str = ""):
                return RedirectResponse(f"/p/{name}/export" + (f"?publish_error={code}" if code else "") + "#publish",
                                        status_code=303)
            jc, folder = jobctl(cfg), info["folder"]
            if not cfg.cloud.configured:
                return back("not_connected")
            if job_view(jc.latest("nereus_publish", str(folder))).get("active"):
                return back("busy")
            if what not in nereus_publish_worker.WHAT:
                return back("what")
            if not nereus_publish_worker.import_folders(conn):
                return back("no_import")
            if what == "reviewed" and not (folder / "export" / "detector_coco.json").is_file():
                return back("no_export")
            jc.submit("nereus_publish", nereus_publish_worker.job_params(folder, cfg.cloud, what, full == "1"),
                      project=str(folder))
            return back()
        return with_project(request, name, work)

    @app.post("/p/{name}/export/publish/delete")
    def publish_delete(request: Request, name: str, key: str = Form("")):
        """Delete one of this project's result sets on the dashboard (call 13). One short call, made at once."""
        def work(cfg, info, conn):
            def back(code: str = ""):
                return RedirectResponse(f"/p/{name}/export" + (f"?publish_error={code}" if code else "") + "#publish",
                                        status_code=303)
            folder = info["folder"] / nereus_publish_worker.DIR / key
            if not cfg.cloud.configured:
                return back("not_connected")
            if not re.fullmatch(r"[0-9a-f]{32}", key) or not (folder / "publish.json").is_file():
                return back("no_set")
            if job_view(jobctl(cfg).latest("nereus_publish", str(info["folder"]))).get("active"):
                return back("busy")
            staff_key, problem = cloud_settings.read_key(cfg.cloud.staff_key_file)
            try:
                if problem:
                    raise CloudError("no_key", problem)
                cloud_publish.withdraw(CloudClient(cfg.cloud.dashboard_url, staff_key, timeout=20), folder)
            except CloudError as e:
                app.state.nereus_delete_errors[key] = f"Not deleted: {e}"
                return back(f"delete:{key}")
            return back()
        return with_project(request, name, work)

    @app.post("/p/{name}/export/start")
    def export_start(request: Request, name: str):
        def work(cfg, info, conn):
            jc = jobctl(cfg)
            if job_view(jc.latest("export", str(info["folder"]))).get("active"):
                return RedirectResponse(f"/p/{name}/datasets?" + urlencode(
                    {"error": "An export is already queued or running."}) + "#create", status_code=303)
            if not conn.execute("SELECT 1 FROM frame_review WHERE accepted = 1").fetchone():
                return RedirectResponse(f"/p/{name}/datasets?" + urlencode(
                    {"error": "No accepted frames yet: accept frames on the Review labels page."}) + "#create",
                    status_code=303)
            jc.submit("export", {"folder": str(info["folder"])}, project=str(info["folder"]))
            return RedirectResponse(f"/p/{name}/datasets#create", status_code=303)
        return with_project(request, name, work)

    @app.get("/p/{name}/labels", response_class=HTMLResponse)
    def labels_page(request: Request, name: str, error: str = "", sort: str = "", show: str = "",
                    has_: list[str] = Query([], alias="has"), fix: str = "", dataset: int = 0, split: str = ""):
        # the review grid's one Class select (review module): "" = all classes
        has = [int(h) for h in has_ if h.strip().lstrip("-").isdigit()]

        def work(cfg, info, conn):
            cl = review_classes(info)
            frames = review_labels.frame_list(info["folder"], conn) if cl else []
            todo = sum(1 for f in frames if not f["accepted"])
            any_frames = bool(frames)   # a filter may list none of them
            # Nick 2026-11-30: only frames holding every ticked class; most / fewest of them first
            listed, filter_error = None, ""
            shown = show if show in review_labels.SHOWS else ""   # D125t: SAM and OWL disagree / agree
            if cl and (has or sort in review_labels.ORDERS or shown):
                try:
                    listed = review_labels.filter_order(info["folder"], conn, cl, has, sort, shown)
                    frames = listed
                except review_state.ReviewError as e:
                    filter_error = str(e)
            # Lead 6 (S8): "most SAM objects first" for one class, with the running count toward the target
            by_sam, sort_error = None, ""
            if cl and sort.startswith("sam-") and listed is None:
                try:
                    by_sam = review_labels.sam_order(info["folder"], conn, cl, int(sort[4:]))
                    frames = by_sam["frames"]
                except (ValueError, review_state.ReviewError) as e:
                    sort_error = str(e) if isinstance(e, review_state.ReviewError) else f"Unknown sort {sort!r}."
            if cl and listed is None and by_sam is None:   # review module: every tile shows its object count
                try:
                    frames = review_labels.filter_order(info["folder"], conn, cl, [], "")
                except review_state.ReviewError:
                    pass
            # Nick, 2026-12-08 6:43 PM ("be careful with the test images, I should review them once more"): only the
            # frames of one dataset's split, e.g. ?dataset=1&split=test; a frame not in the review list is named
            only_set, only_missing = None, []
            if dataset and split in ("train", "valid", "test"):
                try:
                    manifest, _ = dataset_loaders.load(info["folder"], dataset)
                except Exception as e:                       # a version that does not exist or does not load
                    filter_error = f"Dataset {dataset:03d} cannot be read: {e}"
                else:
                    want = [f["file"] for f in manifest["frames"] if f.get("split") == split]
                    try:
                        frames = review_labels.filter_order(info["folder"], conn, cl or [], has, sort if sort in
                                                            review_labels.ORDERS else "", shown, files=want)
                    except review_state.ReviewError as e:
                        filter_error = str(e)
                    here = {f["file"] for f in frames}
                    frames = [f for f in frames if f["file"] in set(want)]
                    only_missing = [w for w in want if w not in here]
                    use = review_labels.label.in_use(info["folder"], conn)
                    vids = dict(conn.execute("SELECT file, video FROM frames").fetchall())
                    only_set = {"dataset": dataset, "split": split, "frames": len(want), "shown": len(frames),
                                "out_of_use": sum(1 for f in frames if use is not None and not use(f["file"], vids.get(f["file"])))}
            if fix:   # Clean up's Fix (Nick, 2026-12-16): only the stills answered Partly covered, the first one opened
                from app.annotate import spotcheck
                fixing = {*phone.to_fix(info["folder"], conn), *spotcheck.to_fix(info["folder"], conn, [f["file"] for f in frames])}
                frames = [f for f in frames if f["file"] in fixing]
            # UI review PR 329: the viewer's caption is the still's human name as Label shows it, never a media id
            names = {s["file"]: s["name"] for s in review_view.label_stills(
                info["folder"], conn, annotate_pages.every_s(info))} if frames else {}
            frames = [{**f, "name": names.get(f["file"], f["file"])} for f in frames]
            return templates.TemplateResponse(request, "review_labels.html", {
                "skipped": sam_results.sources(info["folder"])["skip"],   # QE nit on 245: classes SAM did not mask
                "cfg": cfg, "info": info, "frames": frames, "class_list": cl or [],
                "classes_broken": cl is None, "error": error or sort_error or filter_error,
                "sort": sort if by_sam or listed is not None else "", "by_sam": by_sam,
                "listed": listed is not None, "has": has if listed is not None else [],
                "show": shown if listed is not None else "",
                "only_set": only_set, "only_missing": only_missing,
                # Nick 2026-12-03: Accept all tags each frame's untagged urchins purple (the first type if none is)
                "tag_rest": next((t for t in review_tagging.urchin_types(cl or []) if t["name"].lower().startswith("purple")),
                                 next(iter(review_tagging.urchin_types(cl or [])), None)),
                "missing_types": classes.missing_types(info["folder"], cl) if cl else [],
                "todo": todo, "any_frames": any_frames,
                # D125r: the score slider starts at the run's cut-off, so it hides nothing until moved
                "score_min": float(((classes.read(info["folder"])["data"] or {}).get("settings") or {})
                                   .get("confidence", 0.4)),
                "totals": review_labels.totals(info["folder"], conn, cl) if cl else [],
                "colours": {c["id"]: classes.colour(c["id"], [c]) for c in cl or []},
                "fix": bool(fix)})
        return with_project(request, name, work)

    @app.post("/p/{name}/labels/add-type")
    def labels_add_type(request: Request, name: str, type: str = Form("")):
        """Append a missing urchin type (e.g. black urchin in a project made before D39) to
        classes.yaml (D50); nothing else in the file changes."""
        def work(cfg, info, conn):
            try:
                classes.add_type(info["folder"], type)
            except classes.ClassesError as e:
                return RedirectResponse(f"/p/{name}/labels?" + urlencode({"error": str(e)}),
                                        status_code=303)
            return RedirectResponse(f"/p/{name}/labels", status_code=303)
        return with_project(request, name, work)

    @app.get("/p/{name}/labels/frame/{file}")
    def labels_frame(request: Request, name: str, file: str):
        def work(cfg, info, conn):
            cl = review_classes(info)
            if not cl or not review_frame_ok(conn, file):
                return JSONResponse({"error": "not found"}, 404)
            try:
                return JSONResponse(review_labels.view(info["folder"], conn, file, cl),
                                    headers={"Cache-Control": "no-store"})
            except (review_state.ReviewError, ValueError) as e:
                return JSONResponse({"error": str(e)}, 404)
        return with_project(request, name, work)

    @app.get("/p/{name}/labels/picture/{file}")
    def labels_picture(request: Request, name: str, file: str, mode: str = "all",
                       sel: int | None = None, min: float | None = None, marks: int = 1, hide: str = ""):
        def work(cfg, info, conn):
            cl = review_classes(info)
            data = (review_labels.picture(info["folder"], conn, file, cl,
                                          mode if mode in review_labels.MODES else "all", sel, min_score=min,
                                          marks=bool(marks), hide=[h for h in hide.split(",") if h])
                    if cl and review_frame_ok(conn, file) else None)
            if data is None:
                return PlainTextResponse("not found", status_code=404)
            return Response(data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})
        return with_project(request, name, work)

    @app.get("/p/{name}/labels/closeup/{file}")
    def labels_closeup(request: Request, name: str, file: str, mask: int, zoom: int = 1):
        def work(cfg, info, conn):
            cl = review_classes(info)
            z = zoom if zoom in review_labels.CLOSEUP_ZOOMS else 1
            data = (review_labels.closeup(info["folder"], conn, file, cl, mask, z)
                    if cl and review_frame_ok(conn, file) else None)
            if data is None:
                return PlainTextResponse("not found", status_code=404)
            return Response(data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})
        return with_project(request, name, work)

    @app.post("/p/{name}/labels/add/{file}")
    async def labels_add(request: Request, name: str, file: str):
        """Add missed objects (bite 5b, D46): JSON {items: [{class_id, point: [x, y]} or {class_id, box:
        [x0, y0, x1, y1]}, ...]} in frame pixels (Nick 2026-12-09: boxes queued on one frame, one run), or
        one such item on its own. class_id is an object class. Queues one "sam_add" job (one GPU job at a
        time, D32) and answers {job_id}; 400 with the reason when a request is not valid."""
        try:
            body = await request.json()
        except ValueError:
            body = None

        def work(cfg, info, conn):
            cl = review_classes(info)
            if not cl or not review_frame_ok(conn, file) or not isinstance(body, dict):
                return JSONResponse({"error": "reload the page"}, 400)
            items = body.get("items", [body])
            if not isinstance(items, list) or not items or not all(isinstance(it, dict) for it in items):
                return JSONResponse({"error": "Draw a box first."}, 400)
            if len(items) > label.ADD_MAX:
                return JSONResponse({"error": f"At most {label.ADD_MAX} at a time."}, 400)
            by_id = {c["id"]: c for c in cl}
            v = None
            for it in items:
                cid = it.get("class_id")
                if not isinstance(cid, int) or cid not in by_id or by_id[cid]["kind"] != "object":
                    return JSONResponse({"error": "Pick an object class for the new mask."}, 400)
                point, box = it.get("point"), it.get("box")
                try:
                    for val, n in ((point, 2), (box, 4)):
                        if val is not None and not (isinstance(val, list) and len(val) == n
                                                    and all(isinstance(x, int) for x in val)):
                            raise ValueError("Bad request: point is [x, y], box is [x0, y0, x1, y1].")
                    v = v or review_labels.view(info["folder"], conn, file, cl)
                    add.check_request(v["width"], v["height"], point=point, box=box)
                except (ValueError, review_state.ReviewError) as e:
                    return JSONResponse({"error": str(e)}, 400)
            jid = jobctl(cfg).submit("sam_add", label.add_params(
                info["folder"], file, [{"class_id": it["class_id"], "point": it.get("point"),
                                        "box": it.get("box")} for it in items]),
                                     project=str(info["folder"]))
            return JSONResponse({"job_id": jid})
        return with_project(request, name, work)

    @app.get("/p/{name}/labels/job/{job_id}")
    def labels_job(request: Request, name: str, job_id: int):
        def work(cfg, info, conn):
            job = jobctl(cfg).store.get(job_id)
            if not job or job["kind"] != "sam_add" or job.get("project") != str(info["folder"]):
                return JSONResponse({"error": "not found"}, 404)
            v = job_view(job)
            return JSONResponse({"state": v["state"], "line": v["line"],
                                 "message": job.get("message") or ""},
                                headers={"Cache-Control": "no-store"})
        return with_project(request, name, work)

    @app.get("/p/{name}/labels/at/{file}")
    def labels_at(request: Request, name: str, file: str, x: int, y: int, min: float | None = None, hide: str = ""):
        def work(cfg, info, conn):
            cl = review_classes(info)
            if not cl or not review_frame_ok(conn, file):
                return JSONResponse({"error": "not found"}, 404)
            return JSONResponse({"mask_id": review_labels.mask_at(info["folder"], conn, file,
                                                                  cl, x, y, min_score=min,
                                                                  hide=[h for h in hide.split(",") if h])})
        return with_project(request, name, work)

    @app.post("/p/{name}/labels/act/{file}")
    async def labels_act(request: Request, name: str, file: str):
        """One review action, JSON {action, mask_ids?, class_id?}. Answers the frame's new view
        plus a note, or 400 {error} with nothing changed."""
        try:
            body = await request.json()
        except ValueError:
            body = None

        def work(cfg, info, conn):
            cl = review_classes(info)
            if not cl or not review_frame_ok(conn, file) or not isinstance(body, dict):
                return JSONResponse({"error": "reload the page"}, 400)
            try:
                note = review_labels.act(info["folder"], conn, file, cl, body)
            except (review_state.ReviewError, ValueError, TypeError) as e:
                return JSONResponse({"error": str(e)}, 400)
            return JSONResponse({"note": note, "totals": review_labels.totals(info["folder"], conn, cl),
                                 **review_labels.view(info["folder"], conn, file, cl)})
        return with_project(request, name, work)

    def sam_job(cfg, info) -> dict:
        return job_view(jobctl(cfg).latest("sam", str(info["folder"])))

    def sam_busy(cfg, info) -> bool:
        return bool(sam_job(cfg, info).get("active"))

    def start_sam(cfg, info, conn, preview: bool, other: bool = False,
                  estimate: bool = False, start: str = "", stop: str = "",
                  keep_awake: bool = False) -> str:
        """Queue a SAM Preview or Run on the job module; returns a note if it was refused.
        An older paused or interrupted SAM job of this project is cancelled first: the new
        job skips whatever that one finished (D33)."""
        files = label.frames_to_label(conn, info["folder"])
        try:
            classes.ensure(info["folder"])
        except classes.ClassesError:
            return "classes.yaml has problems (listed below); fix them first."
        if not files:
            what = "preview" if preview else "estimate" if estimate else "label"
            return f"No kept frames to {what}. Extract frames or add still images first."
        start_at, stop_by, problem = read_schedule(start, stop)
        if problem:
            return problem
        if "scheduled" in (sam_job(cfg, info).get("state"), extract_job(cfg, info).get("state")):
            return ("A job of this project is scheduled; use its Start now or Cancel first "
                    "(Jobs page).")
        if sam_busy(cfg, info) or extract_busy(cfg, info):
            return ("Another job is running; " + ("preview" if preview else "press Run") +
                    " when it has finished.")
        jc = jobctl(cfg)
        old = sam_job(cfg, info)
        if old.get("state") in ("paused", "interrupted"):
            try:
                jc.cancel(old["id"])
            except JobError:
                pass
        if estimate:   # D35: 1 warm-up + 5 frames spread over the frames Run would label
            cls = classes.ensure(info["folder"])
            work = label.frames_with_work(info["folder"], files,
                                          sam_results.active_units(info["folder"], classes.run_units(cls["classes"])),
                                          cls["settings"])
            if not work:
                return "Nothing to estimate: every class is current on every kept frame."
            picks = label.estimate_frames(work)
        else:
            picks = label.preview_frames(files, other=other) if preview else files
        jc.submit("sam", label.job_params(info["folder"], picks, preview=preview,
                                          estimate=estimate),
                  project=str(info["folder"]), start_at=start_at, stop_by=stop_by,
                  keep_awake=keep_awake)
        return ""

    @app.post("/p/{name}/labeling/estimate")
    def labeling_estimate(request: Request, name: str):
        """Time 5 frames after a warm-up frame (D35); their results are kept, so Run skips them."""
        def work(cfg, info, conn):
            note = start_sam(cfg, info, conn, preview=False, estimate=True)
            return RedirectResponse(f"/p/{name}/labeling" + (
                "?" + urlencode({"note": note}) if note else ""), status_code=303)
        return with_project(request, name, work)

    @app.post("/p/{name}/labeling/preview")
    def labeling_preview(request: Request, name: str, other: str = Form("")):
        """Run SAM on 3 kept frames (D26) as a job; one job at a time (D32)."""
        def work(cfg, info, conn):
            note = start_sam(cfg, info, conn, preview=True, other=bool(other))
            return RedirectResponse(f"/p/{name}/labeling" + (
                "?" + urlencode({"note": note}) if note else ""), status_code=303)
        return with_project(request, name, work)

    @app.post("/p/{name}/labeling/run")
    def labeling_run(request: Request, name: str, start: str = Form(""), stop: str = Form(""),
                     keep_awake: str = Form("")):
        """Label every kept frame (D26): units whose results are current are skipped, so Run
        after a pause, a quit or a class change does only what is missing (SPEC Q7). Optional
        Start at / Stop by clock times (D37)."""
        def work(cfg, info, conn):
            note = start_sam(cfg, info, conn, preview=False, start=start, stop=stop,
                             keep_awake=bool(keep_awake))
            return RedirectResponse(f"/p/{name}/labeling" + (
                "?" + urlencode({"note": note}) if note else ""), status_code=303)
        return with_project(request, name, work)

    @app.post("/p/{name}/labeling/sources")
    async def labeling_sources(request: Request, name: str):
        """The SAM page's two ticks (D125 step 5): prompt SAM with OWL boxes, text prompts or both. Refused while a
        SAM job is queued or running (its frames would mix both settings) and with both off."""
        form = await request.form()
        owl_boxes, text = form.get("owl_boxes", ""), form.get("text", "")
        ticked = set(form.getlist("cls")) if form.get("classes_form") else None   # D125h: classes to mask

        def work(cfg, info, conn):
            if sam_busy(cfg, info):
                note = "Not changed: a SAM job is queued or running."
            else:
                try:
                    skip = None
                    if ticked is not None:
                        data = classes.read(info["folder"])["data"]
                        keys = [u["key"] for u in classes.run_units(data["classes"])] if data else []
                        skip = [k for k in keys if k not in ticked]
                        if keys and len(skip) == len(keys):
                            raise ValueError("Tick at least one class.")
                    sam_results.save_sources(info["folder"], bool(owl_boxes), bool(text), skip)
                    note = ""
                except ValueError as e:
                    note = f"Not changed: {e}"
            return RedirectResponse(f"/p/{name}/labeling" + (
                "?" + urlencode({"note": note}) if note else "") + "#run", status_code=303)
        return with_project(request, name, work)

    @app.get("/p/{name}/labeling/status")
    def labeling_status(request: Request, name: str):
        return with_project(request, name, lambda cfg, info, conn: JSONResponse(
            sam_job(cfg, info)))

    LABELED_PAGE = 48   # tiles per "Show more" (bite 6c)

    def labeled_view(info, conn, n: int, since: str = "") -> dict:
        """The "Labeled so far" grid's data: newest first, n tiles, with counts per run unit.
        sig changes whenever a results file is written; when it equals `since` only
        {"sig", "same"} is sent, so polling costs a directory listing."""
        files = label.frames_to_label(conn, info["folder"])
        have = label.labeled_frames(info["folder"], files)
        sig = f"{len(have)}-{max((t for _, t in have), default=0)}-{n}"
        if since == sig:
            return {"sig": sig, "same": True}
        cls = classes.read(info["folder"])
        data = cls["data"]
        units = classes.run_units(data["classes"]) if data else []
        frames = []
        for f, t in have[:n]:
            try:
                c = label.frame_counts(info["folder"], f, units, data["settings"]) if data else {}
            except ValueError:
                continue   # unreadable: Run's plan lists it (QE PR 22)
            frames.append({"file": f, "v": str(t), "caption": f,
                           "counts": {k: v["masks"] for k, v in c.items()},
                           "older": [k for k, v in c.items() if v["older"]]})
        return {"sig": sig, "total": len(have), "kept": len(files), "shown": len(frames),
                "n": n, "frames": frames}

    @app.get("/p/{name}/labeling/labeled")
    def labeling_labeled(request: Request, name: str, n: int = LABELED_PAGE, since: str = ""):
        n = max(1, min(n, 5000))
        return with_project(request, name, lambda cfg, info, conn: JSONResponse(
            labeled_view(info, conn, n, since), headers={"Cache-Control": "no-store"}))

    @app.get("/p/{name}/labeling/overlay/{file}")
    def labeling_overlay(request: Request, name: str, file: str,
                         hide: list[str] = Query(default=[]), map: str = "", size: str = ""):
        """A frame of this project with its saved SAM masks drawn (reads only); one `hide`
        parameter per run unit left out, so a name with a comma works too; size=large for
        the large viewer (bite 5)."""
        def work(cfg, info, conn):
            row = conn.execute("SELECT 1 FROM frames WHERE file = ?", (file,)).fetchone()
            cls = classes.read(info["folder"])
            try:
                data = (label.overlay(info["folder"], file, classes.run_units(
                    cls["data"]["classes"]), set(hide),
                    class_list=cls["data"]["classes"] if map else None,
                    width=label.LARGE_WIDTH if size == "large" else label.PREVIEW_WIDTH)
                    if row and extract.FRAME_NAME.match(file) and cls["data"] else None)
            except ValueError as e:  # unreadable sam_raw file (QE PR 22)
                return PlainTextResponse(str(e), status_code=404)
            except (KeyError, TypeError, AttributeError) as e:  # parses but wrong shape (QE PR 27)
                return PlainTextResponse(f"sam_raw/{file}.json is missing or has a wrong field "
                                         f"({type(e).__name__}: {e}); move it aside and Run "
                                         "again.", status_code=404)
            if data is None:
                return PlainTextResponse("not found", status_code=404)
            return Response(data, media_type="image/jpeg")
        return with_project(request, name, work)

    @app.get("/p/{name}/framethumbs/{file}")
    def frame_thumb(request: Request, name: str, file: str):
        """The grid's scaled-down copy of a frame in the review (by name in the frames table)."""
        def work(cfg, info, conn):
            row = conn.execute("SELECT status FROM frames WHERE file = ?", (file,)).fetchone()
            ok = extract.FRAME_NAME.match(file) and row and row[0] in review.SHOWN_ALL
            path = review.thumbnail(info["folder"], file) if ok else None
            if path is None:
                return PlainTextResponse("not found", status_code=404)
            return FileResponse(path, media_type="image/jpeg")
        return with_project(request, name, work)

    @app.get("/p/{name}/frames/{file}")
    def frame_file(request: Request, name: str, file: str):
        """A kept, filtered-out or rejected frame of this project, by its name in the frames
        table (never a path), from the folder of its status."""
        def work(cfg, info, conn):
            row = conn.execute("SELECT status FROM frames WHERE file = ?", (file,)).fetchone()
            ok = extract.FRAME_NAME.match(file) and row and row[0] in review.SHOWN_ALL
            path = extract.home(info["folder"], row[0]) / file if ok else None
            if not ok or not path.is_file():
                return PlainTextResponse("not found", status_code=404)
            return FileResponse(path, media_type="image/png" if file.endswith(".png")
                                else "image/jpeg")
        return with_project(request, name, work)

    @app.get("/p/{name}/clips/status")
    def clips_status(request: Request, name: str):
        return with_project(request, name, lambda cfg, info, conn: JSONResponse(
            clip_status(cfg, info, ingest.added(conn))))

    def project_file(request, name, code, path_of):
        """Serve a file of one of the project's own videos; codes not in the project get 404."""
        def work(cfg, info, conn):
            codes = {r["path_code"] for r in ingest.added(conn)}
            path = path_of(info["folder"]) if code in codes else None
            if path is None or not path.is_file():
                return PlainTextResponse("not found", status_code=404)
            return FileResponse(path)  # answers Range requests, so the player can seek
        return with_project(request, name, work)

    @app.get("/p/{name}/playback/{code}.mp4")
    def playback(request: Request, name: str, code: str):
        return project_file(request, name, code, lambda f: clips.playback_path(f, code))

    @app.get("/p/{name}/frame/{code}.jpg")
    def frame(request: Request, name: str, code: str, t: float = 0.0):
        """One picture of a video's playback copy at time t: the thumbnail on a clip's row.
        Only at a saved clip's start, so the cache can only grow through the app's own saves
        (QE finding on PR 6: any web page could otherwise ask for thousands of pictures)."""
        def work(cfg, info, conn):
            video = next((r for r in ingest.added(conn) if r["path_code"] == code), None)
            try:
                starts = {round(c["start_s"], 2) for c in clips.load_clips(info["folder"])
                          if video and c["video"] == video["path"]}
            except clips.ClipError:
                starts = set()
            path = (clips.frame_at(info["folder"], code, t, video["duration_s"] or 0)
                    if video and math.isfinite(t) and round(t, 2) in starts else None)
            if path is None:
                return PlainTextResponse("not found", status_code=404)
            return FileResponse(path, media_type="image/jpeg")
        return with_project(request, name, work)

    @app.get("/p/{name}/strip/{code}/{file}")
    def strip(request: Request, name: str, code: str, file: str):
        if not strip_file.match(file):
            return PlainTextResponse("not found", status_code=404)
        return project_file(request, name, code, lambda f: clips.strip_dir(f, code) / file)

    # Build 2 pages live in their own modules (S8: Datasets).
    datasets_pages.register(app, templates, with_project, jobctl, job_view, export_context)
    annotate_pages.register(app, templates, with_project, jobctl, job_view, review_classes)

    @app.get("/p/{name}/advanced", response_class=HTMLResponse)
    def advanced_page(request: Request, name: str):
        """AN (D182): the rail shows Annotate, Train, Deploy; every older page of the project is listed here."""
        return with_project(request, name, lambda cfg, info, conn: templates.TemplateResponse(
            request, "advanced.html", {"cfg": cfg, "info": info}))
    train_pages.register(app, templates, with_project, jobctl, job_view, read_schedule)
    models_pages.register(app, templates, with_project, jobctl, job_view)
    model_rows = studio_pages.register(app, templates, with_project, jobctl, job_view)
    results_pages.register(app, templates, with_project, jobctl, job_view, model_rows)
    optimize_pages.register(app, templates, with_project, jobctl, model_rows)
    flywheel_pages.register(app, templates, with_project)   # D194: only projects with a flywheel ledger link it
    return app


def port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        # Same option uvicorn uses: connections of an app copy that just stopped (TIME_WAIT,
        # ~30 s on macOS) must not count as "in use"; a running app still does.
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((HOST, port))
            return True
        except OSError:
            return False


def start_phone(app, config_path: Path) -> None:
    """The phone app (D201): the phone server starts with the app and stays up while it runs. Its link (with the app's
    token) is on the Jobs page."""
    from app.annotate import phone_server
    cfg = config.load(config_path)
    if not cfg.ok:
        return
    mobile.app_token(cfg.data_dir)
    problem = phone_server.ensure(cfg.data_dir, app.state.jobctl(cfg), main=app, keep=True)
    print(f"Phone app: http://{phone_server.host()}:{phone_server.PORT}/a/<token> (link on the Jobs page)"
          if not problem else f"Phone app not started: {problem}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Start the labeling tool in the browser.")
    ap.add_argument("--config", type=Path, default=config.DEFAULT_PATH,
                    help="settings file (default: config.local.toml in this folder)")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-open", action="store_true", help="do not open the browser")
    args = ap.parse_args(argv)
    url = f"http://{HOST}:{args.port}"
    if not port_free(args.port):
        sys.exit(f"Port {args.port} is already in use. If the app is already running, open "
                 f"{url} in the browser. Otherwise start on another port: "
                 f"uv run app --port {args.port + 1}")
    try:
        app = create_app(args.config)
    except JobError as e:   # another copy already runs on this data folder (QE PR 32)
        sys.exit(str(e))
    print(f"Labeling tool: {url}  (settings: {Path(args.config).absolute()})  Ctrl-C to stop.")
    start_phone(app, args.config)
    if not args.no_open:
        threading.Timer(1.0, webbrowser.open, [url]).start()
    uvicorn.run(app, host=HOST, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
