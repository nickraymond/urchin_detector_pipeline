"""The Annotate page (sprint AN, D182): five steps on one page, built to Nick's approved mockup of 2026-12-15
(https://claude.ai/artifact/E5A5eetCcjBzS1wTsAeyKo). Nick: "really follow this layout" and "no surprises": a page
shows only what the mockup shows. Kept out of server.py like the other Build 2 pages; `register` gets the helpers
of create_app it needs."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from urllib.parse import urlencode

from fastapi import Form, Request
from fastapi.responses import HTMLResponse, RedirectResponse

from app import project
from app.annotate import review_view, slice_worker, sources
from app.cloud import settings as cloud_settings
from app.cloud.client import Client as CloudClient, CloudError
from app.stages import extract, ingest, label, nereus_import_worker, review

STEPS = [("media", "Add media"), ("review", "Review"), ("label", "Label"), ("cleanup", "Clean up"),
         ("dataset", "Dataset")]
ACTIVE = ("queued", "running", "pausing")


def every_s(info) -> float:
    return float({**project.DEFAULT_SETTINGS, **info.get("settings", {})}["seconds_between_samples"])


def counts(conn) -> dict:
    kept = rejected = 0
    for (st,) in conn.execute("SELECT status FROM frames"):
        kept += st in sources.KEPT
        rejected += st == "rejected"
    return {"kept": kept, "stills": kept + rejected}


def progress_text(job: dict) -> str:
    """A running job in the place of its button's estimate: "12 of 46 · ~1 min"."""
    done, total, eta = job.get("done") or 0, job.get("total") or 0, job.get("eta_s")
    parts = [f"{done} of {total}" if total else job.get("state", "")]
    if eta:
        parts.append(sources.minutes_text(eta))
    return " · ".join(parts)


def register(app, templates, with_project, jobctl, job_view, review_classes) -> None:
    def url(name: str, step: str = "media", **query) -> str:
        return f"/p/{name}/annotate/{step}" + ("?" + urlencode(query) if query else "")

    def strip(info, conn, current: str) -> dict:
        """The title line and the five-step strip, as every step shows them."""
        c = counts(conn)
        n_classes = len(review_classes(info) or [])
        labeled = bool(label.labeled_frames(info["folder"], label.frames_to_label(conn)))
        done = {"media": c["stills"] > 0, "review": c["kept"] > 0 and labeled, "label": labeled,
                "cleanup": False, "dataset": False}
        line = {"media": f"{c['stills']} stills", "review": f"{c['kept']} kept", "label": f"{n_classes} classes",
                "cleanup": "–", "dataset": "not made"}
        steps = [{"key": k, "n": f"{i + 1:02d}", "title": t, "line": line[k], "done": done[k] and k != current,
                  "on": k == current, "href": url(info["name"], k)} for i, (k, t) in enumerate(STEPS)]
        sub = {"media": f"{c['stills']} stills", "review": f"{c['stills']} stills · {c['kept']} kept",
               "label": f"{c['kept']} stills · {n_classes} classes"}.get(current, f"{c['kept']} stills")
        return {"steps": steps, "sub": sub, "counts": c}

    def jobs_of(cfg, info) -> list[dict]:
        return [job_view(j) for j in jobctl(cfg).list() if j.get("project") == str(info["folder"])]

    @app.get("/p/{name}/annotate")
    def annotate_home(name: str):
        return RedirectResponse(url(name), status_code=303)

    # --- Step 1: Add media -----------------------------------------------------------------------------------------

    @app.get("/p/{name}/annotate/media", response_class=HTMLResponse)
    def annotate_media(request: Request, name: str, src: str = "", error: str = ""):
        def work(cfg, info, conn):
            jobs = jobs_of(cfg, info)
            entries = sources.views(info["folder"], conn, jobs, every_s(info))
            nereus = [e for e in entries if e["kind"] == "nereus"]
            local = [e for e in entries if e["kind"] != "nereus"]
            pick = src if src in ("nereus", "local") else ("nereus" if cfg.cloud.configured else "local")
            run_import = [j for j in jobs if j["state"] in ACTIVE and (j.get("params") or {}).get("entry", "")[:1] == "n"]
            run_slice = [j for j in jobs if j["state"] in ACTIVE and j["kind"] == "slice"
                         and not (j.get("params") or {}).get("entry")]
            new = [e for e in nereus if e["status"] == "new"]
            waiting = [e for e in local if e.get("can_slice")]
            import_est = (progress_text(run_import[0]) if run_import else
                          sources.minutes_text(sources.import_seconds(new, every_s(info))) if new else "nothing new")
            slice_est = (progress_text(run_slice[0]) if run_slice else
                         sources.minutes_text(sum(e["est_s"] for e in waiting)) if waiting else "nothing waiting")
            return templates.TemplateResponse(request, "annotate_media.html", {
                "cfg": cfg, "info": info, **strip(info, conn, "media"), "src": pick, "error": error,
                "nereus": nereus, "local": local, "n_waiting": len(waiting),
                "import_est": import_est, "slice_est": slice_est, "can_import": bool(new) and not run_import,
                "can_slice_all": bool(waiting), "running": bool(run_import or run_slice),
                "next": {"title": "Review", "href": url(name, "review")}})
        return with_project(request, name, work)

    @app.get("/p/{name}/annotate/media/nereus", response_class=HTMLResponse)
    def annotate_nereus_form(request: Request, name: str, org: str = ""):
        """The Customer / Camera / From / To row, loaded after the page is shown (the page never waits on the
        dashboard, QC PR 306)."""
        def work(cfg, info, conn):
            last = next((e for e in reversed(sources.read(info["folder"])) if e["kind"] == "nereus"), None)
            today = date.today()   # UI review PR 320: the dates come filled, as in the mockup (the last entry's, else 2 weeks)
            view = {"error": "", "orgs": [], "cameras": [], "org": "",
                    "from": (last or {}).get("from") or (today - timedelta(days=13)).isoformat(),
                    "to": (last or {}).get("to") or today.isoformat()}
            if not cfg.cloud.configured:
                view["error"] = "Not connected to Nereus."
            else:
                key, problem = cloud_settings.read_key(cfg.cloud.staff_key_file)
                if problem:
                    view["error"] = problem
                else:
                    try:
                        client = CloudClient(cfg.cloud.dashboard_url, key, timeout=5)
                        view["orgs"] = sorted(client.orgs(), key=lambda o: str(o.get("name", "")).lower())
                        ids = [o.get("org_id") for o in view["orgs"]]
                        view["org"] = org if org in ids else (ids[0] if ids else "")
                        if view["org"]:
                            view["cameras"] = sorted(client.cameras(view["org"]),
                                                     key=lambda c: str(c.get("name") or c.get("camera_id")))
                    except CloudError as e:
                        view["error"] = str(e)
            return templates.TemplateResponse(request, "_annotate_nereus.html", {"info": info, "n": view},
                                              headers={"Cache-Control": "no-store"})
        return with_project(request, name, work)

    @app.post("/p/{name}/annotate/media/nereus/add")
    def annotate_nereus_add(request: Request, name: str, org: str = Form(""), camera: str = Form(""),
                            date_from: str = Form(""), date_to: str = Form("")):
        """An entry from the dashboard's list of this customer's media (one call; nothing is downloaded yet)."""
        def work(cfg, info, conn):
            def back(error: str = ""):
                return RedirectResponse(url(name, src="nereus", **({"error": error} if error else {})), status_code=303)
            if not cfg.cloud.configured:
                return back("Not connected to Nereus.")
            for day in (date_from, date_to):
                if day:
                    try:
                        date.fromisoformat(day)
                    except ValueError:
                        return back("Dates look like 2026-12-01.")
            if date_from and date_to and date_to < date_from:
                return back("To is before From.")
            key, problem = cloud_settings.read_key(cfg.cloud.staff_key_file)
            if problem:
                return back(problem)
            try:
                client = CloudClient(cfg.cloud.dashboard_url, key, timeout=10)
                org_name = next((str(o.get("name") or org) for o in client.orgs() if o.get("org_id") == org), "")
                if not org_name:
                    return back("Choose a customer.")
                cam_name = next((str(c.get("name") or camera) for c in client.cameras(org)
                                 if c.get("camera_id") == camera), "")
                if not cam_name:
                    return back("Choose a camera.")
                items = list(client.media(org, camera_id=camera,
                                          time_from=date_from + "T00:00:00Z" if date_from else None,
                                          time_to=date_to + "T23:59:59Z" if date_to else None))
            except CloudError as e:
                return back(str(e))
            ids = {str(m.get("media_id")) for m in items if isinstance(m, dict)}
            if any(ids & set(e.get("media") or []) for e in sources.read(info["folder"]) if e["kind"] == "nereus"):
                return back("Overlaps a row already in the list.")   # QC PR 320: one still, one fold
            sources.add(info["folder"], sources.nereus_entry(org, org_name, camera, cam_name, date_from, date_to, items))
            return back()
        return with_project(request, name, work)

    @app.post("/p/{name}/annotate/media/nereus/import")
    def annotate_nereus_import(request: Request, name: str):
        """Import every new entry: its files into the customer's folder and the project (the Import job, D173), then
        its videos sliced into stills."""
        def work(cfg, info, conn):
            if not cfg.cloud.configured:
                return RedirectResponse(url(name, src="nereus", error="Not connected to Nereus."), status_code=303)
            jc = jobctl(cfg)
            jobs = jobs_of(cfg, info)
            for e in sources.views(info["folder"], conn, jobs, every_s(info)):
                if e["kind"] != "nereus" or e["status"] != "new":
                    continue
                p = nereus_import_worker.job_params(info["folder"], cfg.data_dir, cfg.cloud, e["org"], e["camera"],
                                                    e["from"] + "T00:00:00Z" if e["from"] else "",
                                                    e["to"] + "T23:59:59Z" if e["to"] else "")
                # QC PR 320: the import job slices its own videos at its end, so a paused or failed import never
                # leaves a separate slice job to run first and find nothing
                jc.submit("nereus_import", {**p, "entry": e["id"],
                                            "slice": {"every_s": every_s(info), "grab_hook": extract.GRAB_HOOK}},
                          project=str(info["folder"]))
            return RedirectResponse(url(name, src="nereus"), status_code=303)
        return with_project(request, name, work)

    # --- This computer ---

    @app.post("/p/{name}/annotate/media/local/add")
    def annotate_local_add(request: Request, name: str, path: str = Form("")):
        """A pasted path: a video file, a still image, or a folder (its stills as one entry, each video as one). Videos
        wait for Slice; stills are copied in now (read only, ingest.add_stills)."""
        def work(cfg, info, conn):
            def back(error: str = ""):
                return RedirectResponse(url(name, src="local", **({"error": error} if error else {})), status_code=303)
            p = Path(path.strip()).expanduser()
            if not path.strip() or not p.exists():
                return back(f"Not found: {path.strip()}" if path.strip() else "Paste a path.")
            folder = p if p.is_dir() else p.parent
            want = None if p.is_dir() else {p}
            have = {e.get("path") for e in sources.read(info["folder"])}
            try:
                vids = [v for v in ingest.scan(folder) if want is None or v.path in want]
                stills = [s for s in ingest.find_stills(folder) if want is None or s in want]
                if not vids and not stills:
                    return back("No images or videos there.")
                if stills and str(p) not in have:
                    n = ingest.add_stills(conn, folder, extract.frames_dir(info["folder"]), only=set(stills))
                    sources.add(info["folder"], {"kind": "stills", "path": str(p),
                                                 "name": p.name + ("/" if p.is_dir() else ""),
                                                 "files": [ingest.still_name(s) for s in stills],
                                                 "bytes": sum(s.stat().st_size for s in stills),
                                                 "unreadable": n["unreadable"]})
                ingest.add(conn, vids)
                conn.commit()
            except ingest.IngestError as e:
                return back(str(e))
            for v in vids:
                if str(v.path) not in have:
                    ingest.thumbnail(v, cfg.data_dir / "thumbs")
                    sources.add(info["folder"], {"kind": "video", "path": str(v.path), "name": v.path.name,
                                                 "bytes": v.size, "duration_s": v.duration_s})
            return back()
        return with_project(request, name, work)

    @app.post("/p/{name}/annotate/media/slice")
    def annotate_slice(request: Request, name: str, entry: str = Form("all")):
        """Slice one waiting video, or every one (Nick: slicing only when asked, never a surprise 10 h job)."""
        def work(cfg, info, conn):
            jobs = jobs_of(cfg, info)
            waiting = [e for e in sources.views(info["folder"], conn, jobs, every_s(info))
                       if e.get("can_slice") and (entry == "all" or e["id"] == entry)]
            if waiting:
                jobctl(cfg).submit("slice", {"folder": str(info["folder"]), "videos": [e["path"] for e in waiting],
                                             "every_s": every_s(info), "grab_hook": extract.GRAB_HOOK},
                                   project=str(info["folder"]))
            return RedirectResponse(url(name, src="local"), status_code=303)
        return with_project(request, name, work)

    @app.post("/p/{name}/annotate/media/remove")
    def annotate_remove(request: Request, name: str, entry: str = Form(""), src: str = Form("")):
        """× on a row: the entry leaves the list; its stills are left out (rejected/, never erased; Review's frame
        history can bring them back) and a local video leaves the project's video list (the file is never touched)."""
        def work(cfg, info, conn):
            e = next((e for e in sources.read(info["folder"]) if e["id"] == entry), None)
            busy = e and any(j.get("state") in (*ACTIVE, "paused", "scheduled") and ((j.get("params") or {}).get("entry") == e["id"]
                                                          or e.get("path") in ((j.get("params") or {}).get("videos") or []))
                             for j in jobs_of(cfg, info))
            if busy:   # QC PR 320: a running import or slice would go on adding this entry's stills
                return RedirectResponse(url(name, src=src if src in ("nereus", "local") else "",
                                            error="Wait for its job to end."), status_code=303)
            if e:
                for f in sources.frames_of(conn, e):
                    try:
                        review.act(conn, info["folder"], f, "D")
                    except review.ReviewError:
                        pass    # an unplanned or missing file: nothing to leave out
                if e["kind"] == "video":
                    ingest.remove(conn, e["path"])
                    conn.commit()
                sources.remove(info["folder"], entry)
            return RedirectResponse(url(name, src=src if src in ("nereus", "local") else ""), status_code=303)
        return with_project(request, name, work)

    # --- Step 2: Review ----------------------------------------------------------------------------------------------

    @app.get("/p/{name}/annotate/review", response_class=HTMLResponse)
    def annotate_review(request: Request, name: str):
        """Stills per source entry, one fold each (the first open); × leaves a still out, ↺ brings it back
        (POST /p/{name}/review/act, the frame review's D / K)."""
        def work(cfg, info, conn):
            found = review_view.groups(info["folder"], conn, every_s(info))
            return templates.TemplateResponse(request, "annotate_review.html", {
                "cfg": cfg, "info": info, **strip(info, conn, "review"), "groups": found,
                "columns": review_view.COLUMNS, "next": {"title": "Label", "href": url(name, "label")}})
        return with_project(request, name, work)

    # --- Steps 3-5 (later bites): the strip, so the steps can be walked ------------------------------------------

    def later(step: str, nxt: tuple[str, str] | None):
        @app.get(f"/p/{{name}}/annotate/{step}", response_class=HTMLResponse)
        def page(request: Request, name: str):
            def work(cfg, info, conn):
                return templates.TemplateResponse(request, "annotate_step.html", {
                    "cfg": cfg, "info": info, **strip(info, conn, step),
                    "next": ({"title": nxt[1], "href": url(name, nxt[0])} if nxt
                             else {"title": "Train", "href": f"/p/{name}/train"})})
            return with_project(request, name, work)
        page.__name__ = f"annotate_{step}"

    for i, (k, _t) in enumerate(STEPS[2:], start=2):
        later(k, STEPS[i + 1] if i + 1 < len(STEPS) else None)


def slice_kind():
    return slice_worker.slice_kind()
