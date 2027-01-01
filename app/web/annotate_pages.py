"""The Annotate page (sprint AN, D182): five steps on one page, built to Nick's approved mockup of 2026-12-15
(https://claude.ai/artifact/E5A5eetCcjBzS1wTsAeyKo). Nick: "really follow this layout" and "no surprises": a page
shows only what the mockup shows. Kept out of server.py like the other Build 2 pages; `register` gets the helpers
of create_app it needs."""

from __future__ import annotations

import json
import os
import re
import shutil
from datetime import date, datetime, timedelta
from pathlib import Path
from urllib.parse import urlencode

from fastapi import Form, Request
from starlette.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse, Response

from app import images, project
from app.web import mobile
from app.annotate import (class_map, cleanup, crops, dataset, look, missing, next_version, owl_stills, phone, phone_server, review_view, slice_worker, sources, split,
                          spotcheck, usefor)
from app.cloud import settings as cloud_settings
from app.cloud.client import Client as CloudClient, CloudError
from app.datasets import benchmark
from app.review import state as review_state
from app.sam import class_sets, classes
from app.stages import extract, heic, ingest, label, nereus_import_worker, review

STEPS = [("media", "Add media"), ("review", "Review"), ("label", "Label"), ("cleanup", "Clean up"),
         ("dataset", "Dataset")]
ACTIVE = ("queued", "running", "pausing")
UPLOAD_EXT = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".mp4", ".mov", ".m4v"}   # D201: what the phone may send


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

    seen: dict[str, tuple] = {}

    def _stamps(folder: Path) -> int | None:
        """Changes with every file added to, taken from or replaced in a folder."""
        try:
            with os.scandir(folder) as it:
                return hash(frozenset((e.name, (st := e.stat()).st_mtime_ns, st.st_size) for e in it))
        except OSError:                 # none yet, or a file moved while looking: count again
            return None

    def cleanup_counts(info, conn, class_list) -> dict:
        """Step 4's counts for the strip, kept until SAM, Clean up, a review answer or the classes change (QC PR 326:
        every Annotate page reloads while a job runs; summary reads every still's sam_raw). By the files themselves: on an
        exFAT disk a folder's own time stays when a file in it is replaced."""
        folder = Path(info["folder"])
        key = [_stamps(p) for p in (folder / "sam_raw", folder / cleanup.DIR, folder / "frames")]
        for p in (folder / "state.sqlite", folder / "state.sqlite-wal", folder / classes.FILE_NAME, sources.path(folder)):
            try:
                key.append((p.stat().st_mtime_ns, p.stat().st_size))
            except OSError:
                key.append(None)
        got = seen.get(str(folder))
        if got and got[0] == key and None not in key[:1]:
            return got[1]
        cu = spotcheck.summary(folder, conn, label_stills_files(info, conn), class_list)
        seen[str(folder)] = (key, cu)
        return cu

    def strip(info, conn, current: str) -> dict:
        """The title line and the five-step strip, as every step shows them."""
        c = counts(conn)
        n_classes = len(review_classes(info) or [])
        labeled = bool(label.labeled_frames(info["folder"], label.frames_to_label(conn)))
        made = dataset.mine(Path(info["folder"]).parents[1], info["folder"])    # <data>/projects/<name>
        done = {"media": c["stills"] > 0, "review": c["kept"] > 0 and labeled, "label": labeled,
                "cleanup": False, "dataset": bool(made)}
        line = {"media": f"{c['stills']} stills", "review": f"{c['kept']} kept", "label": f"{n_classes} classes",
                "cleanup": "–", "dataset": max((d["id"] for d in made), key=lambda x: int(x[2:]), default="not made")}
        cls = classes.read(info["folder"])["data"]      # UI review PR 326: step 4 everywhere, ticked once nothing is left
        cu = cleanup_counts(info, conn, cls["classes"] if cls else [])
        if cu["stills"]:
            line["cleanup"] = f"{cu['to_check']:,} to check"
            done["cleanup"] = cu["to_check"] == 0
        waiting = 0 if c["stills"] else sum(e["kind"] == "video" for e in sources.read(info["folder"]))
        if waiting:         # videos added, none sliced yet (D220)
            line = {k: "–" for k in line} | {"media": f"{waiting} video{'s' if waiting != 1 else ''}"}
        steps = [{"key": k, "n": f"{i + 1:02d}", "title": t, "line": line[k], "done": done[k] and k != current,
                  "on": k == current, "href": url(info["name"], k)} for i, (k, t) in enumerate(STEPS)]
        sub = {"media": f"{c['stills']} stills", "review": f"{c['stills']} stills · {c['kept']} kept",
               "label": f"{c['kept']} stills · {n_classes} classes"}.get(current, f"{c['kept']} stills")
        if waiting:
            sub = line["media"]
        return {"steps": steps, "sub": sub, "counts": c, "crop_line": crop_line(info, conn)}   # crop: the phone's (D203)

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
            sources.adopt(info["folder"], conn)   # media from before Annotate gets its entries first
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
            rows, bad = [], ""
            if pick == "local" and local:
                try:
                    rows = use_rows(info, conn, local, jobs)
                except benchmark.BenchmarkError as e:      # which videos are held back is unknown: no split until it is fixed
                    bad = str(e)
            return templates.TemplateResponse(request, "annotate_media.html", {
                "rows": rows, "uses": [r["i"] for r in rows], "saved": usefor.read(info["folder"]),
                "cfg": cfg, "info": info, **strip(info, conn, "media"), "src": pick, "error": error or bad,
                "nereus": nereus, "local": local, "n_waiting": len(waiting),
                "import_est": import_est, "slice_est": slice_est, "can_import": bool(new) and not run_import,
                "can_slice_all": bool(waiting), "running": bool(run_import or run_slice),
                "next": {"title": "Review", "href": url(name, "review")}})
        return with_project(request, name, work)

    def use_rows(info, conn, local: list[dict], jobs: list[dict]) -> list[dict]:
        folder = info["folder"]
        stills = {f: (src or "", ms) for f, src, ms in conn.execute("SELECT file, video, timestamp_ms FROM frames")}
        labeled = {f for f, _ in label.labeled_frames(folder, list(stills))}
        return usefor.rows(folder, conn, local, every_s(info), labeled, split.standing(folder, stills),
                           usefor.unfinished(jobs))

    @app.post("/p/{name}/annotate/media/use")
    async def annotate_use(request: Request, name: str):
        """Which videos train, validate and test, as the page shows it (D220): JSON {"a", "b", "videos"}."""
        try:
            body = await request.json()
        except ValueError:
            return JSONResponse({"error": "The split could not be read. Reload the page."}, 400)

        def work(cfg, info, conn):
            local = [e for e in sources.views(info["folder"], conn, [], every_s(info)) if e["kind"] != "nereus"]
            try:
                usefor.save(info["folder"], body, use_rows(info, conn, local, jobs_of(cfg, info)))
            except (usefor.UseError, benchmark.BenchmarkError) as e:
                return JSONResponse({"error": str(e)}, 400)
            return JSONResponse({"ok": True})
        return await run_in_threadpool(with_project, request, name, work)

    @app.get("/p/{name}/annotate/media/nereus", response_class=HTMLResponse)
    def annotate_nereus_form(request: Request, name: str, org: str = ""):
        """The Customer / Camera / From / To row, loaded after the page is shown (the page never waits on the
        dashboard, QC PR 306)."""
        def work(cfg, info, conn):
            last = next((e for e in reversed(sources.read(info["folder"])) if e["kind"] == "nereus"), None)
            today = date.today()   # UI review PR 320: the dates come filled, as in the mockup (the last entry's, else 2 weeks)
            view = {"error": "", "orgs": [], "cameras": [], "org": "",
                    "from": (today - timedelta(days=13)).isoformat(), "to": today.isoformat()}
            if last and last.get("to"):   # QC nit on PR 320: start the day after the last entry, so Add is not an overlap
                nxt = date.fromisoformat(last["to"]) + timedelta(days=1)
                view.update({"from": nxt.isoformat(), "to": max(nxt, today).isoformat()})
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
                        sources.name_orgs(info["folder"], view["orgs"])   # older imports kept only the id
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
            p = Path(path.strip()).expanduser()
            if not path.strip() or not p.exists():
                return local_back(name, f"Not found: {path.strip()}" if path.strip() else "Paste a path.")
            return local_back(name, add_local(cfg, info, conn, p))
        return with_project(request, name, work)

    def local_back(name: str, error: str = ""):
        return RedirectResponse(url(name, src="local", **({"error": error} if error else {})), status_code=303)

    def add_local(cfg, info, conn, p: Path) -> str:
        """Add a video file, a still image, or a folder (its stills as one entry, each video as one); "" or why not."""
        if True:
            folder = p if p.is_dir() else p.parent
            want = None if p.is_dir() else {p}
            have = {e.get("path") for e in sources.read(info["folder"])}
            try:
                vids = [v for v in ingest.scan(folder) if want is None or v.path in want]
                stills = [s for s in ingest.find_stills(folder) if want is None or s in want]
                if not vids and not stills:
                    return "No images or videos there."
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
                return str(e)
            for v in vids:
                if str(v.path) not in have:
                    ingest.thumbnail(v, cfg.data_dir / "thumbs")
                    sources.add(info["folder"], {"kind": "video", "path": str(v.path), "name": v.path.name,
                                                 "bytes": v.size, "duration_s": v.duration_s})
            return ""

    @app.post("/p/{name}/annotate/media/upload")
    async def annotate_upload(request: Request, name: str):
        """The phone app's "Add photos or videos" (D201): the files the phone sent, saved in the project's
        uploads/phone-<time>/ folder on the laptop, then added as that folder (as Add folder does)."""
        form = await request.form()
        ups = [f for f in form.getlist("files") if getattr(f, "filename", "")]

        def work(cfg, info, conn):
            if not ups:
                return local_back(name, "Pick photos or videos.")
            dest = Path(info["folder"]) / "uploads" / datetime.now().strftime("phone-%Y-%m-%d-%H%M%S")
            dest.mkdir(parents=True, exist_ok=True)
            n = 0
            for i, u in enumerate(ups):
                stem = "".join(c for c in Path(u.filename).name if c.isalnum() or c in "._-").lstrip(".") or f"file{i}"
                if Path(stem).suffix.lower() not in UPLOAD_EXT:
                    continue
                target = dest / stem
                if target.exists():
                    target = dest / f"{target.stem}_{i}{target.suffix}"
                with target.open("wb") as fh:
                    shutil.copyfileobj(u.file, fh)
                if target.suffix.lower() in (".heic", ".heif"):   # an iPhone photo sent as HEIC: a JPEG beside it
                    try:
                        heic.to_jpeg(target, target.with_suffix(".jpg"))
                    except (heic.HeicError, OSError):
                        continue
                n += 1
            if not n:
                return local_back(name, "Only photos and videos.")
            return local_back(name, add_local(cfg, info, conn, dest))
        return await run_in_threadpool(with_project, request, name, work)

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
            sources.adopt(info["folder"], conn)
            found = review_view.groups(info["folder"], conn, every_s(info))
            return templates.TemplateResponse(request, "annotate_review.html", {
                "cfg": cfg, "info": info, **strip(info, conn, "review"), "groups": found,
                "columns": review_view.COLUMNS, "next": {"title": "Label", "href": url(name, "label")}})
        return with_project(request, name, work)

    # --- Step 3: Label (D183) -----------------------------------------------------------------------------------------

    def label_stills_files(info, conn) -> list[str]:
        return [x["file"] for x in label_stills(info, conn)]

    def label_stills(info, conn) -> list[dict]:
        return review_view.label_stills(info["folder"], conn, every_s(info))

    def label_folds(info, conn, stills, i) -> list[dict]:
        """Label's stills in Review's folds (Nick, 2026-12-15: same split by source and device as Review), kept
        stills only, each tile with its place k in Label's order; the fold holding the still on show is open."""
        at = {s["file"]: k for k, s in enumerate(stills)}
        # Nick, 2026-12-16: a thin pink edge on a still SAM has labeled, a thick one on the still on show
        done = {f for f, _ in label.labeled_frames(info["folder"], list(at))}
        out, used = [], set()
        for g in review_view.groups(info["folder"], conn, every_s(info)):
            tiles = []
            for st in g["stills"]:
                if not st["out"] and st["file"] in at and st["file"] not in used:
                    used.add(st["file"])
                    tiles.append({"k": at[st["file"]], "file": st["file"], "caption": st["caption"],
                                  "done": st["file"] in done})
            if tiles:
                out.append({"k": g["k"], "cells": g["cells"], "tiles": tiles,
                            "open": any(t["k"] == i for t in tiles)})
        rest = [{"k": k, "file": s["file"], "caption": s["file"], "done": s["file"] in done} for k, s in enumerate(stills) if s["file"] not in used]
        if rest:   # kept stills outside every entry
            out.append({"k": "local", "cells": {"src": "LOCAL", "name": "–", "who": "–", "kept": str(len(rest))},
                        "tiles": rest, "open": any(t["k"] == i for t in rest)})
        return out

    def label_job(cfg, info) -> dict | None:
        return next((j for j in jobs_of(cfg, info) if j["kind"] in ("owl_stills", "sam")
                     and j["state"] in (*ACTIVE, "paused")), None)   # QC PR 321: a paused pair is still this page's

    def still_ratio(folder, file: str) -> str:
        """"W / H" of the still as shown (upright), so the picture keeps its size while the plain still, the masks
        or a reload load (Nick, 2026-12-15: the picture changed size after a run)."""
        from PIL import Image
        p = extract.find_file(folder, file)
        if p is None:           # QC PR 324: a missing still file is not a 500
            return ""
        try:
            with Image.open(p) as im:
                w, h = im.size
                if (im.getexif() or {}).get(0x0112) in (5, 6, 7, 8):   # EXIF turns it a quarter
                    w, h = h, w
            return f"{w} / {h}"
        except (OSError, TypeError):
            return ""

    def label_progress(cfg, info) -> dict | None:
        """What Label's OWL / SAM pair is doing, for the line under the button and its bar (Nick, 2026-12-15: "no
        visual feedback that anything was running or the time estimate"): {"text", "pct"} or None.
        Running: "7 / 80 · ~46 min", word for word what the header's job bar shows (owl_stills.chain_left: the time
        covers SAM after OWL); waiting its turn: "Waiting for <the job ahead> · ~4 min" / "Starting · ~4 min"."""
        mine = [j for j in jobs_of(cfg, info) if j["kind"] in ("owl_stills", "sam")
                and j["state"] in (*ACTIVE, "paused")]
        if not mine:
            return None
        cur = next((j for j in mine if j["state"] in ("running", "pausing")), None) or mine[0]
        done, total = cur.get("done") or 0, cur.get("total") or len((cur.get("params") or {}).get("files") or [])
        when = owl_stills.time_text(max(1.0, owl_stills.chain_left(jobctl(cfg).list(), cur) or 0))
        if cur["state"] == "queued":
            ahead = next((j for j in jobctl(cfg).list() if j["state"] in ("running", "pausing")
                          and j.get("id") != cur.get("id")), None)
            text = (f"Waiting for {job_view(ahead)['what']} · {when}" if ahead else f"Starting · {when}")
            return {"text": text, "pct": 0}
        if cur["state"] == "paused":
            return {"text": f"{done} / {total} · paused", "pct": round(100 * done / total) if total else 0}
        # the same words as the header's job bar: "7 / 80 · ~46 min"
        return {"text": f"{done} / {total} · {when}", "pct": round(100 * done / total) if total else 0}

    # --- Phone app: Crop, between Review and Label (D203) -------------------------------------------------------

    def crop_line(info, conn) -> str:
        """The strip's line for Crop on the phone: how many kept stills are looked at through a crop."""
        try:
            n = len(crops.for_files(info["folder"], label.frames_to_label(conn)))
        except ValueError:
            return "–"
        return f"{n:,} cropped" if n else "whole"

    def still_path(info, conn, file: str):
        row = conn.execute("SELECT status FROM frames WHERE file = ?", (file,)).fetchone()
        ok = extract.FRAME_NAME.match(file) and row and row[0] in review.SHOWN_ALL
        path = extract.home(info["folder"], row[0]) / file if ok else None
        return path if path is not None and path.is_file() else None

    @app.get("/p/{name}/annotate/crop", response_class=HTMLResponse)
    def annotate_crop(request: Request, name: str, f: str = "", saved: str = "", error: str = ""):
        """Nick, 2026-12-21 (phone test): crop before Label, one still or the same crop on many; the part left out
        greyed; back and next on the page. The phone app's step only: the laptop keeps its five steps."""
        if not mobile.is_mobile(request):
            return RedirectResponse(url(name, "label"), status_code=303)

        def work(cfg, info, conn):
            stills = label.frames_to_label(conn, info["folder"])
            page = strip(info, conn, "review")
            for st in page["steps"]:
                st["on"] = False
            ctx = {"cfg": cfg, "info": info, **page, "crop_on": True,
                   "error": error, "saved": saved, "stills": len(stills), "file": "",
                   "next": {"title": "Label", "href": url(name, "label")}}
            if stills:
                file = f if f in stills else stills[0]
                i = stills.index(file)
                path = still_path(info, conn, file)
                if path is None:
                    return PlainTextResponse(f"The file of still {file} is missing.", status_code=404)
                try:
                    box = crops.for_files(info["folder"], [file]).get(file) or crops.WHOLE
                except ValueError as e:
                    return PlainTextResponse(str(e), status_code=503)
                w, h = images.upright_size(path)
                side = max(w, h)
                x, y = (w - side) // 2, (h - side) // 2
                ctx.update(file=file, i=i, w=w, h=h, box=crops.pixels(box, w, h), view=(x, y, x + side, y + side),
                           cropped=box != crops.WHOLE, prev=stills[i - 1] if i else "",
                           after=stills[i + 1] if i + 1 < len(stills) else "")
            return templates.TemplateResponse(request, "annotate_crop.html", ctx,
                                              headers={"Cache-Control": "no-store"})
        return with_project(request, name, work)

    @app.post("/p/{name}/annotate/crop")
    def annotate_crop_save(request: Request, name: str, f: str = Form(...), what: str = Form(...),
                           scope: str = Form("one"), box: str = Form(""), w: int = Form(0), h: int = Form(0)):
        """what = save (`box` in pixels of the w x h picture) or whole; scope = one (this still) or all (every kept
        still). Back on the same still, marked saved."""
        def work(cfg, info, conn):
            stills = label.frames_to_label(conn, info["folder"])
            if f not in stills or what not in ("save", "whole") or scope not in ("one", "all"):
                return RedirectResponse(url(name, "crop"), status_code=303)
            try:
                x = [float(v) for v in box.split(",")] if what == "save" else []
                frac = crops.checked([x[0] / w, x[1] / h, x[2] / w, x[3] / h]) if what == "save" else None
            except (ValueError, IndexError, ZeroDivisionError):
                return RedirectResponse(url(name, "crop", f=f, error="Draw a larger box."), status_code=303)
            try:
                crops.save_stills(info["folder"], stills if scope == "all" else [f], frac)
            except ValueError as e:
                return RedirectResponse(url(name, "crop", f=f, error=str(e)), status_code=303)
            return RedirectResponse(url(name, "crop", f=f, saved="all" if scope == "all" else "1"), status_code=303)
        return with_project(request, name, work)

    @app.get("/p/{name}/annotate/crop/pic/{file}")
    def annotate_crop_picture(request: Request, name: str, file: str, full: int = 0, s: int = 360):
        """A kept still as the phone shows it (D203): inside its crop, or whole with the rest greyed (full=1)."""
        def work(cfg, info, conn):
            path = still_path(info, conn, file)
            if path is None:
                return PlainTextResponse("not found", status_code=404)
            try:
                box = crops.for_files(info["folder"], [file]).get(file)
            except ValueError:
                box = None
            data = crops.picture(info["folder"], path, box, bool(full), min(1600, max(96, s)))
            return Response(data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})
        return with_project(request, name, work)

    @app.get("/p/{name}/annotate/label/status")
    def annotate_label_status(request: Request, name: str):
        """The running line, asked every 2 s by the page instead of reloading it (the flicker Nick saw)."""
        def work(cfg, info, conn):
            return JSONResponse(label_progress(cfg, info) or {}, headers={"Cache-Control": "no-store"})
        return with_project(request, name, work)

    @app.get("/p/{name}/annotate/label", response_class=HTMLResponse)
    def annotate_label(request: Request, name: str, i: int = 0, error: str = ""):
        def work(cfg, info, conn):
            try:
                cfg_cls = classes.ensure(info["folder"])
                class_list, problem = cfg_cls["classes"], ""
            except classes.ClassesError as e:
                class_list, problem = [], "; ".join(m for _, m in e.errors)
            sources.adopt(info["folder"], conn)
            stills = label_stills(info, conn)
            i_ = max(0, min(i, len(stills) - 1)) if stills else 0
            cur = stills[i_] if stills else None
            data = owl_stills.read(info["folder"], cur["file"]) if cur else None
            crop = None   # D204, phone only (Nick, 2026-12-21: "when I open label I expected to only see the cropped image")
            if cur and mobile.is_mobile(request):
                try:
                    crop = crops.for_files(info["folder"], [cur["file"]]).get(cur["file"])
                except ValueError:
                    crop = None
            if data and crop:      # boxes from a look at the whole picture before the crop: only those inside count
                data = {**data, "boxes": [b for b in data["boxes"]
                                          if crop[0] <= (b[2][0] + b[2][2]) / 2 <= crop[2]
                                          and crop[1] <= (b[2][1] + b[2][3]) / 2 <= crop[3]]}
            found = owl_stills.found(data, class_list)
            rows = [{"id": c["id"], "name": c["name"], "kind": c["kind"], "prompts": c["prompts"],
                     "colour": classes.colour(c["id"], class_list), "group": c.get("sam_group") or "",
                     "seg_as": c.get("seg_as") or "",
                     "min": f"{float(c.get('min_score', classes.MIN_SCORE)):.2f}",
                     "found": str(found.get(c["id"])) if data and found.get(c["id"]) else "–"} for c in class_list]
            mins = owl_stills.prompt_min(class_list)
            owner = {}
            for c in class_list:
                for p in c["prompts"]:
                    owner.setdefault(p, c)
            boxes = [{"id": owner[b[0]]["id"], "tag": f"{owner[b[0]]['name']} {b[1]:.2f}",
                      "colour": classes.colour(owner[b[0]]["id"], class_list),
                      "l": round(b[2][0] * 100, 2), "t": round(b[2][1] * 100, 2),
                      "w": round((b[2][2] - b[2][0]) * 100, 2), "h": round((b[2][3] - b[2][1]) * 100, 2)}
                     for b in owl_stills.kept_boxes(data, class_list) if b[0] in owner and b[1] >= mins[b[0]]]
            masked = bool(cur) and bool(label.labeled_frames(info["folder"], [cur["file"]]))
            ratio = still_ratio(info["folder"], cur["file"]) if cur else ""
            view = None          # the phone shows the crop: the picture's place and size in it, in % (D203)
            if crop and ratio:
                w_, h_ = (int(v) for v in ratio.split(" / "))
                cw, ch = crop[2] - crop[0], crop[3] - crop[1]
                view = {"ratio": f"{round(cw * w_)} / {round(ch * h_)}", "w": round(100 / cw, 3),
                        "h": round(100 / ch, 3), "l": round(-crop[0] / cw * 100, 3), "t": round(-crop[1] / ch * 100, 3),
                        "box": [round(v * 100, 3) for v in crop]}
            job = label_job(cfg, info)
            sets = class_sets.list_sets(cfg.data_dir)
            folds = label_folds(info, conn, stills, i_)
            return templates.TemplateResponse(request, "annotate_label.html", {
                "cfg": cfg, "info": info, **strip(info, conn, "label"), "rows": sorted(rows, key=lambda r: r["id"]), "file_rows": rows, "boxes": boxes,
                "stills": stills, "i": i_, "cur": cur, "folds": folds,
                "masked": masked, "ratio": ratio, "view": view, "sets": sets, "set": class_sets.current(info["folder"]),
                "est": {"one": owl_stills.time_text(owl_stills.seconds(1, False)),
                        "one_sam": owl_stills.time_text(owl_stills.seconds(1, True)),
                        "all": owl_stills.time_text(owl_stills.seconds(len(stills), False)),
                        "all_sam": owl_stills.time_text(owl_stills.seconds(len(stills), True))},
                "running": (label_progress(cfg, info) or {}).get("text", "") if job else "",
                "pct": (label_progress(cfg, info) or {}).get("pct", 0) if job else 0, "error": error or problem,
                "next": {"title": "Clean up", "href": url(name, "cleanup")}})
        return with_project(request, name, work)

    @app.post("/p/{name}/annotate/label/classes")
    async def annotate_label_classes(request: Request, name: str):
        """The classes table: the whole list as the page now shows it ({"classes": [...]}); a class with no id is new and
        gets the next id no class or SAM result has used (D6) and the next brand colour not in use. Saved with the
        usual checks (classes.form_save); the answer is {"error": one line} or {}."""
        body = await request.json()

        def work(cfg, info, conn):
            cur = classes.ensure(info["folder"])
            rows = body.get("classes") if isinstance(body, dict) else None
            if not isinstance(rows, list):
                return JSONResponse({"error": "Reload the page."}, status_code=400)
            used = set(classes.used_ids(info["folder"])) | {c["id"] for c in cur["classes"]}
            used |= {c.get("id") for c in rows if isinstance(c, dict) and isinstance(c.get("id"), int)}
            # nor the starting list's ids (urchin types a set leaves out keep theirs: Reef Check simplified's note)
            used |= {c["id"] for c in classes.parse(classes.DEFAULT_FILE.read_text())["classes"]}
            taken = {str(c.get("colour", "")).lower() for c in rows if isinstance(c, dict)}
            taken |= {classes.colour(c["id"], []).lower() for c in rows    # QC PR 321: palette colours by id too
                      if isinstance(c, dict) and isinstance(c.get("id"), int) and not c.get("colour")}
            out = []
            for c in rows:
                if not isinstance(c, dict):
                    return JSONResponse({"error": "Reload the page."}, status_code=400)
                c = {k: v for k, v in c.items() if k in classes.CLASS_KEYS and v not in (None, "")}
                if "id" not in c:
                    c["id"] = max(used | {0}) + 1
                    used.add(c["id"])
                    c.setdefault("kind", "object")
                    c.setdefault("prompts", [str(c.get("name", "")).strip()])
                    c["colour"] = next((x for x in classes.BRAND if x.lower() not in taken), classes.BRAND[0])
                    taken.add(c["colour"].lower())
                out.append(c)
            errors = classes.form_save(info["folder"], {"settings": cur["settings"], "classes": out})
            return JSONResponse({"error": errors[0]["msg"]} if errors else {})
        return with_project(request, name, work)

    @app.post("/p/{name}/annotate/label/set")
    def annotate_label_set(request: Request, name: str, set_name: str = Form(""), save: str = Form("")):
        """Class set: choosing one loads it (refused once the project has SAM results, D125a); Save as set saves the
        project's classes under the name typed (a saved set of that name is replaced)."""
        def work(cfg, info, conn):
            try:
                if save:
                    class_sets.save_set(cfg.data_dir, info["folder"], set_name.strip())
                    class_sets.remember(info["folder"], set_name.strip())
                else:
                    class_sets.load_set(cfg.data_dir, info["folder"], set_name)
            except class_sets.SetError as e:
                return RedirectResponse(url(name, "label", error=str(e)), status_code=303)
            except classes.ClassesError as e:
                return RedirectResponse(url(name, "label", error="; ".join(m for _, m in e.errors)), status_code=303)
            return RedirectResponse(url(name, "label"), status_code=303)
        return with_project(request, name, work)

    @app.post("/p/{name}/annotate/label/run")
    def annotate_label_run(request: Request, name: str, mode: str = Form("image"), i: int = Form(0),
                           sam: str = Form("")):
        """Label image / Label all: OWL on the stills (every class's prompts), then SAM when "Segment with SAM" is
        ticked (the SAM job, OWL's boxes as its prompts)."""
        def work(cfg, info, conn):
            stills = label_stills(info, conn)
            files = [s["file"] for s in stills] if mode == "all" else [stills[i]["file"]] if 0 <= i < len(stills) else []
            back = url(name, "label", i=i) if mode != "all" else url(name, "label", i=i)
            if label_job(cfg, info):
                return RedirectResponse(back, status_code=303)
            try:
                cls = classes.ensure(info["folder"])
                p = owl_stills.job_params(info["folder"], files, owl_stills.prompts_of(cls["classes"]))
            except (ValueError, classes.ClassesError) as e:
                msg = "; ".join(m for _, m in e.errors) if isinstance(e, classes.ClassesError) else str(e)
                return RedirectResponse(url(name, "label", i=i, error=msg), status_code=303)
            jc = jobctl(cfg)
            jc.submit("owl_stills", p, project=str(info["folder"]))
            if sam:
                # QC PR 321: SAM refuses to start on a still OWL has not boxed (a paused or failed OWL job ahead of it)
                jc.submit("sam", {**label.job_params(info["folder"], files), "owl_first": True, "sort": True},
                          project=str(info["folder"]))
                if mode == "all" and look.installed():       # D250: then Review can ask in groups that look alike
                    jc.submit("look", look.job_params(info["folder"], files), project=str(info["folder"]))
                    class_map.submit(jc, info["folder"])      # D251
            return RedirectResponse(back, status_code=303)
        return with_project(request, name, work)

    # --- Step 4: Clean up (D184) -------------------------------------------------------------------------------------

    def cleanup_files(info, conn) -> list[str]:
        return [s["file"] for s in label_stills(info, conn)]

    def cleanup_job(cfg, info) -> dict | None:
        return next((j for j in jobs_of(cfg, info) if j["kind"] == "cleanup"
                     and j["state"] in (*ACTIVE, "paused")), None)

    def running_text(job: dict, masks: int, n_judge: int) -> str:
        """"12 of 46 · ~1 min" (UI review PR 323): the job's own time left, else the estimate for what is left."""
        if job.get("eta_s"):
            return progress_text(job)
        done, total = job.get("done") or 0, job.get("total") or 0
        left = cleanup.seconds(masks, n_judge, bool((job.get("params") or {}).get("precheck")))
        left *= (total - done) / total if total else 1
        return (f"{done} of {total} · " if total else "") + owl_stills.time_text(left)

    def cleanup_page(request, cfg, info, conn, template: str, **more):
        """A Clean up page or one of its screens: the strip and the step's own numbers."""
        page = strip(info, conn, "cleanup")
        s = cleanup_counts(info, conn, class_list_of(info))
        page["sub"] = f"{s['masks']:,} masks"
        return templates.TemplateResponse(request, template, {"cfg": cfg, "info": info, **page, "s": s, **more})

    def class_list_of(info) -> list[dict]:
        cls = classes.read(info["folder"])["data"]
        return cls["classes"] if cls else []

    def group_text(info, conn) -> str:
        """"280 groups": the look-alike groups with a mask still to check (D250); "" before there are any."""
        if not look.saved(info["folder"]):
            return ""
        left = {(m["file"], m["mask"]) for m in spotcheck.masks(info["folder"], conn, cleanup_files(info, conn), class_list_of(info))[0]
                if m["kind"] == "to_check"}
        done, total = look.count(info["folder"], left)
        return f"{total - done:,} group{'' if total - done == 1 else 's'}" if total > done else ""

    def fix_count(info, conn) -> int:
        return len(phone.to_fix(info["folder"], conn)) + len(spotcheck.to_fix(info["folder"], conn, cleanup_files(info, conn)))

    @app.get("/p/{name}/annotate/cleanup", response_class=HTMLResponse)
    def annotate_cleanup(request: Request, name: str, error: str = "", note: str = ""):
        """D215 (Nick approved the page 2026-12-29): Masks = Approved + Suggested + To check, Blank scenes, the classes."""
        def work(cfg, info, conn):
            sources.adopt(info["folder"], conn)
            job, alike = cleanup_job(cfg, info), look.waits(jobctl(cfg), info["folder"])
            running = running_text(job, 0, 0) if job else ""
            grouping = ""          # Review waits for this job (a project's first one takes minutes): said where its button is
            if alike and not job and not label_job(cfg, info):     # while those run, look.start lets Review go on
                left = sum(map(len, look.todo(info["folder"], conn, alike["params"]["files"]).values()))
                grouping = owl_stills.time_text(alike.get("eta_s") or look.seconds(left))
            problem = phone_server.ensure(cfg.data_dir, jobctl(cfg))      # the phone review's own listener (D185)
            tok = phone.token(info["folder"])
            return cleanup_page(request, cfg, info, conn, "annotate_cleanup.html", error=error, note=note,
                                running=running, grouping=grouping, cm=map_view(request, cfg, info), groups=group_text(info, conn), fix=fix_count(info, conn),
                                fix_mac=len(spotcheck.to_fix(info["folder"], conn, cleanup_files(info, conn))),
                                phone={"problem": problem, "path": f"/m/{tok}"},      # D201: the phone app's own link
                                next={"title": "Dataset", "href": url(name, "dataset")})
        return with_project(request, name, work)

    @app.get("/p/{name}/annotate/cleanup/review", response_class=HTMLResponse)
    def annotate_cleanup_review(request: Request, name: str):
        """Review on the laptop: the phone link and its code, Review here, and Fix."""
        def work(cfg, info, conn):
            problem = phone_server.ensure(cfg.data_dir, jobctl(cfg))
            link = f"http://{phone_server.host()}:{phone_server.PORT}/m/{phone.token(info['folder'])}"
            return cleanup_page(request, cfg, info, conn, "annotate_cleanup_review.html", next=None, look=True,
                                phone={"link": link, "qr": phone.qr_svg(link), "problem": problem},
                                review_href=f"/p/{name}/labels", fix=fix_count(info, conn))
        return with_project(request, name, work)

    def pairs_of(values) -> list[tuple[str, int]]:
        """"<mask id>:<still>" as the phone's cards send them."""
        out = []
        for v in values:
            m, _, f = str(v).partition(":")
            if m.isdigit() and f:
                out.append((f, int(m)))
        return out

    @app.post("/p/{name}/annotate/cleanup/look")
    def annotate_look(request: Request, name: str, go: str = Form("review"), first: str = Form(""), c: str = Form("")):
        """Review or Spot check pressed (D250): suggested masks that look like another class go to To check, then the
        screen; or Clean up again while a job makes the look-alike vectors first."""
        def work(cfg, info, conn):
            wait = look.start(info["folder"], conn, cleanup_files(info, conn), class_list_of(info), jobctl(cfg), go != "spot")
            for x in pairs_of([first]):                   # "Review group" on the class map
                look.put_first(info["folder"], x)
            return RedirectResponse(url(name, "cleanup" + ("" if wait else "/spot" if go == "spot" else "/groups"), **({"c": c} if c and not wait and go != "spot" else {})), status_code=303)
        return with_project(request, name, work)

    # --- The class map (D251), on Clean up and Dataset

    def map_view(request, cfg, info) -> dict:
        """What the page needs to show the map: {"src": its address, "there", "making", "can": Make map would do something}."""
        jobs = jobctl(cfg)
        making = class_map.active(jobs, info["folder"])
        return {"src": f"{mobile.base(request)}/p/{info['name']}/annotate/cleanup/map", "there": class_map.read(info["folder"]) is not None,
                "making": bool(making), "behind": bool(making) and class_map.behind(jobs, making), "can": not making and (look.installed() or bool(len(look.store(info["folder"]).e)))}

    @app.get("/p/{name}/annotate/cleanup/map")
    def annotate_map(request: Request, name: str, approved: int = 0):
        def work(cfg, info, conn):
            got = class_map.points(info["folder"], conn, cleanup_files(info, conn), class_list_of(info), bool(approved))
            return Response(json.dumps(got, separators=(",", ":")), media_type="application/json", headers={"Cache-Control": "no-store"})
        return with_project(request, name, work)

    @app.post("/p/{name}/annotate/cleanup/map/make")
    def annotate_map_make(request: Request, name: str, back: str = Form("")):
        def work(cfg, info, conn):
            if label_job(cfg, info) or cleanup_job(cfg, info):
                return RedirectResponse(url(name, "cleanup", error="Wait for the running job."), status_code=303)
            class_map.make(info["folder"], conn, cleanup_files(info, conn), jobctl(cfg))
            return RedirectResponse(url(name, "dataset", view="map") if back == "dataset" else url(name, "cleanup"), status_code=303)
        return with_project(request, name, work)

    def map_box(request, info, conn, file: str, mask: int, edit: bool = False, error: str = ""):
        x = class_map.one(info["folder"], conn, cleanup_files(info, conn), class_list_of(info), file, mask)
        if x is None:
            return PlainTextResponse("Not found.", status_code=404)
        phone_app = mobile.is_mobile(request)
        base = mobile.base(request) + f"/p/{info['name']}/annotate/cleanup"
        return templates.TemplateResponse(request, "_class_map_box.html", {
            "x": x, "src": base, "edit": edit, "error": error, "back": base if phone_app else "",
            "review": f"/m/{phone.token(info['folder'])}/look" if phone_app else f"{base}/look"}, headers={"Cache-Control": "no-store"})

    @app.get("/p/{name}/annotate/cleanup/map/mask", response_class=HTMLResponse)
    def annotate_map_mask(request: Request, name: str, f: str, m: int):
        """The box under the map: the mask that was tapped, and Edit with the review's answers."""
        return with_project(request, name, lambda cfg, info, conn: map_box(request, info, conn, f, m))

    @app.post("/p/{name}/annotate/cleanup/map/mask", response_class=HTMLResponse)
    def annotate_map_edit(request: Request, name: str, f: str = Form(...), m: int = Form(...), what: str = Form(...)):
        def work(cfg, info, conn):
            error = ""
            if f not in cleanup_files(info, conn):
                return PlainTextResponse("Not found.", status_code=404)
            if cleanup_job(cfg, info) or label_job(cfg, info):       # its masks would change under the answer
                error = "Wait for the running job."
            elif what == "undo":
                with phone.saving(info["folder"]):
                    last = phone.newest(info["folder"])
                    if not last or (last["file"], last["mask"]) != (f, m) or last.get("group") or not phone.undo(conn, info["folder"]):
                        error = "Something changed since. Nothing was undone."
            else:
                try:
                    with phone.saving(info["folder"]):
                        phone.edit(conn, info["folder"], f, m, what)
                except ValueError as e:              # ReviewError: a removed mask or class
                    error = str(e)
            return map_box(request, info, conn, f, m, edit=True, error=error)
        return with_project(request, name, work)

    @app.get("/p/{name}/annotate/cleanup/groups", response_class=HTMLResponse)
    def annotate_groups(request: Request, name: str, was: str = "", of: str = "", c: str = ""):
        """Review on the laptop (D250): the same cards and answers as on the phone."""
        def work(cfg, info, conn):
            r = phone.review(info["folder"], conn, cleanup_files(info, conn), class_list_of(info), c, of)
            if not r["card"]:
                return RedirectResponse(url(name, "cleanup"), status_code=303)
            phone_server.warm(info["folder"], [x["file"] for c in r["coming"][1:3] for x in c["masks"]])
            return cleanup_page(request, cfg, info, conn, "annotate_groups.html", next=None, look=True, was=phone.filled(r["card"], was, of), **r)
        return with_project(request, name, work)

    @app.post("/p/{name}/annotate/cleanup/groups")
    async def annotate_groups_answer(request: Request, name: str):
        form = await request.form()

        def work(cfg, info, conn):
            try:
                with phone.saving(info["folder"]):
                    phone.act(conn, info["folder"], phone.queue(info["folder"], conn, cleanup_files(info, conn)), str(form.get("what") or ""),
                              pairs_of(form.getlist("every")), pairs_of(form.getlist("m")), bool(form.get("again")))
            except ValueError:          # ReviewError: a removed mask or class; the next card is shown
                pass
            only = str(form.get("c") or "")
            return RedirectResponse(url(name, "cleanup/groups", **({"c": only} if only else {})), status_code=303)
        return await run_in_threadpool(with_project, request, name, work)

    @app.get("/p/{name}/annotate/cleanup/groups/undo")
    def annotate_groups_undo_reloaded(name: str):           # D252: the button's address, reloaded
        return RedirectResponse(url(name, "cleanup/groups"), status_code=303)

    @app.post("/p/{name}/annotate/cleanup/groups/undo")
    def annotate_groups_undo(request: Request, name: str, c: str = Form("")):
        def work(cfg, info, conn):
            with phone.saving(info["folder"]):
                was, of = phone.chosen(info["folder"], class_list_of(info))
                back = phone.undo(conn, info["folder"])
            only = phone.still_only(info["folder"], c, of, class_list_of(info)) if back else c
            return RedirectResponse(url(name, "cleanup/groups", **({"c": only} if only else {}), **({"was": was, "of": of} if back and was else {})), status_code=303)
        return with_project(request, name, work)

    @app.get("/p/{name}/annotate/cleanup/spot", response_class=HTMLResponse)
    def annotate_spot(request: Request, name: str, c: str = "", error: str = ""):
        def work(cfg, info, conn):
            of = spotcheck.suggested(spotcheck.masks(info["folder"], conn, cleanup_files(info, conn),
                                                     class_list_of(info))[0])
            if not of:
                return RedirectResponse(url(name, "cleanup"), status_code=303)
            cur = c if c in of else next(iter(of))
            return cleanup_page(request, cfg, info, conn, "annotate_spot.html", next=None, look=True, error=error, cur=cur,
                                names=list(of), total=len(of[cur]), shown=spotcheck.sample(cur, of[cur]))
        return with_project(request, name, work)

    @app.post("/p/{name}/annotate/cleanup/spot")
    async def annotate_spot_done(request: Request, name: str):
        form = await request.form()
        cur, shown, wrong = str(form.get("c") or ""), pairs_of(form.getlist("shown")), pairs_of(form.getlist("wrong"))

        def work(cfg, info, conn):
            if cleanup_job(cfg, info) or label_job(cfg, info):       # their masks would change under the sample
                return RedirectResponse(url(name, "cleanup/spot", c=cur, error="Wait for the running job."), status_code=303)
            try:
                with phone.saving(info["folder"]):
                    got = spotcheck.finish(conn, info["folder"], cleanup_files(info, conn), class_list_of(info), cur, shown, wrong)
            except ValueError as e:
                return RedirectResponse(url(name, "cleanup/spot", c=cur, error=str(e)), status_code=303)
            note = f"{cur}: {got['wrong']} wrong of {len(shown)}. " + (
                "The rest approved." if got["passed"] else f"{got['rest']:,} moved to To check." if got["rest"] else "")
            return RedirectResponse(url(name, "cleanup", note=note.strip()), status_code=303)
        return await run_in_threadpool(with_project, request, name, work)

    @app.get("/p/{name}/annotate/cleanup/blank", response_class=HTMLResponse)
    def annotate_blank(request: Request, name: str):
        def work(cfg, info, conn):
            left = spotcheck.blank_left(info["folder"], conn, cleanup_files(info, conn), class_list_of(info))
            if not left:
                return RedirectResponse(url(name, "cleanup"), status_code=303)
            return cleanup_page(request, cfg, info, conn, "annotate_blank.html", next=None, look=True, shown=left)
        return with_project(request, name, work)

    @app.post("/p/{name}/annotate/cleanup/blank")
    async def annotate_blank_done(request: Request, name: str):
        form = await request.form()
        shown, wrong = [str(x) for x in form.getlist("shown")], [str(x) for x in form.getlist("wrong")]

        def work(cfg, info, conn):
            spotcheck.finish_blank(info["folder"], conn, cleanup_files(info, conn), class_list_of(info), shown, wrong)
            return RedirectResponse(url(name, "cleanup"), status_code=303)
        return await run_in_threadpool(with_project, request, name, work)

    # --- Add missing (D242): the phone's own screen of Clean up; the laptop has "+ Object" on its label page

    @app.get("/p/{name}/annotate/missing", response_class=HTMLResponse)
    def annotate_missing(request: Request, name: str, f: str = "", c: int = 0):
        if not mobile.is_mobile(request):
            return RedirectResponse(f"/p/{name}/labels", status_code=303)

        def work(cfg, info, conn):
            stills, class_list = cleanup_files(info, conn), class_list_of(info)
            kinds = [k for k in class_list if k.get("kind", "object") == "object"]
            if not stills or not kinds:
                return RedirectResponse(url(name, "cleanup"), status_code=303)
            file = f if f in stills else stills[0]
            path = still_path(info, conn, file)
            if path is None:
                return PlainTextResponse(f"The file of still {file} is missing.", status_code=404)
            w, h = images.upright_size(path)
            most = {x["name"]: x["masks"] for x in cleanup_counts(info, conn, class_list)["classes"]}
            cid = c if c in [k["id"] for k in kinds] else max(kinds, key=lambda k: most.get(k["name"], 0))["id"]
            i = stills.index(file)
            return cleanup_page(request, cfg, info, conn, "annotate_missing.html", next=None, look=True, file=file, i=i,
                                stills=len(stills), w=w, h=h, kinds=kinds, cid=cid,
                                before=stills[i - 1] if i else "", after=stills[i + 1] if i + 1 < len(stills) else "",
                                got=missing.still(info["folder"], conn, jobctl(cfg), file, class_list))
        return with_project(request, name, work)

    @app.get("/p/{name}/annotate/missing/still")
    def annotate_missing_still(request: Request, name: str, f: str):
        def work(cfg, info, conn):
            if f not in cleanup_files(info, conn):
                return JSONResponse({"error": "That still is gone. Reload the page."}, 404)
            return JSONResponse(missing.still(info["folder"], conn, jobctl(cfg), f, class_list_of(info)),
                                headers={"Cache-Control": "no-store"})
        return with_project(request, name, work)

    @app.post("/p/{name}/annotate/missing/act")
    async def annotate_missing_act(request: Request, name: str):
        """JSON {file, what: "add" (box, class_id or null = leave out) | "remove" (id) | "send"}; answers the still anew."""
        try:
            body = await request.json()
        except ValueError:
            body = None

        def work(cfg, info, conn):
            jc, folder, class_list = jobctl(cfg), info["folder"], class_list_of(info)
            file = body.get("file") if isinstance(body, dict) else None
            if not isinstance(file, str) or file not in cleanup_files(info, conn):
                return JSONResponse({"error": "That still is gone. Reload the page."}, 400)
            try:
                if body.get("what") == "add":
                    box, cid = body.get("box"), body.get("class_id")
                    if not isinstance(box, list) or len(box) != 4 or not all(type(v) is int for v in box) or \
                            cid is not None and (type(cid) is not int or cid not in [k["id"] for k in class_list if k.get("kind", "object") == "object"]):
                        raise ValueError("Reload the page.")
                    path = still_path(info, conn, file)
                    if path is None:
                        raise ValueError("The file of this still is missing.")
                    missing.add(folder, file, box, cid, *images.upright_size(path),
                                [b for b in missing.still(folder, conn, jc, file, class_list)["boxes"] if b["state"] == "none"])
                elif body.get("what") == "remove":
                    missing.remove(folder, conn, jc, file, str(body.get("id")))
                elif body.get("what") == "send":
                    missing.send(folder, conn, jc, file)
                else:
                    raise ValueError("Reload the page.")
            except (ValueError, label.LabelError, review_state.ReviewError) as e:
                return JSONResponse({"error": str(e)}, 400)
            return JSONResponse(missing.still(folder, conn, jc, file, class_list))
        return await run_in_threadpool(with_project, request, name, work)

    @app.get("/p/{name}/annotate/missing/new", response_class=HTMLResponse)
    def annotate_missing_new(request: Request, name: str):
        """SAM's new outlines, all together: the wrong ones are tapped."""
        if not mobile.is_mobile(request):
            return RedirectResponse(f"/p/{name}/labels", status_code=303)

        def work(cfg, info, conn):
            t = missing.tally(info["folder"], conn, jobctl(cfg))
            if not t["check"] and not t["wait"]:
                if t["again"]:
                    missing.back(info["folder"], t["again"][0])
                    return RedirectResponse(url(name, "missing", f=t["again"][0]), status_code=303)
                return RedirectResponse(url(name, "cleanup"), status_code=303)
            names = {}
            for m in spotcheck.masks(info["folder"], conn, sorted({f for f, _ in t["check"]}), class_list_of(info))[0]:
                names[(m["file"], m["mask"])] = m["name"]
            return cleanup_page(request, cfg, info, conn, "annotate_missing_new.html", next=None, look=True, wait=t["wait"],
                                shown=[(f, m, names.get((f, m), "")) for f, m in t["check"]])
        return with_project(request, name, work)

    @app.post("/p/{name}/annotate/missing/new")
    async def annotate_missing_checked(request: Request, name: str):
        form = await request.form()
        shown, wrong = pairs_of(form.getlist("shown")), pairs_of(form.getlist("wrong"))

        def work(cfg, info, conn):
            missing.checked(info["folder"], conn, shown, wrong)
            return RedirectResponse(url(name, "missing/new"), status_code=303)       # which goes on from there
        return await run_in_threadpool(with_project, request, name, work)

    @app.get("/p/{name}/annotate/cleanup/crop/{file}/{mask}.jpg")
    def annotate_cleanup_crop(request: Request, name: str, file: str, mask: int, c: str = "", s: int = 260,
                              wide: int = 0, o: int = 0):
        """A square of the spot check or a group: the mask in its class's color (`c` = the class or the color), as the
        phone review's cards draw it."""
        def work(cfg, info, conn):
            from app.sam import results
            if not results.raw_path(info["folder"], file).is_file():
                return PlainTextResponse("Not found.", status_code=404)
            colour = c if re.fullmatch(r"#[0-9a-fA-F]{6}", c) else next(
                (classes.colour(x["id"], class_list_of(info)) for x in class_list_of(info) if c in (x["name"], x.get("sam_group"))), "#e0218a")
            try:
                return Response(phone.closeup(info["folder"], file, mask, colour, min(720, max(96, s)),
                                              phone_server.FIX_MARGIN if wide else 0.75, tint=not o), media_type="image/jpeg",
                                headers={"Cache-Control": "no-store"})
            except (FileNotFoundError, OSError, ValueError):
                return PlainTextResponse("Not found.", status_code=404)
        return with_project(request, name, work)

    @app.post("/p/{name}/annotate/cleanup/run")
    def annotate_cleanup_run(request: Request, name: str, precheck: str = Form("")):
        """Clean up: the rules on every kept still with masks (seconds); with Pre-check ticked, Gemma's yes / no on the
        masks the rules leave to it (hours on a big set, so never without the tick, Nick 2026-12-15)."""
        def work(cfg, info, conn):
            if cleanup_job(cfg, info):
                return RedirectResponse(url(name, "cleanup"), status_code=303)
            if label_job(cfg, info):   # QC PR 323: SAM's later masks would sit unsorted
                return RedirectResponse(url(name, "cleanup", error="Wait for Label to finish."), status_code=303)
            all_ = cleanup_files(info, conn)
            have = {f for f, _ in label.labeled_frames(info["folder"], all_)}
            files = [f for f in all_ if f in have]
            try:
                p = cleanup.job_params(info["folder"], files, bool(precheck))
                cleanup.build_job(p)    # refuse here, on the page, when Pre-check's model is not running
            except (ValueError, label.LabelError) as e:
                return RedirectResponse(url(name, "cleanup", error=str(e)), status_code=303)
            jobctl(cfg).submit("cleanup", p, project=str(info["folder"]))
            phone.new_token(info["folder"])      # UI review PR 324: each clean-up gives a new phone link
            return RedirectResponse(url(name, "cleanup"), status_code=303)
        return with_project(request, name, work)

    # --- Step 5: Dataset (D189) ---------------------------------------------------------------------------------------

    def dataset_job(cfg, info) -> dict | None:
        return next((j for j in jobs_of(cfg, info) if j["kind"] == "dataset" and j["state"] in ACTIVE), None)

    @app.get("/p/{name}/annotate/dataset", response_class=HTMLResponse)
    def annotate_dataset(request: Request, name: str, error: str = "", new: int = 0, view: str = ""):
        """D216 (Nick approved the page 2026-12-29): the name, Create dataset, and which videos train, validate and test.
        D244: stills of another project's dataset lead to its next version first; new=1 is the page above."""
        def work(cfg, info, conn):
            sources.adopt(info["folder"], conn)
            bad, bench = "", ""
            try:
                v = split.view(info["folder"], conn, cleanup_files(info, conn), class_list_of(info))
                bench = benchmark.note(cfg.data_dir)
            except benchmark.BenchmarkError as e:   # benchmark.json can't be used: nothing to split until it is fixed
                v, bad = {"videos": [], "from": {"a": 70, "b": 90}, "masks": 0, "left": 0, "blank": 0, "seen": ""}, str(e)
            nv = next_version.view(cfg.data_dir, info["folder"], conn, v, class_list_of(info)) if v.get("approved") else None
            job = dataset_job(cfg, info)
            last = max(jobs_of(cfg, info), key=lambda j: j["id"], default={})
            why = (last.get("message") or "") if last.get("kind") == "dataset" and last.get("state") == "error" else ""   # until the next job
            page = strip(info, conn, "dataset")
            page["sub"] = f"{v['masks']:,} masks approved" if not bad else ""
            return templates.TemplateResponse(request, "annotate_dataset.html", {
                "cfg": cfg, "info": info, **page, "cm": map_view(request, cfg, info) if view == "map" else None, "error": bad or error or why, "nv": nv, "new": new, "videos": split.page_data(v), "start": v["from"], "left": v["left"],
                "seen": v["seen"], "note": bench, "blank": v["blank"], "next_id": dataset.next_id(cfg.data_dir), "running": progress_text(job) if job else "",
                "can_run": bool(v["masks"]) and not job and not label_job(cfg, info) and not cleanup_job(cfg, info),
                "next": {"title": "Train", "href": f"/p/{name}/studio/new"}})
        return with_project(request, name, work)

    @app.post("/p/{name}/annotate/dataset/run")
    def annotate_dataset_run(request: Request, name: str, ds_name: str = Form(""), posted: str = Form("", alias="split"), into: str = Form(""), seen: str = Form("")):
        """Create dataset, one job: export the approved masks and freeze them with the page's split and the next ID. A
        call without a split (the flywheel, app/flywheel/round.py; the page always sends one) makes it from every settled
        still, split by dive (D189), with the benchmark's videos in Test. `into` and `seen` (D244): the next version of the
        dataset the page showed."""
        def work(cfg, info, conn):
            if dataset_job(cfg, info):
                return RedirectResponse(url(name, "dataset"), status_code=303)
            if label_job(cfg, info) or cleanup_job(cfg, info):
                return RedirectResponse(url(name, "dataset", error="Wait for Label and Clean up to finish."),
                                        status_code=303)
            files, folder, class_list = cleanup_files(info, conn), info["folder"], class_list_of(info)
            try:
                if into:
                    v = split.view(folder, conn, files, class_list)
                    nv = next_version.view(cfg.data_dir, folder, conn, v, class_list)
                    if nv is None or nv["made"] or (nv["into"], nv["seen"]) != (into, seen):
                        raise ValueError("Something changed since this page was opened. Look again, then press Create.")
                    other, _, number = into.rpartition(":")
                    p = dataset.job_params(folder, sorted(v["approved"]), "", v["approved"],
                                           into={"project": other, "number": int(number), "letter": nv["new"][0], "seen": seen})
                elif posted:
                    v = split.view(folder, conn, files, class_list)
                    placed = split.place(v, posted)
                    p = dataset.job_params(folder, list(placed["files"]), ds_name,
                                           {f: v["approved"][f] for f in placed["files"]}, placed)
                else:
                    benchmark.read(cfg.data_dir)
                    p = dataset.job_params(folder, dataset.included(folder, conn, files, class_list), ds_name)
            except ValueError as e:
                return RedirectResponse(url(name, "dataset", error=str(e), **({"new": 1} if posted and not into else {})), status_code=303)
            jobctl(cfg).submit("dataset", p, project=str(info["folder"]))
            return RedirectResponse(url(name, "dataset"), status_code=303)
        return with_project(request, name, work)

def slice_kind():
    return slice_worker.slice_kind()


def owl_stills_kind():
    return owl_stills.kind()


def cleanup_kind():
    return cleanup.kind()


def dataset_kind():
    return dataset.kind()
