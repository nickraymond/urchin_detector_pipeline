"""Animals in video (D231): Clean up's row, and the review of a clip's animals on the laptop and the phone, as the approved
pictures 2_clean_up, 3_animal, 4_same_as_another and 5_any_missed draw them. The page holds a whole clip and moves from
animal to animal without a reload; every answer is saved as it is given (app/count/review.py)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from fastapi import Form, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse

from app.annotate import cleanup, sources, usefor
from app.count import animals, review
from app.sam import classes, results

WAITING = ("queued", "running", "pausing", "paused")
GONE = JSONResponse({"error": "The masks changed. Reload the page."}, status_code=409)


def register(app, templates, with_project, jobctl, jobs_of, cleanup_page, cleanup_files, class_list_of, every_s,
             progress_text) -> SimpleNamespace:
    seen: dict[str, tuple] = {}

    def look(info, conn) -> tuple[dict, list[dict], list[dict]]:
        """(what was worked out from the masks, kept until they change; the clips to review; the clips to make)."""
        folder, key = Path(info["folder"]), []
        for p in (folder / "sam_raw", folder / cleanup.DIR, folder / "state.sqlite", folder / "state.sqlite-wal", folder / "frames",
                  folder / classes.FILE_NAME, sources.path(folder), usefor.path(folder)):
            try:
                key.append(p.stat().st_mtime_ns)
            except OSError:
                key.append(None)
        got = seen.get(str(folder))
        if not got or got[0] != key:
            want, found = review.needs(folder, conn, cleanup_files(info, conn), class_list_of(info))
            of = dict(conn.execute("SELECT file, video FROM frames WHERE timestamp_ms IS NOT NULL").fetchall()) if found else {}
            mine: dict[str, list] = {}
            for m in found:
                mine.setdefault(of.get(m["file"]), []).append(m)
            got = seen[str(folder)] = (key, {"want": want, "found": found, "of": mine, "listed": class_list_of(info),
                                             "clips": got[1]["clips"] if got else {}})
        made = review.clips(folder) if got[1]["want"] else []
        return got[1], *review.current(got[1]["want"], made, review.answers(folder) if made else [])

    def load(info, conn, base: dict, clip: dict) -> dict:
        """review.load, kept until a mask on the clip's video, one of its stills' files or the class list changes."""
        def made(f):
            try:
                return results.raw_path(info["folder"], f).stat().st_mtime_ns
            except OSError:
                return None
        if clip["id"] not in base.setdefault("fresh", set()):
            mine = base["of"].get(clip["video"], [])
            key = ([(m["file"], m["mask"], m["name"]) for m in mine], [made(f) for f in sorted({m["file"] for m in mine})],
                   base["listed"], clip["times"], bool(base["found"]))
            if base["clips"].get(clip["id"], (None,))[0] != key:
                base["clips"][clip["id"]] = (key, review.load(info["folder"], conn, clip, base["found"], base["listed"]))
            base["fresh"].add(clip["id"])
        return base["clips"][clip["id"]][1]

    def left(info, conn, base, ready) -> list[dict]:
        """The clips with something still to answer."""
        lines = review.answers(info["folder"])
        return [c for c in ready if any(review.open_steps(c, load(info, conn, base, c), lines))]

    def job_of(cfg, info) -> dict | None:
        return next((j for j in jobs_of(cfg, info) if j["kind"] == "animals"), None)      # the newest

    def queue(cfg, info) -> None:
        """Make the clips that are missing, once the jobs before it are done."""
        videos = usefor.read(info["folder"])["videos"].values()
        if not any(m["use"] in review.PARTS or m["use"] == "cut" for m in videos):
            return
        job = job_of(cfg, info)
        if job and job["state"] in ("paused", "interrupted"):
            jobctl(cfg).resume(job["id"])
        elif not job or job["state"] not in WAITING:
            jobctl(cfg).submit("animals", {"folder": str(info["folder"]), "every_s": every_s(info)}, project=str(info["folder"]))

    def row(cfg, info, conn) -> dict | None:
        """Clean up's row: {"n": the animals ("–" until every clip is made), "videos", "open": there is something to review,
        "make": Review makes the clips first, "running", "error"}; None without a labeled video that validates or tests."""
        base, ready, missing = look(info, conn)
        if not base["want"]:
            return None
        job = job_of(cfg, info) or {}
        busy = job.get("state") in ("queued", "running", "pausing")
        todo = bool(left(info, conn, base, ready))
        return {"n": "–" if missing else f"{sum(len(load(info, conn, base, c)['animals']) for c in ready):,}",
                "videos": len({w["video"] for w in base["want"]}), "open": todo, "make": bool(missing) and not todo and not busy,
                "running": progress_text(job) if busy and job["state"] != "queued" else "", "busy": busy,
                "error": (job.get("message") or "") if missing and job.get("state") == "error" else ""}

    def clip_of(info, conn, c: str):
        base, ready, _missing = look(info, conn)
        clip = next((x for x in ready if x["id"] == c), None)
        return (clip, load(info, conn, base, clip)) if clip else (None, None)

    @app.get("/p/{name}/annotate/cleanup/animals", response_class=HTMLResponse)
    def animals_page(request: Request, name: str, c: str = "", a: str = ""):
        def work(cfg, info, conn):
            base, ready, _missing = look(info, conn)
            clip = next((x for x in ready if x["id"] == c), None) or next(iter(left(info, conn, base, ready)), None)
            if clip is None:
                return RedirectResponse(f"/p/{name}/annotate/cleanup", status_code=303)
            data = review.page(clip, load(info, conn, base, clip), review.answers(info["folder"]))
            return cleanup_page(request, cfg, info, conn, "annotate_animals.html", next=None, look=True, data={**data, "at": a})
        return with_project(request, name, work)

    @app.post("/p/{name}/annotate/cleanup/animals/start")
    def animals_start(request: Request, name: str):
        def work(cfg, info, conn):
            queue(cfg, info)
            return RedirectResponse(f"/p/{name}/annotate/cleanup", status_code=303)
        return with_project(request, name, work)

    @app.get("/p/{name}/annotate/cleanup/animals/clip/{c}.mp4")
    def animals_clip(request: Request, name: str, c: str):
        def work(cfg, info, conn):
            if not any(x["id"] == c for x in review.clips(info["folder"])):
                return PlainTextResponse("Not found.", status_code=404)
            return FileResponse(review.home(info["folder"]) / f"{c}.mp4", media_type="video/mp4")      # answers Range: the player seeks
        return with_project(request, name, work)

    @app.get("/p/{name}/annotate/cleanup/animals/near")
    def animals_near(request: Request, name: str, c: str, key: str):
        """"Same as which?": the keys of the animals closest to this one."""
        def work(cfg, info, conn):
            clip, got = clip_of(info, conn, c)
            n = next((i for i, x in enumerate(got["animals"]) if key in x["keys"].values()), None) if clip else None
            if n is None:
                return GONE
            near = animals.nearest(got["animals"], n, got["motions"], tuple(clip["size"]))
            return JSONResponse({"near": [got["animals"][k]["keys"][got["animals"][k]["best"]] for k in near]})
        return with_project(request, name, work)

    @app.post("/p/{name}/annotate/cleanup/animals/answer")
    def animals_answer(request: Request, name: str, c: str = Form(...), key: str = Form(...), what: str = Form(...),
                       as_: str = Form("", alias="as")):
        def work(cfg, info, conn):
            clip, got = clip_of(info, conn, c)
            try:
                review.add(info["folder"], review.answer(got["animals"] if clip else [], c, key, what, as_))
            except ValueError:
                return GONE
            return JSONResponse({})
        return with_project(request, name, work)

    @app.post("/p/{name}/annotate/cleanup/animals/missed")
    def animals_missed(request: Request, name: str, c: str = Form(...), cls: str = Form(""), frame: int = Form(0), x: float = Form(0),
                       y: float = Form(0), drop: str = Form("")):
        """A tapped animal is added; `drop` takes one added before off again."""
        def work(cfg, info, conn):
            clip, got = clip_of(info, conn, c)
            if not clip:
                return GONE
            if drop:
                review.undo(info["folder"], drop)
                return JSONResponse({})
            try:
                line, boxes = review.tap(clip, got, cls, frame, x, y)
            except ValueError:
                return GONE
            return JSONResponse({"id": review.add(info["folder"], line), "name": cls, "boxes": boxes})
        return with_project(request, name, work)

    @app.post("/p/{name}/annotate/cleanup/animals/done")
    def animals_done(request: Request, name: str, c: str = Form(...), cls: str = Form(...)):
        def work(cfg, info, conn):
            clip, got = clip_of(info, conn, c)
            if not clip or cls not in got["names"]:
                return GONE
            review.add(info["folder"], {"clip": c, "what": "done", "class": cls})
            return JSONResponse({})
        return with_project(request, name, work)

    @app.post("/p/{name}/annotate/cleanup/animals/undo")
    def animals_undo(request: Request, name: str):
        """Take back the newest answer; it is what the page shows next."""
        def work(cfg, info, conn):
            return JSONResponse(review.undo(info["folder"]) or {})
        return with_project(request, name, work)

    return SimpleNamespace(row=row, queue=queue)
