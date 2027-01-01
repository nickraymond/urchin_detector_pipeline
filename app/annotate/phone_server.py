"""The phone review's own small web server (D185): a second listener on the local network, separate from the app
(which stays on 127.0.0.1), that answers only /m/<token>/... for the project whose token matches. Started by the app
the first time a Clean up page is shown, once per app process; it never serves any other page, file or project.

Routes: GET /m/<token> (the next mask, or the next grid card, D193), GET /m/<token>/crop/<file>/<mask>.jpg,
POST /m/<token>/answer, POST /m/<token>/card, POST /m/<token>/undo, POST /m/<token>/look (Review pressed, D250), GET /m/<token>/summary (Clean up's numbers, D253); GET and POST /m/<token>/fix and POST
/m/<token>/fix/undo (redraw partly covered masks, D198); GET and POST /m/<token>/area and GET /m/<token>/area.jpg (a
camera's crop, D199).

The phone app (D201): GET and POST /a/<app token>/<path> hand an allowed path of the laptop app to that app in this
process (app/web/mobile.py), so every step of the app works on the phone. Started with the app and kept running while
it runs (no idle stop), so a bookmarked link keeps working away from the laptop."""

from __future__ import annotations

import io
import math
import re
import threading
import time
from pathlib import Path
from urllib.parse import quote, urlencode

from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse, Response
from fastapi.templating import Jinja2Templates
from starlette.exceptions import HTTPException

from app import db, images, project
from app.annotate import crops, look, phone, phone_fix, review_view, spotcheck
from app.web import mobile
from app.sam import classes
from app.stages import extract

PORT = 8941
START = True       # tests: False, so no listener is opened on the network
IDLE_S = 2 * 3600  # QC PR 324: the listener stops after 2 h with no phone request; the next start makes new links
TEMPLATES = Jinja2Templates(directory=Path(__file__).resolve().parents[1] / "web" / "templates")
# the job bar's own words for time left (app/web/server.py "minutes"), so the two say the same (D208)
TEMPLATES.env.globals["minutes"] = lambda s: f"{max(1, math.ceil(s / 60))} min" if s < 5400 else f"{s / 3600:.1f} h"
_state: dict[str, object] = {}   # "data_dir": the folder it serves now; "status": True or why it is not running
_lock = threading.Lock()
_warming = threading.Lock()


FIX_MARGIN = 4.0   # the fix page's picture reaches this far round the mask, so there is room to zoom out and pan


def warm(folder: Path, files: list[str]) -> None:
    """Read the stills of the cards that come next, in the background, so their squares show at once (D206: a card of
    a moving camera spans up to 36 stills, and the first read of a still from the external disk takes about 0.2 s)."""
    if not files or not _warming.acquire(blocking=False):
        return                     # one reader at a time

    def read():
        try:
            for f in dict.fromkeys(files):
                p = extract.find_file(folder, f)
                if p is not None:
                    Path(p).read_bytes()
        except OSError:
            pass                   # the page itself reports a missing still
        finally:
            _warming.release()
    threading.Thread(target=read, daemon=True, name="phone-warm").start()


def make_app(data_dir, jobs=lambda: None, main=lambda: None) -> FastAPI:
    """`data_dir`: the data folder, or a function giving it (the running server follows the app's config). `jobs`: a
    function giving the app's JobControl, which runs SAM for the fix page; with None there is no fix page. `main`: a
    function giving the laptop app, which the phone app's pages come from (D201); with None there is no phone app."""
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    where = data_dir if callable(data_dir) else (lambda: Path(data_dir))

    @app.exception_handler(HTTPException)
    def no_page(request: Request, e: HTTPException):
        """D252: the address of a button, opened or reloaded, goes to the page the button is on."""
        m = re.fullmatch(r"/m/([^/]+)/(fix/)?[a-z]+", request.url.path)
        if e.status_code == 405 and request.method == "GET" and m:
            return RedirectResponse(f"/m/{m[1]}" + ("/fix" if m[2] else ""), status_code=303)
        return PlainTextResponse("Not found." if e.status_code == 404 else str(e.detail), status_code=e.status_code)

    @app.middleware("http")
    async def sent(request: Request, call_next):
        """D252: the phone's pages send an answer by script (_phone_send.html) and open the next page themselves."""
        r = await call_next(request)
        if request.headers.get("x-phone-send") and r.status_code == 303:
            return JSONResponse({"to": r.headers["location"]}, headers={"Cache-Control": "no-store"})
        return r

    def opened(tok: str):
        data_dir = where()
        folder = found(tok)
        if folder is None:
            return None, None, None
        info = project.open_project(data_dir, folder.name)
        return folder, info, db.connect(folder / "state.sqlite")

    def found(tok: str):
        """The project of a token; only a matching token keeps the listener up (QC PR 324: a scan would not)."""
        folder = phone.find_project(where(), tok)
        if folder is not None:
            _state["last"] = time.monotonic()
        return folder

    def every_s(info) -> float:
        return float({**project.DEFAULT_SETTINGS, **info.get("settings", {})}["seconds_between_samples"])

    def pairs(xs) -> list[tuple[str, int]]:
        return [(f, int(i)) for i, _, f in (x.partition(":") for x in xs) if i.isdigit() and f]

    def home(tok: str, c: str = "", **more) -> str:
        """The review's address; `c`: of one class (D254)."""
        q = urlencode({k: v for k, v in {"c": c, **more}.items() if v})
        return f"/m/{tok}" + (f"?{q}" if q else "")

    @app.get("/m/{tok}", response_class=HTMLResponse)
    def page(request: Request, tok: str, was: str = "", of: str = "", c: str = ""):
        folder, info, conn = opened(tok)
        if folder is None:
            return PlainTextResponse("Not found.", status_code=404)
        try:
            stills = review_view.label_stills(folder, conn, every_s(info))
            names = {s["file"]: s["name"] for s in stills}
            cls = classes.read(folder)["data"]
            r = phone.review(folder, conn, list(names), cls["classes"] if cls else [], c, of)
            cams = {} if r["left"] or r["others"] else crops.cameras(folder, list(names))
            fix = 0 if r["left"] or r["others"] else sum(len(v) for v in phone.to_fix(folder, conn).values())
        finally:
            conn.close()
        warm(folder, [x["file"] for c in r["coming"][1:3] for x in c["masks"]])
        cur = r["card"]["masks"][0] if r["card"] else None
        return TEMPLATES.TemplateResponse(request, "phone_review.html", {
            "tok": tok, "name": info["name"], "cur": cur, "still": names.get(cur["file"], cur["file"]) if cur else "",
            **r, "was": phone.filled(r["card"], was, of), "fix": fix, "can_fix": jobs() is not None, "crop": bool(cams),
            "at": phone.steps(folder)},
            headers={"Cache-Control": "no-store"})

    @app.get("/m/{tok}/summary", response_class=HTMLResponse)
    def summary(request: Request, tok: str):
        """Clean up's numbers (D253), for a phone that has only the review's link: "← Clean up" goes here."""
        folder, info, conn = opened(tok)
        if folder is None:
            return PlainTextResponse("Not found.", status_code=404)
        try:
            cls = classes.read(folder)["data"]
            files = [s["file"] for s in review_view.label_stills(folder, conn, every_s(info))]
            s = spotcheck.summary(folder, conn, files, cls["classes"] if cls else [])
            fix = sum(len(v) for v in phone.to_fix(folder, conn).values()) if jobs() is not None else 0
        finally:
            conn.close()
        return TEMPLATES.TemplateResponse(request, "phone_summary.html", {"tok": tok, "name": info["name"], "s": s, "fix": fix},
                                          headers={"Cache-Control": "no-store"})

    @app.post("/m/{tok}/look")
    def look_first(tok: str, back: str = Form(""), first: str = Form(""), c: str = Form("")):
        """Review pressed on the phone app's Clean up: the review, or Clean up again while a job makes the look-alike
        vectors (D250). `back`: that Clean up page."""
        folder, info, conn = opened(tok)
        if folder is None:
            return PlainTextResponse("Not found.", status_code=404)
        try:
            cls = classes.read(folder)["data"]
            files = [s["file"] for s in review_view.label_stills(folder, conn, every_s(info))]
            wait = look.start(folder, conn, files, cls["classes"] if cls else [], jobs(), review=True)
            m, _, f = first.partition(":")                # "Review group" on the class map
            if m.isdigit() and f:
                look.put_first(folder, (f, int(m)))
        finally:
            conn.close()
        ok = re.fullmatch(r"/a/[A-Za-z0-9_-]{12,64}/p/[^/?#]+/annotate/cleanup", back)
        return RedirectResponse(back if wait and ok else home(tok, c), status_code=303)

    @app.get("/m/{tok}/crop/{file}/{mask}.jpg")
    def crop(tok: str, file: str, mask: int, c: str = "#e0218a", s: int = 720, wide: int = 0, o: int = 0):
        folder = found(tok)
        if folder is None:
            return PlainTextResponse("Not found.", status_code=404)
        colour = c if len(c) == 7 and c.startswith("#") and all(x in "0123456789abcdefABCDEF" for x in c[1:]) else "#e0218a"
        try:
            return Response(phone.closeup(folder, file, mask, colour, 1600 if wide else min(720, max(96, s)),
                                          {1: FIX_MARGIN, 2: 1.0}.get(wide, 0.75), tint=not o), media_type="image/jpeg",
                            headers={"Cache-Control": "no-store"})
        except (FileNotFoundError, OSError, ValueError):
            return PlainTextResponse("Not found.", status_code=404)

    @app.post("/m/{tok}/answer")
    def answer(tok: str, file: str = Form(...), mask: int = Form(...), what: str = Form(...),
               class_id: str = Form("")):
        folder, info, conn = opened(tok)
        if folder is None:
            return PlainTextResponse("Not found.", status_code=404)
        if what.startswith("other:"):     # D201: a class button on the review screen ("other:<class id>")
            what, class_id = "other", what[6:]
        elif what.startswith("partial:"):   # D206: partly covered, of the guessed class
            what, class_id = "partial", what[8:]
        try:
            with phone.saving(folder):
                phone.answer(conn, folder, file, mask, what, int(class_id) if class_id.strip().isdigit() else None)
        except ValueError:      # ReviewError: a removed mask or class; the next mask is shown
            pass
        finally:
            conn.close()
        return RedirectResponse(f"/m/{tok}", status_code=303)

    @app.post("/m/{tok}/card")
    def card(tok: str, what: str = Form(...), every: list[str] = Form([]), m: list[str] = Form([]), again: str = Form(""), c: str = Form("")):
        """A card's answer: `every` = all its squares, `m` = the ones still in, each "<mask id>:<still>"; `what` = the
        value of the button pressed (phone.answer_set) or "one" (One by one); `again` = the squares were tapped out before."""
        folder, info, conn = opened(tok)
        if folder is None:
            return PlainTextResponse("Not found.", status_code=404)
        try:
            stills = review_view.label_stills(folder, conn, every_s(info))
            with phone.saving(folder):
                left = phone.queue(folder, conn, [s["file"] for s in stills])
                phone.act(conn, folder, left, what, pairs(every), pairs(m), bool(again))
        except ValueError:
            pass
        finally:
            conn.close()
        return RedirectResponse(home(tok, c), status_code=303)

    @app.post("/m/{tok}/undo")
    def undo(tok: str, at: str = Form(""), c: str = Form("")):
        folder, info, conn = opened(tok)
        if folder is None:
            return PlainTextResponse("Not found.", status_code=404)
        try:
            cls = classes.read(folder)["data"]
            with phone.saving(folder):
                if at and at != str(phone.steps(folder)):      # sent again, and the first one was done (D252)
                    return RedirectResponse(home(tok, c), status_code=303)
                was, of = phone.chosen(folder, cls["classes"] if cls else [])
                back = phone.undo(conn, folder)
        finally:
            conn.close()
        return RedirectResponse(home(tok, phone.still_only(folder, c, of, cls["classes"] if cls else []), **({"was": was, "of": of} if back and was else {})) if back else home(tok, c),
                                status_code=303)

    @app.get("/m/{tok}/fix", response_class=HTMLResponse)
    def fix_page(request: Request, tok: str):
        folder, info, conn = opened(tok)
        if folder is None:
            return PlainTextResponse("Not found.", status_code=404)
        try:
            if jobs() is None:
                return RedirectResponse(f"/m/{tok}", status_code=303)
            todo = phone_fix.listing(folder, conn, jobs())
            names = {s["file"]: s["name"] for s in review_view.label_stills(folder, conn, every_s(info))}
        finally:
            conn.close()
        cls = classes.read(folder)["data"]
        class_list = cls["classes"] if cls else []
        step = phone_fix.step(todo)
        colours = {c["id"]: classes.colour(c["id"], class_list) for c in class_list}
        cls_names = {c["id"]: c["name"] for c in class_list}
        for x in todo:
            x["colour"] = colours.get(x["class_id"], "#6b6b70")
            x["name"] = cls_names.get(x["class_id"], x["unit"])
        cur = next((x for x in todo if x["state"] == step), None)
        count = {k: sum(x["state"] == k for x in todo) for k in ("draw", "boxed", "wait", "check")}
        count["suggested"] = len(phone_fix.usable(folder, todo))
        return TEMPLATES.TemplateResponse(request, "phone_fix.html", {
            "tok": tok, "name": info["name"], "at": phone_fix.steps(folder), "step": step, "cur": cur, "n": len(todo), "count": count,
            "sam": phone_fix.progress(folder, jobs()) if step == "wait" else None,
            "new": [x for x in todo if x["state"] == "check"], "wide": FIX_MARGIN,
            "still": names.get(cur["file"], cur["file"]) if cur else "",
            "square": phone.square(cur["box"], FIX_MARGIN) if cur else None,
            "near": phone.square(cur["box"], 1.0) if cur else None,
            "view": phone.square(cur["start"], 1.0) if cur else None}, headers={"Cache-Control": "no-store"})

    @app.post("/m/{tok}/fix")
    def fix_act(tok: str, what: str = Form(...), file: str = Form(""), mask: int = Form(0), box: str = Form(""),
                class_id: str = Form(""), every: list[str] = Form([]), m: list[str] = Form([])):
        """what = box, remove or later (one mask), run, or yes (the batch: `every` = all its squares, `m` = the ones
        still in, each "<mask id>:<still>", the partly covered mask's id)."""
        folder, info, conn = opened(tok)
        if folder is None:
            return PlainTextResponse("Not found.", status_code=404)
        try:
            if jobs() is None:
                pass
            elif what == "run":
                phone_fix.run(folder, conn, jobs())
            elif what == "yes":
                keep = pairs(m)
                phone_fix.check(folder, conn, jobs(), keep, [x for x in pairs(every) if x not in keep])
            else:
                try:
                    xs = [round(float(v)) for v in box.split(",")] if box else []
                except (ValueError, OverflowError):
                    xs = []
                if what == "all":
                    phone_fix.use_all(folder, conn, jobs(), file, mask, xs if len(xs) == 4 else None)
                    return RedirectResponse(f"/m/{tok}/fix", status_code=303)
                phone_fix.one(folder, conn, jobs(), file, mask, what, xs if len(xs) == 4 else None,
                              int(class_id) if class_id.strip().isdigit() else None)
        except ValueError:      # ReviewError: a removed mask; the next one is shown
            pass
        finally:
            conn.close()
        return RedirectResponse(f"/m/{tok}/fix", status_code=303)

    @app.post("/m/{tok}/fix/undo")
    def fix_undo(tok: str, at: str = Form("")):
        folder, info, conn = opened(tok)
        if folder is None:
            return PlainTextResponse("Not found.", status_code=404)
        try:
            with phone.saving(folder):
                if not at or at == str(phone_fix.steps(folder)):      # D252, as for the review's Undo
                    phone_fix.undo(folder, conn)
        finally:
            conn.close()
        return RedirectResponse(f"/m/{tok}/fix", status_code=303)

    def stills_of(folder, info, conn) -> dict[str, tuple[str, list[tuple[str, str]]]]:
        """{camera: (name, its kept stills [(captured at, file)], oldest first)}."""
        out: dict[str, tuple[str, list[tuple[str, str]]]] = {}
        files = [s["file"] for s in review_view.label_stills(folder, conn, every_s(info))]
        for f, (cam, cam_name, at) in crops.cameras(folder, files).items():
            if at:
                out.setdefault(cam, (cam_name, []))[1].append((at, f))
        return {cam: (n, sorted(xs)) for cam, (n, xs) in out.items()}

    @app.get("/m/{tok}/area", response_class=HTMLResponse)
    def area(request: Request, tok: str, cam: str = "", saved: str = ""):
        folder, info, conn = opened(tok)
        if folder is None:
            return PlainTextResponse("Not found.", status_code=404)
        try:
            cams = stills_of(folder, info, conn)
            cam = cam if cam in cams else next(iter(cams), "")
            ctx = {"tok": tok, "name": info["name"], "cam": cam, "cam_name": "", "saved": saved}
            if cam:
                cam_name, stills = cams[cam]
                newest = stills[-crops.RECENT:]
                file, box = crops.example(folder, conn, [f for _, f in newest])
                try:
                    entries = crops.read(where()).get(cam, [])
                except ValueError as e:      # QE PR 336: the file's own message, not a server error
                    return PlainTextResponse(str(e), status_code=503)
                if any(e["from"] <= newest[-1][0] for e in entries):
                    box = crops.at_time(entries, newest[-1][0]) or crops.WHOLE
                path = extract.find_file(folder, file)
                if path is None:
                    return PlainTextResponse(f"The file of still {file} is missing.", status_code=404)
                w, h = images.upright_size(path)
                side, st = max(w, h), classes.ensure(folder)["settings"]
                x, y = (w - side) // 2, (h - side) // 2
                ctx.update(cam_name=cam_name, since=crops.since(folder, conn, stills, box)[:10], file=file, w=w, h=h, box=crops.pixels(box, w, h),
                           view=(x, y, x + side, y + side), tile=st["tile_px"], above=st["tile_above_px"],
                           step=max(1, int(st["tile_px"] * (1 - st["tile_overlap"]))),
                           others={k: n for k, (n, _) in cams.items() if k != cam})
        finally:
            conn.close()
        return TEMPLATES.TemplateResponse(request, "phone_area.html", ctx, headers={"Cache-Control": "no-store"})

    @app.get("/m/{tok}/area.jpg")
    def area_jpg(tok: str, file: str):
        folder = found(tok)
        path = extract.find_file(folder, file) if folder is not None and file == Path(file).name else None
        if path is None:
            return PlainTextResponse("Not found.", status_code=404)
        im = images.open_upright(path).convert("RGB")
        im.thumbnail((2400, 2400))
        out = io.BytesIO()
        im.save(out, "JPEG", quality=85)
        return Response(out.getvalue(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.post("/m/{tok}/area")
    def area_save(tok: str, cam: str = Form(...), what: str = Form(...), box: str = Form(""), w: int = Form(0),
                  h: int = Form(0)):
        """what = save (`box` in pixels of the w x h picture) or whole. A crop too small to mean is not saved."""
        folder, info, conn = opened(tok)
        if folder is None:
            return PlainTextResponse("Not found.", status_code=404)
        try:
            cams = stills_of(folder, info, conn)
            if cam not in cams or what not in ("save", "whole"):
                return RedirectResponse(f"/m/{tok}/area", status_code=303)
            stills = cams[cam][1]
            try:
                x = [float(v) for v in box.split(",")] if what == "save" else []
                frac = crops.checked([x[0] / w, x[1] / h, x[2] / w, x[3] / h]) if what == "save" else None
            except (ValueError, IndexError, ZeroDivisionError):
                return RedirectResponse(f"/m/{tok}/area?cam={quote(cam)}&saved=0", status_code=303)
            first = crops.since(folder, conn, stills, frac or crops.WHOLE)
        finally:
            conn.close()
        try:
            crops.save(where(), cam, cams[cam][0], frac, first, stills[-1][0])
        except ValueError as e:
            return PlainTextResponse(str(e), status_code=503)
        ok = 1
        return RedirectResponse(f"/m/{tok}/area?cam={quote(cam)}&saved={ok}", status_code=303)

    @app.get("/a/{tok}")
    def mobile_home(tok: str):
        return RedirectResponse(f"/a/{tok}/", status_code=303)

    @app.api_route("/a/{tok}/{path:path}", methods=["GET", "POST"])
    async def mobile_app(request: Request, tok: str, path: str):
        """The phone app (D201): an allowed path of the laptop app, run there as a phone request."""
        main_app = main()
        if main_app is None or not mobile.token_ok(where(), tok) or not mobile.allowed(path):
            return PlainTextResponse("Not found.", status_code=404)
        _state["last"] = time.monotonic()
        try:
            size = int(request.headers.get("content-length") or 0)
        except ValueError:
            size = 0
        if size > mobile.MAX_BODY:
            return PlainTextResponse("Too big for one upload: send fewer or shorter videos.", status_code=413)
        status, headers, body = await mobile.forward(main_app, request.method, "/" + path,
                                                     request.url.query.encode(), request.headers.raw,
                                                     request.stream(), f"/a/{tok}")
        if status == 405 and request.method == "GET":         # D252: a button's address reloaded: the page it is on
            up = path.rpartition("/")[0]
            while up and not mobile.allowed(up):
                up = up.rpartition("/")[0]
            return RedirectResponse(f"/a/{tok}/{up}", status_code=303)
        out = Response(content=body, status_code=status)
        out.raw_headers = headers + [(b"content-length", str(len(body)).encode())]
        return out

    return app


class _HidePhoneLinks:
    """Drops the phone's requests from uvicorn's access log: their paths carry the private link (/m/<token>, and the
    phone app's /a/<token>). The main app has no /m/ or /a/ pages."""
    def filter(self, record) -> bool:
        args = record.args if isinstance(record.args, tuple) else ()
        return not (len(args) > 2 and str(args[2]).startswith(("/m/", "/a/")))


def config(app):
    """No log settings of its own: uvicorn applies them process-wide. log_level="warning" turned off the main app's
    request log, and so does access_log=False (it empties the shared uvicorn.access logger's handlers; Mac check,
    2026-12-15). The phone's requests are kept out of the log by a filter instead."""
    import logging

    import uvicorn
    access = logging.getLogger("uvicorn.access")
    if not any(isinstance(f, _HidePhoneLinks) for f in access.filters):
        access.addFilter(_HidePhoneLinks())
    return uvicorn.Config(app, log_config=None)


def ensure(data_dir: Path, jobs=None, main=None, keep: bool = False) -> str:
    """Start the phone server once (later calls only point it at `data_dir`); "" when it is running, else why not
    (the page then shows that instead of the QR code and link). QC PR 324 and the lead's call: it listens on this
    Mac's home-network address and its Tailscale address only (not every interface), and stops after IDLE_S with no
    phone request; the next Clean up page starts it again with a new link for every project. Each Clean up run also
    gives its project a new link (UI review PR 324: no extra control on the page).
    `main`: the laptop app, for the phone app (D201). `keep`: started with the app for the phone app; no idle stop then
    (lead call D201: the phone app must work away from the laptop; the listener is still home network and Tailscale
    only, and every path needs a token)."""
    with _lock:
        _state["data_dir"] = Path(data_dir)
        _state["jobs"] = jobs
        if main is not None:
            _state["main"] = main
        if keep:
            _state["keep"] = True
        _state["last"] = time.monotonic()
        if not START:
            return ""
        if _state.get("status") is not True:
            import socket

            import uvicorn

            from app import project
            if "host" in _state:      # a start after the idle stop: every project gets a new link (UI review)
                for name in project.list_projects(Path(data_dir)):
                    phone.new_token(project.projects_dir(Path(data_dir)) / name)
            addrs = phone.listen_addresses()
            socks = []
            for a in addrs:
                sk = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sk.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)    # QC: a restart after TIME_WAIT
                try:
                    sk.bind((a, PORT))
                    socks.append(sk)
                except OSError:
                    sk.close()
            if not socks:
                return f"Port {PORT} is in use."
            srv = uvicorn.Server(config(make_app(lambda: _state["data_dir"], lambda: _state.get("jobs"),
                                                 lambda: _state.get("main"))))
            host = socks[0].getsockname()[0]     # the home network when it bound, else Tailscale
            t = threading.Thread(target=srv.run, kwargs={"sockets": socks}, daemon=True, name="phone-review")
            t.start()
            for _ in range(50):
                if srv.started or not t.is_alive():
                    break
                threading.Event().wait(0.1)
            _state["status"] = True if srv.started else f"Port {PORT} is in use."
            _state["host"] = host
            if srv.started:
                threading.Thread(target=_idle_stop, args=(srv,), daemon=True, name="phone-idle").start()
        return "" if _state["status"] is True else str(_state["status"])


def host() -> str:
    """The address the running listener is on (the link's host)."""
    return str(_state.get("host") or phone.lan_address())


def _idle_stop(srv) -> None:
    while True:
        time.sleep(60)
        with _lock:
            if not _state.get("keep") and time.monotonic() - float(_state.get("last") or 0) > IDLE_S:
                srv.should_exit = True
                _state.pop("status", None)
                return
