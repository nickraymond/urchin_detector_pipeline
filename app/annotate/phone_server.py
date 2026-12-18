"""The phone review's own small web server (D185): a second listener on the local network, separate from the app
(which stays on 127.0.0.1), that answers only /m/<token>/... for the project whose token matches. Started by the app
the first time a Clean up page is shown, once per app process; it never serves any other page, file or project.

Routes: GET /m/<token> (the next mask, or the next grid card, D193), GET /m/<token>/crop/<file>/<mask>.jpg,
POST /m/<token>/answer, POST /m/<token>/card, POST /m/<token>/undo."""

from __future__ import annotations

import threading
import time
from pathlib import Path

from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse, PlainTextResponse, RedirectResponse, Response
from fastapi.templating import Jinja2Templates

from app import db, project
from app.annotate import phone, review_view
from app.sam import classes

PORT = 8941
START = True       # tests: False, so no listener is opened on the network
IDLE_S = 2 * 3600  # QC PR 324: the listener stops after 2 h with no phone request; the next start makes new links
TEMPLATES = Jinja2Templates(directory=Path(__file__).resolve().parents[1] / "web" / "templates")
_state: dict[str, object] = {}   # "data_dir": the folder it serves now; "status": True or why it is not running
_lock = threading.Lock()


def make_app(data_dir) -> FastAPI:
    """`data_dir`: the data folder, or a function giving it (the running server follows the app's config)."""
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    where = data_dir if callable(data_dir) else (lambda: Path(data_dir))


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

    @app.get("/m/{tok}", response_class=HTMLResponse)
    def page(request: Request, tok: str):
        folder, info, conn = opened(tok)
        if folder is None:
            return PlainTextResponse("Not found.", status_code=404)
        try:
            stills = review_view.label_stills(folder, conn, every_s(info))
            names = {s["file"]: s["name"] for s in stills}
            left = phone.queue(folder, conn, [s["file"] for s in stills])
            fix = 0 if left else sum(len(v) for v in phone.to_fix(folder, conn).values())
        finally:
            conn.close()
        cls = classes.read(folder)["data"]
        class_list = cls["classes"] if cls else []
        done = phone.answered(folder)
        total = done + len(left)
        card = (phone.cards(left, phone.taken_out(folder)) or [None])[0]
        cur = card["masks"][0] if card else None
        colour = "#6b6b70"
        if cur:
            c = next((c for c in class_list if (c.get("sam_group") or c["name"]) == cur["unit"]), None)
            colour = classes.colour(c["id"], class_list) if c else colour
        others = [{"id": c["id"], "name": c["name"]} for c in sorted(class_list, key=lambda c: c["id"])
                  if c["kind"] == "object"]
        return TEMPLATES.TemplateResponse(request, "phone_review.html", {
            "tok": tok, "name": info["name"], "cur": cur, "colour": colour, "done": done, "total": total,
            "pct": round(100 * done / total) if total else 100, "still": names.get(cur["file"], cur["file"]) if cur else "",
            "others": others, "card": card if card and card["kind"] != "one" else None, "fix": fix},
            headers={"Cache-Control": "no-store"})

    @app.get("/m/{tok}/crop/{file}/{mask}.jpg")
    def crop(tok: str, file: str, mask: int, c: str = "#e0218a", s: int = 720):
        folder = found(tok)
        if folder is None:
            return PlainTextResponse("Not found.", status_code=404)
        colour = c if len(c) == 7 and c.startswith("#") and all(x in "0123456789abcdefABCDEF" for x in c[1:]) else "#e0218a"
        try:
            return Response(phone.closeup(folder, file, mask, colour, min(720, max(96, s))), media_type="image/jpeg",
                            headers={"Cache-Control": "no-store"})
        except (FileNotFoundError, OSError, ValueError):
            return PlainTextResponse("Not found.", status_code=404)

    @app.post("/m/{tok}/answer")
    def answer(tok: str, file: str = Form(...), mask: int = Form(...), what: str = Form(...),
               class_id: str = Form("")):
        folder, info, conn = opened(tok)
        if folder is None:
            return PlainTextResponse("Not found.", status_code=404)
        try:
            phone.answer(conn, folder, file, mask, what, int(class_id) if class_id.strip().isdigit() else None)
        except ValueError:      # ReviewError: a removed mask or class; the next mask is shown
            pass
        finally:
            conn.close()
        return RedirectResponse(f"/m/{tok}", status_code=303)

    @app.post("/m/{tok}/card")
    def card(tok: str, what: str = Form(...), every: list[str] = Form([]), m: list[str] = Form([])):
        """A grid card's answer: `every` = all its squares, `m` = the ones still in, each "<mask id>:<still>";
        what = yes, no, or one (the whole card one at a time)."""
        folder, info, conn = opened(tok)
        if folder is None:
            return PlainTextResponse("Not found.", status_code=404)

        def pairs(xs):
            return [(f, int(i)) for i, _, f in (x.partition(":") for x in xs) if i.isdigit() and f]
        try:
            stills = review_view.label_stills(folder, conn, every_s(info))
            left = phone.queue(folder, conn, [s["file"] for s in stills])
            keep = [] if what == "one" else pairs(m)
            out = [x for x in pairs(every) if x not in keep]
            phone.answer_card(conn, folder, left, keep, out, "yes" if what == "one" else what)
        except ValueError:
            pass
        finally:
            conn.close()
        return RedirectResponse(f"/m/{tok}", status_code=303)

    @app.post("/m/{tok}/undo")
    def undo(tok: str):
        folder, info, conn = opened(tok)
        if folder is None:
            return PlainTextResponse("Not found.", status_code=404)
        try:
            phone.undo(conn, folder)
        finally:
            conn.close()
        return RedirectResponse(f"/m/{tok}", status_code=303)

    return app


class _HidePhoneLinks:
    """Drops the phone's requests from uvicorn's access log: their paths carry the private link (/m/<token>). The
    main app has no /m/ pages."""
    def filter(self, record) -> bool:
        args = record.args if isinstance(record.args, tuple) else ()
        return not (len(args) > 2 and str(args[2]).startswith("/m/"))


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


def ensure(data_dir: Path) -> str:
    """Start the phone server once (later calls only point it at `data_dir`); "" when it is running, else why not
    (the page then shows that instead of the QR code and link). QC PR 324 and the lead's call: it listens on this
    Mac's home-network address and its Tailscale address only (not every interface), and stops after IDLE_S with no
    phone request; the next Clean up page starts it again with a new link for every project. Each Clean up run also
    gives its project a new link (UI review PR 324: no extra control on the page)."""
    with _lock:
        _state["data_dir"] = Path(data_dir)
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
            srv = uvicorn.Server(config(make_app(lambda: _state["data_dir"])))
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
            if time.monotonic() - float(_state.get("last") or 0) > IDLE_S:
                srv.should_exit = True
                _state.pop("status", None)
                return
