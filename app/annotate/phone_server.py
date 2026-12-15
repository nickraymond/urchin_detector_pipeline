"""The phone review's own small web server (D185): a second listener on the local network, separate from the app
(which stays on 127.0.0.1), that answers only /m/<token>/... for the project whose token matches. Started by the app
the first time a Clean up page is shown, once per app process; it never serves any other page, file or project.

Routes: GET /m/<token> (the next mask), GET /m/<token>/crop/<file>/<mask>.jpg, POST /m/<token>/answer,
POST /m/<token>/undo."""

from __future__ import annotations

import threading
from pathlib import Path

from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse, PlainTextResponse, RedirectResponse, Response
from fastapi.templating import Jinja2Templates

from app import db, project
from app.annotate import phone, review_view
from app.sam import classes

PORT = 8941
START = True       # tests: False, so no listener is opened on the network
HOST = "0.0.0.0"   # the phone is on the same Wi-Fi; the token is the only key
TEMPLATES = Jinja2Templates(directory=Path(__file__).resolve().parents[1] / "web" / "templates")
_state: dict[str, object] = {}   # "data_dir": the folder it serves now; "status": True or why it is not running
_lock = threading.Lock()


def make_app(data_dir) -> FastAPI:
    """`data_dir`: the data folder, or a function giving it (the running server follows the app's config)."""
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    where = data_dir if callable(data_dir) else (lambda: Path(data_dir))

    def opened(tok: str):
        data_dir = where()
        folder = phone.find_project(data_dir, tok)
        if folder is None:
            return None, None, None
        info = project.open_project(data_dir, folder.name)
        return folder, info, db.connect(folder / "state.sqlite")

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
        finally:
            conn.close()
        cls = classes.read(folder)["data"]
        class_list = cls["classes"] if cls else []
        done = phone.answered(folder)
        total = done + len(left)
        cur = left[0] if left else None
        colour = "#6b6b70"
        if cur:
            c = next((c for c in class_list if (c.get("sam_group") or c["name"]) == cur["unit"]), None)
            colour = classes.colour(c["id"], class_list) if c else colour
        others = [{"id": c["id"], "name": c["name"]} for c in sorted(class_list, key=lambda c: c["id"])
                  if c["kind"] == "object"]
        return TEMPLATES.TemplateResponse(request, "phone_review.html", {
            "tok": tok, "name": info["name"], "cur": cur, "colour": colour, "done": done, "total": total,
            "pct": round(100 * done / total) if total else 100, "still": names.get(cur["file"], cur["file"]) if cur else "",
            "others": others}, headers={"Cache-Control": "no-store"})

    @app.get("/m/{tok}/crop/{file}/{mask}.jpg")
    def crop(tok: str, file: str, mask: int, c: str = "#e0218a"):
        folder = phone.find_project(where(), tok)
        if folder is None:
            return PlainTextResponse("Not found.", status_code=404)
        colour = c if len(c) == 7 and c.startswith("#") and all(x in "0123456789abcdefABCDEF" for x in c[1:]) else "#e0218a"
        try:
            return Response(phone.closeup(folder, file, mask, colour), media_type="image/jpeg",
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


def ensure(data_dir: Path) -> str:
    """Start the phone server once per app process (later calls only point it at `data_dir`); "" when it is running,
    else why not (shown on the page)."""
    with _lock:
        _state["data_dir"] = Path(data_dir)
        if not START:
            return ""
        if "status" not in _state:
            import uvicorn
            srv = uvicorn.Server(uvicorn.Config(make_app(lambda: _state["data_dir"]), host=HOST, port=PORT,
                                                log_level="warning"))
            t = threading.Thread(target=srv.run, daemon=True, name="phone-review")
            t.start()
            for _ in range(50):
                if srv.started or not t.is_alive():
                    break
                threading.Event().wait(0.1)
            _state["status"] = True if srv.started else f"Port {PORT} is in use."
        return "" if _state["status"] is True else str(_state["status"])
