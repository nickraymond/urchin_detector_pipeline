"""The phone app (D201; Nick, 2026-12-21: "a light mobile-friendly version of ALL app steps", mockups approved
https://claude.ai/artifact/UrprivTV429gwCHCxa9aCB).

The phone app is the laptop app's own pages and actions with phone templates. The phone server (app/annotate/
phone_server.py, home network and Tailscale only) answers /a/<app token>/<path> and hands the request to the laptop
app in the same process (`forward`), marked with two headers. A page the laptop app renders for such a request uses
templates/m/<its template> when there is one (`Templates`); every action is the laptop's own POST route, so the phone
does exactly what the laptop does. A request without the headers (every laptop page) is untouched.

Only the paths in ALLOWED reach the laptop app from the phone; the rest answer 404."""

from __future__ import annotations

import asyncio
import re
import secrets
from pathlib import Path

from fastapi.templating import Jinja2Templates

MOBILE = "x-urchin-mobile"
BASE = "x-urchin-base"
_BASE_OK = re.compile(r"^/a/[A-Za-z0-9_-]{12,64}$")
TOKEN_FILE = "phone_app_token"
MAX_BODY = 4 * 1024 ** 3     # one phone upload at most (a few long phone videos); streamed to disk, never held whole

_P = r"p/[^/]+"
ALLOWED = [re.compile(p) for p in (
    r"", r"jobs", r"jobs/\d+/(pause|resume|cancel|start-now)", r"projects", r"live/jobbar",
    r"thumbs/[^/]+\.jpg", r"static/.+",
    rf"{_P}", rf"{_P}/annotate", rf"{_P}/annotate/(media|review|label|cleanup|dataset)",
    rf"{_P}/annotate/media/(nereus|nereus/add|nereus/import|upload|slice|remove|use)",   # no add folder by Mac path
    rf"{_P}/annotate/label/(status|classes|run)", rf"{_P}/annotate/(cleanup|dataset)/run",
    rf"{_P}/annotate/cleanup/(spot|blank|look)", rf"{_P}/annotate/cleanup/crop/[^/]+/\d+\.jpg",      # D215
    rf"{_P}/annotate/cleanup/map(/(make|mask))?",                # D251
    rf"{_P}/annotate/missing(/(still|act|new))?",                # D242
    rf"{_P}/annotate/crop", rf"{_P}/annotate/crop/pic/[^/]+",     # D203: the phone's Crop step
    rf"{_P}/review/act", rf"{_P}/framethumbs/[^/]+", rf"{_P}/frames/[^/]+",
    rf"{_P}/labeling/overlay/[^/]+", rf"{_P}/labels/picture/[^/]+",
    rf"{_P}/studio/(models|compare|compare/score|new|deploy|install|station|station/use|station/install|building|name|restart|delete|"
    rf"firmware/mark|example/(boxes|outlines)\.jpg)",
    rf"{_P}/studio/results(/(make|data|box|review|undo|(crop|still)/\d+\.jpg))?",      # D264
    rf"{_P}/studio/optimize(/(state|run|stop|resume|pick|deploy))?",
    rf"{_P}/studio/deploy/package(/file)?",                       # D238: the camera's package
    rf"{_P}/train/metrics/[^/]+", rf"{_P}/train/live/models?",
)]


def allowed(path: str) -> bool:
    """`path` without its leading "/"."""
    return any(p.fullmatch(path) for p in ALLOWED)


def is_mobile(request) -> bool:
    return request is not None and request.headers.get(MOBILE) == "1" and bool(_BASE_OK.match(
        request.headers.get(BASE, "")))


def base(request) -> str:
    """The prefix every link of a phone page starts with: "/a/<token>"; "" on the laptop."""
    return request.headers.get(BASE, "") if is_mobile(request) else ""


class Templates(Jinja2Templates):
    """Jinja2Templates that renders templates/m/<name> for a phone request when that template exists."""

    def TemplateResponse(self, request, name, context=None, *args, **kwargs):     # noqa: N802 (Starlette's name)
        if is_mobile(request):
            m = f"m/{name}"
            if (Path(self.env.loader.searchpath[0]) / m).is_file():
                name = m
                context = {**(context or {}), "base": base(request), "mobile": True}
        return super().TemplateResponse(request, name, context, *args, **kwargs)


def app_token(data_dir: Path) -> str:
    """The phone app's link token for this data folder, made on first use and kept (Nick bookmarks the link)."""
    p = Path(data_dir) / TOKEN_FILE
    try:
        t = p.read_text().strip()
        if len(t) >= 16:
            return t
    except OSError:
        pass
    t = secrets.token_urlsafe(18)
    p.write_text(t + "\n")
    try:
        p.chmod(0o600)
    except OSError:
        pass
    return t


def token_ok(data_dir: Path, tok: str) -> bool:
    try:
        have = (Path(data_dir) / TOKEN_FILE).read_text().strip()
    except OSError:
        return False
    return len(have) >= 16 and secrets.compare_digest(have.encode(), tok.encode())   # bytes: any text compares


async def forward(main_app, method: str, path: str, query: bytes, headers: list[tuple[bytes, bytes]], body,
                  prefix: str) -> tuple[int, list[tuple[bytes, bytes]], bytes]:
    """Run one request through the laptop app in this process, as if its own page sent it (Host 127.0.0.1, so its host
    and same-origin checks pass), marked as a phone request. A redirect to one of its paths is sent back under
    `prefix`, so the phone stays in the phone app. `body` is bytes or an async iterator of chunks (the phone's
    request stream, so an uploaded video is never held whole in memory)."""
    keep = [(k, v) for k, v in headers if k.lower() not in (b"host", b"origin", b"referer", b"cookie",
                                                               MOBILE.encode(), BASE.encode())]
    keep += [(b"host", b"127.0.0.1"), (b"origin", b"http://127.0.0.1"), (MOBILE.encode(), b"1"),
             (BASE.encode(), prefix.encode())]
    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": method, "scheme": "http",
             "path": path, "raw_path": path.encode(), "query_string": query, "root_path": "", "headers": keep,
             "client": ("127.0.0.1", 0), "server": ("127.0.0.1", 80)}
    chunks = body.__aiter__() if not isinstance(body, (bytes, bytearray)) else None
    sent = False
    done = asyncio.Event()

    async def receive():
        # The body (once, or chunk by chunk); after that the "client" stays connected until the response is sent
        # (a file response listens for a disconnect while it sends and would stop at once)
        nonlocal sent
        if not sent:
            if chunks is None:
                sent = True
                return {"type": "http.request", "body": bytes(body), "more_body": False}
            try:
                return {"type": "http.request", "body": await chunks.__anext__(), "more_body": True}
            except StopAsyncIteration:
                sent = True
                return {"type": "http.request", "body": b"", "more_body": False}
        await done.wait()
        return {"type": "http.disconnect"}

    out: dict = {"status": 500, "headers": [], "body": []}

    async def send(msg):
        if msg["type"] == "http.response.start":
            out["status"], out["headers"] = msg["status"], list(msg.get("headers") or [])
        elif msg["type"] == "http.response.body":
            out["body"].append(msg.get("body", b""))
            if not msg.get("more_body"):
                done.set()

    try:
        await main_app(scope, receive, send)
    finally:
        done.set()
    hdrs = []
    for k, v in out["headers"]:
        if k.lower() == b"location":
            loc = v.decode("latin-1")
            for host in ("http://127.0.0.1", "http://localhost"):
                if loc.startswith(host + "/"):
                    loc = loc[len(host):]
            if loc.startswith("/") and not loc.startswith("//"):
                v = (prefix + loc).encode("latin-1")
        if k.lower() == b"content-length":
            continue
        hdrs.append((k, v))
    return out["status"], hdrs, b"".join(out["body"])
