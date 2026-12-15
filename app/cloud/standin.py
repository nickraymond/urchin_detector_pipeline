"""A local stand-in for the dashboard's data API (Build 4, SI bite 1): the calls of
docs/source/build4_data_api_request.md, kept in memory, with its own "signed links". For tests, and for building
Import and Publish before the dashboard has the real API. It is not the dashboard: no roles, no scopes, one key.

    python -m app.cloud.standin --key-file <file> [--port 8399] [--media-dir <folder of sample files>]

    server = StandIn(key="k"); server.start()        # in tests: server.url, server.state, server.stop()

Standard library only. It listens on 127.0.0.1 and nowhere else.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import mimetypes
import re
import secrets
import string
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from app.cloud.client import PREFIX

ALPHABET = string.ascii_letters + string.digits
NAME = re.compile(r"[A-Za-z0-9._-]{1,128}")
MEASURED = ("width", "height", "fps", "frame_count", "duration_s", "converter")
LEASE_S, MAX_CLAIMS = 30 * 60, 5        # a claim lasts 30 minutes; the sixth claim of one video fails it
MANIFEST = ("source", "generator", "model_version", "classes", "produced_at", "produced_by", "review", "media_ids")


def new_id(prefix: str) -> str:
    return prefix + "_" + "".join(secrets.choice(ALPHABET) for _ in range(22))


class Refused(Exception):
    def __init__(self, status: int, code: str, message: str, hint: str = ""):
        self.status, self.body = status, {"error": {"code": code, "message": message, "hint": hint}}


class State:
    """Everything the stand-in knows. Tests fill it through add_org / add_camera / add_media."""

    def __init__(self, key: str):
        self.key, self.lock = key, threading.Lock()
        self.orgs: dict[str, dict] = {}            # org_id -> {"org_id", "name"}
        self.cameras: dict[str, list[dict]] = {}   # org_id -> camera rows
        self.media: dict[str, dict[str, dict]] = {}       # org_id -> media_id -> row (with "data": bytes)
        self.result_sets: dict[str, dict] = {}     # result_set_id -> {"org_id", "state", "manifest", "files": {name: row}}
        self.links: dict[str, tuple] = {}          # token -> ("get", bytes) | ("put", row whose "data" it fills)
        self.links_dead = False                    # tests: True = every signed link answers 403, new ones too
        self.idempotency: dict[tuple, tuple] = {}  # (org_id, key) -> (body sha256, result_set_id)
        self.part_bytes = 64 * 1024 * 1024         # web-copy part size (tests make it small)
        self.conversions: dict[str, dict] = {}     # media_id -> {"org_id", "lease_id", "lease_until", "claims", "upload"}

    def expire_links(self) -> None:
        """Every link handed out so far stops working, as an R2 link does after its hour; later ones work."""
        self.links.clear()

    def expire_leases(self) -> None:
        """Every claim so far has run out, as after 30 minutes of a stopped Mac."""
        for c in self.conversions.values():
            c["lease_until"] = 0.0

    def add_upload(self, org_id: str, original: bytes, *, content_type: str = "video/quicktime",
                   captured_at: str | None = None, lat=None, lon=None) -> str:
        """A video a person uploaded on the dashboard: the original is stored, the web copy is still to come."""
        media_id = new_id("med")
        self.media[org_id][media_id] = {
            "media_id": media_id, "source": "upload", "state": "awaiting_conversion", "camera_id": None,
            "kind": "video", "content_type": "video/mp4", "bytes": None, "sha256": None, "captured_at": captured_at,
            "lat": lat, "lon": lon, "width": None, "height": None, "fps": None, "frame_count": None,
            "duration_s": None, "data": None, "original": original, "original_type": content_type,
            "uploaded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "error": None}
        self.conversions[media_id] = {"org_id": org_id, "lease_id": None, "lease_until": 0.0, "claims": 0, "upload": None}
        return media_id

    def add_org(self, name: str) -> str:
        org_id = new_id("org")
        self.orgs[org_id] = {"org_id": org_id, "name": name}
        self.cameras[org_id], self.media[org_id] = [], {}
        return org_id

    def add_camera(self, org_id: str, camera_id: str, name: str = "", lat=None, lon=None) -> str:
        self.cameras[org_id].append({"camera_id": camera_id, "name": name or camera_id, "owned_from": None,
                                     "owned_to": None, "lat": lat, "lon": lon})
        return camera_id

    def add_media(self, org_id: str, data: bytes, *, kind: str = "image", content_type: str = "image/jpeg",
                  camera_id: str | None = None, captured_at: str | None = None, lat=None, lon=None,
                  width: int | None = None, height: int | None = None, fps: float | None = None,
                  frame_count: int | None = None, duration_s: float | None = None,
                  original: bytes | None = None) -> str:
        """`data` is what `url` serves: the file itself, or a video's web copy (`original` = the upload, if kept)."""
        media_id = new_id("med")
        self.media[org_id][media_id] = {
            "media_id": media_id, "source": "camera" if camera_id else "upload", "state": "ready",
            "camera_id": camera_id, "kind": kind, "content_type": content_type,
            "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(), "captured_at": captured_at,
            "lat": lat, "lon": lon, "width": width, "height": height,
            **({"fps": fps, "frame_count": frame_count, "duration_s": duration_s} if kind == "video" else {}),
            "data": data, "original": original}
        return media_id


class Handler(BaseHTTPRequestHandler):
    server_version = "nereus-standin"
    state: State        # set on the subclass StandIn makes
    base: str

    def log_message(self, *_):      # quiet: tests read state, not a log
        pass

    # -- plumbing ---------------------------------------------------------------------------------------------
    def _send(self, status: int, body: dict | bytes | None = None, content_type: str = "application/json"):
        raw = body if isinstance(body, bytes) else b"" if body is None else json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _body(self) -> bytes:
        return self.rfile.read(int(self.headers.get("Content-Length") or 0))

    def _json(self) -> dict:
        try:
            body = json.loads(self._body() or b"{}")
        except ValueError:
            body = None
        if not isinstance(body, dict):
            raise Refused(400, "invalid_request", "The body is not a JSON object.")
        return body

    def _link(self, kind: str, target) -> str:
        token = secrets.token_urlsafe(24)
        self.state.links[token] = (kind, target)
        return f"{self.base}/signed/{token}"

    def _handle(self, method: str):
        parts = urlsplit(self.path)
        try:
            with self.state.lock:
                if parts.path.startswith("/signed/"):
                    return self._signed(method, parts.path[len("/signed/"):])
                if not parts.path.startswith(PREFIX + "/"):
                    raise Refused(404, "not_found", f"The data API lives under {PREFIX}.")
                if self.headers.get("Authorization") != f"Bearer {self.state.key}":
                    raise Refused(401, "invalid_token", "Missing or wrong staff key.")
                status, answer = self._route(method, parts.path[len(PREFIX):].strip("/").split("/"),
                                             {k: v[-1] for k, v in parse_qs(parts.query).items()})
            self._send(status, answer)
        except Refused as r:
            self._send(r.status, r.body)

    do_GET = lambda self: self._handle("GET")       # noqa: E731
    do_POST = lambda self: self._handle("POST")     # noqa: E731
    do_PUT = lambda self: self._handle("PUT")       # noqa: E731
    do_DELETE = lambda self: self._handle("DELETE")     # noqa: E731

    # -- signed links (no key: the token is the permission, as with R2) -----------------------------------------
    def _signed(self, method: str, token: str):
        kind, target = (None, None) if self.state.links_dead else self.state.links.get(token, (None, None))
        if kind == "get" and method == "GET":
            return self._send(200, target, "application/octet-stream")
        if kind == "put" and method == "PUT":
            # a result-set link is signed with the content type call 5 was told; any other header is R2's 403
            if "content_type" in target and self.headers.get("Content-Type") != target["content_type"]:
                self._body()
                raise Refused(403, "forbidden", "SignatureDoesNotMatch: the Content-Type is not the signed one.")
            target["data"] = self._body()
            target["content_type_sent"] = self.headers.get("Content-Type")
            self.send_response(200)
            self.send_header("ETag", '"' + hashlib.md5(target["data"]).hexdigest() + '"')
            self.send_header("Content-Length", "0")
            self.end_headers()
            return None
        raise Refused(403, "forbidden", "This link is unknown or does not allow that method.")

    # -- the calls --------------------------------------------------------------------------------------------
    def _page(self, rows: list[dict], q: dict) -> tuple[int, dict]:
        try:
            limit, start = min(max(int(q.get("limit", 100)), 1), 500), int(q.get("cursor", 0))
        except ValueError:
            raise Refused(400, "invalid_request", "limit and cursor must be numbers here.") from None
        nxt = start + limit
        return 200, {"items": rows[start:nxt], "next_cursor": str(nxt) if nxt < len(rows) else None}

    def _media_out(self, row: dict) -> dict:
        out = {k: v for k, v in row.items() if k not in ("data", "original", "original_type", "uploaded_at", "error", "state")}
        if row["kind"] == "video" and row.get("source") == "camera":
            # `url` is the camera's original file (raw H.264); the small browser copy is `playback_url`
            out["playback_url"] = self._link("get", row["original"]) if row["original"] is not None else None
        elif row["kind"] == "video":    # `url` is the web copy; the original, where kept, has its own link
            out["original_url"] = self._link("get", row["original"]) if row["original"] is not None else None
        return {**out, "url": self._link("get", row["data"]), "url_expires_at": None}

    def _route(self, method: str, seg: list[str], q: dict) -> tuple[int, dict]:
        s = self.state
        if seg == ["orgs"] and method == "GET":                                                       # 1
            return self._page(sorted(s.orgs.values(), key=lambda o: o["org_id"]), q)
        if seg and seg[0] == "conversions":                                                           # 7 to 11
            return self._conversions(method, seg[1:], q)
        if len(seg) < 3 or seg[0] != "orgs":
            raise Refused(404, "not_found", "No such call.")
        org_id, what, rest = seg[1], seg[2], seg[3:]
        if org_id not in s.orgs:
            raise Refused(404, "org_not_found", "Unknown customer.")
        if what == "cameras" and not rest and method == "GET":                                        # 2
            return self._page(s.cameras[org_id], q)
        if what == "media" and not rest and method == "GET":                                          # 3
            rows = [m for m in s.media[org_id].values() if m["state"] == "ready" and q.get("camera_id") in (None, m["camera_id"]) and q.get("kind") in (None, m["kind"])
                    and (not q.get("from") or (m["captured_at"] or "") >= q["from"])
                    and (not q.get("to") or (m["captured_at"] or "") <= q["to"])]
            rows.sort(key=lambda m: (m["captured_at"] or "", m["media_id"]))
            status, page = self._page(rows, q)
            return status, {**page, "items": [self._media_out(m) for m in page["items"]]}
        if what == "media" and rest:
            row = s.media[org_id].get(rest[0])
            if row is None or row["state"] != "ready":
                raise Refused(404, "media_not_found", "Unknown media item.")
            if len(rest) == 1 and method == "GET":                                                    # 4
                return 200, self._media_out(row)
        if what == "result-sets" and not rest and method == "POST":                                   # 5
            return self._create_result_set(org_id)
        if what == "result-sets" and len(rest) == 2 and rest[1] == "complete" and method == "POST":   # 6
            rs = s.result_sets.get(rest[0])
            if rs is None or rs["org_id"] != org_id:
                raise Refused(404, "result_set_not_found", "Unknown result set.")
            if rs["state"] != "uploading":
                raise Refused(409, "wrong_state", "A ready result set never changes.")
            for name, f in rs["files"].items():
                if f["data"] is None or len(f["data"]) != f["bytes"]:
                    raise Refused(422, "invalid_params", f"{name} is missing or not {f['bytes']} bytes.")
            rs["state"] = "ready"
            return 200, {"result_set_id": rest[0], "state": "ready"}
        if what == "result-sets" and len(rest) == 1 and method in ("GET", "DELETE"):                  # 12, 13
            rs = s.result_sets.get(rest[0])
            if rs is None or rs["org_id"] != org_id:
                raise Refused(404, "result_set_not_found", "Unknown result set.")
            if method == "DELETE":      # in any state: the set, its files and its idempotency key go
                del s.result_sets[rest[0]]
                s.idempotency = {k: v for k, v in s.idempotency.items() if v[1] != rest[0]}
                return 204, None
            return 200, {"result_set_id": rest[0], "state": rs["state"],
                         "files": [{**{k: f.get(k) for k in ("name", "bytes", "sha256", "content_type")},
                                    **({"download_url": self._link("get", f["data"]), "download_url_expires_at": None}
                                       if rs["state"] == "ready" else {})} for f in rs["files"].values()]}
        raise Refused(404, "not_found", "No such call.")

    # -- calls 7 to 11: an uploaded video gets its web copy from the Mac ----------------------------------------
    def _conversions(self, method: str, rest: list[str], q: dict) -> tuple[int, dict]:
        s, now = self.state, time.time()
        if not rest and method == "GET":                                                              # 7
            rows = []
            for media_id, c in s.conversions.items():
                m = s.media[c["org_id"]][media_id]
                if m["state"] == "awaiting_conversion" or (m["state"] == "converting" and c["lease_until"] <= now):
                    rows.append({"media_id": media_id, "org_id": c["org_id"], "content_type": m["original_type"],
                                 "bytes": len(m["original"]), "sha256": hashlib.sha256(m["original"]).hexdigest(),
                                 "uploaded_at": m["uploaded_at"], "original_url": self._link("get", m["original"]),
                                 "url_expires_at": None})
            return self._page(sorted(rows, key=lambda r: (r["uploaded_at"], r["media_id"])), q)
        if len(rest) != 2 or method != "POST" or rest[0] not in s.conversions:
            raise Refused(404, "media_not_found", "No such conversion call, or no such uploaded video.")
        media_id, step = rest
        c, body = s.conversions[media_id], self._json()
        m, lease = s.media[c["org_id"]][media_id], body.get("lease_id")
        live = c["lease_id"] is not None and c["lease_until"] > now
        if step == "claim":                                                                           # 8
            if m["state"] not in ("awaiting_conversion", "converting"):
                raise Refused(409, "wrong_state", f"This video is {m['state']}.")
            if lease is not None and not (live and lease == c["lease_id"]):
                raise Refused(409, "stale_lease", "This claim has run out or is not the current one.")
            if lease is None and live:
                raise Refused(409, "already_claimed", "Another run holds this video.")
            if lease is None:
                c["claims"] += 1
                if c["claims"] > MAX_CLAIMS:
                    m["state"], m["error"] = "conversion_failed", {"code": "too_many_attempts", "message": "Claimed six times without finishing."}
                    raise Refused(409, "too_many_attempts", "This video was claimed six times without finishing.")
                c["lease_id"], c["upload"] = new_id("lease"), None      # a new claim starts clean
            c["lease_until"], m["state"] = now + LEASE_S, "converting"
            return 200, {"lease_id": c["lease_id"], "original_url": self._link("get", m["original"]),
                         "lease_expires_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(c["lease_until"]))}
        if step == "complete" and m["state"] == "ready" and lease == c["lease_id"]:
            return 200, self._media_out(m)                             # a repeated complete answers the same item
        if step == "fail" and m["state"] == "conversion_failed" and lease == c["lease_id"]:
            return 200, {"media_id": media_id, "state": "conversion_failed"}      # a repeated fail is safe too
        if not (live and lease == c["lease_id"]) or m["state"] != "converting":
            raise Refused(409, "stale_lease", "This claim has run out or is not the current one.")
        if step == "web-copy":                                                                        # 9
            size, sha = body.get("bytes"), body.get("sha256")
            if not isinstance(size, int) or isinstance(size, bool) or size < 1 or not isinstance(sha, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", sha):
                raise Refused(422, "invalid_params", "bytes and sha256 (64 hex characters) of the finished web copy are required.")
            up = c["upload"]
            if up is None or (up["bytes"], up["sha256"]) != (size, sha):
                up = c["upload"] = {"bytes": size, "sha256": sha,
                                    "parts": [{"data": None} for _ in range(-(-size // s.part_bytes))]}
            return 200, {"part_bytes": s.part_bytes, "parts": [{"part_number": i + 1, "url": self._link("put", part)}
                                                               for i, part in enumerate(up["parts"])],
                         "parts_expire_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now + 3600))}
        if step == "complete":                                                                        # 10
            up = c["upload"]
            if missing := [k for k in MEASURED if body.get(k) in (None, "")]:
                raise Refused(422, "invalid_params", f"The measured web copy lacks {', '.join(missing)}.")
            given = body.get("parts")
            etags = {p.get("part_number"): p.get("etag") for p in given} if isinstance(given, list) and all(
                isinstance(p, dict) for p in given) else {}
            if up is None or any(part["data"] is None or etags.get(i + 1) != '"' + hashlib.md5(part["data"]).hexdigest() + '"'
                                 for i, part in enumerate(up["parts"])):
                raise Refused(409, "part_missing", "A part of the web copy is missing or its ETag is not the stored one.")
            data = b"".join(part["data"] for part in up["parts"])
            if len(data) != up["bytes"]:
                raise Refused(409, "size_mismatch", f"The stored web copy is {len(data)} bytes, not {up['bytes']}.")
            m.update({k: body[k] for k in MEASURED if k != "converter"}, state="ready", data=data, bytes=len(data),
                     sha256=up["sha256"], converter=body["converter"])
            return 200, self._media_out(m)
        if step == "fail":                                                                            # 11
            m["state"], m["error"] = "conversion_failed", {"code": str(body.get("code")), "message": str(body.get("message"))}
            return 200, {"media_id": media_id, "state": "conversion_failed"}
        raise Refused(404, "not_found", "No such conversion call.")

    def _checked_result_set(self, org_id: str, raw: bytes) -> tuple[dict, list[dict]]:
        """The manifest and files list of call 5, or Refused 422 naming what is wrong."""
        def no(why: str):
            return Refused(422, "invalid_params", why, "See docs/source/build4_data_api_request.md, Result sets.")
        try:
            body = json.loads(raw)
        except ValueError:
            raise Refused(400, "invalid_request", "The body is not JSON.") from None
        if not isinstance(body, dict):
            raise Refused(400, "invalid_request", "The body is not a JSON object.")
        files = body.pop("files", None)
        if missing := [k for k in MANIFEST if k not in body]:
            raise no(f"The manifest lacks {', '.join(missing)}.")
        if body["source"] not in ("auto_label", "model", "edge"):
            raise no("source must be auto_label, model or edge.")
        if not isinstance(files, list) or not files or not all(isinstance(f, dict) for f in files):
            raise no("files must be a list of at least one {name, bytes, sha256, content_type}.")
        names = [f.get("name") for f in files]
        if not all(isinstance(n, str) and NAME.fullmatch(n) for n in names) or len(set(names)) != len(names):
            raise no("Every file needs its own name of letters, digits, dot, _ and - (1 to 128).")
        if not all(isinstance(f.get("bytes"), int) and not isinstance(f["bytes"], bool) and f["bytes"] >= 0 for f in files):
            raise no("Every file needs bytes, a whole number.")
        ids = body["media_ids"]
        if not isinstance(ids, list) or not all(isinstance(m, str) and m in self.state.media[org_id] for m in ids):
            raise no("media_ids must list media items of this customer.")
        if not all(isinstance(f.get("content_type"), str) and f["content_type"] and f["content_type"] == f["content_type"].lower()
                   for f in files):
            raise no("Every file needs a lowercase content_type.")
        return body, files

    def _create_result_set(self, org_id: str) -> tuple[int, dict]:
        s, raw = self.state, self._body()
        key = self.headers.get("Idempotency-Key")
        if not key:
            raise Refused(400, "invalid_request", "The Idempotency-Key header is required.")
        digest = hashlib.sha256(raw).hexdigest()
        if (org_id, key) in s.idempotency:
            first_digest, rs_id = s.idempotency[(org_id, key)]
            if first_digest != digest:
                raise Refused(422, "idempotency_mismatch", "This Idempotency-Key was used with another body.")
            status = 200
        else:
            body, files = self._checked_result_set(org_id, raw)
            rs_id, status = new_id("rs"), 201
            s.result_sets[rs_id] = {"org_id": org_id, "state": "uploading", "manifest": body,
                                    "files": {f["name"]: {**f, "data": None} for f in files}}
            s.idempotency[(org_id, key)] = (digest, rs_id)
        rs = s.result_sets[rs_id]
        # as staging answers (2026-12-15; D179): each file's facts with its own upload link
        return status, {"result_set_id": rs_id, "state": rs["state"],
                        "files": [{**{k: f.get(k) for k in ("name", "bytes", "sha256", "content_type")},
                                   **({} if rs["state"] == "ready" else
                                      {"upload_url": self._link("put", f), "upload_url_expires_at": None})}
                                  for f in rs["files"].values()]}


class StandIn:
    def __init__(self, key: str, port: int = 0):
        self.state = State(key)
        self.httpd = ThreadingHTTPServer(("127.0.0.1", port), type("H", (Handler,), {"state": self.state}))
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.httpd.RequestHandlerClass.base = self.url

    def start(self) -> "StandIn":
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        return self

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--key-file", required=True, type=Path, help="a file holding the key the stand-in accepts")
    ap.add_argument("--port", type=int, default=8399)
    ap.add_argument("--media-dir", type=Path, help="files here become one demo customer's media")
    args = ap.parse_args()
    server = StandIn(args.key_file.read_text().strip(), args.port)
    if args.media_dir:
        org = server.state.add_org("Demo customer")
        cam = server.state.add_camera(org, "demo-camera-1")
        for f in sorted(p for p in args.media_dir.iterdir() if p.is_file() and not p.name.startswith(".")):
            ctype = mimetypes.guess_type(f.name)[0] or "application/octet-stream"
            server.state.add_media(org, f.read_bytes(), kind="video" if ctype.startswith("video/") else "image",
                                   content_type=ctype, camera_id=cam)
    print(f"stand-in dashboard data API on {server.url}{PREFIX} (Ctrl-C stops it)")
    try:
        server.httpd.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
