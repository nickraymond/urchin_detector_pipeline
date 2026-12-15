"""The dashboard's data API, as the laptop app calls it (Build 4; docs/source/build4_data_api_request.md).

    client = Client("https://<dashboard>", key)
    for org in client.orgs(): ...
    for item in client.media(org_id, camera_id=..., time_from=..., time_to=..., kind="image"): ...
    made = client.create_result_set(org_id, manifest, files, idempotency_key=...)
    client.complete_result_set(org_id, made["result_set_id"])
    for waiting in client.conversions(): ...                  # uploaded videos that need their web copy
    lease = client.claim_conversion(media_id)                 # then web_copy_links, complete_conversion / fail_conversion

Standard library only. Every failure is a CloudError with a code, a message and a recovery hint; none of them
ever carries the staff key. Files themselves move over the signed links these calls return (bites 2 and 4),
never through this class.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from typing import Iterator
from urllib.parse import quote, urlencode

from app.cloud import settings

PREFIX = "/api/v1/ml/local"       # Nick, 2026-12-13; /api/v1/ml itself is kept for the later remote version
ID = re.compile(r"[A-Za-z0-9_-]{1,64}")
PAGE = 100
HINTS = {
    401: "The dashboard refused the staff key. Fix: check the key in the staff key file, or ask for a new one.",
    403: "This staff key may not do that. Fix: it needs the data:read scope to read and ml:write to publish.",
    404: "The dashboard does not know that id, or it belongs to another customer.",
    409: "The dashboard says this is in the wrong state for that step, or another run holds it.",
    429: "The dashboard asked to slow down. Wait a minute and try again.",
}


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """API calls never follow a redirect: urllib would resend the Authorization header to wherever it points,
    another host or plain http included (QC PR 299, finding 1). The 3xx then surfaces as an HTTPError."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class CloudError(Exception):
    """A call that did not work: `code` (the API's, or one of ours), `status` (0 when no answer came)."""

    def __init__(self, code: str, message: str, hint: str = "", status: int = 0):
        super().__init__(f"{message} {hint}".strip())
        self.code, self.message, self.hint, self.status = code, message, hint, status


def _id(value: str, what: str) -> str:
    if not isinstance(value, str) or not ID.fullmatch(value):
        raise CloudError("bad_id", f"{what} {value!r} is not an id.",
                         "Ids hold letters, digits, _ and - only; use one the dashboard listed.")
    return value


class Client:
    def __init__(self, base_url: str, key: str, timeout: float = 30.0):
        if problem := settings.url_problem(base_url):
            raise CloudError("bad_url", problem)
        if not key or key != key.strip() or len(key.split()) != 1:
            raise CloudError("bad_key", "The staff key is empty or has spaces in it.",
                             "Fix: put the key alone on one line of the staff key file.")
        self.base, self._key, self.timeout = base_url.rstrip("/") + PREFIX, key, timeout
        self._opener = urllib.request.build_opener(_NoRedirect)

    # -- one request --------------------------------------------------------------------------------------
    def _request(self, method: str, path: str, query: dict | None = None, body: dict | None = None,
                 headers: dict | None = None) -> dict:
        url = self.base + path
        if query := {k: v for k, v in (query or {}).items() if v is not None}:
            url += "?" + urlencode(query)
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(url, data=data, method=method, headers={
            "Authorization": f"Bearer {self._key}", "Accept": "application/json",
            **({"Content-Type": "application/json"} if data is not None else {}), **(headers or {})})
        try:
            with self._opener.open(req, timeout=self.timeout) as resp:
                raw = resp.read()
        except urllib.error.HTTPError as e:
            if 300 <= e.code < 400:
                raise CloudError("redirected", f"The dashboard answered {method} {path} with a redirect ({e.code}). "
                                 "The app does not follow it, so the staff key is never sent to another address.",
                                 "Fix: set dashboard_url in config.local.toml to the dashboard's final https address.",
                                 e.code) from None
            raise self._api_error(e.code, e.read()) from None
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            reason = getattr(e, "reason", e)
            raise CloudError("unreachable", f"No answer from the dashboard at {self.base}: {reason}.",
                             "Check the internet connection and dashboard_url in config.local.toml.") from None
        try:
            answer = json.loads(raw) if raw else {}
        except ValueError:
            answer = None
        if not isinstance(answer, dict):
            raise CloudError("bad_answer", f"The dashboard's answer to {method} {path} was not a JSON object.",
                             "Is dashboard_url the dashboard itself? The data API lives under " + PREFIX + ".")
        return answer

    @staticmethod
    def _api_error(status: int, raw: bytes) -> CloudError:
        code, message, hint = f"http_{status}", f"The dashboard answered {status}.", ""
        try:
            err = json.loads(raw)["error"]
            code, message, hint = str(err.get("code") or code), str(err.get("message") or message), str(err.get("hint") or "")
        except (ValueError, KeyError, TypeError, AttributeError):
            pass
        return CloudError(code, message, hint or HINTS.get(status, ""), status)

    def _pages(self, path: str, query: dict | None = None) -> Iterator[dict]:
        cursor, seen = None, set()
        while True:
            page = self._request("GET", path, {**(query or {}), "limit": PAGE, "cursor": cursor})
            items, cursor = page.get("items"), page.get("next_cursor")
            if not isinstance(items, list):
                raise CloudError("bad_answer", f"The dashboard's answer to GET {path} has no items list.")
            yield from items
            if cursor is None:
                return
            if cursor in seen:      # a server that repeats a cursor would loop for ever
                raise CloudError("bad_answer", f"The dashboard repeated a page cursor on GET {path}.")
            seen.add(cursor)

    # -- the calls (numbers as in the request doc) ----------------------------------------------------------
    def orgs(self) -> Iterator[dict]:                                                            # 1
        return self._pages("/orgs")

    def cameras(self, org_id: str) -> Iterator[dict]:                                            # 2
        return self._pages(f"/orgs/{_id(org_id, 'Customer')}/cameras")

    def media(self, org_id: str, camera_id: str | None = None, time_from: str | None = None,
              time_to: str | None = None, kind: str | None = None) -> Iterator[dict]:            # 3
        if kind not in (None, "image", "video"):
            raise CloudError("bad_kind", f"Media kind {kind!r} is not image or video.")
        return self._pages(f"/orgs/{_id(org_id, 'Customer')}/media",
                           {"camera_id": camera_id, "from": time_from, "to": time_to, "kind": kind})

    def media_item(self, org_id: str, media_id: str) -> dict:                                    # 4
        return self._request("GET", f"/orgs/{_id(org_id, 'Customer')}/media/{_id(media_id, 'Media')}")

    def create_result_set(self, org_id: str, manifest: dict, files: list[dict], idempotency_key: str) -> dict:   # 5
        return self._request("POST", f"/orgs/{_id(org_id, 'Customer')}/result-sets",
                             body={**manifest, "files": files},
                             headers={"Idempotency-Key": quote(idempotency_key, safe="")})

    def complete_result_set(self, org_id: str, result_set_id: str) -> dict:                      # 6
        return self._request("POST", f"/orgs/{_id(org_id, 'Customer')}/result-sets/"
                                     f"{_id(result_set_id, 'Result set')}/complete", body={})

    def result_set(self, org_id: str, result_set_id: str) -> dict:                               # 12
        """The set as call 6 answers it; once ready, each `files[]` row has a `download_url` (D181)."""
        return self._request("GET", f"/orgs/{_id(org_id, 'Customer')}/result-sets/{_id(result_set_id, 'Result set')}")

    def delete_result_set(self, org_id: str, result_set_id: str) -> None:                        # 13
        """Removes the set, its files and its idempotency key on the dashboard. A set already gone is fine."""
        try:
            self._request("DELETE", f"/orgs/{_id(org_id, 'Customer')}/result-sets/{_id(result_set_id, 'Result set')}")
        except CloudError as e:
            if e.status != 404 or e.code in ("not_found", "http_404"):      # no such call is not "already gone"
                raise

    # -- uploaded videos waiting for their web copy (dashboard doc "ML_worker_local", 2026-12-14; D168) -----
    def conversions(self) -> Iterator[dict]:                                                     # 7
        return self._pages("/conversions")

    def claim_conversion(self, media_id: str, lease_id: str | None = None) -> dict:              # 8
        """Claim a waiting video for 30 minutes, or renew the claim when `lease_id` is given."""
        return self._request("POST", f"/conversions/{_id(media_id, 'Media')}/claim",
                             body={} if lease_id is None else {"lease_id": lease_id})

    def web_copy_links(self, media_id: str, lease_id: str, size: int, sha256: str) -> dict:      # 9
        """Upload links for the finished web copy, one per part. Asking again gives fresh links."""
        return self._request("POST", f"/conversions/{_id(media_id, 'Media')}/web-copy",
                             body={"lease_id": lease_id, "bytes": size, "sha256": sha256})

    def complete_conversion(self, media_id: str, lease_id: str, parts: list[dict], measured: dict) -> dict:   # 10
        """`parts` = [{part_number, etag}]; `measured` = width, height, fps, frame_count, duration_s, converter,
        all read from the web copy itself."""
        return self._request("POST", f"/conversions/{_id(media_id, 'Media')}/complete",
                             body={**measured, "lease_id": lease_id, "parts": parts})

    def fail_conversion(self, media_id: str, lease_id: str, code: str, message: str) -> dict:    # 11
        return self._request("POST", f"/conversions/{_id(media_id, 'Media')}/fail",
                             body={"lease_id": lease_id, "code": code, "message": message})
