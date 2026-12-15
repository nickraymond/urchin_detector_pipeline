"""Publish one result set to the dashboard (Build 4, SI bite 4; D162; calls 5 and 6).

    folder = prepare(project / "published", annotations, manifest, org_id)   # writes the set to disk first
    done = publish(client, folder)                                           # create, upload, complete

A set is written to its own folder before anything is sent, so a publish that stops half way (no network, the
laptop closed) is finished by calling publish() on the same folder again: the same Idempotency-Key gives the
same result set and fresh upload links. A set that the dashboard has marked ready is never sent again and never
changed; publishing new labels makes a new set in a new folder.

Standard library only. Files travel over the signed links of call 5; the staff key is never sent to them.
"""

from __future__ import annotations

import hashlib
import json
import os
import urllib.error
import urllib.request
from pathlib import Path

from app.cloud import fetch, resultset
from app.cloud.client import ID, Client, CloudError

STATE = "publish.json"
MANIFEST = "manifest.json"


def _write(path: Path, data: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1))
    os.replace(tmp, path)


def prepare(root: Path, annotations: dict, manifest: dict, org_id: str) -> Path:
    """Write one result set under `root`, in a folder named by the content's hash. Returns that folder."""
    if not isinstance(org_id, str) or not ID.fullmatch(org_id):
        raise CloudError("bad_id", f"Customer {org_id!r} is not an id.")
    # The name is the hash of the labels themselves, without the time the set was built: two clicks on Publish
    # with nothing changed give one set, not two (QC PR 305).
    same = {"images": annotations.get("images"), "annotations": annotations.get("annotations"),
            "categories": annotations.get("categories"), "org_id": org_id,
            "manifest": {k: v for k, v in manifest.items() if k != "produced_at"}}
    key = hashlib.sha256(json.dumps(same, separators=(",", ":"), sort_keys=True).encode()).hexdigest()[:32]
    folder = Path(root) / key
    if (folder / STATE).exists():
        return folder                   # the same labels were prepared before: publish() finishes or reports them
    files = resultset.write(folder, annotations)
    _write(folder / MANIFEST, manifest)
    _write(folder / STATE, {"org_id": org_id, "idempotency_key": key, "files": files, "state": "prepared",
                            "result_set_id": None})
    return folder


def _put(url: str, path: Path, content_type: str, timeout: float = 600.0) -> None:
    """Stream the file to its signed link, with the content type call 5 was told (a signed link may require it)."""
    if problem := fetch.link_problem(url):
        raise CloudError("bad_link", f"The dashboard gave an upload link the app will not open: {problem}")
    try:
        with open(path, "rb") as body:
            req = urllib.request.Request(url, data=body, method="PUT", headers={
                "Content-Type": content_type, "Content-Length": str(path.stat().st_size)})
            with fetch._opener.open(req, timeout=timeout):
                pass
    except urllib.error.HTTPError as e:
        raise CloudError("link_refused", f"The upload link for {path.name} answered {e.code}.",
                         "Links last an hour; fresh ones are asked for once.", e.code) from None
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise CloudError("upload_failed", f"Uploading {path.name} stopped: {getattr(e, 'reason', e)}.",
                         "Check the connection, then publish again; it carries on with the same result set.") from None


def _links(made: dict) -> dict:
    """File name -> its upload link, from call 5's answer. The dashboard lists them as `files[].upload_url`
    (staging, 2026-12-15; D179); the first stand-in listed `uploads[].url`, still read."""
    rows = [u for k in ("uploads", "files") for u in (made.get(k) if isinstance(made.get(k), list) else [])
            if isinstance(u, dict)]
    return {u.get("name"): u.get("upload_url") or u.get("url") for u in rows
            if isinstance(u.get("upload_url") or u.get("url"), str)}


def _send(client: Client, folder: Path, state: dict, manifest: dict) -> dict:
    made = client.create_result_set(state["org_id"], manifest, state["files"], state["idempotency_key"])
    rs_id = made.get("result_set_id")
    if not isinstance(rs_id, str) or not ID.fullmatch(rs_id):
        raise CloudError("bad_answer", "The dashboard's answer has no result_set_id.")
    if state["result_set_id"] not in (None, rs_id):
        raise CloudError("bad_answer", "The dashboard gave this set a different id than before.",
                         "Nothing more was sent and the set on disk is unchanged. If the first try was long ago, "
                         "the dashboard may have forgotten it: change nothing and tell its owner, or publish the "
                         "project again after any change to the labels, which prepares a new set.")
    state.update(result_set_id=rs_id, state="uploading")
    _write(folder / STATE, state)       # before any upload: a stop from here on carries on with this id
    if made.get("state") == "ready":       # completed on an earlier try whose answer never arrived
        state["state"] = "ready"
        return state
    links = _links(made)
    for f in state["files"]:
        if f["name"] not in links:
            raise CloudError("bad_answer", f"The dashboard gave no upload link for {f['name']}.")
        _put(links[f["name"]], folder / f["name"], f["content_type"])
    return state


def publish(client: Client, folder: Path) -> dict:
    """Send the set prepared in `folder`. Returns its state record: {"org_id", "result_set_id", "state": "ready", ...}.
    Raises CloudError; the folder then holds how far it got, and calling again carries on."""
    folder = Path(folder)
    try:
        state, manifest = json.loads((folder / STATE).read_text()), json.loads((folder / MANIFEST).read_text())
        files = state["files"]
        if not all((folder / f["name"]).stat().st_size == f["bytes"]
                   and fetch.file_sha256(folder / f["name"]) == f["sha256"] for f in files):
            raise ValueError("a file changed")
    except (OSError, ValueError, KeyError, TypeError):
        raise CloudError("bad_record", f"The result set in {folder} is incomplete or was changed after it was made.",
                         "Publish from the project again; that prepares a new set.") from None
    if state["state"] == "ready":
        return state                    # published before: never sent twice, never changed
    try:
        state = _send(client, folder, state, manifest)
    except CloudError as e:
        if e.code != "link_refused":
            raise
        state = _send(client, folder, state, manifest)      # the links may have run out: one fresh set
    if state["state"] != "ready":
        if client.complete_result_set(state["org_id"], state["result_set_id"]).get("state") != "ready":
            raise CloudError("bad_answer", "The dashboard did not mark the result set ready.")
        state["state"] = "ready"
    _write(folder / STATE, state)
    return state
