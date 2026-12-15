"""Build 4, SI bite 4: Publish against the stand-in (app/cloud/publish.py). No image; the labels are a tiny dict."""

import json

import pytest

from app.cloud import publish
from app.cloud.client import Client, CloudError
from app.cloud.standin import StandIn

KEY = "nrk_test_key_123"


@pytest.fixture
def server():
    s = StandIn(KEY).start()
    yield s
    s.stop()


@pytest.fixture
def setup(server, tmp_path):
    org = server.state.add_org("Bay team")
    media_id = server.state.add_media(org, b"\xff\xd8\xffjpeg", camera_id="c1")
    manifest = {"source": "auto_label", "generator": {"owl": "owlv2", "sam": "sam3", "rules": "v2"}, "model_version": "",
                "classes": [{"id": 1, "name": "ship"}], "produced_at": "2026-12-14T08:00:00Z",
                "produced_by": "tester@laptop", "review": "none", "media_ids": [media_id]}
    doc = {"info": manifest, "images": [{"id": 1, "media_id": media_id}], "annotations": [], "categories": []}
    return Client(server.url, KEY, timeout=5), org, doc, manifest, tmp_path / "published"


def test_a_set_is_prepared_sent_completed_and_never_sent_twice(server, setup):
    client, org, doc, manifest, root = setup
    folder = publish.prepare(root, doc, manifest, org)
    assert json.loads((folder / "publish.json").read_text())["state"] == "prepared"
    done = publish.publish(client, folder)
    (rs_id, rs), = server.state.result_sets.items()
    assert done["state"] == "ready" and done["result_set_id"] == rs_id and rs["state"] == "ready"
    assert rs["files"]["annotations.coco.json"]["data"] == (folder / "annotations.coco.json").read_bytes()
    assert rs["files"]["annotations.coco.json"]["content_type_sent"] == "application/json"
    assert rs["manifest"]["review"] == "none"
    server.stop()                                   # a ready set needs no dashboard: nothing is sent again
    assert publish.publish(client, folder)["result_set_id"] == rs_id
    later = {**manifest, "produced_at": "2026-12-15T09:30:00Z"}       # built again later, nothing else changed
    assert publish.prepare(root, {**doc, "info": later}, later, org) == folder      # the same labels: the same folder
    assert publish.prepare(root, doc, {**manifest, "review": "full"}, org) != folder


def test_a_publish_that_stopped_carries_on_with_the_same_set(server, setup):
    client, org, doc, manifest, root = setup
    folder = publish.prepare(root, doc, manifest, org)
    server.state.links_dead = True                  # every upload link answers 403, fresh ones too
    with pytest.raises(CloudError) as e:
        publish.publish(client, folder)
    assert e.value.code == "link_refused"
    state = json.loads((folder / "publish.json").read_text())
    assert state["state"] == "uploading" and state["result_set_id"]
    server.state.links_dead = False
    done = publish.publish(client, folder)
    assert done["state"] == "ready" and done["result_set_id"] == state["result_set_id"]
    assert len(server.state.result_sets) == 1       # one set, not two


def test_a_set_completed_on_the_dashboard_but_not_recorded_here_is_just_recorded(server, setup):
    client, org, doc, manifest, root = setup
    folder = publish.prepare(root, doc, manifest, org)
    done = publish.publish(client, folder)
    (folder / "publish.json").write_text(json.dumps({**done, "state": "uploading"}))    # as if the answer was lost
    again = publish.publish(client, folder)
    assert again["state"] == "ready" and again["result_set_id"] == done["result_set_id"]
    assert len(server.state.result_sets) == 1


def test_new_labels_make_a_new_set_and_a_changed_file_is_refused(server, setup):
    client, org, doc, manifest, root = setup
    first = publish.prepare(root, doc, manifest, org)
    publish.publish(client, first)
    second = publish.prepare(root, {**doc, "annotations": [{"id": 1}]}, manifest, org)
    assert second != first
    publish.publish(client, second)
    assert len(server.state.result_sets) == 2
    third = publish.prepare(root, {**doc, "annotations": [{"id": 2}]}, manifest, org)
    (third / "annotations.coco.json").write_text("{}")
    with pytest.raises(CloudError) as e:
        publish.publish(client, third)
    assert e.value.code == "bad_record" and len(server.state.result_sets) == 2
    with pytest.raises(CloudError):
        publish.prepare(root, doc, manifest, "not an id")


def test_an_upload_link_takes_only_the_content_type_it_was_signed_with(server, setup):
    client, org, doc, manifest, root = setup
    folder = publish.prepare(root, doc, manifest, org)
    state = json.loads((folder / "publish.json").read_text())
    made = client.create_result_set(org, manifest, state["files"], state["idempotency_key"])
    with pytest.raises(CloudError) as e:            # as R2 does: another header is a 403 (dashboard lead, 2026-12-14)
        publish._put(made["files"][0]["upload_url"], folder / "annotations.coco.json", "Application/JSON")
    assert e.value.code == "link_refused" and e.value.status == 403
    assert publish.publish(client, folder)["state"] == "ready"
    with pytest.raises(CloudError):                 # call 5 refuses a content type that is not lowercase
        client.create_result_set(org, manifest, [{**state["files"][0], "content_type": "Application/JSON"}], "k2")


def test_upload_links_are_read_as_staging_lists_them_and_as_the_first_stand_in_did(server, setup):
    client, org, doc, manifest, root = setup
    folder = publish.prepare(root, doc, manifest, org)
    state = json.loads((folder / "publish.json").read_text())
    made = client.create_result_set(org, manifest, state["files"], state["idempotency_key"])
    row = made["files"][0]                          # staging's shape (2026-12-15; D179)
    assert set(row) >= {"name", "bytes", "sha256", "content_type", "upload_url", "upload_url_expires_at"}
    assert "uploads" not in made and publish._links(made) == {"annotations.coco.json": row["upload_url"]}
    assert publish._links({"uploads": [{"name": "a.json", "url": "http://x/a"}]}) == {"a.json": "http://x/a"}
    assert publish._links({"files": [{"name": "a.json", "bytes": 3}], "uploads": None}) == {}      # ready: no links
    assert publish._links({"files": "nonsense"}) == {}
    assert publish.publish(client, folder)["state"] == "ready"
    again = client.create_result_set(org, manifest, state["files"], state["idempotency_key"])
    assert again["state"] == "ready" and all("upload_url" not in f for f in again["files"])
