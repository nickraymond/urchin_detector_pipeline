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


def test_a_ready_set_reads_back_the_same_and_a_changed_one_does_not(server, setup):
    client, org, doc, manifest, root = setup
    folder = publish.prepare(root, doc, manifest, org)
    with pytest.raises(CloudError):                 # nothing sent yet: there is no set to read
        publish.check(client, folder)
    publish.publish(client, folder)
    assert publish.check(client, folder) == 1 and not list(folder.glob("*.readback*"))
    (rs,) = server.state.result_sets.values()
    stored = rs["files"]["annotations.coco.json"]
    stored["data"] = stored["data"][:-1] + b"X"     # the stored file is not the one sent
    with pytest.raises(CloudError) as e:
        publish.check(client, folder)
    assert e.value.code == "not_same" and not list(folder.glob("*.readback*"))
    stored["sha256"] = "0" * 64                     # the dashboard lists another checksum
    with pytest.raises(CloudError) as e:
        publish.check(client, folder)
    assert e.value.code == "not_same"


def test_a_withdrawn_set_is_gone_on_the_dashboard_and_publishes_again_as_a_new_one(server, setup):
    client, org, doc, manifest, root = setup
    folder = publish.prepare(root, doc, manifest, org)
    first = publish.publish(client, folder)["result_set_id"]
    state = publish.withdraw(client, folder)
    assert server.state.result_sets == {} and server.state.idempotency == {}
    assert (state["state"], state["result_set_id"], state["withdrawn"]) == ("withdrawn", None, [first])
    assert (folder / "annotations.coco.json").is_file()                 # the labels on disk stay
    assert publish.withdraw(client, folder)["withdrawn"] == [first]     # again: nothing to delete, no error
    assert publish.prepare(root, doc, manifest, org) == folder
    second = publish.publish(client, folder)
    assert second["state"] == "ready" and second["result_set_id"] != first and second["withdrawn"] == [first]
    assert publish.check(client, folder) == 1


def test_a_set_stuck_in_uploading_can_be_withdrawn_and_one_already_gone_is_fine(server, setup):
    client, org, doc, manifest, root = setup
    folder = publish.prepare(root, doc, manifest, org)
    server.state.links_dead = True
    with pytest.raises(CloudError):
        publish.publish(client, folder)
    (stuck,) = server.state.result_sets
    server.state.links_dead = False
    server.state.result_sets.clear()                # someone deleted it on the dashboard already
    assert publish.withdraw(client, folder)["withdrawn"] == [stuck]
    assert client.delete_result_set(org, "rs_" + "a" * 22) is None      # unknown to the dashboard: already gone


def test_a_dashboard_without_the_delete_call_is_an_error_not_a_success(setup, monkeypatch):
    client, org, doc, manifest, root = setup
    def no_call(method, path, *a, **k):
        raise CloudError("http_404", "The dashboard answered 404.", "", 404)
    monkeypatch.setattr(client, "_request", no_call)
    with pytest.raises(CloudError):
        client.delete_result_set(org, "rs_" + "a" * 22)
