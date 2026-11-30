"""TRACKER S8 (QE PR 90): a model trained on, or started from, outside data carries each source's attribution text,
shown in the model list and the run record. Synthetic recipes only."""

import re
from pathlib import Path

import pytest

from app.datasets import outside
from app.train import models, starting

URCHINBOT = {"key": "urchinbot", "licence": "CC-BY-4.0", "attribution": outside.BY_KEY["urchinbot"]["attribution"]}


def tpl_attribution(name: str) -> str:
    """The "Attribution to carry with anything trained on it" text of a source in THIRD_PARTY_LICENSES."""
    text = (Path(__file__).parents[1] / "THIRD_PARTY_LICENSES").read_text()
    block = text.split("Outside data (Build 2", 1)[1].split(f"\n{name} —", 1)[1]
    m = re.search(r"Attribution to carry with anything trained on it:(.*?)\n  [A-Z][A-Za-z ]+:", block, re.S)
    return " ".join(m.group(1).split()).rstrip(".")       # the sentence's own full stop


def test_every_allowed_source_has_the_attribution_recorded_in_third_party_licenses():
    allowed = [s for s in outside.SOURCES if s.get("allowed")]
    assert allowed and [s["key"] for s in allowed] == ["urchinbot"]
    assert outside.BY_KEY["urchinbot"]["attribution"] == tpl_attribution("Urchinbot")
    assert "licenses/urchinbot.md" in outside.BY_KEY["urchinbot"]["attribution_source"]
    assert outside.attribution_of("urchinbot") == URCHINBOT


def test_a_source_without_recorded_attribution_is_refused(monkeypatch):
    monkeypatch.setitem(outside.BY_KEY, "nameless", {"key": "nameless", "licence": "CC-BY-4.0", "allowed": True})
    with pytest.raises(ValueError, match="no recorded attribution text"):
        outside.attribution_of("nameless")
    with pytest.raises(ValueError, match="no recorded attribution text"):
        outside.attribution_of("not-a-source")


def test_attributions_gathers_runs_and_starting_weights_once_each_old_records_included():
    old = {"key": "urchinbot", "licence": "CC-BY-4.0"}                    # recorded before attribution was stored
    train = {"recorded": [{"outside_used": [old]}, {"outside_used": [URCHINBOT]}],
             "start": {"kind": "pretrained", "sources": [URCHINBOT]}}
    assert outside.attributions(train) == [URCHINBOT]
    assert outside.attributions({"recorded": [{}], "start": {"kind": "scratch", "licences": []}}) == []
    assert outside.attributions({"start": {"kind": "pretrained", "sources": [old]}}) == [URCHINBOT]


def test_a_pretrained_start_carries_attribution_down_the_whole_chain(monkeypatch):
    other = {"key": "other", "name": "Other", "allowed": True, "licence": "CC0-1.0", "attribution": "Other set, CC0"}
    monkeypatch.setitem(outside.BY_KEY, "other", other)
    grand = starting.record({"kind": "pretrained", "model": "m1"},
                            {"m1": {"outside": [{"key": "other", "licence": "CC0-1.0"}], "start": None}})
    assert grand["sources"] == [{"key": "other", "licence": "CC0-1.0", "attribution": "Other set, CC0"}]
    rec = starting.record({"kind": "pretrained", "model": "m2"},
                          {"m2": {"outside": [{"key": "urchinbot", "licence": "CC-BY-4.0"}], "start": grand}})
    assert rec["sources"] == [URCHINBOT, grand["sources"][0]] and rec["licences"] == ["CC-BY-4.0", "CC0-1.0"]


def recipe(**train):
    return {"arch": {"kind": "detector", "family": "fake", "size": "tiny", "classes": ["purple urchin"]},
            "train": {"model_type": "fake-tiny", "data": "project", "dataset": {"version": 1, "hash": "h" * 64},
                      "class_ids": [1], "tile": 64, "epochs": 3, "seed": 0, **train}}


def test_the_model_list_and_the_run_record_show_the_attribution(tmp_path):
    from tests.test_dataset_loaders import frozen
    from tests.test_preview import make_project
    client, folder = make_project(tmp_path, 1)
    frozen(folder)
    models.create(folder, "fake-tiny-64-c1", recipe(start={"kind": "pretrained", "model": "m0",
                                                            "licences": ["CC-BY-4.0"], "sources": [URCHINBOT]}))
    models.create(folder, "fake-tiny-64-c1", recipe(start={"kind": "scratch", "licences": []}))
    text = URCHINBOT["attribution"]
    listing = client.get("/p/p/models").text
    assert listing.count(text) == 1 and "Outside data, urchinbot (CC-BY-4.0): " + text in listing
    shown = client.get("/p/p/train?model=m1-fake-tiny-64-c1").text
    assert "Outside data, urchinbot (CC-BY-4.0), through its starting weights. Attribution: " + text in shown
    assert text not in client.get("/p/p/train?model=m2-fake-tiny-64-c1").text            # from scratch: none
