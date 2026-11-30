"""D118 (Lead call, lead 6): YOLOX-Nano with ReLU6 in place of SiLU, a model type variant for full-int8 board files."""

import pytest

from app import modeldefs
from app.modeldefs import yolox
from app.train import job as train_job


def test_the_variant_has_its_own_key_and_checks():
    a = yolox.arch("nano", 256, ["urchin"], act="relu6")
    assert modeldefs.arch_key(a) == "yolox-nano-relu6-conv-256-c1" and modeldefs.check(a) == []
    assert modeldefs.arch_key(yolox.arch("nano", 256, ["urchin"])) == "yolox-nano-conv-256-c1"   # SiLU's key unchanged
    bad = {**a, "variant": {"stem": "conv", "act": "gelu"}}
    assert any("act must be one of relu6" in p for p in modeldefs.check(bad))


def test_the_train_page_offers_it_with_the_same_recipe_as_nano():
    t = train_job.MODEL_TYPES["yolox-nano-relu6-conv"]
    nano = train_job.MODEL_TYPES["yolox-nano-conv"]
    assert t["defaults"] == nano["defaults"] and t["trainer"] == "yolox" and "ReLU6" in t["name"]
    manifest = {"number": 2, "hash": "h", "classes": [{"id": 1, "name": "a", "kind": "object"}],
                "outside": [{"key": "urchinbot", "licence": "CC-BY-4.0"}]}
    key, rec = train_job.build_recipe("yolox-nano-relu6-conv", {"data": "outside"}, manifest, [1], {"kind": "scratch"})
    assert key == "yolox-nano-relu6-conv-256-c1" and rec["arch"]["variant"] == {"stem": "conv", "act": "relu6"}


@pytest.mark.skipif(not (modeldefs.tools_dir() / "third_party" / "YOLOX" / "yolox" / "__init__.py").is_file(),
                    reason="YOLOX checkout not found under tools_dir/third_party (set the tools up)")
def test_every_silu_becomes_relu6_and_the_export_keeps_its_maps():
    import torch
    from torch import nn
    a = yolox.arch("nano", 256, ["urchin"], act="relu6")
    m = yolox.build_model(a)
    kinds = {type(x).__name__ for x in m.modules()}
    assert "SiLU" not in kinds and "ReLU6" in kinds
    plain = yolox.build_model(yolox.arch("nano", 256, ["urchin"]))
    assert sum(isinstance(x, nn.ReLU6) for x in m.modules()) == sum(type(x).__name__ == "SiLU" for x in plain.modules())
    assert m.state_dict().keys() == plain.state_dict().keys()            # same weights layout: only the activations differ
    with torch.no_grad():
        outs = yolox.build(a)(torch.rand(1, 3, 256, 256) * 255)
    assert [tuple(o.shape) for o in outs] == [(1, 6, 32, 32), (1, 6, 16, 16), (1, 6, 8, 8)]
