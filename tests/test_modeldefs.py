"""app/modeldefs (D51, D54): candidates as data, folder names, checks. No model is built here unless
YOLOX's code and its imports are on this machine (the conversion environment); CI-style runs skip that."""

import ast
import importlib.util
from pathlib import Path

import pytest

from app import modeldefs
from app.modeldefs import yolox

PKG = Path(modeldefs.__file__).parent
PERMISSIVE = ("Apache-2.0", "MIT", "BSD-3-Clause", "own code", "Apache-2.0 (YOLOX) + own code")


def _yolox_here() -> bool:
    return ((modeldefs.tools_dir() / "third_party" / "YOLOX").is_dir()
            and all(importlib.util.find_spec(m) for m in ("torch", "loguru", "tabulate", "cv2")))


def test_modeldefs_imports_nothing_else_from_app():
    for path in PKG.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            names = ([a.name for a in node.names] if isinstance(node, ast.Import)
                     else [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
            for name in names:
                assert not name.startswith("app") or name.startswith("app.modeldefs"), (path.name, name)


def test_no_file_imports_torch_or_model_code_at_module_level():
    """candidates() imports every family's file; none may load torch or third-party model code."""
    for path in PKG.glob("*.py"):
        top = [n for n in ast.parse(path.read_text()).body if isinstance(n, (ast.Import, ast.ImportFrom))]
        for n in top:
            assert not any(word in ast.dump(n) for word in ("torch", "yolox.", "rfdetr'")), (path.name, ast.dump(n))


def test_detector_candidates_are_complete_recipes():
    cands = modeldefs.candidates("detector")
    keys = [modeldefs.arch_key(a) for a in cands]
    assert "yolox-nano-conv-256-c5" in keys and "yolox-tiny-conv-256-c5" in keys
    assert len(set(keys)) == len(keys)
    for a in cands:
        assert modeldefs.check(a) == []
        assert a["classes"] == modeldefs.BUILD2_CLASSES
        if a["family"] == "rfdetrplus":      # SPEC hard constraint 6: evaluation only, always marked
            assert (a["licence"], a["licence_mark"]) == ("PML-1.0", "Roboflow licence")
        else:
            assert a["licence"] in PERMISSIVE and a["licence_mark"] is None
        assert len(a["code"]["commit"]) == 40 or a["code"]["commit"].startswith("pip:")
        assert modeldefs.export_settings(a)["env"] in ("convert-venv", "rfdetr-tflite-venv", "rfdetr-plus-tflite-venv", "mmdet-venv")
    assert {"rfdetr-nano-384-c5", "rfdetr-nano-256-c5"} <= set(keys)
    # S7 bite 9 (D96): YOLOX Nano at four input sizes for the tile-size sweep; Tiny keeps its two
    assert [k for k in keys if k.startswith("yolox-nano-conv-") and "-p2-" not in k] == [
        f"yolox-nano-conv-{px}-c5" for px in (192, 256, 320, 416)]
    # D97: Nano + P2 at the same four sizes
    assert [k for k in keys if k.startswith("yolox-nano-conv-p2-")] == [
        f"yolox-nano-conv-p2-{px}-c5" for px in (192, 256, 320, 416)]
    assert not any("tiny-conv-p2" in k for k in keys)
    assert [k for k in keys if k.startswith("yolox-tiny-conv-")] == ["yolox-tiny-conv-256-c5", "yolox-tiny-conv-320-c5"]
    assert [k for k in keys if k.startswith("yolox-s-conv-")] == ["yolox-s-conv-256-c5"]      # D210
    keys = [modeldefs.arch_key(a) for a in modeldefs.candidates("instance")]
    assert keys == ["rfdetr-seg-nano-312-c5", "yoloxproto-nano-conv-256-c5", "yoloxproto-tiny-conv-256-c5",
                    "yoloxproto-s-conv-256-c5", "rtmdetins-tiny-256-c5"]
    for a in modeldefs.candidates("instance"):
        assert modeldefs.check(a) == [] and a["licence"] in PERMISSIVE and a["licence_mark"] is None


def test_instance_candidate_checks():
    from app.modeldefs import rfdetr, yoloxproto
    seg = rfdetr.seg_arch(312, ["x"])
    assert seg["outputs"]["names"] == ["dets", "labels", "masks"]
    assert any("multiple of 12" in p for p in modeldefs.check({**seg, "input": [320, 320]}))
    assert any("only RF-DETR's Apache-2.0 sizes" in p for p in modeldefs.check({**seg, "kind": "detector"}))
    assert any("only RF-DETR's Apache-2.0 sizes" in p for p in modeldefs.check({**rfdetr.arch(384, ["x"]), "kind": "instance"}))
    proto = yoloxproto.arch("nano", 256, ["x"])
    assert proto["outputs"]["names"][-1] == "protos" and proto["licence"] == "Apache-2.0 (YOLOX) + own code"
    assert "not trained anywhere yet" in proto["note"] and "note" not in seg
    assert any("multiples of 32" in p for p in modeldefs.check({**proto, "input": [250, 250]}))


@pytest.mark.skipif(not _yolox_here(), reason="YOLOX's code or its imports are not in this environment")
def test_yolox_proto_builds_with_coefficients_and_prototypes():
    import torch
    from app.modeldefs import yoloxproto
    a = yoloxproto.arch("nano", 256, modeldefs.BUILD2_CLASSES)
    *maps, protos = modeldefs.build(a)(torch.zeros(1, 3, 256, 256))
    assert [tuple(o.shape) for o in maps] == [(1, 10 + yoloxproto.PROTOS, 256 // s, 256 // s) for s in (8, 16, 32)]
    assert tuple(protos.shape) == (1, yoloxproto.PROTOS, 64, 64)


def test_segmenter_candidates_build_untrained_and_give_one_scores_map():
    """torchvision and the plain net need only torch + torchvision, which the app's environment has."""
    import torch
    cands = modeldefs.candidates("segmenter")
    keys = [modeldefs.arch_key(a) for a in cands]
    assert keys == ["tvseg-lraspp-mnv3l-256-c6", "tvseg-deeplabv3-mnv3l-256-c6", "plainseg-s-256-c6", "plainseg-m-256-c6"]
    for a in cands:
        assert modeldefs.check(a) == [] and a["classes"][-1] == "other" and a["licence"] in PERMISSIVE
        assert ("own untrained design" in a.get("note", "")) == (a["family"] == "plainseg")
        model = modeldefs.build(a)
        assert not model.training
        with torch.no_grad():
            out = model(torch.zeros(1, 3, 256, 256))
        side = 256 // a["outputs"].get("stride", 1)
        assert tuple(out.shape) == (1, 6, side, side), modeldefs.arch_key(a)


def test_plain_segmenter_uses_only_the_layer_types_it_promises():
    from torch import nn
    from app.modeldefs import plainseg
    allowed = (nn.Conv2d, nn.BatchNorm2d, nn.ReLU6, nn.Upsample, nn.Sequential)
    model = plainseg.build(plainseg.arch("s", 256, modeldefs.SEGMENTER_CLASSES))
    odd = {type(m).__name__ for m in model.modules() if m is not model and not isinstance(m, allowed)}
    assert odd == set()


def test_segmenter_checks():
    from app.modeldefs import plainseg, tvseg
    assert any("multiples of 32" in p for p in modeldefs.check(tvseg.arch("lraspp-mnv3l", 250, ["a", "other"])))
    assert any("one of" in p for p in modeldefs.check(tvseg.arch("fcn", 256, ["a", "other"])))
    assert any("multiples of 16" in p for p in modeldefs.check(plainseg.arch("s", 250, ["a", "other"])))
    assert any("one of" in p for p in modeldefs.check(plainseg.arch("xl", 256, ["a", "other"])))


def test_arch_key_shapes():
    a = yolox.arch("nano", 256, ["x"])
    assert modeldefs.arch_key(a) == "yolox-nano-conv-256-c1"
    a["input"] = [192, 256]
    assert modeldefs.arch_key(a) == "yolox-nano-conv-192x256-c1"
    a["family"] = "Bad Name"
    with pytest.raises(modeldefs.ModelDefError):
        modeldefs.arch_key(a)


@pytest.mark.parametrize("change, word", [
    ({"kind": "classifier"}, "kind"),
    ({"family": "yolov8"}, "not in the app"),
    ({"input": [250, 256]}, "multiples of 32"),
    ({"input": 256}, "height, width"),
    ({"classes": []}, "no classes"),
    ({"classes": 5}, "list of class names"),
    ({"classes": "abc"}, "list of class names"),
    ({"classes": ["x", 3]}, "list of class names"),
    ({"code": "x"}, "table of names"),
    ({"variant": "conv"}, "table of names"),
    ({"size": "huge"}, "size"),
    ({"variant": {"stem": "focus"}}, "plain first layer"),
    ({"code": {"repo": "x"}}, "repo and commit"),
])
def test_check_says_what_is_wrong(change, word):
    a = {**yolox.arch("nano", 256, ["x"]), **change}
    problems = modeldefs.check(a)
    assert problems and any(word in p for p in problems), problems
    with pytest.raises(modeldefs.ModelDefError):
        modeldefs.build(a)


def test_rtmdet_ins_recipe_and_checks():
    """Bite 2c-ii: a published conv instance segmenter; Apache-2.0, its own tool environment, the known-good route."""
    from app.modeldefs import rtmdetins
    a = rtmdetins.arch(256, modeldefs.BUILD2_CLASSES)
    assert modeldefs.check(a) == [] and modeldefs.arch_key(a) == "rtmdetins-tiny-256-c5"
    assert (a["kind"], a["licence"], a["licence_mark"], a.get("note")) == ("instance", "Apache-2.0", None, None)
    assert modeldefs.export_settings(a) == {"env": "mmdet-venv", "opset": 13, "simplify": False, "route": "onnx2tf"}
    assert a["code"]["commit"] == "pip:mmdet==3.3.0" and len(a["outputs"]["names"]) == 10
    assert any("multiple of 32" in p for p in modeldefs.check({**a, "input": [250, 250]}))
    assert any("only RTMDet-Ins-tiny" in p for p in modeldefs.check({**a, "size": "s"}))


@pytest.mark.skipif(importlib.util.find_spec("mmdet") is None, reason="mmdetection is only in its tool environment")
def test_rtmdet_ins_builds_untrained_with_raw_maps():
    import torch
    from app.modeldefs import rtmdetins
    outs = modeldefs.build(rtmdetins.arch(256, modeldefs.BUILD2_CLASSES))(torch.zeros(1, 3, 256, 256))
    assert [tuple(o.shape)[1] for o in outs] == [5, 5, 5, 4, 4, 4, 169, 169, 169, 8]
    assert tuple(outs[-1].shape) == (1, 8, 32, 32)


def test_rtmdet_ins_missing_package_says_how_to_fix():
    if importlib.util.find_spec("mmdet") is not None:
        pytest.skip("mmdetection is installed here")
    from app.modeldefs import rtmdetins
    with pytest.raises(modeldefs.ModelDefError, match="mmdet-venv"):
        modeldefs.build(rtmdetins.arch(256, ["x"]))


def test_rfdetr_checks_and_export_settings():
    from app.modeldefs import rfdetr
    a = rfdetr.arch(384, ["x"])
    assert modeldefs.check(a) == [] and modeldefs.export_settings(a) == {
        "env": "rfdetr-tflite-venv", "opset": 17, "simplify": False, "route": "rfdetr-own"}
    assert modeldefs.export_settings({}) == {"env": "convert-venv", "opset": 13, "simplify": False, "route": "onnx2tf"}
    assert modeldefs.INT8_MODULES[modeldefs.export_settings(a)["route"]] == "app.fit.to_int8_rfdetr"
    assert any("multiple of 32" in p for p in modeldefs.check({**a, "input": [336, 336]}))
    assert any("multiple of 32" in p for p in modeldefs.check({**a, "input": [320, 384]}))
    assert any("Roboflow's own" in p for p in modeldefs.check({**a, "size": "pico"}))


@pytest.mark.skipif(importlib.util.find_spec("rfdetr") is None, reason="rfdetr is only in its tool environment")
def test_rfdetr_nano_builds_untrained_offline():
    import torch
    from app.modeldefs import rfdetr
    dets, labels = [o for o in modeldefs.build(rfdetr.arch(256, modeldefs.BUILD2_CLASSES))(torch.zeros(1, 3, 256, 256))
                    if o is not None]
    assert tuple(dets.shape) == (1, 300, 4) and tuple(labels.shape) == (1, 300, 6)


def test_rfdetr_missing_package_says_how_to_fix():
    if importlib.util.find_spec("rfdetr") is not None:
        pytest.skip("rfdetr is installed here")
    from app.modeldefs import rfdetr
    with pytest.raises(modeldefs.ModelDefError, match="rfdetr-tflite-venv"):
        modeldefs.build(rfdetr.arch(384, ["x"]))


def test_roboflow_licensed_sizes_are_always_marked_and_never_permissive():
    from app.modeldefs import rfdetrplus
    keys = [modeldefs.arch_key(a) for a in rfdetrplus.candidates()]
    assert keys == ["rfdetrplus-atto-380-c5", "rfdetrplus-femto-384-c5", "rfdetrplus-pico-560-c5"]
    a = rfdetrplus.arch("atto", ["x"])
    assert modeldefs.export_settings(a)["env"] == "rfdetr-plus-tflite-venv" and a["licence"] not in PERMISSIVE
    for change in ({"licence_mark": None}, {"licence": "Apache-2.0"}):
        assert any("Roboflow licence" in p for p in modeldefs.check({**a, **change}))
    assert any("stock input" in p for p in modeldefs.check({**a, "input": [256, 256]}))
    assert any("one of" in p for p in modeldefs.check({**a, "size": "nano"}))
    # only Roboflow-licensed families may carry a non-permissive licence
    for c in modeldefs.candidates():
        assert (c["licence"] in PERMISSIVE) != (c["licence_mark"] == "Roboflow licence"), modeldefs.arch_key(c)


@pytest.mark.skipif(importlib.util.find_spec("rfdetr_plus") is None, reason="rfdetr_plus is only in its tool environment")
def test_roboflow_licensed_sizes_build_untrained():
    import torch
    from app.modeldefs import rfdetrplus
    dets, labels = [o for o in modeldefs.build(rfdetrplus.arch("atto", modeldefs.BUILD2_CLASSES))(torch.zeros(1, 3, 380, 380))
                    if o is not None]
    assert tuple(dets.shape) == (1, 300, 4) and tuple(labels.shape) == (1, 300, 6)


def test_check_names_a_missing_field():
    a = yolox.arch("nano", 256, ["x"])
    del a["licence"]
    assert modeldefs.check(a) == ["the recipe has no licence"]


def test_missing_checkout_says_how_to_fix(tmp_path, monkeypatch):
    monkeypatch.setenv("URCHIN_TOOLS_DIR", str(tmp_path))
    with pytest.raises(modeldefs.ModelDefError, match="set the tools up"):
        modeldefs.build(yolox.arch("nano", 256, ["x"]))


def test_third_party_loads_one_package_and_leaves_sys_path_alone(tmp_path, monkeypatch):
    import sys
    root = tmp_path / "third_party" / "Thing"
    (root / "fakepkg").mkdir(parents=True)
    (root / "fakepkg" / "__init__.py").write_text("from fakepkg.sub import VALUE\n")
    (root / "fakepkg" / "sub.py").write_text("VALUE = 7\n")
    (root / "tests").mkdir()
    (root / "tests" / "__init__.py").write_text("SHADOW = True\n")
    monkeypatch.setenv("URCHIN_TOOLS_DIR", str(tmp_path))
    before = list(sys.path)
    try:
        assert modeldefs.third_party("Thing", "a" * 40, "repo", package="fakepkg") == root
        import fakepkg
        assert fakepkg.VALUE == 7 and sys.path == before
        assert not any(str(root) == p for p in sys.path)
    finally:
        sys.modules.pop("fakepkg", None)
        sys.modules.pop("fakepkg.sub", None)


@pytest.mark.skipif(not _yolox_here(), reason="YOLOX's code or its imports are not in this environment")
@pytest.mark.parametrize("size, px", [("nano", 192), ("nano", 256), ("nano", 416), ("tiny", 320)])
def test_yolox_builds_untrained_with_raw_maps(size, px):
    import torch
    a = yolox.arch(size, px, modeldefs.BUILD2_CLASSES)
    outs = modeldefs.build(a)(torch.zeros(1, 3, px, px))
    assert [tuple(o.shape) for o in outs] == [(1, 10, px // s, px // s) for s in yolox.STRIDES]
    assert all(0 <= float(o[:, 4:].min()) and float(o[:, 4:].max()) <= 1 for o in outs)


def test_yolox_p2_recipe_and_checks():
    """D97: Nano + P2 is a variant of the yolox family; plain Nano's recipe and key do not change."""
    plain, p2 = yolox.arch("nano", 256, ["x"]), yolox.arch("nano", 256, ["x"], p2=True)
    assert plain["variant"] == {"stem": "conv"} and modeldefs.arch_key(plain) == "yolox-nano-conv-256-c1"
    assert modeldefs.arch_key(p2) == "yolox-nano-conv-p2-256-c1" and modeldefs.check(p2) == []
    assert p2["outputs"]["names"] == ["out_s4", "out_s8", "out_s16", "out_s32"]
    assert p2["outputs"]["strides"] == [4, 8, 16, 32] and yolox.strides(p2) == (4, 8, 16, 32)
    assert yolox.strides(plain) == yolox.STRIDES and not yolox.is_p2(plain)
    assert any("Nano only" in p for p in modeldefs.check(yolox.arch("tiny", 256, ["x"], p2=True)))
    assert any('must be "p2"' in p for p in modeldefs.check({**p2, "variant": {"stem": "conv", "strides": "p3"}}))
    assert any("unknown settings: neck" in p for p in modeldefs.check({**p2, "variant": {"stem": "conv", "neck": "x"}}))


@pytest.mark.skipif(not _yolox_here(), reason="YOLOX's code or its imports are not in this environment")
@pytest.mark.parametrize("px", [192, 256])
def test_yolox_p2_builds_four_maps_and_keeps_plain_nanos_three(px):
    """The stride-4 map is added; with plain Nano's weights copied in, the stride-8/16/32 maps are plain Nano's
    own (the neck's other steps and the three heads are unchanged, D97)."""
    import torch
    torch.manual_seed(0)
    plain = yolox.build_model(yolox.arch("nano", px, modeldefs.BUILD2_CLASSES)).eval()
    full = yolox.build_model(yolox.arch("nano", px, modeldefs.BUILD2_CLASSES, p2=True)).eval()
    state = {}
    for name, value in plain.state_dict().items():     # the head's level k is level k + 1 in the P2 head
        parts = name.split(".")
        if parts[0] == "head" and len(parts) > 2 and parts[2].isdigit():
            parts[2] = str(int(parts[2]) + 1)
        state[".".join(parts)] = value
    missing, unexpected = full.load_state_dict(state, strict=False)
    assert unexpected == []
    assert all(m.startswith(("backbone.reduce_conv2", "backbone.C3_p2", "head.")) for m in missing)
    assert all(".0." in m for m in missing if m.startswith("head."))     # only the new stride-4 level is new
    x = torch.rand(1, 3, px, px)
    with torch.no_grad():
        p_outs = yolox.export_module(plain)(x)
        f_outs = yolox.export_module(full)(x)
    assert [tuple(o.shape) for o in f_outs] == [(1, 10, px // s, px // s) for s in yolox.P2_STRIDES]
    for a, b in zip(p_outs, f_outs[1:]):
        assert torch.allclose(a, b, atol=1e-6)
    # about 4x the output cells of plain Nano at the same input (D97)
    cells = lambda outs: sum(o.shape[2] * o.shape[3] for o in outs)
    assert cells(f_outs) == cells(p_outs) + (px // 4) ** 2


def test_yolox_s_is_a_256_px_detector_from_coco():          # D210
    from app.train import job, starting
    t = job.MODEL_TYPES["yolox-s-conv"]
    assert (t["size"], t["inputs"], t["kind"]) == ("s", [256], "detector")
    assert starting.PUBLISHED["yolox-s-coco"]["size"] == "s"
    p = job.MODEL_TYPES["yoloxproto-s-conv"]                    # D219: the segmenter in S too, from the same weights
    assert (p["size"], p["inputs"], p["kind"], p["starts"]) == ("s", [256], "instance", ("scratch", "pretrained", "published"))
    try:
        job.build_recipe("yolox-s-conv", {"input": "320"}, {"number": 1}, [1], {"kind": "scratch", "licences": []})
    except ValueError as e:
        assert "Input size" in str(e)
    else:
        raise AssertionError("320 px was accepted for YOLOX-S")
