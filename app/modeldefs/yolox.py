"""YOLOX Nano / Tiny with a plain first layer: the detector that Nick's earlier work compiled for both
NPUs and measured on both boards (build2_spec.md, "Models that are safe to use").

Adapted from Nick's `ADIN_SPI_OpenMV/ml/yolox_urchin/model.py` (`build_model`, `RawExport`) and the gate's
`export_candidates.py`. Megvii's YOLOX is used unmodified from a checkout at CODE["commit"] (Apache-2.0;
THIRD_PARTY_LICENSES); two things are changed on the built model, as in the earlier work:

1. The first layer ("Focus", a slicing trick) is replaced by a plain stride-2 conv with the same output
   channels: Vela accepts only stride-1 slices, so Focus cannot run on the AE3's NPU
   (`ml/compile_gate_report.md`, "Deviations"). The model is trained from scratch either way.
2. The exported module returns the head's three raw maps, one per stride (8, 16, 32), each with
   4 box values + objectness + one score per class, sigmoids applied; boxes are decoded outside the model.

YOLOX Nano + P2 (DESIGN D97; variant `strides: "p2"`) is our own change on top of the same unmodified code: a
stride-4 path added to the neck and a 4th head. The neck's top-down path goes one level further: the stride-8
output is reduced (1x1 conv), upsampled and joined with the backbone's stride-4 map (`dark2`), then a CSP layer
gives the stride-4 feature, with half the stride-8 channels (as YOLOv5's P2 models do). The stride-8, 16 and 32
outputs are computed exactly as in plain Nano (no bottom-up step from stride 4), so the variant is plain Nano plus
one branch, one variable at a time. YOLOX's own head is built with strides (4, 8, 16, 32).

Importing YOLOX needs `loguru`, `tabulate` and `cv2` besides torch (measured 2026-11-27: the app's
environment lacks them; the conversion environment has them).
"""

from __future__ import annotations

CODE = {"repo": "https://github.com/Megvii-BaseDetection/YOLOX", "commit": "6ddff4824372906469a7fae2dc3206c7aa4bbaee"}
CHECKOUT = "YOLOX"     # folder under <tools_dir>/third_party/; the convert job checks its commit
SIZES = {"nano": "yolox-nano", "tiny": "yolox-tiny", "s": "yolox-s"}   # size -> YOLOX's own experiment name (D148: S)
STRIDES = (8, 16, 32)
OUTPUT_NAMES = ["out_s8", "out_s16", "out_s32"]
P2_STRIDES = (4, *STRIDES)                       # D97: Nano + P2
P2_OUTPUT_NAMES = ["out_s4", *OUTPUT_NAMES]
P2_SIZES = ("nano",)                             # D97 adds P2 to Nano only


def is_p2(a: dict) -> bool:
    return (a.get("variant") or {}).get("strides") == "p2"


def strides(a: dict) -> tuple[int, ...]:
    return P2_STRIDES if is_p2(a) else STRIDES


ACTS = ("relu6",)     # D118: a bounded activation in place of YOLOX's SiLU, for 8-bit activations on the cameras


def is_relu6(a: dict) -> bool:
    return (a.get("variant") or {}).get("act") == "relu6"


def arch(size: str, input_px: int, classes: list[str], p2: bool = False, act: str | None = None) -> dict:
    variant = {"stem": "conv", **({"strides": "p2"} if p2 else {}),    # key: yolox-nano-conv-p2-256-c5
               **({"act": act} if act else {})}                         # key: yolox-nano-relu6-conv-256-c1
    names, steps = (P2_OUTPUT_NAMES, P2_STRIDES) if p2 else (OUTPUT_NAMES, STRIDES)
    return {
        "kind": "detector", "family": "yolox", "size": size, "variant": variant,
        "input": [input_px, input_px], "classes": list(classes),
        "outputs": {"names": names, "strides": list(steps),
                    "layout": "per stride: 4 box values (x, y offsets in cells; log w, log h), "
                              "objectness, one score per class; sigmoids applied"},
        "export": {"env": "convert-venv", "opset": 13},
        "code": dict(CODE), "licence": "Apache-2.0", "licence_mark": None,
    }


INPUTS = {"nano": (192, 256, 320, 416), "tiny": (256, 320), "s": (256,)}    # px; each a multiple of 32 (D148: S at 256)


def candidates() -> list[dict]:
    """256 px is the size the earlier work compiled and measured; 320 px is one step up (the input
    must be a multiple of 32). Nano also at 192 and 416 px for S7 bite 9's tile-size sweep (D96: ms per tile at
    each input size on every board)."""
    from app.modeldefs import BUILD2_CLASSES
    plain = [arch(size, px, BUILD2_CLASSES) for size in SIZES for px in INPUTS[size]]
    # D97: Nano + P2 at the same four sizes, so S7 bite 9 times it beside plain Nano
    return plain + [arch("nano", px, BUILD2_CLASSES, p2=True) for px in INPUTS["nano"]]


def check(a: dict) -> list[str]:
    problems = []
    if a["size"] not in SIZES:
        problems.append(f"YOLOX size must be one of {', '.join(SIZES)}, not {a['size']!r}")
    if (a.get("variant") or {}).get("stem") != "conv":
        problems.append('only the plain first layer (variant stem "conv") is offered: the stock one '
                        "cannot run on the AE3's NPU")
    extra = set(a.get("variant") or {}) - {"stem", "strides", "act"}
    if extra:
        problems.append(f"YOLOX variant has unknown settings: {', '.join(sorted(extra))}")
    if "strides" in (a.get("variant") or {}):
        if not is_p2(a):
            problems.append('YOLOX variant strides must be "p2" (D97) or left out')
        elif a["size"] not in P2_SIZES:
            problems.append("the stride-4 head (P2) is offered on YOLOX Nano only (D97)")
    if "act" in (a.get("variant") or {}) and a["variant"]["act"] not in ACTS:
        problems.append(f'YOLOX variant act must be one of {", ".join(ACTS)} (D118) or left out (SiLU)')
    if any(v % 32 for v in a["input"] if isinstance(v, int)):
        problems.append("YOLOX input height and width must be multiples of 32")
    return problems


def build_model(a: dict):
    """The whole YOLOX model (backbone + head), untrained, with the plain first layer. Training (S8)
    uses this; export uses build()."""
    from app.modeldefs import third_party
    third_party(CHECKOUT, CODE["commit"], CODE["repo"], package="yolox")
    from yolox.exp.build import get_exp_by_name
    from yolox.models.network_blocks import BaseConv

    exp = get_exp_by_name(SIZES[a["size"]])
    exp.num_classes = len(a["classes"])
    model = _p2_model(exp) if is_p2(a) else exp.get_model()
    stem_out = model.backbone.backbone.stem.conv.conv.out_channels
    model.backbone.backbone.stem = BaseConv(3, stem_out, ksize=3, stride=2, act="silu")
    if is_relu6(a):
        _relu6(model)
    return model


def _relu6(model) -> None:
    """D118: every SiLU in the model (YOLOX's own class or torch's) becomes ReLU6, a bounded activation whose output
    range is fixed at 0-6, so 8-bit activation ranges are not set by a few outlier tiles (builder 9's m1 check)."""
    from torch import nn
    for parent in list(model.modules()):
        for name, child in parent.named_children():
            if isinstance(child, nn.SiLU) or type(child).__name__ == "SiLU":
                setattr(parent, name, nn.ReLU6(inplace=True))


def _p2_model(exp):
    """Nano + P2 (D97): YOLOX's own blocks, our neck (PAFPN plus a stride-4 top-down step) and YOLOX's own head
    with four strides; initialised as YOLOX's Nano experiment does (BatchNorm eps and momentum, head biases)."""
    import torch
    from torch import nn
    from yolox.models import YOLOX, YOLOPAFPN, YOLOXHead
    from yolox.models.network_blocks import BaseConv, CSPLayer

    in_channels = [256, 512, 1024]                       # YOLOX's own, times width
    p2_channels = in_channels[0] // 2                    # 128 x width: 32 on Nano (dark2's own width)
    depthwise = True                                     # Nano only (P2_SIZES): YOLOX's Nano is depthwise

    class P2PAFPN(YOLOPAFPN):
        def __init__(self):
            super().__init__(exp.depth, exp.width, in_channels=in_channels, depthwise=depthwise, act=exp.act)
            self.backbone.out_features = ("dark2", "dark3", "dark4", "dark5")
            w = exp.width
            self.reduce_conv2 = BaseConv(int(in_channels[0] * w), int(p2_channels * w), 1, 1, act=exp.act)
            self.C3_p2 = CSPLayer(int(2 * p2_channels * w), int(p2_channels * w), round(3 * exp.depth), False,
                                  depthwise=depthwise, act=exp.act)

        def forward(self, x):
            # YOLOPAFPN.forward (Megvii, Apache-2.0) with the dark2 map kept and one more top-down step
            f = self.backbone(x)
            x3, x2, x1, x0 = f["dark2"], f["dark3"], f["dark4"], f["dark5"]
            fpn_out0 = self.lateral_conv0(x0)
            f_out0 = self.C3_p4(torch.cat([self.upsample(fpn_out0), x1], 1))
            fpn_out1 = self.reduce_conv1(f_out0)
            pan_out2 = self.C3_p3(torch.cat([self.upsample(fpn_out1), x2], 1))          # stride 8
            pan_out3 = self.C3_p2(torch.cat([self.upsample(self.reduce_conv2(pan_out2)), x3], 1))   # stride 4
            pan_out1 = self.C3_n3(torch.cat([self.bu_conv2(pan_out2), fpn_out1], 1))    # stride 16
            pan_out0 = self.C3_n4(torch.cat([self.bu_conv1(pan_out1), fpn_out0], 1))    # stride 32
            return pan_out3, pan_out2, pan_out1, pan_out0

    head = YOLOXHead(exp.num_classes, exp.width, strides=list(P2_STRIDES),
                     in_channels=[p2_channels, *in_channels], act=exp.act, depthwise=depthwise)
    model = YOLOX(P2PAFPN(), head)
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eps, m.momentum = 1e-3, 0.03
    model.head.initialize_biases(1e-2)
    return model


def export_module(model):
    """Wrap a YOLOX model so it returns its raw maps, one per stride (NCHW: 4 + 1 + classes channels each):
    three, or four with P2."""
    import torch

    class RawExport(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.backbone, self.head = m.backbone, m.head

        def forward(self, x):
            outs = []
            for k, (cls_conv, reg_conv, xk) in enumerate(
                    zip(self.head.cls_convs, self.head.reg_convs, self.backbone(x))):
                xs = self.head.stems[k](xk)
                cls_out = self.head.cls_preds[k](cls_conv(xs))
                reg_feat = reg_conv(xs)
                outs.append(torch.cat([self.head.reg_preds[k](reg_feat),
                                       self.head.obj_preds[k](reg_feat).sigmoid(),
                                       cls_out.sigmoid()], 1))
            return tuple(outs)

    return RawExport(model).eval()


def build(a: dict):
    return export_module(build_model(a).eval())


def clamp_activations(model, tiles, pct: float, per_tile: int = 20000, seed: int = 0) -> list[dict]:
    """D118: an upper clamp after each conv block (YOLOX's BaseConv: conv, BN, activation) at the `pct` percentile of its
    outputs on `tiles` (N x H x W x 3, 0-255 RGB: a trained model's calibration tiles from its training split), so the
    8-bit ranges are not set by a few outlier tiles. Up to `per_tile` values per block and tile are sampled (seeded).
    The clamps are forward hooks, so the ONNX export carries them. Returns [{"layer", "bound"}] in model order."""
    import numpy as np
    import torch
    from yolox.models.network_blocks import BaseConv
    blocks = [(n, m) for n, m in model.named_modules() if isinstance(m, BaseConv)]
    rng = np.random.default_rng(seed)
    seen = {n: [] for n, _ in blocks}

    def grab(name):
        def hook(_m, _i, o):
            v = o.detach().flatten().cpu().numpy()
            seen[name].append(v[rng.integers(0, v.size, min(v.size, per_tile))])
        return hook
    handles = [m.register_forward_hook(grab(n)) for n, m in blocks]
    with torch.no_grad():
        for t in tiles:
            model(torch.from_numpy(np.ascontiguousarray(np.asarray(t, np.float32).transpose(2, 0, 1)[None])))
    for h in handles:
        h.remove()
    out = []
    for n, m in blocks:
        bound = float(np.percentile(np.concatenate(seen[n]), pct))
        m.register_forward_hook(lambda _m, _i, o, b=bound: torch.clamp(o, max=b))
        out.append({"layer": n, "bound": round(bound, 6)})
    return out
