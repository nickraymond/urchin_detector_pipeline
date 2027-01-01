"""`python -m app.train.bring_in_weights <rfdetr checkpoint> <best.pt to write> <arch as JSON>`, in the tool environment
(D258): the network's weights out of a checkpoint of rfdetr's own trainer, as this app's best.pt. Only tensors and plain
values are read (weights_only), and every part must fit the app's network: none missing, none left over. The last word it prints is
the kind of weights these are, in rfdetr's words: "regular" (plain) or "ema" (averaged). checkpoint_best_regular.pth is twice
as big because it also carries the averaged weights, for resuming; "model" is the plain ones."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

from app.train import rfdetr_seg  # noqa: F401 - refuses the network before rfdetr is imported
from app.modeldefs import rfdetr as rdef


def main(src: str, dst: str, arch: str) -> None:
    ck = torch.load(src, map_location="cpu", weights_only=True)
    have, mine = ck["model"], rdef.build_model(json.loads(arch)).model.model.state_dict()
    odd = sorted(k for k in {*have, *mine} if k not in have or k not in mine or have[k].shape != mine[k].shape)
    if odd:
        raise SystemExit(f"{len(odd)} parts do not fit RF-DETR-Seg Large, e.g. {odd[:3]}")
    torch.save({"model": {k: v.float() if v.dtype.is_floating_point else v for k, v in have.items()},
                "epoch": ck.get("epoch"), "score": None, "kept_as": "best of a run brought in (D258)"}, Path(dst))
    print(ck.get("best_total_source") or ("regular" if "regular" in Path(src).name else "ema"))


if __name__ == "__main__":
    main(*sys.argv[1:])
