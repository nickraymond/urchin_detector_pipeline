"""The RF-DETR Nano predictor for the evaluate job (S9 bite 6b, D94): best.pt's weights (the EMA kept by
validation) in RF-DETR's network, inference only, on the CPU, in RF-DETR's tool environment (the evaluate kind's
`prepare` names its python, as the train job does). `predict(tiles)` takes N canvas tiles (N x H x W x 3 uint8
RGB) and returns per tile an array [cx, cy, w, h, score, class index] in tile pixels, every score down to the job's
floor. Uses the trainer's own normalisation and post-processing, so validation and evaluation read the network
the same way (no NMS inside a tile: a DETR gives one box per object; the job merges the tiles' seams)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from app.evaluate import run as runs
from app.modeldefs import rfdetr as rdef


class Predictor:
    CPU_ONLY = True        # as Nano trains: the Apple GPU aborts inside RF-DETR there (DESIGN, as built bite 6a)

    def __init__(self, model_dir, recipe: dict, job: dict):
        # SPEC constraint 1: test frames go through rfdetr here, so the network is refused before it is imported, as
        # in the trainer (QE PR 181); the attempts are kept for eval.json
        import os

        from app.fit.to_int8_rfdetr import refuse_network
        self.network_attempts = refuse_network()
        os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"
        from rfdetr.models.lwdetr import build_criterion_and_postprocessors
        from app.train.yolox import pick_device
        limits = job.get("limits") or {}
        self.device = "cpu" if self.CPU_ONLY else pick_device(limits.get("device"))
        torch.set_num_threads(int(limits.get("threads") or 4))
        self.batch = int(recipe["train"].get("batch") or 4)
        self.n_classes = len(recipe["arch"]["classes"])
        wrapper = rdef.build_model(recipe["arch"])
        net = wrapper.model.model
        _, self.post = build_criterion_and_postprocessors(wrapper.model.args)
        weights = torch.load(Path(model_dir) / "checkpoints" / "best.pt", map_location="cpu", weights_only=True)["model"]
        mine = net.state_dict()
        net.load_state_dict({k: v.to(mine[k].dtype) for k, v in weights.items()})
        self.net = net.to(self.device).eval()
        self.means = torch.tensor(wrapper.means, device=self.device)[:, None, None]
        self.stds = torch.tensor(wrapper.stds, device=self.device)[:, None, None]

    def _inputs(self, tiles: np.ndarray) -> torch.Tensor:
        imgs = torch.from_numpy(np.ascontiguousarray(tiles.transpose(0, 3, 1, 2))).float().to(self.device)
        return (imgs / 255.0 - self.means) / self.stds

    @torch.no_grad()
    def predict(self, tiles: np.ndarray) -> list[np.ndarray]:
        size = torch.tensor([[tiles.shape[1], tiles.shape[2]]], device=self.device).repeat(len(tiles), 1)
        res = self.post(self.net(self._inputs(tiles)), size)
        out = []
        for r in res:
            keep = (r["scores"] >= runs.SCORE_FLOOR) & (r["labels"] < self.n_classes)   # never the extra logit
            b, s, lab = r["boxes"][keep], r["scores"][keep], r["labels"][keep]
            xywh = torch.cat([(b[:, :2] + b[:, 2:]) / 2, b[:, 2:] - b[:, :2]], 1)
            out.append(torch.cat([xywh, s[:, None], lab[:, None].float()], 1).cpu().numpy().astype(np.float32))
        return out


class GpuPredictor(Predictor):
    """D259: the sizes trained from published weights, in `rfdetr-train-venv`, whose torch runs them on the Apple GPU."""
    CPU_ONLY = False
