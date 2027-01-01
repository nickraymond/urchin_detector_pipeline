"""The RF-DETR Nano trainer (S9 bite 6, D94): a laptop reference only, behind the train job (app/train/worker.py).

It runs in RF-DETR's tool environment (`rfdetr-tflite-venv`, D51; app/train/job.py TOOL_ENVS): the worker is
started on that environment's python, because RF-DETR needs `transformers`, which the app's environment does
not have. Everything but the model is the YOLOX trainer's (app/train/yolox.py): the same samples, augmentation,
order by (seed, epoch, index), pause mid-epoch, checkpoints, EMA, best.pt from validated epochs, and validation
as S9 scores test frames (D90: whole frames at the eval factor, in tiles, merged across seams).

What is RF-DETR's own (rfdetr 1.12.1, read in the package): the network (`app.modeldefs.rfdetr.build_model`,
untrained), its loss (`build_criterion_and_postprocessors`: matching loss on classes, L1 and GIoU boxes, every
decoder layer and the encoder), its optimizer groups (`training/param_groups.py get_param_dict`: layer-wise
learning-rate decay in the backbone), AdamW at lr 1e-4 and weight decay 1e-4, gradient clip 0.1, and its EMA
decay (0.993, tau 100). Inputs are 0-1 RGB normalised by ImageNet's means and spreads (`means`, `stds`).

Builder's readings (DESIGN, as built bite 6a):
- the CPU only: torch 2.15 on the Apple GPU aborts inside RF-DETR's training step (measured 2026-11-29, as its
  export did in S6 bite 2e);
- frames with only some of the run's classes checked are left out (D94a, Lead call, lead 6; recorded per run and
  shown on the Compare page): a DETR teaches "nothing here" on every
  unmatched query, so an unlabeled animal of the unchecked class would be taught as background (YOLOX can switch
  that part off, `BoxesOnlyBCE`; RF-DETR has no such part);
- the learning rate is constant (RF-DETR's default: no warm-up, no drop);
- an epoch is len(train) // batch steps, so up to batch - 1 frames sit out each epoch; the order changes per epoch;
- the network is refused (every connection and name lookup) before rfdetr is imported, and the attempts are counted
  in the run record and on every epoch line; the trainer starts no child process (no DataLoader workers, no
  Lightning);
- starts from scratch only, until a Lead call on the published weights (D94: their licence read and recorded).
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import numpy as np
import torch

from app.modeldefs import rfdetr as rdef
from app.train import yolox

BATCH = 4                  # RF-DETR's own default batch
EMA_DECAY, EMA_TAU = 0.993, 100


def _param_groups():
    """rfdetr/training/param_groups.py, loaded by file: the package's `training/__init__` imports PyTorch
    Lightning, which this tool environment does not have (and the loop here does not need)."""
    import rfdetr
    path = Path(rfdetr.__file__).parent / "training" / "param_groups.py"
    spec = importlib.util.spec_from_file_location("rfdetr_param_groups", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.get_param_dict


class Trainer(yolox.Trainer):
    LOSS_PARTS = ("loss_ce", "loss_bbox", "loss_giou")
    NAME, STARTS, CPU_ONLY = "RF-DETR Nano", ("scratch",), True       # the published sizes (rfdetr_det.py) have their own

    def __init__(self, model_dir, recipe: dict, job: dict):
        if recipe["train"].get("data") == "outside":
            raise RuntimeError(f"{self.NAME} trains on this project's frames only (no pre-training run).")
        if (recipe["train"].get("start") or {}).get("kind", "scratch") not in self.STARTS:
            raise RuntimeError(f"{self.NAME} starts from scratch only for now (D94: its published weights wait "
                               "for their licence to be recorded).")
        # SPEC constraint 1: real frames go through rfdetr and transformers here, so every connection and name lookup
        # is refused before either is imported, as in the 8-bit step (QE PR 181); the attempts go into the run record
        from app.fit.to_int8_rfdetr import refuse_network
        self.network_attempts = refuse_network()
        os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"
        super().__init__(model_dir, recipe, job)
        if self.CPU_ONLY:
            self.device = "cpu"
        self.partly_checked = sum(1 for s in self.train if s.get("boxes_only"))
        self.train = [s for s in self.train if not s.get("boxes_only")]
        if not self.train:
            raise RuntimeError("No training frame has every class of this run fully checked: RF-DETR trains on "
                               "fully checked frames only (it would learn an unchecked animal as background).")
        self.batch = int(self.t.get("batch") or BATCH)
        self.steps = max(1, len(self.train) // self.batch)
        self.lr = float(self.t.get("lr") or 1e-4)
        self.crit = self.means = self.stds = None

    def describe(self) -> dict:
        from importlib.metadata import version
        d = super().describe()
        d["train_frames_boxes_only"] = 0
        d["frames_left_out_partly_checked"] = self.partly_checked      # D94a: shown on the Compare page
        d["network_attempts"] = len(self.network_attempts)
        if self.CPU_ONLY:
            d["device_note"] = "CPU only: the Apple GPU aborts inside RF-DETR's training step (measured 2026-11-29)."
        d["libraries"] = {"torch": torch.__version__, "numpy": np.__version__, "rfdetr": version("rfdetr"),
                          "transformers": version("transformers")}
        return d

    def load(self) -> tuple[int, int]:
        from rfdetr.models.lwdetr import build_criterion_and_postprocessors
        torch.manual_seed(self.seed)
        wrapper = rdef.build_model(self.arch)
        net, args = wrapper.model.model, wrapper.model.args
        self.crit, self.post = build_criterion_and_postprocessors(args)
        self.clip = float(args.clip_max_norm)
        self.crit.to(self.device)
        self.means = torch.tensor(wrapper.means, device=self.device)[:, None, None]
        self.stds = torch.tensor(wrapper.stds, device=self.device)[:, None, None]
        last = self.dir / "checkpoints" / "last.pt"
        self.model = net
        self._starting_weights(resumed=last.is_file())
        self.model = net.to(self.device).train()
        args.lr = self.lr
        self.opt = torch.optim.AdamW(_param_groups()(args, self.model), lr=self.lr,
                                     weight_decay=float(args.weight_decay))
        self.ema = {k: v.detach().clone().float() for k, v in self.model.state_dict().items()}
        if not last.is_file():
            return 0, 0
        ck = torch.load(last, map_location=self.device, weights_only=True)
        self.model.load_state_dict(ck["model"])
        self.opt.load_state_dict(ck["opt"])
        self.ema = {k: v.to(self.device) for k, v in ck["ema"].items()}
        self.ema_updates, self.best = ck["ema_updates"], ck.get("best", -1.0)
        self.partial = ck.get("partial")
        return ck["epoch"], ck["step"]

    def _starting_weights(self, resumed: bool) -> None:
        """Nano starts from scratch: nothing to load."""

    def run_epoch(self, epoch: int, start_step: int, stop) -> dict:
        res = super().run_epoch(epoch, start_step, stop)
        if res["done"]:
            res["metrics"]["network_attempts"] = len(self.network_attempts)    # 0: none was made (and none got out)
        return res

    def _lr(self, it: int) -> float:
        return self.lr

    def _ema_update(self, decay=EMA_DECAY, tau=EMA_TAU) -> None:
        super()._ema_update(decay, tau)

    def _norm(self, imgs: torch.Tensor) -> torch.Tensor:
        return (imgs / 255.0 - self.means) / self.stds

    def _targets(self, made: list[tuple]) -> list[dict]:
        """What RF-DETR's loss reads, per canvas: class indices and boxes (cx, cy, w, h; 0-1 of the canvas)."""
        c = float(self.canvas)
        return [{"labels": torch.tensor([b[0] for b in m[1]], dtype=torch.long, device=self.device),
                 "boxes": torch.tensor([[cx / c, cy / c, w / c, h / c] for _, cx, cy, w, h in m[1]],
                                       dtype=torch.float32, device=self.device).reshape(-1, 4)} for m in made]

    def _step(self, picks: list[int], pool, epoch: int, it: int) -> dict:
        imgs, _, made = self._batch(picks, pool, epoch, self.train, True)
        targets = self._targets(made)
        out = self.model(self._norm(imgs), targets)
        parts = self.crit(out, targets)
        w = self.crit.weight_dict
        total = sum(v * w[k] for k, v in parts.items() if k in w)
        self.opt.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip)
        self.opt.step()
        self._ema_update()
        return {"total_loss": total, **{k: parts[k].detach() for k in self.LOSS_PARTS}}

    def _detector(self):
        """RF-DETR's own post-processing (sigmoid scores, the top queries over every class), kept at the
        validation score; a DETR needs no NMS inside a tile (the seams are merged by the caller)."""
        self.model.eval()
        size = torch.tensor([[self.canvas, self.canvas]], device=self.device)

        def detect(imgs: torch.Tensor) -> list[np.ndarray]:
            out = self.model(self._norm(imgs))
            out.pop("pred_masks", None)                  # boxes only here: no mask is drawn at full size for nothing
            res = self.post(out, size.repeat(len(imgs), 1))
            found = []
            for r in res:
                keep = (r["scores"] >= yolox.VAL_SCORE) & (r["labels"] < len(self.ids))   # never the extra logit
                b, s, lab = r["boxes"][keep], r["scores"][keep], r["labels"][keep]
                xywh = torch.cat([(b[:, :2] + b[:, 2:]) / 2, b[:, 2:] - b[:, :2]], 1)
                found.append(torch.cat([xywh, s[:, None], lab[:, None].float()], 1)
                             [:yolox.MAX_DETECTIONS].cpu().numpy().astype(np.float32))
            return found
        return detect
