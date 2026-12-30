"""The per-pixel segmenter trainer (S10 bite 1; TRACKER S10): our plain conv segmenter (app/modeldefs/plainseg.py, the
one segmenter that placed on both NPUs in S6's table) learns, from a dataset version's `seg_masks/` (8-bit PNGs,
pixel = class id, 0 = unknown: D22, D41), a class for every pixel: index 0 is "other" (unknown and every class the
run does not learn), then the run's classes. The interface is the train worker's (app/train/worker.py).

Data: each frame whole, resized so its longer side is the canvas (bilinear image, nearest mask) and padded to a
square; padding is never scored. Training flips it left-right half the time and scales its brightness by 0.8-1.2,
both fixed by (seed, epoch, index), so a paused run continues with exactly the steps it had left. Inputs are RGB
0-255, as YOLOX's.

Frames on which only some of the run's classes are fully checked (`frame_metrics.csv`, the manifest's
`checked_classes`): `PARTLY_CHECKED` says what their pixels teach. "ignore other" (D114, Lead call, lead 6): pixels of an unchecked run class and "other" pixels are left out of the loss (an unlabeled animal of the
unchecked class may sit there); pixels of the checked classes count. Validation uses fully checked frames only.

Loss: cross-entropy of the scores (1/4 of the input, upsampled bilinear to the input) against the label map, padding
and left-out pixels ignored. SGD + Nesterov, lr 0.01 for a batch of 16 with cosine decay to 5 % (YOLOX's schedule
without its warm-up rule), weight decay 5e-4. Each validated epoch: mean IoU over the run's classes and "other", and
cover error per class in percentage points (share of frames within 10 points), on whole frames as above.
best.pt is the validated epoch with the best mean IoU. Device: the Apple GPU when there, with a contiguous batch;
before each start one batch's gradients are compared with the CPU's (as YOLOX's D65), else the CPU with a warning.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from app import images
from app.datasets import loaders
from app.modeldefs import plainseg
from app.train import yolox

IGNORE = 255
PARTLY_CHECKED = "ignore other"
GPU_CHECK_LIMIT = yolox.GPU_CHECK_LIMIT     # YOLOX's: devices that agree give about 0.002-0.004
PAD = 114


def label_lut(run_ids: list[int], checked: list[int]) -> np.ndarray:
    """Export class id -> training index: run classes 1..K, everything else 0 ("other"); on a frame where some run
    class is not fully checked, that class and "other" -> IGNORE (PARTLY_CHECKED)."""
    lut = np.zeros(256, np.uint8)
    partly = len(checked) < len(run_ids)
    if partly:
        lut[:] = IGNORE
    for k, c in enumerate(run_ids, 1):
        lut[c] = k if c in checked else IGNORE
    lut[IGNORE] = IGNORE
    return lut


def frame(sample: dict, run_ids: list[int], canvas: int, flip=False, gain=1.0) -> tuple[np.ndarray, np.ndarray]:
    """(image canvas x canvas x 3 uint8, labels canvas x canvas uint8) for one frame, whole, letterboxed."""
    im = images.open_upright(Path(sample["image"])).convert("RGB")
    with Image.open(sample["mask"]) as m:
        mask = m.convert("L")
    if mask.size != im.size:
        raise RuntimeError(f"{sample['file']}: its mask is {mask.size}, the image {im.size}; the version was changed "
                           "by hand. Freeze a new version.")
    k = canvas / max(im.size)
    size = (max(1, round(im.width * k)), max(1, round(im.height * k)))
    img = np.full((canvas, canvas, 3), PAD, np.uint8)
    lab = np.full((canvas, canvas), IGNORE, np.uint8)
    img[:size[1], :size[0]] = np.asarray(im.resize(size, Image.BILINEAR))
    part = label_lut(run_ids, sample["checked"])[np.asarray(mask.resize(size, Image.NEAREST))]
    for x, y, w, h in sample.get("ignore", []):     # D214: an animal nobody approved is not "other"
        at = part[int(y * k):math.ceil((y + h) * k), int(x * k):math.ceil((x + w) * k)]
        at[at == 0] = IGNORE
    lab[:size[1], :size[0]] = part
    if flip:
        img, lab = img[:, ::-1], lab[:, ::-1]
    if gain != 1.0:
        img = np.clip(img.astype(np.float32) * gain, 0, 255).astype(np.uint8)
    return img, lab


class Trainer:
    def __init__(self, model_dir, recipe: dict, job: dict):
        self.dir, self.arch, self.t = Path(model_dir), recipe["arch"], recipe["train"]
        limits = job.get("limits") or {}
        self.device = yolox.pick_device(limits.get("device"))
        self.threads = int(limits.get("threads") or 4)
        torch.set_num_threads(self.threads)
        self.warning, self.gpu_check = "", None
        self.seed, self.canvas = int(self.t["seed"]), int(self.t["tile"])
        self.batch = int(self.t.get("batch") or 16)
        self.ids = list(self.t["class_ids"])
        if self.arch["classes"][0] != plainseg.OTHER or len(self.arch["classes"]) != len(self.ids) + 1:
            raise RuntimeError("This recipe's classes are not \"other\" followed by the run's classes.")
        folder, version = self.dir.parents[1], self.t["dataset"]["version"]
        self.train = loaders.segmenter_samples(folder, version, "train", self.ids)["samples"]
        self.valid = [s for s in loaders.segmenter_samples(folder, version, "valid", self.ids)["samples"] if s["full"]]
        if not self.train:
            raise RuntimeError(f"Dataset version {version} has no training frame with any of these classes fully "
                               "checked.")
        loaders.need_validation(self.valid)
        self.partly = sum(1 for s in self.train if not s["full"])
        manifest = loaders.load(folder, version)[0]
        # D114: what this run's "other" holds (unknown and every class it does not learn), for the pages
        self.other_holds = [c["name"] for c in manifest["classes"] if c["id"] not in self.ids]
        self.epochs, self.val_every = int(self.t["epochs"]), max(1, int(self.t.get("val_every") or 1))
        self.steps = max(1, len(self.train) // self.batch)
        self.lr = float(self.t.get("lr") or 0.01 / 16 * self.batch)
        self.model = self.opt = None
        self.best, self.partial = -1.0, None

    def describe(self) -> dict:
        return {"device": self.device, "threads": self.threads, "warning": self.warning, "gpu_check": self.gpu_check,
                "batch": self.batch, "steps_per_epoch": self.steps, "train_frames": len(self.train),
                "valid_frames": len(self.valid), "train_frames_partly_checked": self.partly,
                "partly_checked": PARTLY_CHECKED, "other_holds": self.other_holds, "start_used": "scratch",
                "libraries": {"torch": torch.__version__, "numpy": np.__version__, "plainseg": plainseg.CODE["commit"]}}

    # ---- model ----

    def _build(self):
        torch.manual_seed(self.seed)
        return plainseg.build_model(self.arch)

    def load(self) -> tuple[int, int]:
        model = self._build()
        if self.device == "mps":
            worst = self._gpu_gradients_differ_by(model)
            self.gpu_check = {"worst_relative_difference": round(worst, 6), "limit": GPU_CHECK_LIMIT}
            if not worst <= GPU_CHECK_LIMIT:
                self.device = "cpu"
                self.warning = (f"This run trains on the CPU (slower): one test batch gave different gradients on the "
                                f"Apple GPU and on the CPU (worst difference {worst:.3g}).")
        self.model = model.to(self.device).train()
        self.opt = torch.optim.SGD(self.model.parameters(), lr=self.lr, momentum=0.9, nesterov=True, weight_decay=5e-4)
        last = self.dir / "checkpoints" / "last.pt"
        if not last.is_file():
            return 0, 0
        ck = torch.load(last, map_location=self.device, weights_only=True)
        self.model.load_state_dict(ck["model"])
        self.opt.load_state_dict(ck["opt"])
        self.best, self.partial = ck.get("best", -1.0), ck.get("partial")
        return ck["epoch"], ck["step"]

    def _gpu_gradients_differ_by(self, model) -> float:
        imgs, labs = self._batch(list(range(min(4, len(self.train)))), 0, self.train, True, "cpu")
        grads = []
        for dev in ("cpu", "mps"):
            m = self._build().to(dev).train()
            m.load_state_dict(model.state_dict())
            loss = self._loss(m(imgs.to(dev)), labs.to(dev))
            loss.backward()
            grads.append(torch.cat([p.grad.flatten().cpu() for p in m.parameters()]))
        return float((grads[0] - grads[1]).abs().max() / grads[0].abs().max().clamp(min=1e-12))

    def _lr(self, it: int) -> float:
        t = it / max(1, self.epochs * self.steps - 1)
        return self.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * t)))

    # ---- data ----

    def _example(self, sample: dict, epoch: int, index: int, train: bool):
        if not train:
            return frame(sample, self.ids, self.canvas)
        rng = np.random.default_rng([self.seed, epoch, index])
        return frame(sample, self.ids, self.canvas, flip=bool(rng.random() < 0.5), gain=float(rng.uniform(0.8, 1.2)))

    def _batch(self, picks: list[int], epoch: int, source: list[dict], train: bool, device=None):
        made = [self._example(source[i], epoch, i, train) for i in picks]
        imgs = torch.from_numpy(np.ascontiguousarray(np.stack([m[0] for m in made]).transpose(0, 3, 1, 2))).float()
        labs = torch.from_numpy(np.stack([m[1] for m in made]).astype(np.int64))
        dev = device or self.device
        return imgs.to(dev), labs.to(dev)

    def _loss(self, scores, labs):
        up = torch.nn.functional.interpolate(scores, size=labs.shape[-2:], mode="bilinear", align_corners=False)
        if not (labs != IGNORE).any():                     # a batch with nothing to learn: a zero that keeps the graph
            return up.sum() * 0.0
        return torch.nn.functional.cross_entropy(up, labs, ignore_index=IGNORE)

    # ---- one epoch ----

    def estimate(self, steps: int) -> dict:
        import time
        order = self._order(0)
        times = []
        for i in range(steps + 1):
            at = (i % self.steps) * self.batch
            t = time.perf_counter()
            float(self._step(order[at:at + self.batch], 0, i).detach())
            times.append(time.perf_counter() - t)
        t = time.perf_counter()
        self._validate(0)
        return {"seconds_per_step": sum(times[1:]) / steps, "validation_seconds": time.perf_counter() - t,
                "warm_up_seconds": times[0], "steps_timed": steps}

    def _order(self, epoch: int) -> list[int]:
        return [int(i) for i in np.random.default_rng([self.seed, epoch]).permutation(len(self.train))]

    def _step(self, picks, epoch, it):
        imgs, labs = self._batch(picks, epoch, self.train, True)
        for g in self.opt.param_groups:
            g["lr"] = self._lr(it)
        loss = self._loss(self.model(imgs), labs)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()
        return loss

    def run_epoch(self, epoch: int, start_step: int, stop) -> dict:
        order = self._order(epoch)
        total, done_before = 0.0, 0
        if start_step and self.partial and self.partial["at"] == [epoch, start_step]:
            total, done_before = self.partial["total"], start_step
        for step in range(start_step, self.steps):
            if stop():
                self.partial = {"at": [epoch, step], "total": total}
                return {"done": False, "step": step}
            loss = float(self._step(order[step * self.batch:(step + 1) * self.batch], epoch,
                                    epoch * self.steps + step).detach())
            if not math.isfinite(loss):
                raise RuntimeError(f"The loss stopped being a number at epoch {epoch + 1}, step {step + 1}. The last "
                                   "checkpoint is from before this epoch.")
            total += loss
        self.partial = None
        metrics = {"loss": round(total / max(1, self.steps - start_step + done_before), 4),
                   "lr": round(self._lr(epoch * self.steps + self.steps - 1), 6)}
        if (epoch + 1) % self.val_every == 0 or epoch + 1 >= self.epochs:
            metrics.update(self._validate(epoch))
        return {"done": True, "metrics": metrics}

    @torch.no_grad()
    def _validate(self, epoch: int) -> dict:
        """Mean IoU over "other" and the run's classes, and cover error per class in percentage points."""
        if not self.valid:
            return {}
        self.model.eval()
        n = len(self.ids) + 1
        inter, union = np.zeros(n), np.zeros(n)
        within, frames = np.zeros(n), 0
        try:
            for at in range(0, len(self.valid), self.batch):
                imgs, labs = self._batch(list(range(at, min(at + self.batch, len(self.valid)))), epoch, self.valid, False)
                up = torch.nn.functional.interpolate(self.model(imgs), size=labs.shape[-2:], mode="bilinear",
                                                     align_corners=False)
                pred, labs = up.argmax(1).cpu().numpy(), labs.cpu().numpy()
                for p, t in zip(pred, labs):
                    ok = t != IGNORE
                    for k in range(n):
                        pk, tk = (p == k) & ok, (t == k) & ok
                        inter[k] += (pk & tk).sum()
                        union[k] += (pk | tk).sum()
                        within[k] += abs(pk.sum() - tk.sum()) / max(1, ok.sum()) * 100 <= 10
                    frames += 1
        finally:
            self.model.train()
        seen = union > 0
        out = {"val_miou": round(float((inter[seen] / union[seen]).mean()) if seen.any() else 0.0, 4),
               "val_frames": frames}
        names = self.arch["classes"]
        for k in range(n):
            out[f"val_iou_{names[k]}"] = round(float(inter[k] / union[k]), 4) if union[k] else None
            out[f"val_cover_within_10_{names[k]}"] = round(float(within[k] / frames), 4)
        return out

    # ---- checkpoints ----

    def save(self, epoch: int, step: int) -> None:
        from app.train import models
        ck = {"model": self.model.state_dict(), "opt": self.opt.state_dict(), "epoch": epoch, "step": step,
              "best": self.best, "partial": self.partial if step else None}
        last = self.dir / "checkpoints" / "last.pt"
        tmp = last.with_name(".last.pt.tmp")
        torch.save(ck, tmp)
        os.replace(tmp, last)
        if step == 0 and epoch > 0:
            rows = [r for r in models.read_metrics(self.dir) if r["epoch"] == epoch - 1]
            if not rows or "val_miou" not in rows[0]:
                return                                   # best.pt from validated epochs only (D90)
            if rows[0]["val_miou"] > self.best or not (self.dir / "checkpoints" / "best.pt").is_file():
                self.best = max(self.best, rows[0]["val_miou"])
                tmp = last.with_name(".best.pt.tmp")
                torch.save({"model": self.model.state_dict(), "epoch": epoch, "score": rows[0]["val_miou"],
                            "kept_as": "best validation mean IoU"}, tmp)
                os.replace(tmp, self.dir / "checkpoints" / "best.pt")

    def unload(self) -> None:
        self.model = self.opt = None
        if self.device == "mps":
            torch.mps.empty_cache()
