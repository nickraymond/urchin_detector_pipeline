"""OWLv2 whole frame (D100) for the screen worker: one image pass per still, scores for every
prompt, the top-k patch features by objectness for re-scoring later, and the pooled image
embedding (the L2-normalised mean of all patch features, as the PoC's `emb`) (D101).

Reused from the PoC (research/screen/screen_bench.py): the query embedding is the text model's
pooled output through `text_projection` (transformers 5.x: get_text_features returns an object,
not a tensor), and a prompt's score on a still is the sigmoid of its highest patch logit from
`class_predictor` on the image's patch features. That is what Owlv2ForObjectDetection.forward
computes. The box head runs too when `box_min` is set (OWL_FLOW_SPEC step 3, D125): one box per patch with its
best prompt, kept at score >= box_min, as Owlv2's post_process_object_detection (no NMS; research 2026-12-01). The full forward pass under the
app's torch 2.10.0 and transformers 5.24.1 gave the PoC's scores to 4 decimals on 6 stills (CPU).

The weights are read from the Hugging Face cache only (HF_HUB_OFFLINE): the screen never
downloads anything. Imports torch, so only the worker process loads this module.
"""

from __future__ import annotations

import os

import numpy as np

MISSING = ("The OWLv2 weights ({model}) are not in the Hugging Face cache on this laptop. "
           "Fetch them once with: uvx hf download {model}   then press Screen again.")


class Owl:
    def __init__(self, model_id: str, device: str = "cpu", threads: int | None = None):
        os.environ["HF_HUB_OFFLINE"] = "1"
        import torch
        from transformers import Owlv2ForObjectDetection, Owlv2Processor
        if threads:
            torch.set_num_threads(int(threads))
        try:
            self.proc = Owlv2Processor.from_pretrained(model_id)
            model = Owlv2ForObjectDetection.from_pretrained(model_id)
        except OSError as e:
            raise RuntimeError(MISSING.format(model=model_id) + f" ({e})") from None
        self.torch, self.device = torch, device
        self.model = model.to(device).eval()
        self._q = None
        self.prompts: list[str] = []
        self.box_min: float | None = None   # set: run() also fills last_boxes
        self.last_boxes: list | None = None   # None: the box head did not run (no "boxes" key is written)

    def set_prompts(self, prompts: list[str]) -> None:
        torch = self.torch
        t = self.proc(text=[list(prompts)], return_tensors="pt")
        with torch.no_grad():
            o = self.model.owlv2.text_model(input_ids=t["input_ids"].to(self.device),
                                            attention_mask=t["attention_mask"].to(self.device))
            q = self.model.owlv2.text_projection(o.pooler_output)        # (Q, 512)
        self._q = q[None]                                                # (1, Q, 512)
        self.prompts = list(prompts)

    def rescore(self, top) -> dict[str, float]:
        """Re-screen (D101, bite 4): {prompt: score} from a still's stored top-k patch features,
        through the class head only (no image pass). The PoC: correlation 0.992-1.0 with a full
        pass, about 0.3 ms per still."""
        torch = self.torch
        f = torch.from_numpy(np.asarray(top, dtype=np.float32))[None].to(self.device)   # (1, k, 768)
        with torch.no_grad():
            mask = torch.ones(1, len(self.prompts), dtype=torch.bool, device=self.device)
            logits, _ = self.model.class_predictor(f, self._q, mask)
            scores = torch.sigmoid(logits[0].float()).amax(0).cpu().tolist()
        return {p: round(float(s), 5) for p, s in zip(self.prompts, scores)}

    def run(self, image, top_k: int) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
        """({prompt: score}, top-k patch features (k, 768) float16, pooled embedding (768,)
        float32) for one RGB image."""
        torch = self.torch
        pix = self.proc(images=image, return_tensors="pt")["pixel_values"].to(self.device)
        with torch.no_grad():
            fmap = self.model.image_embedder(pixel_values=pix)[0]       # (1, H, W, 768)
            feats = fmap.reshape(1, -1, fmap.shape[-1])
            mask = torch.ones(1, len(self.prompts), dtype=torch.bool, device=self.device)
            logits, _ = self.model.class_predictor(feats, self._q, mask)  # (1, P, Q)
            scores = torch.sigmoid(logits[0].float()).amax(0).cpu().tolist()
            obj = self.model.objectness_predictor(feats)[0]               # (P,)
            idx = torch.topk(obj, min(top_k, obj.shape[0])).indices
            top = feats[0, idx].half().cpu().numpy()
            pooled = torch.nn.functional.normalize(feats[0].float().mean(0), dim=0).cpu().numpy()
            self.last_boxes = None if self.box_min is None else []
            if self.box_min is not None:   # [prompt, score, [x0, y0, x1, y1] as fractions of the image]
                pb = self.model.box_predictor(feats, fmap)[0].float().cpu()           # (P, 4) cx cy w h
                sc, lab = torch.sigmoid(logits[0].float()).max(-1)                   # (P,)
                W, H = image.size
                side = max(W, H)   # OWLv2 pads to a square at the bottom / right
                for i in torch.nonzero(sc >= self.box_min).flatten().tolist():
                    cx, cy, w, h = pb[i].tolist()
                    x0, y0, x1, y1 = (cx - w / 2) * side, (cy - h / 2) * side, (cx + w / 2) * side, (cy + h / 2) * side
                    self.last_boxes.append([self.prompts[int(lab[i])], round(float(sc[i]), 4),
                                            [round(max(0.0, x0) / W, 4), round(max(0.0, y0) / H, 4),
                                             round(min(W, x1) / W, 4), round(min(H, y1) / H, 4)]])
        return ({p: round(float(s), 5) for p, s in zip(self.prompts, scores)}, top,
                pooled.astype(np.float32))


def make(job: dict):
    """The model for a job; tests pass job["model_hook"] = "module:Class" (same interface)."""
    hook = job.get("model_hook")
    if hook:
        import importlib
        module, name = hook.split(":")
        return getattr(importlib.import_module(module), name)(job)
    return Owl(job["model_id"], job.get("device") or "cpu", (job.get("limits") or {}).get("threads"))
