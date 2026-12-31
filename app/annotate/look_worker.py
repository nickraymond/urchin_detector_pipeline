"""Look-alike vectors (D249): `python -m app.annotate.look_worker <job.json>`. DINOv2 on a close-up of every mask of the
job's stills that has no vector yet, then the groups Review asks about. Pause stops after the stills in hand; a resumed job
does only what is missing.

The close-up and the vector are the ones the groups Nick reviewed on 2026-12-31 were made with (tools/lookalike_groups on
claude/project-thread-t6bicj): a square of 1.5 x the mask's longer side (40 px at least), no outline, black past the
picture's edge, 224 px, and the mean of DINOv2's patch features."""

from __future__ import annotations

import importlib
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from app import db, images
from app.annotate import look, phone
from app.jobctl import worker as jw
from app.sam import classes

BATCH = 64
AHEAD = 8          # stills read at once
PX = 224
MISSING = ("The DINOv2 weights ({model}) are not in the Hugging Face cache on this laptop. "
           "Fetch them once with: uvx hf download {model}   then press Review again.")


class Dino:
    def __init__(self, job: dict):
        os.environ["HF_HUB_OFFLINE"] = "1"
        import torch
        from transformers import AutoModel
        n = (job.get("limits") or {}).get("threads")
        if n:
            torch.set_num_threads(int(n))
        try:
            m = AutoModel.from_pretrained(job["model_id"], use_safetensors=True)
        except OSError as e:
            raise RuntimeError(MISSING.format(model=job["model_id"]) + f" ({e})") from None
        self.torch, self.device = torch, job.get("device") or "cpu"
        self.model = m.to(self.device).eval()
        self.mean = torch.tensor([.485, .456, .406], device=self.device)[:, None, None]
        self.sd = torch.tensor([.229, .224, .225], device=self.device)[:, None, None]

    def run(self, crops: np.ndarray) -> np.ndarray:
        """(n, PX, PX, 3) uint8 -> (n, look.DIM)."""
        torch = self.torch
        with torch.no_grad():
            x = torch.from_numpy(crops).permute(0, 3, 1, 2).to(self.device).float() / 255
            return self.model(pixel_values=(x - self.mean) / self.sd).last_hidden_state[:, 1:].mean(1).cpu().numpy()


def closeups(path: str, boxes: list) -> np.ndarray:
    from PIL import Image
    img = images.open_upright(Path(path)).convert("RGB")
    out = []
    for x0, y0, x1, y1 in boxes:
        s, cx, cy = max(x1 - x0, y1 - y0, 40) * 0.75, (x0 + x1) / 2, (y0 + y1) / 2
        out.append(np.asarray(img.crop([round(cx - s), round(cy - s), round(cx + s), round(cy + s)])
                              .resize((PX, PX), Image.LANCZOS)))
    return np.stack(out)


def main() -> None:
    job = jw.load_job()
    ctl = jw.listen()
    folder = Path(job["folder"])
    conn = db.connect(folder / "state.sqlite")
    try:
        look.repair(folder)
        todo = look.todo(folder, conn, job["files"])
        gone = [f for f in todo if f not in job["paths"]]
        todo = {f: ms for f, ms in todo.items() if f in job["paths"]}
        total, files, i = sum(map(len, todo.values())), list(todo), 0
        if files:
            if job.get("model_hook"):
                mod, name = job["model_hook"].split(":")
                model = getattr(importlib.import_module(mod), name)(job)
            else:
                model = Dino(job)
        with ThreadPoolExecutor(AHEAD // 2) as pool:
            for c in range(0, len(files), AHEAD):
                if ctl.pause_requested():
                    jw.emit("paused")
                    return
                t, part = time.perf_counter(), files[c:c + AHEAD]
                boxes = [[m["box"] for m in todo[f]] for f in part]
                x = np.concatenate(list(pool.map(closeups, [job["paths"][f] for f in part], boxes)))
                v = np.concatenate([model.run(x[n:n + BATCH]) for n in range(0, len(x), BATCH)])
                at, took = 0, (time.perf_counter() - t) / len(part)
                for f, b in zip(part, boxes):
                    look.append(folder, f, [m["mask_id"] for m in todo[f]], b, v[at:at + len(b)])
                    at, i = at + len(b), i + 1
                    jw.emit("item", i=i, n=len(files), name=f, seconds=round(took, 3), counts={"masks": len(b)})
                jw.rest(ctl, job)
        data = classes.read(folder)["data"]
        if data:          # the groups, so Clean up can say how many there are
            q = phone.queue(folder, conn, job["files"])
            look.cards(folder, conn, job["files"], q, data["classes"])
    finally:
        conn.close()
    jw.emit("done", message=f"Look-alikes: {total} masks" + (f"; {len(gone)} stills have no file" if gone else ""))


if __name__ == "__main__":
    jw.run(main)
