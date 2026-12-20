"""OWL on stills (D183): `python -m app.annotate.owl_stills_worker <job.json>`. One OWLv2 pass per still that has no
boxes yet for every prompt of the job; its boxes (from index.BOX_MIN) go to <project>/owl_stills/<file>.json.
Pause stops before the next still; a resumed job skips the stills already done."""

from __future__ import annotations

import time
from pathlib import Path

from app import images
from app.annotate import crops, owl_stills
from app.jobctl import worker as jw
from app.screen import index, owl


def main() -> None:
    job = jw.load_job()
    ctl = jw.listen()
    folder = Path(job["folder"])
    t0 = time.perf_counter()
    model = owl.make(job)
    model.set_prompts(job["prompts"])
    model.box_min = index.BOX_MIN
    jw.emit("loaded", seconds=round(time.perf_counter() - t0, 1))
    files = owl_stills.todo(job)
    crop = crops.for_files(folder, files)      # D199: OWL sees only the camera's crop
    n_boxes = 0
    for i, f in enumerate(files, 1):
        if ctl.pause_requested():
            jw.emit("paused")
            return
        t = time.perf_counter()
        image = images.open_upright(Path(job["paths"][f])).convert("RGB")
        px = crops.pixels(crop[f], image.width, image.height) if f in crop else None
        model.run(image.crop(px) if px else image, index.TOP_K)
        boxes = model.last_boxes or []
        if px:
            boxes = crops.out_of(boxes, px, image.width, image.height)
        owl_stills.write(folder, f, job["prompts"], boxes, job["model_id"], crop.get(f))
        n_boxes += len(boxes)
        jw.emit("item", i=i, n=len(files), name=f, seconds=round(time.perf_counter() - t, 3),
                counts={"boxes": len(boxes)})
        jw.rest(ctl, job)
    jw.emit("done", message=f"OWL on {len(files)} still{'' if len(files) == 1 else 's'}, {n_boxes} boxes")


if __name__ == "__main__":
    jw.run(main)
