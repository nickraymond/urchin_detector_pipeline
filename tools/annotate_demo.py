"""A review copy of the Annotate page with made-up media in every state (sprint AN, for the UI review against Nick's
mockup). Nothing here is real footage and nothing leaves 127.0.0.1: a stand-in dashboard serves synthetic stills.

    uv run python tools/annotate_demo.py /tmp/an_demo [--port 8000]

Then open http://127.0.0.1:8000/p/reefcheck_r2/annotate/media . Stops with Ctrl-C. Needs ffmpeg on PATH.
"""

from __future__ import annotations

import argparse
import io
import json
import random
import subprocess
import threading
import time
from pathlib import Path

import httpx
import uvicorn
from PIL import Image, ImageDraw, ImageFilter

from app.cloud.standin import StandIn
from app.web import server

KEY = "nrk_demo_key"


def still(seed: int, size=(640, 360)) -> bytes:
    """A made-up seafloor: blue-green water, grey rocks, a few dark purple urchins."""
    rnd = random.Random(seed)
    im = Image.new("RGB", size, (53, 81, 79))
    d = ImageDraw.Draw(im)
    w, h = size
    for _ in range(6):
        x, y = rnd.randint(0, w), rnd.randint(h // 3, h)
        g = rnd.randint(70, 110)
        d.ellipse([x - 120, y - 40, x + 120, y + 40], fill=(g, g + 12, g))
    for _ in range(rnd.randint(2, 7)):
        x, y, r = rnd.randint(30, w - 30), rnd.randint(h // 2, h - 20), rnd.randint(8, 18)
        d.ellipse([x - r, y - r, x + r, y + r], fill=(58, 36, 64))
    im = im.filter(ImageFilter.GaussianBlur(1))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=85)
    return buf.getvalue()


def video(path: Path, seconds: int, source: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"{source}=size=640x360:rate=10",
                    "-t", str(seconds), "-pix_fmt", "yuv420p", str(path)], check=True)


class DemoOwl:
    """A stand-in for OWLv2 in the review copy (no torch, no weights): a few small boxes per prompt, the same ones for
    the same still every time, so the Label step can be clicked through."""

    def __init__(self, job):
        self.prompts, self.box_min, self.last_boxes = [], None, None

    def set_prompts(self, prompts):
        self.prompts = list(prompts)

    def run(self, image, top_k):
        import random

        import numpy as np
        a = np.asarray(image.resize((32, 18)), dtype=np.uint8)
        rng = random.Random(int(a.sum()))
        self.last_boxes = []
        for p in self.prompts:
            for _ in range(rng.choice((0, 0, 1, 2, 3))):
                w, h = rng.uniform(0.04, 0.09), rng.uniform(0.07, 0.14)
                x, y = rng.uniform(0.02, 0.9), rng.uniform(0.3, 0.82)
                self.last_boxes.append([p, round(rng.uniform(0.2, 0.85), 4),
                                        [round(x, 4), round(y, 4), round(min(1, x + w), 4), round(min(1, y + h), 4)]])
        return ({p: 0.5 for p in self.prompts}, np.zeros((top_k, 768), np.float16), np.zeros(768, np.float32))


from tests import fake_sam  # noqa: E402

fake_sam.COLOURS["urchin"] = (58, 36, 64)    # the made-up stills' urchins (the SAM job imports this module)
DemoSam = fake_sam.FakeBoxPredictor


def demo_judge(img, m, name) -> str:
    """Pre-check's stand-in for the review copy: yes on every other mask."""
    return "yes" if m["mask_id"] % 2 else "no"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    root = a.folder.resolve()
    root.mkdir(parents=True, exist_ok=True)
    data, media = root / "data", root / "media"
    data.mkdir(exist_ok=True)

    dash = StandIn(KEY).start()
    st = dash.state
    org = st.add_org("nereus-vision")
    st.add_org("NOAA-AOML")
    for cam in ("BMCAM_000", "BMCAM_001", "BMCAM_002"):
        st.add_camera(org, cam.lower(), cam)
    for i in range(24):
        cam = "bmcam_000" if i < 14 else "bmcam_002"
        st.add_media(org, still(i), camera_id=cam, captured_at=f"2026-12-{1 + i % 12:02d}T10:{i:02d}:00Z")

    video(media / "dive" / "GX010442.MP4", 20, "life")
    video(media / "dive" / "GX010451.MP4", 30, "mandelbrot")
    (media / "kelp_transect_04").mkdir(parents=True, exist_ok=True)
    for i in range(8):
        (media / "kelp_transect_04" / f"T04_{i:03d}.jpg").write_bytes(still(100 + i))

    key_file = root / "staff_key"
    key_file.write_text(KEY + "\n")
    key_file.chmod(0o600)
    cfg = root / "config.local.toml"
    cfg.write_text(f'video_roots = {json.dumps([str(media)])}\ndata_dir = "{data}"\n'
                   f'[cloud]\ndashboard_url = "{dash.url}"\nstaff_key_file = "{key_file}"\n')

    from app.annotate import cleanup, owl_stills
    from app.stages import label
    owl_stills.MODEL_HOOK = "tools.annotate_demo:DemoOwl"
    cleanup.JUDGE_HOOK = "tools.annotate_demo:demo_judge"
    label.PREDICTOR = "tools.annotate_demo:DemoSam"
    from app.optimize import runs
    runs.PREDICTOR_HOOK = "tests.optimize_fixtures:Predictor"
    app = server.create_app(cfg)
    base = f"http://127.0.0.1:{a.port}"
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=a.port, log_level="warning"))
    threading.Thread(target=srv.run, daemon=True).start()
    while not srv.started:
        time.sleep(0.1)

    c = httpx.Client(base_url=base, headers={"Origin": base}, timeout=60)
    p = "/p/reefcheck_r2/annotate/media"
    if not (data / "projects" / "reefcheck_r2").is_dir():
        c.post("/projects", data={"name": "reefcheck_r2", "set_name": "Reef Check simplified"})
        c.post(p + "/nereus/add", data={"org": org, "camera": "bmcam_000", "date_from": "2026-12-01",
                                        "date_to": "2026-12-14"})
        c.post(p + "/nereus/import")
        c.post(p + "/nereus/add", data={"org": org, "camera": "bmcam_002", "date_from": "2026-12-10",
                                        "date_to": "2026-12-12"})
        c.post(p + "/local/add", data={"path": str(media / "dive")})
        c.post(p + "/local/add", data={"path": str(media / "kelp_transect_04")})
        entries = json.loads((data / "projects" / "reefcheck_r2" / "annotate" / "sources.json").read_text())["entries"]
        first = next(e["id"] for e in entries if e.get("name") == "GX010442.MP4")
        c.post(p + "/slice", data={"entry": first})
        c.post("/p/reefcheck_r2/annotate/label/run", data={"mode": "image", "i": "2", "sam": "1"})
    if not (data / "projects" / "optimize").is_dir():      # D221: Optimize, with trained models and none of size Small
        from tests import optimize_fixtures as made
        c.post("/projects", data={"name": "optimize"})
        at = data / "projects" / "optimize"
        first = made.dataset(at, 11, 1920)
        made.model(at, "detector", "nano", first)
        second = made.dataset(at, 12, 1920)
        for kind, size in (("detector", "nano"), ("detector", "tiny"), ("instance", "nano"), ("instance", "tiny")):
            made.model(at, kind, size, second)
    for name, classes in (("counted", (1,)), ("counted_two", (1, 3))):            # D237: stills whose videos are there
        if (data / "projects" / name).is_dir():
            continue
        from tests import optimize_fixtures as made
        c.post("/projects", data={"name": name})
        at = data / "projects" / name
        number = made.filmed(at, media / name)
        for kind, size in (("detector", "nano"), ("detector", "tiny"), ("instance", "nano")):
            made.model(at, kind, size, number, classes=classes)
    server.start_phone(app, cfg)       # D201: the phone app on the phone server (:8941)
    from app.web import mobile
    print(f"Phone app: http://127.0.0.1:8941/a/{mobile.app_token(data)}/  (or this machine's network address)",
          flush=True)
    print(f"Review copy: {base}{p}", flush=True)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        srv.should_exit = True
        dash.stop()


if __name__ == "__main__":
    main()
