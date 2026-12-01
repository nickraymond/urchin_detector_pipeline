"""The screen job's worker (D100, D101): `python -m app.screen.worker <job.json>`.

Per video, in order: decode its keyframes only at 960 px; in each window of `every_s` seconds
keep the sharpest keyframe by Extract's blur score; drop it as a near-duplicate when its dHash
differs from the previous screened still of the video by fewer than `duplicate_distance` bits
(Extract's rule and setting); run OWLv2 once on the whole frame; save its scores and top-k patch
features and pooled embedding (D101). A window already in the index is skipped, so Resume and a re-run repeat no model pass
(the keyframes are decoded again, which is cheap). Pause ends ffmpeg and stops before the next
still; Cancel kills the worker, and a still is only written once complete.
"""

from __future__ import annotations

import time
from pathlib import Path

from app.jobctl import worker as jw
from app.screen import index, owl
from app.screen.keyframes import Keyframes
from app.stages import extract


def candidates(frames, every_s: float, n_windows: int):
    """(window, t, image, blur) per window: the sharpest keyframe in it, in time order. Times
    past the video's last window (rounding at the end) count in the last one."""
    best = None
    for t, im in frames:
        w = min(index.window_of(t, every_s), n_windows - 1)
        b = extract.blur_score(im)
        if best is not None and w != best[0]:
            yield best
            best = None
        if best is None or b > best[3]:
            best = (w, t, im, b)
    if best is not None:
        yield best


def screen_video(job: dict, model, v: dict, ctl, counter: dict) -> bool:
    """Screen one video. False if a pause came (the video is not marked done)."""
    folder, every = Path(job["folder"]), job["settings"]["every_s"]
    code, n_windows = v["path_code"], index.windows(v["duration_s"], every)
    old = index.read_stills(folder, code)
    seen = {r["w"]: r for r in old}
    # a video resumed mid-way adds the times of its earlier runs (index.partial)
    before = index.read_partial(folder, code)
    stats = {"windows": n_windows, "keyframes": 0, "decode_s": 0.0, "model_s": 0.0}
    t_start = time.perf_counter()

    def stop() -> bool:
        index.write_partial(folder, code, {
            "decode_s": before["decode_s"] + stats["decode_s"],
            "model_s": before["model_s"] + stats["model_s"],
            "wall_s": before["wall_s"] + time.perf_counter() - t_start})
        return False

    anchor = None          # the previous screened still's hash; windows come in time order
    frames = Keyframes(v["path"], job["settings"]["size"])

    def counted():
        for item in frames:
            stats["keyframes"] += 1
            yield item

    try:
        wait = time.perf_counter()
        for w, t, im, blur in candidates(counted(), every, n_windows):
            stats["decode_s"] += time.perf_counter() - wait      # decode + blur score
            if w in seen:                       # done in an earlier run
                if seen[w]["status"] == "screened":
                    anchor = seen[w]["hash"]
                wait = time.perf_counter()
                continue
            if ctl.pause_requested():
                return stop()
            h = extract.dhash(im)
            rec = {"w": w, "t": round(t, 3), "blur": blur, "hash": h}
            counter["i"] += 1
            if anchor is not None and extract.hash_distance(h, anchor) < job["duplicate_distance"]:
                index.add_still(folder, code, {**rec, "status": "duplicate"})
                jw.emit("item", i=counter["i"], n=counter["n"], name=f"{code} {t:.1f} s",
                        skipped=True)
            else:
                t0 = time.perf_counter()
                scores, top, pooled = model.run(im, job["settings"]["top_k"])
                secs = time.perf_counter() - t0
                stats["model_s"] += secs
                boxes = getattr(model, "last_boxes", None)   # D125: OWL's boxes, when the model gives them
                index.add_still(folder, code, {**rec, "status": "screened", "scores": scores,
                                               **({"boxes": boxes} if boxes is not None else {})},
                                top, pooled)
                anchor = h
                jw.emit("item", i=counter["i"], n=counter["n"], name=f"{code} {t:.1f} s",
                        seconds=round(secs, 3), counts={"stills": 1})
                if jw.rest(ctl, job):
                    return stop()
            wait = time.perf_counter()
    finally:
        frames.close()
    recs = index.read_stills(folder, code)
    index.mark_done(folder, code, {
        **stats, "duration_s": v["duration_s"],
        "stills": sum(r["status"] == "screened" for r in recs),
        "duplicates": sum(r["status"] == "duplicate" for r in recs),
        "decode_s": round(before["decode_s"] + stats["decode_s"], 2),
        "model_s": round(before["model_s"] + stats["model_s"], 2),
        "wall_s": round(before["wall_s"] + time.perf_counter() - t_start, 2),
        "runs": before.get("runs", 0) + 1})
    return True


def main() -> None:
    job = jw.load_job()
    ctl = jw.listen()
    folder = Path(job["folder"])
    idx = index.open_index(folder, job["settings"], job["prompts"])
    if idx.get("moved_to"):
        print(f"index made with other settings moved to {idx['moved_to']}", flush=True)
    todo = [v for v in job["videos"] if not index.read_done(folder, v["path_code"])]
    done_w, total_w = index.progress(folder, job["videos"], job["settings"]["every_s"])
    counter = {"i": done_w, "n": total_w}
    t0 = time.perf_counter()
    model = owl.make(job)
    model.set_prompts(job["prompts"])
    if hasattr(model, "box_min"):   # D125: the box head runs from this score
        model.box_min = job["settings"].get("box_min")
    jw.emit("loaded", seconds=round(time.perf_counter() - t0, 1))
    print(f"device {job.get('device')}, {len(todo)} of {len(job['videos'])} videos to screen, "
          f"prompts {job['prompts']}", flush=True)
    for v in todo:
        if ctl.pause_requested() or not screen_video(job, model, v, ctl, counter):
            jw.emit("paused")
            return
        d = index.read_done(folder, v["path_code"])
        counter["i"] = index.progress(folder, job["videos"], job["settings"]["every_s"])[0]
        print(f"{v['path_code']}: {d['stills']} stills, {d['duplicates']} duplicates, "
              f"{d['keyframes']} keyframes, decode {d['decode_s']} s, model {d['model_s']} s, "
              f"wall {d['wall_s']} s for {v['duration_s']:.0f} s of video", flush=True)
    s = index.summary(folder, job["videos"])
    ratio = f", {s['ratio']:.2f}x footage time" if s["ratio"] is not None else ""
    jw.emit("done", message=f"{s['done']} videos screened, {s['stills']} stills{ratio}")


if __name__ == "__main__":
    jw.run(main)
