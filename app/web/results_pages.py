"""Results (D264; Nick approved the pictures 2027-01-01): /p/<name>/studio/results?model=<id>, opened from a trained model on
Models: the map of what the model found next to the person's labels, and the review of where the two differ, in groups or
one still at a time."""

from __future__ import annotations

import io
import json
import threading
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlencode

from fastapi import Form, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response

from app import images
from app.annotate import phone
from app.datasets import loaders, versions
from app.evaluate import run as eval_runs
from app.modelresults import act, find, store
from app.sam import classes, results
from app.stages import extract
from app.studio import plot
from app.train import job as train_job
from app.train import models, tiles
from app.web import mobile

KIND_NAMES = {"agreed": "Agreed", "other": "Other class", "missed": "Missed", "extra": "Extra"}
VECTOR_S = 0.02         # a close-up through the look-alike model and the map's layout, per find or label (D250's 0.012 and D251)


@lru_cache(maxsize=64)
def _sha(path: str, stamp: tuple) -> str:
    return versions.sha256_file(Path(path))


def sha_of(mdir: Path) -> str | None:
    p = mdir / "checkpoints" / "best.pt"
    try:
        st = p.stat()
    except OSError:
        return None
    return _sha(str(p), (st.st_mtime_ns, st.st_size))


def _small(path: str, stamp: float, box: tuple | None, size: int) -> bytes:
    """A JPEG of a still, or of a square of it (grey-green past its edge), `size` px on its longer side at most."""
    from PIL import Image
    img = images.open_upright(Path(path)).convert("RGB")
    if box:
        x0, y0, x1, y1 = box
        want = Image.new("RGB", (x1 - x0, y1 - y0), (53, 81, 79))
        part = (max(0, x0), max(0, y0), min(img.width, x1), min(img.height, y1))
        want.paste(img.crop(part), (part[0] - x0, part[1] - y0))
        img = want.resize((size, size), Image.LANCZOS)
    else:
        img.thumbnail((size, size), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=88)
    return buf.getvalue()


_crop = lru_cache(maxsize=512)(_small)          # a card's squares and the next card's
_still = lru_cache(maxsize=6)(_small)


def warm(folder: Path, items: list[dict]) -> None:
    """Cut the next card's squares while this one is looked at."""
    def work():
        for x in items:
            p = extract.find_file(folder, x["still"])
            try:
                p and _crop(str(p), p.stat().st_mtime, tuple(phone.square(x["box"])), 240)
            except OSError:
                continue                 # the page's own request says what is wrong
    threading.Thread(target=work, name="results-warm", daemon=True).start()


def path_of(polys: list[list[float]], x0: float = 0, y0: float = 0) -> str:
    """Outlines as an SVG path."""
    return "".join("M" + "L".join(f"{p[k] - x0:.1f},{p[k + 1] - y0:.1f}" for k in range(0, len(p), 2)) + "Z" for p in polys)


def just(ended: str | None) -> bool:
    """Whether a job ended within the last minute: the map's job is queued right after the finds', or never (the app quit in
    between), and then the page offers Make results again."""
    try:
        return (datetime.now() - datetime.fromisoformat(ended or "")).total_seconds() < 60
    except ValueError:
        return False


def register(app, templates, with_project, jobctl, job_view, model_rows):
    def url(request, name: str, page: str = "", **q) -> str:
        q = {k: v for k, v in q.items() if v not in ("", None)}
        return f"{mobile.base(request)}/p/{name}/studio/results{page}?" + urlencode(q)

    def opened(request, name: str, model: str, work):
        """work(cfg, info, conn, row, rdir) for a trained model of this project, else back to Models."""
        def inner(cfg, info, conn):
            row = next((r for r in model_rows(cfg, info["folder"]) if r["id"] == model and r.get("results")), None)
            sha = sha_of(models.root(info["folder"]) / model) if row else None
            if sha is None:
                return RedirectResponse(f"/p/{name}/studio/models", status_code=303)
            return work(cfg, info, conn, row, store.folder_of(info["folder"], model, sha))
        return with_project(request, name, inner)

    def class_list_of(info) -> list[dict]:
        return (classes.read(info["folder"])["data"] or {"classes": []})["classes"]

    def job_of(cfg, info, rdir: Path) -> dict | None:
        """The newest job of these results."""
        return next((j for j in jobctl(cfg).list() if j["kind"] in ("results", "results_map")
                     and j.get("project") == str(info["folder"]) and j["params"].get("results") == str(rdir)), None)

    def names_of(info, rdir: Path) -> tuple[dict[int, str], dict[int, str]]:
        """({class id: name}, {class id: color}) of the project, and of the model's classes that left the project's list."""
        cl = class_list_of(info)
        names = {c["id"]: c["name"] for c in cl if c.get("kind", "object") == "object"}
        recipe = models.read_recipe(rdir.parents[1])
        for i, n in zip(recipe["train"]["class_ids"], recipe["arch"].get("classes") or []):
            names.setdefault(int(i), n if isinstance(n, str) else str(i))
        return names, {i: classes.colour(i, cl) for i in names}

    def where(conn, file: str) -> str:
        """The still as a person knows it: its video and the time in it, else its file."""
        r = conn.execute("SELECT v.recording, f.timestamp_ms FROM frames f JOIN videos v ON v.path_code = f.video WHERE f.file = ?",
                         (file,)).fetchone()
        if not r or not r[0]:
            return Path(file).stem
        s = round((r[1] or 0) / 1000)
        return f"{r[0]} · {s // 60}:{s % 60:02d}"

    def drawn(info, x: dict, cl: list[dict], names: dict, colours: dict, raws: dict | None = None) -> dict:
        """An item with what a template shows of it. `raws`: the stills read so far, for a page with many of one still."""
        raws = {} if raws is None else raws
        yours = []
        if x["mask"] is not None and x["you"] is not None:
            if x["still"] not in raws:
                raws[x["still"]] = results.read(info["folder"], x["still"]) or {}
            m = next((m for u in raws[x["still"]].get("units", {}).values() for m in u["masks"] if m["mask_id"] == x["mask"]), None)
            if m:
                from app.export import writers
                yours = writers.polygons(results.decode_box(m["rle"], m["box"]), m["box"][0], m["box"][1])
        sq = phone.square(x["box"])
        return {**x, "name": KIND_NAMES[x["kind"]], "you_name": names.get(x["you"]), "model_name": names.get(x["model"]),
                "you_colour": colours.get(x["you"], "#6b6b70"), "model_colour": colours.get(x["model"], "#6b6b70"),
                "yours": path_of(yours), "theirs": path_of(x["poly"]), "square": sq, "side": sq[2] - sq[0],
                "ask": ask_of(x, cl, names)}

    def ask_of(x: dict, cl: list[dict], names: dict) -> dict:
        """The review's buttons: the pink one is the person's own label, or the model's class where there is none."""
        cid = x["model"] if x["you"] is None else x["you"]
        name = names.get(cid, "")
        known = any(c["id"] == cid for c in cl)
        return phone.answer_set({"masks": [{"unit": name}]}, cl, pick=not known)

    def estimate(info, row: dict, rdir: Path) -> float | None:
        """Seconds to make the results, from the times of the model's own evaluation."""
        at = plot._timed(info["folder"], row)
        if not at:
            return None
        recipe = models.read_recipe(rdir.parents[1])
        try:
            samples = find.still_samples(info["folder"], recipe["train"], row["kind"] == "instance")
        except (loaders.DatasetError, ValueError, KeyError):
            return None
        seen = set(eval_runs.done_files(rdir))          # the job goes on after these
        left = [s for s in samples if s["file"] not in seen]
        stills = len(left) * at["s"]
        if at["per_tile"]:
            scale, canvas = eval_runs.scale_for(info["folder"], recipe["train"]), int(recipe["train"]["tile"])
            stills = at["per_tile"] * sum(len(tiles.plan(round(s["width"] * f), round(s["height"] * f), canvas, scale["eval_overlap"]))
                                          for s in left for f in [tiles.factor_of(scale["eval_scale"], s, canvas) or 1.0])
        return stills + 2 * VECTOR_S * sum(len(s["boxes"]) for s in samples) + 15

    def page(request, name: str, template: str, cfg, info, row, **more):
        return templates.TemplateResponse(request, template, {"cfg": cfg, "info": info, "row": row, **more},
                                          headers={"Cache-Control": "no-store"})

    @app.get("/p/{name}/studio/results", response_class=HTMLResponse)
    def results_page(request: Request, name: str, model: str = "", error: str = ""):
        def work(cfg, info, conn, row, rdir):
            if not store.ready(rdir):
                job = job_of(cfg, info, rdir)
                live = job_view(job) if job and job["state"] not in ("done", "cancelled", "error", "missed") else None
                failed = job and job["state"] == "error" and job.get("message") or ""
                # between the two jobs: the second is queued by the first one's end
                between = job and job["kind"] == "results" and job["state"] == "done" and just(job.get("ended"))
                return page(request, name, "studio_results_make.html", cfg, info, row, job=live, between=bool(between and not live),
                            error=error or failed, seconds=None if live or between else estimate(info, row, rdir),
                            back=f"/p/{name}/studio/results?" + urlencode({"model": model}))
            names, colours = names_of(info, rdir)
            got = store.now(info["folder"], conn, rdir)
            n = store.counts(got, {i: names[i] for i in store.read(rdir)["class_ids"] if i in names})
            return page(request, name, "studio_results.html", cfg, info, row, n=n, names=names, colours=colours, kinds=KIND_NAMES,
                        stills=len(store.read(rdir)["stills"]), map=store.places(rdir) is not None, error=error)
        return opened(request, name, model, work)

    @app.get("/p/{name}/studio/results/make")
    @app.get("/p/{name}/studio/results/undo")
    def results_button_reloaded(name: str, model: str = "", view: str = ""):
        """A button's address, reloaded after a lost connection: the page the button is on."""
        review = "/review" if view else ""
        return RedirectResponse(f"/p/{name}/studio/results{review}?" + urlencode({"model": model, **({"view": view} if view else {})}),
                                status_code=303)

    @app.post("/p/{name}/studio/results/make")
    def results_make(request: Request, name: str, model: str = Form("")):
        def work(cfg, info, conn, row, rdir):
            error, job, jc = "", job_of(cfg, info, rdir), jobctl(cfg)
            if not store.ready(rdir) and not (job and job["state"] in act.OPEN):
                try:
                    p = find.params(cfg, info["folder"], model, rdir)
                    train_job.tool_python(p["trainer"], cfg.tools_dir)
                    jc.submit("results", p, project=str(info["folder"]))
                except (loaders.DatasetError, models.ModelError, ValueError) as e:
                    error = str(e)
            return RedirectResponse(f"/p/{name}/studio/results?" + urlencode({"model": model, **({"error": error} if error else {})}),
                                    status_code=303)
        return opened(request, name, model, work)

    @app.get("/p/{name}/studio/results/data")
    def results_data(request: Request, name: str, model: str = ""):
        """What the map draws: {"classes": [{"id", "name", "colour"}], "p": [[x, y, you or -1, the model or -1, kind, item]]}."""
        def work(cfg, info, conn, row, rdir):
            xy = store.places(rdir) if store.ready(rdir) else None
            if xy is None:
                return Response(status_code=404)
            names, colours = names_of(info, rdir)
            p = [[int(xy[x["id"]][0]), int(xy[x["id"]][1]), -1 if x["you"] is None else x["you"], -1 if x["model"] is None else x["model"],
                  store.KINDS.index(x["kind"]), x["id"]] for x in store.now(info["folder"], conn, rdir)]
            body = {"classes": [{"id": i, "name": names[i], "colour": colours[i]} for i in names], "p": p}
            return Response(json.dumps(body, separators=(",", ":")), media_type="application/json", headers={"Cache-Control": "no-store"})
        return opened(request, name, model, work)

    def item(info, conn, rdir: Path, i: int) -> dict | None:
        return next((x for x in store.now(info["folder"], conn, rdir) if x["id"] == i), None) if store.ready(rdir) else None

    def box(request, cfg, info, conn, row, rdir, i: int, edit: bool = False, error: str = "", was: str = ""):
        x = item(info, conn, rdir, i)
        names, colours = names_of(info, rdir)
        last = (store.lines(rdir) or [{"items": []}])[-1]
        gone = x is None                 # answered Can't tell or Several merged, or nobody says anything of it any more
        if gone:
            it = next((x for x in store.read(rdir)["items"] if x["id"] == i), None) if store.ready(rdir) else None
            if it is None:
                return Response("Not found.", status_code=404)
            x = {**it, "kind": "other" if None not in (it["you"], it["model"]) else "extra" if it["you"] is None else "missed", "seen": True}
        said = next((a["what"] for a in reversed(store.lines(rdir)) if any(y["i"] == i for y in a["items"])), "")
        return page(request, info["name"], "_results_box.html", cfg, info, row, x=drawn(info, x, class_list_of(info), names, colours),
                    gone=gone, edit=edit, error=error, was=was or said, undo=[y["i"] for y in last["items"]] == [i], where=where(conn, x["still"]),
                    base=mobile.base(request))

    @app.get("/p/{name}/studio/results/box", response_class=HTMLResponse)
    def results_box(request: Request, name: str, i: int = -1, model: str = ""):
        """The box of a dot."""
        return opened(request, name, model, lambda cfg, info, conn, row, rdir: box(request, cfg, info, conn, row, rdir, i))

    @app.post("/p/{name}/studio/results/box", response_class=HTMLResponse)
    def results_box_answer(request: Request, name: str, i: int = Form(...), what: str = Form(""), model: str = Form("")):
        def work(cfg, info, conn, row, rdir):
            error = ""
            try:
                if what == "undo":
                    last = (store.lines(rdir) or [{"items": []}])[-1]
                    if [y["i"] for y in last["items"]] != [i]:
                        raise ValueError("Something changed since. Nothing was undone.")
                    act.undo(conn, info["folder"], rdir, jobctl(cfg))
                else:
                    act.answer(conn, info["folder"], rdir, jobctl(cfg), what, [i], class_list_of(info), again=True)
            except ValueError as e:
                error = str(e)
            return box(request, cfg, info, conn, row, rdir, i, edit=True, error=error)
        return opened(request, name, model, work)

    @app.get("/p/{name}/studio/results/review", response_class=HTMLResponse)
    def results_review(request: Request, name: str, model: str = "", view: str = "groups", g: int = -1, s: int = -1, i: int = -1,
                       was: str = "", error: str = ""):
        """`view` groups: group `g`, or the first after it that has something left. `view` stills: still `s` with item `i`
        chosen; -1 = the first with something left."""
        def work(cfg, info, conn, row, rdir):
            if not store.ready(rdir):
                return RedirectResponse(f"/p/{name}/studio/results?" + urlencode({"model": model}), status_code=303)
            cl, (names, colours) = class_list_of(info), names_of(info, rdir)
            got = store.now(info["folder"], conn, rdir)
            more = {"view": view, "left": len(store.left(got)), "error": error, "was": was, "undo": bool(store.lines(rdir)),
                    "base": mobile.base(request), "link": lambda **q: url(request, name, "/review", model=model, **q)}
            if view != "stills":
                gs = store.groups(rdir, got)
                at = next((k for k, x in enumerate(gs) if x["g"] >= g), 0)
                if not gs:
                    return page(request, name, "studio_results_review.html", cfg, info, row, card=None, prev=None, next=None, **more)
                if at + 1 < len(gs):
                    warm(info["folder"], gs[at + 1]["items"])
                raws: dict = {}
                card = [drawn(info, x, cl, names, colours, raws) for x in gs[at]["items"]]
                return page(request, name, "studio_results_review.html", cfg, info, row, card=card, ask=card[0]["ask"], g=gs[at]["g"],
                            prev=more["link"](g=gs[at - 1]["g"]) if at else None,
                            next=more["link"](g=gs[at + 1]["g"]) if at + 1 < len(gs) else None, **more)
            order = store.stills(rdir, got)
            pick = next((x for x in got if x["id"] == i), None)
            if pick and not any(x["file"] == pick["still"] for x in order):        # "Open still" of one where both agree
                order.append({"n": len(order), "file": pick["still"], "left": 0})
            at = next((x for x in order if x["file"] == pick["still"]), None) if pick else next((x for x in order if x["n"] == s), None)
            at = at or next((x for x in order if x["left"]), None)
            if at is None:
                return page(request, name, "studio_results_review.html", cfg, info, row, card=None, prev=None, next=None, **more)
            mine = [x for x in got if x["still"] == at["file"]]
            rows = sorted((x for x in mine if x["kind"] in store.DIFFER or x is pick),
                          key=lambda x: (store.KINDS.index(x["kind"]) or 9, -(x["score"] or 0), x["id"]))
            sel = pick or next((x for x in rows if not x["seen"]), rows[0] if rows else None)
            raw = results.light(info["folder"], at["file"]) or {"width": 1, "height": 1}
            raws: dict = {}
            shown = [drawn(info, x, cl, names, colours, raws) for x in rows]
            n = at["n"]
            return page(request, name, "studio_results_still.html", cfg, info, row, still=at, count=len(order), where=where(conn, at["file"]),
                        rows=shown, sel=next((x for x in shown if sel and x["id"] == sel["id"]), None),
                        rest=[drawn(info, x, cl, names, colours, raws) for x in mine if x not in rows], W=raw["width"], H=raw["height"],
                        prev=more["link"](view="stills", s=n - 1) if n > 0 else None,
                        next=more["link"](view="stills", s=n + 1) if n + 1 < len(order) else None, **more)
        return opened(request, name, model, work)

    def whole(text: str, default: int = -1) -> int:
        return int(text) if text.lstrip("-").isdigit() else default

    @app.post("/p/{name}/studio/results/review")
    async def results_answer(request: Request, name: str):
        form = await request.form()
        model, view = str(form.get("model") or ""), str(form.get("view") or "groups")
        what, at = str(form.get("what") or ""), whole(str(form.get("at") or "-1"))
        ids = [int(v) for v in form.getlist("m") if str(v).isdigit()]

        def work(cfg, info, conn, row, rdir):
            q = {"model": model, "view": view if view == "stills" else ""}
            try:
                act.answer(conn, info["folder"], rdir, jobctl(cfg), what, ids, class_list_of(info), again=view == "stills")
            except ValueError as e:
                q["error"] = str(e)
                q.update({"i": ids[0]} if view == "stills" and ids else {"g": at})
            else:
                if view == "stills":          # the next one of this still, then of the next still that has any
                    order = store.stills(rdir, store.now(info["folder"], conn, rdir))
                    here = next((x for x in order if x["n"] == at), None)
                    to = here if here and here["left"] else next((x for x in order if x["n"] > at and x["left"]), None) or \
                        next((x for x in order if x["left"]), None)
                    q.update({"s": to["n"]} if to else {})
                else:
                    q["g"] = at               # the squares tapped out, else the next group
            return RedirectResponse(f"/p/{name}/studio/results/review?" + urlencode({k: v for k, v in q.items() if v != ""}), status_code=303)
        return opened(request, name, model, work)

    @app.post("/p/{name}/studio/results/undo")
    def results_undo(request: Request, name: str, model: str = Form(""), view: str = Form(""), at: int = Form(-1)):
        def work(cfg, info, conn, row, rdir):
            q = {"model": model, "view": view if view == "stills" else ""}
            last = (store.lines(rdir) or [{}])[-1]
            try:
                ids = act.undo(conn, info["folder"], rdir, jobctl(cfg))
            except ValueError as e:
                ids, q["error"] = [], str(e)
            if view == "stills":
                q.update({"i": ids[0], "was": last["what"]} if ids else {"s": at})
            else:
                g = next((x["g"] for x in store.groups(rdir, store.now(info["folder"], conn, rdir)) if any(y["id"] in ids for y in x["items"])), at)
                q.update({"g": g, **({"was": last["what"]} if ids else {})})
            return RedirectResponse(f"/p/{name}/studio/results/review?" + urlencode({k: v for k, v in q.items() if v != ""}), status_code=303)
        return opened(request, name, model, work)

    def picture(info, file: str, sq, size: int) -> Response:
        p = extract.find_file(info["folder"], file)
        if p is None:
            return Response(status_code=404)
        return Response((_crop if sq else _still)(str(p), p.stat().st_mtime, sq, size), media_type="image/jpeg", headers={"Cache-Control": "private, max-age=3600"})

    @app.get("/p/{name}/studio/results/crop/{i}.jpg")
    def results_crop(request: Request, name: str, i: int, model: str = "", s: int = 240):
        """The close-up of an item, without outlines: the page draws them."""
        def work(cfg, info, conn, row, rdir):
            x = next((x for x in store.read(rdir)["items"] if x["id"] == i), None) if store.ready(rdir) else None
            return picture(info, x["still"], tuple(phone.square(x["box"])), 240 if s <= 240 else 480) if x else Response(status_code=404)
        return opened(request, name, model, work)

    @app.get("/p/{name}/studio/results/still/{i}.jpg")
    def results_still(request: Request, name: str, i: int, model: str = ""):
        """The still of item `i`."""
        def work(cfg, info, conn, row, rdir):
            x = next((x for x in store.read(rdir)["items"] if x["id"] == i), None) if store.ready(rdir) else None
            return picture(info, x["still"], None, 1600) if x else Response(status_code=404)
        return opened(request, name, model, work)
