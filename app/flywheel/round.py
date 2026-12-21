"""One flywheel round end to end (D194; Nick, 2026-12-18: "can we try to get round 3 automated?").

Drives the running app the way its pages do (HTTP POSTs to 127.0.0.1) and waits on its jobs, so every step is an
ordinary job on the Jobs page. Each step first looks at what is already there, so a round started again after a stop
picks up where it was:

1. batch: a new project for the round's stills (class set of the training project), the Nereus stills of one camera
   and dates, then OWL + SAM on them;
2. dataset: Create dataset on the training project (every reviewed round merged into it, app/flywheel/merge.py);
3. train: the small model from scratch on that dataset; the app scores it on the dataset's test stills (evaluate);
4. review: the F1-best score threshold on those test stills (threshold.py), the model's masks into the batch's
   review, blind (m3_review.py), the round in the ledger, and the batch's phone token.

Status lines go to <training project>/flywheel/<round>.status. Nothing here sends anything off the laptop beyond what
the app's own Nereus import does.

    python -m app.flywheel.round <app url> <data dir> <training project> <round> <batch project> <org> <camera>
        <date from> <date to> <days of data in training> [--epochs N]
"""

from __future__ import annotations

import json
import sqlite3
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

from app.flywheel import ledger, m3_review, threshold
from app.jobctl.store import FINISHED as END     # done, cancelled, error, missed
POLL_S = 30


class RoundError(RuntimeError):
    pass


class NoNewStills(RoundError):
    """The batch's days hold no still that training does not have."""


class Round:
    def __init__(self, url: str, data_dir: Path, train: str, name: str, batch: str):
        self.url, self.data = url.rstrip("/"), Path(data_dir)
        self.train, self.name, self.batch = train, name, batch
        self.tdir, self.bdir = self.data / "projects" / train, self.data / "projects" / batch
        self.jobs = self.data / "jobs" / "jobs.sqlite"
        self.status = self.tdir / "flywheel" / f"{name}.status"

    # --- plumbing ---
    def say(self, text: str) -> None:
        self.status.parent.mkdir(exist_ok=True)
        with open(self.status, "a") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}\n")
        print(text, flush=True)

    def post(self, path: str, **form) -> str:
        """POST like the app's own form; returns where it redirected (the page's answer)."""
        req = urllib.request.Request(self.url + path, data=urllib.parse.urlencode(form).encode(), method="POST",
                                     headers={"Origin": self.url})

        class NoFollow(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, *a, **k):
                return None
        try:
            with urllib.request.build_opener(NoFollow).open(req, timeout=60) as r:
                return r.headers.get("location") or ""
        except urllib.error.HTTPError as e:
            if e.code in (302, 303):
                loc = e.headers.get("location") or ""
                if "error=" in loc:
                    raise RoundError(f"POST {path}: {urllib.parse.unquote_plus(loc.split('error=')[1])}")
                return loc
            raise RoundError(f"POST {path}: HTTP {e.code}") from e

    def latest(self, kind: str, folder: Path) -> dict | None:
        con = sqlite3.connect(f"file:{self.jobs}?mode=ro", uri=True)
        try:
            r = con.execute("select id, state, message, params from jobs where kind = ? and project = ? "
                            "order by id desc limit 1", (kind, str(folder))).fetchone()
        finally:
            con.close()
        return {"id": r[0], "state": r[1], "message": r[2], "params": json.loads(r[3])} if r else None

    def wait(self, kind: str, folder: Path, what: str) -> dict:
        j = self.latest(kind, folder)
        if j is None:
            raise RoundError(f"no {kind} job for {folder.name}")
        while j["state"] not in END:
            time.sleep(POLL_S)
            j = self.latest(kind, folder)
        if j["state"] != "done":
            raise RoundError(f"{what} (job {j['id']}) {j['state']}: {j['message']}")
        self.say(f"{what} done (job {j['id']}): {j['message']}")
        return j

    # --- steps ---
    def batch_step(self, org: str, camera: str, date_from: str, date_to: str) -> None:
        if not self.bdir.exists():
            set_name = json.loads((self.tdir / "class_set.json").read_text()).get("name", "")
            self.post("/projects", name=self.batch, set_name=set_name)
            self.post(f"/p/{self.batch}/annotate/media/nereus/add", org=org, camera=camera,
                      date_from=date_from, date_to=date_to)
            self.post(f"/p/{self.batch}/annotate/media/nereus/import")
            self.say(f"batch {self.batch}: {camera} {date_from} to {date_to}, import queued")
        self.wait("nereus_import", self.bdir, "import")
        if self.latest("sam", self.bdir) is None:
            self.leave_out_known()
            self.post(f"/p/{self.batch}/annotate/label/run", mode="all", sam="on")
            self.say("OWL + SAM queued")
        self.wait("owl_stills", self.bdir, "OWL")
        self.wait("sam", self.bdir, "SAM")

    def leave_out_known(self) -> None:
        """Stills the training project already has are left out of the batch (undoable, as Review's D), so they are not
        labelled and reviewed twice, and the merge has no clash."""
        from app import db
        from app.stages import review
        src, dst = db.connect(self.bdir / "state.sqlite"), db.connect(self.tdir / "state.sqlite")
        try:
            known = {v for (v,) in dst.execute("select video from frames") if v}
            kept = src.execute("select file, video from frames where status in ('kept','kept_hand')").fetchall()
            out = [f for f, v in kept if v in known]
            for f in out:
                review.act(src, self.bdir, f, "D")
        finally:
            src.close()
            dst.close()
        self.say(f"{len(kept) - len(out)} new stills, {len(out)} already in training left out")
        if len(out) == len(kept):
            raise NoNewStills(f"no new stills in the days of {self.batch}")

    def dataset_step(self) -> Path:
        merged = self.tdir / "flywheel" / "merged.json"
        last_merge = json.loads(merged.read_text())["rounds"][-1]["at"] if merged.exists() else ""
        j = self.latest("dataset", self.tdir)
        # a new one unless one is waiting or running, or the last one is done and newer than the last merge
        if j is None or (j["state"] in END and (j["state"] != "done" or self._ended(j["id"]) < last_merge)):
            self.post(f"/p/{self.train}/annotate/dataset/run", ds_name=f"flywheel {self.name}")
            self.say("Create dataset queued")
        self.wait("dataset", self.tdir, "dataset")
        return max((p for p in (self.tdir / "datasets").glob("v[0-9]*") if p.is_dir()),
                   key=lambda p: int(p.name[1:]))

    def _ended(self, job_id: int) -> str:
        con = sqlite3.connect(f"file:{self.jobs}?mode=ro", uri=True)
        try:
            return (con.execute("select ended from jobs where id = ?", (job_id,)).fetchone()[0] or "")
        finally:
            con.close()

    def train_step(self, ds: Path, epochs: int) -> Path:
        version = int(ds.name[1:])
        j = self.latest("train", self.tdir)
        if j is None or self._trained_on(j) != version:
            loc = self.post(f"/p/{self.train}/train/run", version=version, model_type="yoloxproto-nano-conv",
                            data="project", classes=",".join(str(c) for c in self._class_ids(ds)), input=256,
                            epochs=epochs, augment="standard", mosaic=0, val_every=25, seed=0,
                            start_kind="scratch", keep_awake=1)
            self.say(f"training queued ({urllib.parse.unquote(loc.split('model=')[-1]) if 'model=' in loc else loc})")
        j = self.wait("train", self.tdir, "training")
        model = Path(j["params"]["model_dir"])
        # the app queues the score when training ends (studio/score.after_train) or when the Models page opens:
        # open it once if none is queued for this model after a minute (QE on PR 333)
        deadline, nudged = time.time() + 3600, False
        while True:
            e = self.latest("evaluate", self.tdir)
            mine = e is not None and e["params"].get("model_id") == model.name
            if mine and e["state"] in END:
                break
            if not mine and not nudged and time.time() > deadline - 3540:
                urllib.request.urlopen(f"{self.url}/p/{self.train}/studio/models", timeout=120).read()
                nudged = True
                self.say("opened the Models page to queue the score")
            if time.time() > deadline:
                raise RoundError(f"no evaluate result for {model.name} within an hour of training")
            time.sleep(POLL_S)
        if e["state"] != "done":
            raise RoundError(f"evaluate of {model.name} (job {e['id']}) {e['state']}: {e['message']}")
        self.say(f"evaluate done (job {e['id']})")
        return model

    @staticmethod
    def _trained_on(job: dict) -> int | None:
        """The dataset version of a train job's model (its recipe), None if it has none."""
        try:
            recipe = json.loads((Path(job["params"]["model_dir"]) / "recipe.json").read_text())
            return recipe["train"]["dataset"]["version"]
        except (OSError, KeyError, ValueError, TypeError):
            return None

    def _class_ids(self, ds: Path) -> list[int]:
        m = json.loads((ds / "manifest.json").read_text())
        return [c["id"] for c in m["counts"]["classes"] if sum(c["objects"].values())]

    def review_step(self, model: Path, ds: Path, days: float) -> dict:
        th = threshold.best(model, ds)
        self.say(f"threshold {th['threshold']} (test stills: P {th['best']['p']}, R {th['best']['r']}, "
                 f"F1 {th['best']['f1']})")
        if not (self.bdir / "flywheel" / f"{self.name}.json").exists():
            r = m3_review.run(self.bdir, model, self.name, th["threshold"])
            s = r["stills"].values()
            self.say(f"model masks added: {sum(len(v['model_added']) for v in s)}, matched "
                     f"{sum(len(v['matched']) for v in s)}, SAM {sum(len(v['sam']) for v in s)}")
        m = json.loads((ds / "manifest.json").read_text())
        masks = sum(sum(c["objects"].values()) for c in m["counts"]["classes"])
        ledger.add(self.tdir, {"round": self.name, "project": self.batch, "model": model.name, "masks": masks,
                               "days": days, "date": time.strftime("%Y-%m-%d"), "threshold": th["threshold"],
                               "dataset": m.get("dataset_id")})
        from app.annotate import phone
        token = phone.token(self.bdir)
        self.say(f"ready for review: /m/{token} ({masks} masks in training)")
        return {"token": token, "masks": masks}


def run(url, data_dir, train, name, batch, org, camera, date_from, date_to, days, epochs=1000) -> dict:
    r = Round(url, data_dir, train, name, batch)
    try:
        r.batch_step(org, camera, date_from, date_to)
        ds = r.dataset_step()
        model = r.train_step(ds, epochs)
        return r.review_step(model, ds, days)
    except NoNewStills as e:
        r.say(f"skipped: {e}")
        raise
    except Exception as e:
        r.say(f"stopped: {type(e).__name__}: {e}")
        raise


if __name__ == "__main__":
    a = sys.argv[1:]
    ep = 1000
    if "--epochs" in a:
        i = a.index("--epochs")
        ep = int(a[i + 1])
        del a[i:i + 2]
    if len(a) != 10:
        raise SystemExit(__doc__)
    print(run(*a[:9], float(a[9]), ep))
