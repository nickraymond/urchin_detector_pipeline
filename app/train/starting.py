"""Starting weights: a recorded choice per training run (S8 bite 3; spec stage 7).

Three kinds, and what each needs before a run may use it:

- "scratch": nothing.
- "pretrained": a model trained in this app, on outside data or on a project's own frames (Nick, 2026-12-08:
  Train new starts from his best earlier model of the type). Every outside source it was trained on
  must be an allowed outside source (app/datasets/outside.py) and it must itself have started
  from scratch, from another such model or from weights listed in PUBLISHED (D211), so no
  licence is hidden down the chain.
- "published": weights someone else released, listed in PUBLISHED with what is known of their
  licence. D209: YOLOX's COCO weights (Megvii's release 0.1.1rc0, Nano and Tiny) are listed on
  Nick's word (2026-12-09: "use the COCO weights for everything"), for the start-weights
  comparison; the weights carry no licence statement of their own (THIRD_PARTY_LICENSES, D62),
  and the run records that. Nick's earlier YOLOX weights were trained on the DUO set (Nick,
  2026-11-27: not a starting point for a camera model). A published file lives in the data
  folder (weights/published/<file>, never in git) and must match its sha256.

`record()` returns what the run stores in its run record, so a model always says what it
started from and under which licences.
"""

from __future__ import annotations

from pathlib import Path

from app.datasets import outside

KINDS = ("scratch", "pretrained", "published")
_YOLOX_RELEASE = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/"
_COCO_LICENCE = ("YOLOX COCO weights: no licence stated for the weights (code Apache-2.0; COCO images under Flickr's "
                 "terms); used on Nick's word, 2026-12-09 (D209)")
# name -> where the file comes from, what it is and what is known of its licence (D209)
PUBLISHED: dict[str, dict] = {
    f"yolox-{size}-coco": {"family": "yolox", "size": size, "file": f"yolox_{size}.pth", "url": _YOLOX_RELEASE + f"yolox_{size}.pth",
                           "bytes": n, "sha256": sha, "licence": _COCO_LICENCE,
                           "licence_source": "THIRD_PARTY_LICENSES (YOLOX); DESIGN D62, D209",
                           "label": f"YOLOX-{size.capitalize()} COCO weights (Megvii)"}
    for size, n, sha in (("nano", 7694953, "cd28f55fbbc1829f99d9ac9b38a16d259a22889739c8728ea877610201feff7b"),
                         ("tiny", 40755013, "9de513de589ac98bb92d3bca53b5af7b9acfa9b0bacb831f7999d0f7afaee8f0"),
                         # D210: the local copy (~/nereus_ml/weights/yolox_s_coco.pth); its size equals the release's
                         ("s", 72089125, "f55ded7181e1b0c13285c56e7790b8f0e8f8db590fe4edb37f0b7f345c913a30"))}
# D255, D259: RF-DETR, every Apache-2.0 size. Roboflow's README states the licence for "RF-DETR Nano, Small, Medium and
# Large detection, every RF-DETR-Seg size" (read 2027-01-01); each file's md5 is the one rfdetr 1.9.4 lists for it. 91 COCO
# classes. "auto": Train downloads a picked size's file as a job of its own, before the run
_RFDETR = "https://storage.googleapis.com/rfdetr/"
for _size, _url, _bytes, _sha in (
        ("det-nano", "nano_coco/checkpoint_best_regular.pth", 366287238, "d8d6b9ee57d4d0ed2b1f305163624712a0532cb7bce0c747317984fc5457440d"),
        ("det-small", "small_coco/checkpoint_best_regular.pth", 386045550, "d81979a9213a2109345158ce9232668df4c1ae52e9b8db3f2ec0a8cbad959b33"),
        ("det-medium", "medium_coco/checkpoint_best_regular.pth", 404992918, "749ff6071828aaffac63e204c4f4135ed3d6cdae4d702e086c360edc3b5768c8"),
        ("det-large", "rf-detr-large-2026.pth", 135954129, "0f4e20e19a99c0f8a62b5685f57f6c8b5c371c59081feda6752a0561a79ccf38"),
        ("seg-nano", "rf-detr-seg-n-ft.pth", 134545398, "a44613a4ecd6b5ba61a62002c600b0b6cb7a9da2936a45317ec4b62c635fb99b"),
        ("seg-small", "rf-detr-seg-s-ft.pth", 135042342, "6de3da31b2572cac214a1c76cce4a92a13966d56390ac2b3a3de9a8dc2b2bca3"),
        ("seg-medium", "rf-detr-seg-m-ft.pth", 143024058, "3ad325094735f431aee9962a8d204d68eb5bfc393d53e7e836e70998fef5ea58"),
        ("seg-large", "rf-detr-seg-l-ft.pth", 145055866, "ca7b7c630ba22496067cc4f034c4e70c8e47fd7adcea04c3a49aa8c1755cbe6b"),
        ("seg-xlarge", "rf-detr-seg-xl-ft.pth", 152713150, "77d67f2b8033fbb25e23f29c22c02a8f677b3939687e9a1a5fdde3765f33f423"),
        ("seg-2xlarge", "rf-detr-seg-2xl-ft.pth", 154851262, "f6e06ac5ebafd3f9f6f01c55a7f53b8785a1697037063a6adeb737c4c6ce4838")):
    _name = f"RF-DETR{'-Seg' if _size.startswith('seg') else ''} {_size.split('-')[1].capitalize()} COCO weights"
    PUBLISHED[f"rfdetr-{_size}-coco"] = {
        "family": "rfdetr", "size": _size, "file": f"rf-detr-{_size}.pth" if "coco/" in _url else _url, "url": _RFDETR + _url,
        "bytes": _bytes, "sha256": _sha, "licence": f"Apache-2.0 (Roboflow, {_name})",
        "licence_source": "THIRD_PARTY_LICENSES (RF-DETR); DESIGN D255, D259", "label": f"{_name} (Roboflow)", "auto": True}
NOT_OFFERED = [
    {"name": "Earlier YOLOX stage-1 weights (~/nereus_ml/runs)",
     "why": "Trained on Urchinbot + DUO + RF100; no DUO-trained weights (Nick, 2026-11-27)."},
]


class StartError(ValueError):
    """The starting weights asked for cannot be used; the message says why."""


def record(choice: dict | None, models: dict[str, dict] | None = None) -> dict:
    """Check a choice ({"kind": ..., "model": id | "name": ...}) and return the record for
    the run. `models` maps a model id to its run record ({"start": <record>, "outside":
    [{"key", "licence"}], ...}); only needed for "pretrained". A pre-trained start's `sources` carry each
    source's attribution text, its parent's start's sources included."""
    choice = choice or {"kind": "scratch"}
    kind = choice.get("kind")
    if kind == "scratch":
        return {"kind": "scratch", "licences": []}
    if kind == "published":
        name = choice.get("name") or choice.get("model") or ""
        pub = PUBLISHED.get(name)
        if pub is None:
            raise StartError(f"No published weights named {name!r}. Offered: {', '.join(PUBLISHED) or 'none'}.")
        return {"kind": "published", "name": name, "licences": [pub["licence"]],
                "licence_source": pub["licence_source"], "file": pub["file"], "sha256": pub["sha256"],
                "url": pub["url"], "family": pub["family"], "size": pub["size"]}
    if kind == "pretrained":
        run = (models or {}).get(choice.get("model") or "")
        if run is None:
            raise StartError(f"No model {choice.get('model')!r} to start from.")
        sources = run.get("outside") or []     # none: trained on this project's own frames; its chain is its parent's
        if not sources and "/" in (choice.get("model") or ""):
            raise StartError(f"Model {choice['model']} was not trained on outside data, and another project's own "
                             "frames are not a start here. Pick a model of this project, one pre-trained on outside "
                             "data, or scratch.")
        bad = [s["key"] for s in sources
               if not outside.BY_KEY.get(s["key"], {}).get("allowed")]
        if bad:
            raise StartError(f"Model {choice['model']} was trained on {', '.join(bad)}, which "
                             "is not an allowed outside source.")
        parent = run.get("start") or {"kind": "scratch"}
        # D211: a listed published start (YOLOX's COCO weights, D209) is part of the chain; its licence line carries on
        if parent.get("kind") not in ("scratch", "pretrained") and not (
                parent.get("kind") == "published" and parent.get("name") in PUBLISHED):
            raise StartError(f"Model {choice['model']} itself started from {parent.get('kind')} "
                             "weights: not a clean pre-trained start.")
        licences = sorted({outside.BY_KEY[s["key"]]["licence"] for s in sources}
                          | set(parent.get("licences") or []))
        # QE PR 90: each source with its attribution text, the parent's own start's sources too (the whole chain)
        chain = {}
        for s in [*sources, *(parent.get("sources") or [])]:
            chain.setdefault(s["key"], outside.attribution_of(s["key"]))
        out = {"kind": "pretrained", "model": choice["model"], "licences": licences, "sources": list(chain.values())}
        if "/" in choice["model"]:          # Lead call, lead 8: a model of another project, "<project>/<model id>"
            out["project"], out["model"] = choice["model"].split("/", 1)
            out["version"] = run.get("version")
        return out
    raise StartError(f"Unknown starting weights {kind!r}. Pick one of: {', '.join(KINDS)}.")


def folder(data_dir) -> Path:
    return Path(data_dir) / "weights" / "published"


def published_path(data_dir, name: str):
    """The published file's place in the data folder (D209), and a message if it is missing or not the file listed."""
    import hashlib
    pub = PUBLISHED[name]
    p = folder(data_dir) / pub["file"]
    if not p.is_file():
        return p, (f"{pub['label']} are not in the data folder. " + (
            "Fix: start the run again from the Train page, which downloads them first." if pub.get("auto") else
            f"Download {pub['url']} ({pub['bytes']:,} bytes) to {p}."))
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    if h != pub["sha256"]:
        return p, f"{p} is not the file listed (sha256 {h[:12]}..., expected {pub['sha256'][:12]}...): download it again."
    return p, ""
