"""The new workflow's review step (Nick, 2026-12-11): OWL -> SAM -> judge, and Nick sees only what is flagged.

Rule (crop-only judge, held-out on test_04: ~40 % auto-accepted at ~3 % wrong): a mask is auto-accepted when the
judge said "yes" and SAM's score >= --sam (default 0.58); everything else is flagged. Writes, for Nick to open on
the laptop only, <out>/flagged.html + <out>/crops/: every flagged mask, then a random spot-check sample of the
auto-accepted ones (to measure what slips through). Each tile has buttons; answers stay in the browser
(localStorage) and Export downloads them as JSON. No external links. Read-only on the project.

    uv run python research/vlm_judge/flag_page.py --project <p> --judged <run>.jsonl --out <dir>
"""

from __future__ import annotations

import argparse
import html
import json
import random
import sys
from collections import Counter
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import judge  # noqa: E402
from app.sam import results  # noqa: E402

BUTTONS = [("ok", "correct"), ("wrong", "not this object"), ("class", "wrong class"), ("unsure", "can't tell")]


def tiles(folder: Path, rows: list[dict], crops_dir: Path, section: str) -> list[str]:
    raw_cache, img_cache, out = {}, {}, []
    for r in rows:
        f = r["frame"]
        if f not in raw_cache:
            raw_cache[f] = json.loads(results.raw_path(folder, f).read_text())
            img_cache.clear()
            img_cache[f] = Image.open(folder / "frames" / f).convert("RGB")
        m = next(m for m in raw_cache[f]["units"][r["unit"]]["masks"] if m["mask_id"] == r["mask_id"])
        img = img_cache[f]
        plain, drawn = judge.crops(img, m, 384)
        stem = f"{Path(f).stem}_{r['mask_id']}"
        plain.save(crops_dir / f"{stem}_a.jpg", quality=88)
        drawn.save(crops_dir / f"{stem}_b.jpg", quality=88)
        judge.frame_view(img, m["box"], 480).save(crops_dir / f"{stem}_f.jpg", quality=80)
        key = f"{f}#{r['mask_id']}"
        btn = "".join(f'<button data-k="{html.escape(key)}" data-v="{v}">{t}</button>' for v, t in BUTTONS)
        out.append(f'''<div class="tile" data-s="{section}"><div class="imgs">
<img src="crops/{stem}_f.jpg" class="f"><img src="crops/{stem}_a.jpg"><img src="crops/{stem}_b.jpg"></div>
<div class="meta"><b>{html.escape(r["name"])}</b> · SAM {r["score"]:.2f} · judge {r["verdict"]} {r["confidence"]:.0f}
<br><i>{html.escape(str(r.get("reason", "")))}</i><br><span class="small">{html.escape(f)} · mask {r["mask_id"]}</span></div>
<div class="btns">{btn}</div></div>''')
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--project", type=Path, required=True)
    ap.add_argument("--judged", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sam", type=float, default=0.58)
    ap.add_argument("--sample", type=int, default=60, help="auto-accepted masks shown as a spot check")
    a = ap.parse_args()
    folder = a.project.resolve()
    rows = [json.loads(l) for l in a.judged.read_text().splitlines() if l.strip()]
    rows = [r for r in rows if not str(r.get("raw", "")).startswith("ERROR")]
    auto = [r for r in rows if r["verdict"] == "yes" and (r["score"] or 0) >= a.sam]
    flagged = [r for r in rows if r not in auto]
    random.Random(0).shuffle(sample := list(auto))
    sample = sorted(sample[:a.sample], key=lambda r: (r["frame"], r["mask_id"]))
    crops = a.out / "crops"
    crops.mkdir(parents=True, exist_ok=True)
    by = Counter(r["name"] for r in rows)
    fl = Counter(r["name"] for r in flagged)
    stats = "".join(f"<tr><td>{html.escape(n)}</td><td>{by[n]}</td><td>{fl[n]}</td><td>{by[n] - fl[n]}</td></tr>"
                    for n in sorted(by, key=lambda n: -by[n]))
    head = (f"<h1>Flagged masks</h1><p>{len(rows)} masks on {len({r['frame'] for r in rows})} frames. "
            f"Auto-accepted (judge yes, SAM &ge; {a.sam}): {len(auto)} ({len(auto) / max(1, len(rows)):.0%}). "
            f"Flagged for you: {len(flagged)}.</p><table><tr><th>class</th><th>masks</th><th>flagged</th>"
            f"<th>auto-accepted</th></tr>{stats}</table>")
    body = (head + f"<h2>Flagged ({len(flagged)})</h2>" + "".join(tiles(folder, flagged, crops, "flagged"))
            + f"<h2>Spot check: {len(sample)} auto-accepted masks</h2>"
            + "".join(tiles(folder, sample, crops, "auto")))
    page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Flagged masks</title><style>
body{{font-family:system-ui,sans-serif;margin:16px;background:#fafafa}} table{{border-collapse:collapse}}
td,th{{border:1px solid #ccc;padding:2px 8px}} .tile{{display:inline-block;vertical-align:top;width:560px;margin:6px;
padding:6px;background:#fff;border:2px solid #ddd}} .tile.done{{border-color:#c026d3}} .imgs img{{height:170px;margin-right:4px}}
.imgs img.f{{height:170px}} .small{{color:#777;font-size:11px}} button{{margin:4px 4px 0 0}} button.on{{background:#c026d3;color:#fff}}
#bar{{position:sticky;top:0;background:#fafafa;padding:6px 0}}</style></head><body>
<div id="bar"><button id="exp">Export answers</button> <span id="cnt"></span></div>{body}
<script>
const K = "flagged_page:" + location.pathname;
const S = JSON.parse(localStorage.getItem(K) || "{{}}");
function paint() {{
  document.querySelectorAll("button[data-k]").forEach(b => b.classList.toggle("on", S[b.dataset.k] === b.dataset.v));
  document.querySelectorAll(".tile").forEach(t => {{ const b = t.querySelector("button[data-k]");
    t.classList.toggle("done", !!S[b.dataset.k]); }});
  document.getElementById("cnt").textContent = Object.keys(S).length + " answered";
}}
document.querySelectorAll("button[data-k]").forEach(b => b.onclick = () => {{
  S[b.dataset.k] = b.dataset.v; localStorage.setItem(K, JSON.stringify(S)); paint(); }});
document.getElementById("exp").onclick = () => {{
  const rows = [...document.querySelectorAll(".tile")].map(t => {{ const k = t.querySelector("button[data-k]").dataset.k;
    return {{section: t.dataset.s, frame: k.split("#")[0], mask_id: +k.split("#")[1], answer: S[k] || null}}; }});
  const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([JSON.stringify(rows, null, 1)]));
  a.download = "flagged_answers.json"; a.click(); }};
paint();
</script></body></html>"""
    (a.out / "flagged.html").write_text(page)
    print(f"[flag] {len(rows)} masks: {len(auto)} auto-accepted, {len(flagged)} flagged -> {a.out / 'flagged.html'}")


if __name__ == "__main__":
    main()
