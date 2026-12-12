"""Summarise a VLM judge run (research/vlm_judge/judge.py): how many masks a rule would accept
without review, and how many wrong masks would slip through. Read-only; prints Markdown.

A mask is wrong when the reviewer deleted it or moved it to another class. A rule auto-accepts
a mask when the judge said "yes" with confidence >= c and SAM's score >= s; everything else goes
to review. The table lists, for each target "slip" rate, the rule that auto-accepts the most.

    python research/vlm_judge/summarise.py <run>.jsonl [more.jsonl ...]
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict


FLIP = {"kept": "deleted", "deleted": "kept"}


def load(paths, corrections=None):
    rows = []
    for p in paths:
        rows += [json.loads(l) for l in open(p) if l.strip()]
    rows = [r for r in rows if not str(r.get("raw", "")).startswith("ERROR")]
    if corrections:      # Nick's answers on the local review page: his label was wrong -> flip it
        wrong = {(c["frame"], c["mask_id"]) for c in json.load(open(corrections))
                 if c.get("answer") in ("my_label_wrong", "both_wrong")}
        n = 0
        for r in rows:
            if (r["frame"], r["mask_id"]) in wrong and r["gt"] in FLIP:
                r["gt"], n = FLIP[r["gt"]], n + 1
        print(f"Corrected labels: {n} masks flipped from the review page\n")
    return rows


def held_out(rows, target):
    """Pick the rule on frames whose name hashes even, report it on the odd ones (no peeking)."""
    import zlib
    # Split by frame (no frame in both halves) when there are enough frames; with few frames (test_04: 18)
    # a frame split is too lumpy (one half can hold no bad mask at all), so split by mask instead.
    by_frame = len({r["frame"] for r in rows}) >= 40
    key = (lambda r: r["frame"]) if by_frame else (lambda r: f'{r["frame"]}#{r["mask_id"]}')
    fit = [r for r in rows if zlib.crc32(key(r).encode()) % 2 == 0]
    test = [r for r in rows if zlib.crc32(key(r).encode()) % 2 == 1]
    b = best(fit, target)
    if b is None:
        return None
    return b, rule_stats(test, b["c"], b["s"]), len(fit), len(test)


def rule_stats(rows, c, s):
    acc = [r for r in rows if r["verdict"] == "yes" and r["confidence"] >= c and (r["score"] or 0) >= s]
    bad_acc = sum(r["gt"] != "kept" for r in acc)
    bad = sum(r["gt"] != "kept" for r in rows)
    return {"c": c, "s": s, "auto": len(acc) / max(1, len(rows)), "slip": bad_acc / max(1, len(acc)),
            "caught": 1 - bad_acc / max(1, bad), "n_auto": len(acc)}


def best(rows, target, judge=True):
    cs = range(0, 101, 5) if judge else [None]
    out = None
    for c in cs:
        for s in [x / 100 for x in range(40, 100, 2)]:
            if judge:
                st = rule_stats(rows, c, s)
            else:                                   # SAM score alone, the baseline
                acc = [r for r in rows if (r["score"] or 0) >= s]
                bad_acc = sum(r["gt"] != "kept" for r in acc)
                st = {"c": "-", "s": s, "auto": len(acc) / max(1, len(rows)), "slip": bad_acc / max(1, len(acc)),
                      "caught": 1 - bad_acc / max(1, sum(r["gt"] != "kept" for r in rows)), "n_auto": len(acc)}
            if st["n_auto"] and st["slip"] <= target and (out is None or st["auto"] > out["auto"]):
                out = st
    return out


def main(paths):
    corr = None
    if "--corrections" in paths:
        i = paths.index("--corrections")
        corr = paths[i + 1]
        paths = paths[:i] + paths[i + 2:]
    rows = load(paths, corr)
    gt = Counter(r["gt"] for r in rows)
    print(f"Masks judged: {len(rows)} ({dict(gt)}); mean {sum(r['seconds'] for r in rows) / max(1, len(rows)):.1f} s per mask\n")
    conf = Counter((r["gt"] == "kept", r["verdict"]) for r in rows)
    print("| reviewer \\ judge | yes | no | unsure |\n|---|---|---|---|")
    for ok, label in ((True, "kept"), (False, "deleted or moved")):
        print(f"| {label} | {conf[(ok, 'yes')]} | {conf[(ok, 'no')]} | {conf[(ok, 'unsure')]} |")
    print("\n| max wrong among auto-accepted | rule | auto-accepted | wrong masks caught |\n|---|---|---|---|")
    for t in (0.01, 0.02, 0.05):
        for judge in (True, False):
            b = best(rows, t, judge)
            name = "judge yes" if judge else "SAM score only"
            if b is None:
                print(f"| {t:.0%} | {name}: none reaches it | - | - |")
            else:
                rule = f"{name}, conf >= {b['c']}, SAM >= {b['s']:.2f}" if judge else f"{name} >= {b['s']:.2f}"
                print(f"| {t:.0%} | {rule} | {b['auto']:.0%} ({b['n_auto']}) | {b['caught']:.0%} |")
    print(f"\nHeld-out halves split by {'frame' if len({r['frame'] for r in rows}) >= 40 else 'mask'}.")
    print("\n| target | rule picked on half A | on half B: auto-accepted | on half B: wrong among auto-accepted |\n|---|---|---|---|")
    for t in (0.02, 0.05):
        h = held_out(rows, t)
        if h is None:
            print(f"| {t:.0%} | none | - | - |")
        else:
            b, st, nf, nt = h
            print(f"| {t:.0%} | conf >= {b['c']}, SAM >= {b['s']:.2f} ({nf} masks) | {st['auto']:.0%} of {nt} | {st['slip']:.1%} |")
    print("\n| class | masks | wrong | judge said no/unsure on wrong | judge said no/unsure on kept |\n|---|---|---|---|---|")
    by = defaultdict(list)
    for r in rows:
        by[r["name"]].append(r)
    for name, rs in sorted(by.items(), key=lambda kv: -len(kv[1])):
        wrong = [r for r in rs if r["gt"] != "kept"]
        kept = [r for r in rs if r["gt"] == "kept"]
        flag = lambda xs: sum(r["verdict"] != "yes" for r in xs)
        print(f"| {name} | {len(rs)} | {len(wrong)} | {flag(wrong)} | {flag(kept)} |")


if __name__ == "__main__":
    main(sys.argv[1:])
