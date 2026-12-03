# Urchin ML detector style guide

*Version 1, 2026-12-02. Chosen by Nick (round 2, option 2, "be bold, fusia"; DESIGN D125f).
Copy this file into any Nereus tool's repo and build its pages from it: same look, same parts, no design from scratch.*

The idea in one line: **a quiet, square, light-grey workspace where colour only marks what matters: the one action,
what is running, what is done, and the classes.** Practical tools with style, not a generic AI dashboard.

---

## 1. Tokens (copy this block first)

```css
:root {
  /* ground and ink */
  --bg: #f3f3f5;        /* header and rail: light grey */
  --work: #fff;         /* the working area (Nick, 2026-12-02: white; header and rail stay grey) */
  --ink: #141414;       /* text */
  --mut: #6b6b70;       /* secondary text, labels, estimates */
  --rule: #dcdce1;      /* every line: table rows, bands, header, rail */
  /* colour, used only with meaning */
  --pri: #c026d3;       /* Fuchsia: the main action and "running" */
  --pri-ink: #fff;
  --tint: #fae5fc;      /* Fuchsia tint: active step, running label */
  --ok: #0f9f8c;        /* teal: done */
  --ok-tint: #d6f2ed;
  /* type: system fonts only, nothing loaded from the internet */
  --sans: Inter, -apple-system, "SF Pro Text", system-ui, sans-serif;
  --mono: "JetBrains Mono", "SF Mono", ui-monospace, Menlo, monospace;
}
body { background: var(--bg); color: var(--ink); font-family: var(--sans); font-variant-numeric: tabular-nums; }
```

Class colours (objects in pictures, legends): urchin `#e0218a`, sea star `#7c3aed`, fish `#0f9f8c`, kelp `#f59e0b`.
Nick's class palette (D125l): `#e0218a` `#7c3aed` `#0f9f8c` `#f59e0b` `#c026d3` `#1e3a8a` `#3b1f6b` `#6b6b70`. A new class takes
the next unused one; click a class's colour square to pick any colour (saved in classes.yaml). A class with no colour
keeps its old one from the app's fixed palette.

## 2. Rules

1. **Square.** No rounded corners anywhere (buttons, inputs, tables, labels). `border-radius: 0`.
2. **No cards.** Separate things with 1 px rules (`--rule`) and space, never boxes with shadows.
3. **One colour per meaning.** Fuchsia = act / running. Teal = done. Grey = waiting or left out. Class colours only for
   classes. Never use Fuchsia for decoration.
4. **One main button per screen**, Fuchsia (`.primary`). Every other button is white with a grey rule.
5. **Every button that starts work shows its cost under it** on its own line, small, grey, mono:
   `~2 min`, `3 videos · ~2 min`, `complete` when done. Same place and form on every page.
6. **Review buttons say "Review"** with what is left *beside* them in grey: `43 of 63 stills left to check`.
7. **Labels and numbers in mono**, uppercase labels with letter spacing (`CLASSES`, `STILLS`, `STATUS`).
   Text and buttons in the sans.
8. **Fewest words.** Labels of one or two words; no explanation sentences on screen; a tooltip at most.
9. **Reviews open on thumbnails first**, a click opens the detailed view. Items can be dropped from the thumbnails.
10. **Always show what the machine is doing**: the job bar in the header (section 4), and a status label on the item.

## 3. Layout

```
┌───────────────┬──────────────────────────────────────────┬──────────────────────────────┐
│ ▣ wordmark    │ Project / Page                            │ JOB NAME ▬▬▬▬▱▱ 41/86 · ~1 MIN │  header 52 px, rule under
├───────────────┼──────────────────────────────────────────────────────────────────────────┤
│ PROJECT A     │ Page title (30 px, 600)                                                   │
│ 01 Step one   │ one grey line of counts                                                   │
│ 02 Step two ◀ │ ─────────────────────────────────────────────────────────────────────── │
│ 03 Step three │ LABEL           STAT   STAT   STAT                    [ Main action ]   │  a band: rules above and below
│ 04 Step four  │ chips · Edit    86     63     20                      ~2 min            │
│               │ ─────────────────────────────────────────────────────────────────────── │
│ WORKSPACE     │ ☐ ▭  NAME      DATE      …                                   STATUS      │  table, mono headers
│ · Projects    │ ☑ ▭  Example   25-10-16  …                                   DONE        │
│ · Jobs        │ ─────────────────────────────────────────────────────────────────────── │
│               │ [ Review ]  43 of 63 left to check                                         │
└───────────────┴──────────────────────────────────────────────────────────────────────────┘
```

- **Left step rail** (220 px, rule on the right): the tool's steps numbered `01`…`04` in mono, the current one with
  a 3 px Fuchsia left edge on `--tint`; then `WORKSPACE` links.
- **Header**: wordmark with the reef mark (a 16 px square in pink / violet / teal thirds), breadcrumb, job bar at
  the far right behind a vertical rule.
- **Work views** (review, labelling, a video): picture on the right, never covered; tools in a dark left sidebar
  that folds to a strip.

## 4. Parts

| Part | Look |
|---|---|
| Main button | Fuchsia fill, white 600 14 px text, 8 × 16 px padding, square |
| Other button | white, 1 px `#bdbdc3` border, ink text |
| Button + estimate | button, then a 12 px mono `--mut` line under it (`.run` + `.est`) |
| Table | no fill; 11 px mono uppercase headers in `--mut`; 1 px rule under every row |
| Status label | 12 px mono uppercase, 2 × 8 px padding: done = teal on `--ok-tint`, running = Fuchsia on `--tint`, other = `--mut` text only |
| Check box | 14 px square, 1.5 px ink border; ticked = ink fill with a white tick |
| Class chip | 10 px colour square + name, no border |
| Job bar | mono 12 px uppercase: name, a 4 px bar (Fuchsia on `--rule`), done / total, time left, "+N queued"; paused shows Resume; click opens Jobs |
| Big number | 24-30 px sans 600 under a mono label, in a band with a rule on its left |
| Thumbnail | 64 × 36 px in lists, square corners; grids of 120 px tiles with status and a corner × to drop |

## 5. Copy-paste starter

```html
<header><a href="/">tool</a><span id="job-bar" data-live="/live/jobbar"></span></header>
<div class="shell">
  <nav class="rail"><div class="grp">Project</div>
    <a class="on" href="#"><b>01</b>Step one</a><a href="#"><b>02</b>Step two</a></nav>
  <main>
    <h1>Step one</h1><p class="hint">3 of 4 included</p>
    <div class="band">
      <div><div class="lbl">Classes</div><p class="cls"><span><i style="background:#e0218a"></i>urchin</span></p></div>
      <form class="run"><button class="primary">Run</button><span class="est">3 videos · ~2 min</span></form>
    </div>
    <table>…</table>
    <div class="run row"><a class="button primary" href="#">Review</a><span class="est">43 of 63 left to check</span></div>
  </main>
</div>
```

The full CSS lives in this repo's `app/web/static/style.css` (the blocks headed "Nereus style" and "Videos + OWL and other step pages"); copy them with this file.

## 6. Words and numbers

- Numbers with units and totals: `3 of 29 videos · about 40 min left`.
- Times: `~2 min`, `~45 min`, `1.5 h`; done work says `complete`.
- Keys as key caps next to their action: `Accept Enter`, `Delete X`, `Undo Z`.
- American English; the product wordmark is a placeholder ("nereus") until Nick names it.
