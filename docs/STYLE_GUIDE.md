# Urchin Detector style guide

*Version 2, 2026-12-15. Replaces v1 (2026-12-02). Owner: Nick. v1 look chosen by Nick (round 2, "be bold, fusia";
DESIGN D125f); v2 adds the rules Nick set in the approved Annotate mockups
(https://claude.ai/artifact/E5A5eetCcjBzS1wTsAeyKo, 2026-12-15).
For any Nereus tool, the dashboard included: copy this file and `docs/style_tokens.css`, build pages from them, design nothing from scratch.*

The idea in one line: **a quiet, square, light workspace where colour only marks what matters: the action,
what is running, what is done, and the classes.** Practical tools with style, not a generic AI dashboard.

---

## 1. Tokens

Paste `docs/style_tokens.css` first (same values as below). Contrast: Fuchsia 4.7:1 on white; teal 3.7:1 on white (fills and large marks only); teal text `--ok-ink` 5.8:1 on white, 4.8:1 on `--ok-tint`.
Class names: copy the ones in `docs/style_tokens.css` (`.pri`, `.btn`, `.next`, `.est`, `.foot`, `.t`, `.st`, `.tile`); the app's older `style.css` uses `.primary` / `.run` for the same parts.

| Token | Value | Use |
|---|---|---|
| `--bg` | `#f3f3f5` | header and rail; on the phone also a group's header row (Nick, 2027-01-01) |
| `--work` | `#fff` | every working area, work views included |
| `--ink` | `#141414` | text, links |
| `--mut` | `#6b6b70` | labels, estimates, secondary text |
| `--rule` | `#dcdce1` | every line |
| `--field` | `#bdbdc3` | input and grey-button border |
| `--pri` / `--tint` | `#c026d3` / `#fae5fc` | Fuchsia: action, running, current step |
| `--ok` / `--ok-tint` | `#0b949e` / `#d8eeef` | abalone teal (sampled from Nick's shell photo, his pick 2026-12-15): done (text on tint `--ok-ink` `#07717a`); was `#0f9f8c` in v1 |
| `--sans` | Inter, -apple-system, "SF Pro Text", system-ui | text and buttons |
| `--mono` | "JetBrains Mono", "SF Mono", ui-monospace, Menlo | labels, numbers, IDs, estimates |

Class colours: urchin `#e0218a`, sea star `#7c3aed`, fish `#1e3a8a` (navy; Nick 2026-12-15, was `#0f9f8c`, too close to done teal), kelp `#f59e0b`.
The palette's third slot `#0f9f8c` is also close to done teal; the app's class sets still use it (follow-up). Palette for new classes, in order:
`#e0218a` `#7c3aed` `#0f9f8c` `#f59e0b` `#c026d3` `#1e3a8a` `#3b1f6b` `#6b6b70`. Class colours are only for classes.

Brand mark: `docs/reef-mark.svg` (pink `#e0218a` / violet `#7c3aed` / abalone teal `#0b949e` thirds), 16 px beside the wordmark "Urchin Detector".

## 2. Rules

1. **Light only.** White work areas, light grey header and rail. No dark backgrounds, not even in labeling or review views.
2. **Square.** `border-radius: 0` everywhere.
3. **No cards.** Separate with 1 px `--rule` lines and space; no boxes with shadows.
4. **One colour per meaning.** Fuchsia = act / running. Teal = done. Grey = waiting or left out. Never decoration.
5. **Pink filled button = an action that runs or processes the data on this page** (`Label image`, `Clean up`,
   `Create dataset`). At most one pink button per section (band or step), never two side by side; v1's "one per screen" is relaxed to this.
6. **Next step = one grey button ending in "→"** (`Label →`, `Train →`): white fill, `--field` border, ink text,
   min-width 132 px. It looks the same on every page and sits at the bottom right, under a rule.
7. **All action and next-step buttons are right-aligned.** Nothing bottom-left.
8. **No sub-text under buttons**, except a time estimate under a pink button: time only (`~2 min`), never counts
   already shown elsewhere on the page. 12 px mono `--mut`, right-aligned under the button.
9. **Short labels.** One or two words: `Label image`, not `Run on this still`; `Image`, not `This image`.
10. **No filler text, ever.** No explanation sentences, sub-headers or helper lines on screen. A tooltip at most.
11. **Same width when a label swaps.** If a toggle changes a button's text (`Image` / `All 188`), the button keeps one width.
12. **Tables carry the words, rows carry the values.** Clear mono column headers (`Kept`, `Left out`); never repeat a
    word in each row. Uniform, fixed column widths. Numbers right-aligned in mono.
13. **"Columns" picker** at the far right above a table: check boxes to show optional fields (Date, Length, Size,
    Location…) and ↑ ↓ to reorder. The default view shows only the essentials.
14. **Folds per group, first one open.** Long lists group into folds (one per source, model type…); the first is
    open, the rest closed. The fold's header row is a table row with the group's values.
    On the phone every group's header row is `--bg` grey (`.row.grp`), never some of them (Nick, 2027-01-01).
15. **Source / target choice = tiles** in the style of Deploy's device tiles (section 4). Clicking a tile shows that
    choice's own view below.
16. **IDs.** Datasets and models get incrementing IDs: `d-000` detection, `s-000` segmentation, `p-000` panoptic
    (future); an optional user name beside it. Tables sort by ID and start ID, Name, Date.
17. **Detection and segmentation are kept visually apart** (own group or fold each).
18. **Reviews open on thumbnails first**; a click opens the detail view; drop from the thumbnail (× / ↺).
19. **Always show what the machine is doing**: job bar in the header, status label on the item.
20. **One page per step**, few jumps to sub-pages.

## 3. Layout

```
┌──────────────────────────────────────────────────────────────────────────────────────────┐
│ ▣ Urchin Detector   project / Page                          JOB ▬▬▬▱▱ 41/86 · ~1 MIN   │ header 52 px, --bg
├──────────────┬───────────────────────────────────────────────────────────────────────────┤
│ PROJECT      │ Page title (30 px, 600)                                                    │
│ 01 Annotate◀ │ one grey line of counts                                                    │
│ 02 Train     │ ▔▔▔▔▔▔▔▔ ▔▔▔▔▔▔▔▔ ▔▔▔▔▔▔▔▔ ▔▔▔▔▔▔▔▔ ▔▔▔▔▔▔▔▔   step strip (when a page has steps)│
│ 03 Deploy    │ ✓01 Add   02 Review 03 Label 04 Clean  05 Dataset                          │
│              │ ─────────────────────────────────────────────────────────────────────────  │
│ WORKSPACE    │ [All][Nereus][Local]          KEPT 188 │ LEFT OUT 26 │ [Columns]           │
│ · Projects   │ SOURCE   NAME   DEVICE   KEPT   LEFT OUT                                   │
│ · Jobs       │ ▾ Nereus cam-3 …  (fold open)                                              │
│ · Advanced   │ ▸ Local IMG_88…   (fold closed)                                            │
│              │                                                          [ Pink action ]  │
│              │                                                                  ~2 min   │
│              │ ─────────────────────────────────────────────────────────────────────────  │
│              │                                                             [ Label → ]   │
└──────────────┴───────────────────────────────────────────────────────────────────────────┘
```

- **Rail** (220 px, `--bg`, rule on the right): steps `01`… in mono; current step on `--tint` with a 3 px Fuchsia left edge.
- **Step strip** (inside a multi-step page): equal tiles, 3 px top edge: teal + `✓` done, Fuchsia on `--tint` current,
  `--rule` not yet; name 15 px, one mono count under it.
- **Main** on `--work`, padding 26 × 28 px, max-width ~1060 px.

## 4. Parts

| Part | Look |
|---|---|
| Pink button | `--pri` fill, white 600 14 px, padding 8 × 16 px |
| Grey button / next step | white, 1 px `--field` border, ink 600 14 px; next step ends in " →", min-width 132 px |
| Estimate | 12 px mono `--mut`, under a pink button, right-aligned, time only |
| Tile (source / device) | white, 1 px `--rule`, padding 14 px; title 600 15 px; a mono `dl` of key facts (key `--mut` left, value ink right); selected = 2 px Fuchsia border on `--tint`; hover = `--field` border |
| Filter toggle | row of grey buttons; the selected one ink fill, white text |
| Table | no fill; 11 px mono uppercase `--mut` headers, letter-spacing .1em; 1 px rule under every row; cells 9 × 10 px |
| Total row | last table row, 600 weight |
| Fold | header row = table row with ▸ / ▾ in mono; open body below, rule under the fold |
| Columns picker | grey `Columns` button; panel 240 px, white, 1 px `--field` border: check box + label + ↑ ↓ per field |
| Status label | 12 px mono uppercase, 2 × 8 px: done `--ok-ink` on `--ok-tint`; running Fuchsia (`#a21caf`) on `--tint`; other `--mut` only |
| Big number | 26 px sans 600 under a mono label, rule on its left |
| Check box | 14 px square, ink border; ticked = ink fill (`accent-color: #141414`) |
| Class chip | 10 px colour square + name, no border |
| Inputs | 14 px sans, 1 px `--field` border, padding 7 × 8 px, square |
| Thumbnail | 16:9, square corners; grids of 6 across; × top right to leave out, ↺ to bring back; left-out = 30 % opacity |
| Job bar | 12 px mono uppercase: name, 4 px bar (Fuchsia on `--rule`), done/total, time left |

## 5. Words and numbers

- Counts: `214 stills · 188 kept`. Times: `~2 min`, `1.5 h`; done work says `complete`.
- Dates `2026-12-15`, mono. IDs mono, 600.
- Keys as key caps next to their action: `Accept Enter`, `Delete X`.
- American English. Standard terms (precision, recall, mAP50), no knobs for end users.

## 6. Reference

- Approved mockups: https://claude.ai/artifact/E5A5eetCcjBzS1wTsAeyKo (Annotate, 2026-12-15).
- Live CSS: `app/web/static/style.css` ("Nereus style" blocks). Tokens: `docs/style_tokens.css`.
- Older pages in the app may still show v1 habits (dark review sidebar, estimates with counts); v2 wins.
