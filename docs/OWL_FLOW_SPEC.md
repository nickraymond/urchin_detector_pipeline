# OWL_FLOW_SPEC.md: OWL boxes → SAM flow (approved by Nick, 2026-12-01)

Approved in builder 12's chat ("approved", 2026-12-01) against the mock `docs/mocks/owl_flow_2026-12-01.html`
(app styles only, placeholder pictures, example numbers). Layout rules: `docs/UI_BRIEF.md`. Build after the weekly
token reset (Nick: "save for after reset"); no step is built before this spec is merged.

## Flow (project page order)
1. **Classes** (new page, before videos): name, prompts, kind, color; add / remove. **Saved class sets**: save the
   current list under a name, load one into a new project. Preloaded sets:
   - "Reef Check v10": the species list of the RCCA Manual, 10th edition (SPEC Q14, link there). Read from the
     manual when built; never typed from memory.
   - "Reef Check simplified": one class per group, urchin (all urchins) and fish (all fish) merged (Nick).
   Class ids stay append-only (spec), so Datasets / Train / Models keep working; a loaded set maps by name.
2. **Ingest**: as today (videos are read in place; nothing leaves the laptop).
3. **OWL screen** (replaces Pick clips on the main path): the classes of step 1; video list with include / exclude
   (excluded greyed in place), list / grid, sort by site, date, diver, name. Site, date, diver are parsed from the
   file name (e.g. `Site-Name-YY-MM-DD-HHMM-Diver-cN`); a name that does not parse shows them blank. Run OWL:
   OWLv2 with the box head on the GPU (MPS; `PYTORCH_ENABLE_MPS_FALLBACK=1`), one still per 2.5 s window from
   keyframes, near-duplicates skipped as today; boxes, scores and embeddings stored. A still with no box at or
   above the box threshold (default 0.30) for the classes counted is not sent on. One-line estimate; progress
   in the job bar.
4. **Review boxes** (optional, suggested; built like Review labels): list of stills with status (to check /
   checked), filter by class, order by most / fewest boxes; viewer with the left sidebar: close-up of the
   selected box (zoom 1-8×, [ ]), class dropdown, X delete, B draw a missed box with a class, Space boxes on / off,
   score slider, legend, Tab next box, Enter accept, Z undo. Skip sends every still on as OWL boxed it.
5. **SAM labeling**: existing page, run on the stills of step 3 at full size from the original video, with
   "Use OWL boxes" and "Use text prompts" (both on by default): masks that overlap (IoU ≥ 0.5) are merged; masks
   found by only one are marked "to check".
6. **Review labels** (optional, suggested): as today plus an order "to check first" (Tab goes to them first).
   Export as today.
Off the main path, kept: Pick clips, Extract, Review frames (more frames from a stretch).

## Not in the MVP
"Mark empty" (drop stills like clicked examples): dropped (Nick). Timeline heat map: not in this spec.

## Evidence (research, 2026-12-01; folders under the data dir's research/)
- OWL boxes: MPS 0.4 s per still vs CPU 1.7 s, identical boxes (n = 6); all 1873 stills of reefcheck_r1 in 827 s.
- SAM text "urchin" vs OWL urchin boxes on 50 stills: 495 masks both, 72 text only, 93 boxes only.
- At box ≥ 0.3: 13 % of stills have no box of urchin / sea star / fish; 43 % none of urchin / sea star (fish boxes
  fire on open water).
Builder 12's hand-over note (lead 8's notes folder) has the scripts and details.

## Fits the training work
Stills become frames of the project with the same state and export as extracted frames, so Datasets, Train,
Models, Evaluate and the board work are unchanged; check against open S8-S11 PRs before each bite.
