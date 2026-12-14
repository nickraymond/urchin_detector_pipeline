# SPEC.md — urchin_detector_pipeline

*What Nick wants. Stable reference — agents skim this. Changes to the goal, scope or hard constraints
need Nick's approval and his own merge; recording his answers and verified facts does not (CLAUDE.md, rule 3).*
*Last updated: 2026-12-13*

## Goal

A local labeling tool, run in the browser on Nick's laptop, that turns a few GoPro videos
into reviewed training data for two on-camera models: COCO boxes for a detector and
per-pixel class masks for a segmenter. Done when Nick can start the app with one command,
walk six stages in the UI (ingest → pick clips → extract frames → review frames → SAM
labeling → review + export) on his ReefCheck videos (or on folders of still images), and the export passes the acceptance
criteria in `docs/source/mvp_spec.md`.

**Build 2 (added 2026-11-26; source `docs/source/build2_spec.md`):** in the same app, go from that
export to models proven on the bench cameras. First (Nick, 2026-11-27): one table of what each camera
(N6, Pi Zero 2W, AE3) can run for each kind of model (detector, segmenter, instance segmenter):
converts, fits, speed, memory, energy, and whether a camera can hold and run several models at once or
only one kind at a time; it needs no trained model. Then training. Done when Nick can, in the browser, train a detector
and a segmenter on a Build 1 export, compare them with older models and other model types, convert
both for the OpenMV N6 and the Raspberry Pi Zero 2W (and the AE3, inside the MVP spec's one-day time box), run them on the
bench units, and read one comparison page that says which model to put on which camera and why.
An instance segmenter can be trained and compared on the laptop; it is trained for a camera only if
the table shows that camera can run one.

**Build 3: Train and Deploy MVP (Nick, 2026-12-07; project thread "Plan training, real-time inference and edge
deployment").** The tool becomes something Nick's customers use: non-technical scientists with archival video. First
a basic MVP, widened later. Two flows in the same app, from mockups Nick approved on 2026-12-07
(claude.ai artifact "Train and deploy: screen mockups"):
- **Train:** pick a training set (a dataset version) and one or both model types, Boxes (the YOLOX-Nano ReLU6 detector,
  m2's recipe) and Outlines (the yoloxproto instance segmenter, m3's recipe). The tool makes every other choice. A
  Models page lists every saved model, newest first.
- **Deploy:** pick a saved model and one or more of Raspberry Pi Zero 2W, OpenMV N6 and OpenMV AE3 (all three from the
  start). The tool quantizes, compiles and checks the model on the test frames, shows laptop versus each device in a
  table and side by side on the same frames, then installs through a **deploy station**: Nick's Raspberry Pi 5 (unit 2).
  The board is plugged into the station; the station finds it, installs, runs the checks and ends on a green check.
  No over-the-air updates yet. Speed is shown as ms per tile, from measured data.
Done when Nick can, in the browser, train both model types on one dataset version, deploy one of them to all three
boards through the station, and see the green check for each.
Later, not in this MVP: large models (RF-DETR-Seg), a live video viewer, the large model as a label source,
over-the-air updates, on-device field logging, settings screens.

**Build 4: Import and Publish (Nick, 2026-12-13; project thread "Plan ML service from API contract"; plan: the doc
"ML service plan for the Nereus job API contract v1"; request to the dashboard project: `docs/source/build4_data_api_request.md`).**
The app keeps running only on Nick's laptop. It gains two links to his cloud, both through his Nereus dashboard service:
- **Import:** pick a customer, a camera and dates; that customer's stills and short video clips land in an ordinary
  project, so every existing page and job works on them unchanged.
- **Publish:** upload a **result set** to Nick's R2 storage and register it with the dashboard: OWL and SAM auto-labels,
  a trained model's detections, or per-frame boxes, masks and track ids for a video. Each result set is a COCO JSON file
  plus a manifest (source, generator, model version, classes, dates, who ran it, review state) and is never overwritten,
  so several result sets can cover the same images and the dashboard can let a user pick the source and the model version.
Nick sets the classes on the laptop for each run; the dashboard has no class controls. Files move only on signed links
the dashboard issues; the laptop holds no storage keys. Demos, in order: SF Bay stills imported and shown in the
dashboard with OWL and SAM boxes, masks, class names and scores; a held-back Reef Check video shown in that customer's
dashboard account as a media item (time stamp, GPS position, estimated from the site when the file has none) with
layers the dashboard draws from a result set of an RF-DETR-Seg Large model trained in the app; SF Bay ship detections
from a YOLOX detector once that deployment has about 200 clips to train on.
Done when Nick can, in the browser, import SF Bay stills and a short clip, label them, publish the labels, and see the
dashboard receive them.
Later, not in this build: a hosted job service with a job list and approvals and a remote GPU (the dashboard project's
"Nereus ML job API contract v1" is kept for that), live alerts, an overnight batch runner for a day's images.

## Background

- Full spec: `docs/source/mvp_spec.md` ("Urchin Monitoring MVP — Spec", Nick, 2026-11-24).
  That file is the source; this file is the condensed contract. If they disagree, stop and
  ask Nick.
- MVP purpose: choose the go-to-market camera (OpenMV N6 vs Raspberry Pi) from a one-day
  dawn-to-dusk bake-off measuring urchins, sea stars and kelp. This repo is Build 1 (the
  labeling tool) and Build 2 (train, compare, fit to the cameras, bench test: MVP milestones 2–3).
- Prior art for Build 2, read 2026-11-26, to be re-read by the builder before reuse: the local repo
  `ADIN_SPI_OpenMV/ml/` (YOLOX-Nano / -Tiny trainer, 8-bit export, compile scripts for both NPUs,
  on-board decode; results in `ml/yolox_urchin/STAGE1.md` and `ml/compile_gate_report.md`), its
  `pi/hil/` screen-in-loop rig, and its dataset licence records (`ml/urchin_data/`,
  `docs/urchin_datasets.md`); the data and earlier runs are in `~/nereus_ml/` (outside git).
- Prior art to inspect before writing code (S1 plan nibble), in the local repo
  `ADIN_SPI_OpenMV/ml/`:
  - `fomo/label_gui.py` + `test_label_gui.py`: a stdlib-only browser GUI that reviews
    **boxes** in `labels.jsonl` (source: file header, read 2026-11-24). No masks.
  - Reported by a read-only review on 2026-11-24, **to be re-checked in S1 before reuse**:
    path-safety and atomic-save helpers and canvas/keyboard code in `label_gui.py`; COCO
    writers in `rfdetr_gate/prep_coco.py` and `labeler_eval/hil_gt.py`; frame sampling from
    clips in `yolox_urchin/hil_stills.py`. The same review found no blur filter,
    near-duplicate filter, review grid, mask output or SAM use there.

## Inventory / environment

| Item | Qty | Role |
|---|---|---|
| MacBook, Apple M1 Max, 32 GB | 1 | runs the whole tool (Nick, chat 2026-11-24) |
| External SSD `/Volumes/Nick_R_SSD/NereusData` | 1 | source videos (read-only) and project data |
| ReefCheck videos under `nereus-camera-test-rig/2026-10-15_reefcheck` (3) and `2026-10-18_reefcheck_unpack` (29) | 32 files | labeling input (file count 2026-11-24; the two folders may overlap) |
| SAM 3.1 (`facebook/sam3.1`), fallback `facebook/sam3` | 1 | labeling model, laptop only |
| Raspberry Pi: 12 MP IMX708, 2 MP STARVIS IMX462 | — | bake-off cameras (later milestones; from the full spec) |
| OpenMV N6: 5 MP rolling shutter, 1 MP global shutter | — | bake-off cameras (later milestones; from the full spec) |
| OpenMV AE3: 1 MP global shutter | — | stretch goal (later milestones; from the full spec) |
| Bench unit: a Pi Zero 2W rig with the IMX708, an N6 and the AE3 (name in `config.local.toml`) | 1 | Build 2 bench rig; Nick sets it up, then one team test session owns it (chat 2026-11-27; make-up from the rig repo's SPEC, not re-checked on the unit) |
| A Pi 5, added by Nick later (name in `config.local.toml`) | 1 | drives the LCD screen and the power meter once bench tests run (Nick, chat 2026-11-27) |
| Public urchin datasets and earlier model runs in `~/nereus_ml/` | — | extra detector training data and starting weights, each with its recorded licence (Nick, chat 2026-11-26); the earlier YOLOX weights are not used for camera models (they include the DUO set; Nick, 2026-11-27) |

## Confirmed facts (verified, with sources)

- Two sampled ReefCheck videos are HEVC, 3840×2160, 29.97 fps, 68 s and 182 s long
  (ffprobe, 2026-11-24). Other videos not probed yet.
- Video names are ReefCheck-style (`<site>-<date>-<time>-<diver>-<tag>.MP4`), not
  GoPro `GX01xxxx`; the SSD also holds macOS `._*.MP4` shadow files that are not videos
  (file listing + ffprobe error, 2026-11-24).
- The laptop has ffmpeg / ffprobe and Python 3.13.5 (checked 2026-11-24).
- `uv` 0.13.10 is installed at `~/.local/bin` from the standalone installer
  (`uv --version`, 2026-11-24). The Hugging Face tool is run as `uvx hf ...`; it is not
  installed separately.
- Do not install tools with Homebrew on this laptop: on macOS 14 Homebrew builds from
  source (it tried to build `llvm` and `rust` for `hf` and `uv`; Nick's terminal, 2026-11-24).
- Nick is logged in to Hugging Face and has access to the gated repo `facebook/sam3.1`:
  `uvx hf download facebook/sam3.1 --dry-run` listed 12 files, 3.5 GB in total, the
  checkpoint being `sam3.1_multiplex.pt` (Nick's terminal output, 2026-11-24).
- Coding agents may view real frames (Nick, chat 2026-11-24).

## Safety / hard constraints (non-negotiable)

1. **Images stay on the laptop and on Nick's own services.** No third-party cloud APIs and no uploads to anyone
   else's service. Exceptions: Claude coding sessions may view frames (Nick, 2026-11-24); Build 2's bench test may send
   test frames to Nick's own bench units, over USB, the home network or Tailscale (Nick, 2026-11-26); Build 4 (Nick,
   2026-12-13): the app may download a customer's media from, and upload media and results to, Nick's own Nereus
   dashboard service and his own R2 storage, only over signed links that service issues, with no storage keys on the
   laptop. Reef Check's videos may be stored there (Nick, 2026-12-13). A cloud GPU stays out until Nick approves one.
2. **No tokens or secrets in git.** Hugging Face access only through `hf auth login`; the
   app never stores the token.
3. **Videos, frames, datasets and model weights stay out of git**, in the data folder named
   in `config.local.toml` (on the SSD). Source code lives in git.
4. **Source videos are read-only.** Never modify, move or delete them.
5. **Delete means move to `rejected/`**, never erase.
6. **Licenses:** on-camera models permissive only (Apache / MIT; BSD-3-Clause added with Build 2). The SAM License is
   acceptable for the labeling tool only. Build 2 (Nick, 2026-11-26): the same rule for every model
   the app can train, laptop-only ones included (no Ultralytics YOLO, which is AGPL-3.0); a model
   type is offered only when the licences of its code, its starting weights and any outside data
   are recorded in `THIRD_PARTY_LICENSES`. One exception, evaluation only (Nick, 2026-11-27): RF-DETR
   Atto, Femto and Pico (PML 1.0: needs a Roboflow platform plan; commercial self-hosting needs their Enterprise
   add-on) may be compiled, timed on the bench units and trained on the laptop, now that Nick has accepted Roboflow's
   terms on his own account (2026-11-27), once the builder has shown the package sends no frames out (constraint 1 wins). Their weights,
   trained ones included, stay under PML: never on a field unit or in a product until Nick has the licence and
   changes this constraint. They are marked "Roboflow licence" in the app. XL / 2XL stay out.
7. **Every stage has a browser UI.** The terminal is used only to start the app. Basic and
   functional, not flashy (Nick, chat 2026-11-24).
8. **The repo is public** (Nick, chat 2026-11-24). No real frames, video stills, people's
   names or tokens in git, PRs, issues or test fixtures. Tests use synthetic images.
9. **Hardware (Build 2; Nick, 2026-11-27).** The app and the team touch only the bench rig Nick named and, once he
   adds it, the Pi 5 for the screen and power (SPEC inventory; names and addresses in `config.local.toml`), never a field unit. One team test
   session owns the rig; builder and QE sessions never touch hardware and test against a fake board.
   Before any change the test session takes a full backup (the Pi's SD card image over SSH; each
   camera's file flash, model area and firmware version; checksums; restore steps) and checks it.
   After that the team may change anything on the rig, camera firmware included, logs each change, and restores the rig to
   the backup at the end or when Nick asks. Every bench run has a test card first. Nick is asked
   only for physical actions. Backups stay in the data folder. No unit names, addresses or serial
   numbers in git.

## Success criteria by sprint

See TRACKER.md — every sprint ends with a live demo Nick can run.

## Non-goals (this project)

- Camera firmware, the quality gate, on-camera metrics, the hourly Iridium packet, the field
  bake-off (MVP milestones 4–5). Training and quantizing are Build 2 (2026-11-26).
- Cloud training; automatic search over model settings; pre-labeling new frames with a trained model.
- Hand-editing mask outlines; colour correction of frames.
- Panoptic export; tracking individual animals; kelp growth rates in cm/day.
- Multi-user, login, and anything hosted: those live in the Nereus dashboard project. Build 4 (2026-12-13) only
  imports from and publishes to it. Track ids inside one video are in Build 4, for the replay layers.

## Open questions (flag, don't guess)

- Q2. Overlap rules for area-vs-area (kelp vs rock) and for several prompts of one class; and
  which segmenter class a kelp shoot's pixels get (kelp is the obvious candidate; not decided).
  **Lead call D22 (2026-11-25):** areas listed first in `classes.yaml` win (kelp over rock); prompts of one
  area class are unioned; kelp-shoot pixels count as kelp. Nick can reverse it.
- Q9. CVAT export format for fine outline fixes, and whether fixes are imported back.
  **Lead call D42 (2026-11-25):** the COCO file with polygon outlines is the CVAT route; no import back in
  Build 1. Nick can reverse it.
- Q10. Defaults still open: minimum mask area, inference resolution, memory guard, and the
  tuned blur and duplicate values (S2 starts from the guesses in DESIGN D12).
  **SAM part, Lead call D24 (2026-11-25):** confidence 0.4, full resolution in 1008 px tiles; minimum mask
  area measured in S3's preview; memory guard moves to S4. Nick can reverse it.
  **Memory guard, Lead call D36 (2026-11-25):** pause a job when free memory falls below a threshold that
  S4 bite 4 measures; the number is logged in D36. Nick can reverse it.
- Q11. "Largest object %" by mask or by box; the id for unknown; which frames count as
  "accepted" for export.
  **Lead call D41 (2026-11-25):** largest object % by mask; unknown = id 0; only accepted frames are exported.
  Nick can reverse it.
- Q12. Does SAM 3.1 run on the M1 Max? **Answered in S1 (2026-11-24): yes, SAM 3.1 and SAM 3
  both run on the Apple GPU with real weights (outcome at the end of this item).** Facts,
  from `facebookresearch/sam3` @ `31cb7e6` (read 2026-11-24): the readme lists Python 3.12+, PyTorch 2.7+ and a CUDA 12.6+ GPU and installs torch 2.10.0;
  the code never mentions MPS. Its image path needs run-time fixes to build off-CUDA (see
  DESIGN D8). With those, PyTorch 2.10.0 and CPU fallback on, a text, click and box prompt ran
  end to end on the Apple GPU with *untrained* weights, about 2.3 s per 1008 px image (smoke
  test, 2026-11-24). PyTorch 2.15.0 aborts on the Apple GPU on macOS 14.6 (D7). The 3.1 release
  notes (`RELEASE_SAM3p1.md`) document video use only; the image builder loads `sam3.pt` by
  default. S1 answer: `sam3.1_multiplex.pt` loads into the image model's detector (only an unused
  neck level is missing) but supplies none of the 309 click/box weights. Licence:
  the repo's `LICENSE` is the "SAM License", last updated 19 Nov 2025: royalty-free, allows
  commercial use and changes; copies passed on must carry the licence; no ITAR, military,
  weapons, nuclear or espionage use. The `LICENSE` in `facebook/sam3.1` on Hugging Face is
  word-for-word the same text, and so is the one in `facebook/sam3` (compared 2026-11-24).
  Results of the S1 runs: DESIGN, Bench / test results.
  S1 outcome (2026-11-24): SAM 3 and SAM 3.1 both run on the Apple GPU (torch 2.10.0, run-time
  fixes, CPU fallback on); Nick chose SAM 3 with the prompt "urchin" as the S1 defaults (D10).
  Open for S3: mid-range urchins in hazy water are mostly missed at any tile size.

Answered (Nick, chat 2026-11-24):
- Repo name stays `urchin_detector_pipeline`; the repo is public.
- Project data lives on the SSD; source code in git (DESIGN D1).
- Laptop is an Apple M1 Max, 32 GB. Agents may view real frames.
- Q1. Kelp shoot (object) and kelp (area) are starting classes again (D11, replaces D5).
- Q3. The live count is before the filters; kept + dropped add up to it.
- Q4. Frame names carry a short code from the video's path; the chapter rule is GoPro-only.
- Q5. No limit on the number of videos; splits go by site and dive date.
- Q7. On a prompt or setting change, re-run that class only; keep reviewed masks, marked as older.
- Q8. A "Keep laptop awake" toggle in the UI plus a plugged-in / lid-open reminder.
- Q9 (part). Missed objects are added by a click or a box in label review.
- Q14. Classes start small and grow toward the Reef Check California manual's species list
  (https://www.reefcheck.org/wp-content/uploads/2021/03/RCCA_Manual_10th_Edition_web.pdf);
  Nick wants to match that standard later (D6). No third
  urchin class now (Nick, chat 2026-11-24). Unverified background: a helper agent's web
  review on 2026-11-24 reported no named third type and that the manual describes red
  urchins as "purple to red to almost black"; nobody has re-read the manual for this yet,
  so re-read it before the class list is extended. Crowned urchin waits for
  footage that clearly shows it. One broad "sea star" class plus "sunflower sea star".
- Q6. "Suggest clips" and "Pre-screen with SAM" are left out of S2; decide after S3 (D12).
- Q10 (part). Blur and duplicate filters start from adjustable guesses (D12).
- Q13. No internet assets: every page is served from the laptop (D12).
- SAM is tested on the laptop before any tool code (D3). Job control is a standalone module (D4).

Answered (Nick, chat 2026-11-25):
- Q15. Urchin type: SAM finds one class, "urchin" (it cannot tell purple from red; S1, D10).
  In label review, `P` or `R` tags each urchin purple or red. A frame cannot be accepted while
  it has an untagged urchin. Exports still have separate purple urchin and red urchin classes (D18).
- Q16. Viewing images large is the same everywhere in the app: clicking a frame opens it large on the
  same page (never a new tab), with < > buttons and arrow keys to move through the page's frames, Esc to
  close, and zoom and pan (S2's frame viewer). Pages that show masks add a class legend along the bottom
  of the viewer, where clicking a class shows or hides its masks.
- Q17. Classes are edited in a form (rows, choices and buttons, like Roboflow or Edge Impulse), not by
  typing YAML in a text box, which invites entry errors. `classes.yaml` stays the file on disk.
- Q18. A third urchin type, "black urchin" for now (the name may change later; it is clearly different from
  red and purple). It shares the "urchin" SAM prompt with purple and red and is tagged in label review like
  them. This replaces "No third urchin class now" under Q14. Most urchins are purple: review should find
  and tag the outliers, not make Nick click every urchin (D39). Open for the later packet milestone: the
  hourly packet in `docs/source/mvp_spec.md` has 2 urchin types (count 4 bytes, cover per type).

Answered (Nick, spec lead's chat 2026-11-26; Build 2, `docs/source/build2_spec.md`):
- Q19. Instance segmentation: trained and compared on the laptop; on a camera only if it converts,
  fits and runs in about a day, like the AE3.
- Q20. Licences: permissive only for every model in the app; start with YOLOX (Apache-2.0).
- Q21. Test frames may go to his own bench units over any link; never to a cloud.
- Q22. Bench unit: his Pi Zero 2W rig (IMX708, N6, AE3). Owner and who runs bench tests: see Q30.
- Q23. Bench method: frames from file first; the screen-in-loop rig stays an option.
- Q25 (2026-11-27). Order: "what hardware can run each type of model" comes first, for all three kinds and
  all three cameras, before training; the accuracy comparison follows.
- Q26 (2026-11-27). RF-DETR Nano and the sizes below it are candidates; the sizes below Nano are under Roboflow's
  PML 1.0 and are for evaluation only (hard constraint 6). RF-DETR's segmentation models are Apache-2.0.
- Q27 (2026-11-27). The table also says whether each camera can hold and run several models at once or only
  one kind at a time.
- Q28 (2026-11-27). Nick has a Roboflow account and agreed to its terms: the PML sizes can be tested now.
- Q29 (2026-11-27). Power monitoring on the Pi 5 for the Pi Zero 2W, the N6 and the AE3 is an add-on metric Nick
  wires later; the software must not wait for it. No email to Roboflow.
- Q30 (2026-11-27). Nick wants to be left out of the build and test cycle: he sets the Pi Zero 2W rig up; one
  team test session owns it and runs the bench tests; first a full backup of the Pi and the cameras so the rig
  can be put back exactly; after that the team may change anything on it ("Anything, restore after"). A Pi 5
  comes later for the LCD screen and power.
- Q31 (2026-11-27). Build 2 trains on sea stars and urchins only. Lead call: that is purple, red and black
  urchin, sea star and sunflower sea star; the other classes stay labeled and wait. Nick can reverse it.
- Q32 (2026-11-27). Nick approved the plan; the spec lead merges the spec PR for him at the QE-passed head. Yes
  to ST's licence terms for ST Edge AI Core 4.1.0. No to DUO-trained weights as a starting point for a camera model.
- Q33 (2026-11-27, about 2:45 PM, spec lead's chat). The media on the Pi's card need no backup ("I have archived
  the media content I need"); they were then deleted on his typed go. His sentence ends "before the image backup
  is made": the raw card image is still expected. Stopping it at 2:47 PM was the first lead's call, not his. Lead
  call (Build 2 lead 2): the rig test session takes the raw card image now that the card is cleared, before the
  first rig change (constraint 9 as written). Done 2026-11-27, QE 9 PASS with declared gaps (`QE9_pi_image_check.md`
  in the team's notes; evidence in the rig backup folder, never in git). Lead call: the image zero-fills unused
  blocks instead of copying them bit for bit. QE checked its length, checksums, the first 8 MiB, the boot partition,
  the file-system id and 215 sampled files at their places on the card; no restore has been run. On that evidence it
  is taken to meet constraint 9 (on the S7 test build's list of Lead calls for Nick). The restore rehearsal stays on
  "Waiting for Nick" and does not block the first rig change.
- Q34 (2026-11-27). Keep trying instance segmenters: the project's own permissively licensed ones on the N6 are
  worth having. `yoloxproto` and RTMDet-Ins-tiny are camera candidates; S7 times them, S10 trains one for the N6
  if either runs there (build2 spec answer 16).
- Q35 (2026-11-28, Build 1 lead's chat, Nick's words read there by Build 2 lead 2). Answers to "Waiting for Nick":
  RF100 underwater-objects: "Keep out for now" (stays listed, cannot be switched on; D63). Roboflow: "No I'm free
  tier": PML 1.0 itself counts a free plan as a platform plan (its section 2), but whether the free plan's terms allow
  these models, and how usage is reported with the network refused (its section 4), is not verified, so D59's gate
  stays shut (DESIGN D95). opencv-python-headless LGPL parts: "Yes for now" (recorded in `THIRD_PARTY_LICENSES`).
  ST Edge AI Core 4.1 compiler: "should stick to stock firmware needs and why not roll back to 4.0 so we align with
  openMV": no arm-none-eabi-gcc; N6 files are made with ST Edge AI Core 4.0.0, as they already are. Rig restore
  rehearsal: "No keep going with new features" (not scheduled; the per-card ROMFS0 restores stay, D82c). Repo licence:
  "I want to be able to use this for commercial use eventually, or a derivative and this tool will likely become
  something I share with reefchrch. So Apache?", then, asked again: "Go With Apache is that aligns woth my use case"
  (Build 1 lead's chat, 2026-11-28): the repo is Apache-2.0 (`LICENSE`). Accepting a frame marks the urchin and sea star classes fully checked ("ho with suggestion"; Build 1's).
  Stock firmware (Nick, lead 2's chat): "Yes flash the stock firmware if it helps, I think starting from stock is a
  good place to begin a benchmark" (D82f).
- Q24. Outside data and starting weights: the urchin datasets from his earlier detector work, already
  on the laptop with their licences recorded. Only sources whose recorded verdict allows commercial use.

Answered (Nick, project thread, 2026-12-07; Build 3):
- Q36. Scope: basic MVPs first, then widen. Edge deploy before large models; large models are saved for later.
- Q37. The UI offers exactly two model types, the proven detector and the proven instance segmenter; both run on all
  three boards. Train can start both at once. Train and Deploy are separate, so a saved model can be deployed to new
  hardware later.
- Q38. Models reach the boards through the Pi 5 as a deploy station: plug in, detect, confirm, install, test, green
  check. No OTA for now.
- Q39. Device names are plain: "Raspberry Pi Zero 2W", "OpenMV N6", "OpenMV AE3". Speed is ms per tile from measured
  data, never a per-frame guess.
- Q40. Users must see how the quantized model differs from the laptop model: a table and the same frames side by side.
- Q41. Every screen is mocked up and approved before the build (approved 2026-12-07: "ok lets build it"). Pages follow
  `docs/STYLE_GUIDE.md`.

Answered (Nick, lead's chat 2026-11-28):
- Urchin vs anemone (D49), "Go with suggestion": keep the spec's rule, the higher score wins where masks
  overlap; an urchin lost to an anemone mask is fixed in review (D49a).
- "Fully checked", "ho with suggestion": accepting a frame on the Review page marks the urchin types and sea
  star fully checked unless the reviewer unticked one (D64a).

Open for Build 2 (flag, don't guess; `docs/source/build2_spec.md` §Open questions): the Pi's runtime
and whether the bench Pi is 64-bit; a segmenter architecture that places fully on the N6's NPU; the
licence of each set of published starting weights; what else runs on the bench rig; which
meter Nick adds to the Pi 5 for power (optional; never blocks a bench run); what the
`rfdetr[plus]` package sends out (S6 builder, before any frame goes through it).

Waiting for Nick (Build 2): the 2026-11-27 list was answered on 2026-11-28 (Q35), the repo licence included: "Go With Apache is that aligns woth my use case" (Build 1 lead's chat, 2026-11-28); `LICENSE` is Apache-2.0.

Team notes (Nick, lead's chat 2026-11-27): builders and the lead's replacement run on Opus 5.5; Fable is
kept for planning and spec work, and for QE and the rig test session, which check the builders' work (his
last word on it that day); the lead flags it to him when the weekly Fable allowance reaches 70 %. He asked for the bench Pi's `sudo` to be
password-free ("it's just a local dev unit so I am ok with this"); the command needs his password, so it is his
to run, and the rig log records when it is in place.
