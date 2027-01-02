# TRACKER.md — Sprint Ladder & Rules

*The agent entry point. Newest state lives here.*
*Last updated: 2026-12-13 · Owner/gate: **Nick***

---

## Rules for Agents (READ FIRST, EVERY SESSION)

1. **Read this whole document cover-to-cover first, every session.** Then skim
   `docs/SPEC.md` and `docs/DESIGN.md`. Read the top ~3 entries of
   `docs/DEV_LOG.md`.
2. **Take small code bites.** One TODO at a time, target ~300 LoC. If SPEC.md
   is too thin to inform the bite, the planning lead makes a Lead call
   (CLAUDE.md, "How this team works"); Nick is asked only about the items listed there.
3. **Four nibbles per bite (no Nick gate in any of them):**
   1. **Plan** — at the top of the draft PR; QE checks it against SPEC / TRACKER / DESIGN.
   2. **Code + unit tests.**
   3. **Self-test** — the builder runs the bite in the browser and writes in the PR what it saw.
   4. **PR to QC** — it merges as soon as QC passes its exact head (CLAUDE.md, "How this team works" 3;
      Nick, 2026-12-13). Nick does not read or merge PRs.
4. **Feature branch for all new work** — `sprint/<n>-<name>`, PR to `main`. Never
   commit to main.
5. **Every sprint ends with one test build Nick runs** — the sprint's Demo
   section, handed over by the lead with a click-through checklist and the
   sprint's Lead calls. His feedback becomes TRACKER items.
6. **End of every session:** DEV_LOG.md entry (newest on top); DESIGN.md updated
   on any architecture/decision change.
7. **Facts carry sources; unknowns get flagged, not guessed.**
8. **Data and secrets: SPEC §Hard constraints is absolute.** Stop and report before
   anything would send an image off the laptop, write to a source video, put data,
   weights or a token in git, or add a model or library whose license is not verified.

### Project layout

```
docs/     SPEC.md TRACKER.md DESIGN.md DEV_LOG.md PROMPTS.md  source/mvp_spec.md
app/      the labeling tool: web UI, worker, one module per stage (from S1)
tests/    unit tests + small synthetic fixtures (no real frames in git) (from S1)
config.example.toml   copy to config.local.toml (gitignored) and set your paths
```

---

## Sprint ladder

State key: `[ ]` pending · `[~]` in progress · `[x]` done · `[!]` blocked

### S0 — Scaffold  `[x]`  (demo passed: Nick 2026-11-24; PR 1 squash-merged to main as `8c322ac`)
**Goal:** template filled for this project; full spec in git; data and secrets kept out of git. No app code.
- [x] fill CLAUDE.md, SPEC.md, TRACKER.md, DESIGN.md, DEV_LOG.md, skills, README.md
- [x] commit Nick's spec as `docs/source/mvp_spec.md`
- [x] `.gitignore` for videos, frames, datasets, weights; `config.example.toml` pattern
- [x] spec edits from Nick's review (2026-11-24) and QE fixes
**Demo (Nick):** run these three from the repo root:
1. `grep -rn "{{[A-Z]*}}" CLAUDE.md README.md docs .claude` → prints nothing.
2. `cp config.example.toml config.local.toml && git status --short` → `config.local.toml` is not listed.
3. `git check-ignore -v test.mp4 frames/x.jpg model.pt` → prints one `.gitignore` rule per file.
**Needs:** nothing.

### S1 — SAM test on the laptop  `[x]`  (demo passed: Nick 2026-11-24; PR 2 squash-merged to main as `a362495`)
**Goal:** know whether SAM 3.1 runs on Nick's M1 Max, how fast, and under what licence,
before any tool code is written. This is a test, not the tool: keep it small and throwaway-friendly.
- [x] re-read the primary docs and record what they say in SPEC (Q12): `facebookresearch/sam3`
      readme and its SAM 3.1 release notes; the `LICENSE` file in `facebook/sam3.1`
- [x] install the official SAM 3 code in a local `.venv` with `uv` (never Homebrew; SPEC facts)
- [x] download the weights with `uvx hf download` into the Hugging Face cache (not the repo, not git)
- [x] pull 3 frames from one ReefCheck video with ffmpeg into `<data_dir>/sam_test/`
- [x] run text prompts ("sea urchin", "purple sea urchin", "red sea urchin", "sea star",
      "sunflower sea star", "sea anemone", "fish") on each
      frame: first on the Apple GPU (MPS), then CPU if MPS fails; at full size with tiles and at
      one reduced size
- [x] on one frame, also test a point prompt (one click on an urchin) and a box prompt, as
      the "add a missed object" step in label review needs them
- [x] record per run: device, seconds per frame (first frame not counted), peak memory,
      masks found; and any error text in full
- [x] write one local report page, `<data_dir>/sam_test/report.html`: each frame with its masks
      drawn, and a table of the numbers. No internet assets.
- [x] if SAM 3.1 will not run: try `facebook/sam3` the same way, then stop and report the options
      (SAM 3, CPU only, another machine). Time box: one working day.
**Outcome (2026-11-24):** both run on the Apple GPU; defaults are SAM 3 + "urchin" (DESIGN D10, Bench results).
**Demo (Nick):** after `uvx hf download facebook/sam3 sam3.pt config.json LICENSE` (once),
`uv run sam-test --video "<one ReefCheck video>"` runs the test and opens
`report.html` in the browser: 3 frames with coloured masks on the urchins, and a table showing
device, seconds per frame and memory. A failed run still produces the page, with the error shown.
**Needs:** S0; Nick logged in to Hugging Face (done 2026-11-24); the SSD plugged in.

### S2 — Frames (ingest, clips, extract, review; no SAM)  `[x]`  (demo passed: Nick 2026-11-25 12:09 PM, builder chat: "the demo passes"; last code PR 15 merged as `4fad379`, docs PR 17 as `106f867`)
**Goal:** spec stages 1–4 work in the browser on Nick's ReefCheck videos. Design: DESIGN §Planned for S2.
One draft PR per bite; each bite ends with something Nick can click.
Every item of `docs/source/mvp_spec.md` §Stage details 1–4 belongs to the matching bite, including:
ingest takes picked files or a folder (with subfolders), not only `video_roots`; default sampling
every 2 s and cap 300; JPEG quality ≥ 95; counts add up to the live count, or to the cap if the cap
applied; grid from 8 per row down to 1 (default 6); thumbnails never cropped, click for full size;
the review stage can be skipped. A test proves source videos are unchanged after every stage
(SPEC constraint 4).

**Bite 1 — Skeleton + ingest** (split in two PRs, Nick 2026-11-24: 1a skeleton, 1b ingest; 1a: PR 3 merged as `b00be85`, 1b: PR 4 merged as `4d11e30`, Nick ran both tests)
- [x] plan nibble: re-read the prior art (SPEC §Background) and say what is reused (Nick approved 2026-11-24)
- [x] 1a: `uv run app` starts the app on `127.0.0.1` and opens the dashboard; a missing or wrong
      `config.local.toml` path shows a clear message, not a stack trace
- [x] 1a: create / open a project under `<data_dir>/projects/<name>/` (`project.json`, `state.sqlite`)
- [x] 1b: ingest: list videos under `video_roots` with duration, resolution, fps, codec, size (ffprobe);
      skip sidecar (`.LRV`, `.THM`) and `._` files; group GoPro chapters; warn if a video cannot be read.
      Pick files or a folder (the app's own folder browser, starting at `video_roots`, plus a
      pasted path). Same name + same size = one video, shown as "also in: <folder>" (Nick 2026-11-24)
- [x] 1a: dashboard shows every stage and its status (1b fills in Ingest)

**Bite 2 — Clip picker** (split in two PRs, Nick 2026-11-24: 2a player, 2b marks; copies 960 px wide; 2a: PR 5 merged as `9b296cd`, 2b: PR 6 merged as `c730e20`, Nick ran both tests)
- [x] 2a: low-res H.264 playback copy per video, made with ffmpeg into the project folder (GoPro `.LRV` used if present),
      in the background with a progress bar (the small job interface bite 3 reuses)
- [x] 2a: player with timeline and thumbnail strip (one frame every ~5 s, made from the copy)
- [x] 2b: in / out marks with `I` / `O`, optional note; adjust and delete; saved to `clips.json`
- [x] 2b: marked time per video and the number of frames extraction will produce

**Bite 3 — Extract frames** (split in two PRs, Nick 2026-11-24: 3a extraction, 3b filters; DESIGN D17; 3a: PR 7 merged as `f9f14b2`, Nick ran the test; 3b: PR 9 merged as `1284232` after QE PASS on `5a72243`, DESIGN D19; Nick's check is in the S2 test build)
- [x] plan nibble: done 2026-11-24 (measurements in DEV_LOG); Nick approved
- [x] 3a: sampling plan (every N seconds inside clips, whole video if none), cap spread evenly, live count
- [x] 3a: frames pulled from the full-resolution original; named `<video-stem>_<path-code>_<timestamp-ms>.jpg`,
      JPEG quality 95 (Pillow); source video and timestamp recorded per frame; upright for videos
      with rotation metadata; frames from earlier settings moved to `dropped/unplanned/` (QE PR 7)
- [x] 3a: runs in the background with a progress bar (`app/jobs.py`); counts shown
- [x] 3b: blur filter per video (drop the blurriest X % of each video, start 10 %) with a slider and example
      kept / dropped frames; near-duplicate filter (dHash distance to the previous kept frame) with a slider
- [x] 3b: dropped frames moved to `dropped/blurry/` and `dropped/duplicate/` (never erased; Apply moves them back
      and forth); kept + dropped-blurry + dropped-duplicate add up to the live count (or the cap)
      (QE PR 7 watch: `extract.run` must not re-decode a planned frame whose file sits in `dropped/blurry/`
      or `dropped/duplicate/`, nor set it back to kept)

**Bite 4 — Review frames** (PR 14 merged as `ee8f8e3` after QE PASS on `b4c956f`; DESIGN D20)
- [x] grid with size slider, full-screen view (`F`), arrow keys
- [x] `D` delete (moves the file to `rejected/`), `K` keep, `Z` undo
- [x] "Show dropped" toggle: blurry, duplicate and rejected frames with their status; `K` makes them `kept_hand`, which the filters leave alone (D20)

**Bite 5 — Stills + resume** (PR 16 merged as `537f9ff` after QE PASS on `82116e7`; DESIGN D21)
- [x] ingest also accepts folders of still images; they skip clips and extraction
- [x] each stage resumes where it left off and can be re-run without redoing earlier stages

**Demo (Nick):** `uv run app`, browser opens `http://127.0.0.1:8000`. Pick 2 ReefCheck videos, mark
a clip with `I`/`O`, extract: the kept and dropped counts add up to the preview count. Delete one
frame with `D`, undo with `Z`, delete it again. Quit and restart: the dashboard shows the four
stages where you left them, and the deleted frame is in the project's `rejected/` folder. Then add
a folder of still images: they appear in frame review.
**Needs:** S1 (done).

### S3 — SAM on single frames  `[x]`  (demo passed: Nick 2026-11-25, lead chat: "S3 passes"; last code PR 28 merged as `49e1db8`)
**Goal:** spec stage 5 without job control: class settings file, prompt preview, tiling, overlap rules.
Design: DESIGN §Planned for S3; Lead calls D22–D27 (they answer SPEC Q2 and the SAM part of Q10).
One draft PR per bite, about 300 lines each.

**Bite 1 — Classes** (PR 20 merged as `373521d`)
- [x] `app/sam/default_classes.yaml` with the starting classes, fixed ids and settings (DESIGN §Planned for S3);
      copied into a project as `classes.yaml` on first use
- [x] urchins: one SAM prompt, "urchin", shared by purple and red urchin through `sam_group: urchin`; its masks
      have no class id until tagged; changing it re-runs both classes (D18)
- [x] checks before any save or run (ids append-only, D6; groups; `seg_as`); errors name the line
- [x] Labeling page: classes table with colours, edit `classes.yaml` in the browser, Reload (D25);
      dashboard row "SAM labeling"; PyYAML a direct dependency with its licence read
- [x] one EXIF-orientation helper for every pixel read (D27); fix the review-grid thumbnails, which show a
      rotated still sideways today (QE PR 19)

**Bite 2 — SAM runner and results files** (PR 21 merged as `c24dba4`)
- [x] SAM in its own worker process (D9), reusing `app/sam_test/device_patch.py`; one model load per job
- [x] tiling above 2000 px, merge to frame coordinates, tile-edge duplicates removed (D23); minimum mask area
- [x] one `sam_raw/<frame>.json` per frame, written after each frame, also with zero masks; records prompts,
      settings and a settings key per run unit
- [x] tests with a fake predictor (no torch, weights or real frames); one real-SAM run in the self-test

**Bite 3 — Prompt preview** (PR 22 merged as `8f3ea1a`; defaults D28, D29)
- [x] "Preview" on 3 sample frames (D26) shows masks coloured per class, a toggle per class, counts,
      seconds per frame and peak memory
- [x] kelp: try prompts for kelp shoot (object) and kelp (area) on frames from a restoration-site video;
      put the best in the default file (D11)
- [x] measure for D24: mask areas of real vs false masks → proposed minimum mask area; re-check D10 on at least
      6 frames from at least 2 videos (urchins kept, seconds per frame, tiles vs whole frame); numbers into
      DESIGN §Bench results

**Bite 4 — Run, re-run only what changed, overlap rules** (PR 24; QE fixes: ids up to 254, D31)
- [x] "Run" labels every kept frame through `app/jobs.py`, with an estimate from the preview (D26); Stop, and
      Run again carries on
- [x] re-run only what changed: per run unit and frame, by settings key; before Run the page lists the classes
      that will run and those unchanged; reviewed masks kept and marked "from older settings"
- [x] `app/sam/overlap.py` with the rules of D22, unit-tested; a "final class map" toggle in the preview
- [x] watch (QE PR 16, PR 19): stills with EXIF orientation: SAM, masks and pages use the same upright image (D27);
      S5's export images must be upright too (still open for S5)

**Bite 5 — Large-image viewer on the Labeling page** (Nick, 2026-11-25, SPEC Q16; PR 27)
- [x] clicking a preview frame opens it large on the same page (no new tab), with < > buttons and arrow keys
      through the preview frames, Esc to close, zoom and pan: S2's `static/viewer.js`, reused, not copied
- [x] a class legend along the bottom of the viewer, with each class's colour and mask count. Clicking a class
      turns its masks on or off; a second control shows only that class, so "urchin" masks stand out from
      everything else. The legend applies to the large view and the preview tiles alike
- [x] the legend says why some masks have a box: objects (counted things) are boxed, areas (kelp, rock) are not

**Bite 6 — Class editor form** (Nick, 2026-11-25: the YAML text box invites typing errors; replaces D25's text box; PR 28)
- [x] a form instead of the text box: one row per class with name, kind (object / area as a choice), prompts as
      chips (add / remove), group and "pixels count as" as drop-downs of valid values, colour swatch; an
      "Add class" button that gives the next free id; settings as labelled number fields
- [x] ids are shown and never typed. A class with results keeps its name (D6), and the form says why
      renaming is locked; removing it keeps its saved results (DESIGN §Planned for S3). Every change is
      checked before Save with the same checks as `classes.py`, and nothing invalid is saved
- [x] the page's Save still writes `classes.yaml` (so a text editor plus Reload keeps working); test: no form
      input can produce a file that fails the checks

**Demo (Nick):** same start command, a project of about 5 kept frames. On the Labeling page press "Preview":
3 frames show coloured masks per class, with counts and seconds per frame; "final class map" shows one colour
per pixel, kelp on top of rock. Press "Run". Then add a class on the page and press "Run" again: the page says
only the new class will run, and afterwards the other classes' results are unchanged.
Click a preview frame: it opens large on the page; < > move to the next frame; click "urchin" in the legend
to show only urchin masks. Add a class with the form (no typing of YAML) and Save.
**Needs:** S2 (done); SPEC Q2 and the SAM part of Q10 answered by Lead calls D22–D24 (Nick can reverse them).

### S4 — Job control  `[x]`  (demo passed: Nick 2026-11-25 10:13 PM, lead chat: "I've tested everything in the check list and it passes"; feedback bites 6, 6b, 6c merged as PRs 41, 42, 45; last `57ebe81`)
**Goal:** long jobs run in a background worker with estimate, pause/resume, limits and a schedule.
Built as its own module with no labeling-specific code (DESIGN D4). Design: DESIGN §Planned for S4;
Lead calls D32–D38 (they answer the memory-guard part of SPEC Q10). One draft PR per bite, about 300 lines each.

**Bite 1a — Job module core** (D32, D33; PR 32)
- [x] `app/jobctl/`: one queue for the whole app, one job at a time; job records in `<data_dir>/jobs/jobs.sqlite`
      (kind, params, state, progress, times, stop reason); a job is a worker process speaking `@@ {json}` lines and
      reading `pause` on stdin; worker helpers (`app/jobctl/worker.py`); nothing in it imports `app.stages` or
      `app.sam` (a test checks)
- [x] Pause / Resume / Cancel and "interrupted" after an app quit, tested end to end with a fake job kind (a tiny
      worker that writes one file per item): resume never repeats or skips an item

**Bite 1b — SAM on the job module; Jobs page** (D33, D34; PR 33)
- [x] SAM Preview and Run go through it; the SAM worker's `frame` event becomes `item` and it answers `pause`;
      Pause finishes the frame in progress and ends the worker (model unloaded); Resume starts a new worker on the
      frames still missing; Cancel keeps finished frames. S3's Stop becomes Pause
- [x] progress per frame from the artifacts (`sam_raw/`): resume never repeats or skips a frame (test with the fake predictor)
- [x] app quit or crash mid-job: on the next start the job shows as "interrupted", and the dashboard offers Resume
- [x] a Jobs page (`/jobs`): every job with state, progress, Pause / Resume / Cancel; linked from the dashboard

**Bite 2 — Extraction and playback copies on the job module; `app/jobs.py` retired** (D32; PR 34)
- [x] frame extraction runs as a job-module worker process with Pause / Resume / Cancel (skips frames on disk, as today)
- [x] playback copies and thumbnail strips queue on the same module (no pause needed); `app/jobs.py` is removed
- [x] the Extract and Labeling pages show the job's state from the module; one job at a time across all stages

**Bite 3 — Estimate and remaining time** (D35; PR 35)
- [x] "Estimate" on the Labeling page: 1 warm-up frame (not counted) + 5 frames from those Run would label, at the
      current settings and limits; shows seconds per frame, frames, total time and finish clock time (now); the 6
      frames' results are kept, so Run does not redo them
- [x] during any job: remaining time from the rolling average of the last 20 items

**Bite 4 — Resource limits** (D36; PR 36)
- [x] settings panel on the Jobs page: device (auto / Apple GPU / NVIDIA GPU / CPU), CPU threads (default half the
      cores), low priority (`nice`, on by default), pause between frames (default 0 s), memory guard, batch size 1
      (shown, fixed); each job records the limits it ran with
- [x] memory guard: the app checks free memory every 2 s while a job runs and pauses it, saying why, below the
      threshold; the builder measures the guard's own free-memory figure (D36) during a tiled 4K and a whole-frame 5.3K run and proposes the
      default in the PR (D36)
- [x] a CPU fallback on the Apple GPU shows as a warning on the job

**Bite 5a — Schedule** (D37; PR 37)
- [x] "Start at" and optional "Stop by" on extraction and SAM Run; a queued job shows its start time, Start now
      and Cancel; the schedule survives an app restart; "Stop by" pauses the job and says so; the Estimate's finish
      clock time counts from the scheduled start (moved here from bite 3, QE PR 35)

**Bite 5b — Keep awake, log and morning summary** (D38; PR 39)
- [x] "Keep laptop awake" toggle (macOS `caffeinate`) offered when a long or scheduled job starts, released when no
      such job is left; reminder: plugged in, lid open; a warning when the laptop runs on battery
- [x] one log file per job; a summary per job (items done, counts per class including urchins, errors, time taken,
      why it stopped); the dashboard shows the last finished job's summary ("morning summary")

**Bite 6 — Nick's test-build feedback** (D34a, D36b; PR 41)
- [x] Run panel in this order: how long it takes (total, s / frame and its source), when it finishes, then a
      class | frames-to-run table; the Estimate, Preview and job status lines follow the same order; hints shortened
- [x] Cancel stops at once, also while a job is pausing (the frame in progress is dropped, finished ones kept); a
      pausing job says what it waits for ("finishing frame 2 of 40, about 1 min")
- [x] a harmless CPU fallback (`aten::_assert_async`) goes to the job log only; any other stays a warning, worded
      "one step runs on the CPU (slower); SAM itself runs on the Apple GPU"

**Bite 6b — Nick's test-build feedback, items 4–8** (D36c; PR 42)
- [x] Resume easy to find: buttons next to the state on the Jobs page; a paused, pausing or interrupted job shows a
      banner with Resume at the top of the Jobs, dashboard, project, Labeling and Extract pages
- [x] while a job runs: a progress bar, a moving "running" sign and "about N min left, done by H:MM PM"
- [x] pages stay in sync in place: job boxes poll an HTML fragment every 2 s and swap only what changed; the Jobs
      page's 3 s reload is gone; the page's own buttons follow the job
- [x] a memory-guard pause says why on the job, everywhere; it resumes by itself once twice the limit has stayed free
      for 60 s (D36c); the summary counts guard pauses and auto-resumes
- [x] the project page's Extract and SAM labeling rows show their job (state, mini bar, time left), live

**Demo (Nick):** press "Estimate" → seconds per frame and a finish time. Start a run and keep
using the laptop (browser, a video): it stays usable with the thread cap on. Pause, quit the app,
start it again, resume: the frame counter continues with no frame repeated or skipped. Schedule a
start 2 minutes ahead with "Keep laptop awake" on, wait, read the summary page.
**Needs:** S3 (done).

### SO — OWL boxes → SAM flow  `[~]`  (spec: docs/OWL_FLOW_SPEC.md, approved by Nick 2026-12-01)
- [x] Classes page + saved class sets: page, save / load, built-in "Reef Check simplified" (PR 228)
- [~] built-in "Reef Check v10" set, read from the RCCA manual 10th ed. (not typed from memory): 79 classes, Tables 3-5 (combined PR)
- [x] OWL screen stores OWL boxes (box head, GPU by the job device) (PR 229). Cost: the first screen after it redoes every screened video (index key gains box_min), about 0.2 × footage
- [~] OWL screen page: video list (include / exclude, sort by site / date / diver from file names), estimate, Run (combined PR)
- [~] Make frames: OWL stills with boxes become kept frames through the Extract job (combined PR)
- [~] Review boxes (optional): list + viewer like Review labels; edits beside stills.jsonl, an edit after SAM makes that class stale (D125c) (combined PR)
- [~] SAM from OWL boxes + text prompts on frames made from OWL stills; masks marked both / text / box (combined PR)
- [~] "to check" (text- or box-only masks): marks, Tab first, "to check first" order on Review labels (combined PR)
- [~] SAM page ticks (OWL boxes / text prompts); both on by default (D125b) (combined PR)
- [x] job bar on every page (UI_BRIEF §1) (PR 237)
- [~] SAM masks cut at tile seams: a click completes what the re-look's text misses; old seam-cut classes are Run work again (D23d; Nick 2026-12-03)
- [ ] Frames + SAM: count (or mark "to check") unreviewed seam-cut masks in classes Run keeps because they hold a reviewed mask (QE 14 nit on 269); the test-build note says the first Run after D23d lists extra frames
- [x] review module (D125r, Nick 2026-12-03): one grid for Review boxes and Review masks (PR 265), one detail panel (Tab / Shift+Tab, close-up zoom only, SAM score slider, dark grey backdrop; PR 266), Accept's delete count (QE nit, PR 267)
- [x] step pages (Nick 2026-12-03, point 5; PR 268): Videos + OWL and Frames + SAM keep their filters (Sort, Prompts) on a sub-line under the main button, as the review pages

### S5 — Review labels and export  `[ ]`
**Goal:** spec stage 6 and all outputs; the spec's acceptance criteria pass on Nick's videos.
Design: DESIGN §Planned for S5; Lead calls D40–D46 (they answer SPEC Q9 and Q11). One draft PR per bite, about
300 lines each. Bites 1–2 are backend only (new files), so they can run while S4's last bites touch the pages.

**Review page fixes from Nick's reefcheck_r1 review (builder 12, D119; Nick 2026-11-30, mock approved)**
- [~] left side bar that never covers the frame, folds to a strip; sections with short labels; legend inside it
- [~] close-up emptied on a frame change, then the frame's first object or "No objects on this frame"
- [~] close-up zoom `[` `]`; Space hides all masks; Enter again ticks every class, once more opens the next to do
- [~] Tab / Shift+Tab move through every object on the frame (n of N)
- [~] frame list: filter by class (every ticked class), most / fewest objects first (D120)

**Carried from S4's test (S4 builder, its bite 6c)** (Nick, lead chat 2026-11-25, 9:55–10:14 PM; PR 45)
- [x] "Labelled so far" on the Labeling page: each frame appears as soon as SAM finishes it, newest first, drawn
      like the preview tiles (overlay, class legend, large viewer with < >), Pause / Cancel next to it; it stays
      after Run ends and lists every labelled frame with its counts per class
- [x] the project page's SAM labeling row shows the labelled frames from disk after a run ("21 of 21 frames
      labelled"), not "not started"

**Bite 1 — Review state** (D40; PR 44; the urchin type is the class id)
- [x] every mask in `sam_raw/` gets a stable `mask_id`; a re-run keeps the ids of masks it keeps
- [x] `state.sqlite` tables for mask review (class, deleted, urchin type, reviewed) and frame review (accepted,
      split check yes / no, classes fully checked); helpers to read a frame's final masks = `sam_raw` + review,
      after the overlap rules (D22, D31); unit tests with synthetic masks
- [x] accept is refused while the frame has an untagged urchin (D18); undo for every review action

**Bite 2a — Export writers** (D41, D44; PR 46)
- [x] `app/export/`: `export/images/` (upright, D27), `detector_coco.json` (object classes, box + outline + class;
      frames with split check "no" left out), `seg_masks/` one PNG per frame + `classes.json` (ids, names,
      colours); rebuilt from scratch each time from `sam_raw` + review state; synthetic tests

**Bite 2b — Splits, metrics and checks** (D41, D43; PR 46)
- [x] `splits/` by site and dive date (D43); `frame_metrics.csv` (source video, timestamp, count and % cover per
      class, largest object %)
- [x] checks as data: COCO loads with pycocotools; every mask PNG matches its image size and uses only ids in
      `classes.json`; metrics match the masks; synthetic tests

**Bite 3a — Label review page** (PR 50)
- [x] a Review page per project: frame list with accepted / to do, the one large viewer and class legend (SPEC
      Q16), objects only / areas only / final class map toggle, zoom slider and full screen
- [x] click a mask to select it; searchable class picker to change its class; `X` deletes; `Enter` accepts; `Z` undo

**Bite 3b — Split check, fully checked, totals** (PR 51)
- [x] split check (touching urchins separated: yes / no) and "fully checked" per class on the frame
- [x] running totals per class (objects and frames, target 150–200 objects per class)

**Bite 4a — Urchin types, backend** (D18, D39; PR 47; split from bite 4 by the builder: the keys need bite 3's page)
- [x] black urchin (SPEC Q18): a new class with the next free id in the default `classes.yaml`, in the
      `urchin` group; existing projects can add it from the class form. The id never changes; a later rename
      keeps the id and must be possible even after results exist (Lead call D39, lifting S3's name lock for renames)
- [x] tagging helpers (`app/review/tagging.py`): types and keys, next untagged, zoom rectangle, tag, tag all remaining

**Bite 4b — Urchin types and fast tagging on the Review page** (D18, D39; PR 54)
- [x] `P` / `R` / `B` tags the selected urchin purple, red or black; running totals count each type
- [x] fast tagging (Nick, 2026-11-25: most urchins are purple, find the outliers): `Tab` jumps to the next
      untagged urchin and zooms the viewer onto it with some scene around it; a close-up panel shows the
      selected urchin enlarged; "Tag all remaining as purple" tags every untagged urchin on the frame at once

**Bite 5a — Add a missed object, backend** (D46; PR 52; split by the builder: the clicks need bite 3's page)
- [x] SAM 3's click / box prompt on a crop around the spot (`app/sam/add.py`, `app/sam/add_worker.py`), job kind
      `sam_add` on the job module; saved under the unit `added`, marked added by hand and reviewed

**Bite 5b — Add a missed object on the Review page** (D46; PR 55)
- [x] click on it or drag a box; SAM returns a mask for that spot (S1: SAM 3's click and box prompts work);
      pick its class; saved like any mask, marked added by hand; runs through the job module

**Bite 6a — Export page** (D43; PR 56; split by the builder)
- [x] an Export page: Export button (a job), the checks from bite 2 shown PASS / FAIL with what failed, counts per
      split and per class, a warning when the splits cannot be fair (D43)

**Bite 6b — Licences, README, acceptance** (D42; PR 57)
- [x] `THIRD_PARTY_LICENSES` with the SAM License text; README: setup, SAM access steps, 10-minute walkthrough (PR 57)
- [~] run every acceptance box of `docs/source/mvp_spec.md` on Nick's videos and tick it with its evidence (PR 57:
      9 of 10 ticked with their evidence; the `frame_metrics.csv` spot check on 5 frames is Nick's, in the S5 demo)

**Fix — Missing urchin type in older projects** (D50; found in Nick's S5 test)
- [x] a project made before D39 has no black urchin, so no B key: the Review page offers "Add black urchin" (appended,
      new id); nothing else changes

**Fix — Accept ticks "fully checked"** (D64a; Nick, 2026-11-28)
- [x] `Enter` (accept) also marks the urchin types and sea star fully checked, unless the reviewer unticked one

**Bite 7 — SAM quality: tile seams on areas, anemone prompts** (D45, D48, D49; PR 49; needs the GPU: run SAM only when no
other SAM run is going)
- [x] area masks (rock, kelp) end in straight lines where tiles meet (Nick, 2026-11-25, S4 test frames): compare
      areas on the whole frame (one extra image encoding per frame) with tiles on the same frames; pick by the
      overlays, seconds per frame and peak memory; numbers into DESIGN §Bench results
- [x] anemone (Nick, 2026-11-25: SAM calls urchins "anemone"): on frames where an urchin shows as an anemone,
      see whether SAM also finds it as an urchin; try other anemone prompts (e.g. "anemone", "sea anemone
      tentacles"); whether a confidence per class is needed (today 0.4 for all). Prompt and confidence choices
      are Lead calls; a rule that urchin beats anemone whatever the scores would contradict the spec's "keep
      the higher score" (D22 rule 1, D31): if the bench argues for it, it goes to Nick as a question
- [x] best settings into `app/sam/default_classes.yaml`

**Demo (Nick):** review 5 frames, tag the outlier urchins with `R` / `B` and the rest with "Tag all remaining as
purple", add one missed urchin by clicking it, press "Export". The Export page shows the COCO load check PASS,
mask sizes matching their images, and `frame_metrics.csv` values matching those 5 frames. All acceptance boxes in
`docs/source/mvp_spec.md` are ticked. Also re-check S4's feedback bites (Run panel, Cancel, progress, Resume,
pages in sync, memory-guard message, project page, "Labelled so far").
**Needs:** S4 (demo passed); SPEC Q9 and Q11 answered by Lead calls D41, D42 (Nick can reverse them).

### SC — Suggest clips: automatic Pick clips  `[ ]`
**Goal:** Pick clips gains an automatic mode: the app screens whole videos for the project's classes (or classes typed
on the page) and suggests clips; manual Pick clips stays exactly as it is, and an optional review follows either way.
Approved by Nick (Build 1 lead's chat, 2026-11-28, about 4:35 PM, typed mid-turn, verbatim: "once you answer me there, you are
approved to build this").
Design: D100–D103; the proof of concept and its numbers are in `~/NereusData/urchin_detector_pipeline/research/screen/`
(`PROPOSAL.md`, `screen_bench.py`, `screen_run.py`; outside git, as they read Nick's frames). Build 1 sprint; it may run
beside S5's close-out and Build 2. One draft PR per bite, about 300 lines each.

**Bite 1 — Screen job and index** (D100, D101; PR 163; merges on the stand-in model, D105)
- [x] OWLv2 (`google/owlv2-base-patch16-ensemble`, Apache-2.0) runs in the app or in a tool environment under
      `tools_dir` (D51), whichever works with the app's torch pin (D7); the builder records which and why, and re-times
      0.63 s per still there (the PoC ran on torch 2.14 / transformers 5.19, not the app's environment)
      *In the app (D104). Re-timed (D105), 2026-11-29 4:30 AM, real OWLv2 on 4 Reef Check videos: 0.46 s per still in
      the model, 0.51 s with decode; 0.205× footage time (0.22× with the model load). PR 164's comment
      issuecomment-7255899098.*
- [x] weights load from the local Hugging Face cache, offline (no download at screen time, no network); a missing
      cache fails loudly with the one-line fetch the lead runs (constraint 7)
- [x] `THIRD_PARTY_LICENSES`: OWLv2 weights (Apache-2.0, model card) and transformers if the app now depends on it
- [x] job kind `screen` on the job module (pause, resume, cancel, schedule): per video, keyframes only, shrunk to
      960 px wide (`ffmpeg -skip_frame nokey`, D100); one still kept per window of `screen_every_s` (default 2.5 s,
      a setting), the sharpest by Extract's blur score, near-duplicates dropped as in Extract; one whole-frame OWLv2
      pass per still
- [x] saved under `<project>/screen/`: per still its video, time, score per class, and the top-32 patch features
      and pooled embedding (D101); a re-run skips stills already done; synthetic tests (a made-up video, a stubbed model)

**Bite 2 — Suggested clips on the timeline** (D102; PR 164)
- [x] per class: stills at or above the class's threshold (default 0.24 for every class, D102) are hits; hits closer than 6 s are joined; each clip is
      padded by 2 s, at least 4 s long, inside the video
- [x] the Pick clips page shows a "Suggest clips" panel: classes (default: the project's object classes and their
      prompts; add, remove, reword), Suggest button (the job), a threshold slider per class showing "N clips, M min"
      live; suggestions drawn on the existing timeline in their own color
- [x] from QE PR 163 (not blocking there): a duplicate window takes the scores of the screened still before it, so a
      long still scene stays one stretch of hits; a one-line hint that new classes on screened videos come with
      Re-screen (bite 4); the screen's job wall time (with model load) shown beside the per-video sum (acceptance (b))

**Bite 3 — Review and accept** (D102, D16)
- [ ] `A` accepts and `X` rejects the selected suggestion; `I` / `O` trim it first; "Accept all" for a class
- [ ] an accepted suggestion becomes a normal clip in `clips.json` with the note `auto: <class> <score>`; where it
      overlaps any clip already in `clips.json` (hand-marked or accepted earlier, any class), only the parts outside are
      added and parts shorter than 0.5 s are dropped (D16, D102); clips without the `auto:` note prefix are hand-marked
      and are never changed; accepted clips flow into Extract unchanged

**Bite 4 — Re-screen and threshold from accepts** (D101, D103)
- [ ] Re-screen: a new or reworded class re-scores every saved still from the index, with no video decode
- [ ] after accepts and rejects on a class, the panel offers the threshold that keeps 90 % of the accepted stills;
      one click applies it

**Acceptance (Nick's Reef Check project, run by the builder before the demo):**
- [ ] (a) on the 8 pilot videos, AUC of the keyframe stills against the PoC's eval labels is reported beside the PoC's
      0.93 (whole frame); suggestions cover ≥ 90 % of the labeled urchin stills and the no-urchin videos c2 and c3 get
      ≤ 20 % of their length suggested (f18 is reported, not gated, until Nick has looked at it)
- [ ] (b) all 29 videos screened in one unattended run; the page shows wall time and its ratio to footage length
      (target ≤ 0.35×; D100)
- [ ] (c) Re-screen with a new class over all 29 videos in < 10 s
- [ ] (d) manual Pick clips works unchanged (its tests pass; a hand-marked clip saves and extracts as before)
- [ ] (e) accepted clips flow into Extract and on to labeling

**Demo (Nick):** on the Reef Check project, press Suggest for "purple sea urchin", move the slider, accept two
suggestions with `A`, reject one with `X`, trim one with `I` / `O`, add the class "sea star" and press Re-screen; see
the accepted clips in the clip list and run Extract on them. The page shows the screen's time against the footage time.
**Needs:** S2's Pick clips and Extract (done); S4's job module (done). Not S5.

### Build 2 — what runs where, then train, compare and bench test (S6–S11)
Source: `docs/source/build2_spec.md` (Nick's answers of 2026-11-26 and 2026-11-27 are in it). Order (Nick,
2026-11-27): first what each camera can run for each kind of model, then training and the accuracy comparison.
The lead writes each sprint's design in DESIGN before its first bite and splits bites to about 300 lines; S7 and
S9–S11 below are outlines until then. Nothing here touches `app/review/` or `app/export/` beyond reading the export.

### S6 — What runs where, on the laptop  `[~]`
**Goal:** the first version of the "what runs where" table (spec §First result): every candidate architecture of
the three kinds, untrained, converted to 8-bit and put through each camera's compiler. No hardware, no training,
no labeled data. Reuse first: the export and compile scripts of `ADIN_SPI_OpenMV/ml/` (`yolox_urchin/export.py`,
`compile_model.sh`) and its compile-gate method (`ml/compile_gate_report.md`).

**Bite 1 — Prior art, toolchains, licences (plan nibble + setup, no app pages)** (D51–D55; DESIGN §S6 as built)
- [x] re-read the earlier export and compile scripts and say what is reused and how it is brought in
- [x] set up as documented, versions and licences recorded: the PyTorch → 8-bit route, ST Edge AI Core 4.1.0 (Nick said yes to
      ST's licence terms, 2026-11-27: read them first, save a copy in the data folder, stop on anything unusual), Arm Vela (Apache-2.0), and the Pi runtime candidates on the laptop
      *Done 2026-11-27: the 8-bit route (`convert-venv`), Vela 5.0.0 native, LiteRT on the laptop. ST Edge AI Core
      4.1.0 was installed by Nick with ST's own installer (its terms, SLA0044, read and saved in
      `<tools_dir>/licences/` and `<data_dir>/fit/licences/`); it is a second, guarded N6 compiler (bite 2f, D71),
      and the cell results use the known-good 4.0.0 in the container (D52). ONNX Runtime and ncnn for the Pi are
      compared on the bench Pi in S7 (bite 3c).*
- [x] known-good first: reproduce the earlier YOLOX-Nano result on both compilers (AE3 one `ethos-u` block; N6
      about 117 + 2 + 0 of 119, the earlier trained export; untrained it was 116 + 2 + 0 of 118) before changing anything
- [x] decide and log in DESIGN: where these tools' Python packages live (the app's PyTorch is pinned to 2.10.0,
      D7), the `models/` layout, what a "recipe" holds

**Bites 2a, 2b, 2c — Candidate list, one bite per kind**
- [x] 2a-i (split by the builder): `app/modeldefs/` (D51, D54): a candidate is the `arch` part of a recipe, with
      its folder name (`arch_key`) and checks; YOLOX Nano / Tiny with the plain first layer at 256 and 320 px, five
      classes, built untrained with the three raw output maps (adapted from the earlier `yolox_urchin/model.py`)
- [x] 2a-ii: RF-DETR Nano (detector): licence at the source, what building it downloads or sends (nothing: built
      with the network refused), model definition at 384 and 256 px; its own tool environment and export settings (D56)
- [x] 2b: segmenters (D57): torchvision LR-ASPP and DeepLabV3 on MobileNetV3-Large, and a plain conv net of our
      own in two sizes; 256 px, the five classes plus "other"; built untrained in the app's own tests
- [x] 2c-i: instance segmenters (D58): RF-DETR-Seg Nano (312 px) and YOLOX Nano / Tiny with prototype masks (our
      own small conv one, 256 px)
- [x] 2f (Lead call D71): does ST Edge AI Core 4.1.0 (Nick's install) compile any RF-DETR size for the N6? No:
      full-integer TFLite and quantized ONNX both stop (DESIGN §Bench results, bite 2f); YOLOX Nano gives the same
      117 + 2 + 0 as 4.0.0. A guarded second N6 compiler step (`app/fit/n6_st41.py`): "n" to ST's statistics
      question, network and `~/.stmai` denied, refuses to start otherwise; placement only
- [x] 2f, page part: a candidate's 4.1.0 result (`targets/n6_st41/fit.json`) is a second line under its N6 row
      ("a second N6 compiler beside 4.0.0: placement only, not the cell's result"), with its own Run / Run again;
      it never sets a cell's headline and "Run all" does not queue it; "Run again" on any camera queues it again
      with the others when it had a result (they share the 8-bit file)
- [x] 2c-ii: RTMDet-Ins-tiny (Apache-2.0) as a published small conv instance segmenter
      (`app/modeldefs/rtmdetins.py`, D72): mmdetection's pure-Python packages in `mmdet-venv`; built untrained with
      no network; through the real job: runs, partly on the CPU, on the N6 (2 software steps) and the AE3 (1 CPU
      operator), runs on the Pi side (DESIGN §Bench results). SparseInst not tried (time box)
- [x] the candidate architectures with code licence read at the source and added to `THIRD_PARTY_LICENSES`,
      each as a model definition the app can build untrained at a given input size; anything not permissive
      stays out: 2a detector (YOLOX Nano / Tiny, RF-DETR Nano); 2b segmenter (two or three small ones); 2c
      instance segmenter (RF-DETR-Seg Nano and one or two small conv ones)
- [~] 2d: RF-DETR Atto / Femto / Pico (PML 1.0; evaluation only, SPEC constraint 6): Nick has
      accepted Roboflow's terms on his own account (2026-11-27); the builder confirms the account's plan covers `rfdetr[plus]` and first shows what the package sends out (no frames go
      through it before that); marked "Roboflow licence" in the table
      *2026-11-27 (D59): what it sends out is shown (static read; built with the network refused: 0 attempts) and
      the three sizes are candidates, marked. Open, with Nick through the spec lead: whether his plan covers
      `rfdetr[plus]` (a builder cannot see his account) and the usage reporting of PML section 4.*
- [x] 2e (Lead call D70; the question Nick asked): one retry of the RF-DETR family with one thing changed,
      RF-DETR's own export (onnx2tf 2.4.3) plus a full-integer step, in two new Python 3.12 tool environments;
      `convert-venv` untouched. Result (DESIGN §Bench results, bite 2e): all six convert; none compiles for the N6;
      on the AE3 only Atto compiles and fits, partly on the CPU; on the Pi side the files run under plain LiteRT.
      The route is now the family's 8-bit step in the convert job; the licence text goes with every
      Roboflow-licensed result (PML section 7)

**Bites 3a, 3b, 3c — Convert job (3a the job and the 8-bit step with a fake compiler; 3b the N6 and AE3
compilers; 3c the Pi)**
- [x] 3a: job kind `convert` (`app/fit/convert.py`, `convert_worker.py`): 8-bit step in the model's tool
      environment (`app/fit/to_int8.py`: the earlier route, seeded weights and noise calibration, D55), then the
      camera's compiler module, then `fit.json`; a failed 8-bit step or compile is a result and is not repeated for
      the next camera; Pause ends the 8-bit step cleanly; `tools_dir` setting; tested with a fake 8-bit step and a
      fake compiler
- [x] 3b: the N6 and AE3 compiler modules (`app/fit/n6.py`, `ae3.py`, D52) and their report parsers
      (`app/fit/reports.py`, tested on excerpts of the real reports); `[fit]` settings; self-test: 10 candidates ×
      2 cameras through the job (DESIGN §Bench results)
- [x] 3c: the Pi (`app/fit/pi.py`): the 8-bit file runs under LiteRT on the laptop; operators, any that is not
      built in, file size; the laptop's time is kept as a laptop figure only. ONNX Runtime and ncnn are compared on
      the bench Pi in S7 (each needs its own 8-bit route)
- [x] job kind `convert` on `app/jobctl/`: one candidate × one camera → 8-bit model → the camera's compiler →
      a fit report as data (converts yes / no; layers on the NPU / hybrid / CPU; file size and memory against
      the board's limits; the compiler's own speed estimate, marked as an estimate; the failing layers by name);
      a failed conversion is a result, not a job error; tested with a fake compiler

**Bite 4 — "What runs where" page**
- [x] 4a (split by the builder): the page `/fit` (`app/fit/table.py`, `pages.py`, `fit.html`): kind × camera, each
      cell's headline from its best candidate, per candidate the layers, sizes against limits, the compiler's
      estimate marked as such, the failing layers or the error; earlier measured numbers as "earlier work" with
      their date; "Run all" queues every missing cell once; Run / Run again per candidate; the Roboflow-licensed
      sizes always marked; linked from the dashboard
- [x] 4b: "stored together" on the page: for each pair and all three of the best candidates per camera, their
      files against the model area beside the vendor's models (N6, AE3) or against the Pi's memory, and the room
      left; the AE3 time-box note
- [x] "Run again" on one camera cleared the candidate's shared 8-bit file while the other cameras' cells kept
      results from the old file (QE PR 80 nit 4): it now clears every camera's result of that candidate and
      queues the other cells that had a result again behind it (PR 85)
- [x] a LiteRT fault on the Pi step (runtime missing or changed) is a job error with a fix, not "does not run on
      the Pi" (QE PR 79 nit 1; PR 85)
- [x] a stored result knows what made its 8-bit file (`int8/made_with.json`: export settings and code pin,
      copied into every `fit.json`); a result from an older recipe says "made with an older recipe: Run again"
      (QE PR 92 nit 1). Also: RF-DETR's route no longer records the opset and onnxsim settings it does not use
      (nit 2); `THIRD_PARTY_LICENSES` names namex and sng4onnx and opencv-python 4.11's LGPL binaries (nit 4)
- [x] 3d (found by the builder; D51 promised it): "Set up the tools" as a job with a button on `/fit`
      (`app/fit/setup.py`, `setup_worker.py`): the four tool environments from `app/fit/toolchain/` with `uv`, the
      YOLOX checkout at its commit with `git`; what is ready is skipped; the N6 compiler's pieces from Nick's
      earlier work are only checked. Tested with stand-ins for `uv` and `git`
- [x] the table: kind × camera; each cell lists its candidates with the fit report and a headline (runs /
      runs, partly on the CPU / does not run / not tried); earlier measured numbers shown as "earlier work" with
      their date; "Run all" queues every missing cell
- [x] several models on one camera, laptop part: for each pair and all three of the best candidates per
      camera, whether their files fit side by side in the model area (N6, AE3) or in storage and memory (Pi), and how
      much room is left
- [x] the AE3 column is under the one-day time box: what is not converted in that time is recorded with its reason

- [x] camera columns in the order Pi, N6, AE3 in every table on "What runs where" (Nick, lead chat 2026-11-27:
      "tables always show: Pi, N6, AE3 in the ordered columns"; PR 109)

**Demo (Nick):** open "What runs where" and press "Run all": the table fills, cell by cell, for the three kinds
on the Pi, the N6 and the AE3. Click a cell: per candidate, the layers on the NPU and on the CPU, sizes against
the limits, and for a failure the layers that stopped it.
**Needs:** the Build 2 spec on main.
**Demo checklist** (S6 builder 3 at the close; the lead hands it over with the Lead calls D51–D59, D70, D71, D72
and the wording, memory and licence-ranking calls of PR 80):
1. `uv run app`; open "What runs where" from the dashboard. The tools section: every row "ready" or "found".
2. Press "Run all": the cells fill one at a time (the Jobs page shows the queue); a model that fails stays as a
   result with its reason, not a job error.
3. Each cell has a headline (runs / runs, partly on the CPU / does not run / not tried) and its best candidate;
   the Roboflow-licensed RF-DETR sizes appear only on their own "evaluation only" line, never as a cell's best.
4. Click into a cell: per candidate, the layers on the NPU and the CPU, the file against the limit, memory
   against the camera's figure, the compiler's estimate marked "estimate"; open "the error text" on a failed
   row and "how its 8-bit file is made" on an RF-DETR row.
5. "Several models on one camera: stored together": the best of each kind per camera, in pairs and all
   three, against the room left.
6. Press "Run again" on a cell that has a result: the note says the candidate's other cells are queued with it.
7. Under each N6 candidate, the "↳ ST Edge AI Core 4.1.0" row: placement only, never the cell's result, not
   queued by "Run all"; its own Run button starts the guarded 4.1.0 step (D71).

### S7 — What runs where, on the boards  `[~]`
*State 2026-12-03 (milestone 1, docs/MILESTONE_1.md): the bench code of bites 1-6 and 8 is built (some rig cards under them stay open); trained models m1, m4, m2 and the
instance segmenters m1 scratch and m3 are timed and scored on the Pi Zero 2W, the N6 and the AE3 (cards 46-64, QE 13).
The Pi 5 of unit 2 is the AE3 host (D127); rig ssh goes over the LAN (D128); the AE3 USB wedge is recovered by D126.
Open below: the several-models rig cards, the tile-size sweep cards, power (bite 7), on-device capture and
post-processing times. Known rig bugs: §Bugs. (Earlier state, 2026-11-27: rig backup passed QE with three declared
gaps; evidence `~/NereusData/urchin_detector_pipeline/rig_backup/2026-11-27/`, never in git.)*
**Goal:** the table complete with measured numbers: each candidate that compiled is loaded on its board and
timed. The team's test session runs it on Nick's Pi Zero 2W bench rig (IMX708, N6, AE3), which it owns from
Nick's hand-over; builders and QE use a fake board. Nick is asked only for physical actions.
Design: DESIGN §Planned for S7; Lead calls D81–D86. One draft PR per bite, about 300 lines each. Builders test
against the fake board only; the rig test session runs each board's first card after that board's bite is merged.

- [x] **rig backup first, before any change** (SPEC constraint 9): done 2026-11-27 by the rig test session, QE 7
      PASS with three declared gaps: the AE3's RECOVERY partition (its bootloader refuses it), no raw card image (a
      software-only backup instead), and the restore steps not rehearsed. A rehearsal plan waits for Nick (SPEC
      "Waiting for Nick")
- [x] the raw card image of the Pi, now that the media are deleted (SPEC Q33; constraint 9 as written), checked
      like the rest: QE 9 PASS 2026-11-27 with declared gaps (unused blocks zero-filled; restore not rehearsed).
      The first rig change now waits only for QE's review of the first card
- 2026-11-27 6:13 PM: a pip dry run in a temporary venv in /tmp on the Pi, asked by the lead before any card was reviewed,
  against this sprint's rule; logged in the rig log and removed. Lead's mistake; from now on every write on the rig waits
  for a reviewed card. *(Build 2 lead 2's call, its words)*

**Bite 1 — Bench units, the `Board` interface, the fake board, the rig log** (D81)
- [x] `[bench]` in `config.local.toml` (ssh host alias, camera kinds, `field_units` refused by name; nothing in git);
      `app/bench/`: `Board` (info, load, time, load-several, reset) and `FakeBoard` (timings, memory, failures on
      request); any unit not listed is refused, tested
- [x] `<data_dir>/bench/rig_log.jsonl`: every change appended before and after, with its undo; a "Rig log" page
      *(S7 builder 1, branch `sprint/7-bench-core`: `app/bench/units.py`, `board.py`, `riglog.py`, `pages.py`; real
      units have no board yet and are refused until bites 3-5)*
- [x] "Restore the rig" steps kept true to the rig log (QE PR 94 carried nit 1): the Rig log page lists every real
      change's undo, newest first, under "To put the rig back"; the rig test session copies them into the backup's
      `RESTORE.md` after each card, before the next (D87); every card's stop rules include "RESTORE.md matches the rig log"

**Bite 2 — Test card and the `bench` job** (D83, D84)
- [x] the card as data and a page (question, units, models and sha256, frames, windows and N, metric, pass bar,
      stop rules, cost, written by, reviewed by); Run is refused without a saved card; the card is saved with the run
      *(2a, split by the builder: `app/bench/card.py`, `/bench/cards`; Run and "saved with the run" land with 2b)*
- [x] job kind `bench` on `app/jobctl/`: one card → windows → `bench/<run id>/` (`run.json`, `timing.jsonl`); Pause
      after a window, Cancel keeps finished windows; stop rules as job errors with a recovery hint; tested end to end
      with the fake board
      *(2b: `app/bench/run.py`, `worker.py`; "Run this card" and the runs on `/bench/cards/<n>`; the card is saved
      with the run as `card.json`)*

**Bite 3 — The bench agent and the Pi** (D81, D85)
- [x] the agent (`app/bench/agent/`, plain Python 3): copied to its folder on the Pi over ssh, speaks JSON lines;
      tested on the laptop against a fake transport; before the agent's first connection, the host that
      `ssh -G <alias>` resolves to is checked against `field_units` too (QE PR 98 nit 5)
      *(3a, S6 builder 3: `app/bench/agent/bench_agent.py`, `transport.py`, `pi_board.py`; `open_board` still refuses
      real units: wiring `PiBoard` into it lands after PR 105, which changes `board.py`)*
- [~] Pi runs with LiteRT first (same 8-bit file as S6): N windows, `perf_counter_ns` around invoke, `VmHWM`;
      then ONNX Runtime; ncnn time-boxed to half a day; each runtime's licence read at the source before install
      *(3a: the agent's LiteRT runtime is built and self-tested on the laptop (convert-venv, ai-edge-litert 2.2.0,
      Apache 2.0 by its metadata). 3b-ii: the install into its own environment in the agent's folder, a logged rig
      change, from PyPI's cp313 aarch64 wheel (D89). 3c: ONNX Runtime 1.29.0 in the agent, its pinned environment, a
      Pi card's runtime from its files' kind; the 8-bit QDQ file `targets/pi/model_qdq.onnx` from S6's Pi step (D85a, `app/fit/to_qdq.py`). Open: the Pi cards; ncnn)*
- [x] ONNX Runtime telemetry off everywhere (D85c, Lead call; QE 11's card 9 check): app, agent, child envs, tests
      *(S7 builder 4)*
- [x] Nick: telemetry may already have reached Microsoft from the Pi (card 9) and the laptop; whether to delete the two
      local stores (Nick answered via the lead, 2026-11-28: delete them; not done in this PR)
      *(closed 2026-11-29. Nick, in lead 6's chat, read at the source by lead 6: delete the stores, then "Yes delete the
      copy." All three are gone:
      - the laptop store `~/Library/Application Support/Microsoft/DeveloperTools/.onnxruntime/`: checked 2026-11-29 by
        builder 8, the folder now holds only the other Microsoft tools' `deviceid` of 2026-03-02;
      - card 9's evidence copy `onnxruntime.db.copy` in the SSD run folder 20261128-004549-card9: checked by builder 8,
        not in its `evidence/`;
      - the Pi's store, deleted on the rig after QE 11's review, per lead 6's status notes: not checked by builder 8, who
        does not touch the rig)*
- [ ] one runtime picked, with its licence recorded (QE PR 94 carried nit 1)
- [x] 3b, before the Pi's first card (QE PR 108 nits; D89): `PiBoard` wired into `open_board`, an `SshTransport` built
      only from a unit `Bench.unit` returned (a test that an unlisted alias never reaches ssh); a non-JSON line on
      the agent's stdout is a stop rule that quotes it; the agent's stderr goes to `agent.log` in the run folder, not
      a pipe; the card states 1 thread for the first LiteRT card (D88); the runtime
      installed on the Pi as a logged rig change, its version's licence read then
      *(3b-i, S6 builder 3: wiring, the Unit-only ssh link, `bad_answer`, `agent.log`, the 50 MB floor, D84's wording.
      3b-ii: the `install` op from the hash-pinned file (D89), the agent copied only when it changed, the card's
      thread count (D88). The Pi's first card is the rig test session's, after QE)*

**Bite 4 — The N6 route** (D82, D82a, D83)
- [x] 4a: ROMFS images read and written on the laptop (`app/bench/romfs.py`); the backup's image re-encoded byte for byte
- [x] D82a's second gate: our models' ST marker (`STAI-3.0.0`, SDK 1.6.0) differs from the board's vendor models' (`atonn-v1.1.0`,
      firmware v5.0.1); Lead call (a): card 4 answers it on the board (DESIGN, As built, bite 4a)
- [x] 4b: the N6 write route (DFU alt 3, read-back verify, `/rom` listing, the timing script), with "restore ROMFS0 from the
      backup image, verified by read-back" (it writes the backup file's first 25,165,824 bytes, the partition; the 4 bytes
      after them are dfu-util's read padding) as a built-in step the job runs on any failed load, fault or timeout; then card 4
      (YOLOX Nano beside the vendor files, against the earlier 10.6 ms), written by the lead after 4b merges. If card 4 does
      not load, OpenMV's SDK matching v5.0.1 goes to Nick (a new tool, licence not read)
      *(4b, S7 builder: `app/bench/n6_board.py`, the agent's `N6`, `tests/fake_n6.py`; DESIGN, As built, bite 4b. Lead calls
      D82b (a restore-only card first; card 4 waits for its PASS), D82c (every N6 card ends restored), D82d (then a hard
      reset, so the board's main.py runs again), D83a (the input's sha256). Both cards are the lead's; the rig session runs each after QE reviews it)*
- [x] ROMFS0 image with the vendor's models plus ours (`build_romfs_n6.sh` method), DFU alt 3, read-back
      verify, `/rom` listing; the camera timing script (2 warm-ups, `ticks_us` around N × `predict`, `gc.mem_free`);
      tested with the fake board and on a ROMFS image file on the laptop *(4a + 4b)*
- [ ] first real card (rig test session): YOLOX Nano re-measured against the earlier 10.6 ms before any new model
- [ ] **N6 stopped** (lead 2, 2026-11-28): `ml.Model` resets this N6 on firmware v5.0.1-2 in cards 6, 7 and 8 (8: the
      vendor's own `fomo_face_detection.tflite` from /rom, camera started first, no write). The lead reports Nick's answer (in the lead's
      chat, 2026-11-28): start from stock firmware. Next: bite 4c below
- [x] card 8's two job faults (QE 11's run check, D83d): the end step gives a board that reset itself 10 s to come back
      on its port before calling it a hang; run.json keeps the stage when the end step fails too *(S7 builder 4)*
- [x] QE PR 131 nits: the free-memory figure on a CSI-first card says it lacks the frame buffer; D83c "on an N6";
      DEV_LOG's stage list *(S7 builder 4)*
- [x] QE PR 132 nits: D85b in bite 3c's as-built text; the ORT input 0-255 (D55); the QDQ step stops after 600 s and
      leaves no half-made `model_qdq.onnx`; TRACKER names the file *(S7 builder 4; PR 132 merged before they landed)*
- [x] a suite-wide guard: any test that starts `ssh`, `scp`, `dfu-util` or `mpremote` from PATH fails (QE PR 123: one older
      test reached `ssh -G h` once the N6 had a board)
      *(tests/conftest.py: refusing shims first on PATH for the whole run, `usbreset` too; S7 builder 4, QE PR 145 nit 3)*
- [x] the N6's undo text in the rig log set from what the route really does (QE PR 98 nit 4; bite 1's is a placeholder)
      *(4b: write the backup's ROMFS0 back (the job's own restore, or RESTORE.md), then delete n6_*.img from the agent's models/)*
- [ ] N6: cards 6-8 reset at ml.Model on the Oct build; moving to stock firmware (bite 5 in the lead's brief, 4c here,
      because TRACKER's bite 5 is the AE3 route). The Oct build is stock v5.0.1 plus the tag25h9 #define (rig eval of
      2026-10-23), so the stock ROMFS0 goes first (D82f)
- [x] 4c code: an N6 card may write a whole given ROMFS0 image (OpenMV v5.0.1's own `romfs0.img`, under the data folder,
      sha256 on the card), time its /rom models, and end with the backup restored (D82c); checked on save and before
      the write (fits, re-encodes to itself, holds the card's models) *(S7 builder 4, D82f)*
- [ ] 4c cards (lead writes, QE pre-reviews): c1 = stock romfs0.img written, /rom listed, restored; then card 8
      (vendor fomo, CSI first) on it; then our model. Stock firmware.bin only if card 8 still resets (needs a firmware
      route: alt 1, read-back, its undo the FIRMWARE backup, sha 9681e245…)

- [x] QE 11's card 10 run check, job faults: a stage that printed its marker and then hung says so (`printed`);
      no by-id port name in run.json, answers or agent.log; restore_failed's hint for "on USB, no raw REPL: replug"
      *(S7 builder 4)*
- [x] D82g (Lead call, lead 2): every N6 card ends on the stock v5.0.1 `romfs0.img`; the October backup stays the undo
      *(S7 builder 4)*
- [x] lead: a load still builds our image on the backup's (October) entries (D82a); on stock, should it build on the
      stock image's entries instead? *Yes (D82h, Lead call, lead 2, after P2): a card that ends on stock builds on the
      stock image's 17 entries; one that ends on the backup on the backup's (S7 builder 5)*
- [x] D83f (Lead call, lead 2): one exec is the default for N6 and AE3 cards (fewer new sessions; every one-exec window
      so far completed), "per stage" stays as an option for diagnosis; a card saved before keeps per stage. A new
      session after model work can still hang (card 17b's end step): cause not known, under diagnosis *(S7 builder 5)*
- [x] the rig power cycle as a tool (Nick, 2026-11-28): a reviewed Pi card with "power cycle" sets the UPS's wake time
      to 2 minutes (not saved), shuts the Pi down, waits for a new boot and checks services and both cameras; logged;
      RESTORE.md's procedure *(S7 builder 4; app/bench/power.py)*

- [x] the hang probe's "one exec" option (D83e, Lead call): a camera card may time every stage in one mpremote session
      *(S7 builder 4)*
- [ ] card P1 (lead writes, QE pre-reviews): the AE3 at 320 px in one exec; reading per D83e
- [x] D83g, D83h (Lead calls, lead 2, after Q3): the end in the last exec is the default for an AE3 /flash one-exec
      card; its end window is one more than the card's windows, shown apart and never in the median *(S7 builder 6)*
- [x] D83i (Lead call, lead 2): only the plain timing script's numbers are compared; per-stage, free-first and probe runs
      are diagnostics, labeled on the card page and left out of the combined view's figures *(S7 builder 6)*

**Bite 5 — The AE3 route** (D82; under the one-day AE3 time box, S6's compile time counted)
- [x] 5a: `/flash` route with a heap check and an on-board size and sha256 check; every AE3 card ends with our
      `nb_*.tflite` files removed and a hard reset *(S7 builder 4; DESIGN, As built, bite 5a; builder's calls for the lead)*
- [x] 5b-i (split by the builder): the /rom file: the AE3 step also compiles with OpenMV's /rom config
      (`RTSS_HP_SRAM_OSPI`, `alif.mk`) into `targets/ae3/rom/`; known-good: the earlier nano reproduces the AE3's own
      /rom entry byte for byte *(S7 builder 5; DESIGN, As built, bite 5b-i)*
- [x] 5b-ii-a (split by the builder): the route in the agent and `AE3Board` (alt 6 only, TOC boot, backup entries + ours
      at 16, read-back to the image's length, /rom checked, the backup's ROMFS0 restored; /rom files only; `use_rom`),
      on the fake AE3 *(S7 builder 5; DESIGN, As built, bite 5b-ii-a)*
- [x] 5b-ii-b: the wiring: `[bench] ae3_dfu_serial`, the card's AE3 route (/flash or ROMFS0) and AE3 `rom_models`,
      `open_board`, the worker's end step. Must carry
      (QE 12, PR 155): the end restore's `machine.bootloader()` is a new session after model work (17b's stall point),
      so an AE3 restore-only card (the backup's ROMFS0 back, read back, booted) exists before the first ROMFS0 card
      *(S7 builder 6; the AE3 restore-only card kind is built; DESIGN, As built, bite 5b-ii-b)*
- [ ] the rig session sets `[bench] ae3_dfu_serial` in the bench app's config.local.toml (never in git); then the lead's
      AE3 restore-only card; then the first ROMFS0 card (the lead writes them; QE pre-reviews)
- [x] 5b-ii (the whole): ROMFS0 route for larger files with our own build script on OpenMV's `mkromfs.py` (alt 6 on the AE3;
      BOOT and RECOVERY never touched, RESTORE.md): the backup's 22 entries + ours at 16-byte alignment, read back
      capped at the image, booted by the TOC read with `-R`, `/rom` listed; every card ends with the backup's ROMFS0;
      only /rom files (bite 5b-i) are written; files already in /rom (the earlier nano) timed with no write
- [~] the session-hang probe (lead 2 after card 17b; QE 12 reviewed the proposal): Q3 code, a card's `end_in_exec`
      (the last one-exec timing removes our file and resets inside its exec), agent.log start times *(S7 builder 5)*;
      Q0-Q2 code: `probe_sessions` k before/after the windows, `free_first`, `sessions.jsonl`; then the cards (the
      lead writes them, QE pre-reviews, Q3 first, cap 2 stalls)
- [ ] first real card: YOLOX Nano against the earlier 26.4 ms (the lead writes it, QE pre-reviews it)
- [x] D126: a wedged USB CDC path (b'') gets one USB reset of that board's device and one retry, else a loud stop
      (agent code + fake-USB tests, builder 15; the rig card is rig test 6's, QE 13)
      *(PRs 270, 273; cards 62 and 63 on the Pi 5: 2 real wedges recovered in 4 runs, outputs unchanged, card 64)*
- [x] the AE3's undo texts (`/flash` and ROMFS0) set from what the routes really do (QE PR 98 nit 4)
      *(/flash: 5a; ROMFS0: 5b-ii-a, `ae3_board.WRITE_UNDO` and `RESTORE_UNDO`)*

**Bite 6 — Several models on one camera, board half** (DESIGN §Planned for S7, As built bite 6a)
- [x] 6a, the runner on the fake board: a "Several models" card (2 or 3 files) loads them together in one script
      (peak memory) or, if they do not fit, loads, runs and unloads them one after the other in one script, the whole
      sequence timed; `several.jsonl`, the run's summary on the card page *(S7 builder 6)*
- [x] 6b, the real boards' scripts: the Pi agent's `together` / `sequence`, the N6's and AE3's in one exec (fake
      agent and fake cameras) *(S7 builder 6)*
- [ ] the rig cards (the lead): the pairs and the three from S6's "stored together", on each camera
- [x] 6c, the headline per camera on "What runs where" and `/fit/report` from those runs: both at once / one after
      the other / one kind only, in place of D107's "not decided yet" where a run exists *(S7 builder 6; D108; it
      reads the rig cards' runs once they exist)*

**Per-unit N6 base** (D82i; lead 6, before card 37)
- [~] `[bench.units.<unit>.n6_base]` (read-back path, sha256, firmware): the N6 route builds on it and ends on exactly
      it; units without it unchanged *(builder 8; fake N6. Open: card 37 on the rig, after Part B's read-back passes QE)*
- [ ] before any N6 write, the board's alt 3 is read and checked equal to the base (unit's own or the rig's); a
      difference stops the card with nothing written (QE 13, card 37 pre-review; needs an agent read of alt 3)

**Each inference kept** (lead 6, after QE 13's card 40 checks: a few 57-78 ms inferences per window at 256 px and up)
- [x] a card option, off by default (D83i): each inference's time kept on the board; p50, p95, p99 and the count over
      2 × the window median in `timing.jsonl`, the times in `inferences.jsonl`, the figures on the card page; a
      camera card with it on is a diagnostic *(S7 builder 6)*
- [ ] its overhead measured on a rig card (the lead) before its numbers are compared

**Bite 7 — Power add-on** (D86)
- [~] without a meter every run shows "not measured"; a meter listed for a unit adds `power.jsonl`, gross and net
      energy per inference and a power-over-time chart; "not validated" until a saved known-load check; fake meter
      *(7a, builder 8: meter config, pluggable kinds (fake only), power.jsonl, gross and net mJ per inference, "not
      measured" / "not validated" on the card page; DESIGN, As built, bite 7a. Open: 7b, the chart, the known-load
      check and energy on What runs where)* *(7b, builder 8: the chart, the known-load check card and energy on What runs
      where; DESIGN, As built, bite 7b. Open: a real meter kind, once Nick gives unit 2's monitor chip and channel)*
      *(7c, builder 8: the "ina3221" kind (lead 6: unit 2 has the earlier rig's INA3221), read by the bench agent,
      probe 0x5449 first, the Pi's clock put on the laptop's; DESIGN, As built, bite 7c. Open: unit 2's channel per
      board in its config (its wiring), smbus2 on its Pi, a known-load check card, then metered cards)*

**Bite 9 — Tile-size sweep** (D96; Nick, 2026-11-28: "We should be cutting to tiles, the urchin are too small to shrink the scene")
- [ ] YOLOX Nano made by S6's fit job at 192, 256, 320 and 416 px input (5 classes, untrained is enough for speed), each
      timed on every board that holds it (Pi, N6, AE3), same card method (3 × 300); a size that does not fit a board is
      shown as "does not fit" with the reason, not left out
      *(the four sizes are fit candidates now: `app/modeldefs/yolox.py` `INPUTS`, Nano 192/256/320/416, Tiny 256/320;
      S7 builder 4. Open: the fits on :8020, then the cards)*
- [x] the page's table gains the input size as a row key: ms per tile and peak memory per board per size
      *(S7 builder 6, with bite 8a: "Measured on the boards, by input size")*
- [~] YOLOX Nano + P2 (D97): a model type `yolox` variant with a stride-4 neck path and a 4th head (S6 bite: model
      definition, fit job, convert for Pi / N6 / AE3), then timed in the same sweep beside stride-8 YOLOX Nano; output
      cells, peak memory, compile placement (N6 hardware / software steps, AE3 one `ethos-u` block or not) measured
      *(laptop half, builder 8, PR 171: `yolox-nano-conv-p2-<px>-c5` at 192/256/320/416 px; fit and convert done for Pi,
      N6 and AE3, all place fully (N6 3 hybrid, 0 software; AE3 0 CPU); 4.05× the output cells; DESIGN §Bench results,
      S7 bite 9. Open: the rig cards (lead writes them), timed beside plain Nano)*

**Bite 8 — Measured numbers on the page, and the report** (split by the builder: 8a the cells, 8b the report)
- [x] 8a: columns in the order Pi, N6, AE3, as on S6's page (Nick, 2026-11-27); each cell shows the median ms and
      spread, memory, and energy (or "not measured") next to the compiler's
      estimate, linked to its card and run *(S7 builder 6; DESIGN, As built, bite 8a)*
- [x] 8b: one-page "what runs where" report: which kinds run on which camera
      and why not, and the several-models headline per camera *(S7 builder 6; `/fit/report`; the headline is "not
      decided yet" wherever two or more kinds run, until bite 6's board half (D107, Lead call, lead 6); DESIGN, As built, bite 8b)*

**Lead calls for the S7 test build's note:** D80–D89 (with D82a, D82b, D82c, D82d, D83a, D85a; D85b: ONNX Runtime's
bench environment under D89 (3): Eigen MPL-2.0 and Mbed TLS (taken under Apache-2.0) inside onnxruntime's library, and an
Intel MKL notice for code that is not in the aarch64 build); the Pi image with zero-filled unused blocks taken as meeting
constraint 9 (SPEC Q33); bench tools under other OSI licences (D89 (3): tqdm MPL-2.0 AND MIT, typing_extensions PSF-2.0,
numpy BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 with libgfortran GPL-3.0-or-later WITH GCC-exception-3.1
and LAPACK BSD-3-Clause-Open-MPI in its wheel, Eigen MPL-2.0 in ml-dtypes, pip MIT; each "bench tool, not deployed").
**Demo (Nick):** nothing to run at the bench. Open "What runs where": the cells show ms per inference and memory
measured on the N6, the Pi and the AE3, each linked to its test card and run. Open the report: which kinds run on which camera and why not, and whether each camera can hold and run
several models at once or only one kind at a time.
**Needs:** S6; the rig set up by Nick and handed to the test session; SPEC hard constraint 9.

### S8 — Dataset versions and the first detector  `[~]`
**Goal:** spec stages 7 and 8 for one model type already known to run on the cameras (YOLOX, earlier work): freeze a dataset version from a Build 1 export and train a
YOLOX detector on it as a job. Reuse first: the trainer and recipe from `ADIN_SPI_OpenMV/ml/yolox_urchin/`.

**Bite 1 — Prior art and licences (plan nibble, no app code)**
- [x] re-read `ADIN_SPI_OpenMV/ml/yolox_urchin/` (trainer, export, decode) and say what is reused and how it is
      brought in; read the licences of YOLOX's code and of any starting weights at the source; add them to
      `THIRD_PARTY_LICENSES` (DESIGN §Planned for S8; published COCO weights are not offered: licence not verified)
- [x] decide and log in DESIGN: the layout of `datasets/` and what training adds to S6 bite 1's decisions
      (package location, `models/` layout, recipe) (D60, D61)

**Bite 2a — Dataset versions** (PRs 63, 64)
- [x] a Datasets page per project: "Freeze a version" from the current export (a job): manifest with frames by
      reference, splits, class list, counts per class and split, a hash; versions are numbered and never changed
- [x] a new version keeps every site-and-date group in the split it had in the version before; new groups are
      dealt to keep about 70 / 20 / 10 (the export's own `splits/` may re-deal on each run, D43)

**Bite 2b — What training will see** (PRs 65, 86, 93)
- [x] the page shows what training will see: objects and frames per class and split, classes under the 150–200
      target, frames left out by the split check, classes not fully checked per frame
- [x] loaders for training: a class not fully checked on a frame is skipped for that frame; split check "no"
      frames are left out of detector data; synthetic tests
      *As built (Lead call D66): a frame with every class of the run fully checked trains in full; one with only
      some of them checked trains on its labeled boxes only, never as "nothing here"; the page counts both by
      the trainer's own function.*

**Bite 3 — Outside data and starting weights** (PRs 66, 90)
- [x] a version may add a public source from `~/nereus_ml/datasets/` whose recorded verdict allows commercial
      use (not the DUO set: Nick, 2026-11-27); the page lists each source with its licence and counts; its
      boxes are one class, "urchin", used for pre-training the detector only, never in the test split; the
      folder is a setting in `config.local.toml`
- [x] starting weights are a recorded choice per run: from scratch, pre-trained on the allowed sources, or
      published weights with a recorded licence
      *The choice, its checks and its record are `app/train/starting.py`; no published weights are offered
      (D62). Pre-training is a run with "Train on: the version's outside data" (one class, "urchin"); when it
      has finished, a run of the same model type can start from it (PR 90).*

**Bite 4a — Train job** (PR 67)
- [x] job kind `train` on `app/jobctl/`: a worker process that writes a checkpoint and a metrics line per epoch;
      Pause finishes the step, saves and unloads; Resume continues from the last checkpoint; Cancel keeps
      checkpoints; tested end to end with a tiny fake trainer (no torch)

**Bite 4b — YOLOX trainer** (PRs 71, 72, 84)
- [x] classes: sea stars and urchins only (Nick, 2026-11-27): purple, red and black urchin, sea star, sunflower
      sea star by default; still a setting per run
- [x] YOLOX-Nano with the plain first layer, tiles as part of the recipe, an augmentation preset that
      includes blur and haze; every run records dataset version,
      recipe, code version, seed, library versions and device
      *Also Tiny. Trains on the Apple GPU, with a check against the CPU before every start (D65). Not in: mosaic.*
- [x] pre-training on a version's outside data, and starting a run from such a model (bite 3's open half; PR 90)
- [x] pre-training is slow to feed: about 3 s per step of 32 on Urchinbot's 12-megapixel photos against 0.9 s
      on small frames (decoding, not the GPU); keep shrunk copies of outside images in the data folder
      *(`<data_dir>/cache/outside_images/`; 0.093 → 0.023-0.030 s per image once made, DESIGN §Bench results)*
- [x] carried from QE PR 120 (QE 10): (1) `samples._cached` globs the whole cache folder on every load: 7 ms per
      call with names for all 9,872 Urchinbot photos, more than the warm read (2 ms); a sub-folder per key or a dict
      filled once per run; (2) DESIGN to say what the cache costs on disk (about 10 GB for all of Urchinbot from the
      PR's 61.2 MB for 63 copies) and that stale copies of changed originals are never removed; (3) a cold load
      gives the original's pixels, later loads the copy's: one sentence in DESIGN (the D90 validation reads copies
      too); (4) a failed cache write or unreadable copy ends the run with a bare OSError: fall back to the original
      with one logged line *(builder 8: all four; DESIGN, "Shrunk copies of outside images")*
- [x] frames where only some of the run's classes are fully checked are used for their labeled boxes only
      (Lead call D66; PR 93)
- [~] mosaic (four frames quilted into one canvas; in the earlier v2 recipe, not built here)
      *(builder 8: a recipe option, off by default, recorded in recipe.json, the earlier `_mosaic` reused; DESIGN
      "Mosaic". Open: measured on a real run against one without it, then a default)*
- [ ] measure the warm-up rule (at least 300 steps, at most a third of the run: a guess for small datasets)
- [x] a full pre-training run on Urchinbot (hours; so far one epoch as a path check)
      *Done (2026-11-29): 120 epochs on a scratch copy of `s8_squares` v2, model `m1-yolox-nano-conv-256-c1`, val
      recall 0.677, precision 0.392, 22.2 h of epoch time over two halves (DESIGN §Bench results).*
- [x] pre-training's pace: about 2.7 s per step of 32 even with the shrunk copies (epochs 3-65: 495-744 s, median 660 s); find what
      sets it (data loading, the augmentation, or the GPU) before the next long run
      *(S9 builder 7, 2026-11-29: YOLOX's SimOTA label assignment on the Apple GPU (1.0-1.2 s of a 1.6-1.8 s step); it
      now runs on the CPU, same matches, loss and gradients: 0.6-0.7 s a step. What made most of builder 4's epochs
      about 1 s a step slower still is not measured. DESIGN §Bench results)*
- [x] the Review page's "most SAM objects first" order for one class, with the running count of objects toward the
      150-200 target, so the target is reached in the fewest frames (lead 6, for Nick's review of SAM masks; read only)
      *(S7 builder 6: `review_labels.sam_order`; an urchin type counts its SAM prompt's untagged urchins too, shown apart)*
- [x] carried from QE PR 125 (QE 10): (1) a late item after Cancel overwrites "cancelling" on the Jobs page;
      (2) the pausing message can say "finishing item n+1 of n"; (3) the focused "Stop by" box does not refresh;
      (4) PR 125's pages were not opened in a browser by QE: check them in the next browser pass
      *(S7 builder 6: (1) and (2) in `jobctl/runner.py`, (3) in `live.js` (the box follows the job around the
      focused field's form); (4) opened on a scratch copy with a running training job, seen as in the PR)*
- [ ] the first run on Nick's real frames (needs frames with classes marked fully checked, D64)
- [x] the Train page's frame counts (in full / boxes only / validation) follow the class checkboxes; today they
      are for the classes ticked when the page opened (QE PR 93)
      *(`GET /p/<name>/train/counts` renders the same span, `_frame_counts.html`; train.js swaps it on each tick)*
- [x] carried from QE: a box cut by the canvas edge and left under 8 px is dropped, not made an ignore region
      (`samples._clip`, PR 71); the preset is recorded by its display name "standard + blur + haze" (PR 71);
      the Datasets page builds "what training will see" for every version on each load (PR 65)
      *(builder 8: the box's part on the canvas becomes an ignore region; `train.augment_key` beside the name;
      `view.cached_view` once per version, pick and file state; DESIGN, Samples and Datasets)*
- [ ] measure the haze preset against "standard" on real frames (the earlier work found haze hurt Nano)
- [x] a model trained on, or started from, outside data carries each source's attribution text, not only its
      key and licence (`THIRD_PARTY_LICENSES` "Outside data" asks for it; needed by S9's model list and S11's
      pick report; QE PR 90) *(builder 8: in `outside_used` and `start.sources`, the chain included; shown in the
      model list and the Train page's record; DESIGN "Pre-training and starting from it". S11's pick report reads
      `listing.model_attributions` when it is built)*

**Bite 5 — Train page** (PRs 69, 87)
- [x] pick a dataset version, model type and size, classes and recipe (defaults with a short "why"); Estimate
      (time a few steps), Run, Start at / Stop by, Keep laptop awake, limits
- [x] live: loss and validation curves, a few validation frames with boxes drawn, time left; the finished
      model appears in a plain model list

**Fixes found 2026-11-27**
- [x] the job runner starts before the job kinds are registered (`app/web/server.py` `jobctl`), so a queued or
      due scheduled job at app start can end "no job kind … is registered" (QE 8, reproduced with a 0.3 s delay;
      one `tests/test_schedule.py` failure in PR 97's suite): create it without starting, register, then start
      *Done (PR 103): `JobControl.start()`; the app registers every kind first.*
- [x] the trainer's validation shrinks the whole frame to the canvas (`samples.py` `_scale` with `train=False`),
      a different mode from training and from S9's eval scale (D90): validate at the eval scale with tiles
      *(`app/train/tiles.py`: the factor (clamped to 0.03-1.5, Lead call in D90) and the tile plan, kept in
      `recipe.json` at the first start; validation scores whole frames in tiles with NMS across seams)*
- [x] QE PR 111 nits: a model with no `best.pt` (stopped before its first validated epoch) says so on the Train page,
      with the epoch of its first validation; a run whose tile overlap was capped says what that means for big objects
- [x] S8 Demo rehearsal (builder 4, 2026-11-27, lead's list): Cancel asks to confirm and stands apart from Pause
      in the live block (a click meant for Pause landed on Cancel); the model's line and the model list on the Train
      page follow the run (they said "next: after epoch 5" and "0 / 120" at epoch 28 until a reload); Stop by can be
      set, changed or cleared on a job that is waiting, running or paused (before: only when the job was made)
- [x] flaky: `tests/test_limits.py::test_a_job_runs_with_and_records_its_limits` (lead, 2026-11-27)
      *(builder 8: the fake job stamped writes.log in ms-rounded epoch seconds; at that size an exact 0.300 s gap
      reads 0.29999995 s, and 80 % of such gaps failed `>= 0.3` (measured on 100,000 random stamps). `Event.wait`
      never woke early in 100 tries. The fake job now adds a monotonic stamp at full precision, and the test
      measures gaps on it)*
- [x] race (QE 10, main): an item event the runner read after Pause wrote "item 1 of 3" over "finishing item 2 of 3…"
      (`runner._on_event`), failing `test_cancel_while_pausing_ends_the_worker_at_once` under load; it now keeps the
      finishing message while the job pauses, and the test waits for the runner to have read item 1

**Accuracy after milestone 1** (lead 8, 2026-12-03; docs/MILESTONE_1.md §4-5; these apply to S10's instance
segmenter m3 as well as the detector m2; re-time on the boards after any change to input or tiles)
- [ ] more small-urchin labels from the OWL → SAM frames: 66 of the 238 test urchins are under 32 px at model scale
      and they are 39 of m2's 74 misses (recall 0.41 vs 0.80); freeze a new version and retrain m2 and m3
- [ ] a larger input or smaller tiles for small urchins (e.g. 320 px tiles, or 256 px at a larger scale); then
      re-check board speed on the Pi, N6 and AE3 (24 tiles today; tiles × ms is the model-only cost)
- [ ] hard negatives in training: frames with fish, crevices and kelp and no urchins
- [ ] Nick checks frame 11's false positives on the cut sheet (`bench_overlays/2026-12-03_cutsheet/`, outside git):
      m2's 7 false positives on every board, possibly unlabeled urchins; his answer sets whether they are labels or negatives
- [ ] a larger test set: 13 frames give about ±0.06-0.07 on AP50 (m2 0.807 [0.729-0.872]); aim near ±0.03 before
      comparing models

**Demo (Nick):** on a project with an export, open Datasets and press "Freeze a version": the page shows counts
per class and split. Open Train, pick YOLOX-Nano, press Estimate, then Run: the loss curve moves and validation
frames show boxes. Pause, quit the app, start it, Resume: training continues from the last checkpoint. The
model is in the list when it ends.
**Needs:** S5's export (on main); Nick's merge of the Build 2 spec; S6 bite 1's DESIGN decisions. After that
it can run beside S6–S7.

### S9 — Evaluate, model list, compare  `[ ]`
**Goal:** spec stages 9 and 10 for detectors. Design: DESIGN §Planned for S9; Lead calls D90–D94. One draft PR
per bite, about 300 lines each. Bites 1–2 need only a trained model folder (a fake one in tests).

**Bite 1 — Evaluate job and tiled inference** (D90)
- [x] the trainer stores `train.eval_scale` (44 px over the training split's median shorter box side) in
      `recipe.json` at the start of a run; models trained before it get it worked out from their dataset version
      *(the trainer part: PR 111; the worked-out part: `app/evaluate/run.py` `scale_for`)*
- [x] job kind `evaluate`: one model × one test set → `eval/<version>-<test hash>/` (`eval.json`,
      `predictions.jsonl`); frames as items; the eval scale, then tiles of the trained canvas with NMS across
      seams; tests with a fake model *(`app/evaluate/`; no page yet: bite 3's model list starts it)*
- [x] (QE PR 111) refuse a model without `best.pt`, with the reason the Train page gives; carry
      `train.eval_overlap_capped` into `eval.json`

**Bite 2 — The figures and how far they can be trusted** (D91, D92)
- [x] count error per class and frame (share within ±20 %, the strict share beside it), empty frames with a
      prediction, precision / recall / mAP50 per class, small-object recall, largest object % error; frames and
      objects behind each figure; Wilson for frame shares, frame (or group) bootstrap for the rest; the rank floor;
      synthetic tests, mAP50 checked against pycocotools on a hand-made case
      *(split by the builder: 2a the figures with the frames and objects behind each, `metrics.json`, AP50 against
      pycocotools (PR 122); 2b the intervals (Wilson checked against scipy; seeded bootstrap; whole groups from 5
      site-and-date groups) and the rank floor per class: `app/evaluate/metrics.py`, PR 124; a collapsed
      bootstrap shows Wilson on the objects, D92a)*

**Bite 3 — Per-frame view**
- [x] ground truth and predictions drawn, sorted by worst error, in the app's large viewer
      *(`app/evaluate/frames.py`, `/p/<name>/models/<id>/eval/<key>`, linked from the model list; builder's reading of
      "worst error" in DESIGN, As built, bite 3; S9 builder 5)*
- [x] (QE PR 121) an eval goes stale when `best.pt` changes (a paused run resumed after it was evaluated): the
      model list compares `eval.json`'s `weights_sha256` with the file and says so
      *(done with bite 4: `listing.stale_sets`; Evaluate on a stale test set adds an eval keyed `-b<sha>` beside the
      old one, never over it)*

**Bite 4 — Model list**
- [x] `/models`: every model with kind, type, size, dataset version, date, key scores, file size, status from the
      files (DESIGN §Planned for S9), notes in Nick's words, archive (hides, never removes)
      *(`app/evaluate/listing.py`, `app/web/models_pages.py`, `models.html`; Evaluate starts bite 1's job from
      the list; linked from the project and Train pages)*

**Bite 5 — Compare** (D92, D93; split by the builder: 5a the comparison in `app/evaluate/compare.py`, 5b "Evaluate on
this test set" for a model of another version, 5c the page)
- [x] pick models and one test set: one table, one chart per metric, the same frames side by side; differences in
      version, recipe or classes called out; the paired rank rule; "Evaluate on this test set" for a model without
      an eval there; a model that saw a test frame in training flagged
      *(5a, S9 builder 7: `app/evaluate/compare.py`, test sets, the paired rule, differences, leak flag; DESIGN, As
      built, bite 5a)*
      *(5b: `run.params(..., test_set=)`: a model scored on another model's test set, keyed by the set; DESIGN, As
      built, bite 5b)*
      *(5c: the page `/p/<name>/compare`, linked from the model list; the model list and the combined view now load
      `live.js` (their job box never followed an evaluation); DESIGN, As built, bite 5c)*

**D115 — a model trained on outside data, scored on its source's own test split** (Lead call, lead 6; Nick: "Yes,
you can test split Urchinbot.")
- [x] Evaluate on Urchinbot's test split from the model list, labeled "Urchinbot test split, not your frames", never
      among a dataset version's test figures *(builder 11; DESIGN, As built, D115)*

**Bite 6 — RF-DETR Nano as a laptop reference** (D94; time-boxed to one day)
- [ ] a second trainable detector type, laptop only; starting weights only with their licence recorded
      *(6a, S9 builder 7: RF-DETR Nano on the Train page, trained in its tool environment on the CPU, from scratch;
      DESIGN, As built, bite 6a; the published COCO weights wait for Nick, via lead 6)*
      *(6b: evaluated in its tool environment, so it lines up on the Compare page; DESIGN, As built, bite 6b)*

**Demo (Nick):** train a second detector with a different size or recipe; the compare page shows old vs new on
the same test frames, and which frames each one gets wrong.
**Needs:** S8.

**Bite 7 — Accuracy against urchin size in pixels** (D96)
- [x] the test split's frames resampled to simulated sensor widths (list in D96), then cut into tiles at native pixels
      of that width at the recipe's input size; scored as in bite 2, with recall split by urchin size in pixels
      (bins from the labels' own box sizes)
      *(bite 7a: `params(..., sensor_width=W)`, eval key `-w<W>`, `metrics.json` `by_size` in quartile bins of
      each class's boxes; DESIGN §Planned for S9 "As built, bite 7a". No page: 7b's view starts the jobs)*
- [x] one combined view: per sensor width × tile size, tiles per frame, ms per frame per board (tiles × S7's ms per
      tile) and recall by urchin pixel size; it says which pairs reach the S9 bars at which frame time
      *(bite 7b, S7/S9 builder 6: `/p/<name>/sizes`, `app/evaluate/combined.py`; D99: bench runs from
      `[evaluate] bench_data_dirs`, one exec first; no target for the ±20 % bar yet, so the pairs are sorted, not judged)*
- [ ] Nick (the lead's next batch): the target share for the ±20 % bar (REC: none until real-frame results exist, D99)
- [ ] Nick: the field camera's field of view and the distance to the seabed, so a sensor width maps to mm per pixel
      (open; until then results are given in pixels per urchin only)
- [ ] only if this bite's urchin-size test shows the stride-8 models missing small urchins (D97, the gate in the
      proposal Nick said yes to): YOLOX Nano + P2 trained with the same recipe and data as stride-8 YOLOX Nano, and
      both scored on the same test frames; needs real fully-checked frames (S8)

### S10 — Segmenter and instance segmenter  `[ ]`
**Goal:** the other two kinds go through the same train / evaluate / compare pages.
- [ ] camera models only from architectures that run in S6–S7's table; others are laptop references
- [ ] Lead call in DESIGN before training: how the segmenter treats "unknown" (a class in the MVP spec) and
      classes not fully checked on a frame (`seg_masks/` cannot show them; the flags are in `frame_metrics.csv`)
- [ ] per-pixel segmenter from `seg_masks/`, classes as in S8 with every other pixel as "other";
      cover error in percentage points per class (share within 10 points), IoU per class, largest object % error
      *(bite 1, S10 builder 7: the trainer (plainseg S / M, a train job on synthetic masks), IoU and cover within 10
      points at validation; DESIGN §S10 "As built, bite 1". Next: the Train page's area classes, evaluate and Compare)*
      *(bite 2a: the Train page's area classes, the segmenter's frame counts and what "other" holds; DESIGN §S10)*
      *(bite 2b: evaluated as a job: IoU, cover error and cover within 10 points per class, largest object % error,
      with intervals; on the model list. Next 2c: Compare and its per-frame view)*
- [ ] instance segmenter from the COCO outlines: on the laptop, and for the N6 if `yoloxproto` or RTMDet-Ins-tiny
      runs there in S7 (Nick, build2 spec answer 16: own permissive instance segmenters for the N6); its counts
      and cover scored like the other two
      *(instance bite 1, S10 builder 10: the `yoloxproto` trainer (D58) as a train job, from the version's COCO
      outlines, partly checked frames per object (D121); YOLOX Nano / Tiny + masks on the Train page;
      DESIGN §S10 "As built, instance segmenter bite 1". PR 204)*
      *(instance bite 2, PR 218: mask decode, mask validation, evaluate (mask AP50, mask IoU per object, D92's
      intervals); PR 221: test-frame overlay pictures (a command) and faster mask decode. First real run 2026-11-30:
      reefcheck_r1 v1, `m1-yoloxproto-nano-conv-256-c1`, test mask AP50 0.25 [0.19, 0.34] on 238 urchins; masks
      mostly box-shaped. Next: Compare and the per-frame view for instance models, counts and cover from masks)*
- [ ] overlay pictures of an instance model's test frames from a page (a button on the model list or the eval view)
      instead of only `python -m app.evaluate.overlays` (QE 14, PR 221 nit)
- [ ] an instance model gets "Fit to cameras" on the model list (models.html offers it to YOLOX detectors only)
- [ ] the accuracy bites under S8 "Accuracy after milestone 1" for m3 too (small urchins, input / tiles, hard
      negatives, frame 11, a larger test set); m3 today: mask AP50 0.825-0.830 on all three boards (card 64)
**Demo (Nick):** train a segmenter and an instance segmenter; the compare page shows % cover error per class
and the same frames with each model's masks.
**Needs:** S9; S6–S7's table.

### S11 — Trained models on the cameras  `[ ]`
**Goal:** spec stages 11 and 12 for trained models: what converting costs, and accuracy on the boards.
- [~] a trained model goes through S6's convert job with calibration frames from the training split; the 8-bit
      model is evaluated on the laptop like any model; the compare page shows what converting cost
      *(1a, builder 9, PR 202: "Fit to cameras" on the model list; a trained YOLOX detector at 192 / 256 / 320 / 416 px,
      calibrated on 100 tiles of its own training split; m1 converted for Pi, N6 and AE3; DESIGN §S11 "As built, item
      1a". Next: m2 and m3 when they finish; evaluate the 8-bit files on the laptop; what converting cost on Compare)*
- [~] full-int8 accuracy (D118): the 8-bit file lost almost all of m1's AP50 (0.605 float, 0.030 int8 min/max on the
      test split); a p99.9 clamp per conv as the default (0.467); YOLOX-Nano with ReLU6 trained to compare
      *(builder 9: the ReLU6 model type, PR 209; the clamp default folded into the int8 ranges, PR 210; ReLU6 Nano to train)*
- [ ] accuracy run on S7's bench runner: send the test frames, read back raw outputs, score as in S9 / S10; the
      gap to the laptop's 8-bit result is shown (a gap means a runtime bug)
      *(D116, part 1, builder 7: a card's models run on Urchinbot's public images after the windows, prepared as the
      evaluate job does; raw outputs saved; fake board only. Next: the Pi / N6 / AE3 routes (part 3); scoring waits
      for Nick's answer on outside data)*
      *(D116 part 3, the Pi, builder 11: a tile through the bench agent, raw outputs back. Next: part 2's scoring,
      then the N6 / AE3 route (D116a))*
      *(D116 part 2, builder 11: "Score the images" decodes a run's outputs, agreement with the laptop's int8, S9's
      figures; Urchinbot's test split allowed and the default (Nick, via lead 6). Next: D115, then D116a)*
      *(D116a, builder 11: the N6 and AE3 image route on the fake cameras. Next: a 1-image card per camera (the lead
      writes them, QE pre-reviews))*
- [ ] before any frame or trained weight goes through RF-DETR's own export (`app/fit/to_int8_rfdetr.py`), its
      network refusal covers the step's child processes too (today it is in-process; onnx2tf starts onnxsim as a
      child), so "0 attempts" counts all of them (QE PR 92 nit 3)
- [ ] pick: one detector and one segmenter per camera marked "picked for the bake-off"; a one-page report
**Demo (Nick):** press "Fit to cameras" on a trained detector and a segmenter; the test session runs the
card on the rig: on-camera scores next to the laptop's. When the card's repeats are done, mark a pick and open the report (the
page refuses a pick from a single run).
**Needs:** S10 (S9 for the detector alone); S7; the rig with the test session. At the end of S11's bench work
the rig is restored to the backup unless Nick says to keep it.

### Build 3 — Train and Deploy MVP (S12–S13)
Spec: SPEC §Goal "Build 3" and Q36–Q41 (Nick, 2026-12-07). Screens: the mockups Nick approved on 2026-12-07
(claude.ai artifact "Train and deploy: screen mockups"); every page follows `docs/STYLE_GUIDE.md`. Lead calls D130–D136.
Reuse first: the train jobs (S8, S10), Fit to cameras (S11 1a), the evaluate jobs (S9), the bench agent and Pi 5 host
(S7, D127, D128).

### S12 — Train and Deploy pages on the laptop  `[~]`
**Goal:** the Train and Deploy flows work end to end on the laptop, up to "Laptop vs device"; the station is faked.
- [~] bite 1: rail gains **Train** and **Deploy**; today's engineering pages move under **Advanced** (D135). A Models page
      (`/p/<name>/models` in the new look, or a new route if the old one stays for Advanced): every model, newest first,
      plain columns (Model, Type, Training set, Status, Built for) and a Deploy button per trained model
- [~] bite 2: **Train new**: training set (dataset version) and Boxes / Outlines, one or both; queues one train job per
      type with the fixed recipes of D134; a **Training** page with progress per model (epoch n of N)
- [ ] bite 3: **Model** page: found / false boxes on the version's test frames (laptop, full model), the test frames with
      boxes, Deploy button
- [~] bite 4: **Deploy** page: model and devices (plain names, ms per tile from bench data with its date); "Build and
      check" queues per device: quantize, compile, check on the test frames (laptop int8); a **Building** page with
      progress per device and step; blocked states say what is missing (e.g. Docker not running for the N6, D136)
- [ ] bite 5: **Laptop vs device**: one table (Hardware, Model, Found, False boxes, Frames matching laptop, ms per tile)
      and the same test frame side by side, device misses dashed, differences first (D133)
- [~] UI review 2 (Nick, 2026-12-08; D145): model types in their own blocks on Models and Deploy, scores filled
      without a button, sort by date or score; Deploy on one page per device with a space bar, build progress, Pause,
      Cancel and time left in the row; Building and station pages folded into Deploy; Jobs names models, table first
- [~] Deploy walkthrough (Nick, 2026-12-09; D149): Hardware → Model types → Models on the board (add / remove, space
      bar, 5-row scroll windows) → Install (pre-checks, Build, Install, final check) on one page
**Demo (Nick):** train Boxes and Outlines on one version; open a model; deploy it to all three devices; read the
Laptop vs device page and step through frames.

### S13 — Deploy station (Pi 5)  `[ ]`
**Goal:** install a built model on a board plugged into the Pi 5, with checks and a green check (D130–D132).
- [~] bite 6: station status in the header of the install pages (online / offline, from the bench agent over LAN ssh,
      D128); **Plug in** page; detection of an OpenMV N6 or AE3 on the station's USB; **Found** page with Has now / Will have
- [~] bite 7: install and checks for N6 and AE3 (copy, checksum, same outputs as the laptop's int8 on 10 test frames,
      one camera picture, inference ms per tile); **Testing** and **Green check** pages
- [ ] bite 8: Raspberry Pi Zero 2W over USB gadget mode with one-time pairing (D131); same checks
- [ ] rig test card for each board before Nick's demo (constraint 9; the test session owns the rig)
- [ ] later (Nick, 2026-12-08, after the end-to-end path works on all boards): a small self-installer, so any Pi 5
      pulls the repo and runs one installer to become the test and deploy station, repeatably
**Demo (Nick):** plug each board into the Pi 5 in turn and install the model from S12's demo: three green checks.

### Build 4 — Import and Publish (SI)
Spec: SPEC §Goal "Build 4" (Nick, 2026-12-13) and `docs/source/build4_data_api_request.md`. Lead calls D160–D164.
Every page follows `docs/STYLE_GUIDE.md`. Reuse first: Media Ingest, the OWL and SAM jobs, the COCO writers
(`app/export`), the evaluate jobs.

### SI — Import and Publish  `[ ]`
**Goal:** a customer's media comes into a project from the dashboard, and result sets go back, first against a
stand-in for the dashboard's data API, then against its staging.
- [x] bite 1: `app/cloud/client.py`: the six calls of the data API request under `/api/v1/ml/local`; the staff key in
      its own file outside the repo, named in `config.local.toml` (D165); errors with a recovery hint; a stand-in
      server for tests and for building ahead of the dashboard (`python -m app.cloud.standin`)
- [x] bite 2a: `app/cloud/fetch.py`: download a customer's stills and short clips over signed links into one local
      folder, named by media id; size, SHA-256 and first-bytes checks; a bad file is not kept; a second run resumes;
      `nereus_import.json` records each file's media id, capture time and position (needed again at Publish)
      (bites 1 and 2a: PR 299 merged as `e0dd9b8` after QC PASS on `c96f2df`)
- [x] bite 2c: the dashboard's conversion calls 7 to 11 in the client and the stand-in (D168); camera media rows
      with no SHA-256 or picture size; a refused redirect on a signed link has its own error code (QC PR 299 nit)
      (PR 301 merged as `3e9f935` after QC PASS on `e0d27a3`)
- [x] bite 2d: `app/cloud/convert.py`: convert a waiting upload: claim, download the original, ffmpeg to the web
      copy with the agreed settings, measure it with ffprobe, upload in parts, complete or fail; the claim is renewed
      in the background throughout; nothing starts while a job holds the Mac (D169). Tested on ffmpeg's test pattern only
      (PR 302 merged as `3399b1a` after QC PASS on `b3ad7bd`)
- [x] bite 2e: the converter on real clips (run on the Mac 2026-12-14: full-range fix, D171, PR 304
      merged as `67005df`); wired into the app (D174): the app asks the dashboard for waiting uploads once a minute
      while it is open, queues one `nereus_convert` job per video when no other job is queued or running, and Media
      Ingest lists the waiting videos and shows the job. Self-tested in a browser against the stand-in in the cloud
      container on a test pattern; a real upload waits for staging (bite 5)
      (PR 307 merged as `13498ad` after QC PASS on `23672ea`)
- [x] bite 2g: HDR originals: tone-mapped since bite 4e (D177). Looked at on the Mac (ffmpeg 8.0.1) with a real
      iPhone HLG clip, 2026-12-14: 562 of 562 frames, colours good (see D177's note)
- [ ] bite 2f: a 20 GB original: resume the download with range requests (today it starts over)
- [x] bite 2b: **Import from Nereus** on Media Ingest (D173): customer, camera, dates; runs 2a as a job
      (`app/stages/nereus_import_worker.py`), then the ordinary add-from-folder for stills and videos (a camera video was
      left out at first; bite 4c imports it).
      Self-tested in a browser against the stand-in in the cloud container; not yet clicked on the Mac
      (PR 306 merged as `b555143` after QC PASS on `c259824`)
- [x] bite 3: `app/cloud/resultset.py` and `app/export/rawlabels.py` (D170): reviewed labels from the project's
      export, unreviewed OWL and SAM labels straight from the project, matched to media by Import's records; tested on
      synthetic projects only, a real project is checked with bite 4 on the Mac. Result set writer: manifest and `annotations.coco.json` (media_id, score; frame_index, time_s and
      track_id for video) from a labeled project (D162)
      (PR 303 merged as `3b00686` after QC PASS on `422c8e2`)
- [x] bite 4a: `app/cloud/publish.py` (D172): prepare a set on disk, create, upload, complete; a stopped publish
      carries on with the same set; a ready set is never sent again
      (PR 305 merged as `f7746c8` after QC PASS on `820ad1f`)
- [x] bite 4b: **Publish to Nereus** on the Export page (D175): "Publish auto-labels" (every kept frame with
      SAM results, review none) and "Publish reviewed labels" (the last dataset export, review spot_checked, or full when ticked) as a job
      (`app/stages/nereus_publish_worker.py`); the sets made are listed under the buttons; a published set is never
      overwritten (D162) and unchanged labels are not sent twice (D172). Self-tested in a browser against the stand-in
      in the cloud container on a synthetic project; a real project waits for staging (bite 5)
      (PR 308 merged as `a6ab29a` after QC PASS on `ac08675`)
- [x] bite 4c: the dashboard lead's answers of 2026-12-14 (D176): a camera's video is imported from its
      original raw H.264 stream and put in an MP4 frame for frame (2b no longer leaves camera video out); a result
      set's files go to their links with exactly the content type given in call 5; the stand-in follows (call 9's
      `parts_expire_at`, `playback_url`, a 403 for another content type). Tested on ffmpeg's test pattern only; a
      real camera stream waits for staging (bite 5)
      (PR 309 merged as `56716e1` after QC PASS on `560b534`; the Mac's ffmpeg 8.0.1 check of both paths passed)
- [x] bite 4d: QC notes on PR 309: a wrapped stream reports the rate it was timed at; the re-encode
      path writes limited range (D171); an uploaded raw H.264 stream is refused, not converted
      (PR 310 merged as `62f5e8d` after QC PASS on `70c9b14`)
- [x] bite 4e: fixes from the Mac's end-to-end test against the stand-in (2026-12-14; D177): HDR uploads
      (HLG, PQ) are tone-mapped to a standard web copy; an expected refusal ends a job with its reason and no
      traceback; imported videos get their thumbnail; a wrapped camera MP4's record holds its own size and SHA-256;
      area classes go out with the auto-labels; imported media show camera and capture time on Media Ingest and
      Videos + OWL; Import and Publish are linked on the Overview; a job that cannot pause shows no Pause button.
      (PR 311 merged as `d469221` after QC PASS on `77090ac`; the real phone clip was looked at on the Mac, bite 2g)
- [x] bite 5a: what staging's rows really look like (2026-12-15; D178): a row with no SHA-256 is kept on
      its size and first bytes and marked not verified; an `application/octet-stream` row is typed by its first
      bytes; a phone's HEIC photo gets a JPEG beside it (macOS `sips`, `app/stages/heic.py`) and the project works
      on that; a file of a kind the app does not take is listed as skipped with the reason, not as failed. Tested
      with a stand-in for `sips` in the suite; real HEIC photos checked on the Mac, 2026-12-14: same pixel size, 0.13
      to 0.18 s each; `sips` keeps a turned photo's EXIF orientation tag, so the record holds the upright size (5b)
      (PR 312 merged as `461bc0e` after QC PASS on `95d19c6`)
- [x] bites 5b to 5d: a turned HEIC photo's upright size (PR 313, `054042f`); Publish reads staging's upload links
      (D179, PR 314, `d416da0`); nothing about the person or the Mac is sent (D180, PRs 315 and 316, `37fdddb`).
      First real Publish to staging done on the Mac, 2026-12-14 PT
- [x] bite 5e: the dashboard's two new calls (D181): after each Publish the set is read back over signed
      links and every file compared; "Delete from Nereus" on the Export page's set list removes a set on the
      dashboard, and the same labels then publish as a new set. Built against the stand-in from the dashboard lead's
      written shapes (2026-12-15); on staging once their change is live
      (PR 317 merged as `fd13f97` after QC PASS on `53b62d7`; looked at in the Mac's browser against the stand-in.
      Its three display notes are fixed in 5f: a deleted set keeps its id in the list, the job line says the set
      was deleted since, and the list shows when each set was sent)
- [ ] bite 5: connect to the dashboard's staging (read calls answer since 2026-12-14; first Publish done); real
      SF Bay stills
- [ ] bite 6: Reef Check: import a held-back video's web copy (Nick uploads it with the dashboard's upload tool
      and the Mac converts it, D166, D168); RF-DETR-Seg Large as a train
      kind with resume; a short tracking test on every frame of one video, then per-frame result sets (D163)
- [ ] bite 7: SF Bay ships, once the deployment has about 200 clips: train the YOLOX detector, run it over a stored
      time span, publish the detections (D164)
**Demo (Nick):** import SF Bay stills and one short clip, run OWL and SAM with his classes, publish, and see the
result set arrive (stand-in first; the dashboard once bite 5 lands).


### Build 5 — Annotate (AN)
Spec: Nick's approved mockup of 2026-12-15 (https://claude.ai/artifact/E5A5eetCcjBzS1wTsAeyKo; "Build it please, and
make care to really follow this layout", "no suprises"). A page shows only what the mockup shows; anything the code
needs beyond it is asked, not added. A separate UI reviewer compares every page with the mockup before Nick sees it.

### AN — Annotate: Add media → Review → Label → Clean up → Dataset  `[~]`
**Goal:** one Annotate page makes a cleaned, frozen dataset that Train takes as input; imported stills reach OWL.
- [x] bite 1: the rail (Annotate, Train, Deploy; older pages under Advanced), the five-step strip, Add media (Nereus
      entries of customer + camera + days, Import; local files and folders, Slice per video or all) (D182)
- [x] bite 2: Review: one fold per source entry (the first open), All / Nereus Vision / This computer, Kept and Left
      out, the Columns picker; × / ↺ on a still, a click opens it full screen (D182)
- [x] bite 3: Label: the classes table with prompts, Add, Min score; class sets; Image / All N; Segment with SAM;
      OWL on stills (the bug: imported stills never reached OWL) (D183)
- [x] bite 4a: Clean up: the rules (always, seconds) and the opt-in Pre-check (Gemma 4 26B, Nick 2026-12-15), the
      summary band, the class table, the Rules fold, Review here instead (D184)
- [x] bite 4b: Clean up: the phone review page with its QR code and link, Copy link (D185)
- [ ] bite 4d: phone review grid cards (D193): masks of one place as one card, one answer for the rest
      *(built; Nick tries it on his remaining ship masks. Open: a better grouping for moving video)*
- [~] follow-up (style guide v2, PR 319): fish navy #1e3a8a in the built-in sets and BRAND's third slot (D183, bite 3).
      Open: #0f9f8c (now slot six, anemone in Reef Check simplified) is close to done teal #0b949e; replace it once the
      style guide names a colour
- [x] bite 5: Dataset: ID, Name, Create dataset, the class table with its Total row, the Datasets table (D189)
- [x] Train / Validate / Test at Add media: the slider, Use for per file, one part per dive, long videos cut (D220)
- [x] Review in groups that look alike, phone and laptop (D250). Guesses measured on the Mac against Nick's
      answers (`tools/look_measure.py`); the job run on a copy of the
      Reef Check project
- [~] Class map on Clean up and Dataset: a dot per mask in its class's color, tap = the mask, Edit = the review's answers
      (D251; Nick approved the pictures 2026-12-31). Open: the map job once on a copy of a real project
- [x] A way back on every page, phone and laptop (D253); Review of one class from its row on Clean up (D254)
- [~] Optimize, step 03 between Train and Deploy (D221): the N6's camera settings tried on the Validate stills, best for
      live and for after a recording, every run listed. Any run ticked for Deploy, its settings saved next to the model
      (D222, docs/CAMERA_SETTINGS.md). Open: the settings copied to the board and read there; videos counted by hand (tracker, following and scores built, D223; the review page and the scores in Optimize are not); a first run on real models on the Mac
- [~] RF-DETR trains in the app (D255), in every Apache-2.0 size, picked on Train new by type, architecture and size (D259); every model keeps its dataset's breakdown (D256), shown on
      Models, laptop and phone (D257). The script run of 2026-12-31 was brought in on the Mac on 2027-01-01 (D258). Open: a first run on the Mac's GPU
- [x] Models shows accuracy against speed for the newest test set, one dot per model (D262); Results opens from each trained model: a map of
      where it and the labels agree and differ, and the review of the differences in groups or one still at a time (D264; only approved masks count as labels, D267)
- [x] Compare follows the runs on one test set at a time, RF-DETR and segmenters too; earlier runs are scored on it with one press, never on
      stills they learned from (D269)
- [ ] Outlines for the golden set, so segmenters are scored there by their masks too (today by their boxes)
- [ ] All YOLOX segmenter sizes trained on RF-DETR's dataset (s-007), from COCO weights, graded the same way as RF-DETR Large (Nick, 2027-01-01);
      the scale they are scored at is fair since D270
- [ ] Compare shows how the models evolve over the runs (Nick, 2027-01-01); pictures first
**Demo (Nick):** add a Nereus entry and a local video, slice, leave stills out, label all, clean up on the phone,
create the dataset, and see it in Train.

### Mobile: the whole app on the phone (D201, Dec 21)
- [x] phone pages for Projects, Jobs, Annotate's 5 steps (photo upload), Train new, Models, Deploy, under `/a/<token>/`
- [x] phone review: "It is a" class row; look-alike card "N tapped · change to" class chips
- [ ] Nick's phone test (morning Dec 21); Tailscale on phone + Mac for away from home
**Demo (Nick):** open the Phone link from Jobs on the phone; add photos, review, label, clean up (fix a sea star
marked urchin with one tap), create the dataset, train, deploy; the laptop pages look as before.

---

## Bugs (open and known)

One line each; details in the linked row or results. Fixed bugs leave this list.
- AE3 USB CDC wedge: after a session ends the AE3's USB data path stops answering (b''), the MCU keeps running; both
  AE3s, both hosts. **Mitigated** by D126 (one USB reset + retry, [PR 270](https://github.com/nickraymond/urchin_detector_pipeline/pull/270)):
  2 resets in 4 runs, outputs unchanged (docs/MILESTONE_1.md §4.1). Trigger inside the board unknown.
- Unit 1's N6 re-enumerates (reboots to the app) under heavy Pi Zero load: every float32 4-thread card, card 47c and once
  in 53a1 (int8 timing only); never card 51's int8 timing-only or 1-2 thread cards (cards 51, 53 results). Cause unknown (power suspected). Not used since D127.
- Pi Zero 2W USB CDC corruption: 2.7-3.6 % of AE3 output lines corrupted (cards 46e, 53c, 58b), 0 % on the Pi 5;
  re-asked by [PR 211](https://github.com/nickraymond/urchin_detector_pipeline/pull/211)'s numbered lines. Avoided by D127.
- N6 hang at a new session after long model work (5 hangs to 2026-11-30, e.g. 53b's end restore); recovered by card
  44's steps; the probe code bite is deferred (lead log 2026-11-29 10:49 PM; S7 bite 4).
- The bench scorer and the laptop eval job give different m3 figures (0.825 / 0.541 vs 0.84 / 0.67 mask AP50 / IoU):
  different scale and pipeline, not reconciled (card 56 results).

---

## Icebox (captured, not scheduled)

- [ ] Phone review: Undo right after "One by one" takes back the card before it, not the "One by one" (`answer_card` writes no
      answer line for it). Nothing is mislabeled. Found by QC on PR 344, 2026-12-22; older than that PR.
- "Pre-screen with SAM" button: left out of S2; "Suggest clips" is now sprint SC (OWLv2, D100), SAM as a screener stays out (D100).
- Screening extras left out of SC: a classifier trained on accepts / rejects (PoC, whole frame: AUC 0.33–0.81 across videos, worse
  than the text query), Grounding DINO (PoC: AUC 0.49–0.57), GoPro gyro / motion signals.
- Re-check the kelp prompts (D29) and urchin defaults on more restoration-site footage once the full pipeline
  works and more video is available (Nick, 2026-11-25: only the SSD's videos for now).
- Import CVAT outline fixes back into the project (D42; not asked for in Build 1).
- Later MVP milestones (quality gate, on-camera metrics, bake-off, Iridium packet): after Build 2.
- Build 2: the screen-in-loop bench method on the Pi 5 screen rig (reuse `ADIN_SPI_OpenMV/pi/hil/`); pre-labeling new
  frames with a trained model; a model type per camera when one recipe cannot serve all three.
