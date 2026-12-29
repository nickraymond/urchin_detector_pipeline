# DESIGN.md — Architecture & Decisions (as-built)

*What it did / how it's shaped. Agents append; never silently rewrite history.*
*Last updated: 2026-11-27*

## System topology

S1 (a test, not the tool): `uv run sam-test --video <file>` → `app/sam_test/run.py` pulls 3
frames with ffmpeg into `<data_dir>/sam_test/frames/<video>/`, then starts `app/sam_test/worker.py` as a
separate process for each attempt (Apple GPU → Apple GPU with CPU fallback → CPU, stopping at
the first that works). Each worker writes `result_<attempt>.json` after every step;
`report.py` turns them into `<data_dir>/sam_test/<video>/<model>_tile<N>_cutoff<C>/report.html` with
the overlays embedded, plus an all-runs page `<data_dir>/sam_test/report.html`.

## Key designs

- Meta's code is installed unmodified (pinned commit); `device_patch.py` makes the
  run-time changes it needs off-CUDA and lists every one on the report page (D8).
- One process per attempt, so a hard crash in the Apple GPU driver still leaves a report (D9).

### Planned for S2 (frames) — approved by Nick 2026-11-24; becomes as-built as bites land

```
app/config.py            read config.local.toml; stop with a clear message if a path is missing
app/project.py           create / open a project folder under <data_dir>/projects/<name>/
app/db.py                the project's state.sqlite: tables and small read / write helpers
app/stages/ingest.py     find videos and image folders; read details with ffprobe
app/stages/clips.py      playback copies, thumbnail strip, load / save clips.json
app/stages/extract.py    plan the samples, pull frames with ffmpeg, blur and duplicate filters
app/stages/review.py     keep / delete (move to rejected/) / undo
app/web/server.py        the web pages and their actions (FastAPI)
app/web/templates/       plain HTML pages
app/web/static/          one CSS file, small plain JavaScript files
```

- Stage modules are plain functions that take a project and return data; the web layer only
  calls them, so they are tested without a browser.
- The server listens on `127.0.0.1` only. Pages load nothing from the internet (D12).
- Every page and file the server serves keeps the host and origin rule (D14): only the host
  names `127.0.0.1` and `localhost` are answered, and any request other than GET / HEAD must come
  from the app's own page (`Origin` or `Referer` equal to the request's host and port). Every
  response carries `Cross-Origin-Resource-Policy: same-origin`, so no other web page can embed
  a thumbnail or frame. GET requests change nothing in a project; the only files they write
  are caches (thumbnails).
- Ingest (as-built, bite 1b): the scan re-reads the folder on each page load; ffprobe results are
  kept in memory per (path, size, modified time) while the app runs. Only videos the scan of the
  posted folder found can be added, never a path typed into the form. A video that fails the
  one-frame decode check cannot be added. A video whose file name and size are already in the
  project, from any folder, is not added again (D13). At most 200 videos are read per page load;
  a bigger folder asks for a subfolder until bite 3's background jobs exist.
  Each video gets a thumbnail (one frame 10 % in, 240 px wide) in `<data_dir>/thumbs/<path code>.jpg`,
  served only as `/thumbs/<6 hex>.jpg` from that folder (Nick's request on PR 4).
- Review (as-built, bite 4, D20): `app/stages/review.py`. `D` / `K` / `Z` post JSON to
  `/p/<name>/review/act`; each change moves the file first, then its row, and adds one
  `review_actions` row; `Z` undoes the newest step whose frame is still as that step left it and removes its row;
  a step whose frame Extract changed since is skipped and kept (it brings a kept-by-hand frame back). `D` on a rejected frame and `K` on
  a kept one change nothing and add no undo step. `rejected` has a home folder, `rejected/`. A
  `kept_hand` frame that a new plan leaves out is set aside in `dropped/unplanned/` like a kept one
  and comes back `kept_hand` (its last review action says so). The grid shows 640 px copies cached
  in `<project>/framethumbs/` (a GET writing a cache, D14a); the full-screen viewer is shared
  with the Extract page (`static/viewer.js`). The dashboard row and the page have Skip; the page
  has Done.
- Stills and resume (as-built, bite 5): the Ingest page also lists the `.JPG` / `.JPEG` / `.PNG`
  images under the open folder; "Add still images" copies them byte for byte into `frames/` as
  `<stem>_<path code>_0.<jpg|png>` (originals only read), records them in a `stills` table (path,
  name, size; same name + size = already added, as D13) and adds each as a `kept` frame with no
  timestamp. A frame with no timestamp is a still: Extract and the filters never touch it, and the
  counts show stills apart from the plan; review treats it like any frame. Resume: every stage
  keeps its state on disk (`state.sqlite`, `clips.json`, files); Extract writes "k of N frames" to
  the dashboard after each frame, and after a stop or a quit its page says how far it got and
  that pressing Extract carries on without decoding finished frames again.
- Video work goes through the installed `ffmpeg` / `ffprobe` as subprocesses; no extra video library.
- Blur score (variance of Laplacian) and near-duplicate hash use numpy / scipy / Pillow, already installed.
- Long steps run in the background behind one small interface (start, progress, done / error) so
  the S4 job-control module can replace it without touching the stages.
- Data: `project.json` (name, created, format version, settings: seconds between samples, frame
  cap, blur threshold, duplicate distance, JPEG quality); `clips.json` (list of
  `{video, start_s, end_s, note}`); `state.sqlite` tables `videos` (path, path code, recording,
  chapter, duration, size, fps, codec), `frames` (file, video, timestamp ms, blur score, hash,
  status), `stage_status` (stage, state, counts), `review_actions` (undo history).
- Frame status values: `kept`, `dropped_blur`, `dropped_duplicate`, `rejected`. Path code: 6
  hex characters made from the video's full path, as the S1 test already does.
- Tests: synthetic videos made by ffmpeg at test time and synthetic images; temporary folders;
  page actions through FastAPI's test client, checked against the database and files on disk.
  No real footage in tests.

### Planned for S3 (SAM on single frames) — lead's plan 2026-11-25 (CLAUDE.md rule 7); becomes as-built as bites land

```
app/sam/default_classes.yaml  the starting class list, copied into a project on first use
app/sam/classes.py            load, check and save a project's classes.yaml
app/sam/worker.py             SAM in its own process (D9): load the model once per job, take frames + prompts,
                              return masks; reuses app/sam_test/device_patch.py unchanged
app/sam/tiles.py              tile layout (moved from app/sam_test/tiles.py, which stays as a re-export so
                              the S1 test and its imports keep working), merge to frame coordinates,
                              tile-edge duplicates (D23)
app/sam/results.py            read / write sam_raw/<frame>.json; settings key per run unit; what must re-run
app/sam/overlap.py            overlap rules (D22); pure numpy, no torch, so tests stay fast
app/stages/label.py           preview and run: pick frames, drive the worker through app/jobs.py, save per frame
app/web/templates/label.html  the Labeling page
```

- `classes.yaml` (per project, next to `project.json`). Settings plus a list of classes. Each class has a fixed
  `id` (append-only, never renumbered or reused, D6; 0 = unknown), `name`, `kind` (`object` or `area`), one or
  more `prompts`, and optionally `sam_group` (classes in one group share one SAM run and its masks carry no
  class id until tagged: purple and red urchin, group `urchin`, D18) and `seg_as` (the area class whose id its
  pixels get in the class map: kelp shoot → kelp, D22). A **run unit** is a `sam_group`, or a class with none.
  Starting ids: 1 purple urchin, 2 red urchin, 3 sea star, 4 sunflower sea star, 5 anemone, 6 fish,
  7 rock/substrate, 8 kelp shoot, 9 kelp (D6 order, then D11). The file lists kelp before rock/substrate
  (D22). Prompts for kelp shoot and kelp are untested; bite 3 tries them. Settings: `confidence` 0.4 (spec),
  `tile_px` 1008 (D10), `tile_overlap` 0.2 and `tile_above_px` 2000 (spec), `min_mask_area_px` (set in bite 3, D24).
- Checks before any save or run: unique ids and names; an id already used in `sam_raw/` keeps its name;
  every class has a kind and at least one prompt; classes of one `sam_group` are objects with the same prompts;
  `seg_as` names an area class. An error names the line and nothing is saved.
- `sam_raw/<frame stem>.json`, written atomically after each frame, also when nothing is found: frame name,
  upright width and height, model, and per run unit: `settings_key` (hash of model, prompts, confidence, tile
  settings, minimum area), the settings and prompts themselves, time taken, and `masks` — each with `prompt`,
  `score`, `box` [x0, y0, x1, y1] in frame pixels, `area`, the mask as COCO RLE of the full frame (pycocotools,
  already a dependency), `class_id` (null inside a `sam_group`), `reviewed` (false until S5) and
  `from_older_settings`.
- Re-run rule (SPEC Q7): a run unit runs on a frame only if its saved `settings_key` differs or is missing.
  On a re-run its unreviewed masks are replaced; reviewed ones stay, marked `from_older_settings`. A class
  removed from `classes.yaml` keeps its saved results (not shown; back if the class returns). Before Run the
  page lists which classes will run and which are unchanged.
- SAM runs in one worker process per job (D9, D26), queued through `app/jobs.py` so only one SAM job runs at a
  time (two runs on the GPU triple the time, S1). Run frames in name order; a stop or quit loses at most the
  frame in progress, and Run again carries on. No pause, schedule or limits yet: that is S4.
- Classes (as-built, bite 1): `app/sam/classes.py`. A page load only reads: a project without
  `classes.yaml` shows the starting file, and the first Save (or, from bite 2, Run) copies it in.
  Save writes `yaml.safe_dump` pieces in the starting file's layout (settings one per line, one class
  per line); comments are not kept. "An id used in `sam_raw/` keeps its name" reads
  `sam_raw/class_ids.json` (`{id: name}` of every class with results), which the SAM runner keeps
  up to date (bite 2); a name with results also keeps its id. Unknown keys and settings are errors
  (typos). Colours come from a fixed palette by id; untagged urchins are grey. The upright helper is
  `app/images.py`; review-grid copies moved to `<project>/framethumbs/upright/`, so the sideways S2
  copies are never served again.
- SAM runner (as-built, bite 2): `app/stages/label.py` `run()` starts `python -m app.sam.worker <job.json>`
  (one process and one model load per call; the app itself never imports torch) and reads its
  progress lines (`@@ {json}` on stdout); the worker's other output goes to `<project>/sam_logs/run-<time>.log`.
  **Replaced in S4 bite 1b:** SAM runs as a job of the job module; its job file and log are in `<data_dir>/jobs/`.
  A frame is tiled when its longer side is above `tile_above_px`. Object masks: tile-edge rule then IoU
  (D23, `app/sam/tiles.py`), then the minimum area. Area masks (rock, kelp): all pieces of one prompt
  become one mask, since tiles cut an area into pieces; prompts stay apart in `sam_raw/`. Files are
  `sam_raw/<frame file name>.json` (with the extension, so a still's `.jpg` and `.png` of one stem never
  share one); each run unit records `classes` ({id: name}), and `sam_raw/class_ids.json` collects them.
- Prompt preview (as-built, bite 3): `label.preview_frames` picks first / middle / last kept frame by name
  ("Other frames": 3 at random, D26); `run_preview` is a normal run on those frames (results in `sam_raw/`)
  and writes the timing to `<project>/sam_preview.json`. The page polls `/labeling/status`, shows seconds per
  frame, model load, peak process and Apple GPU memory and a Run estimate, and draws each frame at 1600 px
  (`/labeling/overlay/<file>?hide=`): areas first and faint, objects on top, untagged urchins grey; a toggle per
  run unit. Counts from older settings say so. Kelp prompts and the minimum area come from the bench below.
- Run and overlap (as-built, bite 4): `label.run_all` labels every kept frame in one worker process; Stop
  sets an event that ends the worker, and Run again skips units whose settings key is current. A job may
  return its final message (`app/jobs.py`). `label.run_plan` lists, per run unit, the frames it will run
  on; the estimate is a fixed cost per frame with work plus a cost per unit (`label.frame_costs`, from the
  preview frames' `sam_raw` timings: on 4K frames about 21 s per frame and 5 s per unit; the fixed part
  includes the image encoding, which the first unit pays). `app/sam/overlap.py`: `objects` (rule 1, IoU from
  RLEs) and `class_map` (rules 2-7; an untagged urchin paints 255). The preview's "final class map" draws
  it at 1600 px.
- Large viewer and class legend (as-built, bite 5, SPEC Q16): the Labeling page loads S2's `viewer.js`
  unchanged in its controls; a frame entry may now carry `src` (the overlay URL) and `caption`, and
  `viewerShow(i, true)` redraws without leaving the zoom. `labeling.js` keeps one legend state (hidden run
  units, final class map) for the tiles and the viewer: class buttons toggle, "only" shows one unit (again:
  all); the viewer's legend counts that frame's masks, the page's legend the preview frames together; both
  say objects are boxed and areas are not. The viewer asks for `size=large` (3200 px, never scaled up).
  Speed: `results.decode_box` decodes a mask's box columns only (a vectorised reading of COCO's compressed
  RLE; large boxes use pycocotools' C decode), also used by `overlap.class_map`; the scaled frame, the
  scaled masks and the class-map layer are cached per file version (time and size). Synthetic 5312×2988
  frame with 150 object masks and one area: a toggle took 1.9 s before; now 0.46–0.51 s the first time,
  0.01 s (1600 px) to 0.05 s (3200 px) after.
- Class editor form (as-built, bite 6, SPEC Q17; replaces D25's text box): `static/classform.js` draws one
  row per class from the page's JSON (id and colour shown, never typed; kind, group and "pixels count as"
  are drop-downs of valid values; prompts are chips; ↑ ↓ set the order, which decides which area wins;
  "+ Add class" takes the next id above every id in the file, in `sam_raw/class_ids.json` and given out on
  the page). A class with results has a read-only name with the reason (D6); removing it keeps its results.
  Joining a group copies the group's prompts and makes the class an object, and a group's prompts are
  edited together, so a group never disagrees. After each change the page posts the form to
  `/labeling/classes/form?check=1`; Save posts it again without `check`. Both run `classes.form_check`:
  the form goes through `dump` and then `parse`, the same checks as a text save, and each problem is mapped
  back to its row or setting (`_dump_lines` records where each line came from); nothing is written unless
  it passes. `classes.yaml` stays the file on disk: a file broken in a text editor shows its problems with
  line numbers and the text, without the form, until it is fixed and Reloaded. The old text POST route
  stays (tests use it) but the page no longer has a text box.
- Images are read through one helper that applies the EXIF orientation (Pillow `ImageOps.exif_transpose`), so
  SAM, the masks and the page all use the same upright image (D27).
- Tests: a fake predictor stands in for SAM (no torch, no weights, no real frames); synthetic images; the
  builder runs real SAM in the browser for the self-test and the bench numbers.

### Planned for S4 (job control) — lead's plan 2026-11-25 (CLAUDE.md rule 7); becomes as-built as bites land

```
app/jobctl/__init__.py   the module's whole interface: submit, status, list, pause, resume, cancel,
                         start_now, settings; kinds are registered by the app, not imported
app/jobctl/store.py      <data_dir>/jobs/jobs.sqlite: one row per job; settings.json next to it
app/jobctl/runner.py     the one queue thread: starts a job's worker process with the limits, reads its
                         "@@ {json}" lines, writes the log, sends "pause" on stdin, memory guard, schedule
app/jobctl/worker.py     helpers for worker processes: emit(), the stdin "pause" listener, the pause
                         between items, the thread cap; imported by app/sam/worker.py and the extract worker
app/jobctl/awake.py      keep-awake process on / off; battery check (pmset -g batt)
app/stages/*             register their kinds: build the worker's command from params, count items done /
                         total from their own files (sam_raw/, frames/)
app/web/templates/jobs.html   the Jobs page: list, Pause / Resume / Cancel / Start now, settings, summaries
```

- **Standalone (D4, D32).** `app/jobctl` imports nothing from `app.stages`, `app.sam` or `app.web`; a test
  checks the imports. Nothing in it knows what a frame or an urchin is: it sees items, counts and messages.
- **One queue, one job at a time** for the whole app (two SAM runs on the GPU triple the time, S1). Job records
  in `<data_dir>/jobs/jobs.sqlite`: id, kind, project, params (JSON), state (`scheduled`, `queued`, `running`,
  `pausing`, `paused`, `interrupted`, `done`, `cancelled`, `error`), items done / total, start_at, stop_by,
  keep_awake, limits used, created / started / ended times, stop reason, summary (JSON). The app never creates
  `data_dir` (D13); `jobs/` inside it is created on first use.
- **Worker protocol (D33).** Bite 1a builds the module with a fake job kind; bite 1b moves SAM onto it (its
  `frame` event becomes `item`). A job is a process: `python -m <module> <job.json>`. It writes `@@ {json}` lines:
  `loaded` (seconds), `item` (i, n, name, seconds, counts {label: n}, warning), `done`; anything else goes to the
  job's log. It reads stdin: a line `pause` (or end of file, when the app quits) means finish the item in
  progress, emit `paused` and exit 0. The worker skips items whose output is already on disk, so **progress is
  truth from the artifacts**: Resume starts a new worker for the same params and nothing is repeated or skipped.
  `jobctl` keeps its counters for display only.
- **Pause / Resume / Cancel (D34).** Pause sends `pause`; the process ends, so the model is unloaded. Resume
  queues the job again. Cancel = pause plus state `cancelled`; finished items stay. If the worker does not exit
  within 10 min of `pause` the app ends it; at most that item is lost. On app start, a job found `running` or
  `pausing` becomes `interrupted`; the dashboard shows "Unfinished job: Resume / Cancel".
- **Estimate (D35)** is a SAM job with params `{estimate: true}`: 1 warm-up frame not counted, then 5 frames,
  picked spread over the frames Run would label; results saved like any run. The Labeling page shows s / frame,
  frames left, total and finish clock time; during any job the remaining time is the rolling average of the
  last 20 items × items left.
- **Limits (D36)** in `<data_dir>/jobs/settings.json`, edited on the Jobs page, copied into each job at start.
  Device auto = NVIDIA GPU, else Apple GPU, else CPU (asked in a child process; the app never imports torch).
  Threads: `OMP_NUM_THREADS`, `MKL_NUM_THREADS` and `torch.set_num_threads` in the worker (default half of
  `os.cpu_count()`, 5 on this laptop). Priority: the worker starts with `nice` 10. Pause between items: the
  worker sleeps between items (still listening for `pause`). Memory guard: the runner reads free memory every
  2 s (one named figure, picked and measured in bite 4: D36); below the threshold it pauses the job with the
  reason "memory guard: N GB free".
- **Schedule (D37).** Start at = the next time that clock time comes; Stop by = the next time after the start.
  The runner checks every 15 s. A scheduled job survives a restart (it is a row); if the app was closed at its
  start time and Stop by has not passed, it starts when the app starts; otherwise it shows "missed". The page
  says the app must stay running for a schedule to fire.
- **Keep awake (D38).** The app starts one macOS keep-awake process (`caffeinate -i -s -w <app pid>`) while any
  keep-awake job is scheduled, queued or running, and ends that process (by the PID it started, never any other
  one) when none is left; `-w` also ends it if the app dies. Reminder next to the toggle: plugged in, lid open.
  Reading `pmset -g batt` shows a warning on battery. The app never changes power settings. Tests use a fake
  command; builders do not run the keep-awake command or change power settings from their own shell (a hook on
  this laptop blocks it); the self-test goes through the app's toggle.
- **Log and summary.** `<data_dir>/jobs/<id>.log`: start, limits, each item, warnings, pauses with reason,
  errors, end. Summary (written at the end and on each pause): items done, sum of `counts` per label (for SAM:
  masks per run unit, so urchins found), errors, time taken, stop reason. The dashboard shows the last finished
  job's summary.
- **As built, bite 1a (PR 32).** `JobControl(<data_dir>/jobs)` with `register(Kind)`, `submit`, `status`, `list`,
  `pause`, `resume`, `cancel`; a `Kind` is a worker module, `prepare(params)` (the job file, `jobs/<id>.json`,
  rewritten on each start) and an optional `progress(params)` counted from the kind's own files. State changes are
  compare-and-set in one SQL statement. Workers start in their own session, so a Ctrl-C on the app does not cut an
  item in half: the worker reads end of file, finishes the item and exits; `emit()` exits quietly if the app is gone.
  QE PR 32: the worker's PID is kept in the row (`worker_pid`) until the runner has waited for it; no job starts
  while a recorded worker is still alive (its command line must name `jobs/<id>.json`, so a reused PID does not
  count), and one that is still alive 10 min (D34) after the queue began waiting for it is ended. An error while
  following a worker ends that worker before the queue moves on. `jobs/app.lock` (`flock`) allows one app per data
  folder; a second `uv run app` on it exits with a message.
- **As built, bite 1b (PR 33).** SAM Preview and Run are jobs of kind `sam` (params: folder, frame names, preview,
  predictor); `label.build_job` makes the worker's job file at each start or resume, and `label.progress` counts
  frames with nothing left to run in `sam_raw/`. The worker writes `sam_preview.json` itself and its `done` event
  carries the page's final message. S3's in-process driver (`label.run`, `run_all`, `run_preview`) and Stop are gone.
  Starting a new Preview or Run cancels the project's older paused or interrupted SAM job (the new one skips what
  it finished). The SAM job file and log are `<data_dir>/jobs/<id>.json` / `.log` like every kind, not
  `<project>/sam_logs/` (builder call: one place for every job's log; the Jobs page names it). On start, an
  interrupted job's counts are recounted from its artifacts. Pause / Resume / Cancel are `POST /jobs/<id>/<action>`
  with a same-app `back` path. A kind names its items (`Kind.item`: SAM says "frame 3 of 6").
  Known gap until bite 2: extraction still runs on `app/jobs.py`, so an extraction in one project and a SAM job in
  another can run at the same time; bite 2 puts extraction on the job module and closes it (PR 34).
- **As built, bite 2 (PR 34).** Extraction is a job of kind `extract` (`app/stages/extract_worker.py`; params: the
  plan as it was when Extract was pressed; the blur and duplicate values are read from `project.json` each time
  the worker starts, so an Apply made while the job is paused counts on Resume: QE PR 34); `extract.run` checks for a pause before each
  frame and skips frames on disk, as before. Playback copies are jobs of kind `playback`
  (`app/stages/playback_worker.py`, one per video); it cannot pause (`Kind.pausable = False`): Cancel kills the
  worker's whole process group, ffmpeg included, and its output is under temporary names (D15). Workers send
  `progress` (percent + message, for a kind without items) and `error` (the message the page shows, e.g. "Video not
  found: …") events. `app/jobs.py` is removed, so every background job in the app is on the one queue. Extract
  frames with new settings cancels a paused or interrupted extraction (the new plan replaces it). Tests reach the
  extract worker through `extract.GRAB_HOOK` (as SAM's `PREDICTOR`), since a test cannot patch another process.
- **As built, bite 3 (PR 35).** Estimate is a `sam` job with params `estimate: true` on 1 + 5 frames picked spread
  over the frames Run would label (`label.estimate_frames`); the worker writes `<project>/sam_estimate.json` (warm-up
  frame, the 5 timed frames, seconds per frame, and `results.classes_key` of the classes and settings). Run's plan
  uses it (seconds per frame × frames with work) while that key matches the current classes, else the preview-based
  guess (D26), and says which; a changed class shows the estimate as out of date. The finish time is "if started
  now" until the schedule (bite 5a) adds a start time. Remaining time of any job: the runner keeps the seconds of
  the last 20 timed items (skipped ones excluded) and stores `eta_s` = mean × items left on each item; the Labeling,
  Extract, Clips and Jobs pages show it.
- **As built, bite 4 (PR 36).** `app/jobctl/limits.py`: `<data_dir>/jobs/settings.json` (device, threads, low
  priority, pause between items, memory guard on/off and GB, batch 1), checked before saving from the Jobs page's
  form; a missing or unreadable file gives the defaults. At each start the runner copies them into the job's row
  and job file, starts the worker as `nice -n 10 python …` (nice execs, so the PID is the worker's) with
  `OMP_NUM_THREADS` / `MKL_NUM_THREADS`, and starts a guard thread that reads `limits.free_gb()` every 2 s and
  pauses the job below the threshold with the reason "memory guard: N GB free, below T GB". The guard's figure is
  psutil's `virtual_memory().available` (free + inactive pages on macOS, psutil source); `vm_stat` "Pages free"
  reached 0 GB during ordinary runs, so it cannot be the figure. SAM: device "auto" = NVIDIA, else Apple GPU, else
  CPU (asked in a child process); `torch.set_num_threads`; a PyTorch "fall back to run on the CPU" warning becomes
  a `warning` event, kept once per op on the job and shown on the Jobs and Labeling pages. Workers rest
  `pause_s` between items through `worker.rest` (a pause wakes them).
- **As built, bite 5a (PR 37).** `app/jobctl/schedule.py`: "HH:MM" → the next time it comes (Stop by: the next
  time after the start, or after now without a start). `submit(..., start_at, stop_by)` stores a `scheduled` row;
  the queue thread checks every second (D37 said 15 s; the check is one query) and queues a job whose start has
  come, also after a restart, unless its Stop by has passed too: then it is `missed` (a new finished state). A
  running job gets a watcher that pauses it at Stop by ("stop by 7:35 PM"); a queued job whose Stop by passes while
  it waits becomes paused; Resume clears a Stop by that has passed and keeps one still to come (QE PR 37). `start_now` and Cancel work on a scheduled job; a project
  with a scheduled extraction or SAM job refuses another until it is started or cancelled. The Labeling page's
  finish time counts from the scheduled start.
  *S8 Demo fixes (2026-11-27):* Stop by can be set, changed or cleared on a job that is scheduled, waiting,
  running, paused or interrupted (`JobControl.set_stop_by`, `POST /jobs/<id>/stop-by`, a field on every full job
  panel); the watcher reads the time from the store every second, so a new time holds at once. It must be still to
  come and, on a scheduled job, after its start. Cancel asks to confirm (`data-confirm`, `live.js`) and stands apart
  from Pause; a live box is never swapped while a field in it has focus. The Train page's model line and model
  list are live fragments (`/p/<name>/train/live/model`, `/p/<name>/train/live/models`).
- **As built, bite 5b (PR 39).** `app/jobctl/awake.py`: one keep-awake process (D38's command, with `-w` the app's
  PID) held by an `Awake` object; a JobControl thread checks every 2 s whether any keep-awake job is scheduled,
  queued, running or pausing, starts the process if so and ends it (its own Popen only) if not; submitting a
  keep-awake job starts it at once. A missing command is shown on the Jobs page, never raised. `on_battery()` reads
  `pmset -g batt` (read only). "Keep laptop awake" is a checkbox on Run and Extract with the plugged-in / lid-open
  reminder and a battery warning; the Jobs page says when the process is on. Summary: the runner keeps one per job
  across Pause / Resume (items done, counts per label summed from `item` events, errors, seconds, state, stop
  reason, warnings, the kind's item word), written to the row on each item and at each stop, and to the log. The
  dashboard shows the newest stopped job's summary (finished or paused, so a Stop by pause counts), urchins first.
  `GET /jobs/<id>/log` shows a job's log as text.
- **As built, bite 6 (Nick's S4 test-build feedback).** Cancel always ends the worker's process group at once
  (D34a): `JobControl.cancel` asks the runner with `kill=True` for every kind, also while the job is pausing; the
  stop reason is plain "cancelled". Every worker writes each item under a temporary name and renames it, so a
  killed item is never half-written. A pause request sets the message to "finishing <item> <n> of <N>,
  about <m> min before pausing" (mean of the timed items), and the Labeling page offers Cancel while running or
  pausing. Run panel:
  `run_plan` adds `per_frame`; `job_view` adds `line` (time left, finish clock time, then the message) used by
  the Labeling page, its status poll and the Jobs page. D36b: `HARMLESS_FALLBACKS` in `app/sam/worker.py`; such a
  fallback is a `note` event, which the runner writes to the log only.
- **As built, bite 6b (Nick's S4 test, items 4–8).** `templates/_job.html` holds three macros used by every
  page and by the live fragments: `job_buttons`, `job_panel` (state, buttons, progress bar, a CSS "running" sign,
  time left and "done by", a memory-guard explanation; `compact` for the project page) and `waiting_banner`
  (paused, pausing or interrupted jobs). Fragments: `GET /live/jobs` (the Jobs table), `GET /live/banner?project=`
  and `GET /p/<name>/live/<sam|extract>` (the latest job of that kind). `static/live.js` polls each `[data-live]`
  box every 2 s while the tab is visible and replaces it only when the fragment's HTML changed (never between a
  mouse down and its click); `data-reload-on="done error"` reloads a page once when its running job ends that way
  (Labeling: new results and Run plan; Extract: new frames); buttons with `data-job-lock` follow the job's state.
  D36c: the guard's reason starts with `GUARD_REASON` ("Paused by the memory guard: 1.8 GB free (limit 2 GB)");
  `JobControl.auto_resume()` runs in the 2 s keep-awake thread and resumes such a job once free memory has stayed at
  or above twice the job's own limit for `RECOVER_S` (60 s), logging it; the summary counts `memory_pauses` and
  `auto_resumes`. Pauses by hand, Stop by and Cancel never resume by themselves; a guard-paused job whose Stop by
  has passed stays paused and its reason becomes that Stop by (QE PR 42).
- **As built, bite 6c (PR 45; Nick's S4 test, items 9, 9a, 8a).** `label.labeled_frames(folder, files)` lists the
  kept frames with a `sam_raw` file, newest first, by a directory listing only. `GET /p/<name>/labeling/labeled?n=&since=`
  returns the newest n with counts per run unit and a `sig` (count + newest mtime + n); when `since` equals it the
  reply is just `{"sig", "same"}`, so the page polls it every 3 s cheaply. `labeling.js` keeps a list of grids
  (preview, "Labeled so far") sharing one legend state and the large viewer; the "Labeled so far" tiles are built
  in JS and carry `v=<mtime>` on the overlay URL so a relabeled frame is not served from the browser cache; the
  grid is not rebuilt while the large viewer shows it. The viewer and `#frame-list` are on the page without a
  preview too. 48 tiles at a time ("Show 48 more", `?n=`). Project page: the SAM labeling row's state and counts
  come from the results on disk ("done" = every kept frame has a results file; a class added later shows in the
  Run plan, not here). UI spelling "Labeled" (American English, team rules §7).
- **Job kinds (app side).** `sam` (preview, estimate, run; worker `app.sam.worker`, items = frames, counts per
  run unit), `extract` (worker new in bite 2, items = planned frames), `playback` (copy + strip per video; no
  pause needed). Every kind's job file and log are `<data_dir>/jobs/<id>.json` / `.log` (bite 1b).

### Planned for S5 (review labels and export) — lead's plan 2026-11-25 (CLAUDE.md rule 7); becomes as-built as bites land

```
app/review/state.py      review tables in state.sqlite; a frame's final masks = sam_raw + review, overlap rules
app/review/tagging.py    urchin types, "tag all remaining", next untagged
app/export/writers.py    images, COCO, seg_masks + classes.json, frame_metrics.csv
app/export/splits.py     site and dive date from names; group split (D43)
app/export/checks.py     COCO load, mask sizes and ids, metrics vs masks
app/stages/review_labels.py   page glue for the Review page; app/web/templates/review_labels.html, static/labelreview.js
app/web/templates/export.html  the Export page
```

- **Review state (D40).** `sam_raw/` stays what SAM returned plus a stable `mask_id` per mask; masks added by
  hand go into `sam_raw/<frame>.json` under the unit `added` with `added_by_hand: true`. Everything a reviewer
  does lives in `state.sqlite`: `mask_review` (mask_id, frame, class_id, deleted, reviewed, time; the urchin type is the class id, a class of
  group `urchin`, as-built bite 1)
  and `frame_review` (frame, accepted, split_ok, checked classes, time), plus an action log for undo. A re-run
  keeps reviewed masks (S3, SPEC Q7) with their ids. Export is rebuilt from `sam_raw` + review state, so
  re-exporting is always safe (spec).
- **Accepted frames (D41).** Only accepted frames are exported. A frame cannot be accepted with an untagged
  urchin (D18). Frames with split check "no" count for cover (`seg_masks`, metrics) but are left out of
  `detector_coco.json` (spec). Classes not marked fully checked on a frame are listed per image in COCO
  (`checked_classes`) and in `frame_metrics.csv`, so training can skip them (spec).
- **Metrics (D41, SPEC Q11).** Counts and % cover come from the final class map (D22, after review). Largest
  object % = pixel area of the largest object mask / frame area. Unknown = id 0 (D22).
- **CVAT (D42, SPEC Q9).** Fine outline fixes use CVAT on its own: `detector_coco.json` carries each outline as a
  polygon (pycocotools), which CVAT's COCO importer reads (the builder cites CVAT's docs for the format before
  relying on it). Fixes are not imported back in Build 1 (icebox).
- **Splits (D43).** Site and dive date come from the file name (`<site>-<date>-<time>-<diver>-<tag>`, SPEC facts;
  the date's exact format is read from the real names in bite 2b and written down there) or else the folder; one group per site + date; groups go to train / valid / test to come closest to 70 / 20 / 10 by
  frame count, same answer every time. With fewer than 3 groups a fair split is impossible: the Export page
  says so and splits by video instead.
- **Export images (D44).** Upright pixels (D27): files without an EXIF rotation are copied byte for byte, others
  are re-saved upright at JPEG quality 95. `seg_masks/` are 8-bit PNGs, pixel = class id; 255 (untagged) never
  appears, since such frames cannot be accepted.
- **Area seams (D45).** Bite 7 compares area classes on the whole frame against tiles and the lead logs the pick.
- **Add a missed object (D46).** A click or box runs SAM 3's point / box prompt on that frame through the job
  module. If one add takes more than 20 s (model load ~11–17 s, S4 logs), the builder keeps the worker loaded
  while the Review page is open (ends after 10 min idle) and says so in its PR.
- Review state (as-built, bite 1): `mask_id` is an integer unique in its frame file, never reused
  (`next_mask_id`); files from before S5 get ids in file order when read (reading never writes). `app/review/state.py`
  lays `mask_review` over `sam_raw` (`overlay`) and applies the overlap rules (`final`, `class_map`). A mask is
  reviewed after any action on it or when its frame is accepted; the SAM worker passes the reviewed ids to
  `results.write_frame`, which keeps them. A deleted mask is never shown but still wins rule 1 against unreviewed
  masks of its **own run unit**, so a re-run does not bring it back; it never hides another class's detection
  (QE PR 44). `split_ok` is NULL until marked; only "no" leaves a frame out of COCO. Every action logs the rows it
  changes as they were, and undo restores them (a stack per frame or project).
- Export (as-built, bites 2a + 2b, `app/export/`): `writers.run` builds everything into `export.new/`, runs
  `checks.run_all` on it, and only when every check passes renames `export/` → `export.old/`, `export.new/` →
  `export/` and deletes `export.old/`; a run that finds `export.old/` without `export/` (a crash between the two
  renames) puts it back first. A failed check leaves the new build in `export.failed/` and `export/` unchanged; a
  build error (e.g. an accepted frame that a re-run gave an untagged urchin) raises and keeps the old export.
  COCO outlines: masks → polygons with `contourpy` (marching squares at 0.5; BSD-3-Clause, PyPI metadata of
  1.3.3; `<1.4` because 1.4 needs numpy 2; pycocotools only goes polygon → RLE), Douglas-Peucker at 0.5 px, holes
  dropped (COCO polygons are filled); on 109 real masks IoU vs the mask 0.964–0.997. Category id = class id.
  Metrics counts are the final objects after review and rule 1; cover from the class map. macOS writes a `._<name>`
  file next to every file on the exFAT SSD (`com.apple.provenance`); the checks ignore `._*`.
  D43 date format: `<site>-<yy>-<mm>-<dd>-…` read as year-month-day (QE PR 46 on Nick's footage: 30 of 46 videos
  match, fields 22/24/25, 06–10, 11–29, so not dd-mm-yy; 6 site + date groups); the others use the folder name.
- Review page (as-built, bite 3a): `/p/<name>/labels` (`app/stages/review_labels.py`, `review_labels.html`,
  `static/labelreview.js`), linked from the project page's "Review labels + export" row. It lists the kept frames
  that have results (accepted / to do) and opens them in S2's `viewer.js`, reused with two small hooks: a page
  may take a click on the picture (`window.viewerPick`, image pixels; label review selects the mask there instead
  of zooming), and `viewerZoom(factor)` for the zoom slider; keys typed into a box no longer move frames. The
  server draws the picture (3200 px, never up) from the frame's final masks after review, in four modes (all,
  objects only, areas only, final class map), with the selected mask outlined in white; `at?x=&y=` returns the
  mask under a pixel (objects first, smallest first, then areas). Actions (`act`: class, delete, accept, reopen,
  undo) answer the frame's new view or 400 with the reason, e.g. accept with untagged urchins. The page keeps
  no review state of its own.
- Urchin types (as-built, bite 4a): black urchin is id 10 in group `urchin`. S3's "an id with results keeps its
  name" check is lifted (D39); "a name with results keeps its id" stays, except when that id is in the file under
  another name. A run unit's key is its name (group name or class name) and `sam_raw` stores results by that key,
  so every save of `classes.yaml` calls `results.follow_renames`: it works out each saved unit's new key from its
  class ids first (so names may swap or rotate in one save, QE PR 47), never merges two saved units into one, and
  updates the names and `class_ids.json`; nothing re-runs. Builder choice: a type's key is the first letter of its
  name (P, R, B; a clash or X / Z / F gives none), so a renamed type gets its new letter without a new file field.
- Split check, fully checked, totals (as-built, bite 3b): the review panel has "touching urchins separated" yes /
  no / not marked and one "fully checked" box per class (all classes, D41). Running totals = objects per object
  class on the **accepted** frames that go to the detector (split check not "no") and the number of such frames,
  against the 150–200 target, plus the objects on accepted split-"no" frames apart (cover only, QE PR 51); each
  frame's counts are cached in the app process until its `sam_raw` file, its review rows or the class list change.
- Add a missed object (as-built, bite 5a): a job of the kind `sam_add` (not pausable; one click or box per job,
  so it queues behind a Run and never shares the GPU, D32). The worker loads SAM 3 with its click / box head
  (always SAM 3: SAM 3.1 has none of those weights, D10), looks at a square crop around the spot (1008 px, or twice
  the box), and saves the mask under the unit `added` with `added_by_hand`, `reviewed: true` (a re-run never
  replaces it; it wins rule 1 against unreviewed masks, D31) and the job's request id (a resumed job never adds
  it twice). Real SAM on a 4K frame: model load 14.1 s + click 2.0 s = **16.9 s per add**, under D46's 20 s, so
  no worker is kept loaded; the clicked urchin's mask matched SAM's own text mask of it at IoU 0.87.
- Fast tagging (as-built, bite 4b): the frame view lists the urchin types with their keys, which masks are urchins,
  the objects in reading order and each object's zoom rectangle (`tagging.focus`). `Tab` selects the next untagged
  urchin and zooms the viewer onto it (`viewerFocus`, a third opt-in hook in `viewer.js`); a type key (P / R / B,
  the first letter of each type's name) or a type button tags the selected urchin **and moves on to the next
  untagged one** (builder choice: one key per urchin); "Tag all remaining as <first type>" tags the rest in one
  undo step. A close-up panel shows the frame at full resolution around the selected mask (480 px, outline only,
  so its colour is easy to judge). The panel toggle is the backtick key, so letters stay free for types (QE).
- Export page (as-built, bite 6a): `/p/<name>/export`, linked from the project page and the Review page. Export
  is a job of the kind `export` (`app/export/worker.py`, not pausable: the export is rebuilt from scratch anyway),
  one item per accepted frame; refused with no accepted frame or while one is queued or running. `writers.run` also
  writes `summary.json` (counts, splits, the D43 warning, `ok`, time) next to `checks.json`; the page shows the
  newer of `export/` and `export.failed/`, so a failed export is never hidden behind an older good one, and says
  when `export/` was not replaced. The page reloads itself when the job ends (`live.js` `data-reload-on`).
- Add a missed object on the page (as-built, bite 5b): "Add a missed object" + a class drop-down (object classes)
  turns on add mode for one add: a click, or a dragged box (`viewer.js` box mode: `viewerBoxMode` / `viewerBox`, a
  fourth opt-in hook; without it a drag still pans), goes to `POST /labels/add/<frame>` in frame pixels; the server
  checks the class and the request and queues a `sam_add` job. The page polls `/labels/job/<id>`, then reloads
  the frame and selects the new mask. Esc or the button cancels add mode without closing the viewer.
- Licences, README, CVAT (as-built, bite 6b): `THIRD_PARTY_LICENSES` carries the SAM License word for word from
  the `LICENSE` file of `facebook/sam3` in the Hugging Face cache (byte-identical to `facebook/sam3.1`'s, `cmp`
  2026-11-26) and contourpy's BSD-3-Clause text. D42's CVAT route, checked against CVAT's COCO format page
  (docs.cvat.ai/docs/dataset_management/formats/format-coco/, read 2026-11-26): the COCO 1.0 importer lists
  polygons and masks as supported; its documented route is to create a task with the images and then
  "Upload annotation" → "COCO 1.0" (QE PR 57: the page shows it while creating a task from a COCO dataset). The page does not say how `images[].file_name` is matched or whether extra keys (`checked_classes`,
  `score`, `split`, `seg_mask`, `added_by_hand`) are ignored on import: **not tested end to end** (no CVAT on the
  laptop); the first real CVAT import is the test.
- Tests: synthetic frames and a fake predictor (no torch, weights or real frames); the builder runs real SAM in
  the browser for bites 5 and 7.

### S6 as built (what runs where, on the laptop) — planned in bite 1, 2026-11-27; as built at S6's close

**What is reused** from `ADIN_SPI_OpenMV/ml/` (Nick's earlier work; read 2026-11-27; nothing is written there):

| Earlier piece | Reused as | How it is brought in |
|---|---|---|
| `yolox_urchin/model.py` `build_model` (conv stem) and `RawExport` (three raw head maps, sigmoids baked in); the same code in the gate's `export_candidates.py` | the YOLOX candidate's model definition (bite 2a) | adapted into `app/modeldefs/`; Megvii's YOLOX stays an unmodified checkout at `6ddff48` (D51) |
| `yolox_urchin/export.py`: ONNX (opset 13, classic exporter) → `onnx2tf -oiqt` with a calibration file → `*_full_integer_quant.tflite`; pre-seeding onnx2tf's sample-data file | the 8-bit step of the `convert` job (bite 3a) | adapted into `app/fit/`; the DUO calibration frames are not reused (D55) |
| `compile_model.sh`: the two compilers' arguments, run through OpenMV's `tools/modelc.py` in the `firmware-builder` container | the N6 compiler step (bite 3b), with the SDK, the OpenMV tree and the input mounted read-only | the command is rebuilt in `app/fit/`; the script itself is not called |
| the Vela arguments in `compile_model.sh` and OpenMV's `tools/vela.ini` | the AE3 compiler step (bite 3b), run natively (D52) | same arguments; `vela.ini` read from the OpenMV tree |
| `compile_gate_report.md`'s method: untrained model, placement from the compilers' own reports (Vela's summary CSV and operator counts; ST's `network_generate_report.txt` "Epochs details") | the fit report's fields and parsers (bites 3a, 3b) | the two real reports of the known-good run become parser test fixtures (text only, no weights) |
| `build_romfs_n6.sh` (one model image holding ours and the vendor's models) | S7's load step and bite 4's "stored together" check | read only in S6: the 24 MiB model area (`boards/OPENMV_N6/board_config.h`, `OMV_ROMFS_PART0_LENGTH 0x01800000`) is the limit a file is checked against |

**Flow of one cell** (candidate × camera): build the model untrained in the candidate's tool environment →
8-bit TFLite by its route → the camera's compiler → `fit.json`. The job worker runs in the app's environment (no torch needed)
and starts each step as a child process in the tool environment it needs (D51). Each step's output on disk is
its progress (D33): a step whose output exists is skipped on Resume.

**Folders** (D53):

```
<tools_dir>/                         on the laptop's own disk (D51); never in git
  convert-venv/                      Python 3.11; torch → ONNX → 8-bit TFLite (route onnx2tf); LiteRT (the Pi step)
  vela-5.0.0-venv/                   Python 3.12; Arm Vela 5.0.0 (AE3)
  rfdetr-tflite-venv/                Python 3.12; RF-DETR Nano / Seg Nano, route rfdetr-own (D70)
  rfdetr-plus-tflite-venv/           Python 3.12; RF-DETR Atto / Femto / Pico (PML 1.0), route rfdetr-own (D59, D70)
  mmdet-venv/                        Python 3.11; RTMDet-Ins-tiny, route onnx2tf; mmcv/ops removed (D72)
  rfdetr-venv/ rfdetr-plus-venv/ vela-5.2.0-venv/   older and unused ("Set up the tools" does not build them); left on the laptop
  third_party/YOLOX/                 Megvii's YOLOX checked out at 6ddff48 (the YOLOX and yoloxproto families)
  licences/                          licence texts read before use (ST's); also copied to <data_dir>/fit/licences/
<data_dir>/fit/<arch key>/           untrained candidates: app-wide, no project
<data_dir>/projects/<name>/models/<model id>/    trained models (S8)
  recipe.json                        D54
  checkpoints/  train.jsonl          S8 adds these
  int8/                              model.onnx, model_int8.tflite, int8.json (how it was made), convert.log,
                                     made_with.json (the recipe's export settings and code pin)
  targets/<n6|ae3|pi>/               the compiler's output file, compile.log, the compiler's own report, fit.json
  targets/n6_st41/                   the second N6 compiler (ST Edge AI Core 4.1.0, D71): placement only
```

**Compilers as built** (`convert.COMPILERS`): N6 `app/fit/n6.py`, ST Edge AI Core 4.0.0 from OpenMV SDK 1.6.0
through OpenMV's `tools/modelc.py` in the `firmware-builder` container (D52); AE3 `app/fit/ae3.py`, Arm Vela 5.0.0
native with OpenMV's `vela.ini`; Pi `app/fit/pi.py`, the 8-bit file under LiteRT on the laptop (operators and
size only; speed and memory are S7's); `n6_st41` `app/fit/n6_st41.py`, ST Edge AI Core 4.1.0 native, guarded
(D71), from its own button only.

**8-bit routes** (`modeldefs.INT8_MODULES`): `onnx2tf` = `app/fit/to_int8.py` (the earlier work's route: classic
ONNX export, optional onnxsim, `onnx2tf -oiqt`, seeded noise calibration, D55); `rfdetr-own` = `app/fit/to_int8_rfdetr.py`
(RF-DETR's own export to a SavedModel, then TensorFlow's converter in full-integer mode, D70; network refused).

**Candidates as built** (`modeldefs.candidates()`, 17): detector: YOLOX Nano / Tiny at 256 and 320 px, RF-DETR
Nano at 384 and 256 px, and RF-DETR Atto 380 / Femto 384 / Pico 560 (Roboflow licence, evaluation only, never a
cell's best); segmenter: torchvision LR-ASPP and DeepLabV3 on MobileNetV3-Large, our plain conv net S and M, all
256 px; instance segmenter: RF-DETR-Seg Nano 312, YOLOX Nano / Tiny with prototype masks (our own) and
RTMDet-Ins-tiny, 256 px. Results: DESIGN §Bench results (bites 3b, 2e, 2c-ii, 2f) and Nick's data folder.

`fit.json` (one per model × camera; the "What runs where" page reads only these): `converts` yes / no;
`placement` {npu, hybrid, cpu, total, unit: "epochs" (N6) or "operators" (AE3)}; `failing_layers` [{name, type,
why}]; `file_bytes` and `limit_bytes` with the limit's source; `memory_bytes`; `estimate_ms` marked as the
compiler's estimate; `tool` name and version; `error` (the compiler's message when it does not convert). A failed
conversion writes `fit.json` with `converts: false`; the job itself ends "done".
`made_with` (QE PR 92 nit 1): the worker writes `int8/made_with.json` before the 8-bit step starts and copies it
into every camera's `fit.json`. Results are kept per arch key, and the route and the code pin are not in the key,
so the page compares `made_with` with the candidate's current recipe and marks a result "made with an older
recipe: Run again" when they differ. A result from before the record is compared by its `int8.json`'s `export`;
one with neither is not marked. "Run all" still queues only missing cells; an older result waits for "Run again".
### Planned for S8 (dataset versions and the first detector) — builder's plan 2026-11-27 (TRACKER S8 bite 1); becomes as-built as bites land

```
app/datasets/versions.py   freeze a version from export/ (manifest, hash), list and read versions
app/datasets/splits.py     carry each group's split from the version before; deal new groups (D61)
app/datasets/view.py       what training will see: counts, classes under target, frames left out (bite 2b)
app/datasets/loaders.py    detector samples from a version, honoring "fully checked" and the split check (bite 2b)
app/datasets/outside.py    public sources from the outside-data folder, with their licence records (bite 3)
app/datasets/worker.py     the `freeze` job kind
app/train/worker.py        the `train` job kind: epochs as items, checkpoint + metrics line per epoch (bite 4a)
app/train/yolox.py         the YOLOX trainer behind it (bite 4b; needs S6 bite 1's decisions)
app/web/templates/datasets.html, train.html
```

- **Layout of `datasets/` (D60).** Per project:
  ```
  datasets/images/<sha256>.<jpg|png>   every frame any version uses, stored once under its content hash
  datasets/v<N>/manifest.json          see below; written once, never changed
  datasets/v<N>/detector_coco.json     the export's file with each image's `split` set to the version's
  datasets/v<N>/frame_metrics.csv      the export's file with the `split` column set to the version's
  datasets/v<N>/seg_masks/             copied from export/ (8-bit PNGs + classes.json)
  datasets/v<N>/splits/                train.txt, valid.txt, test.txt (the version's, not the export's)
  ```
  Labels are frozen by copy (they are small). The export's own `split` fields would be wrong from version 2
  on (D61), so the version's copies carry the version's splits and the manifest is the authority.
  "Frames by reference" (spec §Outputs) = the manifest names each frame by its content hash and the file
  lives once in `datasets/images/`, shared by every version that uses it. A reference into `export/images/`
  or `frames/` would not hold: the export is rebuilt from scratch on every Export (D41), a frame rejected
  later moves to `rejected/`, and rotated stills are re-saved (D44). The SSD is exFAT (as-built S5), so hard
  links are not available. Cost: one extra copy of each accepted frame per project, not per version.
  A version is built in `datasets/v<N>.new/` and renamed when complete; a half-built one is removed on the
  next freeze. Nothing in the app rewrites or removes a `v<N>/` folder or a file in `datasets/images/`.
- **`manifest.json`.** `number`, `name` (Nick's words, optional), `created`, `hash`; `export` (the export's
  `summary.json` time and counts); `classes` (the export's `classes.json` list); `files` (sha256 of each
  copied label file); `frames`: one row per frame with `file`, `image` (sha256 + extension), `width`,
  `height`, `source`, `group`, `split`, `split_ok`, `checked_classes`; `groups` (`group`, `split`, `frames`,
  `carried` from which version or `new`); `grouped_by` and the export's split warning; `counts` (objects and
  frames per class and split); `outside` (bite 3: sources with licence, counts and their own content hash);
  `previous` (the version it carried splits from). `hash` = sha256 of the canonical JSON of `classes`,
  `files`, `frames`, `groups` and `outside`: the same content gives the same hash whatever its number, name
  or date, and Freeze says "nothing changed since v<N>" instead of writing an identical version.
- **Freeze is a job** (kind `freeze`, not pausable: it copies files into `v<N>.new/` and starts over if
  stopped). Refused with no export, with an export whose checks did not pass (`summary.json` `ok`), or while
  an export job is queued or running.
- **Splits across versions (D61).** Version 1 takes the export's groups and splits as they are. Later
  versions never ask the export where a frame goes: a frame that was in any earlier version keeps the split
  it had in the newest version that holds it (so a frame left out of one version and back in the next is not
  dealt again); a group (site + dive date, or video when the export had to fall back, D43) that was in an
  earlier version keeps its split the same way, and its new frames join it. "The same frame" is the same
  file name, not the same image hash: a rotated still is re-encoded on every Export (D44), so its bytes can
  change while it is still that frame (QE PR 61). New groups are dealt, largest first, to the split furthest
  below 70 / 20 / 10 counting the frames already placed (the export's rule, started from the carried
  counts). One case the spec does not cover: the export's grouping changes from "video" to "site and dive
  date" once a project has 3 dives, and a dive whose videos sat in different splits becomes one group. Its
  old frames keep their splits (a test frame never moves to train); its new frames go to the most held-out
  split its old frames are in (test before valid before train), and the page lists such groups.
- **Outside data in a version (as-built, bite 3; QE PR 66).** `datasets/v<N>/outside/<key>.jsonl` holds one
  row per image of an added public source (path inside `outside_data_dir`, size, split, boxes, size in bytes);
  the manifest entry carries the licence, attribution, counts and the rows file's sha256, which is part of the
  version's hash. The images stay where they are and are frozen by their size in bytes only, not by content
  hash: weaker than D60 gives Nick's own frames, chosen because the folder is tens of GB and its archives are
  never modified; the entry says so (`frozen_by`). Sources and their records: `app/datasets/outside.py`,
  `THIRD_PARTY_LICENSES` "Outside data" (D63).
- **Training reads a version, never the export** (spec stage 7): the loaders take `datasets/v<N>/` and
  `datasets/images/` and check each image's hash on first use.
- **What training adds to S6 bite 1's decisions** (package location, `models/` layout, recipe: the S6
  builder's calls, now Lead calls D51, D53 and D54; nothing here changes them). S8 uses that layout's names as they
  are: a trained model is `projects/<name>/models/m<number>-<arch key>/` with `recipe.json`, `checkpoints/`
  and `train.jsonl`. What S8 puts in them: `recipe.json` → `train` holds the dataset version and its hash,
  classes, tiling, epochs, augmentation preset, seed and the starting weights with their licence record
  (D54), and the train job appends one `recorded` entry per start or resume (time, where it continued from,
  code commit, library versions, device, limits); `checkpoints/last.*` is where Resume continues (model,
  optimizer, EMA, epoch and step: the earlier trainer's dict plus the step) next to the best one by
  validation; `train.jsonl` has one line per finished epoch; `val_frames/` (new, S8) holds a few drawn
  validation frames per epoch for the Train page. Bite 4a builds the job kind with a fake trainer against
  exactly these files, so 4b only swaps the trainer in.

**As built (S8, 2026-11-27; PRs 63–67, 69, 71, 72, 84, 86, 87, 90).** The plan above holds; what was added or
came out differently:

- **Files.** As listed, plus `app/train/job.py` (trainers and model types the page offers, the recipe from
  the form), `app/train/models.py` (the `models/` folder: ids, recipe, metrics), `app/train/starting.py`
  (starting weights as a checked, recorded choice), `app/train/samples.py` (frame → training canvas),
  `app/train/yolox_mps.py` (the earlier work's three run-time fixes), `app/web/datasets_pages.py`,
  `app/web/train_pages.py`, `static/train.js`.
- **Which frames a detector run uses (D66).** The loader does what the plan says per class. On top of it,
  one function, `loaders.run_frames`, sorts a split's frames into fully checked ones (every class of the run
  fully checked: they train in full and are the only ones validated on) and boxes-only ones (only some
  checked: they train on their labeled boxes, never as "nothing here"). The trainer, the Train page's check
  before Run and the Datasets page's "what training will see" all call it, so the page's counts are the
  trainer's. The page builds each version's view once per process (`view.cached_view`, QE PR 65). The key is the
  version, its manifest hash, the detector file's size and time, and the class pick, so a version edited by hand
  is read again; at most 64 views are kept. In the trainer the boxes-only rule is one small module, `BoxesOnlyBCE`, put in place of YOLOX's
  `bcewithlog_loss`: for a flagged image it zeroes the objectness loss on every anchor without an object. It
  relies on YOLOX's loss calling the objectness loss first, over every anchor, and stops the run with a
  clear error if that is no longer so. A labeled box of a class that is not fully checked on a frame is not
  a target and is painted over in grey. A run with no fully checked training frame is allowed
  with a visible warning (page, job, model); one with no fully checked validation frame is refused with what
  to tick (D66); the Train page shows "N training frames in full + M for their labeled
  boxes only, V validation frames" for the classes ticked when it opened. Only a pre-training run whose
  outside source has no validation images runs without validation: it says so and keeps the last epoch's
  weights as `best.pt`.
- **Shrunk copies of outside images (TRACKER S8).** A pre-training run's samples name a cache folder,
  `<data_dir>/cache/outside_images/` (never the outside folder, which is read-only; shared by all projects; safe to
  delete). `samples._load` reads the smallest stored copy at least as large as the size asked for; with none it
  decodes the original and stores a JPEG copy (quality 95) at twice that size, unless that would be the original's
  own size. A copy is named by the original's path, byte size and modification time, so a changed original gets new
  copies; whole files only (written under a temporary name). Measured on 64 Urchinbot photos (§Bench results).
  QE PR 120's four points:
  - Each process lists the folder once and keeps an index of the copies; copies it writes are added. A copy another
    process wrote later is not seen until a new process starts, which then reads it.
  - What it costs on disk, measured: the pre-training run's cache held 9,644 copies in 5.2 GB (`du`; §Bench results,
    S8 bite 4b's run). An estimate, not a measurement: QE 10 scaled the 64-photo check (63 copies, 61.2 MB) to about
    10 GB for all 9,872 Urchinbot photos. Copies of an original that has since changed are never removed: they keep
    the old key and are simply not read. Delete the folder to reclaim the space.
  - Pixels: the load that makes a copy (cold) returns the original's own decoded pixels, and later loads return the
    copy's (a JPEG at quality 95, then resized). So an image's first epoch differs slightly from later ones, by about
    JPEG noise (the cache test's mean difference is under 3 of 255). D90's validation reads the copies too.
  - A copy that cannot be read, or a write that fails (e.g. a full disk), never ends the run. The original is read
    instead, with one line in the job's log. An unreadable copy is removed and made again from the original; if it
    cannot be removed, that process never uses it again (QE 14, PR 187). After a failed write, that process writes no
    more copies.
- **Train job (bite 4a).** `python -m app.train.worker`: one item per epoch; the metrics line is written
  first, then the checkpoint, and on every start `train.jsonl` is cut back to the epochs before the
  checkpoint's, so a crash between the two writes repeats a line instead of losing or doubling it. Pause
  saves mid-epoch (`last.pt` holds epoch, step and the epoch's loss sums so far). Each start appends one
  `recorded` entry to `recipe.json`: time, where it continued from, code commit and whether files differ
  from it, Python, platform, limits, and the trainer's own record (device, the device check, batch, steps
  per epoch, frames used and left out, library versions, YOLOX's commit, `start_used`, `outside_used`).
- **Samples (bite 4b).** numpy, Pillow and scipy only (no OpenCV in the sample path): scale so the median
  box is 24–64 px, a canvas-sized crop aimed at a box (15 % anywhere), flip, HSV jitter, blur and haze on
  their own random streams. Presets: "standard + blur + haze" (default), "standard", "none". A recipe records
  the preset by name (`train.augment`) and by a stable key (`train.augment_key`: `standard_blur_haze`, `standard`,
  `none`; QE PR 71). A box left under 8 px on a side after the crop (cut by the edge, or small) is no target, and
  its part on the canvas becomes an ignore region, painted grey by the trainer. Before, it was dropped, and its
  pixels taught "nothing here" (QE PR 71). Order and
  augmentation are fixed by (seed, epoch, index), which is what lets a paused run end with the same weights
  as an unpaused one (tested on the CPU).
- **Mosaic (TRACKER S8).** A recipe option, `train.mosaic` (a chance from 0 to 1, default 0: off until measured), with
  `train.mosaic_off_last` = 10 (the earlier v2 recipe's no-aug tail), both recorded in recipe.json. A recipe from
  before it has neither key, and the trainer reads that as off.
  - Reused: `samples._mosaic` is the earlier `CorpusDataset._mosaic` (ADIN_SPI_OpenMV `ml/yolox_urchin/data.py`
    :135-182 @ 994b8c2). That is four band-scaled frames on a 2C × 2C grey board around a centre drawn from
    0.6-1.4 C, then one C crop aimed at a box (15 % at the centre). Box sizes are kept, so the 24-64 px band holds.
    v2 ran it at 0.75; STAGE1.md credits mosaic, schedule and EMA together with +0.081 mAP50 over v1.
  - Changed from the earlier code:
    - each box is cut to the part of its frame that was pasted (the earlier code kept whole boxes, which could label
      a neighbour's pixels);
    - it has its own random stream, so a recipe without mosaic gives exactly the canvases it gave before (checked
      against main's `make` on 320 synthetic cases);
    - a mosaic's other three frames are drawn only from frames of the same kind: fully checked with fully checked,
      labeled-boxes-only with labeled-boxes-only (D66). One canvas is then never half allowed to teach "nothing
      here".
  - Ignore regions are kept whole, which only greys out more. Flip, colour, blur and haze follow as for one frame.
  - YOLOX types only: the Train page has a "Mosaic" field, and RF-DETR refuses it. Validation never uses it. Whether
    it helps here is not measured: it stays off until a run with it is compared with one without (S9).
- **Trainer (bite 4b).** YOLOX-Nano or -Tiny from `app/modeldefs/yolox.py` (S6's definition, D54), 256 or
  320 px, batch 32, the earlier loop's numbers (table below). Different from the earlier loop: warm-up is at
  least 300 steps and at most a third of the run, where the earlier rule was 3 epochs; this is a guess for
  small datasets, **not measured** (QE PR 72). A loss that is not a number stops the job with what to do.
  After each epoch the EMA weights are checked on fixed validation crops at the training scale (recall and
  precision at IoU 0.5, score 0.3, all classes together): a progress signal, not S9's evaluation on tiled
  test frames. `checkpoints/best.pt` keeps the EMA weights of the epoch with the highest recall + precision.
  `val_frames/` holds the first four validation crops with labels (white) and predictions (yellow), redrawn
  each epoch. Device: D65.
- **Pre-training and starting from it (bite 3's second half, PR 90).** "Train on: the version's outside
  data" makes an ordinary model in `models/` whose recipe says `train.data: "outside"`: it reads every
  outside source of the version (`outside.samples`; train and valid splits, never test), learns one class,
  "urchin", and records the sources in `outside_used`. The outside folder's path goes into the job file only
  for such a run. A finished model with `outside_used` is offered under "pre-trained here"; a run that picks
  it must be the same family, size and first layer. At that run's first start the trainer loads the EMA
  weights of the model's `checkpoints/best.pt` into every tensor of the same name and shape, except the six
  class-score tensors (`head.cls_preds.*`) unless the two models' class lists are the same, and records what
  it loaded (`start_loaded`). What is frozen of outside data: the rows file (images, sizes, boxes) by its
  sha256 in the manifest, checked at every start of such a run; each image only by its size in bytes (the
  first training and validation image are checked). The run record carries each source's key, licence and
  attribution text (QE PR 90, S8): `outside_used` and a pre-trained start's `start.sources` each hold
  {key, licence, attribution}, and a start's sources include its parent's start's, so the whole chain is
  carried. The text comes from `outside.SOURCES` (`attribution`), which must equal THIRD_PARTY_LICENSES
  "Attribution to carry" for that source (a test checks it). Its parts are in the source's own capture file
  (`attribution_source`: for Urchinbot, ADIN_SPI_OpenMV `ml/urchin_data/licenses/urchinbot.md`: title, DOI,
  licence id). A source without it is refused, so a model can never carry only a key and licence. The model
  list (Data column) and the Train page's model record show "Outside data, <key> (<licence>): <attribution>".
  A model trained before this, without stored text, shows the same text, taken from SOURCES. Published weights are still not loaded by anything (D62). Cost seen: about 3 s per step of 32 on Urchinbot (decoding
  12-megapixel JPEGs), 13 min per epoch.
- **Train page (bite 5).** New-run form from `train_job.MODEL_TYPES` (each type's sizes, presets, defaults
  and "why" texts; the fields follow the type picked), Run as a job with Start at / Stop by and Keep laptop
  awake, one training job per project at a time, one small chart per metric polled every 3 s, the
  validation frames under them, time left from the job module (D35), the model list. **Estimate** follows
  D35: a `train` job with `estimate` set runs the form's recipe from `models/.estimate/` (not a model: no
  number, not listed), times 5 steps after 1 warm-up step and one validation pass through the trainer's
  `estimate()`, and writes `models/.estimate/estimate.json`; the page shows the time for the whole run (its epochs plus
  one start) with the settings it was made for, and the form starts from those settings. An estimate
  answers Pause by stopping without a result. It is a lower bound when the laptop does other work (seen:
  582 s estimated, 847 s taken with test suites running beside it).
- **Dependencies added:** loguru, tabulate and opencv-python-headless (< 4.12: OpenCV 5 needs numpy 2),
  because importing Megvii's YOLOX needs them; licences in `pyproject.toml` and `THIRD_PARTY_LICENSES`.

**Reuse from the earlier YOLOX work** (`ADIN_SPI_OpenMV` @ `994b8c2`, `ml/yolox_urchin/`, read 2026-11-27;
read only, nothing is imported from that repo: pieces are adapted into `app/train/` with a note in each file).

| Earlier file | What it is | Reused in S8 |
|---|---|---|
| `train.py` | the loop: SGD + Nesterov, peak lr 0.01 / 64 × batch, 3-epoch linear warm-up (at most 1500 steps), cosine decay to 5 %, EMA with ramped decay (fixed decay scored 0.478 against 0.573, its own note), BatchNorm eps 1e-3 / momentum 0.03, mosaic off for the last 10 epochs, checkpoint dict `{model, opt, ema, epoch}`, resume, run record (config, git sha, corpus hash) | **Adapted** (4b): same loop and numbers as the known-good start (value 5). Changed: SIGTERM stop → the job module's `pause` on stdin; `~/nereus_ml/runs` → the model's folder; one class → the run's class list; one `@@` metrics line and checkpoint per epoch |
| `model.py` | `build_model` (YOLOX-Nano / -Tiny from YOLOX's own `exp`, Focus stem swapped for a stride-2 conv, the variant that compiled for both NPUs), three run-time patches for the Apple GPU (legacy `.type()` casts), `RawExport`, `decode_raw` | **Shared with S6** bite 2a (the detector's model definition is the S6 builder's); the trainer calls that definition. The Apple GPU patches are training-only and move to `app/train/` |
| `data.py` | samples: scale so the median box lands in the 24–64 px band, box-aware crop to a 256 px canvas (15 % random), mosaic, flip, HSV, Gaussian blur on its own random stream so turning blur on never moves a box; boxes under 8 px dropped | **Adapted** (4b) as the recipe's tiling and augmentation. Uses OpenCV, which the app does not depend on: 4b first tries Pillow / numpy / scipy (already dependencies) and adds OpenCV only with its licence read. **New:** haze (TRACKER 4b asks for it; the earlier file left haze out on purpose: "measured harmless to tiny", hurt only Nano) |
| `test_data_aug.py` | boxes unchanged by blur, same seed → same sample, evaluation never blurs | **Adapted** as tests (4b), on synthetic images |
| `train_ctl.py`, the LaunchAgent in `README.md` | its own control page, SIGSTOP pause, night schedule | **Not reused**: `app/jobctl` does all of it (D4, D32–D38) |
| `export.py`, `decode_np.py`, `eval_rung_a.py` | 8-bit export and compiles; numpy decode + NMS; COCOeval scoring | Not S8: S6 (convert) and S9 (evaluate) |
| `train_species.py`, `stage2_autobox.py`, `harvest_crops.py`, `hil_stills.py`, `plot_curves.py` | the two-stage species head and rig tools | Not reused: Build 2 trains the urchin types as detector classes |
| `~/nereus_ml/datasets/corpus_v1/` and the runs' weights | Urchinbot + DUO + RF100 corpus; stage-1 weights trained on it | **Not used** (spec, Nick 2026-11-27: no DUO, no DUO-trained weights); bite 3 builds its own view of the allowed sources |

Licences for S8, read at the source 2026-11-27 (texts and details in `THIRD_PARTY_LICENSES`):
YOLOX code Apache-2.0 (`Megvii-BaseDetection/YOLOX` `LICENSE` at `6ddff48`, the head of `main`; GitHub's
licence API says Apache-2.0; the local checkout `~/nereus_ml/third_party/YOLOX` is the same commit and its
`LICENSE` has the same sha256). YOLOX's published COCO weights: the repository has no separate licence
statement for them; they are release files of that repository, trained on COCO, whose terms put the
annotations under CC BY 4.0 and leave the images under Flickr's terms (`cocodataset.github.io`
`dataset/termsofuse.htm`, the file the site's Terms of Use tab loads, read from its GitHub repository). So the weights' licence is **not verified as
permissive**: S8 offers "from scratch" and "pre-trained on the allowed sources" only (Lead call D62).

### Planned for S9 (evaluate, model list, compare; detectors) — Build 2 lead 2's plan, 2026-11-27 (CLAUDE.md rule 7); becomes as-built as bites land

**What is reused:** `app/train/yolox.py`'s `decode` (raw maps → boxes after NMS per class), `box_iou` and `_draw`
(ground truth white, predictions yellow); `app/datasets/loaders.py` for the version's test frames and the
"fully checked" rule (D64, D66); pycocotools (already a dependency for S5's checks) for mAP50, as the earlier
work scored with `COCOeval` (`ADIN_SPI_OpenMV/ml/yolox_urchin/eval_rung_a.py`, read 2026-11-27); that work's
numpy decode (`decode_np.py`) is S11's, for the 8-bit files; S2's large viewer (`static/viewer.js`) for frames.

```
app/evaluate/run.py        the `evaluate` job kind: one model × one test set → eval/<key>/ (D90)
app/train/tiles.py         the recipe's tiling (shared with the trainer's validation), NMS across seams (D90)
app/evaluate/metrics.py    counts, precision / recall, mAP50, small objects, largest object, intervals (D91, D92)
app/evaluate/compare.py    which evals can be compared, the rank rule, the leak check (D93)
app/web/models_pages.py    /models (list, notes, archive) and /compare; templates models.html, compare.html
<project>/models/<model id>/eval/<version>-<test hash>/
  eval.json                model file and its sha256, version, test-set hash, recipe tiling, threshold, code, time
  predictions.jsonl        one line per test frame: boxes, scores, classes (native pixels)
  metrics.json             every figure with the frames and objects behind it and its interval
<project>/models/<model id>/notes.txt, state.json   Nick's notes; {"archived": bool}
```

**As built, bite 1** (`app/evaluate/run.py`, `worker.py`, `yolox.py`): the tiling is `app/train/tiles.py`, shared with
the trainer's validation (not a second `app/evaluate/tiles.py`), plus a numpy NMS (`tiles.nms`) for the seams. Job kind
`evaluate`, item "frame". `params` refuses a model without `best.pt` (the Train page's reason), a pre-training model
(one class, "urchin", none of the project's), a trainer with no predictor, a test split with no frame fully checked
for every class of the run, and a test set already evaluated. The test set's hash covers its frames (file and sha256)
and the class ids. The eval factor and overlap come from the recipe, or for an older model are worked out from its
version's training split the same way (`scale_for`, recorded as the source). The worker re-checks the hash, scores
frame by frame (Pause between frames, Resume skips frames on disk), keeps every box down to score 0.01 for mAP50
(D91), and writes `eval.json` last (weights' sha256, scale and its source, overlap and whether capped, threshold 0.3,
floor, NMS IoU, device, code). The YOLOX predictor loads best.pt's EMA weights into S6's model and uses the
trainer's `decode`. No page yet: bite 3's model list starts the job. On every start the worker cuts `predictions.jsonl` back to its whole lines, one
per frame (`run.trim`), and before `eval.json` it checks that every test frame is there exactly once, else the job
ends as an error (QE PR 121). The weights' sha256 is recorded at the first start (`weights.sha256`); a Resume after
`best.pt` changed is refused. Boxes are clipped to the frame.

**As built, bite 2a** (`app/evaluate/metrics.py`): the worker writes `metrics.json` (per class id: every D91 figure as
`{"value", "frames", "objects"}`) before `eval.json`. Matching is one function for every figure: predictions in score
order each take the unmatched true box of the same class with the highest IoU ≥ 0.5 (as COCOeval does); small-object
recall uses the same matches, on true boxes whose shorter side × the eval factor is under 32 px; a frame with true
objects and no prediction counts its largest-box error as minus the true share. AP50 is COCO's 101-point interpolated
AP over every saved score, equal to pycocotools' COCOeval (IoU 0.5, one area range, 100 detections) to 1e-6 on a
hand-made case.

**As built, bite 2b** (`app/evaluate/metrics.py`; D92): every figure carries `"interval"` (95 %). Wilson for the
frame shares (within ±20 %, the strict share, empty frames with a prediction), equal to scipy's
`binomtest(...).proportion_ci(method="wilson")` to 1e-6. A seeded bootstrap (1,000 draws, seed 0, percentiles 2.5 and
97.5) for precision, recall, AP50 and mean count error, and also (builder's reading of "every figure shows ... a 95 %
interval") for mean absolute count error, small-object recall and largest-box % error; `passed_by_one_rule` is a
count, with no interval. The draws are made once per eval and shared by every class and figure, so bite 5's paired
comparison can reuse `metrics.draws`. Groups are the version manifest's D43 groups of the test frames
(`run.test_groups`); a version split by video has none (its groups are videos, not dives). From 5 groups the draws
resample whole groups; below that they resample frames and `metrics.json`'s `intervals.note` says the intervals
speak for those dives only. The rank floor is per class (`rank_floor: {"ok", "why"}`): at least 10 test frames and
30 true objects of the class; the paired rule is bite 5's. On 600 synthetic frames × 2 classes the intervals take
about 5 s, once per eval.
D92a: a zero-width bootstrap interval is replaced by Wilson on the objects (recall, small-object recall) or the
predictions (precision), with `interval_note` on the figure; AP50 and the means keep it, with the note
"bootstrap gave no spread" (`metrics._collapsed`).

**As built, bite 3** (`app/evaluate/frames.py`, `app/web/models_pages.py`, `eval_frames.html`): the model list links
every finished eval ("Test frames, worst first") to `/p/<name>/models/<id>/eval/<key>`: one row per test frame with,
per class, true / predicted / found at the eval's threshold (`metrics.match`, IoU 0.5, so the counts add up to
`metrics.json`'s precision and recall), plus missed true boxes and false predictions. Clicking a frame opens S2's large
viewer (`static/viewer.js`, reused as the Labeling page uses it, with an overlay `src` per frame); the arrow keys move
in the page's order. The overlay is drawn on the version's exported image (upright, D27), up to 3,200 px wide: true
boxes white when found, red when missed; predictions yellow when they found a true box, cyan when false; predictions
under the threshold are not drawn. **Builder's reading of "sorted by worst error"** (TRACKER bite 3): the default order
is the summed |predicted - true| over the classes (D91's count error, the bake-off figure), ties by missed + false
boxes; the page also offers "most missed + false boxes first" and "by file name". The page reads the eval's files and
the version's test split and writes nothing; a key that `run.params` could not have made is refused before any path is
built, and an eval whose test split was changed by hand since says so instead of drawing boxes on other frames.

**As built, bite 7a** (D96; `app/evaluate/run.py`, `worker.py`, `metrics.py`): `params(..., sensor_width=W)` makes
an evaluate job at a simulated sensor width. The widths a test set can show are `SENSOR_WIDTHS` (1280, 1920, 2560,
3840) up to its widest frame, plus that frame's own width when it is wider than 3840 (`sensor_widths`); a wider W is
refused, as upsampling is not a smaller sensor. Each frame is resampled to W px across (never enlarged:
`sensor_factor` = min(1, W / frame width)) and tiled at those native pixels on the recipe's canvas, in place of
D90's eval factor. The overlap is D90's rule at that scale: the training split's largest box, each at its own frame's
factor for W, plus the edge margin, at most half a canvas. The eval is keyed `v<version>-<test hash>-w<W>`, beside
the plain one, never overwritten. `eval.json` adds `sensor_width`, `frames_at_native` (frames already narrower than W)
and `tiles` (the sum over the frames). `metrics.json` keeps every D91 figure (small objects use each frame's own
factor) and adds `by_size`: per class, recall at the threshold in bins of the true box's shorter side in px at W.
**Builder's reading of "bins from the labels' own box sizes"** (TRACKER bite 7): the quartiles of the class's own
true boxes at W (one bin under 8 objects). When the test frames share one source width, every box is scaled
alike, so each bin holds the same objects at every width and the bin's px range shows how small they became; with
mixed source widths a frame narrower than W keeps its pixels, so its boxes can move between bins (QE PR 141). Each bin has a Wilson interval
on its objects, with a note that objects of one frame are not independent. No page yet: the combined view (bite 7b)
starts the jobs and reads them.

**As built, bite 7b** (D96, D99; `app/evaluate/combined.py`, `/p/<name>/sizes` in `app/web/models_pages.py`,
`sizes.html`): one table per class, a row per finished, not stale sensor-width eval (key `-w<W>`) of a model that is
not archived: its tile (the trained canvas), W, tiles per frame (eval.json's tiles / frames), the share within ±20 %
with its Wilson interval and frames, ms per frame on the Pi, N6 and AE3 (tiles per frame × ms per tile, D99, with the
method, the run count and any other methods timed), and recall by urchin size (bite 7a's bins). Rows sort by the share,
best first, ties by the fastest frame on any board; nothing passes or fails. Below, each model's widths not yet
evaluated (bite 7a's `sensor_widths` on its test set) with an Evaluate button: the models page's Evaluate route takes
`sensor_width` and returns to the view. A model whose test frames are all narrower than 1280 px gets no width, and the
view says so. A model's speed key is its recipe's arch key without the class count, or its id without "m<n>-" when the
recipe cannot give one. Reads files only. D83i (after this bite): only runs of the plain timing script count; per-stage,
free-first and probe runs are listed in the cell as diagnostics, and D99 (2)'s per-stage fallback is gone.

Status in the model list comes from the files, not a stored field: trained (`checkpoints/best.pt`) →
evaluated (an `eval/`) → converted (`int8/` and a `targets/*/fit.json`) → bench tested (a bench run that
names the model) → picked (S11).

**As built, bite 4** (`app/evaluate/listing.py`, `app/web/models_pages.py`, `models.html`): `/p/<name>/models` lists every
model newest first: kind · type · size and input, dataset version (or "outside data" for pre-training) and classes,
the date of its first start (`recorded[0].at`), the latest plain eval's scores per class (recall, precision, AP50,
within ±20 %), `best.pt`'s size, and the status above. Converted = `int8/model_int8.tflite` and a
`targets/*/fit.json`; bench tested = a bench run with `fake` false and outcome "done" whose models include a file
inside the model's folder (a fake-unit run does not count). **Stale (QE PR 121):** each eval's `weights_sha256` is
compared with `best.pt`'s sha256 on every page load; a test set none of whose evals scored today's weights is
called out. **Builder's call:** Evaluate on such a test set makes a new eval keyed `<key>-b<first 8 hex of best.pt's
sha256>` beside the stale one (run.params; the worker accepts that suffix), since evals are never overwritten and
the stale one stays for comparison. Notes: `notes.txt`, at most 2,000 characters. Archive: `state.json`
`{"archived": bool}`; an archived model is hidden unless "Show them" is chosen, and no file is removed. Evaluate
starts bite 1's job (refused with `params`' reason; one evaluation per project at a time); the page shows its job
panel. Linked from the project page and the Train page.

**As built, bite 5a** (`app/evaluate/compare.py`; D92, D93; no page yet, bite 5c): a **test set** is an eval's key
without its `-b<sha>` suffix (version, the test frames' hash, and `-w<W>` for a simulated sensor), so every eval keyed
by it scored the same frames. A model's eval on a set is its newest one that scored today's `best.pt`, else its newest,
marked stale. Candidates are the model list's rows that are not archived and not pre-training. `compare(folder, key,
ids)` gives per model its eval (or none: bite 5b's "Evaluate on this test set"), its `metrics.json` figures and its
leak flag; the differences; and the paired rule over the models that have an eval there. **Paired rule (D92):** the
eval's own draws (`metrics.draws` on the test frames, seed 0, groups from 5 site-and-date groups), each model's
per-frame stats (`metrics._stats`) and figures per draw (`metrics._values` plus the three frame shares), the
difference A - B per draw, its 2.5 and 97.5 percentiles; a verdict only when that interval excludes 0 and the class
has 10 test frames and 30 true objects; otherwise "no difference this test set can show" with the interval or the
floor as the reason. A class is compared only between models scored on it. **Builder's readings:** (1) the ranked
figures and their direction: higher is better for within ±20 % (both), precision, recall, AP50, small-object recall;
lower for empty frames with a prediction, mean |count error| and largest-box % error; the signed mean count error is
shown, not ranked (over- and under-counting by as much are equally wrong); (2) a figure is judged only when at least
95 % of the draws give it for both models; (3) **D93's "training frames"** are the model's version's train **and
valid** splits (valid picks `best.pt`), by file name (D61's identity); pre-training on outside data has none;
(4) **differences** are every `arch.*` and `train.*` recipe setting (dataset version and classes included) whose value
is not the same for all the picked models; `recorded` (times, host) is left out. Reads files only; about 2 s for two
models on 12 frames; the cost grows with frames × classes × models (D92's 1,000 draws each).

**As built, bite 5b** (`app/evaluate/run.py`, `worker.py`; D93's "Evaluate on this test set"): `params(...,
test_set=<key>)` scores a model on a test set that another model was evaluated on, e.g. of another dataset version.
The set's class ids come from any eval keyed by it (`run.set_classes`); its frames are its version's test split
fully checked for those classes, re-hashed and refused when the split was changed by hand. The model is scored on
the set's classes that it has (`scored_class_ids`), at its own eval scale (D90, `scale_for`) or at the set's sensor
width (`-w<W>`); the eval is keyed by the set's key, so Compare lines it up, and the stale and `-b<sha>` rules are
unchanged. `eval.json`'s `class_ids` stay the set's (they key its frames), with `model_class_ids` and
`scored_class_ids` beside them when they differ; `metrics.json` holds the scored classes only, and the per-frame view
draws those only. When the set's classes are the model's own, the job is a plain eval of that version (no extra
fields). Refused, with the reason: a key that is not a test set, a set no model was evaluated on, a model with none
of the set's classes. The model list's Evaluate route takes `test_set` (the page is 5c).
QE PR 173: such an eval sits in the same `eval/` folder, so `listing.evals` marks `own` (eval.json's version is
the model's and it has no `model_class_ids`); the model list's headline score, its stale line and the combined
view's `-w` rows read own evals only. A sensor width given beside `test_set` that is not the set's is refused (the
width is part of the set).

**As built, bite 5c** (`app/web/models_pages.py` `/p/<name>/compare`, `compare.html`; `compare.side_by_side`, `chart`,
`frame_image`): linked from the model list. A test set picker (the set with most models first) and a checkbox per
candidate; by default the first set and every model evaluated on it. Above the tables: the test set (version,
frames, classes, the draws' note when the intervals speak for those dives only), a red line per model that trained on
frames of the set (D93), "Evaluate on this test set" per model with no eval there (bite 5b's job; the route returns
to the same comparison) and the differences table (bite 5a). Per class: one table, a row per model (flags "stale",
"trained on test frames"), a column per figure with value, 95 % interval, frames and objects and D92a's note; one
inline SVG chart per figure (dot and interval line per model; shares on 0-1, others from their smallest to largest
end with 0 included, no internet assets); and every pair's verdict per ranked figure with its reason. **The same
frames side by side:** bite 3's per-frame rows for each model, the frames where the models' summed |count errors|
spread most first (builder's reading of "the same frames side by side"), then the most missed + false boxes; a click
opens S2's large viewer on one picture holding each model's overlay (bite 3's colours) under its id
(`/p/<name>/compare/frame/<file>?key=&m=<id>:<eval key>`, each eval checked to be of that set). Found on the way: the
model list and the combined view never loaded `live.js`, so their job box did not follow an evaluation; all three
pages load it now. A stale eval on the set (it scored older weights) gets "Evaluate again on this test set", which posts the set's key (QE PR 173 nit). The side by side counts only the classes every compared model scored (`compare.shared_classes`; an eval on another model's test set scores only the set's classes it has) and names the ones left out (QE PR 175 nit).


**As built, bite 6a** (D94; `app/train/rfdetr.py`, `app/train/job.py` `TOOL_ENVS` / `MODEL_TYPES["rfdetr-nano"]`,
`app/jobctl/runner.py`): RF-DETR Nano is a model type on the Train page ("laptop reference"; 256 or 384 px, from
scratch only). Its worker runs on the python of RF-DETR's tool environment (`rfdetr-tflite-venv`, D51), named by the
train kind's `prepare()` (`python` in the job file; the runner uses it in place of the app's own), because RF-DETR
needs `transformers`; a missing environment is refused on the page before a model is made, with the fix. The
trainer is the YOLOX trainer's loop (samples, order, pause mid-epoch, checkpoints, EMA, best.pt from validated
epochs, D90's validation in tiles) with RF-DETR's own network, loss, optimizer groups (its layer-wise decay, loaded
from `training/param_groups.py` by file: the package's `training/__init__` needs PyTorch Lightning, which that
environment does not have), AdamW 1e-4, clip 0.1 and EMA 0.993 / 100. Two hooks in the YOLOX trainer make that
possible: `LOSS_PARTS` and `_detector()`. Builder's readings: CPU only (on the Apple GPU torch 2.15 aborts inside
RF-DETR's training step, measured 2026-11-29); frames with only some classes checked are left out (a DETR teaches
"nothing here" on every unmatched query, and RF-DETR has no part to switch off as YOLOX's `BoxesOnlyBCE` does);
constant learning rate (RF-DETR's default); an epoch is len(train) // batch steps, so up to 3 frames sit out each
epoch (the order changes per epoch). Partly checked frames: D94a. **Network (QE PR 181):** real frames go through
`rfdetr` and `transformers` in this process, so the trainer refuses every connection and name lookup before either is
imported (the 8-bit step's `to_int8_rfdetr.refuse_network`), forces `HF_HUB_OFFLINE` and `TRANSFORMERS_OFFLINE` to 1,
and counts the attempts in the run record and on every epoch line (`network_attempts`, 0 expected); it starts no child
process (no DataLoader workers, no Lightning). **Disk:** an RF-DETR Nano run keeps about 600 MB of checkpoints
(`last.pt` about 480 MB with the optimizer state, `best.pt` about 120 MB). Measured on the scratch app's synthetic project (84 training frames,
256 px): 2.0 s per step of 4, 43 s per epoch. Not yet: the eval predictor (6b) and published starting weights
(with Nick: D62's COCO-image concern; nothing is downloaded from repo.roboflow.com until he answers).

**As built, bite 6b** (`app/evaluate/rfdetr.py`, `run.PREDICTORS["rfdetr"]`, `run.prepare`): an RF-DETR Nano model is
evaluated as any other (D91's figures, the per-frame view, Compare), on the CPU in its tool environment: `params`
records the trainer, and the evaluate kind's `prepare` names the environment's python when the model's own predictor
is the one asked for (a test's fake predictor stays on the app's python); the Evaluate route refuses a missing
environment with the fix. The predictor uses the trainer's normalisation and RF-DETR's post-processing, scores down to
the job's floor, never the extra logit, and no NMS inside a tile (a DETR gives one box per object; the job merges the
seams as for YOLOX). As the trainer does (QE PR 181), it refuses the network before `rfdetr` is imported and forces both
offline variables; eval.json records `network_attempts` (0).

**As built, D115** (builder 11; `run._outside_params`, `run.outside_frames`, the worker's `outside` branch): Nick, in
lead 6's chat (2026-11-29, 8:50 PM): "Yes, you can test split Urchinbot." A model trained on outside data (one source)
is evaluated on that source's own test split (`outside.split_rows(..., "test")`; Urchinbot: 983 images), one class
(index 0, "urchin"), at the model's own eval scale, with no site-and-date groups (frame bootstrap). Its eval is keyed
`o-<source>-test-<hash of the file names>`, has `version: null` and an `outside` block (key, split, label, the folder)
in eval.json, and is never "own" on the model list, so it never joins a dataset version's test figures; Compare
already leaves outside models out. The model list offers "Evaluate on its source's test split" for such a model and
shows the eval as "Urchinbot test split, not your frames"; the per-frame view reads the same rows and says so. A model
of two outside sources, a sensor width or another model's test set is refused.
### S10 (segmenter and instance segmenter) — as built bite by bite

**As built, bite 1** (S10 builder 7; `app/train/segmenter.py`, `loaders.segmenter_samples`, `plainseg.train_arch`,
`MODEL_TYPES["plainseg-s"/"plainseg-m"]`): the per-pixel segmenter, our plain conv net (D57; the one segmenter that
placed whole on both NPUs in S6's compile table; no segmenter has been timed on a real board yet). It learns from the
version's `seg_masks/` (pixel = export class id, 0 = unknown, D22 / D41): index 0 is **"other"** (unknown and every
class the run does not pick), then the run's classes (objects and areas: the Train page takes area classes for a
segmenter). Frames with split check "no" are kept (they count for cover, D41); frames with none of the run's classes
fully checked are left out. **Partly checked frames** (`PARTLY_CHECKED = "ignore other"`, D114): pixels of an unchecked run class and "other" pixels are left out of the loss;
the checked classes' pixels count; validation uses fully checked frames only. Whole frames, shrunk to the canvas on
their longer side and padded (padding never scored); left-right flip and brightness 0.8-1.2 by (seed, epoch, index);
cross-entropy on the 1/4 scores upsampled to the input; SGD + Nesterov with cosine decay; each validated epoch gives
mean IoU, IoU per class and the share of frames within 10 points of cover per class; best.pt by mean IoU. The
Apple GPU is used after YOLOX's gradient check (limit 0.05; measured 0.0039). Measured on synthetic frames (42
training frames, 64 px, 80 epochs, 17 s on the Apple GPU): mean IoU 0.98, urchin 0.93, kelp 1.0. Each run records what its "other" holds (`other_holds`, D114). Not yet: evaluation and Compare
(S10 bites 2b, 2c).

**As built, bite 2a** (`train_pages.py`, `train.html`, `train.js`, `_frame_counts.html`, `_train_model.html`): the
Train page lists the version's area classes beside its object classes, each marked "(area: segmenter only)" and
greyed out unless the model type is a segmenter (a detector run refuses one on the server too). For a segmenter, the
plan checks its frames from `seg_masks/` (some training frame, a fully checked validation frame) instead of the
detector's boxes; the frame counts (on load and on each tick or model type change) are the segmenter's: fully checked,
partly checked and fully checked validation frames; a note says what "other" holds (D114) and to tick all six packet
classes for the camera; and the model's line says what its run's "other" holds and how many partly checked frames
taught their checked classes only.

**As built, bite 2b** (`app/evaluate/segment.py`; `run.params` and the evaluate worker hand a segmenter to it): the
evaluate job scores a segmenter's best.pt on its version's test frames with every run class fully checked (D114), each
whole frame as it trained. Per class ("other" and the run's, by name): IoU pooled over the frames, mean |cover error|
in percentage points and the share of frames within 10 points, each with D92's bootstrap interval; once per eval, the
mean |error| of the largest object % (D41: the largest connected region of one object class). One `frames.jsonl` line
per scored frame (Pause / Resume skip them), then `metrics.json` and `eval.json` (`kind: segmenter`, what "other"
holds). Builder's reading: the test set's key is `v<version>-<12 hex>` hashed with the class marker -1, so a
segmenter's set is never taken for a detector's of the same frames. The model list shows IoU, cover within 10 and
cover error per class. Not yet (bite 2c): the segmenter on Compare (its sets are left out of Compare until then), its
per-frame view (the link says so), and sensor widths or another model's test set (refused).

**As built, instance segmenter bite 1** (S10 builder 10; `app/train/instance.py`, `samples.py` outlines,
`loaders.detector_samples(..., outlines=True)`, `MODEL_TYPES["yoloxproto-nano-conv"/"yoloxproto-tiny-conv"]`): the
trainer for our own `yoloxproto` (D58) as the train job's trainer `yoloxproto`, a subclass of the YOLOX trainer, so
frames (D66), tiles, augmentation, mosaic, SimOTA, EMA, checkpoints, the box validation (D90) and the Apple GPU check
(D65) are YOLOX's. Each target box brings its COCO outline from the version's `detector_coco.json`; `samples.make`
moves the outline with its box (scale, crop or mosaic paste, flip) and tags each returned box with its outline's key,
with no random draw of its own (a detector's canvases are unchanged; tested). The outline is drawn at the canvas's
pixels and averaged to the prototypes' 1/4 grid (soft targets). Mask loss: per anchor SimOTA matched, BCE of its mask
(coefficients x prototypes) against its box's outline over the box's cells only, mean per box, then over the matched
anchors (YOLACT's cropped loss), weight 1.0 against YOLOX's total (not measured). The matches are read by wrapping
the head's `get_assignments` (after yolox_mps's CPU patch), the coefficients' input by forward hooks on the head's
`reg_convs`; the checkpoint has `yoloxproto.build`'s keys, so the convert job loads it as the candidate.
**Partly checked frames, per object (D121, Lead call, lead 8)**: on a frame with only some run classes fully checked, an object of
a checked class teaches box, class and mask; an object of an unchecked class teaches nothing (grey, as D66); the frame
never teaches "nothing here" (`BoxesOnlyBCE`); validation fully checked frames only. A mask is only ever "this object
against the rest of its own box", so an unlabeled animal nearby is never taught as anything. No outside data (the
public sources hold boxes, no outlines); scratch starts only. **Apple GPU:** picking matched anchors from a permuted
copy of the coefficients gave wrong gradients on the Apple GPU (worst 4.3e3 against the CPU, the run fell back to the
CPU; the losses agreed to 1e-5); indexed in YOLOX's own (B, K, anchors) layout the worst is 5e-4 (the same family of
fault as D65's channels-last batch; tested where an Apple GPU is). Measured on synthetic frames (8 frames of 64 px,
round urchins, CPU, seeded): mean mask IoU of matched anchors on the 1/4 grid 0.63 after 60 epochs, 0.66 after 100,
0.81 after 150. Not yet: mask validation and the evaluate job (mask AP / IoU per object, S9's intervals), Compare;
the Evaluate button refuses it ("no evaluation is built for trainer yoloxproto yet").

**As built, instance segmenter bite 2** (`app/evaluate/instance.py`; `run.PREDICTORS["yoloxproto"]`, the evaluate
worker's `kind: instance`; `instance.Trainer._validate`): masks out of yoloxproto's outputs (coefficients x prototypes
at the 1/4 grid, upsampled bilinear to the canvas, cut to the box, > 0), whole frames in tiles as the detector (D90),
masks pasted at the resized frame's scale, NMS across seams carrying each mask; true outlines drawn at the same scale.
Figures per class at the figures' threshold (D91): **mask AP50** (COCO AP at mask IoU 0.5, predictions down to the
score floor) and **mask IoU per object** (each true object's best mask IoU among its class's predictions at the
threshold, 0 when none: mean and share >= 0.5), with D92's bootstrap; the box figures stay `metrics.figures`'s
(`metrics.json` adds `masks`; `eval.json` `kind: instance`). Each test line keeps the detector's boxes plus
`mask_iou` [[box, true object, IoU > 0]], so the figures can be redone without the model. The trainer's validation adds
`val_mask_ap50` and `val_mask_iou_mean` (means over the run's classes, the same code, no intervals); best.pt is still
picked by the box score (recall + precision), as YOLOX's. Not yet: sensor widths and another model's test set (refused),
the per-frame view and Compare, counts and cover from masks.

**As built, instance segmenter overlays** (`app/evaluate/overlays.py`; Nick, via lead 8, 2026-11-30: "a visual from
each board of what their instance segmentation looks like compared to the test data"): `python -m
app.evaluate.overlays --config <config> <project> <model id> [<eval key>]` draws each test frame of an instance
model's evaluation at its eval scale, true outlines as white edges, predicted masks at the figures' threshold (0.3)
filled yellow with their box, at most 1600 px on the longer side, into `eval/<key>/overlays/<frame>.png`; the same
`instance.found` the figures use. A command, not a page, for now: the laptop's reference pictures for the boards'.

### S11 (trained models on the cameras) — as built bite by bite

**As built, item 1a: a trained model through the convert job** (builder 9, PR 202; `app/fit/trained.py`). A trained
YOLOX detector's `checkpoints/best.pt` (the EMA validation kept) is exported at 192, 256, 320 and 416 px. YOLOX is
fully convolutional, so one set of weights exports at any multiple of 32, and the training size is recorded beside
each export. Each size has its own S6-layout folder, `<project>/models/<model id>/fit/<arch key at that size>/`
(`recipe.json`, `int8/`, `targets/<camera>/fit.json`), so two models with one arch key (m1, m3) never share one. The
Models page's "Fit to cameras" queues the 4 sizes × Pi / N6 / AE3, skipping cells that already have a result or are
waiting.
- **Calibration** (in place of D55's noise for a trained model): `CALIB_TILES` = 100 tiles from 100 training-split
  images, picked with seed 0, one tile from each. Each is cut as the evaluate job cuts a frame (D90: the model's eval
  factor, then tiles of the export size, the overlap worked out for that size). The images come from the trainer's
  own list (`app/train/yolox.outside_samples`), so no valid or test image goes in.
  - `int8/calibration.npy` (uint8 RGB 0-255, as in training) is kept, so the Pi's QDQ file (`to_qdq.py`, D85a) is
    calibrated on the same tiles.
  - `int8/calibration.json` records each tile's image, size in bytes and origin, and the file's sha256.
- `to_int8.load_trained` checks best.pt against the sha256 the job was queued with. `int8.json` and `fit.json` say
  `weights: "trained"`, `model` (id, file, sha256, trained and export px) and `calibration`.
- The fit folder's `recipe.json` has `train.tile` = the export size, `trained_tile`, the eval factor and that size's
  overlap. These are what D116's images stage reads, so a card naming the folder's `int8/model_int8.tflite` cuts
  tiles at the file's own input size.
- Lead call D117 (lead 6): 100 tiles, one per image, seed 0; at another export size the factor stays the trained one
  and only the tile changes; YOLOX detectors on outside data only, a model trained on Nick's frames refused for now.
- Not yet: evaluating the 8-bit files on the laptop, and "what converting cost" on Compare.

**As built, D118 part 1: the activation clamp** (builder 9; `app/modeldefs/yolox.clamp_activations`,
`app/fit/fold_clamp.py`). A trained model's 8-bit step puts an upper clamp after each conv block (YOLOX's BaseConv:
conv, BN, activation; 104 in Nano), each at the 99.9th percentile of that block's outputs on the model's calibration tiles
(the training split; up to 20,000 values per block and tile, seed 0). The clamps are forward hooks, so the ONNX file
carries them, and onnx2tf calibrates on the clamped graph.
- **Folded after the 8-bit conversion.** Each TFLite MINIMUM with a constant is removed; the tensor it clamped takes
  its scale and zero point, so int8 saturation does the clamp. With the ops left in, the N6 ran 334 of 471 epochs in
  software (m1, 256 px); folded, 117 + 2 + 0 of 119 and the AE3's 28.07 ms, as without the clamp. Outputs on the 40
  check tiles were the same (13 of 18 tiles at 0.3 against 12 unfolded). A clamp whose input is also read elsewhere, or
  is a model output, stays (none in Nano).
- int8.json, and fit.json at the top: `clamp` (percentile, layers, bound median and max, `int8/clamp.json` per
  block, folded and left in place).
- m1 (test split, 983 images, AP50 / recall / precision): float 0.605 / 0.671 / 0.384; full int8 min/max 0.030 /
  0.043 / 0.136; full int8 clamped at p99.9 (prototype, unfolded) 0.467 / 0.497 / 0.460; int8 weights with int16
  activations 0.605 / 0.673 / 0.385 (compiles for the AE3 only: 394 operators on the NPU, 29.94 ms estimate; the N6's
  4.0.0 stops with "Oauto did not find valid compile options"; on the laptop's LiteRT 67.1 ms against 2.06 ms). Tighter
  clamps break the float model itself (p99.5: 4 of 18 tiles).
- Known cost: at 192 px the N6 places 2 of m1's Swish layers in float software (6 of 125 epochs); not at 256 to 416.

### Planned for S7 (what runs where, on the boards) — Build 2 lead 2's plan, 2026-11-27 (CLAUDE.md rule 7); becomes as-built as bites land

**What is reused** from `ADIN_SPI_OpenMV` (Nick's earlier work; read 2026-11-27 by a research helper for the lead,
file and line in brackets; each builder re-reads its piece before reuse; nothing is written there):

| Earlier piece | Reused as |
|---|---|
| `ml/build_romfs_n6.sh` (one ROMFS0 image = the board's own `romfs_config.json` + our entries, `mkromfs.py --partition 0`; "the image replaces the whole partition, so it must carry the vendor's models too", :13-15) | the N6 load step (D82) |
| `ml/README.md` :115-157 (N6 DFU `37C5:9206`, alt 3 = ROMFS0, never alt 0; "verify by read-back, not by the 'Download done' message", compare capped at the image length; `mpremote romfs deploy` not used: it would drop the vendor's models) | the N6 load and verify steps (D82) |
| `pi/ae3_flash/README.md` (DFU `37c5:96e3`; partitions "BOOT HP HE ROMFS1 TOC RWFS ROMFS0 RECOVERY"; boot by a read of TOC with `-R`, not `dfu-util -e`) and `docs/SPEC.md` :379-400 of that repo (`/flash` 8,364,032 B; a `/flash` model is copied into the heap, about 4.09 MB free; a truncated file hard-hangs the AE3) | the AE3 load step (D82). The AE3 ROMFS build script is not in that repo: the S7 builder writes it from OpenMV's `mkromfs.py` |
| `ml/deploy_probe.py` :28-38 and `bench/ae3_npu_bench.py` :117-124, 210 (warm-up `predict`, then `time.ticks_us()` around N × `predict`; `gc.mem_free()`) | the camera timing script (D83) |
| `bench/n6_stream_host.py` :781-821 `SerialBoard` (mpremote's `SerialTransport`, raw REPL, `exec_raw_no_follow`, own line reader: `mpremote run` slows on long output) and `pi/hil/hil_board.py` :8-18 (results as JSON lines; "tobytes()+b64 HARD-FAULTS stock N6") | the bench agent's camera link (D81) |
| `pi/field/discover.py` :1-21 (find a camera by asking it, `omv.board_type()`) | how the agent finds the N6 and the AE3 on the Pi's USB (D81) |
| `pi/workbench/power_log.py` (INA3221, 10 Hz) and `power_calc.py` :70-79 (gross = load × time / n; net subtracts the idle 10 s ending 1 s before the window; `PWR_MARK` lines stamped by host time) | the optional power add-on (D86); channels come from the settings file, never guessed (the earlier notes disagree on which channel is the N6) |

Nothing in the earlier work runs a model on the Pi Zero 2W (helper: no LiteRT, ONNX Runtime or ncnn found
outside the Mac training environment), so the Pi runner is new (D85).

**Flow of one timing run** (one test card, one model or set of models, one board): the laptop app's job worker
(job kind `bench`, `app/bench/`) → ssh to the bench Pi → the bench agent (`app/bench/agent/`, copied to the Pi)
→ for a camera: load route (D82) and timing script over USB serial; for the Pi itself: the runtime under test
→ JSON lines back → `bench/<run id>/` on the laptop → the "What runs where" cell shows the measured numbers next
to the compiler's estimate, linked to the run and its card.

**Who touches what** (SPEC constraint 9): builders and QE build and test against the fake board and never set
`[bench]` in a config; only the rig test session runs real cards, through the app's pages, after the bite that
adds a board's route is merged; every change the runner makes on the rig is written to the rig log by the runner
itself (D81). The backup of 2026-11-27 is the restore point (`~/NereusData/urchin_detector_pipeline/rig_backup/2026-11-27/`).

**Several models on one camera, board half:** the "stored together" check (S6 bite 4b) picks the pairs and the
three; the runner then loads them together in one script (N6 and AE3: one ROMFS0 image holding all of them; Pi:
one process) and reads peak memory; if they do not load together it loads, runs and unloads one after the other
in one script and times the whole sequence. The cell's headline: "both at once", "one after the other" or "one
kind only".

**As built, bite 1** (`app/bench/`): `[bench]` is `field_units = [...]` plus one `[bench.units.<name>]` table per unit
(`ssh_host`, `cameras` from `n6` / `ae3`); a unit whose name or ssh host is in `field_units`, or with a bad entry, is
left out with a warning; a `[bench]` with no `field_units`, a bad one, or an unknown key leaves every unit out, and an unknown key in a unit leaves that unit out. Names and hosts are compared with `field_units` case-blind, without `user@` or `:port`, and by the first label of a dotted host too (QE PR 98). The unit `fake` always exists (all three
kinds) and is the only one `open_board` gives a board for until bites 3-5. `Board.load` / `load_several` write the rig
log themselves (before, then after with ok or the error), with the sha256 of each file and the kind's undo; the fake
board's lines carry `"fake": true` and the Rig log page (`/bench/rig-log`) hides them unless asked. A "before" with
no "after" shows as "not finished" in red. The page lists unit names and their boards, never ssh hosts.

**As built, bite 2a** (`app/bench/card.py`, `/bench/cards`): a card is `<data_dir>/bench/cards/<n>.json`, numbered,
written once (`O_EXCL`), never changed; a review is a separate `<n>.review.json` holding the reviewer and the card
file's sha256, so a card edited on disk after its review shows "changed after review" and cannot be run. The writer
cannot review their own card; that compares the typed names only, so it is a guard against slips, not an identity check (QE PR 101 nit 5). Checks at save: unit and board through `Bench.unit` (field units and unlisted units
refused), at least 3 windows, N and cost at least 1, at least one stop rule (D84's defaults and D87's "RESTORE.md
matches the rig log" are prefilled, and that last rule is required on a card for a real unit, at save and again at Run; QE PR 101 nit 1), model files only under the data folder, each with its size and sha256. A model's
name is its candidate folder for S6's files (`fit/<arch key>/int8/model_int8.tflite`), else its path under the data
folder. Frames are fixed by D83 (one seeded synthetic image per model), so the card states them and has no field.

**As built, bite 2b** (`app/bench/run.py`, `worker.py`): job kind `bench`, item "window". Run (`POST
/bench/cards/<n>/run`) is refused unless the card is reviewed and unchanged since its review and its unit is allowed;
the params carry the card's sha256 and a run id `<YYYYmmdd-HHMMSS>-card<n>` (with `-2`, `-3`, ... when that folder
exists: the folder is made at Run, so two Runs in one second never share one; QE PR 105). The worker checks all of that again,
and each model file's sha256 against the card, then writes `card.json` (card + review), opens the board, logs
`board.info()` in `run.json`, loads the models together (`load_several`: one rig-log change), and times window by
window, each model in turn, appending one `timing.jsonl` line per window and model. Pause is taken between windows; a
resumed worker loads the models again (a new rig-log change) and skips the (window, model) pairs on disk. Cancel
ends the worker at once; the lines on disk stay. A `BoardError` ends the job as an error naming the stop rule, what
to do next (`HINTS`) and that finished windows are kept; `run.json` gets `stopped: <rule>`. The card page shows each
run with its job state, and per model the windows timed, the median of the window means (only from 3 windows, D83),
the spread (lowest to highest window mean) and the lowest free memory after load. Fake settings (timings,
failures, delay) are a test-only param, refused for a real unit.

**As built, bite 3a** (the agent, the transports, the Pi board): `app/bench/agent/bench_agent.py` is one file,
standard library only (numpy and the runtime are imported when a model loads), started as `python3
bench_agent.py <folder> --runtime litert|fake`. JSON lines: each request `{"id", "op", ...}` gets exactly one
answer `{"id", "ok": true, ...}` or `{"id", "ok": false, "stop", "error"}`; an unreadable line is answered with
`id: null`. Ops: hello, info, load, time, reset, bye; asked for `n6` or `ae3` it answers `not_built` (bites 4-5).
The laptop copies each model into `<folder>/models/` under its name with anything but letters, digits, `.`, `_`
and `-` replaced by `_` (`file_name`, one rule on both sides); `load` checks the sha256 (a mismatch is
`readback_differs`). `time`: 2 warm-ups, `perf_counter_ns` around each invoke, mean / min / max, `VmHWM` and
`MemAvailable` from `/proc` (None where there is none, as on the laptop); threads fixed at load and returned.
The input is seeded (seed 0): random integers over the input's 8-bit range, or uniform 0-1 for a float input.
`app/bench/transport.py`: `LocalTransport` runs the agent as a child process on the laptop (the fake transport);
`SshTransport` runs `ssh -o BatchMode=yes <alias> python3 urchin_bench/bench_agent.py urchin_bench` and copies with
`scp`, after `ssh -G <alias>`'s hostname has passed the field-unit check (no connection is opened for that). Sixty
seconds of silence is `no_answer` (D84); during a window the agent writes an "alive" line every 5 s, which
restarts the wait (QE PR 108); none follows a window's last inference. One reader thread owns the agent's stdout and
hands over whole lines through a queue (QE PR 119: waiting on the pipe, then reading a buffered stream, lost an answer
that came in the same chunk as an alive line). `time` returns `Board.time`'s fields (free memory as `mem_*`) plus `vm_hwm`. The agent's folder on the Pi is `~/urchin_bench/` (D88). `PiBoard`
(`app/bench/pi_board.py`) is a `Board`: `load` copies through the transport inside the rig-log entry;
`install_agent()` is its own rig change, undone by deleting `~/urchin_bench`.

**As built, bite 3b-i** (QE PR 108's nits): `open_board` gives a real unit's `pi` a `PiBoard` over an
`SshTransport`, only for a unit that `bench.unit()` returns again with the same fields; `SshTransport` takes that `Unit`, never
a bare alias, and checks the unit's name, its alias and `ssh -G`'s hostname against `field_units`. Fake settings on a real unit
are refused; cameras on real units stay refused (bites 4-5). The agent's stderr is appended to `agent.log` in the run folder
(a file, so a noisy runtime cannot block on a full pipe). A line on stdout that is not a JSON object is the `bad_answer` stop
rule, quoting it. The agent's 50 MB floor (D89) is `low_memory`. The worker closes the board (the agent's process) on done,
Pause and a stop rule; every new stop rule has its hint.

**As built, bite 3b-ii** (D89): the agent's folder holds `bench_agent.py` and `requirements-litert-2.2.0.txt` (8 pins with
PyPI's sha256, the versions pip resolved on the Pi). `PiBoard.prepare()`, before the first connection: if the folder's files
differ from the laptop's (`sha256sum` over ssh, a read), they are copied (rig change "copy the bench agent"); then the agent,
started with the system `python3`, answers `install_status`; if the environment is not ready (no `installed.json`, or one for
another pin file) `install` builds it as its own rig change, undone by deleting the venv. `install` removes a half-made venv
first, runs `python3 -m venv` and `pip install --no-cache-dir --index-url https://pypi.org/simple --only-binary=:all:
--require-hashes -r` with `HOME` and `TMPDIR` inside the folder and `PIP_CONFIG_FILE` set to the null device, sends an alive
line every 5 s while pip is silent, and writes `installed.json` (each package's version and licence field). A failed step is
`install_failed` with pip's last lines, and nothing half-made is left. The agent then runs from
`~/urchin_bench/venv-litert-2.2.0/bin/python`. A Pi card holds `threads`, chosen on the form from 1 to 4 (default 1; D88: the first
LiteRT card runs 1), shown on its page; the worker passes it to a real Pi's board (`board_settings`), and the agent
opens the model with it and returns it with every window.

**As built, bite 3c (ONNX Runtime on the Pi, D85):** the agent's `OnnxRuntime` (`--runtime onnxruntime`) opens an ONNX
file on the CPU provider with the card's threads as intra-op threads and one inter-op thread; the input is seeded as for
LiteRT (a free dimension is 1). A Pi card's runtime follows its model files: all `.tflite` is LiteRT, all `.onnx` is ONNX
Runtime, a mix or another suffix is refused; the card shows it, and the worker passes it to `open_board`, which starts
the agent with it and installs `~/urchin_bench/venv-onnxruntime-1.29.0` from
`requirements-onnxruntime-1.29.0.txt` the same way as LiteRT's (D89: hash-pinned, PyPI only, its own rig change). The
pins are onnxruntime 1.29.0's required dependencies resolved on the laptop from PyPI (numpy, flatbuffers and protobuf as
the LiteRT environment runs them, packaging 26.4), not a dry run on the Pi: a missing one stops pip and leaves nothing
half-made. Licences in `THIRD_PARTY_LICENSES`, read from the five pinned wheels' own files. Inside onnxruntime's
library: Eigen's MPL-2.0 and Mbed TLS; its notice names an Intel licence (MKL, not in the aarch64 build). D85b (Lead
call): the Pi install may go ahead under a reviewed card. The file (D85a): `app/fit/to_qdq.py`, run by `app/fit/pi.py` (`qdq`); YOLOX Nano's is
1,512,939 bytes, 4.07 ms on the laptop at one thread (a laptop figure).

**As built, bite 4a** (`app/bench/romfs.py`, laptop only, D82a): `decode` reads an image's file records (name, data,
alignment: 32 for a model, 4 for the rest), stopping at the image's own length (a read-back runs to the partition's end);
`encode` writes them as `mkromfs.py`'s `encode_vint` / `encode_record` / `encode_file` do (a test compares it with
OpenMV's own functions when the tree is on the machine); `with_ours` puts the board's files first, then ours, refuses a
name the board already has, and refuses an image larger than the model area. Known-good, measured on the laptop
2026-11-27: re-encoding the backup's 10 entries gives 10,000,600 bytes identical to the backup's image (sha256
`d9bd4350f97afc69…`); the rest of the 24 MiB partition is all 0xFF, and the backup file's last 4 bytes (25,165,828 against
the partition's 25,165,824) are 0x00 that dfu-util's read appends past the partition (RESTORE.md item 4; corrected on QE PR
119). A read-back compare is capped at the image's length, as `ml/README.md` says.
**D82a's second gate: does not pass (2026-11-27).** Every vendor model in the backup carries the marker
`atonn-v1.1.0-31-g27f5d5bc (RELOC)`; every model S6's N6 step compiles (OpenMV SDK 1.6.0, ST Edge AI Core 4.0.0) carries
`STAI-3.0.0-254-g7cc65410 (RELOC.GCC)`; all start with the same 8-byte `NBIN` header. The earlier image that ran on the
board (`~/nereus_ml/romfs_n6_stage1/out/romfs0.img`, 2026-08-25) was `STAI-3.0.0` for every model, the vendor's included,
so the board's firmware and its vendor models have changed since. Whether a `STAI-3.0.0` model loads under v5.0.1 cannot be
told from the files. Lead call (Build 2 lead 2, 2026-11-27): answer it on the board (within Nick's "anything, restore
after"; alt 0 is never written, so DFU recovery stays; the backup's ROMFS0 was read twice and matched). Bite 4b builds the
write route with "restore ROMFS0 from the backup image, verified by read-back" as a step the job runs itself on any failed
load, fault or timeout; card 4 (YOLOX Nano beside the vendor files, against the earlier 10.6 ms) is the first N6 write. If it
does not load, OpenMV's SDK that matches v5.0.1 goes to Nick.

**As built, bite 4b** (`app/bench/n6_board.py`, the agent's `N6`; D82, D82a, D83, D84). `open_board` gives a listed unit's
`n6` an `N6Board` over the same Unit-only `SshTransport` (the agent runs with the system `python3`: no runtime is needed);
the AE3 stays refused. **Load:** the backup file must be 25,165,828 bytes with the recorded sha256 (`dbffa6d2…`,
`n6_dfu_run.log`); its first 25,165,824 bytes are the partition, and `encode(decode(x)) == x[:length]` is checked on it
(QE PR 119 nit 1) before anything is built. Our image is `with_ours(backup entries, [each card model as
"<name>.tflite", align 32])`; it and the backup's partition are stored once each in `<data_dir>/bench/n6_images/<sha256>.img`
(D82e; the load's answer and `run.json` name the path and sha256) and copied to the agent's `models/` (the backup first,
and only when the Pi does not hold the same bytes already) inside the load's rig-log entry. Every mpremote and dfu-util
call the agent makes goes to `agent.log` with its exit code and output (QE 10), with the N6's serial written as
`<n6_dfu_serial>` and any other board's serial cut to its last 4 digits, there and in every error the agent sends back
(QE PR 126 nit 1). A card whose N6 never answered ends without the hard reset (nit 2). The agent checks both sha256s, enters the bootloader
(`machine.bootloader()`, then `dfu-util -d 37c5:9206 -l` must show alt 3 named ROMFS0, within 60 s), writes with `-a 3 -D`
(the agent refuses any other alt), reads back with `-a 3 -U` (compare capped at the image length), boots with a read of
alt 2 and `-R` (`ml/README.md`), waits for the N6 to answer, and checks that `/rom` lists exactly the image's names and
sizes. The N6 is found by asking (`omv.board_type()`), and only ports whose name holds `Pyboard` (RESTORE.md) are ever
asked: the AE3's port is never touched on this route (QE PR 123). Every dfu-util call names the bench N6's bootloader by
its serial (`-S`; `[bench] n6_dfu_serial` in `config.local.toml`, taken from the backup's `cameras/n6/dfu_list.txt`,
sent by the laptop; never in git: without it `open_board` refuses the N6 and nothing is written), and nothing is
written unless `dfu-util -l` shows exactly one `37c5:9206` device with that serial. An N6 found in its bootloader is a
normal start: `info` says so, and the restore writes from there. **Restore** (built in):
any stop rule from a load whose write may have started (the agent answers `written`; unknown counts as written), from a
window or from a reset runs `N6Board.restore()` before the error reaches the job: its own rig-log change ("restore ROMFS0
from the backup"), the backup's partition written to alt 3, read back whole, booted, `/rom` equal to the backup's 10
entries; the error then says it was put back, and `run.json` keeps each restore. A restore that does not verify is
`restore_failed` (new stop rule and hint: run nothing more; restore by hand per RESTORE.md, replugging the N6 if it shows
neither its serial port nor its bootloader). The agent is started again for the restore if it had ended, and the restore copies the backup's partition to the Pi
itself when the same bytes are not already there (a restore-only card starts with nothing loaded). Any other error
after a load (not a stop rule: a full disk, a malformed answer) ends with the same restore too. **Time:** one
MicroPython script per window through `mpremote exec`: `gc.mem_free()` before `ml.Model('/rom/<name>')` and after, a
pseudo-random image at the model's input size made on the board from seed 0 (D83a: its buffer's sha256 must equal the
laptop's `synthetic_bytes`, else `input_differs`; nothing is written to the camera's `/flash`), 2 warm-ups, `time.ticks_us()` around each of N predicts (mean, min, max), `gc.mem_free()` after; one JSON line
back after `NB:` (never base64). The agent sends alive lines while mpremote and dfu-util run and while it waits for the bootloader or the boot; an scp
to the Pi may take 60 s plus the file at 100 kB/s (`copy_limit`), and a slower one is `no_answer`; its own limits: 60 s for a
script or a listing, 60 s + 2 s per inference for a window, 900 s for a 24 MiB write or read. **Not known, for card 4:**
whether a board whose firmware cannot boot our image comes back in DFU by itself; the fake N6 covers both ends (it boots,
or it shows nothing and the job ends as `restore_failed`). Laptop check, 2026-11-27: the real backup passes the checks above, and
our image with `yolox-nano-conv-256-c5` (1,194,488 bytes) is 11,195,160 bytes with the 10 vendor entries unchanged. **CSI first** (D83c): `CSI_STAGES` in the agent, two stages put after the imports when the card asks: "csi start"
(`import csi`, `csi0 = csi.CSI()`, reset, RGB565, QVGA, 400 ms) and "csi snapshot" (one `snapshot()`, its image unused:
`predict` keeps the seeded image), so a reset while the camera starts is told apart from one at the snapshot (QE 11); stage markers are numbered per
window, so the failing stage's number and name follow the card's own list. A `board_reset` hint says "put ROMFS0 back"
only when a restore ran; on a no-write card it says nothing was written or restored (lead 2, card 7). On a CSI-first card the free memory after the load also lacks the camera's frame buffer (read after the CSI stages start it), which the card page says beside the figure (QE PR 131 nit 1). **The end step waits** (D83d): `N6.settle()` before the hard reset.

**Timing in steps** (D83b, after card 6): `STAGES` in the agent, one exec each (`N6.stage`), their markers' fields
merged into the window's answer. The N6's port is found once, before stage 1, and nothing else goes to the board between
the stages: any exec without `resume` soft-resets it and wipes what the stages before defined (QE PR 130). The end
step boots an N6 left in its bootloader (a read of alt 2 with `-R`, no write) when nothing of ours is on it, as after a
board reset on a /rom card, then hard-resets it; `run.json` `stage` holds the failing stage, its name and the last that answered. The
agent keeps the head and the tail (3,000 characters each) of a stage's output in `agent.log` (QE 10). An N6 card's
"/rom models" (one name per line, `.tflite`, not with model files or restore-only) are checked against `/rom` by
`N6Board.use_rom` and timed with no write and no rig-log change; the card still ends with the hard reset.

**Restore-only card and end of card** (D82b, D82c, D82d): a
card marked "Restore only" (N6, no models) runs only `restore()`; every N6 card ends with the restore after its last
window, at Pause and after a stop rule, then `N6Board.finish()` hard-resets the booted N6 (D82d, `run.json` `finish`);
`run.json` lists each restore. A refused bootloader check (two devices, another serial) says that our N6, already sent to
its bootloader, stays there until a restore-only card boots it (QE PR 123 nit). Also
QE PR 119 nits 2 (a late line from an earlier request is dropped) and 3 (a closed stdout says "the agent ended", with the
log's tail).

**As built, bite 4c** (D82f): a card's `romfs_image` (path, bytes, sha256 and its /rom listing, taken on save by
`card._romfs_image`) makes the worker call `N6Board.load_image(path, sha256, rom_models)` in place of `load_several`.
That call checks the file's sha256, `n6_board.image_entries` (it fits the model area and re-encodes to itself) and the
card's models, all before anything is sent. It then goes the same way as our built image (`_write_image`): the backup
is on the Pi first, alt 3 is written and read back, the board is booted, and `/rom` must equal the image's own listing.
It is its own rig-log change ("write the ROMFS0 image <name>"). The agent is unchanged. With no /rom models, the card
writes the image, lists /rom, and restores. run.json records `image` (sha256, read-back sha256, /rom).

**As built, QE 11's card 10 faults and D82g** (S7 builder 4): a timing stage that printed its marker and then did not
end (card 10: stage 4, `ml.Model`, printed `mem_after_load`, then its exec hung) is reported as that: the error says
"printed its marker … but its exec did not end", and run.json's `stage` gains `"printed": true` (`last_stage` stays the
last stage that ended). No by-id port name (it holds the board's USB serial) is in agent.log, an answer or run.json: it
reads `<N6 port>`, `<AE3 port>` or `<by-id port>` (`mask_ports`; QE 10's PR 129 nit). A `restore_failed` whose words say
the board did not enter its raw REPL gets its own hint: on USB but hung, replug (Nick), then a restore-only card. D82g:
`N6Board.target()` is the stock image for a real unit (`restore_to="stock"` from `open_board`) or the backup (tests); the
agent's restore takes the image's length, so a target shorter than the partition is written and read back capped. A
restore-only card names its target (`restore_to`: `stock`, the default, or `backup`, the October state written full
length; QE PR 148); `board_settings` passes it to a real N6. The
tests' guard (`tests/conftest.py`): refusing shims for ssh, scp, mpremote, dfu-util and usbreset go first on PATH for
the whole run, child processes included, and a test that reaches one fails.

**As built, the rig power cycle** (`app/bench/power.py`; Nick, 2026-11-28, in lead 2's chat: "Use that as a tool for
future sessions so others can power cycle the rig when needed"; the rig-power-cycle skill's steps and card 12's run):
a Pi card with "power cycle" ticked (no models, no /rom models, no image, no restore) runs, instead of a board, the
cycle over ssh to the listed bench unit (the field-unit check first): `lifepo4wered-cli get` must read AUTO_BOOT 2,
VIN above VIN_THRESHOLD, VBAT above VBAT_BOOT and PI_RUNNING 1, else nothing is done (`power_refused`); then
`set wake_time 2` read back as 2 (never `cfg_write`) and `sudo shutdown -h now`, each its own rig-log change; then ssh
once a minute for up to 10 minutes until `uptime -s` names a newer boot (else `no_answer`, with the Tailscale check
and the button as what next); then wake_time 0, pi_running 1, the daemon and the three services active, and one AE3
and one N6 on /dev/serial/by-id, counted by kind (the names hold serials: saved in the run folder, never shown); the
kernel log of the boot saved. The cameras are asked nothing. Like any card it needs a review by someone other than its
writer, and the app runs one job at a time, so it never runs beside a bench job on the same app. On the fake unit it
runs against `FakeRig`.

**As built, bite 5a** (D82, the AE3's /flash route; `app/bench/ae3_board.py`, the agent's `AE3`, `tests/fake_ae3.py`):
the agent finds the AE3 by asking `omv.board_type()` ("AE3"; the earlier work's `pi/field/discover.py` :20, verified
live there) on ports whose name holds `OpenMV_OpenMV_Camera` only, so the N6 is never asked; no DFU serial is needed,
as nothing is written over DFU (its bootloader `37c5:96e3` is only listed, to tell a board that reset itself). A load
copies each model file to the agent's folder, then to `/flash/nb_<model name>.tflite` with `mpremote cp`, only when: the
name is not on /flash already (refused, nothing copied or removed); the file is under the AE3's free heap
(`gc.mem_free()` after `gc.collect()`, before the copy: D82's heap check; else "needs the ROMFS0 route", bite 5b); and
its size rounded up to /flash's 4,096-byte blocks fits /flash's free space (statvfs). Then the file's size and sha256
are computed on the AE3 and must equal the file's (else `readback_differs`), before `ml.Model` opens it. Timing is the
N6's STAGES on `/flash/<name>` (D83, D83a; no CSI stage). **Builder's calls for the lead** (as D82c and D82d for the N6):
every AE3 card ends with our `nb_` files removed (`mpremote rm`) and checked gone, its own rig-log change, then a hard
reset (`mpremote reset`) so the AE3's own main.py runs again; any stop rule after a copy may have started runs the
removal first. A removal that does not verify, or an AE3 left in its bootloader, is `restore_failed`, with RESTORE.md's
way back (`usbreset 37c5:96e3`, else a power cycle) in the message. The agent refuses any /flash name that is not
`nb_*.tflite`, for a copy, a timing or a removal. The undo text in the rig log: remove our `nb_*.tflite` files from
/flash. One load is several mpremote calls in turn (listing, copy, check), never two at once; the card's stop rule "on
the AE3: one operation per call, no retries" is read as that. Not yet: the ROMFS0 route (bite 5b).

**As built, bite 5b-i** (D82's "Vela run again with the OSPI profile"; `app/fit/ae3.py`): a model in the AE3's ROMFS0
is read in place from the OSPI flash, and OpenMV builds its own /rom models with `--system-config RTSS_HP_SRAM_OSPI
--accelerator-config ethos-u55-256 --memory-mode Shared_Sram` (`ports/alif/alif.mk` :124-127, the HP core's
VELA_ARGS, passed to `tools/mkromfs.py`, which adds `--optimise` from each entry: "Performance" in
`boards/OPENMV_AE3/romfs_config.json`). The AE3 step's main compile stays as it was (`RTSS_HP_DTCM_MRAM`, the /flash
file; the cell's result). When it converts, the same 8-bit file is compiled again with those arguments into
`targets/ae3/rom/` and `fit.json` gains `rom` (file, bytes, sha256, Vela's estimate, the arguments and their source; or
`converts: false` and the error, which changes nothing else). An older /rom file is removed before each compile, so a
failed one never leaves a stale file to be written. **Known-good check** (2026-11-28): the earlier work's
`~/nereus_ml/romfs_ae3_stage1/in/stage1_v2_256_int8.tflite` through this /rom compile equals, byte for byte
(1,014,816 B), the `stage1_v2_256_int8.tflite` entry in the AE3's ROMFS0 backup (the file the earlier work timed at
26.35 ms from /rom, STAGE1.md); the main compile of the same file does not. YOLOX Nano at 320 px: /flash file 1,005,440 B
(unchanged byte for byte), /rom file 1,006,816 B, Vela estimates 43.24 and 43.98 ms. Facts for bite 5b-ii, read the
same day: the AE3's ROMFS0 is DFU alt 6 (the board's own listing, rig backup `cameras/ae3/dfu_list.txt`), 24 MiB at
0xa0800000 (`board_config.h` :140-141); OpenMV's AE3 models are aligned to 16 bytes, not the N6's 32
(`romfs_config.json`), and with 16 the backup's 22 entries re-encode to the backup's image byte for byte (15,251,036 B);
past the image the partition is not erased, so a read-back compares only the image's length.

**As built, bite 5b-ii-a** (D82's AE3 ROMFS0 route; `app/bench/ae3_board.py`, the agent's `AE3`, `tests/fake_ae3.py`): the
N6's DFU steps in the agent are now one route with the board's own numbers as class attributes (bootloader id, ROMFS
alt, boot alt, file prefix): the N6 37c5:9206, alt 3, boot by a read of alt 2; the AE3 37c5:96e3, alt 6, boot by a read
of TOC (alt 4) with -R (RESTORE.md "AE3: restore a partition"). On the AE3 the agent's `dfu()` refuses any alt but 6 and
4 and any write but alt 6, so BOOT (0) and RECOVERY (7) are never selected; every call is pinned by the AE3's DFU serial
(the /flash route still needs none). `AE3Board(route="romfs0")` builds the image on the laptop: the backup's ROMFS0
entries (22, from the rig backup's `ae3_ROMFS0.bin`, 25,165,828 B, sha256 2f1af043…, checked; re-encoded at 16 before
anything is built) then ours at 16 (`romfs.AE3_MODEL_ALIGN`; `romfs.decode` and `n6_board.Backup` take the board's
alignment). Only /rom files are written: a model must sit in `targets/ae3/rom/` with fit.json's `rom.sha256` equal to
its own (bite 5b-i), else nothing is sent. The write is its own rig-log change ("write our ROMFS0 image to the AE3 (DFU
alt 6; …)"; undo: the backup's ROMFS0 back). Read-back compares the image's length (the partition past it keeps old
bytes); after the boot `/rom` must list the backup's entries and ours. Timing opens `/rom/<name>` in place.
`restore()` writes the backup's first 25,165,824 bytes back, reads all of them back, boots and checks `/rom` against the
backup's 22 entries (its own rig-log change); it runs on any stop rule after a write may have started and at the card's
end, and is a no-op when nothing was written. `use_rom(names)` times models already in /rom (e.g. the earlier work's
`stage1_v2_256_int8.tflite`, the 26.35 ms file) with no write. Laptop check: the backup's 22 entries + YOLOX Nano 320's
/rom file = 16,257,904 B of 25,165,824, 23 entries, the 22 unchanged. 5b-ii-b (below): `[bench] ae3_dfu_serial`, the
card's route and AE3 `rom_models`, `open_board` and the worker's end step. QE PR 153 nits: the /rom file and its summaries are removed before the main compile too, so a failed main compile leaves no older /rom file or estimate; a fit.json without `rom` (made before 5b-i) is refused with "Run its AE3 cell again", never the /flash file.

**As built, bite 5b-ii-b** (the AE3's ROMFS0 cards; `app/bench/card.py`, `worker.py`, `board.py`, `units.py`, the card
pages; `tests/test_bench_ae3_romfs_cards.py`): `[bench] ae3_dfu_serial` (hex, from the rig backup's
`cameras/ae3/dfu_list.txt`, config.local.toml only) is read like `n6_dfu_serial`; a bad one is a page problem and the
ROMFS0 route writes nothing. An AE3 card has a route, `ae3_route` = `flash` (the default, bite 5a) or `romfs0`, recorded
on the card and in run.json; the form shows it as a choice. Builder's calls, within D82: (1) an AE3 card of models
already in /rom (`rom_models`, now N6 or AE3), and an AE3 restore-only card, always go by `romfs0`; (2) on `romfs0` the
card refuses, at save, any model file that is not the AE3 step's /rom compile (`rom_file_checked`, the check the load
also makes); (3) the probe's options (end in exec, short sessions, free first) stay /flash-only; (4) an AE3
restore-only card's target is always the rig backup's ROMFS0 (there is no stock AE3 image in this work), `restore_to:
backup` on the card; asking for stock is refused. `open_board` passes the route and, on `romfs0`, the serial; an
unpinned AE3 on `romfs0` is refused before anything is sent. The worker's restore-only path calls
`AE3Board.restore_backup()` (the backup's ROMFS0 written, read back, booted, /rom listed, whatever the board holds: its
own rig-log change); every other `romfs0` card ends through the same `_end_restore` as before, whose `restore()` on
this route puts the backup's ROMFS0 back, then the hard reset. The stop hints on this route name the backup's ROMFS0
and the AE3 restore-only card, not /flash (`AE3_ROMFS_HINTS`). QE 12's must-carry: the AE3 restore-only card kind
exists in this bite, so the lead's first AE3 ROMFS0 card can follow one (its end restore's `machine.bootloader()` is a
new session after model work, 17b's stall point). The fake unit's AE3 has no ROMFS0 model: on the fake board a
`romfs0` card times and ends as a /flash one, and its restore-only card logs "restore the AE3's ROMFS0 from the backup".

**As built, the session-hang probe's code** (lead 2's ask after card 17b; proposal and QE 12's review in the lead's
notes: `S7_builder5_session_hang_probe_proposal.md` v2, `QE12_session_hang_probe_review.md`). What a new mpremote 1.29.0
session sends (`transport_serial.py` :178-212): `\r\x03`, drain, `\r\x01`, then for a soft-resetting exec `\x04` and
three 10 s waits (raw-REPL banner, `soft reboot`, banner again); cards 17b and 13b both raised at the third (:210).
Q3 (first, the lead's order): a card option `end_in_exec` (AE3, /flash, one exec; the card refuses it elsewhere): the
last timing's one-exec script gains a stage "end in exec" (`bench_agent.END_STAGE`): `del m`, `gc.collect()`, our
`nb_*.tflite` files removed, /flash listed with the marker, `machine.reset()`. The agent takes the exec's error as the
expected end only when every marker came (`one_exec(..., reset_end=True)`), then finds the AE3 again from scratch.
`AE3Board` logs it as its own rig-log change and checks the listing (the stage prints the names it was `asked` to
remove; what was removed is read from the listing). The card's end step then opens fresh sessions on the freshly
booted board: `end_listing()` lists /flash (a listing, no rig-log entry; recorded in run.json as `end_listing`; our
files must not be in it), then the hard reset (QE PR 156: the end step's `restore()` runs only while a file is on the
board, so the listing has its own call). A stall before the marker runs the removal as before; a board that does not
come back after the marker is NO_ANSWER saying our files are gone and the way back is a power cycle, with no removal
tried (QE PR 156 nit 2). The last window's timing has 7 stage names (the 6 of D83, then "end in exec"); a Q3 card's
pass bar reads "6, and the last window 7" (QE PR 156 nit 3). The worker passes `last=True` to the card's last timing on such a board. Every agent.log line now
carries the call's duration and start time (`exit 0 (1.32 s; started 13:46:25)`): the end time alone misled the first
reading of 17b. Q0-Q2 (the next PR): a card's `probe_sessions` k (1-30) with `probe_when` before (Q0: after the copy, before any model work) or after (Q1: after the windows, before the end step) runs k new soft-resetting sessions asking only `omv.board_type()` (agent op `sessions`; the known port is reused, so no extra session), each with its seconds, exit code and, on a failure, mpremote's own words in `sessions.jsonl`; the first stall stops the card (NO_ANSWER, the rows kept). `free_first` (Q2) ends each window's one-exec script with `del m; gc.collect()` (stage "free the model"), so each window's `stages` holds 7 names, not 6 (a Q2 card's bar counts 7); it is refused together with an end in the last exec, whose end stage already frees the model. All three are for an AE3 card timing its /flash file in one exec; "after" cannot follow an end in the last exec. QE 12's reading: at about 8 % per session, 20 sessions show a large change, not a small one. QE 12's reading of Q3: it shows the way out works
mechanically, not that the stall is avoided (3 of 3 passes by luck about a third of the time).

**As built, bite 8a** (measured numbers on "What runs where", with bite 9's input size as a row key;
`app/fit/measured.py`, `fit.html`; `tests/test_fit_measured.py`): the page reads the bench runs of `[evaluate]
bench_data_dirs` (D99 (1), default the app's own data folder) with S9 bite 7b's rule, reused from
`app/evaluate/combined.py`: real units, outcome "done", a model's median only from 3 windows with an end window apart
(D83, D83h), only the plain timing script (D83i; a diagnostic run is listed by its reason, never in a figure), a bench
model matched to a candidate by its arch key without the class count (D99 (a)). Per candidate and board, runs are
grouped by method and never mixed; the first in combined's ranking is the board's figure (the same value the combined
view uses; a test holds them equal), and the others follow as "also" (the AE3's ROMFS0 beside /flash, another Pi
runtime or thread count). Each figure: the median of the runs' medians, the spread (lowest to highest window mean of
those runs), memory, the compiler's estimate, "energy not measured" (no meter, D86; bite 7), and its card and run.
The main table's cell lists each measured candidate under the compiler's headline, which stays the compiler's; a new
section "Measured on the boards, by input size" has one row per model type and input for every model type with a
timed size, so a size a board does not hold says "does not fit" with the fit's reason (bite 9). `run.summary` adds
`mem_load_bytes`, `mem_low` and `vm_hwm`. Builder's readings: (1) memory on a camera is what the load took from the
heap (`gc.mem_free()` before minus after load; on /flash that includes the file's copy: AE3 256 px 1.5 MiB against a
983 KiB file and a 512 KiB compiler figure, ROMFS0 518 KiB) and the lowest free heap after a window; on the Pi the
process's peak (VmHWM), the figure D85 names; (2) a run in another data folder is named with its folder, not linked
(that folder is another app's; this app serves only its own cards), and a run in the app's own folder links to its
card page's row (`/bench/cards/<n>#run-<run id>`); (3) the estimate for a ROMFS0 figure is the /rom compile's
(`fit.json` `rom.estimate_ms`, OSPI), for /flash the main compile's; the Pi has no compiler, so no estimate (the
laptop's LiteRT ms is not one). The one-page report (bite 8b) is the next PR.

**As built, bite 8b** (the one-page report, `/fit/report`; `app/fit/report.py`, `fit_report.html`;
`tests/test_fit_report.py`): linked from "What runs where", no buttons, built from the same table, bite 8a's measured
numbers and S6's stored-together check. Per kind and camera: the compiler headline (permissive candidates only, SPEC
hard constraint 6; a Roboflow-licensed one named apart), every candidate that runs with its measured figure (bite 8a's
board figure) or else its estimate, every candidate that does not run with its reason, and those not tried. "What it
decides" (spec): each kind's cameras where it runs, each marked "timed on the board" or "compiler result only, not timed
yet"; a kind that runs on no camera is a laptop reference. Several models per camera, builder's reading of the spec's
three headlines: fewer than two kinds running is "one kind only" (none: "no kind runs"), which the compiler results
settle; "both at once" and "one after the other" need the board half (loaded together with peak memory, run in one
wake-up: TRACKER S7 bite 6, not built), so until then the headline is "not decided yet" (D107, Lead call), shown with the laptop's
stored-together answer, never guessed.

**As built, bite 6a** (several models on one camera, the runner; `app/bench/board.py`, `worker.py`, `run.py`, `card.py`,
the card pages; `tests/test_bench_several.py`): a card may tick "Several models" (2 or 3 model files, the plain script
only: no end in the last exec, free first, short sessions, CSI first or per stage). The worker loads (stores) them with
`load_several` as any card, then each window is one line in `several.jsonl`, not `timing.jsonl`, so its numbers are
never mixed with the plain timing's (D83i). Two new board operations: `together(names, n)`, one script with every model
in memory at once, each timed n times (2 warm-ups first, D83), and the peak memory they took; and `sequence(names, n)`,
one script that loads, runs n times and unloads each model in turn, the whole sequence timed on the board, with each
model's load and unload. The first `no_room` answer from `together` (they do not fit in memory together: an answer,
not a fault) is saved in run.json with why, and every window from then on runs `sequence`; `no_room` from `sequence`
(even one alone does not fit) stops the card with what it means. The summary per run: how it ran, the median and spread
of one inference of each model (from 3 windows), each model's median, a sequence's load + unload ms apart and one
wake-up (loads + one inference of each + unloads; QE 13), the peak memory and the lowest free memory. Only the windows
of the run's final mode are in these figures (QE 13, D83i): when `no_room` first comes after window 1, the earlier
"together" windows are counted and shown apart, never in a median, so such a run may have none (D83). A sequence line
also keeps the whole timed script (`ms_total`); a together line has no such figure. The fake board takes `heap`, `load_ms` and `unload_ms`. Builder's readings: "one
wake-up" is one inference of each model, with a sequence's loads and unloads shown apart, not one figure that mixes
them; energy is bite 7's (no meter: not measured). The real boards answer `not_built` until **bite 6b** (the Pi agent's
ops, the N6 and AE3 one-exec scripts: every `ml.Model` kept alive for `together`, `del m; gc.collect()` between models
for `sequence`, `gc.mem_free()` as D83); **bite 6c** reads these runs into the per-camera headline on "What runs where"
and `/fit/report` ("both at once", "one after the other", "one kind only"), in place of D107's "not decided yet"
wherever a measured run exists.

**As built, bite 6b** (the real boards' several-models scripts; `app/bench/agent/bench_agent.py`, `pi_board.py`,
`n6_board.py` `camera_several`, `ae3_board.py`; `tests/fake_several.py`, shared by `fake_n6.py` and `fake_ae3.py`):
on the N6 and the AE3 each window is ONE exec of three stages (D83e), each printing its marker: the plain script's
imports (free memory before), then for `together` every `ml.Model` kept in a list (a MemoryError is printed as
`no_room` with how many loaded, never raised), then each model's seeded image (D83a) and its 2 warm-ups and N timed
predicts, the lowest free memory after each; for `sequence` first each model's input made one model at a time
(outside the timed part: the image's LCG loop is slow on the board), then each model loaded, timed and freed (`m =
None; gc.collect()`) in turn, with `ticks_us` around each load, each unload and the whole. Peak memory = free before
minus the lowest free after. The paths are only `/rom/<name>` or our `/flash/nb_*.tflite`, 2 or 3 of them (refused
otherwise). The laptop checks every model's input (D83a); `no_room` puts nothing back (an answer), any other stop rule
runs the board's way back as a plain window's does. On the Pi the agent's process holds every loaded model at once
(`op_load` opened them all), so `together` times each and reads VmHWM as the peak; `sequence` closes them all, then
opens, times and closes each in turn (no peak: VmHWM is the process's since it started, which saw them together).
Builder's reading: the AE3's ROMFS0 route gives /rom paths, its /flash route /flash paths, from the card's route as for
a plain card. The rig cards (the lead) are next; bite 6c reads them.
QE 13's fixes (FAIL at 1cb1b65): a sequence's stage 2 keeps only each input's shape and sha256, never the image, so
the heap holds one model and one input at a time; stage 3 makes each input again right after its model's load, and
the time spent making and freeing it is taken out of the whole (`aside`). A MemoryError in stage 3 (a model that
loaded alone in stage 2 but not again) is `no_room` too, with how many ran. A `together` window reads its lowest free
memory while each image is still held. The Pi's VmHWM is the process's high-water since it started, so it is kept as
`process_hwm_bytes` and shown apart on the card page, never as `peak_bytes` (D83i).

**Each inference kept (lead 6, after QE 13's card 40 checks):** at 256 px and up a few inferences per N6 window
took 57-78 ms against a 10.5-21 ms minimum, and only the mean, min and max were saved. A card may tick "Each
inference kept" (`each_inference`, off by default, refused with several models, restore only, a power cycle or a
known-load check). On the N6 and AE3 the last stage becomes `EACH_STAGE`: each inference's `ticks_diff` goes in a list
made before the loop (`[0] * n`, small ints), printed with the totals; the Pi's agent returns the times it already
keeps; the fake board takes `slow` ({every, ms}). The worker takes the list off the window's line: `timing.jsonl`
gets p50, p95, p99 (nearest rank: the time at rank ceil(q × n) of the sorted times), `slow` (over 2 × that window's
median) and `each_n`; `inferences.jsonl` holds the times, one line per window. The card page shows per model the
median of the window p50s, the highest p95 and p99, and the slow inferences out of all those timed. A camera card with
it on is a diagnostic ("each inference kept", D83i) until its overhead is measured on a rig card.

**The Review page's "most SAM objects first" (S8, lead 6, for Nick's review of SAM masks):** the Order box offers,
per object class, the frames with the most of its objects first (`review_labels.sam_order`, `?sort=sam-<id>`; ties by
name). The viewer's arrows follow the same order. A frame's count is its objects of the class after review.
Builder's reading: for an urchin type, the untagged urchins of that type's SAM prompt are added, shown apart
("k tagged, u untagged"), since SAM finds urchins untagged and tagging may make them this type; a class with no SAM
prompt counts its own objects only. QE 14 (PR 200): the order uses that sum, but every figure (have, running, the rows
where 150 and 200 are reached) counts tagged objects only, since one untagged urchin is not purple, red and black at
once; the untagged urchins of the frames not yet counted are shown as "up to +N". One `state.final` per frame, cached
(`_frame_tally`): 1.59 s cold, 0.24 s warm for the 2,142 frames of reefcheck_r1 (read only). `have` = the class's objects on frames that already count, the ones export and
training take: accepted, fully checked for the class, split check not "no". Each row's "running" adds the frames not
yet counted from the top, and the page names the row where it reaches 150 and 200 (the Datasets page's `TARGET`).
Read only: nothing changes a frame, and "fully checked" is set in the viewer as before.

**After AE3 cards 36b and 36d (unit 1, lead 6):** a several-models load that did not fit the AE3's heap ended in
ml.Model's own `ValueError: Failed to allocate tensors` (ml/model.py, line 36, on the board), which the stage did not
catch, so the card stopped as `script_failed` and never ran one after the other. At each of the three loads (load
together; a sequence's first load of each model alone; its load again in the timed stage) that ValueError is now no
room as MemoryError is (`NO_ROOM_WORDS`); any other ValueError is re-raised and stays a fault. So `together`'s
no_room switches the card to `sequence` (bite 6a), and a sequence's stage-2 no_room reads "even one alone does not
load", which 6c counts as "one kind only" (QE 13, PR 178); the stage-3 one ("did not load again") stays out of the
headline.

**QE PR 125's carried items (S8, builder 6):** a late item event read after Cancel keeps "cancelling: ending the
worker" (`runner.CANCELLING`), as one read after Pause keeps "finishing …". When every item is done, the pausing
message says "finishing up after item n of n", not "item n+1 of n". In `live.js` a box with a field being filled in
(an input, textarea or select; a focused button no longer counts, clicks are the `pressed` guard's) still follows the
job: every part is swapped except the form holding the field, which keeps its value and focus. Where the new
fragment's shape differs (another state, a sign appears or goes; whitespace-only text is not part of the shape),
nothing is swapped until the field loses focus, as before.

**After card 37a (QE 13's run check, lead 6):** when dfu-util sees a bootloader but the OS refuses it to the agent's
user (`LIBUSB_ERROR_ACCESS`, no udev rule on the Pi for 37c5:9206), the agent stops at the first refusal with that line
and the recovery (a udev rule for the board's DFU id giving the agent's user access, by a reviewed card; then the card
again as a new card). The rule named is the ADIN_SPI_OpenMV repo's `pi/ae3_flash/99-openmv-dfu.rules` (sha256 4cc333d3…,
read by builder 6): `SUBSYSTEM=="usb", ATTRS{idVendor}=="37c5", MODE="0664", GROUP="plugdev"`, so it covers 37c5:9206
and 37c5:96e3; the 11-27 backup's `inventory/inventory_pi_2.txt` holds the same rule (lead 6's source, after QE 14), not "did not appear within 60 s" (`bench_agent.py` `refused`, in the N6's and AE3's bootloader checks). The
stop rule stays `no_answer`, so what follows a stop is unchanged. It says only that dfu-util wrote nothing in this
step: the check also runs in the restore and boot steps, after a load may have written (QE 14 nit).

**As built, bite 6c** (the several-models headline per camera; `app/fit/report.py` `several_runs`, `several`;
`templates/_several_runs.html`, `fit.html`, `fit_report.html`; `tests/test_fit_several.py`): every several-models run
on a real unit in the bench data folders is read (fake units and runs stopped for anything but `no_room` are left out).
A run answers when it is done with a median of its final mode (D83: 3 windows) or stopped with `no_room` (even one
alone did not load in the script). QE 13 (PR 178): only that stage-2 `no_room` ("even one alone does not load"; the
Pi's "alone does not load"), with no window completed, is "one kind only". Stage 3's "did not load again" (each model
did load alone) or a `no_room` after completed windows is not a clean end, and is left out as a stall is. The why line
leaves energy to the energy line (bite 7). The two `no_room` kinds are told apart by the error's words (QE 14 nit, PR 178);
for the next agent change: a stage number in the stop's detail would survive a rewording. Its models are matched to the camera's stored-together best of each kind by speed
key (class count left out, as the plain timing is). Each combination on both pages lists its runs, best answer first,
with method, one inference of each, one wake-up, peak memory and a link to the card. The camera's headline follows
D108: "both at once", "one after the other" or "one kind only", with why (energy: not measured, bite 7). Without a run
it stays "not decided yet" (D107).

**As built, bite 7a** (the power add-on, D86; `app/bench/meter.py`, `units.py`, `worker.py`, `run.py`, `bench_card.html`;
`tests/test_bench_meter.py`): a meter is listed per unit under `[bench.meters.<unit>]` in config.local.toml (kind,
address, `channels = { n6 = 1, ... }`, hz; `config.example.toml`). Kinds are pluggable (`meter.KINDS`: a class with
`start(path, board, channel)` and `stop()`, or a `Polled` one giving `read(channel) -> (V, mA)`). Only the fake kind is
built. It goes with the fake unit only, and the fake unit takes no other kind. Any other kind is left out as "not built
yet", with that in the page's warnings. A real kind is added once its chip is known: Nick has unit 2's N6 monitor's
chip and channel. A board without a listed channel, a unit without a meter and a several-models card all run as before,
and each run's model rows say "not measured" with the reason (`run.json` `meter_why`). On a metered run the worker
starts the meter on the card's board before the windows (`run.json` `meter`: kind, address, board, channel, hz,
idle_s). Rows go to `power.jsonl` (laptop epoch `ts`, board, channel, V, mA, mW). Before each window it waits idle_s +
1 s (10 s, fixed for a real kind; the fake one may shorten it for tests), so D86's idle baseline exists. Each timing
line gains `t0`/`t1` on the same clock. `run.summary` gives each model an `energy`: the median over its windows (from
3 windows, D83) of gross mJ per inference (the window's mean mW × the board's own ms per inference: power_calc.py's
load × time / n) and net (minus the mean of the 10 s ending 1 s before the window). It also gives the load and idle
mean mW. The figures are "validated" only by a passed known-load check, in `bench/meter_checks.jsonl`, for the same
unit, kind, address and channel and saved before the run started; until then the card page says **not validated**.
The card page has an "Energy per inference" column. D86a (Lead call, lead 6): without board-side marks the window's mean
mW also covers the session's load and warm-ups, so the page says "window mean, includes session overhead".
QE 13's nits (PR 176): a check's `at` and a run's `started` are both the worker's `_now()` (local time with its offset,
to the second), so they compare as strings; a resume whose meter setting differs from the run's (`run.json` `meter`) is
refused, so rows of two settings never share one `power.jsonl`; Pause is taken after a window, so a metered run's
Pause can wait up to the 11 s idle wait more. Rows and `t0`/`t1` share the laptop's
clock: the fake meter runs on the laptop, and the INA3221's rows are put on it by a measured offset (bite 7c).

**As built, bite 7b** (`meter.chart`, `meter.known_load`, `card.py`, `worker.py`, `bench_card.html`,
`bench_cards.html`, `app/fit/measured.py`, `fit.html`; `tests/test_bench_meter_check.py`):
- **The chart.** Every metered run and every check has a power-over-time chart under its row on the card page: an
  inline SVG of mW over the run, at most 600 points, with each window's `t0`-`t1` shaded.
- **The known-load check.** It is a reviewed card like any other (D84), the "Known-load check" box on the form. The
  writer names the load, where its expected mW comes from (D86b), and the expected mW, with a tolerance (default ±5 %) and seconds (default 10). The card is
  refused if the unit's meter lists no channel for the board. The card keeps the channel it was written for, and a
  check whose config channel has changed since is refused at run time, with nothing read.
- **What the worker does.** It reads the meter for the card's seconds (rows in the run's `power.jsonl`, like a run's)
  and compares the mean with the expected mW. It appends the result to `bench/meter_checks.jsonl` (unit, kind, address,
  board, channel, load, expected, tolerance, mean, rows, passed, at, card, run), pass or fail. A check card times
  nothing and is never a diagnostic.
- **What runs where.** Each measured figure gives the median gross and net mJ per inference of its metered runs
  ("window mean, includes session overhead", D86a; "k of n runs metered") and **not validated** unless every one of
  them was. A figure with no metered run says "energy not measured". The combined view's bench summaries read each
  data folder's own checks.


**As built, bite 7c: the INA3221 meter kind** (lead 6: unit 2 has the earlier rig's Adafruit INA3221, three channels,
0.05 Ω shunts, I2C 0x40, ADIN_SPI_OpenMV `pi/workbench/POWER_RIG.md`; `app/bench/meter.py` `INA3221`,
`bench_agent.py` `PowerMonitor`; `tests/test_bench_ina3221.py`).
- **Config:** `kind = "ina3221"`, `address` one of 0x40-0x43, channels 1-3 from the config only (never guessed), `bus`
  (default 1).
- **Reused from `power_log.py` @ 994b8c2**, read at its source: the register map and scaling, the byte swap, the
  probe and the config 0x7527 with its read-back. `power_calc.py`'s formula was already reused in 7a.
- **Where it is read:** in the bench agent on the Pi, the process the card's board already talks to, by a thread at
  `hz` (ops `power_start`, `power_stop`).
- **The probe:** before any row is kept, the agent reads the manufacturer id (0xFE) and stops the meter unless it is
  0x5449 (TI). It writes the config only if it differs, and stops if the read-back differs; both values are reported.
  A meter that does not start leaves the run "not measured" with why (`meter_why`), never a failed card.
- **The clock (QE 13's open point):** the laptop asks the agent's `clock` three times before and three times after,
  takes the shortest round trip each time, and puts the Pi's rows on the laptop's clock with the mean offset.
  `power_meter.json` keeps the probe, both offsets with their round trips, the row count and any error.
- **Not built:** installing `smbus2` on a Pi without it (a rig change, on a reviewed card; the agent says so). Its
  licence is read and recorded in THIRD_PARTY_LICENSES on that card (QE 14 nit, PR 194). The agent runs a camera card
  with the Pi's system Python, but a Pi card with its runtime's environment: smbus2 must be importable from the one in use.
- **What a card needs:** the first card on a unit with the new agent copies it (a logged rig change).
- **The config write is a hardware write (QE 14 nit):** writing 0x7527 changes the chip's live, volatile config
  register on the unit, as the earlier routine did. A card that starts the meter names it, with its undo: the chip's
  own value is in `power_meter.json` `probe.config_before`, and a power cycle restores the power-on value. Nothing on
  a board changes.
- **The known-load check (QE 14 FAIL, PR 194):** a check card on an INA3221 opens the unit's agent alone
  (`worker._agent_session`: the agent copied if it changed, no runtime install, no board work) and reads the meter
  through it, so a real meter can be validated. A meter that does not start saves no check and stops the card
  ("stopped: meter_failed").

**Folders:**

```
<data_dir>/bench/<run id>/        one run (untrained candidates); trained models' runs: projects/<name>/bench/<run id>/
  card.json                       the test card, saved before Run (D84)
  run.json                        board, firmware version, model files and their sha256, route, runtime, times
  timing.jsonl                    one line per window: n, ms per inference (mean, min, max), memory readouts
  agent.log  power.jsonl          the agent's log; the meter's log when one is listed (D86)
<data_dir>/bench/rig_log.jsonl    every change the runner made on the rig, appended before and after it (D81)
```

## Decision log

| # | Date | Decision | Rationale |
|---|---|---|---|
| D1 | 2026-11-24 | Data and local paths live outside git: `config.local.toml` (gitignored) names the video folders and the data folder on the SSD; `config.example.toml` is the committed pattern. | SPEC hard constraints 2–3; Nick chose the SSD (chat 2026-11-24). |
| D2 | 2026-11-24 | Branch names are `sprint/<n>-<name>`; the word "slug" is not used. | Nick, chat 2026-11-24. |
| D3 | 2026-11-24 | SAM 3.1 is tested on the laptop (sprint S1) before any tool code. | The official readme lists a CUDA GPU as a prerequisite; the laptop is an M1 Max. Nick, chat 2026-11-24. |
| D4 | 2026-11-24 | Job control (queue, schedule, pause, log) is a standalone module with no labeling-specific code. | Nick wants to reuse it for nightly training and evaluation jobs. Nick, chat 2026-11-24. |
| D5 | 2026-11-24 | Kelp and kelp shoot classes are deferred; classes stay a settings-file change. | Nick has no reference images yet. Nick, chat 2026-11-24. **Replaced by D11 (2026-11-24).** |
| D6 | 2026-11-24 | The class list starts small (purple urchin, red urchin, sea star, sunflower sea star, anemone, fish, rock/substrate) and grows toward the Reef Check California manual's species list. Class ids are only ever appended, never renumbered or reused. | Prove the pipeline first; splitting a class later costs a re-review of that class only. Stable ids keep old exports and models readable. Nick, chat 2026-11-24. Kelp shoot and kelp were added to the starting list the same day: D11. |
| D7 | 2026-11-24 | Pin PyTorch to 2.10.0 (the version in Meta's sam3 readme), Python 3.12. | torch 2.15.0 aborts on the Apple GPU on macOS 14.6 (`MPSNDArray arrayViewWithShape:strides:` unrecognized selector) on a plain Conv2d; 2.8.0–2.14.0 pass the same test (S1 test, 2026-11-24). |
| D8 | 2026-11-24 | Run Meta's SAM 3 code unmodified; apply small run-time fixes in `app/sam_test/device_patch.py`: stub the triton-only `edt` module, build two caches on the chosen device instead of `"cuda"`, replace the fused bfloat16 `_addmm_activation` with float32 linear + activation (its bfloat16 output gave NaN scores on MPS and a dtype error on CPU), skip empty point/box encodes and `pin_memory` off-CUDA. Other missing ops use PyTorch's CPU fallback; the report lists which. | Smallest change that runs; Meta's files stay untouched and upgradeable. Each fix is from a failure seen in the S1 smoke test. |
| D9 | 2026-11-24 | The SAM test runs each attempt in its own worker process. | The Apple GPU can abort the whole process (seen with torch 2.15.0); the parent must still write the report. |
| D10 | 2026-11-24 | The S1 test defaults to SAM 3 (`facebook/sam3`, `sam3.pt`), 1008 px tiles, and the prompt "urchin" in place of "sea urchin". | SAM 3 gives the same text results as SAM 3.1, and its click/box model loads (3.1 lacks all 309 of those weights). "urchin" kept far more urchins (Bench results). Nick, chat 2026-11-24. n = 3 frames; to re-check in S3's prompt preview. |
| D11 | 2026-11-24 | Kelp is back in the starting classes: kelp shoot (object) and kelp (area). This replaces D5. | The restoration-site videos show kelp (seen in the S1 demo run), so reference frames exist. Prompts are untested; S3 tries them. Nick, chat 2026-11-24. |
| D12 | 2026-11-24 | S2 stack: FastAPI on `127.0.0.1`, plain HTML and plain JavaScript, no internet assets; ffmpeg / ffprobe as subprocesses; a low-res H.264 playback copy for scrubbing. Starting filter values: the blur threshold slider starts at the value that drops the blurriest 10% of the sampled frames (their 10th-percentile score); a small hash distance for duplicates; both adjustable in the UI. "Suggest clips" and "Pre-screen with SAM" are left out of S2. | Boring and debuggable; browser playback of 4K HEVC is unverified; the filter values are starting guesses to tune on real footage, not measurements. Nick approved the S2 plan, chat 2026-11-24. |
| D13 | 2026-11-24 | S2 bite 1 is split into two PRs: 1a (start, settings errors, projects, stage list) and 1b (ingest). Files with the same name and size in two folders count as one video. Settings errors are shown in the browser and the settings file is re-read on every page load; the app never creates `data_dir` (an unplugged SSD would otherwise put data on the laptop disk). Added `python-multipart` (Apache-2.0, PyPI metadata), which FastAPI needs for form posts. | Plan estimate grew to ~450 lines once ingest had to pick files or folders; the SSD holds 17 copied videos. Nick approved, chat 2026-11-24. |
| D14 | 2026-11-24 | Host and origin rule for the web server: `TrustedHostMiddleware` answers only `127.0.0.1` and `localhost`; a request other than GET / HEAD whose `Origin` (or, if absent, `Referer`) is not `http://<the request's own host:port>` gets 403. Every later page, including those that serve frames, stays behind it. Opening a project never creates a missing `state.sqlite`; only project creation does. | Binding 127.0.0.1 alone does not stop another web page in the browser from posting to the app, or from reading pages through DNS rebinding; once frames are served that would let images leave the laptop (SPEC constraint 1). A silently recreated database would lose review state. QE findings 1 and 2 on PR 3, 2026-11-24. |
| D14a | 2026-11-24 | Addition to D14: every response carries `Cross-Origin-Resource-Policy: same-origin`. GET requests change nothing in a project; writing a cache (thumbnails) is their only side effect. Thumbnails are rebuilt when the video at that path changes size or modified time. | Thumbnails are the first images the app serves; without the header any web page could show them in an `<img>` and learn which exist. QE nits 1–3 on PR 4, 2026-11-24. |
| D15 | 2026-11-24 | Playback copy: video track only, scaled to 960 px wide, H.264 from the Mac's built-in encoder (`h264_videotoolbox`) at 2 Mb/s, originals decoded in software; a GoPro `.LRV` is repackaged without re-encoding. Thumbnail strip: one 160 px frame every 5 s, made from the copy. Both in the project folder (`playback/`, `strips/`). Background jobs (`app/jobs.py`) keep their status in memory only; output is written to temporary names, so a stopped job is simply queued again. | Measured on the SSD: 4K 47 s → 10 s, 5.3K 60 fps 153 s → 74 s (39 MB); hardware decode 113 s on 5.3K and failed on 4K; strip from the copy 2 s vs 20 s from the original. Nick chose 960 px and the 2a / 2b split, chat 2026-11-24. |
| D15a | 2026-11-24 | Addition to D15: playback copies start only from the "Make playback copies" button (a POST), never from opening a page. Thumbnail n is the first frame at or after n × 5 s (absolute time). An `.LRV` is repackaged only if ffprobe says it is H.264, else it is encoded like an original; copies are never scaled up. | QE findings 1–3 on PR 5: a GET that starts minutes of CPU work can be triggered by any web page; the old strip filter drifted 0.6 s per 10 min at 29.97 fps (measured; new one stays within one frame); newer GoPro `.LRV` codecs are unknown. |
| D16 | 2026-11-24 | `clips.json` is `{"clips": [{video (full path), start_s, end_s, note}]}`; the page sends one video's whole clip list on every change and the server checks it (end after start, at least 0.5 s, inside the video, no overlap) before an atomic write. Frames per stretch = samples at 0, N, 2N … = ceil(length / N); a video with no clips counts whole. | Overlaps refused rather than merged (Nick approved the plan, chat 2026-11-24); one list per save keeps the file and the page in step. The count is before the blur / duplicate filters and the 300 cap, which bite 3 applies. Clips of a video removed on the Ingest page stay in `clips.json` on purpose: they are not counted or used, and come back if the video is added again (Remove never deletes work). Times must be finite numbers; a `clips.json` of the wrong shape is reported on the page as "cannot be read" (QE findings on PR 6). Each clip row shows its first frame from `/p/<name>/frame/<code>.jpg?t=`, cut from the playback copy and cached in `<project>/clipthumbs/<code>/`; only a saved clip's start time is served, so that cache is bounded by the clip list and grows only through the app's own saves (D14a; QE finding on PR 6). |
| D17 | 2026-11-24 | Extract (bite 3): the blur threshold is per video, not per project: the slider drops the blurriest X % of each video's samples (start 10 %); this replaces the project-wide 10th percentile in D12. Frames are decoded from the original with ffmpeg (seek, raw RGB through a pipe) and saved by Pillow at JPEG quality 95. Dropped frames are moved, never erased, to `<project>/dropped/blurry/` and `dropped/duplicate/`; kept ones stay in `frames/`; applying new filter values moves files back and forth. Bite 3 is split into 3a (plan, extraction, counts) and 3b (filters). | Measured on the SSD: sharpness scores 17–257 on a 5.3K video vs 141–800 on a 4K one, so one project-wide cut-off drops almost only the hazier video; 0.5–0.8 s per full-size frame, ~4 min for 300 frames of 5.3K; dHash distance 8–45 between frames 2 s apart. Nick approved, chat 2026-11-24. |
| D17a | 2026-11-25 | Extract keeps exactly the current plan: frames `kept` by earlier settings that the current plan does not ask for get status `unplanned` and move, never erased, to `<project>/dropped/unplanned/`; they move back if a later plan asks for them. Frames are decoded through a PPM pipe, so the size comes from the image header and rotated videos come out upright. | QE review of PR 7: changing the settings left 12 kept frames for a plan of 3; a rotated video would fail every frame on the raw-RGB size check. |
| D18 | 2026-11-25 | Urchin type is set by hand, not by SAM. SAM runs one prompt, "urchin", which purple urchin and red urchin share in `classes.yaml`; its masks are saved as urchins with no type (no class id) until tagged, and changing the prompt re-runs both classes (SPEC Q7). In label review `P` / `R` tags the selected urchin purple or red; a frame cannot be accepted while it has an untagged urchin. `classes.yaml` and every export keep the two classes purple urchin and red urchin (ids unchanged, D6); an untagged urchin is never exported. | S1 showed SAM cannot tell purple from red: "purple sea urchin" kept 0 where "urchin" kept 39 on one patch (Bench results, n = 3 frames). The hourly packet needs count and cover per type (`docs/source/mvp_spec.md`). Nick approved, chat 2026-11-25. |
| D19 | 2026-11-25 | Filters (bite 3b): per video, blur first: the blurriest `blur_percent` % of a video's frames (rounded down; slider 0–50, start 10) become `dropped_blur`; then in time order a frame whose dHash differs from the previous *kept* frame by fewer than `duplicate_distance` of 64 bits (slider 0–32, start 4, 0 = off) becomes `dropped_duplicate`. `rejected` and `unplanned` frames are left alone. The page previews counts and examples with a read-only GET; Apply (POST) saves both values to `project.json` (`blur_percent` replaces `blur_threshold`) and moves the files at once, no background job; Apply is refused while extraction runs. Each status has a home folder (`frames/`, `dropped/blurry/`, `dropped/duplicate/`, `dropped/unplanned/`); a file found elsewhere is moved home by the next Apply or Extract, and Extract never decodes a planned frame whose file is in any of them. Extract applies the saved values at its end, so kept + blurry + duplicate (+ rejected) = the plan. | Nick approved the 3b plan, chat 2026-11-25. Blur first so a blurry frame never anchors a duplicate check; "fewer than" makes 0 mean off. Moving 44 files took well under a second on the scratch project. QE PR 7 watch item (a planned frame in `dropped/blurry/` must not be decoded again). |
| D19a | 2026-11-25 | Addition to D19: the filter preview shows one row per filter with every frame it would drop, blurry frames by the blur setting at which each is dropped (the cut is per video), then most blurry first, so a stronger blur setting only adds frames on the right; duplicates least unique first (fewest bits differing from the last kept frame), where a stronger setting can also add frames mid-row because the frame each is compared with changes. The kept examples that spec §3 and TRACKER 3b mention are removed, at Nick's request. | Nick, builder chat 2026-11-25: "Too complicated, too much being show"; he asked for one sorted row per filter, then chose this left-to-right order. |
| D20 | 2026-11-25 | **Lead call** (planning lead, CLAUDE.md rule 4): frame review (bite 4) shows kept frames by default. A "Show dropped" toggle adds blurry, duplicate and rejected frames, each with a label naming its status. `K` on any of them gives it the new status `kept_hand` (home `frames/`); `D` moves a frame to `rejected/`; `Z` undoes. This amends D19: the filters leave `kept_hand` frames out (not in `FILTERED`), so the next Apply or Extract never drops them again; a `kept_hand` frame anchors the duplicate check like any kept frame; the kept count includes it. The counts become kept (with `kept_hand`) + dropped blurry + dropped duplicate + rejected = the live count (or the cap); rejected frames outside the current plan stay in `rejected/` and are counted separately. **Lead call** (planning lead, QE PR 14): a `kept_hand` frame that a new plan leaves out is set aside like `kept` under D17a (to `dropped/unplanned/`) and comes back as `kept_hand` if a later plan asks for it again. | The spec gives review both `D` delete and `K` keep (`docs/source/mvp_spec.md` §4); `K` only does something if non-kept frames can be seen. The filters are starting guesses (D12), so rescuing a wrongly dropped frame by hand is cheaper than re-tuning a slider. Kept-only by default keeps the normal pass fast. Nick can reverse this. |
| D21 | 2026-11-25 | **Lead call (planning lead)**, bite 5: still images are copied byte for byte into `frames/` as `<stem>_<path code>_0.<jpg|png>` (originals only read), counted apart from the extract plan, and skip clips, extraction and the filters; they join at frame review. | Spec §Stage details 1 (stills join at frame review); SPEC constraints 4 and 5. Review's `D` moves files, so working on the originals in place would move a source. Lead's reply to the builder, 2026-11-25. |
| D22 | 2026-11-25 | **Rule 1 amended by D31 (reviewed masks win).** **Lead call** (planning lead, SPEC Q2): overlap rules, applied when results are shown or exported; `sam_raw/` stays raw. (1) Two object masks with IoU > 0.5, from any prompts or classes: keep the higher score and flag it for review (spec §5). (2) Several prompts of one area class: union. (3) Two area classes on one pixel: the one listed first in `classes.yaml` wins; the starting file lists kelp before rock/substrate. (4) Objects sit on top of areas (spec); two objects that overlap less than that: the higher score takes the shared pixels. (5) A kelp shoot's pixels count as kelp in the class map and cover (`seg_as: kelp`); the shoot stays a counted object for the detector. (6) Pixels no class claims = unknown, id 0. (7) An untagged urchin shows as "urchin (untagged)" and is never exported (D18). | The spec gives rules 1, 4 and 6; the rest are gaps. Kelp on top of rock: kelp grows on rock, and kelp cover is the number the packet reports. Kelp shoot as kelp: the segmenter measures cover, the detector counts shoots, so shoot pixels would otherwise be missing from kelp cover. All of it is a settings-file field or one function; Nick can reverse it. |
| D23 | 2026-11-25 | **Lead call** (planning lead): tiling for frames wider than 2000 px: 1008 px tiles, 20 % overlap (spec, D10); SAM's image encoder runs once per tile and every prompt reuses it. Masks move to frame coordinates. Tile-edge duplicates: a mask that touches an inner tile edge is dropped when a mask of the same prompt from a neighbouring tile covers at least half of it; then masks of one prompt with IoU > 0.5 keep the higher score. The builder may change the rule in bite 2's plan if the preview shows it fails; QE checks. | Spec §5 says duplicates across tile edges are removed but not how. S1 counted urchins without removing them. A cut-off half urchin overlaps its whole twin by far less than IoU 0.5, so IoU alone would keep both. |
| D24 | 2026-11-25 | **Lead call** (planning lead, SPEC Q10, SAM part): confidence 0.4 (spec); inference resolution = full resolution in 1008 px tiles, frames up to 2000 px wide whole (SAM scales them to 1008 px). Minimum mask area: no guess; bite 3 measures the areas of real and false masks on the preview frames and the builder proposes a value in its PR, which the lead logs here. Memory guard: S4 (spec puts it under job control); S3 records peak process and Apple GPU memory per preview run so S4 can set it. | Measure, don't guess (CLAUDE.md value 3). D10 rests on n = 3 frames from one video: bite 3 re-checks it on at least 6 frames from at least 2 videos (urchins kept and seconds per frame, tiles vs whole frame). |
| D25 | 2026-11-25 | **Replaced by D30 (class form).** **Lead call** (planning lead): the Labeling page shows `classes.yaml` as a table and edits it in the browser (text box, Save, checked before an atomic write). The file is read with `yaml.safe_load` and written with `yaml.safe_dump` only (QE PR 19). Editing the file in a text editor and pressing Reload also works. PyYAML becomes a direct dependency once its licence is read from PyPI metadata (it is already installed through `sam3`). | SPEC constraint 7: every stage has a browser UI, and the terminal is only for starting the app. |
| D26 | 2026-11-25 | **Lead call** (planning lead): preview frames = 3 kept frames spread over the kept list (first, middle, last by name); "Other frames" picks 3 at random. Preview and Run each start one SAM worker process through `app/jobs.py`; the page shows the time per frame from the preview and an estimate for Run (seconds per frame × frames). | Spec §5 asks for 3 sample frames without saying which. A real estimate with warm-up and rolling average is S4 (spec, job control). |
| D27 | 2026-11-25 | **Lead call** (planning lead, QE PR 16 watch): still images stay byte-for-byte copies (D21); every place that reads pixels applies the EXIF orientation, and `sam_raw/` records the upright size. That includes S2's review-grid thumbnails (`app/stages/review.py`, which today make a sideways copy of a rotated still: QE PR 19, reproduced) and the blur and hash scores; S5's `export/images/` must hold upright pixels, so COCO boxes and `seg_masks/` sizes match the files. | Turning stills upright at ingest would break D21's byte-for-byte copy; one helper keeps SAM, masks and pages on the same image. |
| D28 | 2026-11-25 | **Lead call** (planning lead, D24): `min_mask_area_px` = 500 in the default `classes.yaml`. | S3 bite 3 bench (PR 22, DESIGN §Bench results): of 580 tiled urchin masks the smallest was 948 px; the 113 under 2500 px, cropped one by one, were real distant urchins except at most 2 unclear ones, and no small false masks appeared. 500 px only removes specks; a larger value would drop real far urchins. Nick can reverse it. |
| D29 | 2026-11-25 | **Lead call** (planning lead, D11): default prompts: kelp shoot (object) "young kelp", kelp (area) "kelp". | S3 bite 3 bench on 6 restoration-site frames from 2 videos (PR 22): "kelp stipe" found nothing; "young kelp" marked blades of real plants with no false masks; area "kelp" was tight but missed one dense dark patch; "kelp forest" covered open water. No prompt gives one mask per plant, so shoot counts need review in S5. n = 6 frames: re-check on more restoration footage. Nick can reverse it. |
| D30 | 2026-11-25 | Classes are added and edited through a form on the Labeling page (S3 bite 6, SPEC Q17); this replaces D25's text box. The form still writes `classes.yaml` (checked, atomic write, `yaml.safe_dump`), so the file stays the record and can still be edited by hand. | Nick, S3 builder chat 2026-11-25: editing YAML in a text box is too fragile; he wants a form like Roboflow's or Edge Impulse's. |
| D31 | 2026-11-25 | **Lead call** (planning lead, amends D22 rule 1): when a reviewed mask and an unreviewed mask overlap with IoU > 0.5, the reviewed one wins whatever the scores, and the pair is flagged for review; the unreviewed mask stays in `sam_raw/` but is not shown, counted or exported. Between two unreviewed masks, or two reviewed ones, the higher score still wins. | Spec §5: masks Nick already reviewed are never silently replaced. Under D22 rule 1 alone, a re-run's fresh duplicate with a higher score would hide a reviewed mask (QE PR 24). It matters from S5, when masks get reviewed; bite 4's `overlap.py` applies it now. Nick can reverse it. |
| D32 | 2026-11-25 | **Lead call** (planning lead, D4): job control is the package `app/jobctl/` with one queue for the whole app and one job at a time; job records persist in `<data_dir>/jobs/jobs.sqlite`, so a schedule and an unfinished job survive a restart. Extraction, SAM preview / estimate / run and playback copies all go through it; `app/jobctl` imports nothing labeling-specific (a test checks); `app/jobs.py` is removed in bite 2. | Spec §Job control: a separate worker process, survives the tab closing, reusable for training jobs; one queue keeps two GPU jobs apart (S1). Data folder, not the project, because the queue and the morning summary span projects. Nick can reverse it. |
| D33 | 2026-11-25 | **Lead call** (planning lead): a job is a worker process speaking `@@ {json}` lines (`loaded`, `item`, `done`, `paused`; S3's SAM worker emits `frame`, which bite 1b renames to `item`, and gains `paused`) and reading `pause` on stdin, or end of file when the app quits. Progress comes from the artifacts: a worker skips items whose output is on disk, so Resume runs the same params again. | S3's SAM worker already works this way and skips frames whose settings key is current; extraction already skips frames on disk (D19). One source of truth means no frame repeated or skipped after a crash. |
| D34 | 2026-11-25 | **Lead call** (planning lead): Pause ends the worker after the item in progress (the model is unloaded with the process); the app ends a worker that has not paused within 10 min. A job found running at app start becomes `interrupted` and the dashboard offers Resume or Cancel. Cancel keeps finished items. S3's Stop button becomes Pause. | Spec: pause frees GPU memory, a crash loses at most one frame, the app offers to resume. |
| D35 | 2026-11-25 | **Lead call** (planning lead): Estimate runs 1 warm-up + 5 frames taken spread over the frames Run would label and keeps their results; it replaces D26's preview-based estimate once it has run. Remaining time during a job = rolling average of the last 20 items × items left. | Spec numbers (1 + 5, rolling 20). Keeping the results means the estimate costs no extra SAM time. Nick can reverse it. |
| D36 | 2026-11-25 | **Lead call** (planning lead, SPEC Q10 memory guard): limits are one settings file for the laptop (`<data_dir>/jobs/settings.json`), copied into each job: device auto (NVIDIA, Apple GPU, CPU), threads half the cores, `nice` 10, pause between items 0 s, batch 1. The memory guard pauses a job when free memory is below a threshold the builder measures in bite 4 (during a tiled 4K run and a whole-frame 5.3K run) and proposes in the PR. The guard reads one named figure, which the builder picks in the bite 4 plan and measures and logs exactly as the guard reads it (on this laptop `vm_stat` "Pages free" showed 10.9 GB while `memory_pressure` showed 79 % free at the same time: QE PR 30); the lead logs the number here. A new library for reading free memory needs its licence read from PyPI metadata first; else `vm_stat`. | Measure, don't guess (D24): whole-frame SAM on 5.3K peaked at 26.7 GB Apple GPU memory on a 32 GB laptop, tiled 16.3 GB (S3 bench). |
| D36a | 2026-11-25 | **Lead call** (planning lead, D36): the memory guard reads psutil `virtual_memory().available` (free + inactive pages on macOS) and pauses below **2 GB** by default (adjustable on the Jobs page). | S4 bite 4 bench (PR 36, DESIGN §Bench results), real SAM 3 on the Apple GPU: lowest guard figure 3.5 GB on a tiled 4K run and 2.8 GB on a whole-frame 5.3K run; a 4 GB cut-off would pause an ordinary tiled run. `vm_stat` "Pages free" hit 0 GB in both, so it cannot be the figure. n = one 3-frame run per mode: re-check on a long run. Nick can reverse it. |
| D37 | 2026-11-25 | **Lead call** (planning lead): Start at / Stop by are clock times (next occurrence); the app must be running for them to fire, and the page says so. A start missed while the app was closed runs at the next app start if Stop by has not passed, else it shows "missed". Stop by pauses the job (Resume later), with reason "stop by". Offered on extraction and SAM Run, not on playback copies or Preview; SAM pre-screen (spec, deferred by SPEC Q6) gets Start at when it is built. | Spec §Overnight mode. A launchd service would fire without the app but is more machinery than the MVP needs. Nick can reverse it. |
| D38 | 2026-11-25 | **Lead call** (planning lead): keep awake = one macOS keep-awake process (`caffeinate -i -s -w <app pid>`) started by the app when a keep-awake job is scheduled or queued and ended (by its own PID only) when no such job is left. The reminder says plugged in and lid open; the page warns when `pmset -g batt` reports battery power. The app never changes power settings. | The man page on this laptop (read 2026-11-25): `-i` prevents idle sleep, `-s` system sleep, `-w` waits for a PID to exit, so a crashed app releases it. A scheduled job needs the laptop awake before it starts. Lid-closed sleep is not covered, hence the reminder; the builder checks the real behaviour through the app. |
| D34a | 2026-11-25 | **Lead call** (planning lead, Nick's S4 test: "not able to cancel the run and start a new one, I had to wait"): Cancel ends the worker at once (the frame in progress is dropped; finished frames stay); Pause still finishes the frame. Cancel also works while a job is pausing, and a pausing job says what it waits for. | Items are written under a temporary name and renamed, so killing a worker cannot leave a half-written item; only that item's time is lost. |
| D36b | 2026-11-25 | **Lead call** (planning lead, Nick's S4 test: "SHould it be on GPU instead?"): CPU fallbacks known to be harmless (first: `aten::_assert_async`) go to the job log only; any other fallback stays a warning on the job, worded "one step runs on the CPU (slower); SAM itself runs on the Apple GPU". | From the lead's note on Nick's screenshots (not re-measured by the builder): `aten::_assert_async` is a check with no maths; Nick's run took 67.7 s/frame against 63–66 s in the S3/S4 tiled 4K benches, and SAM used 14.46 GB of Apple GPU memory. |
| D36c | 2026-11-25 | **Lead call** (planning lead, Nick's S4 test: "it's pasuing itself"): a memory-guard pause is shown on the job everywhere with its figures and what to do; a job the memory guard paused resumes by itself once free memory has stayed above twice the limit for 60 s, so an overnight run does not stall until morning; the log and the summary record each pause and resume. A job paused by Nick, by Stop by or by Cancel never resumes by itself. | Twice the limit for a full minute keeps a job from pausing and resuming over and over while memory hovers near the limit. |
| D39 | 2026-11-25 | Third urchin type "black urchin" (SPEC Q18): a new class with the next free id, kind object, in `sam_group: urchin` (same prompt "urchin"), tagged `B` in label review. Its id is permanent; its name may change later. **Lead call** (planning lead): S5 lets a class be renamed with its id kept even after it has results, lifting S3's check that an id used in `sam_raw/` keeps its name (DESIGN §Planned for S3) for renames only; D6 keeps ids stable, and older exports' `classes.json` keep the old name. Nick can reverse it. Review is built to find outliers: `Tab` to the next untagged urchin with the viewer zoomed on it, a close-up panel, and "Tag all remaining as purple" per frame. | Nick, lead chat 2026-11-25: "we should add a third color for now / black, and later this name might change but it's certainly different from red and purple"; "most will be purple so I'd rather not need to click every single thing". Amends D18 (two types) and SPEC Q14 ("no third urchin class now"). The hourly packet's 2 urchin types are a later milestone's question. |
| D40 | 2026-11-25 | **Lead call** (planning lead): review state lives in `state.sqlite` (mask and frame review tables, action log for undo); `sam_raw/` gains only a stable `mask_id` per mask and hand-added masks (unit `added`). Export = `sam_raw` + review state. | Spec folder layout puts review state in `state.sqlite` and says re-export rebuilds from `sam_raw` plus the review state. Stable ids let a re-run keep reviewed masks (SPEC Q7). |
| D41 | 2026-11-25 | **Lead call** (planning lead, SPEC Q11): only accepted frames are exported; largest object % = largest object mask's pixel area / frame area; unknown = id 0; counts and cover from the final class map after review; classes not fully checked are listed per image (COCO `checked_classes`, a metrics column). | The packet's "largest single object as % of frame" is about how close an animal is: the mask measures that, a box overstates it. Id 0 was already set in D22. Nick can reverse it. |
| D42 | 2026-11-25 | **Lead call** (planning lead, SPEC Q9): the CVAT route is the COCO file with polygon outlines; nothing is imported back from CVAT in Build 1 (icebox). | Spec: no hand-editing of outlines in v1, export to CVAT for fine fixes; importing back is not asked for. The CVAT format claim is checked against CVAT's docs in bite 6. Nick can reverse it. |
| D43 | 2026-11-25 | **Lead call** (planning lead): splits group frames by site + dive date (from the file name, else the folder) and assign whole groups to come closest to 70 / 20 / 10 by frames, deterministically; with fewer than 3 groups the page warns and splits by video. | Spec: split by site and dive date so near-identical frames don't leak. A test set needs at least one group of its own. Nick can reverse it. |
| D44 | 2026-11-25 | **Lead call** (planning lead): export images are upright (copied as is when no EXIF rotation, else re-saved at quality 95); `seg_masks` are 8-bit PNGs of class ids. | D27 (COCO boxes and mask sizes must match the image files); JPEG quality 95 as for extraction (D17). |
| D45 | 2026-11-25 | **Lead call** (planning lead): area masks with straight edges at tile seams (Nick saw them on several S4 test frames) are fixed in bite 7 by comparing areas on the whole frame with tiles; the lead logs the pick. | `tiles.union_by_prompt` joins pieces but cannot add a piece the neighbouring tile missed, which leaves a straight edge. Areas are large, so the whole frame may be enough; measure first (time, memory: whole-frame 5.3K peaked at 26.7 GB, S3). |
| D46 | 2026-11-25 | **Lead call** (planning lead): "add a missed object" runs SAM 3's click / box prompt on the frame through the job module; if an add takes over 20 s the worker stays loaded while the Review page is open (10 min idle limit). | Spec §6. S1 showed SAM 3's click and box prompts work (3.1 lacks those weights, D10). One job at a time (D32). |
| D47 | 2026-11-25 | **Lead call** (planning lead, S5 bite 1, amends D31 and D40): a mask the reviewer deleted stays reviewed: it hides an unreviewed re-run mask of its own prompt / run unit at IoU > 0.5, and is itself never shown, counted or exported; masks of other classes at that spot are shown and follow D22 / D31 as usual (flagged on a clash). Among reviewed masks, kept beats deleted. Urchin type is stored as the mask's class id (purple, red or black urchin), not a separate column. | Spec §5: reviewed masks are never silently replaced, so a re-run must not bring back what the reviewer deleted. QE PR 44 (FAIL at `4e14d11`): first drafted for any class, which would hide a later real detection of another class; narrowed to the same prompt. Class ids already name the three types (D18, D39). Nick can reverse it. |
| D48 | 2026-11-26 | **Lead call** (planning lead, D45): area classes (rock, kelp) run on the whole frame scaled to 2016 px (`areas_whole_px: 2016` in `classes.yaml`; 0 = tiles as before); objects stay in tiles. A `classes.yaml` without the setting gets 2016 too, so existing projects switch as well and re-run their areas (only) on the next Run; setting 0 in the class form keeps tiles. | S5 bite 7 bench (PR 49), real SAM 3, 10 frames from 4 videos incl. 5.3K: seam pixels 1078 → 29 and 2110 → 91; 2–5 s per frame; peak Apple GPU 22.7 GB; whole-frame areas missed 2 of 10 frames (a rock-face close-up, a hazy algae patch) where tiles found only fragments. Nick can reverse it. |
| D49 | 2026-11-26 | **Lead call** (planning lead, S5 bite 7): the anemone prompt is "anemone" (was "sea anemone"); no confidence per class. | Same bench: urchins lost to an anemone mask under D22 rule 1: 27 of ~94 with "sea anemone", 6 with "anemone"; "sea anemone tentacles" took none but found almost no anemones. Anemone masks on urchins scored up to 0.93, so a per-class confidence would not separate them. The remaining 6 stay under the spec's "keep the higher score" and are fixed in review; whether urchin should beat anemone is a question for Nick. Nick can reverse it. |
| D49a | 2026-11-28 | **Nick, 2026-11-28** (lead's chat, "Go with suggestion"): urchin vs anemone keeps the spec's rule: where an urchin mask and an anemone mask overlap, the higher score wins (D22 rule 1); an urchin lost to an anemone is fixed in review (delete the anemone mask, add the urchin). | Answers D49's question for Nick. S5 bite 7 bench: 6 of ~94 urchins lost to "anemone". |
| D50 | 2026-11-26 | **Lead call** (planning lead, S5 fix): a project made before D39 has no black urchin, so its Review page has no B key. The Review page names each starting urchin type the project lacks and offers one button, "Add black urchin", which appends that class to the end of the project's `classes.yaml` (id 10 if no class or SAM result ever used it, else the next new id) through the usual checks; nothing else in the file and no SAM result changes. A type counts as present by name, or by id in the same group (renamed). | Found while Nick tested S5 on an older project. Smaller than a class-form offer: one route and one note, on the page where the key is missing. Adding a class to the urchin group does not change the group's settings key, so no re-run is needed. Nick can reverse it. |
| D51 | 2026-11-27 | **Lead call** (spec lead, 2026-11-27; proposed by the S6 builder, bite 1): Build 2's tools live in their own Python environments under `tools_dir`, outside the app's environment and outside git. `tools_dir` is an optional key in `config.local.toml`, default `~/NereusData/urchin_detector_pipeline/tools`. `convert-venv` (Python 3.11) is built with `uv` from `app/fit/toolchain/requirements-convert.txt`, the exact pins of the earlier "gate" environment; Vela has its own small environment. A job worker runs in the app's environment and starts tool steps as child processes with the tool environment's Python. Model definitions live in `app/modeldefs/`: plain PyTorch that imports nothing else from `app`, so the conversion environment (torch 2.13.0, CPU) and the trainer (the app's torch 2.10.0, Apple GPU) build the same model from the same code; weights move between them as a `state_dict`. Third-party model code is a git checkout at a pinned commit under `tools_dir/third_party/`, put on `sys.path` by `app/modeldefs/`; it is not pip-installed, so its own requirements file is not applied. Setting the tools up is a job with a button (bite 3), not a terminal step. | The app pins torch 2.10.0 and numpy < 2 (D7, `pyproject.toml`); the known-good conversion route needs TensorFlow 2.19.0, onnx2tf 1.28.8 and numpy 2.1.3 (`pip freeze` of `~/nereus_ml/venvs/gate`), and Vela pins its own flatbuffers. Not on the SSD: it is exFAT (`diskutil info`), which cannot hold a Python environment's links. The earlier work imported YOLOX the same way (`yolox_urchin/model.py`). Measured: `convert-venv` 2.2 GB, each Vela environment 28 MB. SPEC constraint 7 (browser only). Nick can reverse it. |
| D52 | 2026-11-27 | **Lead call** (spec lead, 2026-11-27; proposed by the S6 builder): compilers. Every cell of the table states the compiler and its version. **N6:** ST Edge AI Core 4.0.0 (`v4.0.0-20500`), run as the earlier work did: OpenMV's `tools/modelc.py` inside the `firmware-builder` container with `~/openmv-sdk-1.6.0-linux-x86_64` and the OpenMV tree (`7d4dbf7`), now mounted read-only; Docker must be running. The paths and the image name are settings under `[fit]` in `config.local.toml`. **4.1.0 is not installed:** running ST's macOS installer was refused by the builder session's permission system (2026-11-27); its terms were read first (SLA0044 Rev 7; see `THIRD_PARTY_LICENSES`). Moving to 4.1.0 is one later change, compared against these numbers; it waits for Nick. Staying on 4.0.0 (SLA0104, already on the laptop from Nick's earlier work) is part of this Lead call: Nick's yes of 2026-11-27 names 4.1.0's terms. **AE3:** Arm Vela 5.0.0 from PyPI, run natively with OpenMV's `tools/vela.ini` and the arguments of `compile_model.sh` (`--system-config RTSS_HP_DTCM_MRAM --accelerator-config ethos-u55-256 --memory-mode Shared_Sram --optimise Performance`). Vela 5.2.0 is installed beside it for comparison only. **Pi:** the 8-bit TFLite file itself, run with LiteRT (`ai-edge-litert` 2.2.0, in `convert-venv`); ONNX Runtime and ncnn are tried in bite 3c; the pick is S7's, by measurement. | One variable at a time (CLAUDE.md value 5): the route that produced the measured boards' models is kept, and reproduces byte for byte (Bench results, S6 bite 1). OpenMV's current SDK (1.7.3: the `SDK_VERSION` file on `openmv/openmv` master) still bundles ST Edge AI Core 4.0 and Vela 5.0.0 (`openmv/openmv-sdk` master, `tools/downloads.cfg` and `tools/build.sh`; all read 2026-11-27), so 4.0.0 / 5.0.0 are what the cameras' firmware is built against. Vela 5.2.0 also places every operator on the NPU but estimates 12.2 ms where 5.0.0 says 28.1 ms and the board measured 24–26 ms (`STAGE1.md`). Nick can reverse it. |
| D53 | 2026-11-27 | **Lead call** (spec lead, 2026-11-27; proposed by the S6 builder): the `models/` layout in §S6 as built. A trained model is `projects/<name>/models/<model id>/` (the spec's folder); an untrained candidate is `<data_dir>/fit/<arch key>/` with the same `recipe.json`, `int8/` and `targets/<camera>/` inside. `<model id>` is `m<number>-<arch key>`, numbered per project and never reused. `<arch key>` is readable and built from the recipe's architecture part: `<family>-<size>[-<variant>]-<input px>-c<classes>`, for example `yolox-nano-conv-256-c5`. | "What runs where" needs no project and no trained model (spec §First result), so untrained results cannot live in a project. The same inner layout lets one `convert` job serve both (spec stage 11). A trained model's placement is expected to equal its untrained sibling's but is compiled again, not assumed: the earlier trained export had 119 steps against 118 untrained. Nick can reverse it. |
| D54 | 2026-11-27 | **Lead call** (spec lead, 2026-11-27; proposed by the S6 builder): a recipe is one JSON file, `recipe.json`, in two parts. `arch` (all S6 needs, and what the arch key is built from): `kind` (detector / segmenter / instance), `family`, `size`, `variant` (for example `{"stem": "conv"}`), `input` [height, width], `classes` (the list of class names; untrained candidates use the five Build 2 classes, plus "other" for the segmenters), `outputs` (the raw output maps and how they decode), `code` {repo, commit}, `licence` and `licence_mark` ("Roboflow licence" or none). `train` (S8 fills it; absent for untrained candidates): dataset version, tiling, epochs, augmentation preset, starting weights, seed, library versions, device. Tiling sits in `train` / evaluation, not in `arch`: a tile is just an input of the `arch` size. | Spec: "model type × size × input size × tiling" is one recipe, and every run records what made it. Splitting it keeps the fit result tied to what the compilers see (architecture and input size) while training settings change freely. Nick can reverse it. |
| D55 | 2026-11-27 | **Lead call** (spec lead, 2026-11-27; proposed by the S6 builder): the untrained fit check uses seeded random weights and 20 seeded random-noise calibration images, not real frames. A trained model is calibrated with frames from its dataset version's training split (S11). | Spec stage 11: for the untrained check "calibration frames only set value ranges". The earlier gate calibrated with DUO frames; DUO is fenced (Nick, 2026-11-27), and S6 has no dataset version yet. Measured: with noise calibration the same architecture still places with 0 software steps (Bench results). Nick can reverse it. |
| D56 | 2026-11-27 | **Lead call** (spec lead, 2026-11-27; proposed by the S6 builder, bite 2a-ii): a recipe's `arch` part gains `export`: {`env`: the tool environment that builds and exports the model, `opset`: the ONNX opset, `simplify`: whether the ONNX file goes through onnxsim before the 8-bit step}. Default (YOLOX, the known-good route): `convert-venv`, 13, no. RF-DETR: `rfdetr-venv` (the conversion pins plus `rfdetr==1.9.4`; `app/fit/toolchain/requirements-rfdetr.txt`), 17, yes. `export` is not part of the arch key. For model code that is a pip package, `code.commit` holds the pin as `pip:<name>==<version>` instead of a git commit; the convert job checks the installed version against it. | RF-DETR is a pip package that needs `transformers`; adding it to `convert-venv` would change the known-good environment (D51, value 5). Its own exporter uses opset 17 (`rfdetr/export/_onnx/exporter.py`). Measured: onnx2tf 1.28.8 fails on RF-DETR's raw ONNX and converts it after onnxsim. Nick can reverse it. |
| D57 | 2026-11-27 | **Lead call** (spec lead, 2026-11-27; proposed by the S6 builder, bite 2b): segmenter candidates. Three, as TRACKER asks: torchvision LR-ASPP and DeepLabV3 on MobileNetV3-Large (BSD-3-Clause, stock, scores at the input's size), and a plain conv net of this project's own (`plainseg`, sizes `s` 53 k and `m` 127 k parameters): depthwise-separable convs with ReLU6, add, nearest upsampling only, scores at 1/4 of the input. All at 256 px with six classes: the five Build 2 classes and "other" last. The exported module returns raw scores; the largest score per pixel is taken outside the model. `plainseg` is this project's own untrained design: it answers "can a segmenter place on the NPU", it is not a published model with a known accuracy, and its widths are a first guess; whether it learns well is S10's question. The app says so wherever it shows it (`arch["note"]`). | Spec: the torchvision models are the candidate first segmenter with "NPU fit unproven"; MobileNetV3 has hard-swish, squeeze-and-excite and bilinear resizing, which may fall back. The plain net is built only from layer types the earlier work saw both compilers place for YOLOX-Nano (`compile_gate_report.md`), so the table has one segmenter with a fair chance of full placement, and Nick's own plain conv nets are fine by the spec. % cover does not need per-pixel scores, and a 1/4 map is 16× less output to move. Argmax outside the model keeps one more operator off the NPU question. Nick can reverse it. |
| D58 | 2026-11-27 | **Lead call** (spec lead, 2026-11-27; proposed by the S6 builder, bite 2c): instance-segmenter candidates. RF-DETR-Seg Nano (Apache-2.0; 312 px stock, 100 boxes, masks at 1/4 of the input; 33.3 M parameters) and one small conv one of our own: YOLOX Nano / Tiny with a prototype-mask branch (`yoloxproto`: 16 prototypes at 1/4 of the input plus 16 coefficients per box; masks are assembled outside the model; 0.97 M and 5.2 M parameters). The published small conv instance segmenters of the spec's list are not built in this bite: YOLACT's models use ResNet-50 / -101 or Darknet-53 backbones (its readme); RTMDet-Ins-tiny (Apache-2.0, 5.6 M parameters per mmdetection's `configs/rtmdet/README.md`) and SparseInst need the mmdetection and detectron2 stacks installed, which is a bite of its own (2c-ii) inside the instance segmenter's "about a day" budget. | The table's question for a conv instance segmenter is whether a detector plus a mask branch places on the NPUs; `yoloxproto` asks exactly that with the layers YOLOX already places, and needs no new install. It is this project's own untrained design, not a published model with a known accuracy, and has no training code; the app labels it so wherever it shows it (`arch["note"]`: "our own untrained design … not trained anywhere yet"). If it is the one that runs, S10 decides between training it and RTMDet-Ins. Nick can reverse it. |
| D59 | 2026-11-27 | **Lead call** (spec lead, 2026-11-27, message to the S6 builder; S6 bite 2d): RF-DETR Atto, Femto and Pico (`rfdetr-plus` 1.3.0, PML 1.0) go through the untrained fit check now: built with no weights, with the network refused, no frame through the package, every recipe and result marked "Roboflow licence" (`app/modeldefs/rfdetrplus.py`; own tool environment `rfdetr-plus-venv`). `check()` refuses such a recipe without the mark. Trained PML weights and any frame through that package stay out until Nick answers two things that are with him: whether his Roboflow plan covers these models, and what usage reporting it asks for (PML section 4). | Nick: "I have a robo flow account and agreed to their use terms so we are good to go for testing" (spec answer 11; SPEC hard constraint 6). What the package sends out, as TRACKER 2d asks: read statically, no telemetry, licence-check or upload code; a default build downloads two weights files (RF-DETR's from repo.roboflow.com; the backbone's from the Hugging Face Hub when no RF-DETR weights are named), so the build uses the package's own `force_no_pretrain`; measured with every connection and name lookup refused: 0 network attempts (Bench results). A builder cannot see Nick's account, so the plan check is his. Nick can reverse it. |
| D60 | 2026-11-27 | **Lead call** (spec lead, 2026-11-27; proposed by the S8 builder, bite 1; amends the spec's "frames by reference": frames are stored once per project by content hash, because the export is rebuilt each time): a dataset version is `datasets/v<N>/` with a `manifest.json`, its own copies of the export's label files, and frames named by content hash, stored once per project in `datasets/images/`. Versions are built under a temporary name, renamed, and never changed or removed by the app. The version's hash covers classes, label files, frames, groups and outside sources, not its number, name or date. | Spec stage 7: models train on a version, "never on whatever the export is today". The export is rebuilt from scratch each time (D41) and frames can be rejected later, so a path into `export/` or `frames/` is not a frozen reference; exFAT has no hard links. Labels are small, images are not: copy labels per version, images once. Nick can reverse it. |
| D61 | 2026-11-27 | **Lead call** (spec lead, 2026-11-27; proposed by the S8 builder, bite 1; a gap in the spec): splits across versions are carried by frame first (by file name, from the newest earlier version that holds the frame), then by group the same way; new groups are dealt toward 70 / 20 / 10 from the carried counts. When the export's grouping changes from video to site + dive date and a dive straddles splits, old frames stay where they were and the dive's new frames go to its most held-out split (test, then valid, then train); the Datasets page lists such groups. | Spec stage 7: one fixed test set; every group keeps its split. A frame that was ever a test frame must never become a training frame, or an older model's test score and a newer model's training set overlap silently; the other direction only shrinks training data. Nick can reverse it. |
| D62 | 2026-11-27 | **Lead call** (spec lead, 2026-11-27): YOLOX's published COCO weights are not offered in S8. A run starts from scratch or from a model pre-trained in the app on allowed outside sources; `THIRD_PARTY_LICENSES` says why. | The repository states no licence for the weights apart from its Apache-2.0 `LICENSE`, and COCO's terms leave the images under Flickr's terms: the weights' licence is not verified as permissive (SPEC constraint 6; spec "Models that are safe to use": code, weights and data are three checks). Nick can reverse it. |
| D63 | 2026-11-27 | **Lead call** (spec lead, 2026-11-27; stricter than the builder's proposal): RF100 underwater-objects is listed on the Datasets page but cannot be switched on; it shows "waits for Nick: same image lineage as DUO". Urchinbot is the default outside source. | RF100's own record says CC BY 4.0 and GO, but its images are URPC contest images, the lineage of the DUO set that Nick ruled out (2026-11-27). A licence question is Nick's; the lead batches it for him. Nick can reverse it. |
| D64 | 2026-11-27 | **Lead call** (spec lead, 2026-11-27): the "fully checked" rule stays as the spec has it. When a version would train on 0 objects of a chosen class because no frame is fully checked for it, the Datasets page says so in one line with what to tick on the Review page; Freeze still works. Nothing under `app/review/` changes. | Found on the real S5 project: no class was marked fully checked on any detector frame, so training would have seen nothing without a word of warning. Fewer clicks for marking is a Build 1 question the lead takes to Nick. Nick can reverse it. |
| D64a | 2026-11-28 | **Nick, 2026-11-28** (lead's chat, "ho with suggestion"; amends D64): accepting a frame on the Review page (`Enter`) also marks every urchin type (purple, red, black: the classes of a `sam_group`) and sea star fully checked, unless the reviewer unticked that class on this frame (their newest tick / untick step for it in the review log is an untick). Ticks set by hand are kept; undoing the accept takes the new ticks back. | Spec §6 "fully checked". No frame of the S5 test project was ticked, so training skipped classes everywhere (D64). Reviewing a frame for urchins and sea stars is what accepting it means. |
| D80 | 2026-11-27 | **Lead call** (Build 2 lead 2): decision numbers. S8 keeps D65–D69, S6 continues from D70 to D79, S7 uses D80–D89, so parallel PRs do not take the same number. | Two sprints write DESIGN rows at the same time; one number range per sprint avoids clashes. |
| D81 | 2026-11-27 | **Lead call** (Build 2 lead 2; S7 design): the bench runner. A job kind `bench` on `app/jobctl/` (`app/bench/`). Its worker reaches the bench Pi over ssh only; a small bench agent (`app/bench/agent/`, plain Python 3, no app imports) is copied to a folder on the Pi and does the board work there: the cameras through mpremote's serial transport and raw REPL (the earlier `SerialBoard`), the Pi's own runs through the runtime under test. Agent and worker speak JSON lines. One interface, `Board` (info, load, time, load-several, reset), with three kinds: `pi`, `n6`, `ae3`, plus `FakeBoard`, used in every test and by builders and QE. Bench units are listed in `config.local.toml` under `[bench]` (ssh host alias, which camera kinds hang on it, a `field_units` list refused by name); with no `[bench]` table only the fake board exists; any unit not listed is refused. The agent finds each camera by asking it (`omv.board_type()`), one operation at a time on the AE3 with no retry loop. Every change on the rig (a file copied, a model area written, a package installed) is appended to `<data_dir>/bench/rig_log.jsonl` before and after it, with what undoes it. | SPEC constraint 9 and the spec's stage 12 ("Bench units only", fake board for builders and QE, a rig log that keeps the restore steps true). The cameras hang on the Pi's USB (rig inventory 2026-11-27: `/dev/ttyACM0`, `/dev/ttyACM1`), so the Pi has to run the board side; mpremote and dfu-util already ran there for the backup (rig log). Reuse: `SerialBoard`, `discover.py`, JSON-line results (`hil_board.py`: base64 hard-faults the N6). Nick can reverse it. |
| D82 | 2026-11-27 | **Lead call** (Build 2 lead 2; S7 design): load routes. **N6:** models load only from the model area: build one ROMFS0 image that holds the board's own vendor models plus ours (the `build_romfs_n6.sh` method), write it with `dfu-util -a 3 -D`, verify by reading it back (compare capped at the image length) and by listing `/rom`; alt 0 is never written. **AE3:** a file that fits the heap check (file size under the measured free heap, from `gc.mem_free()` before the copy) goes to `/flash` with mpremote, its size and sha256 checked on the board before `ml.Model` opens it (a truncated file hangs the AE3); a larger file goes into a ROMFS0 image the same way as the N6 (our own build script on OpenMV's `mkromfs.py`; Vela run again with the OSPI profile, which adds about 2 ms: `STAGE1.md`), and the file's route is recorded with the run. **Pi:** the model file is copied to the agent's folder. Firmware is not changed unless a route needs it, and then it is a rig-log change with its undo. | `ml/README.md` :115-157, `build_romfs_n6.sh` :7-19, `pi/ae3_flash/README.md`, `docs/SPEC.md` :379-400 of the earlier repo (helper's read, 2026-11-27; the builder re-reads them). "Anything, restore after" (Nick, build2 spec answer 13); the rig backup holds both cameras' partitions. Nick can reverse it. |
| D82a | 2026-11-27 | **Lead call** (Build 2 lead 2; amends D82's N6 route): our ROMFS0 image is the board's own entries from the rig backup (`cameras/n6/dfu/n6_ROMFS0.bin`), copied byte for byte and in their order, plus ours after them, encoded as OpenMV's `tools/mkromfs.py` does. Known-good first: re-encoding the backup's entries must reproduce that image exactly. Second gate, on the laptop, before any write: the ST version marker of our compiled models must match the vendor models' in the backup; if they differ or it cannot be told, stop and report. No rig write without a reviewed card. | The board's ROMFS0 (firmware OpenMV v5.0.1-2.gbe78cb31ce, built 2026-10-24) holds 7 vendor models and 3 label files (10,000,600 B), not what OpenMV's current `romfs_config.json` lists (10 models and 3 cascades), and its models' sizes differ from the earlier work's; rebuilding from the tree's config would change the board's vendor models. Nick can reverse it. |
| D82b | 2026-11-27 | **Lead call, lead 2** (PR 123): a restore-only N6 card comes before card 4. It writes the backup's ROMFS0 bytes (already on the board) and checks the write, the read-back and the boot (`/rom` equal to the backup's listing); card 4 waits for its PASS. The route supports it: a card with "Restore only" (N6 only, no model files) runs `restore()` and nothing else. | The restore steps were never rehearsed (RESTORE.md, gap 5); rehearsing the way back with bytes the board already holds tests it before anything new is written. Nick can reverse it. |
| D82c | 2026-11-27 | **Lead call, lead 2** (PR 123): every N6 card ends with ROMFS0 restored from the backup and read back, pass or fail, so the board is left as found; card 4 states this. The job does it itself after its last window, at Pause, and after a stop rule (unless that stop rule is `restore_failed`); a failed end-of-card restore is `restore_failed`. Cancel ends the worker at once, so after a Cancel the restore-only card is run. | SPEC constraint 9 (restore the rig to the backup at the end) and Nick's "anything, restore after". Nick can reverse it. |
| D82d | 2026-11-27 | **Lead call, lead 2** (after PR 123): the N6 route ends every card with a hard reset (`mpremote reset`) of the booted board, after the end-of-card restore, so its own `main.py` runs again and the board is left as found. Nothing is asked of the board afterwards (an `exec` would stop `main.py` again). A board in its bootloader is not reset (a restore-only card boots it); a failed reset is a stop rule (`no_answer`). Not a rig-log change: nothing stored on the board changes. | D82c ("the board is left as found") and QE 10's point 5 on PR 123: the route's own `exec` calls stop the board's `main.py`, which a restore alone does not start again. Nick can reverse it. |
| D82e | 2026-11-27 | **Lead call, lead 2** (after QE 10's card 5 check): the N6 images (ours, about 11 MB, and the backup's 24 MiB partition) are not copied into every run folder. Each is stored once in `<data_dir>/bench/n6_images/<sha256>.img`, and the run records its path and sha256. | A copy per run adds 35 MB a run to the data folder for bytes that are named by their sha256 anyway. Nick can reverse it. |
| D82f | 2026-11-28 | **Lead call, lead 2** (bite 4c, the stock N6): an N6 card may name a whole ROMFS0 image to write in place of our built one. It is OpenMV v5.0.1's own `OPENMV_N6/romfs0.img` (12,577,076 B, 17 entries, from `firmware_v5.0.1.zip`, sha256 1338b960… = GitHub's digest, kept at `<data_dir>/bench/firmware/v5.0.1/`, never in git). Its /rom models are timed in it. The image must lie under the data folder, fit the 24 MiB model area, re-encode to itself, and hold the card's models; it is checked on save and again before the write. "The board as found" stays the 2026-11-27 backup: every such card still ends with the backup's ROMFS0 restored and read back (D82c), then a hard reset (D82d). The firmware (alt 1) is not changed in this bite. | Cards 6-8: `ml.Model` resets the board, with our model and the vendor's. The board's firmware is our own October build: stock v5.0.1 plus one `#define` for tag25h9 (rig eval 2026-10-23, RESULTS.md :10-16; the backup's alt 1 begins with that build's firmware.bin, sha 273be3fa…). Its ROMFS0 is not v5.0.1's: its fomo is 88,616 B, the stock one 64,064 B. So the stock model area goes first, one variable at a time. Licences of the stock build (README at tag v5.0.1; no LICENSE file there): MIT, with GPL parts (AGAST is on in the N6 build), components for non-commercial use on official OpenMV hardware, and ST's SLA0044 for its AI runtime (use on ST parts). Fine for a bench tool, not for shipping. Nick can reverse it. |
| D82g | 2026-11-28 | **Lead call, lead 2** (after card 10; Nick wants the N6 on stock, the lead's chat): every N6 card ends with OpenMV v5.0.1's own `romfs0.img` in ROMFS0 (12,577,076 bytes, 17 entries, sha256 16a4e3bc…85f1; `<data_dir>/bench/firmware/v5.0.1/romfs0.img`), written by the alt 3 route, read back capped at its length, booted, `/rom` equal to its listing: the target of D82c's end-of-card restore and of every built-in restore, for a real unit (`open_board`). The rig backup's ROMFS0 (the October state) stays the way back to before the bench work: the stock restore's rig-log undo names it (RESTORE.md "N6: restore a partition"), and a restore-only card may name it as its target (`restore_to: backup`, shown on the card page and in the rig log; QE PR 148, SPEC hard constraint 9), which writes the backup's whole partition. A missing or changed stock file sends nothing. The stock image is shorter than the partition: the bytes after its 12,577,076 keep what was there before, and /rom is read from the image's own header, so the read-back (capped at the image's length) and the /rom listing are the checks. Not changed by this call: a load still builds its image on the backup's entries plus ours (D82a). | Card 10 (QE 11): with the stock image `ml.Model` returned on the vendor fomo for the first time on this N6. One variable at a time: the board stays on the stock model area between cards. Nick can reverse it. |
| D82h | 2026-11-28 | **Lead call, lead 2** (after P2 ran the N6 cleanly in one exec; the open TRACKER item "D82a vs D82g"): on stock, an N6 load builds its ROMFS0 image from the stock image's entries (OpenMV v5.0.1's `romfs0.img`, the D82g target: 17 entries, byte for byte and in their order) plus ours, and the card ends restored to stock. A card that ends on the backup (a restore-only card with `restore_to: backup`) still builds on the backup's entries (D82a). The base is checked before anything is sent: the stock file's sha256 and its re-encode (D82f); a name of ours already in the stock image is refused. (`N6Board.base`; S7 builder 5.) | Since D82g every N6 card ends on stock, so a load built on the October entries put on the board, for the length of a card, a model area that is neither its start nor its end, and the October vendor models are not v5.0.1's (builder 4's findings). Built on stock, the only change a card makes is our file. Laptop check: the stock image + YOLOX Nano 256 (N6 file) is 13,771,608 B of 25,165,824, the 17 stock entries unchanged, re-encodes to itself. Nick can reverse it. |
| D82i | 2026-11-29 | **Lead call, lead 6** (S7, before card 37: the first N6 timing on a second unit, a factory v5.0.0 N6): the N6 base is per unit. `[bench.units.<unit>.n6_base]` holds the path of that unit's ROMFS0 read-back (alt 3, the partition plus dfu-util's 4 padding bytes), its sha256 and its firmware version. On such a unit, our image is built on that base's entries (D82a) and every N6 card ends with exactly that partition written back and read back (D82c). A card that asks for the stock v5.0.1 image there is refused: D82g's stock end is the bench rig's, and v5.0.1's ROMFS0 on v5.0.0 firmware would leave the unit in a state nobody reviewed. The card records the base, and Run is refused if `[bench]` changed it since. A unit without `n6_base` keeps the rig's base (the 2026-11-27 backup) and D82g's stock end, unchanged. QE 14 (PR 180): on a base unit the rig log's undo texts (the write's and the restore's) name that base (path, sha256 prefix, firmware) and say RESTORE.md's rig backup is another unit's; the base's path must lie outside the repository. `[bench] n6_dfu_serial` stays one per config: one N6 unit per bench app (unit 2 has its own, bench_app_3); a config that lists two N6 units needs a per-unit serial first. | QE 13's card 37 pre-review (blocker 2: `n6_board.py` :32-45 tied to the bench rig's backup and v5.0.1). Nick can reverse it. |
| D83 | 2026-11-27 | **Lead call** (Build 2 lead 2; S7 design): the timing method. One fixed input per model: a seeded synthetic image at the model's input size, sent as a file (spec method A; an untrained model's time does not depend on the pixels). On a camera: load, 2 warm-up `predict` calls, then `time.ticks_us()` around N × `predict` (default N = 300, the earlier windows), `gc.mem_free()` before load, after load and after the window. Ms per inference is the model's own time; image-to-tensor work is timed apart and shown apart. A card runs at least 3 windows, and the cell shows the median and the spread; a single window never fills a cell (team rule: no recommendation from n = 1). On the Pi: the same N and windows, `time.perf_counter_ns()` around the runtime's invoke, peak memory from the process's `VmHWM`, threads fixed per run and recorded. | `deploy_probe.py` :28-38, `ae3_npu_bench.py` :117-124 and 210, `POWER_RIG.md` :40-41 ("a 30-run window is <1 s") of the earlier work; build2 spec §12 and team rules §9. The earlier numbers (N6 10.6 ms, AE3 26.4 ms for YOLOX Nano) are the known-good check: the first card on each camera re-measures that model before any new one. Nick can reverse it. |
| D83b | 2026-11-27 | **Lead call, lead 2** (after card 6): the N6's timing runs in steps. Each stage is its own `mpremote exec` and prints its marker: 1 imports, 2 `m = ml.Model(path)`, 3 `m.input_shape`, 4 the seeded image, 5 one `predict`, 6 the N timed predicts. Stage 1 starts from a soft reset; stages 2-6 use mpremote's `resume`, so the board keeps their state. A failure names the last stage that answered: `board_reset` when the N6 then shows its bootloader or its port is gone, `script_failed` with the board's own words otherwise, `no_answer` on a timeout. A card may also name models already in the N6's /rom (a vendor's), timed with no write at all. | Card 6 (job 113): our image loaded and /rom listed it, then the one-exec timing script reset the board into its bootloader within 2 s with no traceback, so the failing statement could not be told. QE 10's card 6 check: the vendor-model control isolates our script from our model. Nick can reverse it. |
| D83d | 2026-11-28 | **Lead call, lead 2** (after card 8, QE 11's run check): the end step's hard reset first gives an N6 that reset itself up to 10 s (`SETTLE_S`) to answer on its port, asking once a second, before it judges what is there (port, bootloader or nothing). When the end step fails after a stage failed, run.json keeps the first error's `stage`. | Card 8: the port dropped at stage 4, the bootloader showed 0.5 s later, and the board came back as its port 2.7 s after the drop on its own; the job had looked for the bootloader before it showed, so a reset read as a hang (`no_answer`). The stage was then only in the error text. Nick can reverse it. |
| D83e | 2026-11-28 | **Lead call, lead 2** (the hang probe; builder 4's proposal, `S7_builder4_hang_probe_proposal.md` in the lead's notes): a camera card (N6 or AE3) may time in **one exec**: every timing stage of D83 joined into one `mpremote exec`, one session, as the earlier work's `ml/deploy_probe.py` ran, instead of one `mpremote ... resume exec` per stage. Each stage still prints its marker, so a failure is named by the last marker that came (`one_exec: true` in the stop's detail; `printed: true` when every marker came and the exec did not end). The timing records `one_exec`. First use: card P1, the AE3 at 320 px, the model and statements of card 13b. | Card 10 (N6) and card 13b (AE3, 320 px) both stopped answering the raw REPL right after a stage that answered, with no USB drop, and the exec end slowed first (60 s; 4 s). The per-stage reconnect is the one thing our method does that the earlier, working method did not. One variable: P1 changes only that. Completes = our method; hangs at the same point = the board or the model. |
| D83f | 2026-11-28 | **Lead call, lead 2** (after P1, P2 and cards 17a/17b timed every window in one exec): an N6 or AE3 card that times something times in **one exec** by default (D83e); "per stage" (one `mpremote ... resume exec` per stage, D83b) stays as a card option for diagnosis. Every such card records `one_exec` true or false. A card saved before this has no `one_exec` and keeps the meaning it was reviewed with: per stage. (`card.build`'s `per_stage` box; S7 builder 5.) | One exec opens fewer new mpremote sessions per card, and every one-exec timing window so far completed (P1, P2, cards 17a and 17b), where per stage hung after a stage that answered (cards 10 and 13b). But a new session after model work can still hang: card 17b timed its 3 windows in one exec, then the end step's next session got no raw REPL. The cause is not known (n small) and is under diagnosis (the session-hang probe, Q0-Q3). Per stage still pins a hang to its stage, so it stays for diagnosis. Nick can reverse it. |
| D83g | 2026-11-28 | **Lead call, lead 2** (after Q3): an AE3 card that times its /flash file in one exec **ends in its last exec** by default (D83e's Q3 option, PR 156): the last timing also removes our file, lists /flash and resets the AE3 inside that exec, and the end step then only lists /flash in a fresh session (QE PR 156). The card's End choice is "the default", "in the last exec" or "in a new session after the windows" (`end_in_exec` = "", "on", "off"; an "off" card records `end_in_exec: false`). Where it cannot be, the default is a new session: short sessions after the windows (Q1) and "free the model first" (Q2). Asked for ("on") where it cannot be, it is refused as before. A card saved before this keeps what it was reviewed with. | Card Q3 (bench app 2, card 8, AE3, YOLOX Nano 256, /flash, one exec, end in exec): 3 of 3 runs done, `~/NereusData/urchin_detector_pipeline/bench_app_2/bench/20261128-145605-card8`, `-145925-card8`, `-150219-card8` (each run.json: outcome done, `end_listing` present; timing.jsonl window 3 carries `end`), read by builder 6; QE 12's run checks (`QE12_card_Q3_run_checks.md` in the lead's notes): the removal and reset inside the last exec, then the fresh sessions all answered, about 0.86 s each. So the cleanup no longer needs a new session after model work (card 17b's stall point). Three passes are not evidence that the stall is avoided (QE 12); the rate is Q0-Q2's question. Nick can reverse it. |
| D83h | 2026-11-28 | **Lead call, lead 2** (QE 12, after Q3): on a card that ends in its last exec, that last window is **reported apart and never in the median or the spread**. Builder's reading, so that D83's 3 windows still give a median: such a card times one window more than its `windows`, the end window (`end_window: true` on the card and on its timing.jsonl line). The run summary gives the median and spread of the card's windows and `end_window_ms` apart; the card page shows it under the spread as "end window (apart, not in the median)". | The same three Q3 runs (D83g), timing.jsonl, read by builder 6: windows 1-2 at 25.584 / 25.585, 25.590 / 25.585 and 25.585 / 25.583 ms; window 3 (the one whose exec holds the end stage) at 25.154, 25.149 and 25.152 ms, 0.43-0.44 ms faster in all three, and its free memory after load 480 B lower (QE 12's run checks). Not explained (n = 3), so not like for like with the others. On a card of several models, every model's extra window is marked `end_window` and left out of that model's median, though only the last model's exec holds the end stage: each model's median then has exactly the card's windows (QE 12, PR 159). Nick can reverse it. |
| D83i | 2026-11-28 | **Lead call, lead 2**: numbers that are compared (the combined view, the bench tables, S7 bite 8's cells) come only from the **plain timing script**: on a camera, one exec with no extra stage; the Pi has one script. A card with "free the model first" (a 7th stage in every window), short sessions (the probe), "CSI first" (two stages before `ml.Model` on the N6, D83c; QE PR 161) or per-stage timing is a **diagnostic**: shown, labeled, never in a median that is compared (`app/bench/run.py` `diagnostic`; the card page labels such a run; the combined view lists them in the cell and leaves them out of the figure). This supersedes D99 (2)'s per-stage fallback: a board with only diagnostic runs shows "only diagnostic runs", no figure. Builder 6's two RECs, accepted by lead 2 (keep D83i strict): the supersession of D99 (2) above, and an end-in-exec card's windows are plain (its end stage is only in the end window, which D83h already keeps apart), so its windows are compared; otherwise D83g's default would make every AE3 card a diagnostic. With it, a window whose timing line carries the end stage (`end`) is apart also on a card run before D83h (the three Q3 runs: 2 windows left, so no median, D83). QE PR 161, builder's reading: an AE3 run's route is part of its method ("one exec, /flash" or "one exec, ROMFS0": the /rom file is another Vela compile, OSPI), never mixed in one median; the board's figure is /flash when it has one (a file under the heap check goes there, D82), and a ROMFS0 run gets its own value beside it. | QE 12's Q0-Q2 run checks (`QE12_card_Q0_Q2_run_checks.md` in the lead's notes): the same model, input and N gave 25.58 ms in the plain one-exec script (Q0, Q1, and Q3's windows 1-2), 24.91 ms with "free the model" in the script (Q2), 25.15 ms with the end stage (Q3 window 3) and 24.97 ms per stage (card 11): up to about 0.7 ms, 2.7 %. The Q3 windows were read by builder 6 (D83g); the Q0-Q2 runs were not. Nick can reverse it. |
| D83c | 2026-11-28 | **Lead call, lead 2**: an N6 card may tick "CSI first". Its timing then has two stages between the imports and `ml.Model` ("csi start", "csi snapshot"): `import csi`, `csi0 = csi.CSI()`, `reset()`, `pixformat(csi.RGB565)`, `framesize(csi.QVGA)`, `time.sleep_ms(400)`, `snapshot()`, the earlier work's `ml/deploy_probe.py` set-up. The snapshot is only taken: the input stays the seeded image (D83a). | The earlier probe, run on an N6, set the camera up before `ml.Model`; the next card reproduces that shape on the vendor's `fomo_face_detection.tflite` with no write, to tell whether the board needs it. Nick can reverse it. |
| D83a | 2026-11-27 | **Lead call, lead 2** (PR 123): on the N6 the input image is made on the board from seed 0 (every byte of its buffer from one LCG, `synthetic_bytes`), not sent as a file. The board reports the buffer's sha256, and a window is refused (stop rule `input_differs`) unless it matches the laptop's image from the same generator and seed. | Nothing is written to the camera's `/flash` for an input; the sha256 shows the board timed the input the laptop says it did (D83: an untrained model's time does not depend on the pixels, but the input must be known). Nick can reverse it. |
| D84 | 2026-11-27 | **Lead call** (Build 2 lead 2; S7 design): the test card. A card is data (`card.json`) and a page: question, units, models (files and their sha256), frames, windows and N, metric, pass bar, stop rules, cost (time), who wrote it and who reviewed it. Run is refused without a saved card, and the card is saved with the run. The lead writes each card; QE reviews it; only then does the rig test session press Run. Default stop rules: a board that does not answer in 60 s stops the run (60 s with no line from the board, not 60 s per window: during a window the agent sends a progress line (the inferences done so far) after each inference at the latest once 10 s have passed since its last line (QE PR 108: a single inference longer than that still counts as one silence), and every line restarts the 60 s, so a healthy 300-inference window never trips it; Lead call, Build 2 lead 2 on QE PR 108); a load whose read-back differs stops the run and that board is put back from the backup before anything else; on the AE3, one operation per call and no retries. | Team rules §9 and build2 spec §12 ("Test card first"). The earlier work's AE3 rules (`ae3-board-access` skill of that repo, helper's read). Nick can reverse it. |
| D85 | 2026-11-27 | **Lead call** (Build 2 lead 2; S7 design): the Pi runtime. Three candidates, in this order: LiteRT (`ai-edge-litert`, Apache-2.0) on the same 8-bit TFLite file S6 makes, first, as the known route; ONNX Runtime (MIT) on an 8-bit QDQ ONNX file; ncnn (BSD-3-Clause) last and time-boxed to half a day, because it needs its own converter. Each is installed into its own environment in the agent's folder on the Pi, with its licence read at the source and recorded before install; every install is a rig-log change. The pick is by measured ms per inference and peak memory over the same candidates, recorded with its licence. | Build2 spec §11 (Pi runtime "open", picked by measuring on the bench Pi); D52 (LiteRT already runs S6's files on the laptop). The bench Pi runs 64-bit Debian 13 (rig inventory), which answers the spec's open question on 64-bit. Nick can reverse it. |
| D85a | 2026-11-27 | **Lead call (a), lead 2** (S7 bite 3c): the Pi's ONNX Runtime file is made by S6's Pi step in the conversion environment: `targets/pi/model_qdq.onnx` from the candidate's own `int8/model.onnx`, by onnxruntime's `quant_pre_process` then `quantize_static` (QDQ, int8 activations and weights, per-channel weights), calibrated on D55's seeded noise (20 images, 0-255, NCHW). /fit shows it as the Pi cell's second file, with its laptop time. Its failure is recorded and never changes the LiteRT result. | One conversion path, reusing what is there: onnxruntime 1.29.0 is already in the conversion environment, and the Pi step already runs there. Nick can reverse it. |
| D85c | 2026-11-28 | **Lead call, lead 2** (data off the laptop; QE 11's card 9 check): ONNX Runtime never starts with its telemetry on. `ORT_DISABLE_TELEMETRY=1` is set in `app/__init__.py` (so in the web app and every `python -m app.…` worker and tool step, and inherited by their children), named in every child env the app builds (`app.ORT_OFF`; by name in `app/jobctl/runner.py`, which imports nothing from the app), set at the top of `to_qdq.py` and of the Pi agent (which runs without the `app` package) and in the agent's own install environment, and in `tests/conftest.py`. `tests/test_ort_telemetry.py` loads a stand-in onnxruntime from an environment without the switch and checks it is set. No telemetry store is deleted (Nick's call). | ONNX Runtime's own Privacy.md: official builds send trace events to Microsoft over HTTPS, ON by default; the switch, set before it starts, stops the uploader, events and device id. Card 9 found its device id and event store on the Pi; the laptop has them from earlier work, tonight's fit step and test runs. SPEC: data stays on the laptop. Whether anything was uploaded is not known; that question is with Nick. |
| D85b | 2026-11-27 | **Lead call, lead 2** (S7 bite 3c): ONNX Runtime 1.29.0's environment on the bench Pi is the class D89 (3) already allows: bench tools used unmodified and never deployed. Read from the five pinned wheels' own files: onnxruntime MIT, packaging Apache-2.0 OR BSD-2-Clause, protobuf BSD-3-Clause, flatbuffers Apache 2.0, numpy as in the LiteRT environment; inside onnxruntime's library Eigen (MPL-2.0, already accepted for LiteRT in PR 114) and Mbed TLS (Apache-2.0 OR GPL-2.0-or-later, taken under Apache-2.0); its notice names Intel MKL under the Intel Simplified Software License, but the aarch64 library holds no MKL. The Pi install may go ahead under a reviewed card. | The builder stopped on Eigen's MPL-2.0 and the Intel notice and reported them (the lead's rule: not plainly permissive is Nick's unless the class is already allowed). Recorded in `THIRD_PARTY_LICENSES`; on the S7 Lead-call list. Nick can reverse it. |
| D86 | 2026-11-27 | **Lead call** (Build 2 lead 2; S7 design): power is an add-on. With no meter listed for a unit every run works and shows "not measured". A meter listed under `[bench]` (kind, address, the channel for each unit, all in `config.local.toml`) adds `power.jsonl` per run, gross and net energy per inference by the earlier `power_calc.py` formula (net subtracts the idle 10 s ending 1 s before the window), and a power-over-time chart; its numbers say "not validated" until a known-load check for that channel has passed and is saved. Channels are never guessed. Built and tested with a fake meter; no meter exists on the rig yet. | Nick, build2 spec answer 12 ("don't let any of that block the software buildout"). The earlier notes disagree on the N6's channel (`POWER_RIG.md` :15 vs `STAGE1.md` :80), and a later N6 cable bypasses that shunt (that repo's TRACKER :209-210). Nick can reverse it. |
| D86a | 2026-11-29 | **Lead call, lead 6** (S7 bite 7, builder 8's three readings): (a) a meter is listed per unit under `[bench.meters.<unit>]` (kind, address, `channels` per board, hz); kinds are pluggable (`meter.KINDS`), only the fake one is built, any other kind is refused as "not built yet", and a board with no channel listed is "not measured" (unit 2's N6 monitor chip and channel are with Nick, so none is assumed). (b) Gross energy per inference is the window's mean mW × the board's own ms per inference (D86's load × time / n); without board-side marks that mean also covers the session's load and warm-ups, so the page says "window mean, includes session overhead" next to every energy number until board-side marks exist. A metered run waits idle_s + 1 s (10 s + 1 s) before each window for D86's baseline; only when a meter is listed, so unmetered runs keep their timing unchanged. (c) A run is "validated" only by a passed known-load check for the same unit, kind, address and channel saved before the run started. | Lead 6's message to builder 8, 2026-11-29. Nick can reverse it. |
| D86b | 2026-11-29 | **Lead call, lead 6** (S7 bite 7b, builder 8's reading): the known-load check is a reviewed card. Its writer names the load, where its expected mW comes from (the resistor's measured value, or a reference supply's reading), so the expected mW is never a guess, the expected mW, a tolerance (default ±5 %, 0.1 to 50 %, seen by the reviewer) and seconds (default 10). A pass or a fail is saved in `bench/meter_checks.jsonl`; only a pass validates later runs on that unit, kind, address and channel. A check whose config channel no longer matches the card's is refused with nothing read. | Lead 6's message to builder 8, 2026-11-29. Nick can reverse it. |
| D87 | 2026-11-27 | **Lead call** (Build 2 lead 2; asked in PR 98): who keeps the restore steps true to the rig log. The rig test session updates the backup's `RESTORE.md` from the Rig log page's "To put the rig back" list (every real change's undo, newest first) after each card, before the next card runs. Every card's stop rules include "RESTORE.md matches the rig log". Bite 1 builds nothing more for it. | QE PR 94 carried nit 1 ("Restore the rig" steps kept true to the rig log, build2 spec §12); SPEC constraint 9 (restore the rig to the backup at the end). The runner already logs each change with its undo (D81), so the list is on the page; the session that owns the rig keeps the restore file. Nick can reverse it. |
| D88 | 2026-11-27 | **Lead call** (Build 2 lead 2; asked in QE PR 108): (a) the bench agent's folder on the Pi is `~/urchin_bench/` (the agent plus `models/`), and every write there goes in the rig log (the agent's copy and each model's copy are logged changes, undone by deleting the folder or the files). (b) The first LiteRT card on the Pi runs 1 thread, recorded with the run; 4 threads is its own later card. | QE PR 108 nits 6 and 7: a folder and a thread count are gaps in the spec, so Lead calls (CLAUDE.md, item 4). One thread matches S6's laptop run of the same files (`app/fit/pi_run.py`); the Pi Zero 2W has four cores, so the 4-thread number is measured apart, not assumed. Nick can reverse it. |
| D89 | 2026-11-27 | **Lead call** (Build 2 lead 2; S7 bite 3b): (1) the Pi's runtime: the agent's `install` op builds `~/urchin_bench/venv-litert-2.2.0` with `python3 -m venv` and `pip install --no-cache-dir ai-edge-litert==2.2.0`, numpy pinned to the version that install pulls and its licence recorded; every write stays inside `~/urchin_bench`; if `venv` is missing on the Pi it stops (no apt). It is a logged rig change, undone by deleting the folder. (2) The agent refuses a load and each window when `MemAvailable` is under 50 MB, a stop rule (`low_memory`) that quotes the value. (3) Added by the lead for the pins: the venv installs from PyPI only (`--index-url https://pypi.org/simple`, `--only-binary=:all:`, `--require-hashes` from the pin file; the Pi's pip config also names piwheels, which served 3 of the 8 in the rig session's dry run); a package PyPI has no wheel for stops the install. Runtime tools used unmodified on the bench Pi and never shipped may carry other OSI licences (tqdm MPL-2.0 AND MIT, typing_extensions PSF-2.0, numpy BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0, and in its wheel libgfortran GPL-3.0-or-later WITH GCC-exception-3.1 and LAPACK BSD-3-Clause-Open-MPI; Eigen MPL-2.0 inside ml-dtypes; pip MIT), each recorded in `THIRD_PARTY_LICENSES` as "bench tool, not deployed"; on the S7 Lead-call list for Nick. | QE PR 108's TRACKER 3b box; the lead read PyPI: ai-edge-litert 2.2.0 has a cp313 manylinux_2_27_aarch64 wheel (the bench Pi runs 64-bit Debian 13). A floor keeps a run from pushing the 512 MB Pi into swap or the OOM killer mid-window. Nick can reverse it. |
| D90 | 2026-11-27 | **Lead call** (Build 2 lead 2; S9 design; revised on QE PR 99): evaluate is a job kind `evaluate` on `app/jobctl/`, in the app's environment (inference only). It scores a model's `checkpoints/best.pt` (the EMA kept by validation) on one test set: the test split of a dataset version, frames fully checked for the run's classes only (D66); frames with split check "no" stay out of the count figures. **Scale without labels:** the trainer shows the model each frame resized so its median box's shorter side falls in 24–64 px (`app/train/samples.py` `BAND`, `_scale`), a rule that needs the frame's labels. A test frame instead gets one factor per model: 44 px (the band's middle) over the median shorter box side of the *training* split at native pixels, worked out when training starts, stored in `recipe.json` `train.eval_scale` and recorded in `eval.json`; S11 and the cameras use the same factor. **Lead call (Build 2 lead 2, asked in S8 Fixes 2):** the factor is clamped to training's own bounds, 0.03–1.5 (`samples._scale`), and both the raw and the clamped value are recorded (`eval_scale.raw`, `eval_scale.factor`), so validation and evaluation never show the model a scale training never used. **Lead call (Build 2 lead 2, on S8 Fixes 2):** a detection that touches a tile edge shared with a neighbouring tile is the cut-off copy of an object another tile holds whole, and is dropped before the seam NMS (edges on the frame's own border are kept) (`tiles.cut_by_inner_edge`, 2 px); the overlap is the largest training box at the factor plus 5 px, at most half a canvas, so such a box always lies whole and clear of inner edges in some tile. When that overlap is capped at half a canvas (the largest training box is that big), an edge-touching detection is dropped only if its longer side is at most the overlap minus 5 px, the size some tile is sure to hold clear of its edges; larger ones are kept, and `recipe.json` records `train.eval_overlap_capped` (QE PR 111). Validation and evaluation count every labeled box at the eval scale, including boxes under 8 px that training's crops drop (`samples.MIN_BOX`): the old shrink-to-fit validation dropped them, so a lower recall than before is not by itself a regression (QE PR 111 nit 5). **Lead call (Build 2 lead 2, on QE PR 111):** validation runs every `train.val_every` epochs (a recipe setting on the Train page, default 5; 1 = every epoch; a recipe from before the setting keeps every epoch) and always after the last epoch, since at a few hundred tiles a frame a pass can take as long as an epoch; `best.pt` is chosen from validated epochs only; the Train page says after which epoch the next validation runs, and Estimate counts the passes (`validation_passes`). On S8 builder 2's m4 (synthetic squares, 400 epochs) recall 0.98 and precision 0.83 without the drop, 0.98 and 0.95 with it. The resized frame is then cut into tiles of the trained canvas, overlapping by the largest training box at that scale, with NMS again across tile seams. An eval is keyed by version and the test set's hash, so one model can hold evals on several test sets side by side, never overwritten. A frame is an item: Pause / Resume / Cancel as for any job. | Build2 spec §9 ("scored on the test split of its dataset version, with the tiling the camera will use"); the earlier rig found a whole frame shrunk to 256 px found almost nothing (build2 spec). QE PR 99: native pixels would show the model urchins several times larger than it was trained on. A label-free factor from the training split is what a camera can also apply. Nick can reverse it. |
| D91 | 2026-11-27 | **Lead call** (Build 2 lead 2; S9 design; revised on QE PR 99): the figures, at the model's score threshold (the recipe's, default 0.3, the trainer's validation threshold; never tuned on the test split). **Count error** per class and frame = predicted − true. **Within ±20 %**, for frames with at least one true object of the class: the error is at most the larger of 1 object and 20 % of the true count; the strict share (20 % only, the bake-off bar as the spec names it) is shown beside it, with how many frames passed only by the 1-object rule. **Empty frames** (no true object of the class) are not in that share: they get their own figure, the share of empty frames with any prediction of that class. **Precision and recall** per class at IoU 0.5, matched greedily by score (the trainer's rule); **mAP50** per class over all scores, computed from the saved per-frame matches and checked once against pycocotools on a hand-made case. **Small objects:** boxes with a shorter side under 32 px after the eval scale get their own recall. **Largest object % error:** the largest box's share of the frame, predicted box against true box, in percentage points (the mask figure in `frame_metrics.csv`, D41, is S10's). | Build2 spec §9 lists the figures but not the small-count case or what "small" is. 32 px is 4 cells of YOLOX's finest stride (8 px, `app/modeldefs` `STRIDES`). QE PR 99: an urchin reported on an empty frame is the error a monitoring product most needs to see, and the bar must stay readable against the bake-off's. S9 numbers use D90–D99. Nick can reverse it. |
| D92 | 2026-11-27 | **Lead call** (Build 2 lead 2; S9 design; revised on QE PR 99): how far a figure can be trusted. Every figure shows the frames and objects behind it and a 95 % interval: Wilson for shares whose unit is the frame (within ±20 %, empty frames with a prediction); a seeded bootstrap over frames (1,000 draws) for precision, recall, mAP50 and mean count error, because objects in one frame succeed or fail together. The compare page ranks two models on a figure only when a paired bootstrap over the same frames gives a 95 % interval of the difference that excludes 0, **and** the test set holds at least 10 frames (and, for a per-class figure, at least 30 true objects of that class); otherwise it says "no difference this test set can show" and why. Frames of one dive are not independent: with fewer than 5 site-and-date groups in the test split (D43, D61) the page says the intervals speak for those dives only; from 5 groups up the bootstrap resamples groups instead of frames. | Build2 spec §9: "It never ranks two models on a difference the test set cannot support". QE PR 99: Wilson on objects is too narrow when a few frames hold most objects; a bootstrap on 5 frames can exclude 0 where an exact test does not (sign test p = 0.0625). Nick can reverse it. |
| D92a | 2026-11-27 | **Lead call, lead 2** (Build 2 lead 2, on QE 10's nit on PR 124): when a figure's bootstrap interval has zero width (every draw gives the same value, e.g. recall 1.0 [1.0, 1.0] on 10 objects), the interval shown for a share of objects (recall, small-object recall) or of predictions (precision) is the Wilson interval on those objects or predictions instead, labeled "bootstrap gave no spread; Wilson on n objects" (or "n predictions"). AP50 and the means have no Wilson: their zero-width interval stays, labeled "bootstrap gave no spread". | A zero-width interval reads as certainty, which 10 objects cannot give; Wilson on the objects is the honest width when frames give no spread. Nick can reverse it. |
| D93 | 2026-11-27 | **Lead call** (Build 2 lead 2; S9 design): comparing. The compare page picks two or more models and one test set; a model with no eval on that set shows "Evaluate on this test set" (the spec's re-evaluate older models). Different dataset versions, recipes or classes are listed above the table, never hidden. A model whose training frames include a test frame of that set (same file name, D61's identity) is flagged on every row. Float against 8-bit and laptop against board use the same scorer from S11 on: an eval records which file it scored. | Build2 spec §10 and §7 ("The compare page flags any model that saw a test frame in training"). Nick can reverse it. |
| D94 | 2026-11-27 | **Lead call** (Build 2 lead 2; S9 design): RF-DETR in S9. RF-DETR Nano runs on no camera (S6: does not compile for the N6, too large for the AE3), so it trains as a laptop reference only, last in S9 and time-boxed to one working day; its starting weights are used only once their licence is read at the source and recorded (D62's rule), else it is left out with the reason. The Roboflow-licensed sizes are not trained until Nick answers on his plan (D59). | Build2 spec ("a kind that runs on no camera is still trainable as a laptop reference"; RF-DETR as "the laptop reference for how good could it get"); SPEC constraint 6. Nick can reverse it. |
| D94a | 2026-11-29 | **Lead call** (lead 6; proposed by S9 builder 7, bite 6a; QE PR 181): RF-DETR Nano leaves out training frames on which only some of the run's classes are checked, a departure from D66 (they train on their labeled boxes) for this one model type: a DETR teaches "nothing here" on every unmatched query and has no part to switch off per class, as YOLOX's `BoxesOnlyBCE` does, so an unchecked animal would be taught as background. Each run records the count left out (`recorded[].frames_left_out_partly_checked` in recipe.json), and the Compare page lists it as a training-data difference against runs that trained on those frames ("training frames with only some classes checked"). | Lead 6's message to builder 7, 2026-11-29; D66. Nick can reverse it. |
| D114 | 2026-11-29 | **Lead call, lead 6** (S10's call on "unknown"; proposed by S10 builder 7): (1) "unknown" (id 0, D22 / D41) trains as the segmenter's "other" class, with every class the run does not pick; the packet's unknown % is "other"'s; camera runs pick all six packet classes, so nothing else falls into "other". (2) On a frame where some run class is not fully checked, the loss leaves out that class's pixels and the "other" pixels (an unlabeled animal of that class may sit there); the checked classes' pixels count; validation, evaluation and cover use fully checked frames only. (3) The segmenter is our plain conv net, S and M (D57): the one segmenter that placed whole on both NPUs in S6. Each run records what its "other" holds (`recorded[].other_holds`) and the pages say it. | Lead 6's message to builder 7, 2026-11-29; MVP spec ("Pixels no class claims = unknown"); D66. Nick can reverse it. |
| D95 | 2026-11-28 | **Lead call** (Build 2 lead 2): Nick's Q35 answers applied. (a) RF-DETR Atto/Femto/Pico: Nick is on Roboflow's free tier. PML 1.0 (read in `LICENSE-PML-1.0.txt` beside the fit outputs) names "a free or paid plan" in its section 2, so a free plan can be the platform plan, but the free plan's own terms were not read; section 4 bars disabling usage tracking, and where the software runs without it (as here: constraint 1 refuses the network) the user must track and report usage under the Platform Agreement, whose free-plan terms are not verified. So D59 stands as it is: untrained fit checks only, network refused, no trained PML weights, no frame through the package. (b) N6 compiles stay on ST Edge AI Core 4.0.0 (as OpenMV v5.0.1 is built); no 4.1 toolchain. (c) No rig restore rehearsal is scheduled; each N6 card still ends with ROMFS0 restored and read back (D82c). (d) RF100 stays out (D63). (e) opencv LGPL accepted for laptop training. | SPEC Q35 (Nick's words in the Build 1 lead's chat, 2026-11-28, read by lead 2); `LICENSE-PML-1.0.txt` sections 1, 2, 4. Nick can reverse it. |
| D96 | 2026-11-28 | **Lead call** (Build 2 lead 2, from the Build 1 lead's proposal): tiles and sensor size. Nick (Build 1 lead's chat, 2026-11-28, read by lead 2 at the source): "We should be cutting to tiles, the urchin are too small to shrink the scene"; he wants to learn what sensor and resolution the field needs. Tiling is already part of every recipe (`docs/source/build2_spec.md` :85-86 and :99-101; D90). Added: (1) S7 bite 9 times YOLOX Nano at 192/256/320/416 px input on every board, so ms per tile is known per size; (2) S9 bite 7 resamples the test frames to simulated sensor widths of 1280, 1920, 2560 and 3840 px (and the source width, if larger), tiles them at native pixels and scores recall by urchin size in pixels; (3) one view combines tiles per frame × ms per tile with recall per urchin pixel size. Downsampling a real frame stands in for a smaller sensor (optics, noise and compression are not simulated; the view says so). Mapping to mm needs the field camera's field of view and seabed distance: asked of Nick; until then, pixels per urchin only. | `build2_spec.md` :85-86 ("model type × size × input size × tiling" as one recipe) and :99-101 (tiles at native pixels were the only mode that worked), D90. Nick can reverse it. |
| D97 | 2026-11-28 | **Lead call** (Build 2 lead 2, from the Build 1 lead's proposal): a new detector candidate, YOLOX Nano + P2: YOLOX Nano with a stride-4 path added to the neck and a 4th detection head, our own change to YOLOX (Apache-2.0). Nick (Build 1 lead's chat, 2026-11-28, read by lead 2 at the source): "Yes this seems to be the biggest adjustment we can test at this stage, since stride size was identified as being significant for small urchin detections." It goes through S6's fit and convert for all three boards, is timed in S7 bite 9's sweep beside stride-8 Nano. It is trained and scored against stride-8 Nano in S9 bite 7 only if that bite's urchin-size test shows the stride-8 models missing small urchins (the proposal he said yes to: "Train it only if the S9 urchin-size test shows the stride-8 models missing small urchins"; the lead reads that result and logs the call). About 4x the output cells at 256 px, peak memory, and whether it still places fully on the N6 and AE3 NPUs are measured, not assumed; a board it does not fit is shown as "does not fit" with the reason. | D96; build2 spec :99-101 (tiles at native pixels); THIRD_PARTY_LICENSES :167-168 (Megvii YOLOX 6ddff48, Apache-2.0). Nick can reverse it. |
| D97a | 2026-11-29 | **Lead call, lead 6** (builder 8's three readings in PR 171, all accepted): how YOLOX Nano + P2 is built (`app/modeldefs/yolox.py`, variant `strides: "p2"`). (a) The stride-4 path is **top-down only**: the stride-8 output is reduced (1x1 conv), upsampled and joined with the backbone's stride-4 map (`dark2`), then a CSP layer; there is no bottom-up step from stride 4 back into stride 8, so the stride-8/16/32 maps are plain Nano's. Its board time is therefore a **lower bound** against a full PAN P2 path (YOLOv5's P2 models), which adds a bottom-up step from P2. (b) The stride-4 feature has **32 channels** on Nano (half of stride 8's; the width of `dark2` itself). (c) P2 is **not on the Train page**: per D97 it is trained only if S9 bite 7 shows the stride-8 models missing small urchins; the trainer's decode still assumes three strides, so offering it there is that later bite's work. | One variable at a time: with the same weights the plain maps are bit-for-bit plain Nano's (`tests/test_modeldefs.py`), so a speed or memory difference is the P2 branch alone (DESIGN §Bench results, S7 bite 9). Nick can reverse it. |
| D98 | 2026-11-28 | **Lead call** (Build 2 lead 2; Nick, lead's chat: "If apps and single tracks are preventing progress then come up with proposals to keep progress going"): bench cards run on a second, bench-only app (:8020) from a clean checkout of main, with its own data folder `~/NereusData/urchin_detector_pipeline/bench_app/` (its own jobs, cards, runs and rig log; the fit files and firmware a card names are copied in, sha256 checked), so they need not wait for a long job on :8000 (SAM job 111). `[bench]` is the same as :8000's (the N6 DFU serial, the N6 backup and its sha). One driver of the rig: while D98 holds, no bench job runs from :8000 (two apps hold two job locks). The first rig-log entry in `bench_app/` points to the last entry of `<data_dir>/bench/rig_log.jsonl`; RESTORE.md stays the rig's one file. Undo: stop :8020 and go back to bench jobs on :8000; bench_app/'s runs stay. | QE11_D98_second_bench_app_review.md (team notes); D32 (one job at a time per app). Nick can reverse it. |
| D99 | 2026-11-28 | **Lead call, lead 2** (S9 bite 7b, asked by builder 6): the combined view's inputs. (1) ms per tile comes from bench runs in the data folders listed in `[evaluate] bench_data_dirs` (a list, read only; default the app's own data folder), since the runs live in `bench_app/` and `bench_app_2/` (D98) and the models and evals in Nick's app. A bench run counts only on a real unit with outcome "done"; its figure is its median (run.summary: an end window is left out, D83h); per board the value is the median of those runs' medians. A bench model matches a trained model by its arch key without the class count (builder's reading: an untrained model's time does not depend on its classes, D83). (2) Each run's method is shown, and one-exec runs are used where a board has them; per-stage runs only as a labeled fallback. Builder's reading for the Pi, whose runs differ by runtime and threads, never mixed in one median: LiteRT (D85's first runtime) before ONNX Runtime, then the most threads; the others are listed. (3) No target for the ±20 % bar: the view shows each pair's share within ±20 % with its 95 % interval, sorted, with ms per frame per board, and passes or fails nothing; the target share goes to Nick in the lead's next question batch (REC: none until real-frame results exist). | Lead 2's messages to builder 6 (2026-11-28). The spec's only bar is "share of frames within ±20% (the bake-off's proposed bar)" (`docs/source/build2_spec.md` :200), with no target share. Nick can reverse it. |
| D65 | 2026-11-27 | **Lead call** (spec lead, 2026-11-27): training may run in its own Python environment under `tools_dir` (the D51 pattern) with a torch version other than the app's 2.10.0 pin, and the CPU trainer stays the default until CPU and Apple GPU gradients are shown to agree. **Outcome (S8 builder 2, same day): no second environment is needed.** The wrong gradients of PR 72 were not a fault of the YOLOX loss or of one torch version: the trainer's image batch was channels-last in memory (`from_numpy(NHWC).permute(0, 3, 1, 2).float()` keeps that layout), and in YOLOX's training graph the Apple GPU then returns wrong weight gradients (seen already with YOLOX's first layer alone: conv, BatchNorm, SiLU; a plain stack of conv, SiLU, conv is right in both layouts, QE PR 84; the operation at fault is not isolated, so a contiguous batch is not a promise for other model types: the check below is). `app/train/yolox.py` now builds a contiguous NCHW batch and trains on the Apple GPU. Before every start `load()` runs one batch of up to 8 frames through a copy of the model on both devices; if any parameter's gradient differs by more than 5 % of its largest CPU value, the run uses the CPU and the job shows a warning. The check's result and the frames it used are in the run record (`gpu_check`). | Measured 2026-11-27 (§Bench results, "S8 bite 4b"): same model and batch, 312 of 330 parameters differ by more than 1 % between CPU and Apple GPU with the channels-last batch, on torch 2.10.0 and on 2.13.0 (so another torch version alone would not have fixed it); 0 of 330 with a contiguous batch (worst 0.2 %). The fault shows with a loss as plain as the sum of the first layer's output, and not with a fresh `torch.rand` batch, which is why the first probes on random images agreed. The check stays because a wrong gradient gives no error, only a run that does not learn. Cost: about 2 s per start. |
| D66 | 2026-11-27 | **Lead call** (spec lead, 2026-11-27, written in its hand-over `build2_lead_handoff_1.md`: "D66 (partly checked frames = labeled boxes only)"; confirmed by lead 2 to QE the same day; proposed by S8 builder 2; a gap in the spec; Nick can reverse it): which frames a detector run uses (`loaders.run_frames`). A frame with **every** class of the run fully checked trains in full, also as "nothing here" where nothing is labeled, and only such frames are used for validation (and for S9's test scores). A frame with only **some** of the run's classes fully checked trains on its labeled boxes only: box, class and "object here" losses count; the "nothing here" part of the objectness loss is switched off on the whole frame (`app/train/yolox.py` `BoxesOnlyBCE`). A frame with none of them checked, or with split check "no", is left out. Built in PR 93; from PR 72 until then such frames were left out altogether. A run whose training frames are all boxes-only is **allowed, with a visible warning** on the Train page before Run, on the Datasets page, on the job and on the model ("No frame teaches \"no object\" here … the detector may fire everywhere"; `loaders.background_warning`): Nick's real project has no fully checked frame yet, so a refusal would block all training (**Lead call**, lead 2, 2026-11-27, its log, 5:00 and 5:01 PM). A run with no fully checked validation frame is **refused**, by the Train page before Run or Estimate and again by the trainer (`loaders.need_validation`; **Lead call**, lead 2, same log, 4:35 PM). Both pages show the frame counts of a class choice before Run. | The spec says a class that is not fully checked is "skipped for that frame" and "never treated as background". YOLOX's "is there an object" output has no class: on a frame where sea stars are checked and urchins are not, an unlabeled urchin would be taught as "nothing here" whatever is done to the class scores, so skipping the class's own loss does not keep the promise (QE's FAIL of PR 72). Leaving such frames out keeps it but wastes their labels: on a project where few frames have every class checked, most frames would be unused. Boxes-only keeps both. What it costs: such a frame gives no negative examples, so a run made mostly of them may find more false objects; the Datasets page shows how many frames of each kind a class choice gives. Self-test numbers: PR 93. |
| D70 | 2026-11-27 | **Lead call** (spec lead, 2026-11-27; proposed by S6 builder 2, bite 2e): the RF-DETR family's 8-bit route in the convert job is RF-DETR's own export followed by a full-integer step of ours. A recipe's `arch.export` gains `route`: `"onnx2tf"` (the default, `app/fit/to_int8.py`, every other candidate) or `"rfdetr-own"` (`app/fit/to_int8_rfdetr.py`): `model.export(format="tflite")` of `rfdetr` 1.12.1 (its ONNX stage, GridSample rewrite and onnx2tf 2.4.3), then TensorFlow's converter in full-integer mode on the SavedModel that export leaves, with D55's noise calibration. It runs in two new Python 3.12 tool environments, `rfdetr-tflite-venv` and `rfdetr-plus-tflite-venv` (RF-DETR's `tflite` extra installs only on 3.12); `convert-venv` and every other candidate's route are untouched. RF-DETR Nano's pin moves from `rfdetr` 1.9.4 to 1.12.1. Unchanged for Atto / Femto / Pico (D59): no weights, every network connection refused inside the step (counted in `int8.json`), no frame through the package, the "Roboflow licence" mark; and the licence's full text is written next to every result made from them. The results of the route before stay in §Bench results as the "before" table. | With the route before (our ONNX file, onnxsim, onnx2tf 1.28.8) Atto, Femto and Pico did not convert and Nano's file needed operators plain LiteRT does not have; with RF-DETR's own export all six convert (Bench results, bite 2e), so the page would otherwise say "does not convert" for models that do. RF-DETR's exporter makes float and dynamic-range files only and refuses full-integer ("Static (full-integer) INT8 is not supported and raises ValueError", `rfdetr/export/_tflite/exporter.py`); both NPU compilers need full-integer, so that last step is ours and its cost in accuracy is not measured (S11). For Nano two things changed at once, the package version and the route; the "before" table keeps the 1.9.4 results. Nick can reverse it. |
| D71 | 2026-11-27 | **Lead call** (spec lead, 2026-11-27; bite 2f): ST Edge AI Core 4.1.0, installed by Nick into `/Applications/ST/STEdgeAI/4.1/`, is a second N6 compiler beside the known-good 4.0.0, never instead of it: its own step (`app/fit/n6_st41.py`), its own results folder (`targets/n6_st41/`), its path under `[fit] stedgeai41`, and every result names its compiler version (D52). It is not a column of the table and "Run all" does not queue it. It gives placement only: the install has a macOS build only (so not the 4.0.0 route's container), and ST's relocatable step needs an `arm-none-eabi-gcc` for macOS, which is not on the laptop and is not installed by the team. **Data off the laptop** (Nick, 2026-11-27, in the lead's chat: "don't let anymore ST data sharring leave the network. the two that did leave are ok. Yes clear the ST cue"): the tool collects usage statistics (`THIRD_PARTY_LICENSES`); it runs only inside that step, which answers "n", denies the process the network and every write to `~/.stmai` with macOS's `sandbox-exec`, logs that file's checksum before and after, and refuses to start the tool any other way (tested). | Nick asked whether 4.1.0 gets any RF-DETR size compiled for the N6 (Bench results, bite 2f: no). One variable at a time: 4.0.0 is the route that produced the measured board numbers and stays the table's N6 compiler. OpenMV's SDK bundles ST Edge AI Core 4.0, so a model compiled with 4.1.0 may not load on the camera's current firmware; only S7 on the board settles that. Denying the write as well as the network, instead of emptying the queue after each run, means nothing is ever queued. Nick can reverse it. |
| D72 | 2026-11-27 | **Lead call** (Build 2 lead, 2026-11-27; proposed by S6 builder 2, bite 2c-ii): RTMDet-Ins-tiny is built from mmdetection's pure-Python packages (`mmdet` 3.3.0, `mmengine` 0.10.7, `mmcv-lite` 2.1.0) in its own tool environment `mmdet-venv`, on top of the conversion pins. mmdetection imports `mmcv.ops`, which loads mmcv's compiled operators; `app/modeldefs/rtmdetins.py` answers those imports with a stand-in instead of compiling full mmcv from source: a stood-in operator raises the stand-in's own message when it is used, and a stood-in submodule called directly raises Python's `TypeError`; loud either way. `mmcv-lite` ships mmcv's operator folder as source, and 13 files in it carry NVIDIA licence headers that forbid use without an agreement with NVIDIA; nothing may import `mmcv.ops` for real in this environment, and the set-up step removes the whole `mmcv/ops` folder after the install (`setup.REMOVE`; the environment reads "not ready" while it is there). The exported module is backbone, neck and head with raw maps; box decoding, NMS and the mask step (a tiny per-instance conv, "dynamic conv") stay outside the model, as for the other candidates. It goes through the known-good 8-bit route (`route: "onnx2tf"`). | PyPI has no macOS build of full mmcv (a source archive only), and a source build is a compiler job of its own on this laptop; the raw network needs none of the compiled operators (they are NMS and other models' layers), which the build confirms, before and after the folder was removed: 5,616,362 parameters, the readme's 5.6 M, with 0 network attempts in the build check (every connection refused and counted). mmdetection's own code is unchanged. The risk is a later mmdet version calling a compiled operator inside the network: the stand-in then fails loudly at build time. The stand-in is checked for the untrained fit check only: if S10 trains RTMDet-Ins, training and its losses may need real operators, and the stand-in is checked again then. Nick can reverse it. |
| D100 | 2026-11-28 | **Lead call** (Build 1 lead; sprint SC, approved by Nick in the Build 1 lead's chat, 2026-11-28): the screener is OWLv2 base patch16 ensemble (Apache-2.0), **whole frame** at 960 px, one pass per still, on **keyframes only** (`ffmpeg -skip_frame nokey`, scaled to 960 px), one still per 2.5 s window by default (a setting). Not fast mode (1920 px, ~2.3 tiles), not SAM 3, not Grounding DINO, not YOLO-World (GPL-3.0). | Nick, same chat: 1.2× footage time "seems too slow… Why not use OWLv2 whole frame". PoC (research/screen, 221 labeled stills): whole frame AUC 0.93 at 0.63 s per still vs fast mode 0.95 at 1.33 s; Grounding DINO tiny 0.49 / 0.57. Most of the 1.2× was decoding every frame (Extract, 0.67× footage time; a 182 s 4K clip took 165 s to decode); keyframes only took 0.87–8.6 s for 4 videos of 63–200 s (4K and 5.3K HEVC: 1 keyframe/s; 1280×960 H.264: 2/s), about 0.01–0.04× (`research/screen/keyframes.json`: commands, codecs, per-video times). The PoC ran in another repo's environment (torch 2.14, transformers 5.19), not the app's torch 2.10 (D7); SC bite 1 re-times there. Estimate 0.3× footage time at 2.5 s per still; keyframe AUC is checked in SC acceptance (a). SAM 3: 14.0 s mean / 1.9 s median per frame (job 111). Nick can reverse it. |
| D101 | 2026-11-28 | **Lead call** (Build 1 lead; sprint SC): the screen saves, per still, OWLv2's top-32 patch features by objectness (`image_embeds` rows, 768 floats each, float16) and the pooled image embedding (768 float32) beside its scores, under `<project>/screen/`; a new or reworded class re-scores from them with OWLv2's class head, with no decode. | PoC: re-scoring from the stored patches matched a full run (correlation 0.992–1.0) at ~0.3 ms per still; 52,224 B per still in whole-frame mode (32 × 768 × 2 B + 768 × 4 B). Classes change over time (Nick, 2026-11-28). Nick can reverse it. |
| D102 | 2026-11-28 | **Lead call** (Build 1 lead; sprint SC): suggestions become clips by: hits at or above the class threshold (default 0.24 for every class, new ones included: the PoC's whole-frame value at 90 % recall, `metrics.json`; tuned on the PoC's own eval set, so SC acceptance (a) re-checks it at that fixed value; D103 then offers a tuned one per class), joined when less than 6 s apart, padded 2 s, at least 4 s, clipped to the video. An accepted suggestion is a normal `clips.json` clip with note `auto: <class> <score>`; where it overlaps any clip in `clips.json` (hand-marked, or an earlier accepted suggestion of any class) only the parts outside are added, and pieces shorter than D16's 0.5 s are dropped (D16 refuses overlaps); a clip whose note does not start with `auto:` is hand-marked and is never changed or removed. Suggest is an Auto mode of Pick clips, not a new stage. | Nick, 2026-11-28: screening "is actually a subset of the existing tool… I want to keep the option to do either… there is an optional review process after". Gap / pad values from the PoC run over 29 videos. Nick can reverse it. |
| D103 | 2026-11-28 | **Lead call** (Build 1 lead; sprint SC): "learning from you" in SC is only a threshold per class, offered after accepts and rejects (the one keeping 90 % of accepted stills), applied with one click. No classifier is trained. | PoC: a probe on the patch features, trained on other videos' labels, scored AUC 0.33–0.81 in whole-frame mode (`probe_fair.json` 0.332; `metrics.json` leave-one-video-out 0.809), below the text query's 0.93. Nick can reverse it. |
| D104 | 2026-11-28 | **Builder's call** (SC builder, bite 1; TRACKER SC bite 1 asks the builder to record it): OWLv2 runs **in the app's own environment**, not a `tools_dir` environment (D51): `transformers==5.24.1` is a direct dependency beside torch 2.10.0 (D7). The screen worker computes the query embedding once per job (`text_model` + `text_projection`), then per still the patch features (`image_embedder`), the scores (`class_predictor`, sigmoid of the highest patch logit) and the objectness top-32 (`objectness_predictor`); the box head is skipped. Weights come from the Hugging Face cache only (`HF_HUB_OFFLINE=1`). Index layout: `<project>/screen/<path code>/stills.jsonl` + `feats/<ms>.npz` (`top` 32 × 768 float16, `pooled` 768 float32: the L2-normalised mean of all patch features, the PoC's `emb`) + `done.json`; other settings move the old index to `screen_older/<stamp>/`. Frames fit into 960 × 960 (the long side is 960 px; OWLv2 pads to a square). | transformers 5.24.1 needs numpy ≥ 1.17 and huggingface-hub < 3 and no torch pin (its METADATA), so it fits the app's numpy < 2 and hub 2.4.0; all its wheels were already in the laptop's uv cache. Measured, CPU, 6 PoC stills: scores under torch 2.10.0 + transformers 5.24.1 equal the PoC's (torch 2.14.1 + transformers 5.19.0) to 4 decimals. A second environment would mean a second torch, 2 GB, and a child process per job for no measured gain (D51's reason, conflicting pins, does not hold here). Re-timing the PoC's 0.63 s per still in this environment (TRACKER SC bite 1) waits for the GPU: SAM job 111 holds free memory near its guard. Nick can reverse it. |
| D105 | 2026-11-28 | **Lead call** (Build 1 lead; QE PR 163, fix 1, option (b)): bite 1 merges on the stand-in model. The real-OWLv2 run (≥ 2 Reef Check videos: s per still, ratio to footage time, a look at the scores) happens first thing after SAM job 111 ends, before bite 2 merges. TRACKER SC bite 1's re-time box stays `[~]` until then. | SAM job 111 has about 10 h left and is not disturbed: free memory sits near its 2.0 GB memory guard, so a real OWLv2 run now would pause it (PR 163 self-test). The real-model code path (`app/screen/owl.py`) has not yet run through the worker. Nick can reverse it. |
| D106 | 2026-11-28 | **Builder's call** (SC builder, bite 4; QE PR 166 asks for it to be logged): two gaps in D102 / D103. (1) The threshold from accepts (D103) is offered only once a class has **at least 5 accepted stills and at least 1 reject**; until then the panel offers nothing. (2) A suggestion counts as **decided**, and is no longer offered, once decisions of its class **cover at least half of it** (`COVERED = 0.5`), measured on the suggestion each decision was made on (`of_start_s` / `of_end_s`, recorded when it was trimmed first). | (1) A 90 % quantile from one to four stills is just one of those stills (team rule: never recommend from n = 1), and with no reject there is nothing to weigh the threshold against. (2) QE PR 165: with "any overlap", a small earlier reject hid an entire much larger suggestion after the threshold dropped; a decision on a trimmed suggestion still settles that suggestion. Both are constants in `app/screen/suggest.py` (`MIN_ACCEPTED`) and `app/screen/accept.py` (`COVERED`). Nick can reverse it. |
| D107 | 2026-11-28 | **Lead call, lead 6** (asked by builder 6 after QE 13's nit on PR 168): on the one-page report (`/fit/report`, S7 bite 8b), a camera where two or more kinds run gets the several-models headline **"not decided yet"** until S7 bite 6 measures the board half (loaded together with peak memory, or run one after the other in one wake-up). It is not one of the spec's three headlines ("both at once", "one after the other", "one kind only"); "one kind only" (and "no kind runs") still come from the compiler results. The laptop's stored-together answer is shown beside it. Listed in the S7 test-build note. | build2_spec.md :131-139 (the three headlines need "loaded together" and "run in one wake-up", measured on the boards); TRACKER S7 bite 6 is not built, so neither can be read yet, and the report does not guess. Nick can reverse it. |
| D108 | 2026-11-29 | **Lead call, lead 6** (asked by builder 6, S7 bite 6c): a camera's several-models headline where two or more kinds run comes from the board's runs of its stored-together best models. (1) **Amended (lead 6, after QE 13 on PR 178):** the headline is the better answer of the run of all of them together and the detector + segmenter pair's run (a tie: all three), and it says which set it came from; the why line always names both sets' answers, e.g. "both at once (detector + segmenter); all three: one kind only". Without either run it stays "not decided yet" (D107). Where only two kinds run, their one set decides. (2) Where one set has several runs (another method or AE3 route), the best answer is the headline (both at once, then one after the other, then one kind only), and every run is listed. (3) A run stopped with `no_room` (even one alone did not load in the script) is "one kind only". Only real runs that ended clean count: outcome done with every window of the card complete, or the `no_room` answer of (3); a stall, `restore_failed`, any other stop or a fake run never counts. The headline names the run it came from (card and run, linked). A `no_room` counts only when it is stage 2's "even one alone does not load" with no window completed (QE 13, PR 178). | build2_spec.md :131-139 (the three headlines, "for each pair (and all three)"; "The MVP puts two models on a camera (detector + segmenter)"); the spec does not say which run decides. Nick can reverse it. |
| D109 | 2026-11-29 | **Lead call, lead 6** (card 27c, the AE3 ROMFS0 320 px run 2 on `bench_app_2` card 29): its timing counts with no rerun. Its 3 windows finished (median 40.58 ms, `timing.jsonl` of 20261128-230955-card29). The end-of-card restore then failed because a Tailscale auto-update on the Pi cut ssh, not because of the AE3. QE 13's run check passed bars 1-3 and failed bars 4-5 for that reason. Card 29 (a power cycle, then the AE3 ROMFS0 restore card again) put the backup's ROMFS0 back (read-back 244aa4a4…: `bench_app_2` run 20261128-232326-card30, outcome "done"), and QE 13 passed its run check. | Lead 6's status notes, 2026-11-28 11:16-11:28 PM; run.json of that run: outcome "stopped: restore_failed", `restores` empty, 3 timing lines. Nick can reverse it. |
| D110 | 2026-11-29 | **Lead call, lead 6** (the update rule, after D109): auto-update stays on, rig settings are not changed, and every card plans around updates. Nick said in lead 6's chat that he keeps auto-update on for security; lead 6 read it at the source. The rule: before each card, check that no apt, dpkg or unattended-upgrade is running and read the Tailscale version. A card starts only when the next apt timer is at least 30 minutes away; a long card (such as a backup card) needs 2.5 h clear. After the card, read the Tailscale version again. Tailscale's own updater has no readable schedule. A card that an update cuts follows card 29's path (power cycle, then a restore card), and a second Tailscale cut goes to Nick. | Lead 6's status notes, 2026-11-29 8:34 AM and 1:36 PM. Nick can reverse it. |
| D111 | 2026-11-29 | **Lead call, lead 6** (unit 2, a second bench unit: a Pi 5 with an OpenMV N6 that Nick reset to factory firmware v5.0.0): Nick named the unit and gave the rig test session ownership of it, to get the N6 working; lead 6 read both at the source. It runs its own app, `bench_app_3` on :8022 with its own `config.local.toml`. It is not on the bench rig's app, since the N6 DFU serial is one per config (D82i). Its first card is the backup (card 33: SD image and N6 ROMFS0, read-only). After that backup passed, writes go through QE-reviewed cards, and power cycles are allowed. Nick's factory v5.0.0 stays: no reflash. The N6 route builds on that unit's own base, its card 33 read-back (D82i). Its name and addresses are only in `config.local.toml` (SPEC hard constraint). | Lead 6's status notes, 2026-11-29 1:34-3:11 PM; QE 13's card 33 run check PASS. Nick can reverse it. |
| D112 | 2026-11-29 | **Lead call, lead 6** (several-models rig cards 34-36): the cards time exactly the models the What runs where page picks as stored together (`app/fit/table.py` `stored_together`: per camera, the best permissive candidate of each kind), so the page's headline (D107, then D108) and the cards name the same files. Card 34 checks, before any timing, that the page's pick on :8021 equals the cards' list, and stops if not. | Lead 6's card file S7_card_34_36_several_models.md (v2) and status notes, 2026-11-29 2:12 PM; QE 13's pre-review PASS-with-nits. Nick can reverse it. |
| D115 | 2026-11-29 | **Nick's call** (his words in lead 6's chat, about 8:55 PM, read there by lead 6): "Yes, you can test split Urchinbot." It amends build2_spec.md:179 ("Outside data is used for training only. The test split is always Nick's own reviewed frames") for outside sources only: a model trained on an outside source may be scored on that source's own test split, as a separate eval labeled "<Source> test split, not your frames", never in a dataset version's test figures; Nick's own frames stay the only test split of a version. The bench's images cards (D116) may use the same split. | Lead 6's messages to builder 11, 2026-11-29; build2_spec.md:179. |
| D116 | 2026-11-29 | **Lead call, lead 6** (Nick's new top priority, after PR 196): real trained models on real images on the boards. A bench card may add `input: images`: after the seeded timing windows (unchanged, D83i), the first `images_n` (default 20, at most 200) images of an outside source's train or valid split (valid by default; the test split is refused until Nick answers, since the spec keeps outside data for training), Urchinbot only for now, read from the source's own labels and split lists (a dataset version never holds the test split; builder 7's correction of the first REC) and frozen in the card by path, size and sha256; any image path outside `outside_data_dir` (a link out of it included) is refused, since Nick's own frames never leave the laptop (SPEC constraint 1). Each image is prepared for each model exactly as the evaluate job does (D90: `app.evaluate.worker.cut`, the model's eval factor, overlap and canvas from its recipe; a model not trained here is refused), every tile goes through the board, and the raw outputs come back to the run folder. Scoring them (decode, S9's figures, board-vs-laptop-int8 agreement) waits for Nick, since the spec keeps outside data for training only. | Lead 6's messages to builder 7, 2026-11-29; build2_spec.md (outside data "used for training only"); SPEC constraint 1. Nick can reverse it. |
| D116a | 2026-11-29 | **Lead call, lead 6** (builder 11's REC): real images on the N6 and the AE3. The laptop makes each tile's exact int8 input (the Pi's `tile_input`, with ml.Model's own input scale and zero point) and it goes through predict's callable input; one exec per image; each tile's sha256 is checked on the board (input_differs); outputs come back raw (predict's `callback=`) by iterating, printed as JSON chunks (no `tobytes` + base64); nothing is written to /flash or ROMFS0 beyond the card's model load; a 1-image card per camera comes first. Transport: `mpremote mount` of a per-run RAM folder on the Pi (only Urchinbot tiles, each sha256-checked on the board, folder removed in the end step and rig-logged with its undo, D88). Lead call, lead 6, 2026-11-29. Prior art: ADIN_SPI_OpenMV bench/ae3_npu_bench.py (last changed in ed2e1e6), header lines 8 and 10, mounts its reference scene from the host on the AE3. Read at OpenMV `modules/py_ml.c` and `ml-core/ml/model.py`, commit a83bc776 (v5.0.0-58); the N6 runs stock v5.0.1 and the AE3 its own build, neither read. | Lead 6's message to builder 11, 2026-11-29; builder 11's notes `builder11_D116_camera_route.md`; ADIN_SPI_OpenMV pi/hil/hil_board.py (the tobytes fault), bench/ae3_npu_bench.py (mount on the AE3). |
| D117 | 2026-11-29 | **Lead call, lead 6** (S11 item 1a, proposed by builder 9, PR 202): a trained model converted for the cameras is calibrated on 100 tiles from 100 images of its own training split, one tile each, picked with seed 0, cut as the evaluate job cuts a frame (D90); at every export size (192-416 px) the trained eval factor is kept and only the tile changes; only YOLOX detectors trained on outside data for now, others refused with the reason. | D55 kept noise for untrained models only and left a trained model's calibration to S11; the trained factor shows the model urchins at the scale it learned; no model trained on Nick's frames exists yet. Nick can reverse it. |
| D118 | 2026-11-29 | **Lead call, lead 6** (after builder 9's int8 check of m1 on Urchinbot's test split, 983 images: AP50 float 0.605, full int8 min/max 0.030, full int8 with a p99.9 clamp per conv 0.467, int8 weights with int16 activations pending): (1) a trained model's board files are full int8 with a clamp after each conv at the 99.9th percentile of its activations on the training split, the clamp and its bounds recorded in fit.json; (2) the next model is YOLOX-Nano with ReLU6 in place of SiLU (model type `yolox-nano-relu6-conv`, arch variant `act: relu6`), same recipe on Urchinbot; (3) quantization-aware training only if ReLU6 still leaves a large gap. | SiLU Nano's activations reached 30-50x their usual size on 5 of 100 calibration tiles, so min/max 8-bit ranges left ordinary tiles one or two steps; int16 activations compile on the AE3 only (N6: "Oauto did not find valid compile options"), and full int8 keeps int8 speed on every board. Builder 9's note `builder9_int8_accuracy_m1.md` in lead 6's notes folder. Nick can reverse it. |
| D119 | 2026-11-30 | **Nick, 2026-11-30** (this builder's chat, mock approved, "Yes, Enter option B"; his feedback via lead 8): the Review labels panel is a side bar on the left of the large viewer (Nick: "sidebar goes on left"), never over the frame (the frame fits in the width right of it; `` ` `` or « folds it to a 44 px strip and the frame takes the full width). Its layout follows Roboflow and Edge Impulse (Nick): short labels, sections Selected / View / Checks / Add with space between them, the urchin types as a class list with their keys, Accept and Undo fixed at the bottom; the legend moved into it. Colors and button styles are placeholders: Nick will restyle the app later. On every frame change the close-up is emptied first, then shows the frame's first object to review (an untagged urchin first, else the first in reading order) or "No objects on this frame". `[` `]` zoom the close-up 1×/2×/4×/8× around the mask (cut from the full-size frame). Space hides all masks on the large view (picture mode `none`, no selection outline). Enter: accepts (D64a ticks unchanged); Enter on an accepted frame ticks "fully checked" for every class (one undo step, action `checked_all`); Enter on an accepted, fully checked frame opens the next frame to do. Tab (Nick, "tab to the next object yes"): the next untagged urchin while there is one (as bite 4b), else the next object in reading order; Shift+Tab the previous; the large view follows only when zoomed in; the panel shows "n of N". After X deletes the selected mask, Tab goes on to the mask after it and Shift+Tab to the one before (not back to the start); after Z restores it, Tab selects it again (Nick via lead 8, 2026-11-30). | The floating panel covered masks (frame 2 of reefcheck_r1); the close-up kept the last frame's mask because its CSS `display: block` beat `hidden`; reefcheck_r1's one class is plain "urchin", outside D64a's types and sea star, so Enter ticked nothing. |
| D120 | 2026-11-30 | **Nick, 2026-11-30** (builder 12's chat, "fast follow"): the Review labels frame list filters by class and sorts by count. Tick classes under "Frames with": only frames holding every ticked class are listed (AND, so urchin + sea star + fish finds the combos); Order "most / fewest objects first" sorts by the frame's objects of the ticked classes (none ticked: every object class). Counts are the frame after review (`review_labels.filter_order`, the cached per-frame tally), so edits show on the next load; an urchin type also counts its prompt's untagged urchins, once per prompt. The viewer's arrows walk the listed frames. The older "most SAM objects first: class" order stays, used when nothing is ticked. | Nick wants to find frames with a given object, skip empty ones, and find dense or mixed frames. |
| D125 | 2026-12-01 | **Nick, 2026-12-01** (builder 12's chat, "approved"): the OWL boxes → SAM flow of docs/OWL_FLOW_SPEC.md (Classes page with saved sets, OWL screen with boxes on the GPU, optional box review, SAM from boxes + text, "to check" order); Pick clips / Extract leave the main path; "Mark empty" is not in the MVP; site / date / diver from file names, else blank. | Research 2026-12-01 (spec §Evidence). Human time is the scarce resource: reviews optional, models check each other. |
| D125a | 2026-12-01 | **Lead call, lead 8** (on QE 14's PR 228 and PR 231 FAILs): a class set is loaded, and Make frames runs, only in a project with no SAM results, label review state, frames or Extract job; otherwise refused with a message pointing to a new project, and nothing changes (no confirm-and-rename path; an existing Extract job is never touched). | A set renames and drops classes (tagged red / black urchins would leave review and export); Make frames' Extract plan would move a project's frames and their reviews to dropped/unplanned/. The spec loads a set "into a new project". |
| D125b | 2026-12-01 | **Lead call, Build 2 lead 8** (PR 234; Nick can reverse it): the SAM page's "Text" tick off means boxes only on frames made from OWL stills with boxes; a frame with no OWL box keeps its text prompts, so no frame is left silently unlabeled. With one source on, no mask is marked "to check". | The spec names the two ticks but not frames without boxes (clip frames, stills checked to zero boxes). |
| D125c | 2026-12-01 | **Lead call, Build 2 lead 8** (PR 236; Nick can reverse it): Review boxes keeps a checked still's boxes in `<project>/owl_review/<code>.json` beside the screen's stills.jsonl, which is never rewritten; Make frames and SAM read a still's boxes through `box_review.boxes` (the checked list, else OWL's >= 0.30). A box edit after SAM makes that class stale on that frame: its SAM settings key holds a hash of the class's boxes, so the Run plan counts the frame and Run redoes that class only. | A re-screen or a bad edit never loses OWL's boxes. The key is how SAM already finds stale work (D26), so the SAM page's Run plan shows it with no new state. |
| D125d | 2026-12-01 | **Lead call, Build 2 lead 8** (from the SO end-to-end test; Nick can reverse it): (1) Make frames keeps every OWL still: the Extract job runs with no blur or duplicate drop (OWL already kept one still per window and skipped near-duplicates), so the job, the OWL page and the SAM page count the same frames; Extract's Apply on the Extract page still applies the saved filters to every timed frame. (2) An OWL box covering >= 10 % of the still is not a SAM prompt (SAM fills the box); Review boxes counts such boxes per still and in its totals. Area classes never get box prompts (OWL screens object prompts only). (3) The project page's OWL row shows the screen's state and stills / with boxes; (4) the job is named "OWL screen"; (5) Review boxes shows class names. | E2E test on 4 videos: 5 of 66 stills dropped as blurry with no word; 37 of 89 young-kelp boxes >= 10 % of the still became box-shaped masks. |
| D125e | 2026-12-02 | **Nick, 2026-12-02** (builder 13's chat: flow mock v5, "Build now"): Save as set saves the classes shown on the Classes page (the form's edits, saved to classes.yaml or not), checked as a save would be; the project's own file is not changed. | Nick lost edits: the set held the file, not the screen. |
| D125f | 2026-12-02 | **Nick, 2026-12-02** (builder 13's chat: brand round 2 option 2, then "be bold, fusia"): the app's look: light grey ground, square edges, 1 px rules, no cards; action and "running" colour Fuchsia #c026d3, "done" teal #0f9f8c; mono uppercase labels; a left step rail on project pages (01 Classes, 02 Videos + OWL, 03 Frames + SAM, 04 Export); wordmark "nereus" (placeholder until Nick names it). Fonts: system stack only (D12, nothing from the internet): Inter if installed, else SF Pro; JetBrains Mono if installed, else SF Mono. | Mocks: ~/NereusData/urchin_detector_pipeline/mocks/CHOSEN_*. |
| D125h | 2026-12-02 | **Nick, 2026-12-02** (flow mock v5): the SAM step is "Frames + SAM": tick the classes to mask (saved in sam_sources.json "skip"; an unticked class is left out of Run, Estimate and the Run plan, its results kept), Run SAM with its estimate under it, then Review with what is left beside it. | Mock v5 step 3. |
| D125i | 2026-12-02 | **Lead call, Build 2 lead 8** (QE 14's PR 244 FAIL): Drop on a Review boxes tile also rejects the frame Run OWL made from that still (Review frames' D: moved to rejected/, never erased), so SAM never labels it; Undo keeps it again (kept by hand). Frames stay made by Run OWL, review after (Nick's flow). | Without it a dropped still's frame was still labelled by text. |
| D125g | 2026-12-02 | **Nick, 2026-12-02** (builder 13's chat, flow mock v5 and its questions): Run OWL also makes the frames in the same job: every still with a box (as checked on Review boxes) plus every 10th still with no box (~10 % empty examples), full size from the original video through Extract's code, no blur or duplicate drop. The plan also lists every timed frame the project already has, so a re-run never moves a frame out; **Lead call, Build 2 lead 8** (QE 14's PR 242 FAIL): D125a holds for Run OWL too: a project with any timed frame not made from a screened still, or dropped by Extract's filters, is refused before anything runs (Make frames' message, new projects only); old frames are never re-filtered (the worker checks again). Make frames stays as a route only. | Nick crossed out "Make frames"; empties give training negatives (Nick agreed). |
| D125p | 2026-12-02 | **Nick, 2026-12-02** (builder 14's chat: "You are mixing styles … We need consistency, that is what the demo mock showed … Lists and summaries in table format, user inputs with boxes … the classes vs Sam settings, same type of data entry but shown in two different formats"; the projects page "just repeats what you already know from the sidebar"): one set of control surfaces on every page, per flow mock v5: (1) section titles are one mono uppercase label over a rule; (2) lists and summaries are `table.data`; (3) every entry (classes, SAM settings, class sets, a new project, review filters) is a table with the same header row and 34 px input boxes; (4) each step page opens with one band: the main action with its grey line under it, then filters, then selection tools; (5) long how-to paragraphs and back links leave the pages (the rail navigates; keys show in the viewers). Pages: Projects = New project row (name + class set) + Last job table + Projects table, with a Workspace rail; project page = Overview: one row of numbers and the one next-step button; the class editor lives on the Classes page only; Frames + SAM folds Preview, Run at a set time and Labeled so far under More. **Lead call, builder 14:** a new project starts with Reef Check simplified selected. | Nick's words; mock: ~/NereusData/urchin_detector_pipeline/mocks/CHOSEN_flow_mock_v5_2026-12-02.html. |
| D125r | 2026-12-03 | **Nick, 2026-12-03** (builder 14's chat, review module mock: "Ok build it" with his changes a and b; the mock's 3 RECs taken): Review boxes (OWL) and Review masks + labels (SAM) are one module showing two data sets. Grid (this entry's first PR): one template (`_review_grid.html`: band + tiles) and one script (`reviewgrid.js`: select, drop, undo, Review next, `reviewGrid.mark` for Accept); row 1 = Review next with "N of M frames" (N left to check / to do, M not dropped; "frames" on both, Nick's a), selection tools at the right; row 2 = the filters; one Class select on both (REC 3; the server still takes several `has`); captions carry the object or box count and status, no file or video name (Nick's b); the SAM page's notes, list and running totals fold under More. Detail panel (next PR): one layout, Tab / Shift+Tab, close-up zoom only, score slider on SAM (masks under it deleted on Accept, Undo brings them back, REC 1), light side panel and a dark grey picture backdrop (Nick: "dark grey not black", REC 2). **Builder 15:** the drop calls stay per page (boxes: the still route, D125i; masks: Review frames' D), chosen by the grid's `data-kind`. Panel (part 2): `_review_panel.html` + `reviewpanel.js` hold the layout and every key (Tab / Shift+Tab, X, Space, [ ], Enter, Z, `, F, the add key: boxes B, masks A as in the mock); the page scripts are data adapters. The masks' slider starts at classes.yaml's `confidence` (hides nothing until moved) and hides objects from the picture, the class map, click-to-select, Tab and the legend; areas and masks added by hand never hide; Accept with it is one undo step. The masks' "Masks on" button over the picture and the frame zoom slider leave the panel (Space, the wheel and + / - / 0 remain). | Nick: "when we fix one issue it applies to both screens"; mock: ~/NereusData/urchin_detector_pipeline/mocks/review_module_mock_2026-12-03.html. |
| D125s | 2026-12-03 | **Builder 15** (QE 14's nits on 252, 253, 260): an edited built-in class set (D125k) gets **Reset** beside the set list; the edited copy moves to `<data_dir>/class_sets/replaced/<name>.<time>.yaml` (never erased, so no deletion and nothing for Nick to approve) and the built-in set is listed and loaded again; projects keep their own classes.yaml. The SAM job's item events (job log) carry `relooks` and `wide_boxes` per class, and its done message sums them per class ("seam re-looks: urchin 3; OWL boxes across tiles: urchin 1"). | PR 259 left the reset out because it would delete the edited copy; moving it aside keeps it. sam_raw already held both counts per frame (PRs 259, 263); the log did not. |
| D125q | 2026-12-03 | **Builder 14** (handoff item; Nick: Review boxes thumbnails took 3-7 s each): a still that Run OWL made into a frame is shown from that frame file (thumbnail: JPEG draft decode; viewer: the file itself), never decoded from the video again; a still with no frame is scaled by ffmpeg (`extract.grab_small`) for its thumbnail. Cached as before in owl_review/img/. | Read-only timing on one laptop project: ffmpeg grab of a 4K still 0.24-0.47 s each (dozens at once made Nick's 3-7 s); the frame file's thumbnail 0.02 s. |
| D125o | 2026-12-02 | **Nick, 2026-12-02** (builder 14's chat: one line of classes "is not easy to scan … a table or sorted list is more effective, and repeating this information on each page is redundant"): Frames + SAM shows the classes to mask as one table (tick, colour, class, frames to run; Frames with work as its total), in the Classes page's order, replacing both the line of ticks and the Run plan's class table; Videos + OWL shows no class list (the Classes page and the review pages carry it). | Nick's words. |
| D125m | 2026-12-02 | **Nick, 2026-12-01/02** (feedback 3: "I hit \"estiamte\" and it runs a short sample run of images, instead of estimating how long the whole thing should take"; flow redesign: "unclicking one updates the time estiamte"): the button is named **Time 5 frames** (it labels 5 frames to time the run, D35; results kept) and sits beside Run SAM while no time is known; once timed, the time beside Run updates at once when classes are ticked or unticked: an Estimate made with other classes is rescaled (its 5 frames give a fixed cost per frame and a cost per class, as the preview's do, D26) instead of being called out of date. | Scratch app, real SAM 3: 24.8 s/frame with 8 classes → 24.5 with 7 → 15.5 with 3, no new timing run. |
| D125n | 2026-12-02 | **Nick, 2026-12-02** (builder 14's chat: Videos + OWL "needs me to click on a button and then the old UI loads. This is not correct, they need to be merged and the funtionality simplifed"): adding videos happens on Videos + OWL: the folder picker (path, Open, up one folder, subfolders, Tick all, Add ticked; columns video, length, size) is open when the project has no videos, else after Add videos or opening a folder, and folds with Done. Left out of the flow (still on /ingest): resolution / fps / codec / folder / notes columns, still images, Remove. | Nick's words; the Ingest page stays reachable by URL for those tools. |
| D125j | 2026-12-02 | **Nick, 2026-12-02** (builder 14's chat: "Change the background of the working box to white. Keep the light grey for left hand side bar and header."): the working area is white (`--work`); header and step rail stay light grey #f3f3f5. Amends D125f's light grey ground. | Nick's words. |
| D125k | 2026-12-02 | **Nick, 2026-12-02** (builder 14's chat: presets "do not lock them, just let me edit and modify them"; "when you change the drop down it should load that preset, not make you hit load"): the Set list shows the set the project's classes came from (`<project>/class_set.json`, written on load and on Save as set); choosing a set loads it (D125a's refusal unchanged); Save on the Classes page saves classes.yaml and the shown set. A built-in set saved under its name becomes a copy in `<data_dir>/class_sets/` that is listed once as "(edited)" and loaded from then on; the app's built-in file never changes. **Lead call, builder 14** (within Nick's words): loading writes classes.yaml at once as before (so D125a's guard stays), rather than only filling the form until Save. | Nick saved edits to a loaded preset, loaded it again and lost them: the set was never written. |
| D23b | 2026-12-02 | **Builder 14** (Nick's feedback 2, "SAM is still doing a weird clipping issue based on how the screen is divided"; D23 lets the builder change the tile rule, QE checks): an object mask still touching an inner tile edge after D23's seam merge is looked at once more in a square region reaching past the cut (the tile size, or 1.5 × the mask's longer side, at most the frame's shorter side; the room on the cut side). The mask of the same prompt there that covers at least half of the cut one replaces it (unioned with it). No new setting, so results made before are not marked stale: frames labeled before keep their cut masks until a class of theirs runs again (QE 14's nit on 253); each class's sam_raw entry records `relooks` when any. | Nick's fish (owl_sam_test_01, 4K frame, 1008 px tiles): the left tile found no "fish" for the front of it, so D23 had nothing to join and the mask stopped at the seam (x 806). A re-look took it to x 662 (222 k → 242 k px), 3 re-looks on that frame at ~3 s each; not tile seams of OWL boxes (that frame had none). |
| D23c | 2026-12-02 | **Builder 14** (builder 13's 232 nit; Nick's tile-seam clipping, for OWL box prompts): an OWL box that sticks out of the tile holding its centre is prompted in its own square region holding the whole box (tiles.relook_region: tile size or 1.5 × the box's longer side), instead of being clipped to that tile. Boxes inside their tile are unchanged. No new setting. Each class's sam_raw entry records `wide_boxes` when any (QE 14's nit on 260). | Real SAM 3, one 4K frame, a box around a fish crossing the x 806 seam: mask x 806 → 661 (225 k → 245 k px), +4 s for that box. |
| D23d | 2026-12-03 | **Builder 16** (Nick, 2026-12-03, Review masks on main 03fa4d9: "I am stll seeing clipping issues with the SAM process"; D23 lets the builder change the tile rule, QE checks): (1) when D23b's re-look finds no text mask covering at least half of a seam-cut object mask, SAM's interactive head (the one OWL boxes and Add a missed object use) gets one click at the cut mask's inner point (farthest from its outline) in the same re-look region; its mask replaces the cut one the same way (unioned) if it scores at least the job's confidence, else the cut mask stays. The SAM worker now always loads the interactive head. (2) Object units labeled on a tiled frame record `seam_fix: 1`; a unit saved without it that has an unreviewed mask whose box ends on an inner tile edge is work for Run again (that class on that frame only, shown in the Run plan); a unit with any reviewed mask on that frame is never redone. No key change, so other frames and classes stay as they are. The first Run after this change therefore lists more frames to run than before (the old seam-touching classes, once; the test build's note says so). A unit with any reviewed mask keeps its unreviewed seam-cut masks as they are, not flagged (QE 14 nit on 269: a count or "to check" mark for them is a TRACKER item). Each class's sam_raw entry records `relook_clicks` when any. | Nick's frame (test_04, 4K, run 09:23 on main): urchins scoring 0.41-0.59 in the tile that cut them at x 3426 scored under 0.4 in the re-look, so D23b had no mask to join; 47 masks on 19 of 38 tiled frames had a straight edge (>= 60 % of their side) on a seam, none reviewed; owl_sam_test_01 (Dec 1, before D23b) 91 on 33 frames. Real SAM 3, one click per cut mask: most grew past the seam (x 806 -> 769, 2418 -> 2372); the two bad answers (a clump of urchins, 14-16x the cut area) scored 0.31-0.32. OWL box edges: no box-sourced mask had a straight side on its box (all < 60 %), so boxes are not padded. Before/after (real SAM 3, scratch copies of 10 test_04 frames, 9 tiled): masks with a straight side on a seam 26 -> 3 (the 2 on Nick's frame: the click answer was the clump; SAM's smallest of 3 masks was the single urchin but scored 0.09-0.11), on an OWL box edge 0 -> 0; 1085 masks both runs; 1051 of 1059 masks not cut before unchanged (IoU >= 0.99, min 0.87); class time 470 -> 416 s (after ran second). Existing projects: Run redoes test_04 27 class-runs on 22 frames (8 with Nick's reviewed masks, his screenshot frame among them, stay), owl_sam_test_01 72 on 50. |
| D23e | 2026-12-08 | **Nick, 2026-12-08 4:54 PM** ("Also I am still get straight lines in clipping from SAM - we need to fix that", screenshot of reefcheck_r1 frame 59666a_54054): two causes on that frame, both seam cuts. (1) D23b/D23d only looked again at a mask whose *box* ends on a seam. The merge had joined the urchin cut at x 3426 to a smaller piece past the seam, so its box went past the line and it was never looked at again, though its outline ran straight on x 3426 for 109 of 206 rows. A mask now counts as cut when its outline runs straight on an inner tile edge for at least 40 % of its extent (tiles.seam_edge), as well as when its box ends there. (2) For the two masks the re-look did see (x 3426 and y 1008), the text prompt found no overlapping urchin in the re-look and D23d's click scored under 0.4, so they stayed cut. The click is replaced by SAM's box head (the prompt OWL boxes use), given the cut mask's box pushed past the cut to its longer side (tiles.past_cut_box). Its mask *replaces* the cut one (a union keeps the line) when it scores at least the job's confidence, covers half the cut mask and runs less straight on the seam; else the cut mask stays. SEAM_FIX 1 → 2: Run again redoes an unreviewed unit with such a mask (that class on that frame only; never a unit with a reviewed mask). The sam_raw key `relook_clicks` keeps its name and now counts box completions. | Real SAM 3 on Nick's frame (probe, scratch, not written to the project): masks straight on a seam 3 → 0 of 22, the three box answers scoring 0.69-0.81 (D23d's clicks on the same masks: 0.09-0.55, clumps); before/after image in the thread. reefcheck_r1 now: Run would redo 5 classes on 4 of its 20 frames; no reviewed frame is touched. |
| D125l | 2026-12-02 | **Nick, 2026-12-02** (builder 14's chat: "Use my color pallet for the class presets. And also alow the user to choose their own color from a color pallets if they click on the color squre."): a class may carry `colour: '#rrggbb'` in classes.yaml, used for masks, legends, Review boxes and export; without it the fixed palette by id stays (old projects keep their colours). The colour square on the class form is a colour picker offering Nick's palette first; a new class takes the next unused palette colour. **Lead call, builder 14:** Nick's palette = the style guide's class colours (urchin #e0218a, sea star #7c3aed, fish #0f9f8c, kelp shoot #f59e0b as in mock v5) plus the brand's #c026d3, #1e3a8a, #3b1f6b, #6b6b70; Reef Check simplified: sunflower sea star #c026d3, anemone #1e3a8a, kelp #3b1f6b, rock #6b6b70; Reef Check v10 cycles the 8 in row order. The colour is not part of the SAM key: changing it re-runs nothing. | Nick's words; colours from ~/NereusData/urchin_detector_pipeline/mocks/CHOSEN_brand_option2_purples_2026-12-02.html. |
| D121 | 2026-11-30 | **Lead call (Build 2 lead 8, 2026-11-30); Nick can reverse it** (proposed by S10 builder 10, PR 204; QE 14's FAIL asked for the row): how partly checked frames train the instance segmenter, D66's rule in its instance form (D114 applied per object). On a frame where only some of the run's classes are fully checked: an object of a fully checked class teaches its box, class and mask; an object of an unchecked class is painted grey and teaches nothing; the frame never teaches "nothing here" (`BoxesOnlyBCE`); validation (and the evaluate job) use only frames with every class of the run fully checked. | A mask only ever says "this object against the rest of its own box", so an unlabeled animal of an unchecked class nearby is never taught as anything; the box part is the detector's D66. Lead 8's message to builder 10, 2026-11-30. |
| D65a | 2026-11-30 | **Lead call, lead 6** (proposed by builder 9 after m3, YOLOX-Nano ReLU6 (D118), fell back to the CPU with a GPU-check difference of 0.489): the YOLOX trainer's GPU check (D65) runs the test batch on the CPU in float32, the Apple GPU and the CPU in float64, and falls back to the CPU only when the GPU's worst difference from float64 is over 2x the CPU float32's plus 0.05; all three figures and the rule are recorded in recipe.json (`gpu_check`). | Measured on a synthetic batch (Nano, 256 px): SiLU, CPU float32 vs float64 0.0004 and GPU vs float64 0.0003; ReLU6, 0.328 and 0.239. Every ReLU6 form (nn.ReLU6, clamp, relu + clamp, minimum) gave the same 0.212 GPU vs CPU, and average pooling in place of max pooling 0.254: ReLU6's gradients swing at rounding level on any device, so a fixed limit cannot tell a GPU fault from rounding. The channels-last fault of PR 72 is still caught (its test). Nick can reverse it. |
| D122 | 2026-11-30 | **Lead call, lead 8** (Nick: "make it so", a detector on his urchin frames started from the Urchinbot pre-training; proposed by builder 9): (1) a pre-trained start may be a model of another project in the same data folder, chosen as `<project>/<model id>` on the Train page and recorded in the run's `start` with its project and dataset version beside the licences and sources (the chain checks of D62 unchanged); the scratch Urchinbot project `s8_squares` (dataset v2 and the ReLU6 Nano m4) is copied, not moved, into Nick's data folder as `urchinbot_pretrain`. (2) D117 (3) lifted: a model trained on Nick's frames is converted with calibration tiles from its own dataset version's train split (its run's classes, the trainer's frame rule), on the laptop; any family whose model definition has `build_model` and `export_module` (yoloxproto once it has them), the clamp of D118 on its YOLOX blocks. | The start model lived in another data folder; copying it into Nick's project would leave a model there whose dataset version is not in that project. Nick's frames never leave the laptop (SPEC constraint 1): calibration runs in the laptop's tool environment. Nick can reverse it. |
| D122a | 2026-11-30 | **As built** (builder 9, PR 220; QE 14's nit): yoloxproto has the trained export D122 asks for, `build_model` = `build` (the trainer trains build's module, so the checkpoint keys are build's) and `export_module` = the module in eval mode (three raw maps and the K prototypes); reefcheck_r1's m1-yoloxproto board files were made from PR 220's head d8bb446. | Builder 10's hand-off. |
| D123 | 2026-11-30 | **Lead call, lead 8** (card 53, the instance segmenter on the boards; Nick approved sending his frames to the bench boards, typed in lead 8's chat): (1) a bench card's images may be a project's own dataset version, `<project> v<n>`, test split only: the first `images_n` test frames fully checked for the first model's classes, frozen by path, size and sha256 with their labels and outlines, only files inside that project's `datasets/images` sent; the score page says "your own frames". (2) A yoloxproto model's board outputs are decoded into masks (`score.decode_instance_tile`: the three maps and the K prototypes told apart by channel count, NHWC or NCHW) and scored as the evaluate job scores them (`app.evaluate.instance`: mask AP50, mask IoU; box figures beside), board against the laptop's int8 run of the same file. (3) For each image the board's masks (yellow) over the true outlines (white) are drawn with `app.evaluate.overlays.picture` into the run's `overlays/<model>/`. | Nick's request for a visual per board (lead 8). SPEC constraint 1 allows bench test frames to his bench units. One drawing module (builder 10's), one decode (app/evaluate/instance.py). Nick can reverse it. |
| D123a | 2026-11-30 | **Lead call, lead 8** (cards 53, 54; PR 224): an image card's model whose recipe has no `class_ids` (build_recipe leaves them empty for some runs, and an outside-data model has none) is labelled by its `arch.classes` names, matched exactly to the version's frozen manifest; every name must be there, else the card is refused with the missing names and the version's classes. So a model trained on outside data (one class, "urchin") can be scored on Nick's own frames by that name: those scores are the card's, kept with its run, never mixed into the version's own evaluation figures. | Saving card 53 failed on 8b45c88 ("its recipe names no classes"). The manifest, not the live classes.yaml: ids never change (D6), and it is the version the test frames come from. Nick can reverse it. |
| D124 | 2026-12-01 | **Lead call (Build 2 lead 8, 2026-12-01); Nick can reverse it** (Nick, in lead 8's chat: "Yes make it, then run it and see how things improve."; built by builder 10): the instance segmenter (`yoloxproto`) may start from a model pre-trained here: a YOLOX detector (or a yoloxproto) of the same size and first layer (`variant`), from this project or another of the data folder (D122). Its backbone, neck and box head go into the same-named tensors of the same shape (the class scores only for the same class list, as YOLOX's own rule); the mask branch (`proto.*`, `coef.*`) starts fresh. A ReLU6, P2 or other-size model is refused on the Train page and by the trainer, loudly. The run records the start (D62's chain and licences) and, in `recorded[].start_loaded`, every tensor loaded, left fresh and not used. | The box part of yoloxproto is YOLOX's own layers under YOLOX's own names, so a detector's training carries over; the first reefcheck_r1 run from scratch reached mask AP50 0.25. |
| D125t | 2026-12-03 | **Nick, 2026-12-03** (typed in builder 15's chat: "Yes, tag them purple if that is needed. Also - I'd like a more obvious way to see the detections that SAM and OWL disagree on, that way I can screen the things they disagree on first and then skim the stuff they agree on."). (1) Review masks' **Accept all** sends `tag_rest` (the purple urchin's id; the first urchin type if no class name starts with "purple"): each frame's untagged urchins get it in the accept's own logged step, so one Undo takes back tag and accept; the viewer's own Accept (Enter) still refuses them (D18). (2) **SAM ≠ OWL**: a mask found by SAM's text only or an OWL box only (D125's "to check") gets a dashed amber box on the viewer's picture (amber dashes edged in black; no class box is dashed), "SAM only" / "OWL only" on its line, a "SAM ≠ OWL (dashed)" legend row, and the frame's tile an amber "N SAM ≠ OWL" chip. **Lead call (builder 15)**: the grid's default order is now SAM ≠ OWL first (then by name; "by name" is an option), and a **Show** select keeps all / SAM ≠ OWL / SAM = OWL frames, so Nick screens the disagreements, then shows SAM = OWL and uses Accept all. Deciding a mask (class, tag, delete, accept) clears it, as before. | Tab already visited these masks first, but nothing on the grid or the picture marked them. The fast count reuses to_check_total's skip (no text- or box-only mask in sam_raw: 0 without the overlap rules). |
| D125u | 2026-12-03 | **Nick, 2026-12-03** (on PR 279, relayed verbatim by lead 8: "the orange box showing the difference between owl and sam are too large and the stroke of the line is too thick - it's hard to see things. A better way to do this is to make the think bounding box already around the objet to be dottted. And give me a way to toggle the display on and off."). Replaces D125t's dashed amber box: an object SAM and OWL disagree on keeps its own box, colour and width, drawn dotted (no extra box, no padding). **Diff marks** on the filter sub-line (and the key **M**, in the grid and the viewer) shows or hides the marks: the dotted boxes, the legend row and the tiles' "N SAM ≠ OWL" chips; off, every box is solid (`picture?marks=0`). Remembered per browser (localStorage, D125t's grid state stays per tab). M joins the reserved review keys, so no urchin type takes it. QE 14's nit on 279: Accept all names the type it tags with (purple, or the first urchin type), not always "purple". **Class chips** (Nick, same day, relayed by lead 8: "toggle the bounding box and mask on and off by clicking on the color icon next to the class name"; his mock reply "Build it but do not add any text to explain about clicking on the color swatch"): each chip in the viewer's class list is a button that hides or shows that class's masks and boxes on the picture (`picture?hide=`, class ids, `u` = untagged urchins); a hidden chip goes hollow, its Shown count stays; a hidden class is not picked by a click (`at?hide=`) nor visited by Tab; kept while the page is open. The SAM ≠ OWL row's dotted chip is the Diff marks toggle. No help text. QE 14's nit on 280: Accept still accepts (and ticks fully checked, D64a) a class whose chip is off, so while any is off its label reads "Accept (N hidden)" (with "deletes N" when the score slider hides some too). | The thick padded box hid the object it marked. |
| D126 | 2026-12-03 | **Lead call, Build 2 lead 8; Nick can reverse it**: when an mpremote call of the bench agent reads b'' ("could not enter raw repl") from an AE3 or N6 whose port is still there (enumerated, USB CDC), the agent resets that board's USB device only (USBDEVFS_RESET on /dev/bus/usb/BBB/DDD, found from the board's own by-id port through sysfs; no sudo: the plugdev udev rule), logs board, port (masked), device and time in agent.log, waits for the port to come back (up to 15 s), and runs the step once more. A second b'', a refused reset or a port that does not come back stops the run (no_answer) with the recovery: power-cycle (a reviewed card) or the udev rule. A board whose port is gone is not reset; no other device, no hub, no power cycle, no loop. Built by builder 15 (`UsbLayer`, `N6.usb_reset`; the ioctl and the waits reused from nereus-camera-test-rig's scripts/board_probe.py). Records (QE 14 on 270; lead 8 after card 62): the step's agent answer carries `usb_reset` / `usb_resets` (a time answer lands whole in timing.jsonl); the laptop's transport keeps them until the image step takes them for its images.jsonl line; run.json gathers every reset from timing.jsonl, images.jsonl and a step that stopped after its reset. | Rig test 6, cards 57-60 (QE 13): the MCU keeps running (ticks_ms through the stall) while its USB CDC data path wedges after a session ends, 7 of 7 stalls, both hosts and both boards; `usbreset` cleared it with no power loss on both AE3s and both Pis. The rig card that checks this on the rig is rig test 6's (QE 13). |
| D127 | 2026-12-03 | **Nick, 2026-12-03** (typed in Build 2 lead 8's chat, relayed verbatim to rig test 6: "use the pi 5 for the ae3"): the Pi 5 of unit 2 is the AE3's hardware-in-the-loop host; AE3 image cards run on it, not on unit 1's Pi Zero 2W. | Card 58 (rig test 6, QE 13): same m2 card, AE3 #2 on the Pi 5 vs AE3 #1 on the Pi Zero: 0 / 52,416 vs 1,476 / 53,892 (2.74 %) output lines corrupted over USB CDC, 20.3–23.4 vs 105–115 s per frame (5.2×), same board time (11.42 vs 11.50 ms). Earlier Pi Zero AE3 runs 3.56 % and 2.79 %. Cards 59, 62–64 then ran on the Pi 5 (docs/MILESTONE_1.md §4). |
| D128 | 2026-12-03 | **Nick, 2026-12-03** (same message: "do not use tailscale for ssh since we are all on the local network together just use ssh so no one is blocked from sign in"): the laptop reaches the bench units by plain ssh over the local network (the units' `.local` names in the laptop's ssh config), not through Tailscale. Messages and recovery hints name LAN ssh (PR 274's power-cycle message). | Tailscale's extra sign-in check stopped rig ssh until Nick signed in from his browser (Build 2 lead's log, 2026-11-27). Rig test 6 confirmed both units answer over the LAN with the ssh config already on `.local` names (lead log, 2026-12-03 2:45 PM). |
| D129 | 2026-12-03 | **Nick, 2026-12-03** (his OK in rig test 6's chat, reply button "Yes, update and reboot" to the question to update unit 2's Pi 5 bootloader to 2026-05-26 and reboot it under card 63): unit 2's Pi 5 bootloader EEPROM was updated from 2025-06-13 to 2026-05-26 (card 63, QE 13 PASS) and is kept on purpose for the HIL host; the undo is Nick's recovery SD card (unit 2's RESTORE.md). | The update was pending and the update service enabled, so any reboot could apply it unplanned; card 61 stopped before a reboot for that reason. After the update: bootloader 2026/05/26, config unchanged, the usb-storage quirks in /proc/cmdline at boot, both boards answer, smoke run 13/13 at 11.419 ms with one D126-recovered wedge (rig_test_6_card63_results.md). |
| D130 | 2026-12-07 | **Lead call (Build 3 lead, project thread); Nick can reverse it**: the deploy station is unit 2's Pi 5 (D127), driven from the laptop app over LAN ssh (D128). It reuses the bench agent (`app/bench/agent/`) and its board code (N6, AE3, USB reset D126) to find a board, install and run checks. The station stays headless; every screen is in the laptop app. | Nick, 2026-12-07: "use the Raspberry Pi 5 that I've got set up already"; the bench agent already drives both OpenMV boards from that Pi (docs/MILESTONE_1.md). |
| D131 | 2026-12-07 | **Lead call; Nick can reverse it**: a Raspberry Pi Zero 2W reaches the station by a USB data cable in its USB port (not PWR IN), in USB gadget mode (`rpi-usb-gadget`, in Raspberry Pi OS Trixie images from 2025-10-20; the Zero then appears as a USB Ethernet link). The first time, the user pairs once with the Zero's password and the station stores an ssh key; there is no Wi-Fi scan and no typed address. Open: the bench Zero's OS version (checked on the rig by the test session). | Raspberry Pi news, "USB gadget mode in Raspberry Pi OS: SSH over USB", 2026-01-21. Nick asked for a safe route that does not need hostnames or passwords each time (2026-12-07). |
| D132 | 2026-12-07 | **Lead call; Nick can reverse it**: install checks are copy, model checksum, same outputs as the laptop's int8 run on 10 of the version's test frames (D116's route), one camera picture, and inference ms per tile on the board. No field logging to the board's SD card in this MVP (Nick asked what it was for; dropped). | Nick's feedback on the mockups, 2026-12-07. |
| D133 | 2026-12-07 | **Lead call; Nick can reverse it**: on Laptop vs device, "Found" and "False boxes" are counted at IoU 0.5 and score >= 0.3 on the version's test frames, as in S9; a frame "matches the laptop" when the device finds the same ground-truth objects as the laptop's full model on that frame. The side-by-side view shows device misses dashed and sorts frames with a difference first. | Nick's comments on the mockups, 2026-12-07 ("Hardware", "Frames matching laptop"). |
| D134 | 2026-12-07 | **Lead call; Nick can reverse it**: Train new uses fixed recipes. Boxes = m2's recipe (YOLOX-Nano ReLU6, 256 px, from the Urchinbot m4 start, 300 epochs); Outlines = m3's (yoloxproto-nano, 256 px, from Urchinbot m1, D124). Both selected = two train jobs, one after the other. | docs/MILESTONE_1.md: the two models proven on all three boards; Nick, 2026-12-07: "a single detector ... and a single instance segmenter". |
| D135 | 2026-12-07 | **Lead call; Nick can reverse it**: the rail's customer path is Videos, Label, Dataset, Train, Deploy; today's engineering pages (Fit, bench cards, Sizes, Compare, Jobs) stay, under Advanced. | Mockups approved 2026-12-07; SPEC Build 3. |
| D136 | 2026-12-07 | **Lead call; Nick can reverse it**: quantizing and compiling run on the laptop as today (N6 needs Docker, D52; AE3 Vela; Pi LiteRT). A missing tool is a blocked state on the Deploy page that names it and its fix. | Reuse of S6 / S11's convert job. |
| D160 | 2026-12-13 | The app stays on Nick's laptop; no hosted ML service is built now. It reaches the cloud only to Import a customer's media and to Publish result sets, through the Nereus dashboard service; the dashboard project's "Nereus ML job API contract v1" (hosted job list, approvals, pull workers) is kept unchanged for the later move to a remote GPU. Numbers D137–D159 are left free for open draft PRs. | Nick, 2026-12-13 (project thread and his comments on the plan doc): hosting would slow him down while the UI is not polished; he wants a remote GPU eventually. |
| D161 | 2026-12-13 | Files move only over signed links the dashboard issues; the laptop holds no R2 keys, only a staff API key in `config.local.toml`. | Nick, 2026-12-13: "option A is the safer, and scales once this app lives on a server". |
| D162 | 2026-12-13 | Every Publish makes one immutable result set under `orgs/{org_id}/results/{result_set_id}/`: `annotations.coco.json` plus a manifest (`source` auto_label / model / edge, `generator`, `model_version`, `classes`, `produced_at`, `produced_by`, `review`, `media_ids`). Classes are set on the laptop per run; the dashboard has no class controls. | Nick, 2026-12-13: auto-labels, our trained models and edge inferences must be told apart, with who made them, the model version and the date, because improved models will run on the same images. |
| D163 | 2026-12-13 | A video replay is the video stored once as a media item plus a per-frame result set (boxes, masks, track ids); the dashboard draws the layers. No overlay video is rendered. | Nick, 2026-12-13: no duplicate videos; a layer per model version. Costs: the dashboard needs a frame-synced player, and 4K HEVC may need one web-playable copy. |
| D164 | 2026-12-13 | Live ship alerts are out of scope until a cloud runner exists; the laptop processes a stored time span. An overnight batch runner for a day's images comes later. | Nick, 2026-12-13. |
| D165 | 2026-12-13 | **Lead call; Nick can reverse it** (corrects D161's wording): the staff API key sits alone in its own file outside the repo, owner-readable only; `config.local.toml` `[cloud]` names that file and the dashboard's address, never the key. A `staff_key` line in the config is refused. Plain http is taken for 127.0.0.1 and localhost only. The client and the stand-in use the standard library only (no new dependency). | SPEC hard constraint 2 and config.example.toml ("never put tokens or passwords in either file"); the key rides on every call. |
| D166 | 2026-12-13 | The dashboard gets a media upload tool: users upload stills and video to their account; video is converted once into an H.264 web copy with the original's frame rate and frame count, and the laptop works on that copy. The original is kept too and offered as `original_url`. The laptop uploads no media, so the data API has six calls, under `/api/v1/ml/local` (`/api/v1/ml` stays free for the later remote version). | Nick, 2026-12-13 (project thread; "Keep original and web copy" on the decision card). Working on the web copy keeps result-set frames in step with the dashboard's player. |
| D167 | 2026-12-13 | **Lead call; Nick can reverse it**: the client refuses every redirect on a data API call (urllib would resend the staff key to the new address); a signed-link download follows at most 3 redirects, each to https or this laptop. A media row from the dashboard is checked before anything is opened (link, size, SHA-256 form) and a bad row is one failed file. A file from an earlier run counts as fetched only if its size and, when listed, its SHA-256 still match. A staff key file inside the repo folder is refused; the permission check is skipped where the system has no owner / group / other bits. | QC on PR 299 (thread "Review PRs for quality issues"), findings 1–6 and 9. |
| D168 | 2026-12-14 | The laptop converts uploaded video (Nick's choice, reported by the dashboard project 2026-12-14; replaces D166's "converted on the server" and "the laptop uploads no media"). Five more calls under `/api/v1/ml/local`: list waiting videos, claim (30-minute lease, renewable), ask for part upload links, complete with the measured width, height, fps, frame count and duration, or fail. The web copy is software x264 CRF 18, `yuv420p`, constant frame rate, `+faststart`, a keyframe a second, and its measured frame count is the reference for result sets. Hard constraint 1 holds: the file goes to Nick's own R2 over signed links. **Lead calls; Nick can reverse them**: audio is kept as AAC; detection runs on the 8-bit web copy for ten-bit and HDR originals too (HDR originals are refused for now: D171); the app polls for waiting videos once a minute while open. Camera media has no SHA-256, per-item position, or video measurements today: the laptop checks size and first bytes, uses the camera's position, and measures a camera video itself before publishing on it. | Dashboard project doc "ML_worker_local: media upload and conversion on the Mac". ffmpeg and ffprobe are already what `app/stages/ingest.py` and `extract.py` use. Not yet checked on a real clip: the ffmpeg command, and how an HDR original looks after the 8-bit conversion. |
| D169 | 2026-12-14 | `app/cloud/convert.py` makes the web copy: one video at a time, oldest first; the original is checked like any import (size, SHA-256, first bytes); every number sent to the dashboard is read by ffprobe from the finished web copy with all frames counted; the copy must be H.264, `yuv420p` and at most 3840 x 2160 (2160 x 3840 for a portrait picture) or it is not sent. A picture larger than that is scaled down to fit, never up, and odd sides are made even. One background thread renews the claim every 10 minutes from claim to complete, since the download, the frame count and the upload can each outlast a claim; a refused renewal kills ffmpeg and leaves the video for the next run. ffmpeg's messages go to a temporary file, not a pipe, and ffmpeg is stopped after an hour or 2 minutes per second of video, whichever is longer (`ffmpeg_timeout`, call 11). ffmpeg and ffprobe open local files only (`-protocol_whitelist file`). The original's frame count is sent beside the web copy's (`converter.source_frame_count`) and counts more than 1 % apart are flagged in the result. Before a claim, the work folder must be outside the repo and have room for four times the original plus 1 GiB. A video ffmpeg or ffprobe cannot read is reported with call 11; a network failure is not, so the claim runs out and the video is offered again. Part upload links pass the same address check and redirect limit as download links. Nothing is left in the work folder. **Lead call; Nick can reverse it**: no conversion starts while a training or labeling job holds the Mac. Not done yet: range-resume of a large download (bite 2f); tone mapping of HDR originals (bite 2e decides it on a real clip). | Coordinator's decisions on QC's notes for PRs 301 and 302. Checked only on ffmpeg's test pattern (mpeg4 and H.264 4:4:4 sources, 29.97 and 25 fps, with and without sound); real HEVC, varying frame rate and HDR wait for the Mac (bite 2e). `-fps_mode` needs ffmpeg 5.1 or newer; the Mac's version is not yet checked. |
| D170 | 2026-12-14 | The result-set writer (`app/cloud/resultset.py`, standard library only) takes labels from one of two readers and Import's `nereus_import.json` records; it reads no image and runs no model. Reviewed labels come from the dataset export the app already makes (`export/detector_coco.json`, `export/frame_metrics.csv`: the frames accepted on the Review page). Unreviewed labels come from `app/export/rawlabels.py`: every kept frame with SAM results, accepted or not, through the same `state.final` and outline code as the Review page and the export; this is the SF Bay first deliverable (raw OWL and SAM boxes, masks and scores). A frame is a media item's when its source file is that item's file inside an Import folder, by whole resolved path, because camera media ids are row numbers and can repeat as file names. A video frame gets `frame_index` = its time times the web copy's frame rate, rounded, and must fall inside the video's frame count. The generator must hold the request doc's keys for its source, and a model or edge set needs `model_version`. **Lead calls; Nick can reverse them**: `review` is never guessed upward: unreviewed labels publish only as `auto_label` with `none`; accepted frames publish as `spot_checked` unless the person publishing says `full` (Accept all and the automatic class ticks mean an accepted frame was not always looked at class by class); frames whose source was not imported from the dashboard are left out and counted, not refused; untagged urchins are left out of unreviewed sets and counted; an object a person drew is published with score 1 and `added_by_hand` true; `info` repeats the manifest and adds `org_id`. | Reuse before rewriting (D41, D44). QC on PR 303. On `main` only a person's click on the Review page accepts a frame (`app/stages/review_labels.py`); the Gemma judge of draft PRs 294 and 297 is not on `main`, and when it lands it must record who accepted so a machine-accepted frame is never published as person-reviewed. Not yet checked: a real project, and whether a frame's stored time lands on the same frame in the web copy (bite 6). |
| D171 | 2026-12-14 | Converter on real clips (bite 2e, Mac, ffmpeg 8.0.1, preset slow, 20-second cuts). As merged in D169 every real clip failed: GoPro and rig video is full range (`yuvj420p`), ffmpeg 8 keeps that through `-pix_fmt yuv420p`, and the copy was rejected after the whole encode. Fix: the scale filter ends in `out_range=tv` and the output is tagged `-color_range tv`; the copy is then `yuv420p` and looks like the source (mean luma 101.97 against 100.93). With the fix: 3840 x 2160 HEVC 600 of 600 frames, 85.5 MB in and 140.5 MB out, 131 s (about 20 minutes for a 3-minute clip); a varying-frame-rate rig clip 76 frames in and 77 out; 5.3K 60 fps HEVC scaled to 3840 x 2160, 1199 of 1199 frames, 282 s (about 42 minutes for 3 minutes); `moov` before `mdat` in all. **Lead call; Nick can reverse it**: an HDR original (PQ or HLG transfer) is refused before the encode with `hdr_not_supported`, because the plain 8-bit conversion of a ten-bit PQ clip came out washed out and wrong in colour (mean luma 97.6 against 125.8), and one tone-mapping setting tried was too dark; tone mapping is chosen when a real HDR clip exists. Ten-bit video that is not HDR is converted as usual. | Measured by the rig session; report in the data folder under `si2e_convert_check/report.md`. The HDR clip was synthetic: none of the 220 clips in the data folders is ten-bit or from a phone. Not checked: a real HDR or phone clip; a browser playing the copies. |
| D172 | 2026-12-14 | Publish (`app/cloud/publish.py`) writes a result set to its own folder under the project's `published/` before anything is sent: `annotations.coco.json`, `manifest.json` and `publish.json` (customer, files with size and SHA-256, state, result set id). The folder's name and the Idempotency-Key are the first 32 hex characters of a SHA-256 over the images, annotations, classes, customer and the manifest without `produced_at`, so calling publish again on a set that stopped half way gives the same result set and fresh links, and publishing unchanged labels a second time, even after building them again, gives the same set. Each file is streamed to its link with the content type given in call 5. A set whose state is ready is never sent again; a file changed after it was prepared is refused. Upload links pass the signed-link address check and redirect limit. | D162 (a published set is never overwritten); the request doc's call 5 (`Idempotency-Key`) and call 6. Checked against the stand-in only. |
| D173 | 2026-12-14 | Lead call: Import from Nereus is a section of Media Ingest and a job (`nereus_import`). The page asks the dashboard for the customers, and for the chosen customer's cameras, each time it is shown; it never shows or stores the staff key, and the job file names the key file only. Every customer has one import folder, `<data folder>/nereus_imports/<org id>/`, shared by all projects, so a file fetched once is not fetched again and a still's source path (which Publish matches on, D170) is the same in every project. The job downloads with bite 2a, then adds only the files this run asked for (not the whole shared folder) with the existing add-from-folder code. The page itself never asks the dashboard: the form with the customers and cameras is loaded by a second request with a 5 s wait, so Media Ingest opens the same offline. One import per customer at a time, across projects. Errors are shown from a fixed list by code. A camera's video is left out and counted in the job's last line: its link is the small browser copy (D168). Dates are whole days in UTC. | SPEC hard constraint 1 (signed links only, key outside the repo, D165); reuse of `ingest.add_stills` and `ingest.scan`; QC PR 301. Checked in a browser against the stand-in only. |
| D174 | 2026-12-14 | Lead call: conversions run as jobs. While the app is open and connected, a background thread asks the dashboard for waiting uploads once a minute (`nereus_convert_worker.Poller`). When no job is queued or running it queues one `nereus_convert` job for the oldest waiting video; the job converts that one video (D169) and ends. One video per job, in the app's single queue, means a conversion never runs beside a training or labeling job, and a job queued during a conversion starts as soon as that video is done. A video that did not end ready is not queued again for 30 minutes (one claim's length), so a broken upload cannot fill the job list. The job cannot pause; Cancel ends it and the claim runs out by itself. Media Ingest shows what the last round saw and the newest conversion job; the page makes no dashboard call for it. Work files go in `<data folder>/nereus_convert/`. Long runs often live outside the app's queue (detached training or labeling scripts), which the app cannot see: an empty file `<data folder>/nereus_convert/PAUSE` holds conversions while it exists (such a script creates it and removes it, as with the training chain's PAUSE file), and `[cloud] auto_convert = false` turns them off; waiting videos are still listed, with the reason (QC PR 307). Two copies of the app on one data folder are already refused (QE PR 32), so there is one poller per data folder. | D168 (once a minute; nothing starts while a job holds the Mac); the job module's one-at-a-time queue (D32). Checked against the stand-in on a test pattern only. |
| D175 | 2026-12-14 | Lead call: Publish to Nereus is a section of the Export page and a job (`nereus_publish`), with two buttons. "Publish auto-labels" sends every kept frame that has SAM results, accepted or not, as source `auto_label`, review `none` (Nick's first SF Bay deliverable: the raw boxes, masks and scores). "Publish reviewed labels" sends the last dataset export, as source `auto_label`, review `spot_checked` (D170: Accept marks every class checked by itself), or `full` when the person ticks "I checked every class on every frame". Neither button is the page's main button; Export stays that (style guide rule 4). The generator names the OWL model id, the project's SAM model setting and the repo's commit (the package version when there is no git); `produced_by` is the Mac's user and host name. Frames are matched to media through the Import records in the folders the frames came from (D170); frames from anywhere else are left out and counted. The set is written under the project's `published/` and sent (D172); the page lists those sets from disk and makes no dashboard call. A camera item's position is not sent: the result set format has no position field, the dashboard already holds it per camera. | D162, D170, D172; `rawlabels.from_project`, `resultset.from_export`. Checked in a browser against the stand-in on a synthetic project only. |
| D176 | 2026-12-14 | The dashboard lead answered the open points (comment on the request doc, 2026-12-14). (1) Call 9 is as assumed, with `parts_expire_at`; call 10 takes `parts: [{part_number, etag}]`. (2) A refused or expired link is R2's own 403; one fresh link per 4xx stays. (3) Correction: a camera video's `url` is the camera's original file, a raw H.264 stream (`video/h264`), and the small browser MP4 is `playback_url`. Import now takes camera video (this reverses the "left out" of D168 and D173). Lead call: a raw stream has no container, so no times and no seeking; the import job puts it in an MP4 beside it (`convert.wrap_h264`), copied untouched when that keeps every frame and encoded again (x264 CRF 18) when the stream has reordered frames, and checks the frame count either way. The stream carries no dependable frame rate, so the MP4 is timed at the dashboard's `fps` when listed and at a nominal 30 otherwise (`fps_assumed` in the Import record). A frame's number is exact either way, so a result set gives `frame_index` for such a video and no `time_s`. The record's `fps` is the rate the frames were timed at, not ffprobe's average (29.94 for a 30-a-second copy on the Mac's ffmpeg 8), since a frame's number is worked out from it. The re-encode path writes limited range (D171). An uploaded raw H.264 stream is refused by the converter. (4) Call 5's upload links are signed with the `content_type` sent in call 5, lowercase; Publish sends exactly that header (it already did, D172) and the stand-in now refuses any other with 403. | The dashboard lead's comment; measured on test-pattern streams in the cloud container (ffmpeg 6.1.1): a copy of a stream with two B-frames kept 58 of 60 frames, hence the count check. Not yet run on a real camera stream or on the Mac's ffmpeg 8. |
| D177 | 2026-12-14 | Lead call (reverses D171's refusal): an HDR upload (PQ or HLG, as iPhones record by default) is tone-mapped to standard BT.709, 8-bit, limited range for the web copy: `zscale` to linear light and BT.709 primaries, `tonemap=hable`, back to BT.709, then the usual settings; the original is kept as before. The converter's settings text says so. It needs ffmpeg built with zimg (Homebrew's is); without the `zscale` filter the video is refused with that fix. A web copy that is still tagged HDR is not sent. From the same Mac test: (a) an expected refusal ends a job through `jobctl.worker.fail` with its reason and no traceback; (b) the import job makes the thumbnail of each video it adds; (c) a wrapped camera MP4's Import record row holds the MP4's own size and SHA-256, the raw stream keeps its row; (d) area classes (kelp, rock) go out with the auto-labels as one outline per region; the reviewed dataset's label file holds objects only, so a reviewed publish says on its last line that areas were not sent; (e) the Import record keeps the customer's camera names, and Media Ingest and Videos + OWL show camera and capture time (UTC) for imported media; (f) the Overview links Import and Publish; (g) a job kind that cannot pause shows no Pause button. | The Mac's end-to-end test against the stand-in on main `56716e1` (coordinator, 2026-12-14): Import, conversion (4K HEVC 449/449, phone VFR 499/499) and Publish passed; these were its findings. Tone mapping checked on test-pattern PQ and HLG clips in the cloud container (ffmpeg 6.1.1) only. Looked at on the Mac (ffmpeg 8.0.1) with a real iPhone HLG clip the same day: 562 of 562 frames; saturation like macOS's own standard conversion, about 20 levels brighter, under 0.02% of pixels clipped. |
| D178 | 2026-12-15 | Lead call: Import takes media rows as staging lists them. (a) A row with no SHA-256 (empty or null) is checked on its size and first bytes only, and its Import record row says `"verified": false`; a listed SHA-256 is still checked. (b) A row listed as `application/octet-stream` is typed by the first 12 bytes behind its link (one small range request; JPEG, PNG, HEIC, MP4, QuickTime; a raw H.264 stream is never guessed; an ISO file counts as MP4 only by a known MP4 brand, so AVIF, M4A, CR3 and 3GP are skipped; a type that is not the row's `kind` is skipped; a refused link gets one fresh one) and the record says `"typed_by": "first bytes"`. (c) A phone's HEIC or HEIF photo is fetched as it is and a JPEG is made beside it with macOS's `sips` (`app/stages/heic.py`); the JPEG has its own record row with the photo's media id, its own size and SHA-256 and `made_from`, like a wrapped camera MP4 (D176), and the project and Publish work on the JPEG. No library is added: Pillow reads no HEIC, and `pillow-heif` bundles LGPL libraries that would need Nick's licence check. On a machine without `sips` a HEIC photo is skipped with that reason. (d) The record gains `skipped`: files of a kind the app does not take (or untyped with unknown first bytes), each with its reason; `failed` stays for files the app takes and could not get. The job's last line counts both. | The first read of staging (coordinator, 2026-12-15): every row had an empty sha256, one customer had 142 HEIC photos and 13 `application/octet-stream` files. Tested against the stand-in with a stand-in for `sips`; a real HEIC photo (pixel size, upright orientation) is checked on the Mac. |
| D179 | 2026-12-15 | Publish reads the upload links as staging lists them. Call 5 answers `files[]`, each row with the file's `name`, `bytes`, `sha256`, `content_type`, `upload_url` and `upload_url_expires_at`; the first stand-in answered `uploads[].url`, which the first Publish to staging showed to be wrong (the set was made, no link was found, nothing was uploaded). `publish._links` reads `files[].upload_url` and still reads `uploads[].url`; the stand-in now answers as staging does. Import's camera list shows a camera with no name by its id. | Found by the Mac's first Publish to staging, 2026-12-14 PT. |
| D180 | 2026-12-15 | Nothing sent to the dashboard says who ran it. A result set's `produced_by` is the fixed label "Nereus labeling machine" (`nereus_publish_worker.PRODUCED_BY`), not the Mac login and host name as before. A failed conversion's message (call 11) has the home folder taken out and every folder path cut to its last part (`convert.no_paths`; the conversion work folder and the home folder are taken out whole first, since a folder name may hold spaces, QC PR 315), because ffmpeg's last line can quote a full local path. Checked and unchanged: request headers carry the staff key and content type only; the label file's image rows carry the frame's file name and media id, no folder. The two sets already on staging (`rst_UlDZMsbOFvIS0pfUizlL8B`, `rst_v64QUstLBU14Q1TNIsZxfq`) hold the old value and cannot be changed from here. | Nick, 2026-12-14 PT: "I'd rather say generic Nereus machine for labeling nothing about me". Changes `docs/source/build4_data_api_request.md`'s "the person and machine that ran it". |
| D181 | 2026-12-15 | Lead call, with the dashboard lead: two more calls. Call 12, `GET /orgs/{org_id}/result-sets/{result_set_id}`, answers the set as call 6 does plus `files[].download_url` (signed GET, 1 hour) once ready; call 13, `DELETE` on the same path, removes the set, its files and its idempotency key in any state (204; 404 for an unknown id). After each Publish the job reads the set back (`publish.check`): listed size and SHA-256, then the bytes behind each link, compared with the files on disk; a set that does not read back the same fails the job with that reason, a dashboard that cannot be asked is said on the job's last line and is not a failure. The Export page's set list has "Delete from Nereus" (`publish.withdraw`, one call made at once, with a confirm): the local record becomes `withdrawn` and keeps the old id, the files on disk stay, and publishing the same labels again makes a new set. A 404 that names no result set (a dashboard without the call) is an error, not "already gone". This narrows D162's "a published set never changes": it still is never edited, but staff can remove it. | Asked for after the first real Publish (2026-12-14 PT) left an empty set stuck in uploading and two sets holding a login name (D180). Dashboard lead's answer in the request doc thread, 2026-12-15: both calls built on their side the same day; nothing draws result sets yet. Tested against the stand-in only. |
| D137 | 2026-12-08 | **Lead call; Nick can reverse it**: install and test on the station is one `bench` run from a fixed card (`app/studio/station.py`): the device's built file at 256 px, the model's own training set's first 10 test frames (D123), 3 timing windows of 100. The card is written by "deploy station" and reviewed as "deploy station fixed card (D132a)": the template is reviewed once, in its PR, not per install. Then a `bench_score` job reads the run on the laptop. So every bench rule holds (backup, read-back, stop rules, rig log), and the board is left as found at the end: the N6 ends on its base ROMFS0. The model is not left on the board, because no program on the board runs it yet; leaving it installed waits for that program. | Reuse of S7's bench and D116's images stage; SPEC constraint 9. |
| D138 | 2026-12-08 | **Lead call; Nick can reverse it**: "Same results as this computer" counts test frames where every box of the laptop's int8 run (at the evaluate threshold) is matched by a device box of the same class at IoU 0.5 and the device has no extra box (`score.box_agreement` per frame). The station's camera picture check (D132) waits for the board program. | D132, D133. |
| D139 | 2026-12-08 | **Lead call; Nick can reverse it**: the station for a device is the first bench unit in `config.local.toml` whose cameras list it (D130); its name is never shown or put in git. | SPEC constraint 9. |
| D140 | 2026-12-08 | **Lead call; Nick can reverse it**: on the Pi 5 station, about every second `mpremote exec` session to the N6 and the AE3 (both stock v5.0.1) printed its answer and then never ended; the first session after a USB reset always ended. It was reproduced in plain mpremote 1.29.0, outside our code, and a reboot did not cure it. The agent now (1) ends a short question (find, info, listings) 5 s after its answer if it does not end; (2) keeps a stalled session's answer when it printed one, then resets that board's USB device (D126's reset, this board only), so the next session starts clean; (3) resets and runs once more a session that stalled with no answer and whose port is still there. A second stall stops as before. Root cause still open. | Rig run 2026-12-08 (stall rates in the data folder's rig_backup, 2026-12-07_pi5_v501); D126. |
| D141 | 2026-12-08 | **Lead call; Nick can reverse it**: an images card never ends inside its last timing exec. The AE3 /flash default (lead 2, Q3) removed nb_* in the last timing, before the images stage (D116), so the station's m2 install on the AE3 (card 12) stopped not_loaded at Same results. An images card now ends in its own end step (as "off" did before); asking for the end in exec on an images card is refused. The fake AE3 ignores the end in exec, which is why the tests missed it. | Rig run 2026-12-07 card 12 (rig_backup 2026-12-07_pi5_v501); tests/test_bench_images.py. |
| D142 | 2026-12-08 | **Lead call; Nick can reverse it**: the station's "Same results" check (D138) no longer counts a box within 0.05 of the score threshold that only one side has. In the m2 install on the AE3 (card 13), the device found all 157 of this computer's boxes, but it also had 5 extra boxes at 0.305 to 0.317 where the laptop scored 0.298 to 0.299, which is int8 rounding on the NPU. Every clear box (score at least threshold + 0.05) must still match at IoU 0.5 both ways, on every test frame. | Rig run 2026-12-07 card 13 (rig_backup 2026-12-07_pi5_v501); tests/test_studio_station.py. |
| D143 | 2026-12-08 | **Lead call; Nick can reverse it**: a training set whose object classes carry none of the ReefCheck default names (reefcheck_r1 v1 has one class, "urchin") now defaults to all of its object classes instead of none. Before this, Train new counted "0 urchins" and would have started training with no class. | Review copy, 2026-12-08; tests/test_dataset_loaders.py, tests/test_studio_train.py. |
| D144 | 2026-12-08 | Nick's UI review 1 (Train): (1) the model types use the industry's names, Object detection and Instance segmentation; a model's own name is "Detection n" / "Segmentation n". (2) Train new picks the type with two picture tiles that show the same frame zoomed in, once with boxes and once with filled outlines. The frame comes from the project's own newest dataset version at request time and is never in git (SPEC: no real frames in git). (3) The Training page is gone: training shows on the Models list, with its status, time left and Pause / Resume / Cancel, and Train lands there. The old URL redirects to it. (4) The Jobs table shows item, result, images and files as columns, with short paths (the full path is in a tooltip), the buttons on one line, and settings in the Job cell's tooltip. | Nick's annotated screenshots, 2026-12-08; tests/test_ui_review_1.py, tests/test_studio_train.py. |
| D145 | 2026-12-08 | **Nick's UI review 2** (relayed verbatim by the coordinator: "Minimize the steps, try to keep the user on one page at a time and reduce sub-page jumps. The new deploy page is a good suggestion … Simple is better. The key idea to add: Model types should be visually separated for easier screening and sorting. I will want to build both types and test them on hardware to see if I can afford to run masks or not."). (1) **Models**: one block per type (Object detection, then Instance segmentation), each with a small type picture, the same columns in both (the headline score is mAP50 for boxes and mask mAP50 for outlines, in the same place), the change against the best older model of the same type, a Best tag, where the run started (Urchinbot or "from scratch" in orange), the devices it is built for (installed ones in teal with ✓), and sort by Newest or Best score. Stopped and failed runs fold under "Show N stopped". (2) **Train new** shows per type where it will start, the best so far and its time; the time comes from the newest finished run of that type. (3) **Deploy is one page per device** (tabs for Pi Zero 2W, N6, AE3): tick models in their type's block, sorted by score; each row shows the score, ms per tile on that device, the file's size, and its state. Build, its progress, time left, Pause and Cancel, and Install all run in the row. A **space bar** fills as models are ticked, against the device's model area (24 MiB on N6 and AE3, from fit.json; the Pi has none). The Building and station pages are gone (their URLs redirect to Deploy); the Install checks page stays. (4) Jobs names models as the pages do and shows its table first, with the limits folded under it. **Lead calls (UI review 2 builder):** (a) scores fill themselves: loading Models or Deploy queues one `evaluate` job (D90) for the newest trained model with no own, current eval, one at a time, never again after a failed, cancelled or done one; (b) a scratch start is a warning, not a block; (c) a model's name counts every model of its type in the folder, archived ones too, so names never change; (d) Deploy opens on the device of the project's newest build, else the N6; (e) the station's Look step and its "untested firmware" warning before Install are gone: Install itself fails with the reason, and the Install page still warns after; (f) a size before a build is the built size of the same architecture on that device, marked "est."; (g) ms per tile prefers the model's own install run on that device, else bench runs of its architecture. **QE on PR 290 (FAIL at e5b2e9f), fixed:** (h) the space bar starts with OpenMV's own files as a grey segment (`VENDOR_BYTES`, app/fit/table.py, approximate: ~12.0 MiB N6, ~8.8 MiB AE3), and "does not fit" and the room left count them; Install is disabled when the ticks do not fit. (i) **Install puts every ticked built model on the device together**: one station card lists them all (`station.card_form`), so the board's image holds them beside OpenMV's files, as they would ship; each model's checks and ms per tile are read from that run by its own name. Models trained on different training sets are refused together (the card has one set of test frames). An install replaces the one before (each builds its image afresh), so "Installed ✓" marks only the models of the device's newest install that passed; the per-row Install button is gone for one "Install N on <device>" button. (j) A "—" score says why in its tooltip (`score.notes`). (j2) The Deploy page keeps refreshing while something builds or installs; the ticks survive the reload (sessionStorage). **Nick's second round** (2026-12-08, his words in the planning thread: "you keep adding extra text where its not adding value … see my red lines" and "models and datasets get a generic incrementing numerical ID for basic tracking, then users can assign their own \"names\" … s-000 for segmenters, d-000 for detectors, p-000 for panoptic … ID, name, date,....then anything specific to the view"): (k) every model has an ID, d-NNN (object detection), s-NNN (instance segmentation), p-NNN kept for panoptic, given once in creation order and never reused (`app/studio/ids.py`, `<project>/studio/ids.json`); an optional name of up to 40 characters is typed in the Name cell; a training set shows as "Dataset NNN" (its version number) or its name. Models and Deploy tables start ID, Name, Date, then the page's columns, Dataset last but one. (l) Cut: the tabs' "N built", the Best tag, the date and start line under the name, the band's hint text, "est." (now "~1.1 MB"), and the Models header's counts. Not built is a grey label; Deploy's check boxes follow the style guide (14 px square, ink). Deploy sorts by Date (default, newest first), Speed or mAP50. **Lead call:** numbers start at 001, three digits ("d-000" read as the pattern); a dataset's number is its version, so the two never disagree. **Nick's third round** (2026-12-08, screenshot markup): (m) Models: Devices lists only the boards a model is built for, in green, no ✓; no Status column (a row's action cell shows Training n % with Pause / Cancel, or Stopped / Failed); a stopped or failed run has a ⋯ menu with **Restart** (a new model planned as Train new would, same training set and type, so a new ID) and **Delete**; no cost line under Train new. (n) Deploy: buttons read "Build N" and "Install N" (the tab names the device); during a build the row keeps "Compile n of n" with Pause / Cancel and no progress bar, and the header's job bar shows the build's time left (from `deploy.time_left`); the space facts are a small grey-ruled table; uniform cell padding, with room between a number column and Status. **Lead call:** Delete hides the model (archive; Advanced › Models lists archived models and can bring one back), it does not remove files: nothing on disk is lost from one click, and Restart hides the stopped run the same way. A table action (name, Restart, Delete) returns to the same view, sort and "Show stopped" kept (Nick: "taking an action in the table should not change it view appearance"). **Nick's fourth round** (2026-12-08, his screenshots as relayed): (o) Models: no score change (delta) next to mAP50; a Status column is back (Trained, Training n %, Paused n %, Queued, Scoring, Stopped, Failed), every item in its own column; the actions sit in one fixed column starting at its left edge, so Pause / Cancel and ⋯ never shift between rows; no Deploy button (the Deploy tab does that). (p) Train new: 1 Model type, 2 Training set ("Dataset NNN · N frames"), 3 Classes; the block under each tile (start, best so far, time) and the class legend are gone. **Lead call:** step 3 offers a set's object classes that give training at least one box, counting a box only on a train frame where its class is fully checked (the trainer's rule, D66), with that count; the defaults are ticked; none ticked is refused with a reason. **Nick's decision on starts** (2026-12-08, relayed by the coordinator): (q) step 2 lists Urchinbot next to the project's own sets; the start is automatic, the best valid weights of the type: the project's best scored model of the same type (trained, not archived, weights that fit), else the newest model pre-trained on outside data that fits (Urchinbot), else scratch; no question on the page, one grey line under Train ("starts from d-001, s-001"); another start only in Train (all settings). `starting.record` now accepts a model trained on this project's own frames as a start (its licences and sources are its parent's); another project's own-frames model is still refused. **Lead calls:** an Urchinbot run is pre-training: object detection only (the segmenter has no outlines there and starts from that detector instead), one class "urchin", the type's own epochs (120, as m4), from scratch, and the model lives in the project that holds the Urchinbot version (urchinbot_pretrain, lead 8), where every later run finds it; it needs outside_data_dir set in config.local.toml, and Train says so if it is not. **QE on 0dd0165 (PASS), folded in:** step 3 follows the picked set on load too (a browser's Back or reload can restore another set); Restart trains the stopped run's own classes; each class shows its outlines beside its boxes when instance segmentation is ticked (a segmenter learns from outlines); the grey line says "from scratch" when a type has no start. **Nick's fifth round** (2026-12-08, his "yes please" to station setup and two asks relayed by the coordinator): (r) **station setup on Deploy**, so config.local.toml is never edited by hand (`app/studio/setup.py`): under Install, "Station <name>" or "No station has the <device>", and Find station; Find looks at the units already listed plus one host typed beside the button (e.g. pi@<name>.local), never a sweep of the tailnet (QE on b466215: SPEC constraint 9's allow list, D128's LAN ssh), one read-only ssh command each (the Pi's model and /dev/serial/by-id, counted as boards: "Pyboard" an N6, "OpenMV_Camera" an AE3; the names hold serials and are never shown or kept); Use writes the host as [bench.units.<name>] with those cameras, first among the units so it is the station (D139), keeping config.local.toml.bak and reading the file back before it says so. Install shows only when a station has the device; the old "No deploy station…" message now points to Find station. (s) Models: every cell on one line, the columns sized to their contents (Devices no longer wraps). (t) A validation frame on the Train page opens full screen in the review pages' viewer (viewer.js): previous / next, zoom in and out, Esc closes. **Lead calls:** a field unit is never looked at (left out by name and by its resolved ssh host before any connection), and without a field_units list Find and Use refuse; `URCHIN_FAKE_STATIONS=1` (review copies and tests) answers Find with one made-up station and connects to nothing. **QE on 03b4520 (PASS), folded in:** a training run that ends done queues its project's due score at once (the job runner's after-done hooks, `score.after_train`), so the model is a start for the next run without opening a page; an Urchinbot run, made in the project that holds Urchinbot, is listed on this project's Models page in its own "Urchinbot pre-training" block (no name edit or ⋯ menu there: they belong to that project). **Nick's sixth round** (2026-12-08, relayed with his markup: "this is a record of all the models sub-divided by the type they are, and I want to be able to click on one row and see the reference images that were used to evalaute it's score"; "Merge the Export and Dataset pages into one page now"; the sidebar fixes from the overnight review that need no decision): (u) **Models (all scores)**: one block per type like Models; columns ID, Name, Date, Type, Size, Tile, Dataset, then Class, AP50, Precision, Recall, Within 20 % (one line per class), File, Status, ⋯; Evaluate, Fit to cameras and Archive in the ⋯ menu; the notes row under each model; no paths, banner text or licence text in cells (an outside-data model's attribution and its 8-bit files go on a grey line under its notes); a row opens the test frames of its headline eval (its own test set, else its source's) in the full-screen viewer, worst first, labels and finds drawn (`/models/<id>/frames.json`). The Compare page is untouched. (v) Train (all settings): the validation frames' paragraph is now a colour key only (white = labels, yellow = model finds). (w) **Export is step 1 of the Dataset page**, Freeze a version step 2, then the versions; the last export's checks, splits and classes fold under one line; /export redirects to /datasets#export. (x) The rail: Advanced links light up on their pages (Compare and Tile size count as Models (all scores)); no Export entry (Dataset 04, Train 05, Deploy 06); the Advanced pages' titles are their rail labels, "Dataset" is the page title; Jobs opened from a project keeps that project's rail (`/jobs?p=<project>`); the Projects page's "Last job" table moved into the header's job bar when idle ("idle · last: Training reefcheck_r1 cancelled 12:05 · 174 epochs done", linking to its log). **Nick's answers** (2026-12-08, 12:34 PM, to the coordinator's four questions: "SAM settings should move to advanced … the top section of the classes page should live on it's own for now"; "I do not want an overview page. Instead of Video, upate everything to \"Media Ingest\" … keep Classes and Media Ingest seperate for now"; and his list of what each page does): (y) the rail is 01 Classes, 02 Media Ingest, 03 Label, 04 Dataset, 05 Models, 06 Deploy, then Advanced (Train (all settings), Models (all scores), SAM settings) and Workspace; each page's title is its rail label. No Overview: /p/<project> opens Classes until classes.yaml exists, then Media Ingest. The SAM settings are their own Advanced page (`/sam-settings`), the same class form showing only its SAM part, so one Save still writes classes.yaml whole; Classes shows the class set and the classes. Media Ingest has Check all / Uncheck all over its videos (and in the Add videos picker). The Dataset page names each dataset by its ID and name ("Dataset 001 · first try"), as Models picks it. Delete keeps hiding a model (unanswered, the coordinator's pick). **Lead calls:** the older pipeline pages the overview linked (Clips, Extract, Ingest, Review frames) keep their addresses but have no link in the rail; the overview's stage table and next-step logic are removed with it. **Nick's seventh round** (2026-12-08, 1:44 PM, marked-up screenshots: "It should be basic and simple, list all the possible videos, show their thumbains and try to determine time and diver from the file name, show the file size, then either check to use them or unchecked means we do not use them"; "I want to be able to create a new training set with just one video, run owl with my new classes and get a new set if images for SAM"; "Only show me things that are found and allowed. Do not use the RF100 either, not an option. Give me a way to open finder"; "Frozen data sets by ID, Name … boxes, masks, or both … what classes it can use … how many frames : train, validate, test … then expand details … use the colors we picked in class page"): (z) Media Ingest is one table: Use, thumbnail, Site, Date, Time, Diver, Length, Size; the Stills, With boxes and Status columns are gone, and Add videos lists only the videos not in the project yet (no "added" rows). File names parse with a YY-M-D or YYYY-MM-DD date (shown YY-MM-DD so dates sort), a time of "xxx" (blank) and any last part after the diver (c1, f4, fx, leadline2); all 29 names on the copy now parse. (aa) **Run OWL in a project that has frames** is no longer refused (D125a): it adds the new stills' frames beside the project's frames through `extract.run(add_only=True)`, which writes only frames the project does not have and never moves, re-filters or re-statuses one it has (the reason for D125a was Extract's whole-plan behaviour: frames outside the plan moved to unplanned and the blur / duplicate filters re-applied, which add_only skips). The new frames then go to Label (SAM) like any kept frame, and the next Export and Freeze make a new dataset; frozen datasets never change. (bb) The Dataset page leads with its frozen datasets as one table (ID, Name, Date, Holds: boxes / boxes + masks, the classes training can use as chips in their Classes page colours, Train / Valid / Test frames), a fold under each row holding the per-class objects (frames) with colour swatches, what the detector sees and the groups; the frozen / hash line is gone. New dataset follows: 1 Export, 2 Freeze, Outside data listing only sources found and allowed (Images, Boxes; the licence record in the name's tooltip) and an "Open outside data folder" button that makes the folder (`outside_data_dir`, else `<data_dir>/outside_data`, which the settings then use) and opens it in Finder. RF100 is recorded as not an option (Nick). (cc) **Export takes the accepted frames of the videos checked on Media Ingest** (the coordinator, for Nick's "a new training set with just one video"; one rule, no other picker): an unchecked video's frames stay out, a still (no video) is always in, and an export with none is refused with the fix. The export's summary and the frozen manifest list the videos (`videos`); the Dataset table shows their count, the fold their names. The content hash is unchanged (the frames carry their source already). **Open for Nick:** splits stay whole site-and-dive-date groups (D43), so a dataset of one video is one group and lands in one split: it has no validation or test frames and training refuses it. (dd) **Fewer than 3 dives: each video split by time** (Nick's decision card, 2026-12-08 2:20 PM, answering the open item in (cc)): when an export has fewer than 3 site-and-dive-date groups, each video's frames, in time order, go first 70 % to train, next 20 % to valid, last 10 % to test (a video of 3 frames or more gives valid and test at least one each; 2 frames give train and valid; a still goes to train). This replaces D43's fall-back to whole videos. A group is "<video> [<split>]" and `grouped_by` is "time in each video". In later versions a frame keeps its split and its group is named by that split, so the straddle rule never drags a slice into test. The note "scores may read a little high" (frames either side of a cut look alike) shows on the Dataset row, in its fold, and by a model's scores on Models (all scores). Evaluation treats these groups as not dives, as it did for video groups (no dive bootstrap). (ee) **Accept ticks every object class; Train new ticks every class with labels** (Nick, 2026-12-08 4:52 PM: "I am carefully reviewing for every class in the frame, so lets auto accept to all as checked"; amends D64a and the D143 default). Accept on Review labels marks every object class of the list fully checked, with or without urchin types, except a class the reviewer unticked on that frame; undo takes the ticks back. Train new step 3 ticks every class the set has labels for. The end-to-end walk found the need for this: under D64a, Reef Check simplified's lone "urchin" was never checked, so it never trained. (gg) **Review keys** (Nick, 4:52 PM). OWL Review boxes: after X, Tab now goes to the box that took the deleted one's place. Review masks has had this since #217, but the boxes page kept its own next() when the two pages became one module (#266), so the fix never reached it. `reviewNext` now lives in reviewpanel.js for both pages. Space: the masks are redrawn on the same frame at the same zoom; the new picture is swapped in only once it has loaded. A window resize, full screen or a fold of the panel keeps the zoom (only a new frame is fitted again), and a ticked box or radio gives the keys back. The jump could not be reproduced in the app's browser, so these remove every refit path that Space could reach. (hh) **Create dataset** (Nick, 5:19 PM: "if I want to export I want to freeze for this tool"): Export and Freeze are one button on the Dataset page. One export job (`freeze` in its params) builds and checks the export and, only when every check passes, freezes the next dataset in the same job; its done line names the ID ("Dataset 004 created: …") or says nothing changed. A failed check creates no dataset. The old /export/start and /datasets/freeze addresses still work, unlinked. (ii) **Review at the top right** (Nick, 5:21 PM): Media Ingest and Label show Review at the right end of their Run row, with the same sub-text; solid when there is something to review, light when a run comes first. (jj) **Compare models** (Nick, 6:02 PM: "in the advanced toggle on Model page to check box multiple models for training on the same data set ... default is only the two modesl we've verified"): Train new has an Advanced fold, closed by default. Closed, nothing changes. Open, it lists the model types the trainer has (studio/train.COMPARE): YOLOX-Nano ReLU6 (m2) and YOLOX-Nano + masks (m3), ticked and marked verified on the N6 and AE3 (docs/MILESTONE_1.md); YOLOX-Nano SiLU, YOLOX-Tiny and YOLOX-Tiny + masks, marked not verified. The ticked ones train one after the other on the same set and classes, each from its best fitting start. YOLOX-S/M, yoloxproto-S, RTMDet-Ins, NanoDet-Plus and PP-PicoDet are not listed: the app has no trainer for them yet. (kk) **Dataset page in the Models look** (Nick, 6:05 PM: "add some jazz to the following page so it looks more like the model page", marked up: the per-class toggle should not read as a row): Datasets and New dataset are type blocks with an icon and a heavy rule; the table gets a Status column of pills (Newest, Frozen, Time split); "Per class, frames and objects" is an indented tinted pill, and its open panel has a tinted left rule. (ff) **Label works on the frames in use** (Nick, 4:00 PM: "i have approved 20 frames from owl, but sam shows 2k?"; `label.in_use`): a still is always in, and a frame of a video unticked on Media Ingest is out. A ticked video that OWL has screened gives only the frames made from its OWL stills (a still dropped on Review has already rejected its frame); its older Extract or clip frames wait aside, never deleted. A ticked video OWL never screened gives all its frames. Label, Review labels, the Projects count, Export and its count all use this one rule. On reefcheck_r1 Label now shows 20 frames, not 2,162. (ll) **Review one dataset's test frames** (Nick, 6:43 PM: "We should be careful with the test images, I should review them once more to be careful to fully label them for urchin accurarlt."): Review labels takes `?dataset=N&split=test` and lists only that split's frames that have SAM results, whether or not their video is ticked on Media Ingest; frames it cannot show are named. The Dataset page links to it per version. Fixes go into the next dataset, where those frames keep their split (app/datasets/splits.py rule 1). | Nick's message, 2026-12-08; rehearsal on a copy of reefcheck_r1 (port 8771, data folder urchin_ui_review2): auto-scoring gave Detection 5 (from scratch) mAP50 0.17 ±0.10, −0.66 against Detection 1; a build of Detection 5 for the AE3 ran from its row (Quantize 1 of 2, ~2 min, then Built, 0.9 MB, space bar 2.9 of 24 MB, read before (h) added OpenMV's own files to the bar). tests/test_ui_review_2.py, test_studio_deploy.py, test_studio_station.py, test_studio_train.py. |
| D146 | 2026-12-08 | **Nick, 2026-12-08 6:28 PM PST** ("deploy should leave it, if we need a test that is seperate", answer to "should Deploy leave the model on the board?"): Deploy has two buttons. **Install** runs the station card with `keep_on_board`: when the run ends well (load read back, windows timed) the models stay on the device (N6: ROMFS0 = the unit's base + ours; AE3: our nb_* files on /flash), the board is hard-reset so its main.py runs, and run.json records `kept_on_board`; any stop rule still puts the board back as before (D82c). **Test** is the old card: checks, then the board is put back. Both set `clear_ours_first`: on the AE3 our nb_* files a kept install left are listed and removed (a logged rig change) before the load; the N6 needs none, as a load writes the whole model area from the base. "Installed ✓" now means on the device: the device's newest station line is an Install that passed; a Test shows "Tested ✓" and counts for no device. Older install lines (before D146) were tests. Card v2 of 2026-12-08 (compare models) ran on the code before this change. | Nick's words in the project thread, relayed with his message attached; QE before any rig use. |
| D147 | 2026-12-09 | **Nick, 2026-12-09** ("allow me to create multiple bounding boxes of interest before submitting the process and compute button … highlight a bunch of boxes, walk away, and then wait for the results"; his decision card: one frame at a time). On Review masks + labels, **+ Object (A) stays on**: each dragged box or click joins the frame's queue, drawn dashed and numbered in the class picked at the time; a click on a queued one selects it and X / Delete drops it (else the last one), Esc drops them all and leaves add mode. While any are queued, the footer's main button is **Run SAM · N** (Enter) in place of Accept, and the viewer will not change frame or close ("Run SAM or Esc first"). Run sends them as **one `sam_add` job** (`items`, at most 50; `label.add_params`): SAM 3 loads once, each prompt runs on its own crop as before (D46) and each mask is saved as soon as it is found, so a prompt that finds nothing does not stop the rest; the done line says "added masks 5, 6 · 1 found nothing". A resumed job skips the prompts already saved (each keeps its request id, D33). A job queued before this change (one point or box) still runs as one item. **Lead call:** no cost line under Run SAM (style guide rule 5) yet: the app has no timing for clicks/boxes; the job bar and the panel show "object n of N" and time left while it runs. | Nick's message and decision card, 2026-12-09; tests/test_add_object.py, tests/test_review_page.py; walked in Chromium on a fake-SAM project (4 queued, arrow held, X dropped one, Enter ran 3: 2 added, 1 found nothing). |
| D148 | 2026-12-09 | **Nick, 2026-12-09** ("add two more column to the Model summary page for Architecture and Size, so I can see things like \"YOLOX\" for architecture then next to it \"Tiny\" … Changes should apply to the Deploy summary tables as well"): Models and Deploy show **Architecture** and **Size** right after Name, in both type blocks. Architecture is the recipe's family in its common name (`studio/models.ARCH_NAMES`: yolox and yoloxproto both "YOLOX", the block names the type); Size is the recipe's size, capitalised ("Nano", "Tiny"); the full model type (e.g. yolox-nano-relu6-conv) is the Architecture cell's tooltip. **Lead call:** Deploy's file-size column, also headed "Size", is now **File** (tooltip "The model file on the device"), so the two sizes are not confused. | Nick's message and screenshots, 2026-12-09; tests/test_studio_models.py. |
| D149 | 2026-12-09 | **Nick, 2026-12-09** ("what the deploy should walk you through: 1. What hardware … 2. What type of model … 3. Which models … and how much space is that taking 4. Pre-checks to make sure things are plugged in, enough memory, correct firmware version (warn if not the expected one) then run the install and show the progress along with results of the final test"; on the mockup https://claude.ai/artifact/MTS4UQcwC4ucXL3faZja37: deploy both types at once, delete models on the board or add to them while the space bar shows it, stay on one page, 5 rows a type then scroll with a visible cue; "Then build it"). **Deploy is one walkthrough page** in four ruled steps; a finished step folds to its answer with Change, and the URL carries the state (`device`, `types`, `step`, `pick`). (1) Hardware: tiles for the three boards (runs on, link, models on it now). (2) Model types: one or both, ticked tiles. (3) **Models on the board**: ticked = what the board holds after Install. A model already on the board (the device's newest Install that passed, D146) starts ticked and reads On board; untick it and it reads Remove (crossed out); tick another and it reads Add. One space bar over both tables: OpenMV's files grey, kept teal, added fuchsia, removed hatched; Next is off when it does not fit. Each type's table shows 5 rows and scrolls inside, with its header fixed, an always-visible track and thumb, a fade on the last row and "↓ N more" until the end. A model larger than the room left beside OpenMV's files is greyed "Too big" and cannot be ticked. (4) **Install**: if a ticked model is not built yet, Build N comes first with its progress (then Install). Otherwise the pre-checks: Station (or Find station, as before: listed units and one typed host, never a sweep), Board (the station's read-only `look`), Firmware (the board's against `firmware_compat.toml` for each ticked model's type; not marked compatible is a warning naming the newest compatible version, e.g. v5.0.1, and the button reads "Install anyway"), Space. Install and Test (D146) send the ticked set; the station already builds one image from OpenMV's files plus exactly the ticked models and clears ours first, so removing is just leaving a model out. The step then shows that install's checks per model (copy, file matches, same results on 10 test frames, ms per tile) and, when every one passed and it was an Install, a green "Installed and working". **Lead calls:** an action (Build, Install, Test, Use station) returns to the same step (`back`, only this project's Deploy page); without `types`, a link to step 3 or a running job shows both types; Deploy no longer opens on the newest build's device (step 1 asks); removing every model from a board is not offered (Install needs one model). The Pi Zero still says its station install comes in a later step. **Nick, 2026-12-10** ("Models stay on the board, the whole point of this tool to do get the model on the hardware"): the final check never puts the board back. **Self-review, folded in:** step 3 keeps UI review 2's Date / Speed / mAP50 sort (the ticks are kept); a Change link opens its step even while a job runs; a too-big model is never ticked from a link either; Build with nothing to queue (a failed build keeps its fit.json) says so; the pre-check's board look catches a station that fails to open; the expected firmware is the highest compatible version. **QE on 293 (FAIL at a3bb1c9), fixed:** ticked models of a type not shown in step 3 stay in the pick and in the bar's Keep, listed as "Also kept", so showing one type never removes the other type's models from the board; models on the board sort first in their table; Install's cost line uses the card's 15 min a model; table headers no longer clip. | Nick's messages and the mockup rounds, 2026-12-09; tests/test_studio_deploy.py, test_studio_station.py, test_station_setup.py, test_ui_review_2.py, test_studio_models.py; walked in Chromium on a synthetic project with the fake station unit (ticked 3, Install, 10 of 10 frames, green check; then Change: untick one, tick another). |

## Bench / test results

**S7, 2026-11-28/29 — the n = 2 sweep: each size timed twice on the bench rig, run 1 beside run 2.** YOLOX Nano
(untrained, 5 classes) at 192/256/320/416 px. In each pair both cards time the same model file (the same sha256 in
both `card.json`s), with the same method: Pi LiteRT at 4 threads, the AE3 in one exec, 3 windows × 300 inferences
after 2 warm-ups. Each figure is the run's median of its window means, with the lowest and highest window mean in
brackets, computed by `run.summary` from that run's `timing.jsonl` (the same rule as What runs where, D83). Run folders
are under `~/NereusData/urchin_detector_pipeline/<data folder>/bench/` and outside git. "SSD" is the earlier data
folder on the external drive (`/Volumes/<drive>/NereusData/urchin_detector_pipeline/`). Difference = (run 2 − run 1)
/ run 1.

| Board, method | Input | Run 1 ms | Run 1 folder | Run 2 ms | Run 2 folder | Difference |
|---|---|---|---|---|---|---|
| Pi, LiteRT, 4 threads | 192 | 12.81 (12.80–12.82) | bench_app 20261128-125306-card6 | 12.84 (12.81–12.85) | bench_app_2 20261128-220823-card19 | +0.18 % |
| Pi, LiteRT, 4 threads | 256 | 21.53 (21.43–21.60) | SSD 20261127-190531-card3 | 21.51 (21.40–22.75) | bench_app_2 20261128-222012-card20 | −0.08 % |
| Pi, LiteRT, 4 threads | 320 | 32.89 (32.81–32.98) | bench_app 20261128-122015-card3 | 33.09 (33.09–33.17) | bench_app_2 20261128-222238-card21 | +0.62 % |
| Pi, LiteRT, 4 threads | 416 | 56.39 (56.30–56.51) | bench_app 20261128-125612-card7 | 56.40 (56.37–56.47) | bench_app_2 20261128-222446-card22 | +0.03 % |
| AE3 /flash, one exec | 192 | 15.00 (15.00–15.00) | bench_app_2 20261128-134245-card3 | 15.00 (15.00–15.00) | bench_app_2 20261128-223037-card23 | +0.02 % |
| AE3 /flash, one exec | 256 | 25.58 (25.58–25.58) | bench_app_2 20261128-161726-card15 | 25.58 (25.58–25.59) | bench_app_2 20261128-223344-card24 | +0.00 % |
| AE3 /flash, one exec | 320 | 40.61 (40.61–40.62) | bench_app_2 20261128-133044-card1 | 40.62 (40.61–40.62) | bench_app_2 20261128-223735-card25 | +0.01 % |
| AE3 /flash, one exec | 416 | 70.55 (70.55–70.55) | bench_app_2 20261128-135603-card5 | 70.54 (70.54–70.55) | bench_app_2 20261129-044351-card32 | −0.00 % |
| AE3 ROMFS0 (/rom, OSPI), one exec | 192 | 17.29 (17.29–17.29) | bench_app_2 20261128-163139-card16 | 17.29 (17.29–17.29) | bench_app_2 20261128-225314-card27 | −0.00 % |
| AE3 ROMFS0 (/rom, OSPI), one exec | 256 | 26.84 (26.84–26.85) | bench_app_2 20261128-160806-card14 | 26.84 (26.84–26.85) | bench_app_2 20261128-230128-card28 | +0.00 % |
| AE3 ROMFS0 (/rom, OSPI), one exec | 320 | 40.59 (40.58–40.59) | bench_app_2 20261128-164046-card17 | 40.58 (40.58–40.60) | bench_app_2 20261128-230955-card29 | −0.02 % |
| AE3 ROMFS0 (/rom, OSPI), one exec | 416 | 65.80 (65.80–65.80) | bench_app_2 20261128-165005-card18 | 65.80 (65.79–65.80) | bench_app_2 20261129-043403-card31 | −0.00 % |

Readings:
- Every size repeats within 0.62 % (Pi 320 px). The AE3 repeats within 0.02 % on both routes.
- The Pi's spread is wider: run 2 at 256 px has one window at 22.75 ms against about 21.4-21.5 ms for the others.
- Run 2 is the lead's cards 25a-d, 26a-c with 26d (run again as card 32), and 27a-d (27d is card 31). Folder names
  carry each app's own card number. Which run 1 counts:
  - AE3 /flash 256 px: run 1 is card 15, a run that ended "done". The earlier card 4 (25.59 ms, the same file) stopped
    on `restore_failed`, so it is not counted (bite 8a's rule).
  - AE3 /flash 416 px: run 2 is card 32. The first try, card 26, stopped after 1 window (a raw-REPL stall).
  - AE3 ROMFS0 320 px: run 2 is card 29. It timed 3 windows, then stopped `restore_failed` when the Tailscale
    update cut ssh. Its timing counts (D109).

**S7 bite 9, 2026-11-29 — YOLOX Nano + P2 (D97) beside plain Nano, through the real `convert` job.** Untrained, 5
classes, seeded weights and D55's noise calibration; 24 jobs (8 candidates × Pi, N6, AE3) on a scratch app with its
own data folder (`~/NereusData/urchin_detector_pipeline/scratch_b8_p2/`, outside git), all "done". Compiler results:
nothing ran on a board; AE3 times are Vela's estimates; the Pi column is LiteRT 2.2.0 on the laptop, one thread, a
laptop figure that says nothing about the Pi. Known-good: plain Nano's four 8-bit files are byte-identical (sha256) to
the ones the rig timed (`bench_app_2/fit/`). P2 as built (D97a): plain Nano plus one top-down
step to stride 4 (32 channels) and a 4th head; its stride-8/16/32 maps equal plain Nano's given the same weights
(`tests/test_modeldefs.py`).

| Input | Model | Output cells | N6 (4.0.0): steps hardware + hybrid + software; memory | AE3 (Vela 5.0.0): NPU + CPU operators; memory; estimate (/flash, /rom) | Pi: operators; laptop ms; laptop peak |
|---|---|---|---|---|---|
| 192 | plain | 756 | 117 + 2 + 0 of 119; 252 KiB | 378 + 0; 288 KiB; 16.24, 17.37 ms | 370; 1.51 ms; 38.3 MiB |
| 192 | P2 | 3,060 | 131 + 3 + 0 of 134; 771 KiB | 439 + 0; 497 KiB; 29.28, 30.41 ms | 429; 2.11 ms; 39.3 MiB |
| 256 | plain | 1,344 | 117 + 2 + 0 of 119; 608 KiB | 378 + 0; 512 KiB; 28.11, 28.94 ms | 370; 2.11 ms; 39.4 MiB |
| 256 | P2 | 5,440 | 131 + 3 + 0 of 134; 1,882 KiB | 439 + 0; 879 KiB; 51.24, 52.08 ms | 429; 3.82 ms; 41.5 MiB |
| 320 | plain | 2,100 | 117 + 2 + 0 of 119; 741 KiB | 378 + 0; 800 KiB; 43.24, 43.98 ms | 370; 3.21 ms; 40.2 MiB |
| 320 | P2 | 8,500 | 131 + 3 + 0 of 134; 2,509 KiB | 439 + 0; 1,371 KiB; 79.35, 80.11 ms | 429; 5.75 ms; 43.7 MiB |
| 416 | plain | 3,549 | 117 + 2 + 0 of 119; 1,847 KiB | 378 + 0; 1,352 KiB; 73.29, 73.50 ms | 370; 5.30 ms; 43.5 MiB |
| 416 | P2 | 14,365 | 132 + 3 + 0 of 135; 4,424 KiB | 439 + 0; 2,314 KiB; 134.30, 134.55 ms | 429; 9.75 ms; 50.7 MiB |

Files: P2 adds 40-90 KB at every size (N6 1.18-1.21 → 1.25-1.28 MB; AE3 /flash 1.00 → 1.05 MB; Pi 1.16 → 1.22
MB), far under the 24 MiB model areas. Read from the table:
- **Output cells: 4.05× plain Nano at every size** (the stride-4 map holds (px/4)², 64/21 times the other three
  together), as D97 expected ("about 4x").
- **Placement: P2 places as fully as plain Nano.** N6: no software step; one more hybrid step (3 against 2, each
  the nearest-upsampling `DepthToSpace`, which ST runs partly on the CPU: the new branch adds one upsample). AE3: 0
  CPU operators at every size. Pi: every operator built in.
- **Memory grows with the stride-4 map:** N6 compiler memory 2.4-3.4× plain (4.3 MiB at 416 px); Vela's 1.7× (2.3
  MiB at 416 px, against the 3.9 MiB the AE3 had free in the earlier work after a 1 MB model: a reference, not
  re-measured, and the heap check of D82 decides on the board).
- **Vela's estimate: about 1.8× plain** (29 against 16 ms at 192 px, 51 against 28 ms at 256 px). On the laptop's
  LiteRT P2 is 1.4-1.8× plain. Measured board times are the rig's cards (bite 9); n = 1 compile each, untrained.

**S8, 2026-11-28 to 2026-11-29 — the first full pre-training run on Urchinbot (120 epochs; model `m1-yolox-nano-conv-256-c1`).**
YOLOX-Nano, plain first layer, 256 px tiles, one class "urchin", from scratch, seed 0, "standard + blur + haze",
batch 32, on the Apple GPU (the D65 check passed: worst gradient difference 0.19 %). Data: a copy of `s8_squares`
v2 in a scratch data folder (app on :8010, not Nick's app), whose outside data is Urchinbot (CC-BY-4.0): train
7,913 photos / 35,548 boxes, validation 976 / 4,350 (the test split's 983 photos unused). Jobs page limits: 5
threads, low priority, memory guard 2 GB. Run record: `recipe.json` and `train.jsonl` in the model's folder.

| Epoch | Loss | Val recall | Val precision |
|---|---|---|---|
| 1 | 13.32 | | |
| 5 | 6.71 | 0.371 | 0.239 |
| 15 | 5.85 | 0.511 | 0.273 |
| 30 | 5.38 | 0.557 | 0.320 |
| 50 | 5.05 | 0.615 | 0.373 |
| 65 | 4.88 | 0.643 | 0.386 |
| 70 | 4.80 | 0.645 | 0.387 |
| 90 | 4.64 | 0.660 | 0.394 |
| 100 | 4.57 | 0.666 | 0.394 |
| 120 | 4.52 | 0.677 | 0.392 |

Validation is on 35,701 tiles holding 4,350 boxes, every 5 epochs, at the trainer's own threshold. Recall and
precision still rise and the loss still falls, slowly (5.05 → 4.88 over the last 15 epochs).
Time: 65 epochs in 11.8 h of epoch time; epochs 1-2 took 470-491 s, epochs 3-65 took 495-744 s (median 660 s; epochs 5-9, just after a pause and resume, took 495-599 s).
With 7,913 photos at 32 a step (248 steps) that is about 2.7 s per step, close to the 3 s per step measured before
the shrunk copies existed (TRACKER bite 4b), although the copies were made (9,644 files, 5.2 GB by `du` in the
scratch cache). So reading the copies is not what sets the pace now; what does is not measured. The remaining 55
epochs would take about 10 h at this pace. The run was paused at 9:41 AM on 2026-11-28 to give the GPU to the
ReefCheck SAM job on Nick's app (job 111) and resumed at 4:31 AM on 2026-11-29, after that job had ended (epochs 1-65
skipped as done). Epochs 66-120: 55 epochs in 10.4 h of epoch time (375-882 s, median 682 s; epoch 66, just after the
resume, was the fastest), so the pace did not change. The job ended at 2:55 PM on 2026-11-29: 120 epochs in 22.2 h of
epoch time (the job's own count: 80,353 s with both halves), `best.pt` and `last.pt` in `checkpoints/`. Over the
second half recall rose 0.643 → 0.677 and precision stayed at about 0.39 (0.386 → 0.392, peak 0.396 at epoch 95);
the loss fell 4.88 → 4.52, flattening (4.57 → 4.52 over the last 20 epochs). One run, n = 1: no claim about the
recipe beyond "it learns", and nothing about how it does on Nick's frames.

**S8, 2026-11-29 — what sets pre-training's pace (TRACKER S8).** A scratch copy of builder 4's run (`s8_squares` v2,
7,913 Urchinbot photos, YOLOX-Nano 256, batch 32, "standard + blur + haze", 5 threads, the Apple GPU), its shrunk
copies cloned, epoch orders 7 and 70 (a warm cache); probe scripts in `~/NereusData/urchin_detector_pipeline/
scratch_s8_pace/` (not in git). Each stage timed after a GPU sync; medians over 10-20 steps after one warm-up step.

| Stage of one step | SimOTA on the GPU (as run) | SimOTA on the CPU (the fix) |
|---|---|---|
| batch: decode copies + augment (5 threads) | 0.37-0.45 s | 0.38-0.46 s |
| forward + loss (network alone: 0.018 s) | 1.05-1.20 s | 0.16-0.18 s |
| backward | 0.10-0.12 s | 0.07 s |
| optimizer + EMA | 0.02 s | 0.02 s |
| **step** | **1.56-1.77 s** | **0.61-0.71 s** |
| the trainer's own `run_epoch`, 40 steps, `nice 10` | 1.59 s | 0.70 s |

One variable at a time: the CPU instead of the GPU for the whole step: 3.65 s (backward 2.2 s), so the GPU stays;
`nice -n 10` against none: no difference (0.61 against 0.71 s, within the spread). A cProfile of the GPU forward
put the time in YOLOX's `get_assignments` / `simota_matching` and `torch.topk`, once per image with boxes (19-24 of 32):
small GPU operations, each waiting on the GPU. **The fix** (`app/train/yolox_mps.py`): for a batch on the Apple GPU the
assignment (no gradient; YOLOX runs it under `no_grad`) runs on the CPU and only its results go back. On three batches
with the trained `best.pt`: the same matches, the same loss to 6 decimals and gradients equal bit for bit. YOLOX's own
"cpu" mode could not be used (it moves results back with `.cuda()`). The data is not what sets the pace: 0.4 s a batch,
now most of what is left of a step.
**Not explained:** builder 4's epochs without validation took a median of 655 s (2.65 s a step); the fastest took
375 s (1.52 s a step, as measured here). What added about a second a step in most epochs was not measured (the laptop
runs other sessions' suites and jobs; that is not shown to be the cause). At 0.7 s a step an epoch's training is about
3 min; the next long run will show the real figure. n = 1 copy of one run: a measure of the step, not a promise.

**S9 bite 1, 2026-11-27 — the evaluate job on a trained model. SYNTHETIC data only** (S8 builder 2's m4, YOLOX-Nano
256, 400 epochs on `s8_squares` v1, a copy). Through `JobControl` as the app runs it, on the Apple GPU: 6 test frames,
eval factor 0.7586 worked out from version 1's training split (the same as the trainer's), overlap 61, not capped;
31 boxes saved down to score 0.01; at the 0.3 threshold, matched at IoU 0.5 by class: recall 26 / 27, precision
26 / 26. One model, one small test split (n = 1): a check that the job scores, not a measure of a detector.

**S8, 2026-11-27 — shrunk copies of outside images.** `samples.make` (256 px canvas, training scale) on the first
64 Urchinbot training rows of `s8_squares` v2 (12-megapixel JPEGs, 4000 × 3000 and up), CPU, one thread, Python
in the app's environment; probe scripts in the builder's session scratchpad (not in git). Originals read from
`~/nereus_ml/datasets/urchinbot`; copies written to a scratch folder.

| Pass | s per image | Notes |
|---|---|---|
| no cache (as before) | 0.093 | JPEG draft decode, then resize |
| cache cold (epoch 0) | 0.131 | decodes and writes 63 copies: 61.2 MB against 371.5 MB of originals |
| cache warm (epoch 0 again) | 0.023 | every image from its copy |
| epochs 1, 2, 3 (new random scales) | 0.030, 0.027, 0.024 | 3, 2, 0 more copies needed |

One run of 64 images (n = 1): a speed check of the cache, not a training-time measurement.

**S8 Fixes 2, 2026-11-27 — validation at D90's eval scale, in tiles. SYNTHETIC data only** (S8 builder 2's
`s8_squares`: painted squares, 2 classes; copies in a scratch data folder). One model scored by the trainer's
validation (`_validate`) with its `best.pt`; CPU; probe script in the builder's session scratchpad, not in git.

| Model | Validation | Factor / overlap | Objects | Tiles | Recall | Precision |
|---|---|---|---|---|---|---|
| m4 (YOLOX-Nano 256, 400 epochs) | old: whole frame shrunk to the canvas (its last `train.jsonl` line) | — | 34 | — | 0.9412 | 0.9697 |
| m4 | D90 tiles, no inner-edge drop | 0.7586 / 56 | 56 | 72 | 0.9821 | 0.8333 |
| m4 | D90 tiles, inner-edge drop, overlap + 5 px | 0.7586 / 61 | 56 | 72 | 0.9821 | 0.9483 |
| new run, 15 epochs from the Train page (Apple GPU) | D90 tiles (before the margin) | 0.7586 / 56 | 56 | 72 | 0 | 0 |

The old validation counted 34 of the 56 objects: shrinking whole frames to 256 px left boxes under 8 px, which are
dropped. One model and one data set (n = 1): a check that the scoring works, not a measure of any detector.

**S4 bite 4, 2026-11-25 — free memory while SAM runs (memory guard, D36).** M1 Max, 32 GB, SAM 3 on the Apple GPU,
default classes, limits 5 threads + low priority, guard off during the measurement. Sampled every 2 s by the
guard's own function (`limits.free_gb`) next to `vm_stat` and `memory_pressure`. CSVs:
`<data_dir>/mem/tiled_4k.csv`, `whole_53k.csv` (scratch data folder, not git).

| Run (3 frames) | s / frame | Peak Apple GPU | Guard figure (psutil available) before / typical / min | `vm_stat` free min | `memory_pressure` free min |
|---|---|---|---|---|---|
| 4K tiled (1008 px tiles) | 63–66 | 16.2 GB | 20.5 / 5.5–8 / **3.5 GB** (1 of 112 samples < 4 GB) | 0.0 GB | 23 % |
| 5.3K whole frame | 9–45 | 31.3 GB | 22.1 / 5–7 / **2.8 GB** (1 of 59 < 3 GB) | 0.0 GB | 16 % |

Proposed default threshold: **2 GB** (no pause in either run; a 4 GB guard would have paused the ordinary tiled
run). n = one run of 3 frames per mode: re-check on a long run.

**S1, 2026-11-24 — SAM 3.1 (`sam3.1_multiplex.pt`) on the M1 Max, Apple GPU + CPU fallback,
torch 2.10.0, 3 frames (4K HEVC) from one ReefCheck video from test site B, cut-off 0.5.**
Source: `<data_dir>/sam_test/sam3.1_tile504_cutoff0.5/result_mps-fallback.json`.

| Mode | s / frame | Peak memory | Objects kept (frame 2, ~hundreds of urchins visible) |
|---|---|---|---|
| whole frame (→1008 px) | 3.9 | 7.4 GB process, 14.4 GB Apple GPU | fish 12; no urchins |
| 504 px tiles (60 per frame) | 233 | same | urchin prompts 46–125 each, in a few tiles only; "sea anemone" 91, mostly on urchins |

Model load 8.7 s. Only `aten::_assert_async` fell back to the CPU. The SAM 3.1 checkpoint
supplies none of the 309 weights of the click/box model, so the click test is not valid with
3.1. Visual check of the frame-2 overlay: most urchins missed; the one real anemone not labelled.

**S1, 2026-11-24 — SAM 3 (`sam3.pt`), same frames and set-up.** Sources: run folders
`sam3_tile504_cutoff0.5/` and `sam3_tile1008_cutoff0.5_own-prompts/` under `<data_dir>/sam_test/`.

| Run | s / frame (tiles) | Urchins kept, frames 1 / 2 / 3 (tiles, duplicates at tile edges not removed) |
|---|---|---|
| SAM 3, 504 px tiles, S1 prompt list | 233 | "sea urchin" 6 / 139 / 20 — same patchy result as SAM 3.1 |
| SAM 3, 1008 px tiles, prompt "urchin" | 53 | 5 / 283 / 156; whole frame (3.7 s) 0 / 21 / 19 |

Prompt wording matters more than model or tile size: on one 1000 px patch of frame 2,
"urchin" kept 39 (score ≥ 0.5), "sea urchin" 0, "purple sea urchin" 0, "black sea urchin" 0.
Visual check, frame 2 with "urchin": most urchins on the near rock marked; distant ones and
most of murky frame 1 missed; the green anemone labelled "sea anemone". SAM 3's click model
loads fully (0 of 309 weights missing): in the demo run the click on frame 1's best urchin
gave an outline with score 0.887 (box 0.901), 0.7 s (`<data_dir>/sam_test/sam3_tile1008_cutoff0.5/
result_mps-fallback.json`, run before per-video folders). n = 3 frames from one video; not yet a basis for defaults.

**S3 bite 3, 2026-11-25 — prompt preview bench.** SAM 3, confidence 0.4, Apple GPU, 1008 px tiles with
20 % overlap above 2000 px. Bench script and data: the builder's scratch folder on the SSD (not in git).

*D10 re-check, prompt "urchin", 9 frames from 5 videos (3 sites).* Frames up to 2000 px are never tiled, so
"tiles" and "whole" are the same run there.

| Frames | Size | Urchins kept, tiles vs whole | s / frame, tiles vs whole |
|---|---|---|---|
| Test site B, 2025, 2 frames, dense urchin barren | 3840×2160 | 160 vs 43; 210 vs 47 | 28–29 vs 3.6–6.8 |
| Test site A, 2024, 4 frames from 2 videos, close urchins | 5312×2988 | 23 vs 21; 52 vs 44; 17 vs 19; 42 vs 42 | 49–51 vs 6.7–17 |
| Test site A, 2021, 3 frames from 3 videos | 1280×960 | 7; 28; 41 (not tiled) | 1.8–4.0 |

Model load 13–15 s. Peak Apple GPU memory: 16.3 GB tiled, **26.7 GB whole-frame** (on the 5312 px frames;
S4's memory guard should know). Visual check, densest test site B frame with tiles: every mask sits on an urchin;
no masks on water, tape or bare rock; urchins on the far, hazy rock are missed. **D10 holds:** tiles keep 3–4×
more urchins where they are small and many, and the same number where they are close; the cost is 4–8× the time.

*D24 minimum mask area.* All 580 tiled urchin masks: smallest 948 px, median per frame 2.0k–30k px. The 113
masks under 2500 px, cropped one by one: all but at most 2 unclear ones are real distant urchins. No small
false masks appeared, so the minimum is only a floor for specks: **500 px** (below the smallest real mask).
A larger minimum would drop real far urchins.

*Kelp, D11: 6 restoration-site frames from 2 videos (test site C 2025, test site D 2022), masks per frame.*

| Prompt (kind) | Masks per frame | Seen on the overlays |
|---|---|---|
| "kelp stipe" (object) | 0 / 0 / 0 / 0 / 0 / 0 | nothing |
| "kelp stalk" (object) | 0 / 0 / 0 / 1 / 0 / 0 | one plant's line |
| "young kelp" (object) | 0 / 0 / 0 / 3 / 6 / 0 | blades of the plants, in pieces; no false masks |
| "kelp" (object) | 0 / 2 / 0 / 3 / 14 / 0 | same plants, more pieces and overlaps |
| "kelp" (area) | 0 / 1 / 0 / 1 / 1 / 0 | the kelp plants, tight; misses one dense dark kelp patch |
| "kelp forest" (area) | 0 / 1 / 1 / 1 / 0 / 0 | one mask covers a large block of open water |
| "seaweed" (area) | 0 / 0 / 0 / 1 / 1 / 0 | same plants as "kelp" |
| "algae" (area) | 0 everywhere | nothing |

Two of the 6 frames have no kelp (a dive slate, a sea lion); zero is right there. Defaults: kelp shoot
"young kelp", kelp (area) "kelp". No prompt gives one mask per plant, so shoot counts will need review (S5).
n = 6 frames; re-check on more restoration footage when Nick has it.


**Card 43b fix** (Lead call, lead 6; QE 13's run check of card 43; builder 11): an AE3 several-models card whose "together" load failed went on one after the other, whose stage 2 loaded each model and made its input first; in 43b the first model then did not load in stage 3 ("Failed to allocate tensors"). Stage 2 now loads nothing: stage 3 loads a model, makes its input, runs it and frees both, one model at a time. The sequence was and is its own `mpremote exec` (no `resume`), so it starts after a soft reset. Its first load failing is "even one alone does not load"; a later one "did not load after them", and that model is then asked alone in a fresh exec (QE 14, PR 208 nit, D108): failing there too, the stop reads "even one alone does not load" (one kind only), else it stays a stall, left out of the headline. The agent copy's rig-log entry carries the sha256 of the agent and its pin files (QE 13's nit). The rerun of 43b tests the stage-2 change (the fresh exec was already there).

**As built, D116 part 1** (S7 bench, builder 7; `card._images`, `outside.split_rows`, `Board.infer` /
`FakeBoard.infer`, `worker._images_stage`, `app.evaluate.worker.cut`): the card form's "Real images after the windows"
(split, count) makes an images card (refusals listed with every other card problem). The worker runs the images stage
after the windows (and the "after" probe), before the end restore: for each model, each image is checked against its
sha256, cut into D90's tiles and sent tile by tile (`board.infer`); `outputs/<model>/<n>.npz` holds one array per
output with the tiles stacked, as the board returned them, and `images.jsonl` one line per model and image (scale,
resized size, tile origins, shapes, dtypes, seconds). Pause is taken between images; Resume skips the images on disk.
The card page shows the images row. Only the fake board answers `infer` (seeded int8 arrays, or a test's own
function); the Pi, N6 and AE3 routes answer `not_built` until part 3.

**As built, D116 part 3, the Pi** (builder 11; `PiBoard.infer`, the agent's `op_infer`, `bench_agent.tile_input`):
the tile goes to the agent in the request's JSON line (base64, with its shape and sha256, checked on the Pi:
`input_differs`); `tile_input` makes the model's input from it (NHWC or NCHW by the input's shape, raw 0-255 RGB as
D55 calibrates, an integer input quantised by its own scale and zero point, rounded); LiteRT or ONNX Runtime runs it
and every output goes back base64 with shape and dtype, in the runtime's output order; LiteRT's seeded input is put
back afterwards; LiteRT's load answer (`io`) gives each tensor's scale and zero point, for part 2. Nothing is written on the Pi (no rig change). Checked on the laptop with real LiteRT: the agent's
outputs equal the same interpreter's fed `tile_input`, byte for byte. The cameras: D116a.

**As built, D116 part 2** (builder 11; `app/bench/score.py`, job kind `bench_score`, "Score the images" on the card
page): Nick, in lead 6's chat (2026-11-29, 8:50 PM): "Yes, you can test split Urchinbot." So a card's split may be
test, valid or train, test by default; every figure is labeled "Urchinbot test split, not your frames" and is never
mixed into a dataset version's test figures. The job reads each image's saved outputs, dequantises them with the model
file's own output scale and zero point (LiteRT's `io` from the load now carries them), puts them in the trainer's NCHW
order by map size and decodes them with the trainer's `decode`; tiles are merged as the evaluate job does
(`app.evaluate.worker.frame` fed the decoded tiles). The laptop's int8 reference is the bench agent itself on the
laptop (fake unit, local transport, the conversion environment's LiteRT or ONNX Runtime) on the same tiles, so it runs
the same input code as the Pi. Agreement: per output, the largest |board - laptop| in the file's integer steps and the
values that differ; boxes: the laptop's boxes at the figures' threshold (0.3) matched by a board box of the same class
at IoU 0.5, and the board's boxes with no laptop match. S9's figures (`metrics.figures`, no groups: Urchinbot has no
site-and-date groups) for the board and the laptop int8 side by side, only for a one-class model (the outside labels
are one class, "urchin"; builder's call); a model with more classes gets agreement only. A changed image or model file
stops the job. Results: `<run>/score.json`, shown under the run on the card page. The job's parameter is
`laptop_python`, not `python`: the job runner starts a worker with a job's `python` (found in the self-test).

**D116 part 2, the reference for a camera run** (lead 6, after unit 1's card 21: LiteRT cannot load the AE3's Vela file,
"Encountered unresolved custom op: ethos-u"; builder 11): the Pi runs the plain int8 file, so that file is its own
reference. An N6 or AE3 file is compiled from its fit folder's `int8/model_int8.tflite`; `score.reference_file` finds the
`targets/<camera>/fit.json` above the board file and uses that int8 file, refused unless its sha256 is the one fit.json
records (`int8.tflite_sha256`). score.json and the card page name the reference.

**Scoring a stopped run** (lead 6, after unit 1's card 24, an AE3 stall after 7 of 20 images; builder 11): only the
images whose outputs are complete are scored (their images.jsonl line, written after the outputs file, and that file);
score.json gives `images` and `of` per model, the card page says "k of n images" with why, the job's message "k of n";
nothing is padded. "Score the images" is offered once a run has ended (any outcome but running) with at least one image.

**The tile folder on every way out** (lead 6, QE 13's card 49 pre-review of card 24; builder 11): card 24 stopped in the
images stage when the AE3's own way back failed (restore_failed). That path skipped the card's end step, so the app never
asked to remove the RAM tile folder and logged nothing; the folder was gone by 1:10 AM all the same, by no code path of
the app's (the agent removes it only in `tiles_clear`). Now `worker._clear_tiles` removes it, rig-logged, on every way
out: the end step, a restore_failed stop, a refusal, any other error. A removal that fails is restore_failed and says so.

**As built, D116a** (builder 11; `n6_board.camera_infer`, the agent's `camera_image_info` / `camera_images`,
`IMAGE_INFO_SCRIPT`, `IMAGE_SCRIPT`; `Board.infer_tiles`, which the images stage now calls): the first image of a model
asks the board once for ml.Model's tensors (shape, dtype, scale, zero point; one exec). Each image: the laptop makes the
tiles' int8 bytes and sends each to the agent (`tile_put`, base64, its sha256 checked) into the run's RAM folder
`urchin_tiles_<run>` (made once per run as a logged rig change, `tiles_dir`; the agent refuses when neither /dev/shm nor
/tmp is a tmpfs), then the agent runs `mpremote connect <port> mount <folder> exec IMAGE_SCRIPT` and removes the image's
tile files. The card's end step removes the folder (`tiles_clear`, logged) before the restore; a folder left behind is
restore_failed. On the board: the model loads, one buffer of a tile's size is made, and per tile the file is read into
it, its sha256 compared with the laptop's (a mismatch stops the exec before that predict: input_differs),
`predict([fill], callback=raw)` run (`fill` copies the buffer into the input tensor; `raw` prints each output's values in chunks of 256);
the outputs are packed on the Pi by OpenMV's dtype letter and go back base64. A failure says how many tiles came back
whole and runs the card's way back, as a window's does (on the AE3 /flash route a board in its bootloader is then
restore_failed). Each tile is given 30 s (a guess until the first card). Tests run the board script itself in CPython
(`tests/fake_images.py`, stand-ins for ml, gc and ulab); that ulab yields Python ints when an int8 array is iterated is
assumed there, not read: the first 1-image card shows it.

**D116a, output lines** (lead 6, after unit 1's card 16 on the AE3: 96 of about 1,730 output lines arrived cut mid-line
while the exec ended with exit 0; builder 11): each output line is `NV:<tile>,<output>,<chunk>,<8 hex of the payload's
sha256>,<JSON list of 48 values>` (about 200 characters). The agent keeps only lines whose hash and length check, and runs
the tiles with a missing or bad line again in a new exec over the same mounted tiles, printing only those chunks (at
most 2 more execs; then script_failed with the count). An exit 0 whose last marker was cut is a missing line, not a
fault. A tile whose sha256 differs on the board prints `NX:` and stops the exec (input_differs). Same on the N6; still no
`tobytes` + base64.
### S5 bite 7 (D45): areas on the whole frame vs tiles; anemone prompts (2026-11-25)

Real SAM 3 on the Apple GPU, 10 frames from 4 videos (test site C 2025, test site D 2022, test site B 2025 at
3840×2160; test site A (2024) at 5312×2988). Areas (kelp "kelp", rock/substrate "rock") three ways: tiles (as S3,
1008 px, 20 % overlap), the whole frame at full size, and the whole frame scaled to 2016 px wide (masks scaled back
up). *Seam px* = mask edge pixels lying exactly on an inner tile edge (a straight cut).

| Frame | Class | Cover % tiles / whole / whole 2016 | Seam px tiles / whole / 2016 | Seen on the overlays |
|---|---|---|---|---|
| Test site D, frame 1 | rock | 4.6 / 19.1 / 19.3 | 59 / 29 / 16 | tiles: pieces; whole: the rocks |
| Test site D, frame 2 | rock | 16.9 / 37.1 / 36.1 | **1078** / 51 / 29 | tiles cut the big rock into rectangles; whole covers it |
| Test site D, frame 2 | kelp | 6.0 / 7.4 / 7.3 | 186 / 41 / 60 | same plants, whole is smoother |
| Test site A, frame 2 | rock | 19.5 / 68.7 / 63.3 | **2110** / 168 / 91 | tiles: square patches; whole: the boulder and rocks |
| Test site C, frame 2 | kelp | 13.5 / 46.2 / 47.7 | 0 / 95 / 124 | whole also covers part of the reef top: mixed |
| Test site C, frame 1 | kelp | 12.5 / 0 / 0 | 521 / 0 / 0 | tiles find a hazy algae patch; whole finds nothing |
| Test site A, frame 1 | rock | 6.1 / 0 / 0 | 580 / 0 / 0 | rock-face close-up: tiles find 2 square pieces, whole nothing |

The other 3 frames have no areas in any mode. Time for both area prompts: whole 2.0–4.8 s, whole 2016 2.1–3.1 s
(one image encoding); tiles share the 52–98 s per frame tile pass. Apple GPU memory after the whole-frame pass up
to 26.9 GB on 5.3K, after whole 2016 at most 22.7 GB (no higher than the tiles). Whole 2016 vs whole: IoU 0.88–0.97.
**Pick (Lead call D48):** areas on the whole frame at 2016 px (`areas_whole_px: 2016`; 0 = tiles); the two
misses are frames where tiles found only fragments. n = 10 frames.

*Anemone vs urchin* (tiles, after tile-edge duplicates; urchin masks at 0.4). Of the masks of each anemone prompt
at 0.4, how many sit on an urchin (IoU > 0.5) and how many score higher than that urchin (rule 1 then keeps the
anemone and the urchin is lost), on the 4 frames with urchins (94 urchin masks):

| Prompt | On an urchin | Beats the urchin | Elsewhere (all scores ≥ 0.3) |
|---|---|---|---|
| "sea anemone" (S3 default) | 85 | **27** | 187, scores 0.30–0.77 |
| "anemone" | 56 | 6 | 17, scores 0.30–0.52 |
| "sea anemone tentacles" | 30 | 0 | 1 |

Anemone masks on urchins score up to 0.93 ("sea anemone") and 0.82 ("anemone"), so a per-class confidence
cannot separate them. **Pick (Lead call D49):** prompt "anemone". A rule that urchin beats anemone whatever
the scores would contradict the spec's "keep the higher score" (D22 rule 1): not done; a question for Nick if
review shows urchins still lost.

### S6 bite 1: known-good reproduction of the earlier YOLOX-Nano placement (2026-11-27)

All on the laptop, no hardware. Outputs, logs and the three scripts used: `~/NereusData/urchin_detector_pipeline/s6/known_good/`.
Earlier numbers: `ADIN_SPI_OpenMV/ml/compile_gate_report.md`, `ml/yolox_urchin/STAGE1.md`,
`~/nereus_ml/runs/compile_gate_2026-08-22.json`.

| Step (one change each) | N6: ST Edge AI Core 4.0.0 | AE3: Vela | Same as earlier? |
|---|---|---|---|
| 1. The earlier untrained 8-bit file (`yolox_nano_256_int8.tflite`, sha256 `b7f4d37d…`), earlier container route | 118 steps: 116 hardware + 2 hybrid (DepthToSpace) + 0 software; 1,166,008 bytes | 5.0.0: one `ethos-u` operator; 998,608 bytes; 512 KiB memory; estimate 28.08 ms | byte-identical output files (sha256 `dd6e250a…`, `fea8049f…`) |
| 2. The earlier trained 8-bit file (`stage1_v1_256_int8.tflite`), same route | 119 steps: 117 + 2 + 0; 1,209,816 bytes | one `ethos-u` operator; 1,027,744 bytes; estimate 28.08 ms | byte-identical (sha256 `bd6bb274…`, `144d8bad…`) |
| 3. Untrained model exported again in the earlier environment (`venvs/gate`), noise calibration instead of DUO frames (D55) | 122 steps: 120 + 2 + 0; 1,190,584 bytes | one `ethos-u` operator; 1,006,368 bytes; estimate 28.08 ms | same placement class (0 software, 2 hybrid); the step count differs by 4 |
| 4. Step 3 in the new `convert-venv` (same pins) | — | — | ONNX and 8-bit TFLite byte-identical to step 3 |
| 5. Step 1's file, Vela 5.0.0 native on macOS (no container) | — | output byte-identical to the container's (`fea8049f…`); CPU operators 0, NPU operators 378 | yes |
| 6. Step 1's file, Vela 5.2.0 native | — | CPU operators 0, NPU operators 352; 995,184 bytes; 512 KiB; estimate 12.21 ms | placement yes; file and estimate differ (D52) |

The step count depends on the weights and the calibration, not only on the architecture (118, 119, 122 for the
same network), so the page's headline uses the software and hybrid counts, not the total. Also run: step 1's file
under LiteRT 2.2.0 on the laptop (int8 input 1×256×256×3, three int8 output maps; 2.0 ms per inference on one
thread, a laptop figure that says nothing about the Pi; `scripts/litert_run.py`, `litert/run.log`). Not done: ST Edge AI Core 4.1.0 (D52).

### S6 bite 2a-ii: RF-DETR Nano, first look (2026-11-27)

A probe by hand, not the `convert` job; the table's own numbers come from bite 3. RF-DETR Nano, untrained, 384 px,
5 classes, `rfdetr` 1.9.4; files and logs in `~/NereusData/urchin_detector_pipeline/s6/probe_rfdetr_nano/`.

| Step | Result |
|---|---|
| Build and run with every network connection refused (`socket.connect` patched to fail) | builds and runs; 0 connection attempts; 30,161,468 parameters; outputs (1, 300, 4) boxes and (1, 300, 6) logits |
| ONNX (opset 17, classic exporter) | 106.9 MB |
| onnx2tf 1.28.8 on the raw ONNX | fails in its `Expand` step |
| onnxsim 0.7.3, then onnx2tf | 8-bit TFLite, 31.3 MB (onnxsim's command-line summary crashes after it has saved the file; the job must call its Python function) |
| Vela 5.0.0 (AE3) | compiles; 3,789 operators on the NPU (92.8%), 293 on the CPU; needs 16,992 KiB of memory; output 35.1 MB (the model area is 24 MiB) |
| ST Edge AI Core 4.0.0 (N6) | does not convert: `INTERNAL ERROR: 'NoneType' object is not subscriptable` |

### S6 bite 3b: first cells through the real convert job (2026-11-27)

The builder's self-test of the N6 and AE3 compiler modules: every candidate except RF-DETR, untrained, through the
`convert` job (ST Edge AI Core 4.0.0 in the container; Vela 5.0.0 native). All 20 jobs ended "done" and every one
converts. Files and logs: `~/NereusData/urchin_detector_pipeline/s6/selftest_3b/` (`run_all.jsonl`, `fit/`). These
are compiler results; nothing was run on a board, and the times are Vela's estimates.

| Candidate | N6: hardware + hybrid + software steps | AE3: operators |
|---|---|---|
| `yolox-nano-conv-256-c5` | 117 + 2 + 0 of 119; file 1,166 KiB, memory 608 KiB (DepthToSpace) | 378 NPU, 0 CPU; est. 28.11 ms; file 983 KiB, memory 512 KiB |
| `yolox-nano-conv-320-c5` | 117 + 2 + 0 of 119; file 1,168 KiB, memory 741 KiB (DepthToSpace) | 378 NPU, 0 CPU; est. 43.24 ms; file 982 KiB, memory 800 KiB |
| `yolox-tiny-conv-256-c5` | 95 + 2 + 0 of 97; file 5,149 KiB, memory 682 KiB (DepthToSpace) | 288 NPU, 0 CPU; est. 41.81 ms; file 5,051 KiB, memory 1,036 KiB |
| `yolox-tiny-conv-320-c5` | 96 + 2 + 0 of 98; file 5,154 KiB, memory 1,238 KiB (DepthToSpace) | 288 NPU, 0 CPU; est. 62.9 ms; file 5,050 KiB, memory 1,612 KiB |
| `tvseg-lraspp-mnv3l-256-c6` | 143 + 0 + 20 of 163; file 3,916 KiB, memory 3,454 KiB (Conv(float), DequantizeLinear, QuantizeLinear, Resize) | 193 NPU, 1 CPU; est. 56.61 ms; file 2,785 KiB, memory 1,283 KiB (RESIZE_BILINEAR) |
| `tvseg-deeplabv3-mnv3l-256-c6` | 149 + 6 + 20 of 175; file 11,567 KiB, memory 8,140 KiB (Conv(float), DepthToSpace, DequantizeLinear, QuantizeLinear, Resize, SpaceToDepth, Tile) | 192 NPU, 1 CPU; est. 1400.41 ms; file 35,922 KiB, memory 23,181 KiB (RESIZE_BILINEAR) |
| `plainseg-s-256-c6` | 27 + 2 + 0 of 29; file 101 KiB, memory 576 KiB (DepthToSpace) | 26 NPU, 0 CPU; est. 2.34 ms; file 68 KiB, memory 449 KiB |
| `plainseg-m-256-c6` | 27 + 2 + 0 of 29; file 180 KiB, memory 816 KiB (DepthToSpace) | 26 NPU, 0 CPU; est. 3.66 ms; file 147 KiB, memory 706 KiB |
| `yoloxproto-nano-conv-256-c5` | 126 + 3 + 0 of 129; file 1,255 KiB, memory 792 KiB (DepthToSpace) | 392 NPU, 0 CPU; est. 32.55 ms; file 1,062 KiB, memory 608 KiB |
| `yoloxproto-tiny-conv-256-c5` | 101 + 3 + 0 of 104; file 5,331 KiB, memory 1,030 KiB (DepthToSpace) | 302 NPU, 0 CPU; est. 49.7 ms; file 5,223 KiB, memory 1,036 KiB |

Read from the table: YOLOX Nano / Tiny and the YOLOX + prototype-masks instance candidate have no software step
on the N6 and no CPU operator on the AE3; on the N6 each has 2–3 hybrid steps (the nearest-upsampling
`DepthToSpace`, which ST runs partly on the CPU), as the measured YOLOX has. The plain conv segmenter is the same.
`yolox-nano-conv-256-c5` gives 117 + 2 + 0 of 119 here against 116 + 2 + 0 of 118 for the known-good untrained
run of bite 1; that run had one class and this one five, and the count also moves with weights and calibration
(bite 1), so the two are not expected to be equal; why it is exactly one more was not checked. torchvision's LR-ASPP leaves its bilinear
resize on the AE3's CPU (1 operator) and 20 steps in software on the N6, where ST reports float convolutions;
DeepLabV3 does the same and, on the AE3, makes a 35.1 MiB file needing 22.6 MiB of memory against a 24 MiB
model area. The model area limit is the whole partition; what the vendor's models already use is bite 4's check.

### S6 bite 2d: what `rfdetr[plus]` sends out (2026-11-27)

`rfdetr-plus` 1.3.0 with `rfdetr` 1.12.1 and `timm` 1.0.31; scripts and logs in
`~/NereusData/urchin_detector_pipeline/s6/probe_rfdetr_plus/`, the unpacked wheel in `s6/rfdetr_plus_read/`.

| Check | Result |
|---|---|
| Static read of the wheel (8 Python files, 1,538 lines) for network, telemetry, licence-check or upload code | none; the only addresses are five weights files on `repo.roboflow.com` (`assets/model_weights.py`) |
| Default "untrained" build (`pretrain_weights=None`), Hub offline and every connection refused | fails for all three: it asks the Hugging Face Hub for the backbone's pretrained weights (`rfdetr/models/lwdetr.py`: load the encoder's weights when no RF-DETR weights are named); 0 connections made |
| Build with the package's `force_no_pretrain`, connections and name lookups refused | Atto 380 px, 7,264,060 parameters, 300 boxes; Femto 384 px, 7,789,452, 200 boxes; Pico 560 px, 8,281,660, 200 boxes; 0 network attempts |
| The same through `app/modeldefs/rfdetrplus.py` | same shapes and counts; 0 network attempts |

### S6: the RF-DETR candidates through the real convert job (2026-11-27)

Untrained, through the `convert` job (ST Edge AI Core 4.0.0 in the container; Vela 5.0.0 native; onnx2tf 1.28.8
after onnxsim). 12 jobs, all ended "done"; files and logs: `~/NereusData/urchin_detector_pipeline/s6/selftest_3b/`
(`run_rfdetr.jsonl`, `fit/`). Compiler results; nothing ran on a board; times are Vela's estimates. The Pi line
was run by hand with the Pi step on the same 8-bit files.

| Candidate | 8-bit file | N6 | AE3 | Pi (LiteRT on the laptop) |
|---|---|---|---|---|
| `rfdetr-nano-384-c5` (Apache-2.0) | made in 12 min | does not compile: ST's `INTERNAL ERROR: 'NoneType' object is not subscriptable` | compiles: 3,789 NPU + 293 CPU operators; file 33.5 MiB against the 24 MiB model area; memory 16.6 MiB; estimate 5,069 ms | does not load: needs TensorFlow's select operators (`FlexErf`) |
| `rfdetr-nano-256-c5` (Apache-2.0) | made in 7 min | does not compile, a different error: ST's `TOOL ERROR: matmul: Input operand 1 has a mismatch in its core dimension 0 … (size 300 is different from 1)` | compiles: 3,461 NPU + 296 CPU; file 32.6 MiB; memory 91.7 MiB; estimate 1,531 ms | does not load: `FlexErf` |
| `rfdetr-seg-nano-312-c5` (Apache-2.0) | made in 22 min | does not compile: the same `INTERNAL ERROR` as the 384 px Nano | compiles: 4,053 NPU + 378 CPU; file 37.3 MiB; memory 22.6 MiB; estimate 13,495 ms | does not load: `FlexErf` |
| `rfdetrplus-atto-380-c5`, `-femto-384-c5`, `-pico-560-c5` (Roboflow licence, evaluation only) | do not convert with today's route (8-bit step): onnx2tf 1.28.8 fails on the backbone's attention (`MatMul` of shapes [1,3,724,64] and [1,64,724,3] for Atto) | no compiler verdict: not reached | no compiler verdict: not reached | not reached |

Read from the table: with today's route no RF-DETR size runs on any of the three cameras. On the AE3 the
Apache-licensed sizes compile but are too big for the model area and, by Vela's own estimate, take seconds per
image; on the N6 ST's compiler fails on them; on the Pi the files need an operator library plain LiteRT does not
have. The Roboflow-licensed sizes do not convert with today's route: the 8-bit step fails before any compiler
sees them, so this says nothing yet about how they would place. One thing not tried here: RF-DETR's own TFLite
exporter asks for onnx2tf 2.4.0 or newer (its package metadata); that is one change against the known-good
1.28.8, tried once as bite 2e and recorded in its own table, compared against these rows. Vela's memory figure for the 256 px Nano (91.7 MiB) is larger than for the
384 px one (16.6 MiB); it is recorded as reported and not explained.

### S6 bite 2e: the RF-DETR family with RF-DETR's own export (2026-11-27)

One retry with one thing changed (Lead call; D70): the 8-bit file is made by RF-DETR's own export plus a
full-integer step, instead of our ONNX export, onnxsim and onnx2tf 1.28.8. Untrained, no weights, through the real
`convert` job: 18 jobs (six candidates × AE3, N6, Pi), all ended "done"; every 8-bit step counted 0 network
attempts. Files and logs: `~/NereusData/urchin_detector_pipeline/s6/selftest_2e/` (`run_all.jsonl`, `fit/`); the
same by hand first: `s6/probe_rfdetr_tflite/`. Compiler results; nothing ran on a board; times are Vela's
estimates; the Pi column is LiteRT 2.2.0 on the laptop. For Nano and Seg Nano the package also moved from
`rfdetr` 1.9.4 to 1.12.1 (the "before" table above is 1.9.4).

| Candidate | 8-bit file (full-integer) | N6: ST Edge AI Core 4.0.0 | AE3: Vela 5.0.0 | Pi (LiteRT on the laptop) |
|---|---|---|---|---|
| `rfdetr-nano-384-c5` (Apache-2.0) | 27.5 MiB, made in 11 min | does not compile: `TOOL ERROR: Error in computation of shapes` | compiles: 4,010 NPU + 358 CPU operators; file 30.7 MiB against the 24 MiB model area; memory 91.8 MiB; estimate 5,528 ms | runs: 1,595 operators, all built in |
| `rfdetr-nano-256-c5` (Apache-2.0) | 27.2 MiB, 7 min | does not compile: the same `TOOL ERROR` | compiles: 3,691 NPU + 360 CPU; file 29.9 MiB; memory 91.8 MiB; estimate 1,739 ms | does not run: LiteRT aborts while preparing the model (exit code 134, no message) |
| `rfdetr-seg-nano-312-c5` (Apache-2.0) | 30.4 MiB, 11 min | does not compile: `TOOL ERROR: tuple index out of range` | compiles: 5,872 NPU + 454 CPU; file 37.7 MiB; memory 23.9 MiB; estimate 14,444 ms | runs: 2,123 operators, all built in |
| `rfdetrplus-atto-380-c5` (Roboflow licence, evaluation only) | 6.9 MiB, 3 min | does not compile: `TOOL ERROR: list index out of range` | compiles: 2,076 NPU + 355 CPU; file 8.6 MiB (fits the model area); memory 4.2 MiB against the 3.9 MiB free in the earlier work (a reference, not re-measured); estimate 1,694 ms | runs: 1,423 operators, all built in |
| `rfdetrplus-femto-384-c5` (Roboflow licence) | 7.6 MiB, 5 min | does not compile: `INTERNAL ERROR: Transpose on more than 5 dimensions is not supported` | does not compile: Vela stops, "Unsupported dataType Int64 … 64-bit feature-maps are not supported" | runs: 1,901 operators, all built in |
| `rfdetrplus-pico-560-c5` (Roboflow licence) | 8.2 MiB, 7 min | does not compile: the same `INTERNAL ERROR` | does not compile: the same Vela stop | runs: 2,075 operators, all built in |

Read from the table, against the "before" table:
- **All six now convert** to an 8-bit file. Atto, Femto and Pico did not before. Why RF-DETR's own ONNX stage
  works where ours failed at the backbone's attention: it freezes the backbone's position embeddings to the
  export size before tracing (`rfdetr/export/prepare.py`); not looked into further.
- **N6: still none.** ST Edge AI Core 4.0.0 stops on every one, now with different errors. 4.1.0 is bite 2f.
- **AE3: still none runs.** Nano and Seg Nano are too big for the model area as before. Atto is the first RF-DETR
  size that compiles and fits the area; by the page's memory rule it reads "does not run" (4.2 MiB needed against
  the 3.9 MiB reference), and 355 of its operators stay on the CPU with an estimate of 1.7 s. Only S7 on the
  board settles the memory; nothing here suggests it would be fast.
- **Pi: the files now run under plain LiteRT** (no select-TF operators), except the 256 px Nano's full-integer
  file, which makes LiteRT abort; RF-DETR's dynamic-range file of the same model runs (by hand, probe folder).
  Laptop times, one thread, for scale only and never a Pi figure: 126 ms (Atto) to 850 ms (Seg Nano); YOLOX
  Nano's was 2.0 ms (bite 1). How fast a Pi Zero 2W runs them is S7's.
- **What RF-DETR's exporter makes by itself** (by hand, probe folder): float32, float16 and a dynamic-range
  "int8" file (8-bit weights, float activations). Its docstring: "Static (full-integer) INT8 is not supported and
  raises ValueError: TFLite's full-integer mode gives every activation a per-tensor 8-bit scale, which RF-DETR's
  transformer activations are not expected to survive (no TFLite full-integer measurement exists in this repo
  yet…)". A dynamic-range file places nothing on an NPU (Vela on Nano's: 0 NPU, 1,479 CPU operators). So the
  full-integer step is ours, and what it does to accuracy is unknown until a trained model is measured (S11).
- For the question behind this bite (is the Roboflow licence worth having for the cameras): on the compilers'
  evidence the licensed sizes gain nothing on the N6, and on the AE3 only Atto compiles, partly on the CPU and
  slow by Vela's estimate; the conv models remain the ones with no software step on the N6 and no CPU operator on
  the AE3.

Also on record for D59 (QE, PR 78): the base package was read again at `rfdetr` 1.12.1, the version these runs
use (169 Python files): network code only in prediction from a user-given URL (`_prediction/core.py:1067`,
`requests.get`), a COCO download for development (`datasets/_develop.py`), a file-download helper
(`utilities/files.py:170`) and an export benchmark (`export/_benchmark.py:622`); no telemetry or upload code.
None of these is on the path of an untrained build and export, and every 8-bit step ran with connections
refused. For S11: `predict()` given a URL fetches it, so frames must always go in as local files or arrays.
PML section 7 and section 4: see `THIRD_PARTY_LICENSES` (the licence text is written into each result folder; the
usage record is the jobs database and the result folders).

### S8 bite 4b: YOLOX gradients on the Apple GPU against the CPU (2026-11-27)

Question: why did YOLOX-Nano go to NaN on the Apple GPU (PR 72) while the CPU run was stable? Same model (seed 0,
2 classes, 256 px), same batch of 32 training canvases from the scratch project `s8_squares`, one forward and
backward pass per device; a parameter "differs" when its gradient is more than 1 % off the CPU's (as a share of
that parameter's largest CPU gradient). Probe scripts: `~/NereusData/urchin_detector_pipeline/scratch_s8_builder/probes/`
(`probe5.py` to `probe9.py`), M1 Max, macOS 14.6.

| Case | Parameters that differ |
|---|---|
| the trainer's batch as PR 72 built it (channels-last in memory), torch 2.10.0 | 312 of 330 |
| the same, torch 2.13.0 (the earlier work's `gate` environment) | 306 of 330 |
| the same batch, YOLOX's loss replaced by the sum of the first layer's output (conv, BatchNorm, SiLU) | 2 of 3 |
| the same values copied into a contiguous tensor, torch 2.10.0 and 2.13.0 | 0 of 330 (worst 0.2 %) |
| fresh `torch.rand` images (contiguous), any targets | 0 of 330 |
| QE's own check (PR 84): a plain stack (conv stride 2, SiLU, conv) with the same two layouts | agrees to about 1e-6 in both |

So the fault is in YOLOX's training graph with a channels-last input, not in every convolution on the Apple GPU;
the operation is not isolated (the first layer alone, conv + BatchNorm + SiLU, already shows it).
Ruled out on the way, each by its own run: the class loss alone (boolean-mask indexing, BCE), in-place SiLU, the
in-place box decode of `yolox_mps.py`, a missing synchronize before `backward()`, the BatchNorm layer where the
difference first showed (replayed alone with its captured input and gradient: the two devices agree to 5e-10).

First real run on the Apple GPU through the app (job 7, model `m3-yolox-nano-conv-256-c2` of `s8_squares`: 42
training and 12 validation frames of synthetic squares, 2 classes, 120 epochs of 1 step, batch 32): 273 s in all,
about 1.8 s per epoch with its validation pass; loss 17.65 → 4.42, no NaN; validation recall above 0 from epoch
60 (best 0.088 at epoch 74, 0.029 at the end; precision 1.0 at the end). 120 steps is far too few to judge the
model: this run shows the trainer learns on the GPU, nothing more. The CPU took about 5 s per step at the same
batch size (first builder's figure, PR 72).

### S6 bite 2c-ii: RTMDet-Ins-tiny, a published conv instance segmenter (2026-11-27)

Untrained, 256 px, five classes, `mmdet` 3.3.0 (D72), through the real `convert` job with the known-good 8-bit
route (onnx2tf 1.28.8): 3 jobs, all "done" (that route does not count network attempts; the "0 attempts" of D72
is from the build check by hand, `s6/probe_rtmdet/` and the PR). Files and logs: `~/NereusData/urchin_detector_pipeline/s6/selftest_2c2/`;
the build probe: `s6/probe_rtmdet/`. Compiler results; nothing ran on a board; the time is Vela's estimate.

| Candidate | 8-bit file | N6: ST Edge AI Core 4.0.0 | AE3: Vela 5.0.0 | Pi (LiteRT on the laptop) |
|---|---|---|---|---|
| `rtmdetins-tiny-256-c5` (Apache-2.0; 5,616,362 parameters) | 5.7 MiB, made in 91 s | 130 hardware + 2 hybrid + 2 software steps of 134; file 6.0 MiB, memory 1.0 MiB (hybrid: DepthToSpace; software: Resize ×2) | 323 NPU + 1 CPU operators; estimate 55.63 ms; file 5.5 MiB, memory 1.0 MiB (CPU: RESIZE_BILINEAR, scale factor 4) | runs: 302 operators, all built in; 5.7 MiB |
| for comparison, `yoloxproto-nano-conv-256-c5` (our own design; bite 3b) | — | 126 + 3 + 0 of 129 | 392 NPU + 0 CPU; estimate 32.55 ms | — |

Read from the table: the published model "runs, partly on the CPU" on both NPUs. What stays off the NPU is the
bilinear upsampling in its mask-feature branch (two `Resize` steps in software on the N6, one `RESIZE_BILINEAR`
on the AE3's CPU, the same kind of layer that keeps torchvision's segmenters off); everything else places. It
fits both model areas and the AE3's memory reference with room. `yoloxproto` uses nearest upsampling and has no
software step, but it is this project's own untrained design with no training code; RTMDet-Ins has published
training code and COCO scores (`configs/rtmdet/README.md`: tiny, 640 px, 35.4 mask AP). Which of the two is
trained, or whether RTMDet-Ins's two resizes are swapped for nearest ones, is S10's question. Not measured here:
the cost on the camera of the steps left outside the model (box decoding, NMS, the per-instance mask conv).
SparseInst (MIT, needs detectron2) was not tried: the instance segmenter's time went to this one.

### S6 bite 2f: does ST Edge AI Core 4.1.0 compile any RF-DETR size for the N6? (2026-11-27)

No. Half-day time box, one variable at a time (D71). ST Edge AI Core v4.1.0-20732 with its Neural-ART module
12.1.0 (the install's `components.xml`), natively on the Mac, `stedgeai generate --target stm32n6` with OpenMV's
`neuralart.json` default profile and no `--relocatable`. Untrained models; files and logs:
`~/NereusData/urchin_detector_pipeline/s6/probe_st41/`. Compiler results; nothing ran on a board.

| Input | Model | ST Edge AI Core 4.1.0 | 4.0.0 on the same file |
|---|---|---|---|
| known-good, full-integer TFLite | `yolox-nano-conv-256-c5` | compiles: 117 hardware + 2 hybrid + 0 software steps of 119 | the same (bite 3b) |
| 1. full-integer TFLite, RF-DETR's own route (bite 2e) | `rfdetrplus-atto-380-c5` | `NOT IMPLEMENTED: Layer of type LESS is currently not supported` | `TOOL ERROR: list index out of range` |
| | `rfdetrplus-femto-384-c5`, `-pico-560-c5` | `INTERNAL ERROR: Transpose on more than 5 dimensions is not supported` | the same |
| | `rfdetr-nano-384-c5` | `TOOL ERROR: tuple index out of range` | `TOOL ERROR: Error in computation of shapes` |
| | `rfdetr-seg-nano-312-c5` | `TOOL ERROR: tuple index out of range` | the same |
| 2. quantized ONNX (QDQ), RF-DETR's own `export(format="onnx", quantization="int8")` | `rfdetr-nano-384-c5` | `NOT IMPLEMENTED: Unsupported layer types: GridSample` | not tried |
| | `rfdetrplus-atto-380-c5` | `INTERNAL ERROR: Exported ONNX could be malformed since ONNX shape inference fails` | not tried |

Read from the table: 4.1.0 gets one model further (Atto reaches the layer check) and compiles none. RF-DETR's
quantized ONNX quantizes "the matrix multiplies only" (its docstring) and keeps `GridSample`, which ST does not
have. Recorded as "does not compile for the N6"; step 3 of the plan, so the work stops here. The 256 px Nano was
not run through 4.1.0.
What 4.1.0 can say on this laptop today: placement only. Its last step, the relocatable file the camera loads,
stops with `arm-none-eabi-gcc: command not found` (tried once on YOLOX Nano); there is no macOS build of that
toolchain here, and none was installed (for Nick's list). And OpenMV's SDK bundles ST Edge AI Core 4.0, so a
model compiled with 4.1.0 may not load on the camera's current firmware: only S7 on the board settles that.
The statistics finding and what guards against it: D71 and `THIRD_PARTY_LICENSES`. Checked on the last runs:
`~/.stmai`'s checksum was the same before and after. The guard was checked against v4.1.0-20732 only; a changed checksum now stops the
job with an error (`StatsFileChanged`, QE PR 97), and another 4.1.x needs the check again before use.
| D182 | 2026-12-15 | Lead calls for the Annotate page (sprint AN), Nick's approved mockup of 2026-12-15. The project rail is Annotate, Train, Deploy (Deploy opens Models until the Deploy walkthrough is on main) and Workspace: Projects, Jobs, Advanced; every older page is listed under Advanced; Projects and a new project open Annotate. Add media keeps its entries in `<project>/annotate/sources.json`: a Nereus entry is customer + camera + span of days with the media ids the dashboard listed when it was added (call 3, nothing downloaded), and its stills and videos are the project's whose source file is named by one of those ids; Import runs the Import job (D173) per new entry, and that job slices the entry's videos at its end (QC PR 320: a separate slice job queued behind a paused or failed import ran first and found nothing). An entry whose video is in the project with no stills shows "new" again, and Import fetches nothing new and slices it; its status comes from its own Import job. An entry that shares media with one already listed is refused, and × waits while a job of that entry is queued, running, paused or scheduled. A local entry is one video (waits for Slice) or one folder of still images (copied in at once, `ingest.add_stills`). Slicing is a new job kind, `slice` (`app/annotate/slice_worker.py`): a still every `seconds_between_samples` (2 s) from the original, then the saved blur and duplicate filters on that video's stills only, so one video can be sliced without the Extract job's whole-plan rule moving other videos' frames to unplanned. × on an entry leaves its stills out (rejected/, never erased). Review groups stills by entry; × / ↺ is the frame review's D / K; a Nereus still is captioned by its capture time, not its media id. Estimates under a pink button give the time only (Nick, 2026-12-15); while its job runs the same line shows "12 of 46 · ~1 min". Errors are one short line beside the control. | Nick: "really follow this layout", "no suprises" (2026-12-15). The Extract job moves frames outside its plan to unplanned (D20), which would undo an earlier video's slice. |
| D183 | 2026-12-15 | Lead calls for Annotate step 3, Label (sprint AN bite 3), Nick's approved mockup. OWL runs on any kept still (new job kind `owl_stills`, `app/annotate/owl_stills.py`): its boxes from 0.1 go to `<project>/owl_stills/<file>.json`, and `screen/videos.boxes_for_frame` reads them first, so SAM gets OWL boxes for imported photos too (the bug: imported stills never reached OWL). A class counts a box at or above its own min score, a new optional classes.yaml key `min_score` (default 0.30 = BOX_THRESHOLD), so changing it needs no OWL run. Found = boxes this class counts on the still shown. Label image / Label all queue OWL, then the SAM job when Segment with SAM is ticked; the picture shows SAM's masks when the still has them, and OWL's boxes (the picked class's with name and score). Estimates: 0.65 s OWL + 14.4 s SAM per still (D100). The table saves the whole class list on each change (classes.form_save); a new class gets an id no class, SAM result or the starting list used, and the first brand colour not in use; the + opens a box in the prompts cell (Enter adds), a class keeps at least one prompt, classes of a sam_group share prompts. Class set: choosing one loads it (refused once SAM results exist, D125a); Save as set turns the select into a name box in place, a second press saves. Style guide v2: fish is navy #1e3a8a in the built-in sets and the brand palette's third slot; the old fish green moves to slot six. QC/UI review PR 321: the SAM job of Label is marked `owl_first` and refuses to start on a still with no OWL boxes (a paused or failed OWL job ahead of it), so SAM never labels from text prompts alone; Label counts a paused pair as busy. A prompt shared by two classes is credited to the first (right for a sam_group; two unrelated classes should not share a prompt). The table lists classes by id; the file keeps its order (areas listed first win, D22). Media a project got before Annotate (Media Ingest, the old Import, Extract) is adopted as entries when a step opens (`sources.adopt`): one per video, one per photo folder, one Nereus entry per customer and camera; an adopted Nereus entry is never imported again. × remembers what its row held (`removed` in sources.json) so adopt never brings it back; sources.json is written under one lock. An adopted Nereus row is named by the customer's name the Import job now saves in its record (older imports: the customer's id). | Nick, 2026-12-15: "no suprises". |
| D184 | 2026-12-15 | **Nick, 2026-12-15** ("we should make it as an option to toggle during the Cleanup phase"; "How about \"Pre-check\" and then we show in light grey text the model name") **and Lead calls** for Annotate step 4, Clean up (sprint AN bite 4a). The auto-sort of D153 (PR 297, not merged) is ported as `app/annotate/cleanup.py` with job kind `cleanup`: the pink Clean up runs the rules on every kept still with SAM masks (seconds); the Pre-check tick (off on every page load) adds Gemma 4 26B's yes / no on the masks the table gives it (urchin from text, or text and a box), on this laptop only (127.0.0.1), about 3.1 s a mask. With Pre-check off those masks are left for a person; Pre-check's earlier answers are reused on a rerun (same RULES). Pressed with Pre-check ticked and no model answering on 127.0.0.1:8080, the page refuses with "Start it, or untick Pre-check" (the app does not start the model server). Rules, in order: anemone on urchin (box IoU >= 0.7); tiny or edge-clipped (a box under 8 px on a side, as training drops; or a mask of a SAM run from before the seam fix D23d whose box ends on an inner tile edge, `results.seam_cut` per mask); the table's reject rows (fish from text only = "Bad fish groups", anemone from a box only); the OWL gate for fish: an OWL box of the class at or above its Label min score over the mask (IoU > 0.3), skipped on a still OWL never ran on from Label; then the D153 table. Verdicts go to `<project>/cleanup/<file>.json` and into the review state as one "auto-sort" action per still (`state.auto_sort`, ported; Undo on the label review page takes it back); a mask a person touched and an accepted still are left alone. The numbers come from the review state as it is: removed = deleted by Clean up, accepted = marked reviewed by it (Pre-check when it has a verdict), checked = any other review row or an accepted still, to check = the rest. The class table has one row per run unit (an urchin group is one row), in class id order. "complete" shows when every still with masks is cleaned with the current rules. "Review here instead" opens the label review page; the phone block (QR code, link, Review, Copy link) is bite 4b. Adopted Nereus rows that show a customer id get its name when the Nereus form loads the customer list (`sources.name_orgs`, Mac check PR 321). QC / UI review PR 323: a mask whose clean-up a person undid is never sorted again (the still's `applied` list); a still whose SAM results are newer than its clean-up counts as not cleaned; Clean up waits while Label's OWL / SAM job is queued or running; same spot = any urchin mask at IoU >= 0.7, not only the best match; while a clean-up runs, the Pre-check tick shows how it was started (disabled) and the line under the button reads "12 of 46 · ~1 min". | Nick, 2026-12-15 1:13 PM PT: Gemma costs hours of compute, so it must not run by itself. The rules are D153's, which were graded on Nick's blind sets; they are fixed numbers keyed by class name, so a project with other classes gets "to check" for them. |
| D185 | 2026-12-15 | **Nick, 2026-12-15** (he wants "a link or QR code to open the label review on his phone"; approved Clean up and Phone boards; 2026-12-12: the phone swipe page is "genius", keep it as the general mobile review UI) **and Lead calls** for Annotate step 4's phone review (sprint AN bite 4b). The masks Clean up leaves for a person are shown one at a time on a phone on the same Wi-Fi. The app itself stays on 127.0.0.1; a second small server (`app/annotate/phone_server.py`, port 8941, all interfaces) answers only `/m/<token>/...`, started once per app process when a Clean up page is first shown. Each project has its own random 12-character token (`<project>/phone/token`); a wrong token gets 404, and no other page, file or project is served there. The link uses this Mac's LAN address (the route a packet would take, nothing sent); the QR code is drawn by segno 1.6.6 (BSD-3-Clause, new dependency). Answers go into the review state like any review action (Undo on the label review page takes them back too): Yes = kept (`state.keep`, marked reviewed); No, Not an animal, Can't tell, Several merged = deleted as X; Other class = the class picked. Each answer is also written to `<project>/phone/answers.jsonl`; the phone's Undo takes back its newest answer. The order is Review's still order, then mask id; a mask answered on the laptop meanwhile is skipped. The close-up is the mask's box with margin at 720 px, tinted and outlined in its class colour. The phone header counts answers given on the phone / that plus the masks left. The mock's "judge no" reads "Pre-check no" (D184 rename). QC PR 324 and the lead's call: the phone server listens only on this Mac's home-network address and its Tailscale address (100.64.0.0/10; Nick's phone reaches the Mac over Tailscale), not on every interface; it stops after 2 h with no request carrying a valid token and the next Clean up page starts it again with new links for every project; each Clean up run also gives its project a new link (the old one 404s; no extra control, UI review); when the port is taken the page says so instead of showing a QR code and link; the phone's Undo only takes back its own answer when that is still the still's newest action. UI review: the phone page fits one screen (crop sized to what is left, square), the crop is centred on the mask (filled past the picture's edge). | **Flag for Nick:** the stills' crops go to the phone over the local network (plain HTTP, token in the link), which goes past SPEC's "images never leave the laptop" in the way Nick asked for on Dec 12 and 15; anyone on the same Wi-Fi with the link can see and answer. |
| D186 | 2026-12-15 | **Nick, 2026-12-15** (Label in the v2 app: "it keeps flickering", "I'd like to be able to zoom in and out and pan", "no visual feedback that anything was running or the time estimate... it just said queued", "the image size in the viewer should not change before and after running detections", "keep the top header frozen... app wide"). Label polls `GET /p/{name}/annotate/label/status` ({"text", "pct"} or {}) every 2 s instead of reloading, and reloads once when the pair ends; the button reads "Labeling…" from the press; a 4 px pink bar and the line "OWL n of N · ~time" (time includes SAM after OWL), "SAM n of N · ~time", "Waiting for <job ahead> · ~time" or "Starting · ~time" sit under it. The picture box takes the still's upright aspect ratio, so the plain still and the masks show at one size; scroll / pinch zoom at the pointer (up to 12×), drag pans, double-click or 0 fits, + / - zoom; boxes and their tags zoom with the picture at a fixed line width. The header bar is sticky on every page. Lead call: the bar and the waiting line are not on the mockup; they answer Nick's ask. | Nick's own words. |
| D187 | 2026-12-15 | **Nick, 2026-12-15** (the old project page "should be deleted"; "If you click on one of the major categories, like Annotate then I think you should see an indented drop down of the sub-pages"). `/p/{name}` now redirects to Annotate; the old overview page moved to `/p/{name}/overview` and is no longer linked (Advanced lists the older pages only). With Annotate open, the rail lists its five steps indented under it (the current one in bold). Lead call: Train and Deploy are single pages today, so they get no sub-items yet. | Nick's own words. |
| D188 | 2026-12-15 | **Nick, 2026-12-15** ("the labeling UI should follow the Annotate review UI how things are split by source, device and drop downs ... the hero image is above the stacked images, but below the controls"). Label's filmstrip is replaced by Review's folds (Source, Name, Device / diver, Kept; kept stills only) under the picture; a tile opens that still; the fold holding the still on show is open and its tile outlined. Lead call: ‹ › and "n of N" moved to the caption line over the picture; arrow keys still walk the stills; no Columns picker or source filter on Label (not asked). | Nick's own words. |
| D189 | 2026-12-15 | Annotate step 5, Dataset (bite 5), as the approved mockup draws it. **Create dataset** (pink) is one job, `dataset`: it accepts the included stills (state.accept, as Review's Enter), runs the export with its checks, and freezes a version (app/datasets/versions) with `dataset_id` in its manifest (not part of the content hash). **Included** = kept stills with SAM results, nothing left to check (cleanup.summary), and no urchin without its type (D18). Lead calls: (a) IDs are counted across every project of the data folder, one counter per letter; "s-" because the export writes masks; "d-" is kept for box-only sets, which the export cannot make yet. (b) Frozen versions from before this step have no ID and are not listed (Advanced > Datasets still shows them). (c) A still with masks still to check is left out until checked, and the sub-line says "N of M stills checked" (the mockup shows the all-checked case). (d) The class table counts objects only (areas such as kelp go into the masks, not the count). (e) Same content as an earlier version makes no new dataset (the job says which). (f) Time estimate 0.35 s per still until measured on the Mac. (g) Create dataset waits while Label or Clean up runs. QC/UI PR 326: the job takes the next ID just before it freezes (two queued jobs never share one); stills accepted earlier count as included (the export takes them, so the page's Total = the manifest); with an ID only a version that has one counts as "the same"; step 4's line and tick come from "to check" on every step. The phone server no longer sets uvicorn's log level or access_log=False (both silenced the app's request log process-wide); a filter on uvicorn.access drops only /m/ requests (the private phone link). | Nick's mockup, 2026-12-15; IDs: Nick 2026-12-08. |
| D190 | 2026-12-16 | **Nick, 2026-12-16** (ship project): (1) "There are differences in what the top left shows vs the labeling button ... they should be the same thing, it should be the total time for the compute": owl_stills.chain_left = the running job's measured time left (else the estimate) + the jobs queued after it in the same OWL + SAM pair; the header's job bar and Label's line both show "7 / 80 · ~46 min" from it. (2) Jobs: Pause, Resume, Start now and Cancel are 28 px square icon buttons side by side (pause bars, play, ×; the word is kept for screen readers and the tooltip). (3) Label: ‹ › sit on the picture's sides; they, the arrow keys and the tiles swap only the picture, caption and Found column (fetch + replace, URL follows with replaceState), so the page neither reloads nor jumps. (4) Label tiles: a thin pink edge on a still SAM has labeled, a thick one on the still on show (grey when it is not labeled yet). Lead call: "labeled" = SAM results, since OWL alone finishes long before SAM. | Nick's own words. |
| D191 | 2026-12-16 | **Nick, 2026-12-16** (ship project: "there are no animals so i'd rather have a way to tell the app that the mask/box is only partially covering the object ... go back and manually draw a bounding box for SAM once the clean up is done"; he then picked "Swap Not an animal for Partly covered"). The phone's "Not an animal" button becomes "Partly covered" (answer `partial`): the mask is kept (a real find) and listed as to fix. phone.to_fix replays answers.jsonl (undo honoured) and lists the partial masks whose row still exists and is not deleted. Clean up shows "N to fix" + a Fix link under the phone block; Fix opens the label review with `?fix=1`, which lists only those stills and opens the first one, where a drawn box queues SAM (existing /labels/add). Dataset leaves out a still while it has a mask to fix. Lead call: the flag clears when the partly covering mask is deleted (draw the box, then × the old mask), so nothing guesses which new mask replaces which. An accepted still is done and leaves the list (QC PR 329). The label review's viewer caption and list show the still's human name as Label does ("2026-12-01 10:00 · BMCAM_000"), never a media id (UI review PR 329). | Nick's own words + his decision card pick. |
| D192 | 2026-12-17 | **Nick, 2026-12-17** ("this very much should still be in the app and I want it back, this is a great deploy UI"). The Deploy walkthrough (D149, PR 293) never reached `main`: it sat on top of the unmerged chain PR 286 (station) → 290 (UI review 2) → 291 → 293, and sprints SI and AN branched from `main` without it, so v2 had no Deploy page (the rail's Deploy opened the old Models list). The chain is merged into v2 here. Where it clashes with AN, AN wins: the rail stays Annotate, Train, Deploy and a project opens on Annotate; v2's Export page (Publish to Nereus) stays; the older v1 pages stay under Advanced (Datasets now shows the chain's merged Create dataset). The rail's Deploy opens /studio/deploy; Train also lights for /studio/models and /studio/new, both listed on Advanced. Lead calls: (1) opening Deploy queues no scoring job (scored_now(queue=False); the Models page still queues one, and a finished training is scored by after_train); (2) the walkthrough takes the Annotate pages' look: crumb, no footer, steps 2-3 end in grey "Models →" / "Install →", Build and Install pink and right-aligned with Test beside Install; no other change to its steps. | Nick's own words; Lead calls listed. |
| D193 | 2026-12-17 | **Nick, 2026-12-17** ("I keep saying yes to the same three ships over and over again ... lump similar masks together so that if I approve one I can approve the whole set"; then "Yes let's try the grid on the remaining, but keep testing in the urchin dataset to find a better solution because those are moving frames") **and Lead calls**. The phone review shows masks that belong together as one **grid card**: small squares (6 across, up to 36 a card), the square tapped last large on top; a tap takes a square out (tap again puts it back); "Yes · N" or "No · N" answers every square still in, in one review action per still. Grouping (`phone.cards`, no model): within one class, a mask joins the group whose newest box it overlaps by IoU ≥ 0.3 on another still (the same object under a fixed camera: "same place"); a mask with no such partner is shown alone, as before (first build: the rest of a class went on one card; Nick, 2026-12-17, on a card of 24 different ships: "These should all get their own check"). Squares taken out are listed in `<project>/phone/taken_out.jsonl` and come back alone right after their card, with all six answers. A card's answers carry a `group` id in answers.jsonl; the phone's Undo takes the whole card back (each still whose newest action is still the card's) and puts its taken-out squares back in. "One by one" sends a whole card to the single page. No swipe on a card. Measured before building, on Nick's own answers: ship project (371 masks, fixed camera) same place = 40 to 51 groups with 9 to 12 of 241 answers differing from their group's most common one; by look (DINOv2 base, Apache-2.0, on the Mac only as an experiment, not in the app) = 14 to 15 at a like number of groups; urchin run (1,307 answers, moving camera) by proposed class = 39 cards and 208 squares to take out, by look no better (182 to 255). **Inside another (Nick, 2026-12-17:** a hull-only mask under a mask of the whole ship, "So this is a partial or duplicate?"; then "Yes it would be helpful to have the tool sort my similar masks so this happens automatically"**):** a mask with at least 80% of its pixels inside a mask of the same class that is at least 1.15 times larger is sorted onto cards of its own, marked "inside another" (`phone.inside`); nothing is removed for him (a small ship in front of a large one would look the same). Ship project: 90 of 371 masks on 58 stills; he had answered Yes to 48 of them one by one. **Partly covered on a card (Nick, 2026-12-18:** a ship card where the captain's deck is outside every mask, "a category like partial mask - try to fix"**):** a card has a third button, "Partly covered · N": the squares still in are kept and listed to fix (D191), in one tap. **The end (Nick, 2026-12-18:** "I should get a nice big green checkmark showing something like All reviewed and then instructions like If you want to adjust partial masks go here"**):** when nothing is left the page shows a large check in the done colour, "All reviewed", and, only when masks are listed to fix, "N to fix · on the Mac: Clean up → Fix" (Lead call: words, not a link, since the app's pages are served on the Mac only and a phone cannot open them). Lead calls: no model in the app for this; cards answer Yes, No or Partly covered; SAM's score does not mark a square (it did not separate his answers: yes 0.74, can't tell 0.64 on average). | Nick's own words; Lead calls listed. **Open:** a better grouping for moving video (Nick asked to keep testing on the urchin set). |
| D194 | 2026-12-17 | **Nick, 2026-12-17** (ship flywheel: "do we have enough masks to train a model that could run on the N6 ... compare that with the Sam and owl performance to my reviews ... track the accuracy of each method to see when the small segmenter overtakes"; "Keep it for now" on YOLOX's Megvii origin; "we are ready to build" on the plan's recommendations, https://claude.ai/artifact/CEfN5ft9dN9MjxHaodYHoi). Round 1: m3 (`yoloxproto-nano-conv`, 256) trained **from scratch** on Dataset s-001 of test_ships_01 (74 fully checked stills, 220 ships), augment standard (no blur or haze: ships are above water), 300 epochs; the trainer's own eval scale. `app/flywheel/m3_review.py` runs it on the round's stills (project ships_r1, CAM_0003 Dec 15-18, 135 stills) and adds each mask that overlaps no SAM mask at IoU >= 0.5 to that still's SAM results, with SAM's fields and prompt, so the phone review shows both methods blind; a mask that overlaps is recorded as a match and scored by the SAM mask's answer. Which method made each mask lives only in `<project>/flywheel/<round>.json` (sam_raw is backed up first). `app/flywheel/score.py`: precision, recall and F1 per method with a 2,000-resample still bootstrap. **Lead calls:** (a) round 1 runs in the e2e copy (data3) beside test_ships_01, where the grid review (PR 332) already serves the phone; it moves to the main data folder once PR 332 merges; (b) model masks below a score threshold are not shown: 0.7 for m2, the F1-best threshold on the model's own 7 held-out test frames (P 0.88, R 0.72; at 0.3 it was P 0.13 and added 1,684 masks, 12 per still), so the round's stills play no part in choosing it; (c) until the missed-ship tap exists (mockup first), recall is against ships either method found. Nick can reverse any of these. **Flywheel page** (`/p/<project>/flywheel`, rail item 04, shown only when `flywheel/ledger.json` exists in the training project; Nick: "keep moving forward using your best judgement on UI (follow our style guide !)"): headline numbers, accuracy chart with x = masks (log), days, version or epoch and metric = F1, precision or recall, OWL+SAM as a dashed flat line, crossing marked in teal; speed table (OWL+SAM from job times, model on the Mac measured, N6/AE3 from the 2026-12-09 bench ms per tile); rounds table. Style guide v2: square markers, in-line labels, row highlight instead of tooltips. | Nick's messages in the project thread, 2026-12-17 9:44-10:34 PM; tests/test_flywheel_m3_review.py, tests/test_flywheel_page.py. |
| D195 | 2026-12-18 | **Nick, 2026-12-18** ("make the ssd unplugged a more visible error since that's likely to happen again", after the :8795 app failed on every page and its errors were written nowhere). `app/web/ssd_guard.py`: when the data folder (or, without one, the settings file) is under /Volumes/<name> and that volume is gone, every page shows one screen, "SSD not connected", naming the volume and the folder, and reloads every 5 s; a POST gets a 503 line. A missing folder off /Volumes stays the existing setup problem. Any error no page handles is written with its traceback to `~/Library/Logs/UrchinDetector/app_errors.log` (on the Mac's own disk: ~/NereusData links into the SSD's image) and shows the error line, the log path and **Restart app**, which starts the process again with the same command (`os.execv`, same pid) unless a job is running. **Lead calls:** (a) the log path; (b) Restart refuses while a job runs; (c) the replugged-but-stale case is not detected up front (exFAT may keep the same device number), it is caught by the error page. | tests/test_ssd_guard.py; checked in the browser pane (SSD screen) and a real Restart on :8797 (fresh start, port reused). |
| D196 | 2026-12-18 | **Nick, 2026-12-18** ("can we crack on with the next flywheel training then image annotating?"; "then we can try to get round 3 automated?"). One growing training project per flywheel (test_ships_01 for ships): `app/flywheel/merge.py` folds a reviewed round's kept stills into it (pictures, SAM results incl. the model's reviewed masks, OWL boxes, review rows, phone answers so Partly covered masks stay on its fix list); refuses a clash, other classes or a second merge. `app/flywheel/threshold.py`: the F1-best score threshold on the model's own test stills (D194 b, now computed each round). `app/flywheel/round.py`: one round end to end through the app's own forms and jobs (batch import, OWL+SAM, Create dataset, train from scratch 1000 epochs, evaluate, threshold, model masks into the batch blind, ledger, phone token), restartable; status in `<training project>/flywheel/<round>.status`. **Lead calls:** (a) round 2's batch is CAM_0003 Dec 8-12 (126 stills): Dec 18 had only ~15 new stills; (b) all of a round's stills are merged, the ones to fix stay out of Create dataset until fixed; (c) round 1 was merged with 610 of 615 answers. **Partly covered model masks** (Nick, 2026-12-18: "take the partials and re-run through sam and owl if they came from the small model, then pass them back to me for fixes"; then "is that a waste of compute?"): `app/flywheel/refix.py` prompts SAM 3 (the app's Add a missed object job) with the existing OWL box that covers the mask most (no OWL re-run), else the mask's box grown 10 % each side and 40 % up; Lead call (d): 42 of 54 sat on a ship SAM already had a kept mask for, so the partial and SAM's new copy were taken out (mask_review deleted); 45 stills stay on the Fix list. **QE on PR 333 fixes:** m3_review keeps the file's `next_mask_id` and sets class_id, reviewed, from_older_settings (170 masks in ships_r1 and test_ships_01 repaired, backed up first); round.py ends on every finished state and opens the Models page if no score is queued; the page reads `ended`; the error log moved to ~/Library/Logs/UrchinDetector (off the SSD) and the error page shows even when it cannot be written. | tests/test_flywheel_merge.py, test_flywheel_m3_review.py, test_ssd_guard.py |
| D197 | 2026-12-18 | **Nick, 2026-12-18** ("Let's do training rounds please"): the Flywheel page is called **Training rounds** wherever a person reads it (rail item 04, page title, crumb, heading); the URL `/p/<project>/flywheel` and the code names stay. Also: `round.py` submits Create dataset again when the last one was cancelled or failed; `app/flywheel/auto.py` waits for a batch's phone review to finish, then scores it, merges it and starts the next round (Lead call e: round 3 = CAM_0003 Dec 1-7). **QE on PR 334:** auto.py counts what the phone shows (`phone.queue` over `review_view.label_stills`, so masks drawn by hand never hold a round up); refix's new masks move into their class's SAM unit unreviewed (`refix adopt`, 12 moved, sam_raw backed up first) so they reach the phone, and `refix settle` (run by auto.py before each round) takes out the old partly covered mask after a Yes; refix refuses a second run; merge applies a round's undos before copying its answers. | tests/test_flywheel_page.py, test_flywheel_merge.py |
| D198 | 2026-12-20 | **Nick, 2026-12-20** ("a mobile version of the clean up screen so I can review the partials I flag and fix them"; "shows a slightly larger area than the original mask ... zoom in and out and pan"; "draw the new bounding boxes all together, hit run, and then review the results as a batch"): the phone server gets `/m/<token>/fix` (app/annotate/phone_fix.py, phone_fix.html) over `phone.to_fix`: a box per mask, Run (one `sam_add` job per still through the app's JobControl), the new masks as one card; Yes deletes the partly covered mask, so Dataset takes the still again; a tapped-out one is drawn again. **Lead calls:** the picture opens at twice the mask's box and zooms out to eight times; boxes and jobs live in `<project>/phone/fix.json`; a mask with no type yet (urchins) asks for one; with no JobControl the end page still points to the Mac. **QE on PR 335:** the review's Undo also checks the kind of action (Partly covered keeps, Fix deletes, on the same mask), so it never takes a fix back; a box is kept when SAM finds nothing or its mask is tapped out; large ships get a second, finer picture at the opening zoom. | tests/test_annotate_cleanup.py |
| D199 | 2026-12-20 | **Nick, 2026-12-20** ("add support for me to add the crop to the source images on mobile too, since that should cut down compute"; the mockup: "The crop mock looks good"): one crop per camera, set at `/m/<token>/area` (phone_area.html), kept in `<data>/crops.json` by customer and camera id (app/annotate/crops.py). OWL and SAM get only the crop; boxes and masks stay in whole-picture pixels, stills stay whole. Each result says the crop it came from. **Lead calls:** a smaller crop never makes results stale, a larger one does; SAM gets at least a full tile round a low crop (its processor squeezes to a square) and masks centred outside the crop are dropped; a crop counts back from the newest still to the first one with a mask outside it (QE PR 336), and the first one offered holds the masks of the 40 newest stills plus 5 %, since a camera is turned and moved (CAM_0003: urchins in staging_pub_02; ships at 0.27-0.31 of the height until Dec 12, 0.59-0.65 since); stills before it are looked at whole; only stills Import fetched have a camera; the small model and Add a missed object still see the whole picture. | tests/test_annotate_crops.py |
| D200 | 2026-12-20 | **Nick, 2026-12-19** ("images from the 12th and later. And doing every three days for a new epoch"): `app/flywheel/auto.py` is one loop per training project and camera that reads where it is from the ledger, merged.json and the stills' capture times: score the newest round when its phone review is done, wait until the next three days are complete (UTC days, from the day of the newest training still), merge, run the next round. `round.py` leaves stills already in training out of a batch before OWL + SAM. **Lead calls:** the merge waits until the next round is due and until the boxes drawn on the batch's fix page are checked, so fixes made there are not lost; days with no new still are skipped (flywheel/skipped.json) and the next ones start where they ended (QE PR 337); a batch project is named by its last day (ships_r4_1222). | tests/test_flywheel_merge.py |
| D201 | 2026-12-21 | **Nick, 2026-12-20/21** ("keep it simple and optimize for mobile screens. The mask reviews are a good ui"; on the mockups: "Looks great please make this happen ... and don't break anything about the desktop app"; on the review: assign another class "from this screen ... Don't make the user navigate to a new screen"): a phone app of every step. The phone server (port 8941, LAN + Tailscale only) serves `/a/<app token>/<path>`: it checks the token and an allowlist (app/web/mobile.py `ALLOWED`), then hands the request in-process to the main app as if from 127.0.0.1 with `x-urchin-mobile`/`x-urchin-base`; redirects are rewritten under the prefix. `mobile.Templates` renders `templates/m/<name>` for those requests only, so laptop pages are untouched. Phone review: an always-on "It is a" class row (one tap) and, on a card, "N tapped · change to" class chips (`phone.class_card`, one Undo). **Lead calls:** the phone server starts with the app and never idles out (the phone app must work away from the laptop); the app token is kept in `<data>/phone_app_token` (0600) and the links + QR are in a "Phone" fold on Jobs; Train is two pages on the phone (Train new, Models) and hardware is picked at Deploy, as on the laptop; photos from the phone go to `<project>/uploads/phone-<time>/` then in like Add folder (HEIC via sips); laptop only: slicing videos from local paths, Advanced pages, the zoom box editor, Train's compare fold; the review page's "App" link comes back from where the phone came from (referrer, per tab). **QE on PR 338:** Dataset's "Train →" opens the studio's Train new on the phone; with no project open the tabs link to the project list; a test crawls every phone page and fails on any link, form or script URL off the allowlist. | tests/test_mobile_app.py |
| D202 | 2026-12-20 | **Nick, 2026-12-20** (urchin cards test page: "This says 36 urchin for review but I don't see that many. Is this a UI error?") **and a Lead call.** A grid card of 36 squares showed 24 on his phone; the other 12 sat below the fold in a grid that scrolled with nothing to show it, and the card's button answered all 36. The app's phone review (D193) had the same fault. Now the page keeps only the squares that fit in the grid's height (whole rows of six) and stops the grid scrolling; the squares cut are taken out of the form, so they are not answered and come on the next card; the count beside the class and on the buttons is the number shown. Without JavaScript the grid still scrolls and holds every square. On the urchin test page 220 answers that may have been given unseen were put back in his queue (the coordinator's call under Nick's standing go; a backup was made first). **Lead call (QE on PR 338):** the card's "N tapped · change to" class row keeps its height while hidden (visibility), so the first tap never shrinks the grid under squares the answer still counts; the fit is counted again on a turn or resize, and squares that no longer fit are hidden and not sent. **Coordinator call (QE on PR 338):** on a grid card the close-up and its still (the wider view) sit side by side at about 15 % of the screen height, so 3 rows of squares fit on an iPhone 13. | Nick's question; Lead call on the fix. |
| D203 | 2026-12-21 | **Nick, 2026-12-21** (phone test: "there should be a crop option before you label ... one at a time or apply the same crop to many images"; "the part of picture not saved to get a slight grey color"; "no way to navigate away from the crop without hitting back button, so I'm not sure it got saved"; "when you show the review images it should show the crop, with a small option to show full image (partially greyed out)"; "I just want to try to train a model with the existing data sets combined"). **Crop:** the phone app gets a Crop step between Review and Label (`/p/<name>/annotate/crop`, phone only; the laptop's URL goes to Label and its strip keeps five steps): the still with the D199 board, the part left out greyed, This still / All N stills, Whole picture / Save crop, ‹ › to the stills before and after, "✓ Saved" on the page, Label → next. A still's own crop lives in `<project>/crops.json` and wins over its camera's (D199); OWL, SAM and the stale check read both through `crops.for_files`. Phone Review shows cropped stills cropped, with a "Full picture" box (whole, the rest greyed, `crops.picture`, cached in `<project>/cache/crop_pictures/`). The D199 camera crop page greys the left-out part too. **Combine (app/datasets/combine.py):** Train on the phone lists every dataset with an ID in the data folder (Train showed "No dataset yet": it listed only the open project's own, while Dataset lists the whole data folder's) and takes one or more ticked; several are frozen into a new version of the project holding the newest, with the next ID and the name "s-001 + s-002 + ...": a still in more than one (same picture by content hash) is taken once, from the newest, with its labels and split; same-named different pictures are kept apart by the dataset ID in front; other classes or outside data are refused; the same combination again reuses its version. Models go into that project; the phone then opens its Models. **Lead calls:** the newest dataset's split wins for a shared still (its test stills stay test); the laptop's Train is unchanged. **QC on PR 340:** a site and dive date group keeps one split, the newest dataset's that holds it, so one dive never lands in train and valid at once; a dataset split by time keeps each still's own split, and the combined set is then marked split by time and carries that dataset's "scores may read high" warning (QC follow-up). | tests/test_datasets_combine.py, tests/test_mobile_app.py |
| D204 | 2026-12-21 | **Nick, 2026-12-21** ("I made the crop now before Label, that is good. But then I open label I expected to only see the cropped image. But instead I see the whole image?"). Phone Label shows only the still's crop (its own or its camera's, `crops.for_files`): the picture (plain or with masks) is placed in a box the crop's shape, so OWL's boxes (whole-picture fractions) stay in place, and boxes centred outside the crop are not shown or counted (left from a run before the crop). A small "Full picture" box beside the still count shows it whole with the rest greyed and the crop outlined; the choice is kept while going still to still. Checked: batch and single-still OWL (`owl_stills.todo` re-runs a still whose saved crop no longer matches, the worker looks only inside the crop) and SAM (`sam/worker.py`) already read per-still crops through `crops.for_files`. Later phone steps show no whole still (Review already shows the crop; Clean up shows mask close-ups). **Lead call (QC on PR 342):** all of this is phone only (`mobile.is_mobile`); the laptop's Label is unchanged, boxes outside the crop included. | tests/test_mobile_app.py |
| D205 | 2026-12-21 | **Nick, 2026-12-21** ("another navigation aid would be adding a back arrow with a label at the bottom left to help get back to the previous screen. This is a good thing for mobile and desktop actually"). Every Annotate step but Add media has a grey "← <step before>" button at the bottom left, opposite the next-step button, on the phone (`m/_annotate.html`, Crop counted: Label goes back to Crop, Crop to Review) and the laptop (`annotate_base.html`: Label goes back to Review). Deploy's walkthrough (QC on PR 343) gets the same button on steps 2 to 4 ("← Hardware", "← Model types", "← Models on the board" / "← Models" on the phone), the same link as that step's Change (device, types and ticks kept); it only navigates. **Lead call:** Train (Train new, Models) and Jobs are not a line of steps and get none. | tests/test_mobile_app.py, tests/test_annotate_*.py |
| D206 | 2026-12-22 | **Nick, 2026-12-22** ("why can't I navigate to this data set within the app myself?", "Yes please migrate it", "This should be a RF-DETR Reef Check project"). The urchin review set (8,372 masks on 1,662 stills of 29 videos) moves from its test page into the app as a normal project, and the page's look-alike cards move into the phone review. `app/annotate/guess.py`: a project that holds fingerprints (`phone/fingerprints.npy`, `.json`: one DINOv2 vector per mask with the id of SAM's class, made outside the app; an answer whose class was since removed has no vote, a renamed one follows its id, QC on PR 344) gets its cards by the answer the 15 closest answered masks got, surest first, guesses under 60 % one at a time at the end; a project without them keeps D193's cards by place. The card asks about the guess ("urchin? 24 · 94% sure"), which may differ from SAM's class: Yes then sets the class, one review action per still, and Undo takes the card back whole. No reads "Not an animal", as on the test page. With no square tapped the "change to" row answers the whole card. **Lead calls:** no guess cards when classes share a SAM group (a guess cannot name the urchin type); the app does not make fingerprints, so masks added later come after the guess cards, by place; nothing is accepted without a person; "inside another" is not worked out for these projects (it took 16 s on the first page of this set); the stills of the next two cards are read ahead in the background, because a card of a moving camera spans up to 36 stills. | Nick's request; urchin cards test page (2026-12-17); tests/test_annotate_cleanup.py |
| D207 | 2026-12-23 | **Nick, 2026-12-23** ("I'm making the same correction on many of the similar ships ... I'm repeating the same fix 30 times"; "does it update as I make new selections"): on the phone fix page, a mask still to draw opens with a suggested box: his box on the most similar partly covered mask (overlap of the two partly covered masks' boxes ≥ 0.3), widened to cover this mask. It is worked out again on every page load from every box he has drawn (`phone/fix.json` "drawn", kept after the check), so each new box improves the masks still to come. **Use all · N** takes every suggestion at once as one Undo step. **Lead calls:** a box he placed himself is never replaced by a suggestion; a box taken through Use all never suggests others (no copying of copies); a mask with no type yet is left to draw; Use all keeps the box on screen when he moved it, and counts only suggestions SAM accepts (QC PR 345); a box the stopgap of 2026-12-23 wrote (`suggested_from`) counts as a suggestion, not as his; nothing reaches SAM before Run and the new masks are still checked. Measured on round 4: for 83 of his 90 boxes a similar mask existed, and 69 of those suggestions were within IoU 0.7 of the box he drew (median 0.83). This is copying from the nearest example, not a trained model. | tests/test_annotate_cleanup.py |
| D208 | 2026-12-23 | **Nick, 2026-12-23** ("I do not see a status bar or time estimate to complete"; "Can SAM not just work on the bounding boxes ... That seems inefficient"): SAM already looks only at a square around each box (1008 px or twice the box, D46). The waste was loading: the phone fix run queued one "Add a missed object" job per still, and each job spent about 12 s starting the worker and loading SAM 3 for about 1.4 s of work per box (job 179). Now `phone_fix.run` queues one job for every box of the run (`label.add_params_many`, each item names its own still), so SAM loads once: tonight's run of 247 boxes on 71 stills would take about 7 min instead of 22. Checked on a copy: 17 of tonight's boxes on 6 stills in one job gave the same masks (pixel IoU 1.0 for all 17). The SAM step of the fix page shows done / total boxes, a bar and the time left the job bar uses (the runner's rolling estimate, the same "minutes" words). **Lead call:** the laptop's own Add a missed object stays one job per still, with its 50-prompt limit. **QC on PR 346:** because one job holds every box, one bad still or a stop must not cost Nick his boxes. The worker treats a still it cannot open (or whose file is gone; `build_add_job` no longer refuses the job for it) as a miss of that still's boxes, with a warning naming the still, and carries on. If SAM fails on a box, the rest of that still is skipped with a warning. On the phone, a box the run never reached (cancelled, error, interrupted by an app quit, or on a still SAM failed on) goes back to "boxed" with his box and type, so one Run takes them all again. Running them again ends an interrupted run, so Resume on the laptop cannot add them twice. A still that cannot be opened goes back to draw with "Still could not be opened". The time per box now includes opening its still, and the bar says "finishing" once every box is done. | tests/test_add_object.py, tests/test_annotate_cleanup.py |
| D209 | 2026-12-09 | **Nick, 2026-12-09 2:43 PM PST** (project thread, relayed with his message attached: "yes lets test is all: a. use the COCO weights for everything, run on my urchin data set; b. use from scratch, train through Urchinbot then my data set …; c use from scratch, train through Urchinbot then score"): reverses D62 for YOLOX. Train (all settings) offers a third start, **published**: YOLOX-Nano and YOLOX-Tiny COCO weights (Megvii release 0.1.1rc0; `starting.PUBLISHED`, pinned by size and sha256). The file lives in the data folder at `weights/published/<file>` (never in git); a run refuses a missing or different file, or another size, before any work. Every tensor of the same name and shape loads except the 80-class score layer; our plain first layer (3 input channels, not Focus's 12) and the yoloxproto mask branch start fresh, and a ReLU6 model takes weights trained with SiLU. The run records the name, sha256 and what loaded. The weights' licence is still not stated by Megvii (THIRD_PARTY_LICENSES): the record says so. **Lead call:** the app does not download them; the Train page says where to put a missing file. | Nick's message; tests/test_yolox_trainer.py, test_outside_data.py, test_train_page.py. |
| D210 | 2026-12-09 | **Nick, 2026-12-09** (project thread, relayed with his message attached: "after this is done, please then run YOLOX-S so we can really see how good it is, and what it's size would be for the N6"). YOLOX-S joins Train (all settings) as a detector (`yolox-s-conv`, 256 px only), with a published start from Megvii's COCO `yolox_s.pth` (the local copy ~/nereus_ml/weights/yolox_s_coco.pth, 72,089,125 B = the release's size; sha256 pinned from that copy, f55ded71…). Proven before it went in (standing rule): trained outside the app with the same trainer (300 epochs, Dataset 001 v1, start COCO, 450 of 462 tensors loaded), AP50 0.877 on Nick's fixed 13 test labels; built for the N6 by the app's convert worker (9,208,480 B, 96 of 98 epochs on the NPU, 2 hybrid; 20.8 of 24 MB with OpenMV's files); N6 Test run (rig_backup/2026-12-09_yoloxs, QE-reviewed card v2): 50.6 ms per tile, board AP50 0.868 vs laptop int8 0.867 on the 10 bench frames, 156 of 157 boxes matched, board put back. Not offered: yoloxproto-S (Lead call: unproven), AE3 (9.2 MB > its 4.09 MB heap), P2. | Lead call within Nick's ask |
| D211 | 2026-12-29 | **Nick, 2026-12-29** ("my urchin training should have all three sizes as options for training ... start them off on pretrained weights if we can"). Train new has a Size line for object detection: Nano (YOLOX-Nano ReLU6), Tiny, Small (YOLOX-S), one or more; each ticked size is one train job, one after the other. On the laptop page and the phone page; a form without the line (an old page still open) trains Nano as before. The start stays automatic (this project's best model of the type, else the newest Urchinbot model that fits, else the size's COCO weights if their file is in the data folder, else scratch). Restart trains the stopped run's own size. **Lead calls:** Nano is ticked by default, as the only size verified on both cameras; Nano is the ReLU6 one, whose 8-bit build keeps its accuracy (D118); PR 292 (D209, D210; it was never merged to v2) is taken over with its decisions renumbered, because v2 used D147 and D148 for others; a model pre-trained here that itself started from listed published weights (COCO) may be a start, and its licence line is carried along. | tests/test_studio_train.py, tests/test_outside_data.py |
| D212 | 2026-12-29 | **Lead call** (a gap that blocked training on Nick's phone answers): a frame of a dataset version may name `partial_classes`: every label of the class is right, but some of its animals have no label. Its boxes are targets, and the frame is trained with the boxes-only frames of D66, so it never teaches "nothing here"; it never counts for validation or a test. Why: on stills whose masks are all answered, urchins SAM never found have no mask to answer (one Mendocino still has about 50 of several hundred urchins labeled), and Create dataset (D189) calls such a still fully checked. Nothing in the app writes `partial_classes` yet: the 2026-12-29 set was put together by a script outside the app. | tests/test_dataset_loaders.py |
