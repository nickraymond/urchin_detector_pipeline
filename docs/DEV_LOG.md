# DEV_LOG.md — Session Log

*Newest entries on top. One entry per working session. Short: what changed,
what broke, what's next.*

---

## 2027-01-01 — Urchins — After D270 and D271: lines, scores and Pause (D272)
**Branch:** claude/project-thread-qz8ydk
**Done:** what QC noted on PR 400: Compare gives runs of one size a line each when one factor and each still's height scaled them; every one of several trainings in a row is scored without opening Models; Pause on Advanced › Train acts on the run that trains.
**Next:** live after the trainings on s-007.

## 2027-01-01 — Urchins — YOLOX scored fairly on stills of another size, and trained beside a paused run (D270, D271)
**Branch:** claude/project-thread-u2pd3l
**Done:** before the three YOLOX segmenters train on RF-DETR's dataset (s-007): they are validated and scored by each still's own height there, as RF-DETR is. Other datasets keep one factor. A paused training no longer blocks a new one, and Advanced › Train lines runs up (D271).
**Broke/surprised us:** found before any run: one factor from the large Train stills would have shown them the Test animals at under half the size they learn.
**Next:** Nano, Tiny and Small on s-007 from COCO weights, next to RF-DETR Large on Compare; the board test for such a model.

## 2027-01-01 — Urchins — Compare after its first try on the real runs (D269)
**Branch:** claude/project-thread-qz8ydk
**Done:** on the Mac all ship rounds and the urchin segmenters were scored by one press, without a failure. Fixed from that try: Compare opens on the type that has scored runs (RF-DETR-Reef-Check opened on an empty Detection page), close marks of one day stand side by side, and no Name column when no run has a name.
**Next:** outlines for the golden set.

## 2027-01-01 — Urchins — Compare over the runs, one test set at a time (D269)
**Branch:** claude/project-thread-qz8ydk
**Done:** the page Nick approved, laptop and phone: RF-DETR and the segmenters are on it, and a press scores the earlier runs on the picked test set, unless they learned from it. Segmenters get a golden score by their boxes.
**Broke/surprised us:** the N6 chart printed "Small" over a line once Tiny scored higher than Small; a name now stands clear of a line that goes up.
**Next:** on the Mac, "Score" for the ship rounds and for the urchin segmenters on the golden set; outlines for the golden set, so masks can be scored there too.

## 2027-01-01 — Urchins — First Large run in the app: the time it takes, and its start by class name (D268)
**Branch:** claude/project-thread-qz8ydk
**Done:** the short run on the Mac worked (2.3 s a step, 8.2 GB, Pause and Resume at the same step, no errors). Fixed: Train new's 46 h (it is about 10), the time left that did not spread the validations, and the score layers lost when a run starts from a model with the same classes in another order.
**Next:** whether to do a full run (Nick). The short run began without m1's score layers, so a full one starts new, not by Resume.

## 2027-01-01 — Urchins — Results: only approved masks are the person's labels (D267)
**Branch:** claude/project-thread-qz8ydk
**Done:** masks nobody answered were counted as labels, in agreed, missed and other class. They are left out now with the finds on them, until somebody answers them. Results without answers are made again with the finds kept; answered ones stay.
**Next:** live with D266, Results made again on the Mac and compared with the run's own list (342 agreed, 98 missed, 111 extra, 5 other class, 41 on open places); the first run on the Mac's GPU.

## 2027-01-01 — Urchins — RF-DETR in the app: validated and scored by each still's height (D266)
**Branch:** claude/project-thread-qz8ydk
**Done:** before the first run on the Mac: a model that runs on a computer no longer has one factor for stills of all sizes. s-007's Train stills are 2988 and 2160 px high, its Test stills 960 px.
**Next:** PR with D265 live, Results made again; the first run on the Mac's GPU; which earlier scores were made on stills of several sizes.

## 2027-01-01 — Urchins — After the import: Results at the right size, Models fits its window, the imported model's date
**Branch:** claude/project-thread-qz8ydk
**Done:** the run of 2026-12-31 is in the app on the Mac (s-007, m1-rfdetr-seg-large-504-c4). Found there and fixed:
- Results looked at every Validate still with the one factor worked out from the Test stills (960 px high), so the stills of 2160 and 2988 px were shown to the model 2.25 and 3.1 times larger than it learned (D265). Each still has its own factor now, also for the model already imported; what was made before is not shown. The time beside Make results counts the real tiles.
- Models was 1240 px wide in a 1024 px window: the dataset table's columns have a least width, and with four classes they do not fit beside the rail. They are narrower there now, and the models' tables fold long words instead of widening the page.
- The imported model shows the day its last round ended, from its own rounds. One browser test is skipped without node like its neighbors. Groups / One at a time stay on one line beside a long still name.
**Broke/surprised us:** the Test score was right (all its stills have one size), so the score could not show the fault. The 1024 px check had two classes and short texts only.
**Next:** Results made again on the Mac and compared with the run's own list (342 agreed, 98 missed, 111 extra, 5 other class); the one factor of models trained here on stills of several sizes; a first run on the Mac's GPU.

## 2027-01-01 — Urchins — Import: plain weights with their own scores (D258)
**Branch:** claude/project-thread-qz8ydk
**Done:** the Mac's run ended with stage 2's plain weights as the best. The import took the right weights already, but wrote the averaged weights' scores beside them; each stage now shows the scores of the weights that won it. Tried on files made by rfdetr 1.9.4's own trainer (RF-DETR-Seg Large, two rounds on made-up pictures, CPU): same size as the Mac's files, and best.pt equals the plain weights exactly.
**Next:** the app's restart, the import on the Mac, a first run on the Mac's GPU.

## 2027-01-01 — Urchins — Five finds from QC's walk through the new pages
**Branch:** claude/project-thread-qz8ydk
**Done:** a button's address reloaded on the laptop opens the page it is on (Results' buttons their own model's page, any other the nearest page above), never "Method Not Allowed"; on the phone, One at a time has the answers right under the still, the list under them, and the page stays where it was from answer to answer; numbers on one animal found twice stand side by side; Models fits a 1024 px window; a refused Train keeps the picks.
**Next:** the app's restart with PRs 387 to this one, after the Mac's training; the run of 2026-12-31 brought in; Compare.

## 2027-01-01 — Urchins — Results: where a model and the labels disagree (D264)
**Branch:** claude/project-thread-qz8ydk
**Done:** the page Nick approved, laptop and phone: map with filters, a box per dot, review in groups or one still at a time, opened from each trained model on Models. Also from QC on PR 390: a plot label no longer covers a number of the time axis, and the phone's Train new has "Models →" without a dataset.
From walking the whole workflow: a job's log is a page with the menu and a way back (it was bare text), link buttons are square on every page, and Recall no longer touches Dataset in Models' tables.
**Broke/surprised us:** `data-live` on the laptop is fetched as an address by live.js, so the page's own parts are `data-part`.
**Next:** the whole workflow walked start to finish; the run of 2026-12-31 brought in; then Compare.

## 2027-01-01 — Urchins — Accuracy and speed plot on Models; Train opens Train new (D262, D263)
**Branch:** claude/project-thread-qz8ydk
**Done:** the plot Nick approved, laptop and phone, from the scores and times each evaluation already keeps; it appears by itself when a model is scored.
**Broke/surprised us:** with all 15 sizes the phone's labels covered each other, so a label takes a free place beside its point, line ends first, or is left out.
**Also (QC on PR 389):** the laptop's menu opened the old Train page, which led nowhere near Models; Train opens Train new everywhere now (D263).
**Next:** the review of where the model disagrees; then Compare.

## 2027-01-01 — Urchins — Train new by type, architecture and size; every Apache RF-DETR size (D259 to D261)
**Branch:** claude/project-thread-qz8ydk
**Done:** the layout Nick asked for (laptop and phone), ten RF-DETR sizes with their published weights, the datasets as a summary above the models, and one dataset per training on the phone too (D260). Each size went through one real step with its real file on the CPU.
**Broke/surprised us:** the run per size found four segmentation sizes refused, because their input is a multiple of 24 or 12 and the shared trainer wanted 32; the made-up 96 px test could not see it, so a test now builds every size at its own input. Three weight files carry a settings object that torch's safe loader refuses without a named allowance.
**Nick (2027-01-01, on the pictures):** approved, with the phone's headers made the same: every group's header row is grey (datasets and model types on Models, Deploy, Review's sources), now in the style guide; column headers all 11 px.
**QC found:** after the browser's Back, Train new showed the other tab's sizes and a dead Train button, because the browser fills the form in after the page's script ran; it now looks again on `pageshow`, with a browser test. Two tests still expected only Large.
**Next:** QC, then the import and the first run on the Mac's GPU.

## 2027-01-01 — Urchins — Large on the Train page, datasets on Models, and the script run brought in (D257, D258)
**Branch:** claude/project-thread-qz8ydk
**Done:** the size on Train new, the dataset table on Models (laptop and phone), and the command that makes the run of 2026-12-31 a dataset and a model. A real Large run went through a test copy of the app: trained from the published weights, scored by itself, listed.
**Broke/surprised us:** a page asked for with only one of the two phone headers is the laptop's page, so a phone test needs both.
**Next:** run the command on the Mac when the training is over; the app's own Large run on the Mac's GPU.

## 2027-01-01 — Urchins — A way back on every page, and Review of one class (D253, D254)
**Branch:** claude/project-thread-5x5i0j
**Done:** the back button bottom left on every page, phone and laptop; the review shows what is left and is one press from Clean up's numbers; each class row on Clean up opens Review for that class alone. Tried in a browser on a made-up project of 2,000 masks.
**Broke/surprised us:** the review's own link may not name the phone app's link, so it needed its own page with Clean up's numbers; the saved groups must be made from the whole queue, or a review of one class throws the others' groups away.
**QC found:** saving a crop on the phone crashed (a lost import); the button covered Undo on Add missing and the answers on a small laptop; Undo after a change of class showed another card; a mask of a renamed class refused every class. All fixed, each with a test.
**Next:** live with the coordinator's next restart.

## 2027-01-01 — Urchins — RF-DETR Large trains as a normal model type (D255, D256)
**Branch:** claude/project-thread-qz8ydk
**Done:** its trainer, tool environment, published weights, scoring, early end, and the dataset's breakdown in every model's recipe. One short run with the real weights on the CPU learned.
**Broke/surprised us:** the evaluate code needs OpenCV, so the tool environment has the app's version of it. The weights file holds 300 queries per group where the network uses 200.
**Next:** the same run on the Mac's GPU once it is free; "Large" on the Train page and the breakdown on Models (pictures to Nick first); the script run of 2026-12-31 imported as a model.

## 2026-12-31 — Urchins — The phone's review sends a lost answer again (D252)
**Branch:** claude/project-thread-u2pd3l
**Done:** an answer stays on screen until it is saved and is sent again by itself; reloading a button's address goes back to its page; opening a project no longer waits for a writer. Tried in a browser with requests cut before and after the Mac got them, and with a reload in between.
**Broke/surprised us:** the Mac slept in short naps although an app held off idle sleep: in the screen-off "dark wake" state that hold does not count. Awake (Caffeine) and on home wifi, 407 review actions came through in 15 minutes.
**QC found:** four copies of one answer at the same moment were saved double, and Undo then gave nothing back. One lock per project now, with tests that send copies at once.
**Next:** live in a pause of Nick's review (one restart).

## 2026-12-31 — Urchins — The class map on Clean up and Dataset (D251)
**Branch:** claude/project-thread-5x5i0j
**Done:** a dot per mask in its class's color, phone and laptop; tap = the mask, Edit with the review's answers, Undo, Review group; tried in a browser on a made-up project of 2,000 masks.
**Broke/surprised us:** Edit's buttons showed at once on the laptop (a style beat `hidden`); a browser test holds that now.
**Next:** the map job once on a copy of the Reef Check project (time it, look at it); then live after Nick's review.

## 2026-12-31 — Urchins — Review asks in groups that look alike (D250)
**Branch:** claude/project-thread-5x5i0j
**Done:** the DINOv2 job, the groups on phone and laptop, one shared set of answers for every review screen, look-alikes moved out of Suggested, unclear masks no longer trained on as background; every screen looked at in a browser with a made-up project.
**Broke/surprised us:** the real weights can't be loaded here, so the model step ran only with an untrained DINOv2; two job control tests fail in this container on main too (a killed worker is gone at once).
**Measured on the Mac:** guesses 93.7 % right from other videos; suggested masks now move at 0.6, not 0.8; Can't tell and Several merged are never guessed.
**QC found:** a move made after an answer blocked its Undo, or half of a group's; Enter on a square pressed a class when there was no big button. Both fixed.
**Real run (a copy of the Reef Check project, Mac):** 18,421 masks in 225 s, no approved mask changed, 459 of 9,711 suggested masks moved, 360 groups.
**Next:** the class map on Clean up and Dataset, with Edit.

## 2026-12-31 — Urchins — Tiny and Small are offered for the BM camera (D249)
**Branch:** claude/project-thread-hug7aa
**Done:** Deploy's limits for the camera are 12,582,912 bytes and 80 parts; the Package step says which Pi module software and camera firmware a large model needs. The packer copy stays.
**Broke/surprised us:** nothing.
**Next:** one Tiny package made in the test copy on the Mac; the first upload only after the camera's project is told.

## 2026-12-30 — Urchins — Deploy stays open during a build or install (D248)
**Branch:** claude/project-thread-hug7aa
**Done:** step 4 is swapped in place like the Models list, phone and laptop; checked in a browser with a made-up build and the fake board.
**Broke/surprised us:** while a build ran, step 3 loaded itself again every 5 s too and lost ticks not sent yet.
**Next:** live with the next restart.

## 2026-12-30 — Urchins — The Models list: open over Save too, and a full row fits (D247)
**Branch:** claude/project-thread-hug7aa
**Done:** QC's notes on PR 381: open parts stay over Save, Pause, Resume and Cancel; an unsaved name no longer stops the numbers; an answer that never comes is given up after 15 s; a full row fits a 1280 px window.
**Broke/surprised us:** the cut-off buttons are older than PR 381: a row with date, scores and two devices was 63 px too wide.
**Next:** the same for Deploy (D248).

## 2026-12-30 — Urchins — The Models list stays open while a model trains (D247)
**Branch:** claude/project-thread-hug7aa
**Done:** the list is swapped in place every 5 s instead of loading the page again; seen failing before and passing after in a browser with a training running.
**Broke/surprised us:** the phone page closed every type but the first at each reload.
**Next:** live after Nick's three segmenters have finished.

## 2026-12-30 — Urchins — Tiny trains on the Apple GPU: the GPU check was a false alarm (D246)
**Branch:** claude/project-thread-u2pd3l
**Done:** the check tries four more batches when its first one disagrees a little; a wild difference or a NaN in any layer goes to the CPU at once.
**Broke/surprised us:** the "GPU fault" was one near tie in a max-pooling, decided by rounding.
**Next:** Nano and Tiny on d-004.

## 2026-12-30 — Urchins — The Dataset page says why Create failed (D245)
**Branch:** claude/project-thread-hug7aa
**Done:** the reason stands on the page, laptop and phone, until the project's next job; the phone's Jobs shows it too.
**Broke/surprised us:** nothing.
**Next:** the South Wreck stills, live.

## 2026-12-30 — Urchins — Ignored areas on video, and models scored on a corrected dataset (D243, D245)
**Branch:** claude/project-thread-hug7aa
**Done:** an ID inside an area the still leaves out is neither found nor wrong; `around.METHOD` is 2. Optimize scores the models one has on a next version when its Train stayed the same (D245).
**Broke/surprised us:** a large dark area can't be followed, and hid the animals beside it from the count.
Checked again on the 7 hand-counted clips: the counts are the same as before, with the places nobody could name left out (after a recording found 73.6 %, wrong 13.8 %; full count 73.0 and 13.7).
**Next:** the same real dives counted the old and the new way on the Mac.

## 2026-12-30 — Urchins — Corrected stills make the dataset's next version (D244)
**Branch:** claude/project-thread-hug7aa
**Done:** Dataset opens on "Next version of d-004" when the project's stills belong to it; Create writes d-005 beside it. The whole way clicked through at phone size: draw, check, Dataset, Create, Train.
**Broke/surprised us:** a box SAM can't outline sent the person back to the same still for ever; now once.
**Next:** the 10 South Wreck stills, live.

## 2026-12-30 — Urchins — Missing animals are drawn on the phone (D242)
**Branch:** claude/project-thread-hug7aa
**Done:** "Add missing" on the phone's Clean up: boxes for SAM, undo, next still, and "Ignore area" for areas nobody can label. Tested with real touches in Chromium at phone size.
**Broke/surprised us:** nothing.
**Next:** Optimize's video counting leaves the same areas out; then the 10 South Wreck stills.

## 2026-12-30 — Urchins — The camera's new packer, and no live speed over 5 a second (D241)
**Branch:** claude/project-thread-hug7aa
**Done:** the packer copy is at 1e683d9 (five files); size limits and our 5 looks a second stay. A run that goes on after an update also makes its finished results again (QC on PR 375).
**Broke/surprised us:** Optimize showed up to ~8.9 detections a second live for a Nano with 2 windows; the camera makes about 3 to 5.
**Next:** raise the limits when the camera has its large model area and the dashboard takes 80 files.

## 2026-12-30 — Urchins — Optimize counts again when the counting has changed (D240)
**Branch:** claude/project-thread-hug7aa
**Done:** a run writes down its counting method; video counts made another way are not taken over.
**Broke/surprised us:** the Mac's first run of the new counting showed the old counts.
**Next:** raise `around.METHOD` with every change to the counting.

## 2026-12-30 — Urchins — Optimize counts on the video around the checked stills (D237)
**Branch:** claude/project-thread-hug7aa
**Done:** each size's best few settings are counted as the camera would, against the animals of the Validate stills; Found, Wrong and Twice on the results; Test the same way.
**Broke/surprised us:** following every animal through whole clips asked a person about 2,822 animals; the checked stills already hold the answers. One shift for the whole picture lost most stills on dives that move forward; now each animal is followed by the motion right where it is. Looser rules for wrong looked better on the real dives and worse against the hand counts, so they stayed out.
**Next:** a run on the real dives on the Mac: how many stills can be used, and how long it takes.

## 2026-12-30 — Urchins — Deploy says plainly that no N6 is set up (D239)
**Branch:** claude/project-thread-u2pd3l
**Done:** the N6s are off the laptop's install list; Deploy says "No N6 is set up for installing." and links to the camera's package, on laptop and phone.
**Broke/surprised us:** the first real package (d-006, in a test copy) is eight parts, 1.15 MB, all checksums right.
**Next:** nothing for this.

## 2026-12-30 — Urchins — A package for the BM camera on Deploy (D238)
**Branch:** claude/project-thread-hug7aa
**Done:** the camera is a fourth tile: pick one run, download one zip, upload its parts on the dashboard. The camera project's packer is carried as it is and gives its sample packages. Clicked through in Chromium, laptop at 1000 and 1440 px and phone, with a made-up N6 file.
**Broke/surprised us:** a Nano is about nine parts, not one file.
**Next:** a package from a real model on the Mac; the camera does not act on the settings yet; larger models when the camera has room for them.

## 2026-12-30 — Urchins — Camera settings for one model in one mode (D234)
**Branch:** claude/project-thread-hug7aa
**Done:** the settings file has the class numbers, the tracker's scores, the mode and the detections a second; one file for one camera can be made from any run.
**Broke/surprised us:** nothing.
**Next:** the Deploy page that hands it over as a package; a tested start and continue pair for each new model.

## 2026-12-30 — Urchins — After recording, fewer wrong counts more (D232)
**Branch:** claude/project-thread-hug7aa
**Done:** Optimize ranks runs for after recording by animals found minus wrong detections; live is unchanged.
**Broke/surprised us:** the first real run's detector pick stays Small, as it did not have the new Tiny that Nick prefers.
**Next:** run Optimize again with the new Tiny in it.

## 2026-12-30 — Urchins — The Train page opens faster (D235)
**Branch:** claude/project-thread-u2pd3l
**Done:** the "starts from" lines check each dataset once instead of once per type and size.
**Broke/surprised us:** the same label file was read 24 times for one dataset.
**Next:** the preview at the top (about half a second) is now as slow as the lines.

## 2026-12-30 — Urchins — The start check goes by video too; the phone's start line (D233)
**Branch:** claude/project-thread-u2pd3l
**Done:** a model that learned from a video the dataset tests on is no start, also when the dive's other videos train; the phone shows another project's dataset with that project's models, and no line for several datasets.
**Broke/surprised us:** nothing new.
**Next:** working out the lines takes about 7 s for the urchin project's four datasets.

## 2026-12-30 — Urchins — No writes to an N6 with other firmware (D230)
**Branch:** claude/project-thread-hug7aa
**Done:** the agent asks an N6 what it runs before every write and goes on only for the stock v5.0.1 build; the page says why and Install is off.
**Broke/surprised us:** the station only warned about other firmware; Install anyway would have overwritten the BM camera's update loader, backup and models.
**Next:** one look at each kind of board on the rig: a stock N6 must pass, a BM camera must be refused and run on.

## 2026-12-30 — Urchins — Train new starts only from a model that hasn't seen the Test dives (D229)
**Branch:** claude/project-thread-u2pd3l
**Done:** the automatic start passes over models that learned from a dive or picture the dataset holds in Test or Validate, also through the models they started from.
**Broke/surprised us:** a new split moves dives between parts, and the best earlier model had learned from the new Test dive; its score would have read too well.
**Next:** scores of earlier models on the new split still read too well; compare those on the golden set.

## 2026-12-30 — Urchins — Mask scores without outline-less animals (D228)
**Branch:** claude/project-thread-hug7aa
**Done:** an animal with a box but no outline counts for the box scores only; a test set without outlines gives no mask score.
**Broke/surprised us:** it was scored as an empty outline, so a perfect segmenter could read 0.36.
**Next:** evaluations made before keep their old mask scores.

## 2026-12-30 — Urchins — Urchins without an outline no longer teach an empty one (D227)
**Branch:** claude/project-thread-u2pd3l
**Done:** the segmenter's outline loss leaves out objects that have a box but no outline; they still teach box and class.
**Broke/surprised us:** 1,858 of d-003's 4,273 Train urchins had an empty outline as target; the full Nano's outlines scored 0.409 on golden, its boxes 0.875.
**Next:** train the full Nano again with this and score it; the app does not score segmenters on the golden set yet.

## 2026-12-30 — Urchins — The phone's Train ticks the project's own dataset (D225)
**Branch:** claude/project-thread-u2pd3l
**Done:** the phone lists the open project's datasets first and ticks the laptop's; other projects' are below, unticked.
**Broke/surprised us:** the phone ticked the newest ID of the whole data folder, so an urchin project would have trained on ship stills.
**Next:** the "starts from" line for another project's dataset still reads the open project's models.

## 2026-12-30 — Urchins — A Test dive stays out of Train (D226)
**Branch:** claude/project-thread-hug7aa
**Done:** when datasets are combined, a dive follows the newest dataset that holds it, whatever the groups are called; dates like 21-7-30 and 2022-10-15 are read, so such a dive is one group; a dive that was Test stays Test when its group's name changes.
**Broke/surprised us:** the "one dive, one part" rule skipped datasets split by time, so scores on combined ones could read too high; the first fix matched group names, and the Dataset page names groups by video.
**Next:** datasets combined before this keep their split; combine them again before comparing scores on them.

## 2026-12-30 — Urchins — Optimize after its first real run (D224)
**Branch:** claude/project-thread-hug7aa
**Done:** near ties prefer a timed speed, then the larger recording, then fewer wrong; 1080p, which costs video frames, only wins clearly; a damaged 8-bit file is made again by the next Run; the results name a size that failed; first time guesses from the real run.
**Broke/surprised us:** the first real run picked 360p by a hair, and guessed 1.5 h for 25 min.
**Next:** a run on the Mac with these changes.

## 2026-12-30 — Urchins — Counting animals in a clip, without a screen (D223)
**Branch:** claude/project-thread-hug7aa
**Done:** `app/count/`: tracker, following animals, scores. Same found and wrong as the benchmark in all six setups checked.
**Next:** the review page, when Nick has approved its pictures; then found, wrong and twice in Optimize's results.

## 2026-12-30 — Urchins — Ticked runs go to Deploy with their settings (D222)
**Branch:** claude/project-thread-hug7aa
**Done:** Deploy lists the runs ticked on Optimize, laptop and phone; `camera_settings.json` next to each model, its format in docs/CAMERA_SETTINGS.md with a test that the windows in it are the ones that were scored.
**Broke/surprised us:** a model already on the board without a ticked run was taken off by Install and nothing said so (QC on PR 358). It is now its own row, ticked; unticking it says Remove, on the phone too.
**Next:** the file on the board and a camera program that reads it (N6 project); not installed on a real board yet.

## 2026-12-30 — Urchins — Optimize on stills (D221)
**Branch:** claude/project-thread-hug7aa
**Done:** the Optimize page, laptop and phone, and its job. Clicked through in Chromium on both sizes with made-up stills and a stand-in for the 8-bit model that finds painted animals; not yet run with a real model. The live ranking puts all 18 pairs of counted setups that differ by more than 5 urchins in the right order.
**Broke/surprised us:** Stop answered before the job had ended, and the page then had nothing to show; it waits now. A style with double quotes inside a style attribute lost every style after it.
**Next:** the ticked runs' settings saved for Deploy; a first run on real models on the Mac.

## 2026-12-30 — Urchins — Train, Validate and Test chosen at Add media (D220)
**Branch:** claude/project-thread-hug7aa
**Done:** the slider and Use for on Add media (laptop and phone), long videos cut into stretches with a gap, one part per dive, and Dataset starting from it. Clicked through in Chromium on both sizes with made-up videos, through to a frozen dataset (243 train, 68 validate, 41 test stills; the 14 in the gap with masks left out).
**Broke/surprised us:** with two videos, choosing Train for one by hand left Validate empty by the mockup's own rule; the other is Cut now. The script test ran only on macOS; it runs in node too.
**Next:** the Optimize page on stills; the gap is a guess until somebody measures how fast scenes change.

## 2026-12-29 — Urchins — Segmenter in three sizes as standard (D219)
**Branch:** claude/project-thread-u2pd3l
**Done:** Train's Size line counts for object detection and instance segmentation; the Small segmenter exists (Train, Fit, Models, Deploy). Deploy says Too big before a build. Small's 8-bit file and its N6, AE3 and Pi builds checked with untrained weights.
**Next:** a short run of each segmenter size, from training to scores and builds, once the Tiny detector is done; then the time a full training takes.

## 2026-12-29 — Urchins — Build again for old N6 files; three small Compare points (D217, D218)
**Branch:** claude/project-thread-u2pd3l
**Done:** an N6 file compiled before the accuracy option says Build again and is refused by Install; Build repeats only the compile. A failed build, or one that never started (Docker off), shows its reason on Deploy and can be tried again. Checked with the real compiler on a copy: missing toolchain, retry, rebuild over an old file. Compare says when a model is not scored because of its class name, and version names under the chart no longer touch from ten versions on.
**Next:** the new Tiny.

## 2026-12-29 — Urchins — Compare: accuracy, N6 speed and versions per size (D218)
**Branch:** claude/project-thread-u2pd3l
**Done:** the page Nick approved, laptop and phone, and the golden score at the end of each evaluation. On eight real models it gives the numbers of the benchmark's own scorer (December 11: Nano 0.8763, Tiny 0.9183, Small 0.9275; the new Nano 0.8639).
**Broke/surprised us:** the way a still is shrunk moves the score by 0.004, so the scorer uses OpenCV's INTER_AREA like the benchmark. The phone serves only listed pages: a new page needs a line in `mobile.ALLOWED`.
**Next:** segmenters on the page once there is a golden score for masks.

## 2026-12-29 — Urchins — The N6 accuracy option in every N6 compile (D217)
**Branch:** claude/project-thread-u2pd3l
**Done:** `--backward-range-estimation` in both N6 compilers. The December 11 Nano compiled by the app is byte-identical to the file the N6 project made and tested on the board; same size and same steps on the NPU as without the option.
**Broke/surprised us:** the option belongs to the profile file, not to `stedgeai`'s own command line, so OpenMV's `neuralart.json` is copied, changed and mounted over.
**Next:** the Compare page.

## 2026-12-29 — Urchins — Dataset with a split slider; unanswered animals painted out in training (D214, D216)
**Branch:** claude/project-thread-u2pd3l
**Done:** the Dataset page Nick approved, laptop and phone. On a copy of RF-DETR-Reef-Check: 3,221 approved masks in 23 videos, 66 / 21 / 14 % at the 70 / 20 / 10 start, and Create dataset froze 579 stills in 155 s with 11,189 places marked as not approved (median 5 % of a still) and no answer or accept changed.
**Broke/surprised us:** a mask can sit twice on one animal (33 of 3,221), so the dataset holds slightly fewer objects than the page's masks. The videos of the RF-DETR benchmark were known only to scripts outside the app; `<data folder>/benchmark.json` tells the page now.
**Next:** Small and Tiny; the Compare page once Nick has answered on the picture.

## 2026-12-29 — Urchins — Clean up in three numbers, with Spot check and Blank scenes (D215)
**Branch:** claude/project-thread-u2pd3l
**Done:** the new Clean up page on the laptop and the phone, Spot check, Blank scenes, sorting inside Label's own run, Pre-check on Advanced. Tried on a copy of RF-DETR-Reef-Check: 18,015 masks = 3,173 + 10,055 + 4,787 and 396 blank scenes, as on the approved picture; sorting all 1,663 stills again, also without its own records, changed none of the 3,585 masks a person answered; the dataset step picks the same 589 stills as before.
**Next:** the Dataset page with the split slider.

## 2026-12-29 — Urchins — The Sensor width page is removed (D213)
**Branch:** claude/project-thread-u2pd3l
**Done:** `/p/<name>/sizes`, its link and the code only it used. Saved evals are untouched; Deploy and Fit still read ms per tile from `app/evaluate/combined.py`. Also: Restart of an Urchinbot run that began from another project's model keeps that project (QC on PR 348).
**Next:** the new Dataset page once Nick has answered on the picture.

## 2026-12-29 — Urchins — Restart trains the stopped run's own type (follow-up to PR 347)
**Branch:** claude/project-thread-u2pd3l
**Done:** `studio.train.again` plans a restart from the run's recipe: RF-DETR stays RF-DETR with its own epochs, an Urchinbot run learns from Urchinbot again from the weights it began with. The line under Advanced names COCO. Planned against 33 real recipes on the SSD (nothing written).
**Broke/surprised us:** Restart knew only "boxes" or "outlines", so any other type became a Nano.
**Next:** the ranked list of app gaps; the Compare page once Nick approves the mockup.

## 2026-12-29 — Urchins — Nano, Tiny and Small on Train; labels that teach without background (D209–D212)
**Branch:** claude/project-thread-u2pd3l
**Done:** a Size line on Train new (laptop and phone); YOLOX-S and published COCO starts brought in from PR 292, never merged; a start may be an Urchinbot model that itself began from COCO; stills with some checked urchins train on those boxes only (D212). All three sizes started from the page in a test copy of the app, on Dataset 001 plus the 1,858 urchins Nick answered himself in RF-DETR-Reef-Check.
**Broke/surprised us:** Create dataset counts a still as checked when nothing is left to answer, also when it has no mask at all; masks accepted by rule are not told apart from Nick's answers. So the set was built by a script, not the page.
**Next:** score the three on golden set v1; the ranked list of app gaps; a page with accuracy against speed (mockup sent).

## 2026-12-24 — Ships — QC fixes on PR 346: a stopped or partly bad SAM run keeps Nick's boxes (D208)
- QC FAIL on 78ec33e: a cancel, crash or one bad still sent every box not yet reached back to draw.
- Fixed in `add_worker.main` (a still that can't be opened, or a SAM error, is a per-still miss with a warning), `label.build_add_job` (skips a missing still), and `phone_fix._progress` / `run` (boxes not reached go to "boxed"; a rerun cancels an interrupted run first).
- Nits fixed: the interrupted run no longer shows "starting"; "finishing" shows at n / n; time per box includes opening the still.
- Tests: `test_a_missing_or_unreadable_still_does_not_stop_the_others`, `test_boxes_a_stopped_sam_run_never_reached_go_back_to_run`.

## 2026-12-23 — Ships — one SAM load per phone fix run, and its progress bar (D208)
**Branch:** claude/project-thread-tiwaft
**Done:** the fix run is one job (SAM loads once); the fix page's SAM step has a bar and time left.
**Broke/surprised us:** SAM already cropped to each box; 12 s of model loading per still was most of tonight's 22 minutes.
**Next:** round 5 on Dec 25.

## 2026-12-23 — Ships — suggested boxes on the phone fix page (D207)
**Branch:** claude/project-thread-tiwaft
**Done:** each mask to draw opens with his box from the most similar mask; it updates with every box; Use all for the rest.
**Broke/surprised us:** a stopgap script outside the app set the same suggestions on round 4 tonight (8:46–9:20 PM) while he drew; it stopped by itself.
**Next:** the progress bar on the fix page's SAM step; one SAM load per fix run.

## 2026-12-22 — v2 — The urchin set as an app project, look-alike cards by guessed answer (D206)
**Branch:** claude/project-thread-fuo4zu
**Done:** phone review cards by the answer the closest answered masks got, for projects with fingerprints. A copy of the urchin set opens in the app with all 2,863 answers so far, checked mask by mask against the test page. Seen in the browser at 393x760 and 1280x800: card, tap out, Yes, change to, Undo; Clean up, Dataset, Label pages.
**Broke/surprised us:** the first review page took 16 s, all of it "inside another"; it now takes about 0.5 s on this set.
**Next:** QC; then copy the newest answers across and put the project in the live app.

## 2026-12-21 — Mobile — Back button on each Annotate step (D205)
**Branch:** claude/project-thread-nl9ced
Nick asked for a labelled back button at the bottom left, phone and laptop. "← <step before>" now sits opposite the
next-step button on every Annotate step but the first. Seen in Chromium (phone 390x844 and laptop 1280, Clean up).
Mockup-text tests updated for the new button. Mobile and annotate pages: 108 pass.
QC: Deploy's walkthrough steps 2-4 got it too (studio_deploy.html, m/studio_deploy.html).

## 2026-12-21 — Mobile — Label shows the crop (D204)
**Branch:** claude/project-thread-nl9ced
Nick cropped all 113 ships_r3 stills, but phone Label still showed the whole picture. Label now shows only the crop,
with a "Full picture" box (rest greyed). OWL and SAM were checked: both already use the per-still crop. Seen in
Chromium at 390x844 (crop view, full view). Tests: test_label_shows_the_crop_on_the_phone; mobile + annotate 88 pass.

---

## Entry template

```
## YYYY-MM-DD — Sprint Sn — <one-line summary>
**Branch:** sprint/n-name
**Done:**  <bullets>
**Broke/surprised us:** <bullets or "nothing">
**Next:** <the single next bite>
```

---

## 2026-12-21 — Mobile — Nick's phone test: crop before Label, combined datasets in Train (D203)
**Branch:** claude/project-thread-nl9ced
**Done:** phone Crop step (one still or all, greyed outside, ‹ ›, ✓ Saved); Review shows the crop with a Full picture box; Train on the phone lists every dataset and combines several (repeated stills once).
**Broke/surprised us:** Train listed only the open project's datasets while Dataset listed the whole data folder's, so Nick saw s-001..s-003 and an empty Train.
**Next:** QC; live update; Nick tries a combined run.

## 2026-12-21 — Mobile — the whole app on the phone (D201)
**Branch:** claude/project-thread-nl9ced
**Done:** phone pages for Projects, Jobs, Annotate's 5 steps (photo upload from the phone), Train new, Models and the Deploy walkthrough, served by the phone server under `/a/<token>/`; class buttons on the phone review and a "change to" row on look-alike cards. Laptop pages unchanged (tests check the rail is still there and no phone tabs leak in).
**Broke/surprised us:** Starlette's FileResponse waits for a disconnect, so the in-process forwarder's `receive` must block after the body, or pictures come back empty.
**Next:** Nick's morning test on his phone; Tailscale on phone + Mac for away from home.

## 2026-12-20 — v2 — Phone review: a card holds only the squares that fit (D202)

**Branch:** claude/project-thread-iknw3v-card-fits
**Done:** A card of 36 squares hid 12 below the fold on Nick's phone and its button answered them unseen. The page now cuts a card to the rows that fit and stops the grid scrolling; the rest come on the next card. Checked at phone size on the ship project copy.
**Broke/surprised us:** I tried the cards at a viewport where everything fit, so I never saw the fold.
**Next:** QC.

## 2026-12-20 — Ships — rounds every three days by themselves (D200)
**Branch:** claude/project-thread-tiwaft
**Done:** auto.py picks the next three days itself and starts each round; stills already in training stay out of a batch.
**Broke/surprised us:** the old auto.py merged as soon as the review ended, which would have dropped fixes still being drawn on the batch.
**Next:** round 4 = CAM_0003 Dec 19-22, starts Dec 22 4 PM Pacific.

## 2026-12-20 — Ships — one crop per camera (D199)
**Branch:** crop-per-camera (on PR 335's branch)
**Done:** /m/<token>/area on the phone; OWL and SAM look only inside a camera's crop; boxes and masks stay in whole-picture pixels.
**Broke/surprised us:** SAM's processor squeezes its input to a square, so a low crop is given a full tile round it. CAM_0003 has been moved and turned, so a crop counts from a date on.
**Next:** merge after 332 and 335; Nick saves the crop before the next batch.

## 2026-12-20 — Ships — round 3 scored; fix partly covered masks on the phone (D198)
**Branch:** claude/project-thread-tiwaft (on PR 332's branch)
**Done:** round 3 (51 stills, 149 answers): OWL+SAM F1 0.84, m4 0.67 (round 2: 0.89, 0.33). Phone fix page: draw boxes, Run, check as a batch. Nick tries it on his 42 partly covered masks with Run held until his OK.
**Broke/surprised us:** older rounds' batches ran backwards in time; Nick's plan is stills from Dec 12 on, a round every 3 days.
**Next:** his OK, then Run; a crop per camera (his ask, mockup shown); auto.py picks the next 3 days itself.

## 2026-12-17 — v2 — Phone review: grid cards (D193)

**Branch:** claude/project-thread-iknw3v-grid-card
**Done:** Nick was answering Yes to the same moored ships on every still. The phone page now shows masks that belong together as one card of squares: tap out the odd ones, one Yes or No for the rest; Undo takes a card back whole. Grouping is by box overlap from still to still; no model. Measured first on his answers (ship project and the urchin run); grouping by look with DINOv2 did not beat it (numbers in D193). Tried in the browser at phone size on a copy of the ship project (130 masks left = 9 cards): tap out 2 of 20, Yes answers 18, the 2 come next alone, Undo twice gives the whole card back; 20 squares load in under a second.
**Broke/surprised us:** my first count of ship groups (27) was wrong: I had read the boxes as x, y, w, h. They are x0, y0, x1, y1.
**Next:** Nick tries the cards on his remaining ship masks; keep testing groupings for moving video on the urchin run.
## 2026-12-18 — Ships — "Training rounds" (D197); round 2 training; round 3 waits on its own
**Branch:** claude/project-thread-tiwaft
**Done:** page renamed for Nick; round 2 started (Create dataset, 1000-epoch train) after Nick's go; `auto.py` armed to start round 3 when ships_r2's review is complete. Deferred QE nits from PR 333 for a later bite: refix.py can queue twice if run twice; refix takes OWL boxes of any class and score; merge's undo-line handling. Phone view of the page (ops script, ~/NereusData/.../phone_view.py, not in git).
**Next:** round 2 phone link; score; round 3.

---

## 2026-12-18 — Ships — flywheel round 2 started; merge, threshold and round driver (D196)
**Branch:** claude/project-thread-tiwaft (PR 333)
**Done:** round 1 scored on 610 of 615 answers: OWL+SAM F1 0.89, m3 (m2, 220 masks) F1 0.37. ships_r1 merged into test_ships_01 (135 stills, 610 reviews; Create dataset now takes 152 of 215 stills; 55 wait on Partly covered fixes). ships_r2 (CAM_0003 Dec 8-12, 126 stills) imported; `round.py` drives the rest detached (log ~/NereusData/urchin_detector_pipeline/flywheel/round2.log). 3 tests.
**Then:** Nick asked for the partly covered masks first: round 2 paused before Create dataset; model partials re-prompted in SAM from OWL's boxes (8 min), 42 of 54 were duplicates of kept SAM masks and were taken out, 45 stills on the Fix list. QE FAIL on PR 333 (6 items) fixed, 22 tests pass.
**Next:** Nick fixes 45 stills; resume round 2 (round.py); automate the trigger for round 3.

---

## 2026-12-18 — App — "SSD not connected" screen and an error log (D195)
**Branch:** claude/project-thread-tiwaft (PR 333)
**Done:** the :8795 app failed on every page after Nick's app shut down; its output went nowhere, so the cause is unknown (likely the SSD dropping). Restarted it with a log. `app/web/ssd_guard.py`: one "SSD not connected" screen on every page when the SSD is gone; unhandled errors logged off the SSD with a Restart button. 4 tests; checked the screen in the browser pane and a real Restart on :8797. Full suite: all pass except the clips/extract tests skipped for the container ffmpeg. m3_review now uses `sidecars.real` (test_sidecars caught my own `._` check).
**Next:** QE on PR 333.

---

## 2026-12-17 — Ships — flywheel round 1: m3 from scratch vs OWL+SAM (D194)
**Branch:** claude/project-thread-tiwaft
**Done:** test_ships_01: Dataset s-001 (74 stills, 220 ships from Nick's phone review); m3 from scratch queued (300 epochs). ships_r1: 135 new CAM_0003 stills (Dec 15-18) imported, OWL+SAM queued. `app/flywheel/m3_review.py` (model masks into the review, blind) and `app/flywheel/score.py`; 3 tests. Flywheel page (`/p/<project>/flywheel`, `app/flywheel/ledger.py`): checked in the browser pane on a 4-round demo ledger: chart, Masks/Epoch toggles, crossing mark, speed and rounds tables render, no console errors; 2 tests. An overnight chain (`~/NereusData/urchin_detector_pipeline/flywheel/round1_chain.sh`) runs m3 on ships_r1 once SAM and training finish and starts the phone review on :8952.
**Broke/surprised us:** the Train page's estimate is a queued train job; it blocked the real run until cancelled. m1 (300 epochs, 15 min on the Mac) stopped while still learning (val precision 0.10, recall 0.60 at epoch 299, recall still rising): retrained as m2 for 1000 epochs, the form's limit. m2 (1000 epochs, 40 min) on its 7 test frames: mask AP50 0.71; at score 0.3 it added 1,684 masks to ships_r1, too many to review, so the round was redone at 0.7, the F1-best score on those test frames: 170 added, 79 matching SAM's 445. m3_review crashed on the SSD's `._` AppleDouble files beside each sam_raw json: now skipped (test added).
**Next:** run m3 on ships_r1, hand Nick the phone link, score the round.

---

## 2026-12-17 — v2 — Deploy walkthrough back in v2 (D192)

Cause: PR chain 286 → 290 → 291 → 293 (station, UI reviews 1-2, walkthrough) was never merged; v2 = main never had it. Merged the chain into v2 (20 conflicts; AN wins on rail, project home, Export/Publish, job icon buttons). Rail Deploy → /studio/deploy; Deploy GET queues no scoring job; walkthrough restyled to v2 buttons. Checked steps 1-4 in Chromium on a fixture project (screenshots in the PR). Boards offline: nothing flashed.

---

## 2026-12-16 — Sprint AN — "Partly covered" phone answer and Fix list (D191)

Phone "Not an animal" → "Partly covered" (kept, listed to fix); Clean up "N to fix" + Fix → label review with ?fix=1 (only those stills, first one open). Dataset skips stills with a mask to fix. Checked in headless Chromium on the demo: Clean up shows "1 to fix", Fix opens the viewer on "1 of 1", no console errors. Tests: annotate_cleanup + annotate_dataset 20 pass; review_page, missing_type, export_page 29 pass.

## 2026-12-16 — Sprint AN — Nick's ship-project fixes (D190)

One time left for header and Label (owl_stills.chain_left); square icon job buttons; Label ‹ › on the picture with no reload (checked in headless Chromium: URL, caption, tile and run-form index follow, window state and scroll kept, no console errors); pink edges on labeled tiles. Tests: label 11, live 3 pass; test_extract_jobs::test_one_job_at_a_time_across_stages fails here on the container's ffmpeg (clips), as test_clips does.

## 2026-12-15 — Sprint AN — bite 5 Dataset (D189)

New app/annotate/dataset.py + dataset_worker.py (job `dataset`: accept, export, freeze with `dataset_id`), page annotate_dataset.html; versions.plan/freeze take `dataset_id`; the placeholder annotate_step.html is gone. Seen in the demo: after Clean up and phone answers, Create dataset made s-001 (31 stills, 51 urchins) in ~1 s; the next ID reads s-002 and the strip's step 5 line reads s-001. Tests: tests/test_annotate_dataset.py (2) + annotate/datasets/skeleton/live 78 pass.

## 2026-12-15 — Sprint AN — Label stills in Review's folds (D188)

Nick asked Label to match Review. The filmstrip under the picture is now Review's source folds (kept stills only), the current still's fold open and its tile outlined; ‹ › sit on the caption line. Tests: test_annotate_label/media/cleanup 33 pass; seen in the demo browser at 1280 px.

## 2026-12-15 — Sprint AN — Nick's navigation asks (D187)
- `/p/{name}` → Annotate; old overview at `/p/{name}/overview`, unlinked. Rail: Annotate's five steps indented under
  it while Annotate is open. Tests updated to the overview's new path; new rail test.

## 2026-12-15 — Sprint AN — bite 4b: phone review (D185)
**Branch:** claude/project-thread-e0h7fq
- New `app/annotate/phone.py` (token, queue, answers, close-up, QR) and `phone_server.py` (second listener, port
  8941, only /m/<token>/...), template phone_review.html per the Phone board; Clean up's left block: QR code, link,
  Review, Copy link, "N of M left to check / same Wi-Fi as this Mac", Review here instead.
- `state.keep` (Yes); `review_view.label_stills` moved out of annotate_pages (Label, Clean up and the phone use it).
- New dependency segno 1.6.6 (BSD-3-Clause), uv.lock updated.
- Seen in the browser (demo): Clean up page with the QR code; the phone page at 390 px with the close-up, the four
  answers, No / Yes, Undo.
- Tests: test_the_phone_block_and_the_phone_review (404 on a wrong token and on app pages; yes / not / undo).
- Nick's Label feedback (Dec 15, 2 PM PT): no more 4 s page reload while OWL / SAM run (it flickered); the page asks
  /annotate/label/status every 2 s and reloads once at the end. The button turns "Labeling…" at once, a thin pink bar
  and "OWL 3 of 46 · ~2 min" / "Waiting for <job> · ~time" sit under it. The picture keeps its size before and after
  a run (aspect-ratio from the still), zooms and pans (scroll / pinch, drag, double-click or 0 to fit, + / -), boxes
  zoom with it. The top bar (with the running job) stays on screen on every page (sticky header).

## 2026-12-15 — Sprint AN — bite 4a: Clean up (D184)
**Branch:** claude/project-thread-e0h7fq (PR on main 2be99e6)
- New `app/annotate/cleanup.py` + `cleanup_worker.py` (job `cleanup`): D153's rules ported from PR 297 plus "tiny
  or edge-clipped"; Pre-check (Gemma 4 26B) only when its tick is on (Nick, 1:15 PM PT). `state.auto_sort` ported.
- Page `/p/{name}/annotate/cleanup` per the mock's Clean up board: summary band (Masks, Rules, Pre-check, You,
  complete / running), Pre-check tick with the model name in grey, pink Clean up with its time, class table, Rules
  fold, Review here instead, Dataset →. The phone block is bite 4b.
- `sources.name_orgs`: adopted Nereus rows get the customer's name (Mac check of PR 321); `sources.update` under the
  lock (QC nit).
- Review copy: `tools/annotate_demo.py` now has a fake SAM that finds its made-up urchins and a fake Pre-check.
- Seen in the browser (demo, 31 stills, 60 masks): Clean up with Pre-check → 37 accepted, 23 to check, complete.
- Tests: tests/test_annotate_cleanup.py (9), one in test_annotate_media.py.
- QC / UI review fixes: an undone clean-up stays undone; SAM newer than the clean-up = not cleaned; waits for Label;
  same spot vs any urchin; running state keeps the Pre-check tick and shows "n of N · ~time".

## 2026-12-15 — Sprint AN — bite 3: Label (D183)
**Branch:** claude/project-thread-e0h7fq.
**Done:** the Label step as in the mockup: classes table (prompts with ×, +, Min score, Found, remove, new class), class
set load / Save as set, Image / All N, Segment with SAM, the still with OWL boxes and SAM masks, the filmstrip. New job
kind `owl_stills`: OWL on any still, so imported photos reach OWL and SAM. Classes get `min_score`. Fish is navy.
Add media's Stills column counts what came in (kept and left out); the Nereus dates start after the last entry.
**Broke/surprised us:** the fake SAM without a box head fails on OWL boxes (tests use FakeBoxPredictor).
**Next:** bite 4, Clean up.

## 2026-12-15 — Sprint AN — bites 1-2: Annotate, Add media and Review (D182)
**Branch:** claude/project-thread-e0h7fq.
**Done:** the rail of the approved mockup, the five-step strip, Add media (Nereus entries + Import, local files and
folders + Slice), Review (folds per source, filter, Columns picker, leave out / keep, full screen). New job kind `slice`.
`tools/annotate_demo.py` builds a review copy with made-up media against the stand-in.
**Broke/surprised us:** the Extract job's plan would move an earlier video's stills to unplanned, hence `slice`.
Page tests that looked for the old rail links now look on Advanced.
QC (PR 320): a slice job queued behind the import ran first when the import paused or failed, so Nereus videos could stay unsliced; the import job now slices them itself, and an unsliced entry shows "new" again. Also fixed: failed status from the entry's own Import job, × waits for the entry's job, overlapping Nereus entries refused.
**Next:** bite 3, Label (OWL on stills).

## 2026-12-15 — Style guide v2 for the dashboard team
**Branch:** claude/project-thread-su8teb
**Done:** `docs/STYLE_GUIDE.md` v2 (dated 2026-12-15) with the rules Nick set in the approved Annotate mockups (pink = runs this page's data, grey "Next →" bottom right, all buttons right-aligned, time-only estimates, no filler, header-carried tables, Columns picker, folds, Deploy-style tiles, light only); new `docs/style_tokens.css` and `docs/reef-mark.svg`; done/brand teal moved to an abalone teal sampled from Nick's shell photo (#0b949e, picked by Nick 2026-12-15).
**Broke/surprised us:** nothing. The app's own `style.css` still has v1 values; pages move over as they are rebuilt.
**Next:** hand the kit to the dashboard team.

## 2026-12-15 — Sprint SI — bite 5d: nothing about Nick goes to the dashboard (D180)
**Branch:** claude/project-thread-iknw3v-produced-by.
**Done:** `produced_by` is "Nereus labeling machine"; a failed conversion's message is sent without local folder
paths. Checked the headers, the manifest and the label file of the published set for the login and host name.
**Broke/surprised us:** the first Publish worked on merged main but made a new set, because the manifest's `rules`
holds the code version; the first try's set stays on staging as `uploading`. The two sets on staging hold the old `produced_by`.
**Next:** the dashboard side clears `rst_UlDZMsbOFvIS0pfUizlL8B`; reviewed Publish and an HDR upload on staging are untested.

## 2026-12-15 — Sprint SI — bite 5c: Publish reads staging's upload links (D179)
**Branch:** claude/project-thread-iknw3v-publish-links.
**Done:** `publish._links` reads call 5's `files[].upload_url` (and still `uploads[].url`); the stand-in answers in
staging's shape; Import lists a camera with no name by its id. Two new tests; 83 cloud and Nereus tests pass on the Mac.
**Broke/surprised us:** the first Publish to staging made result set `rst_UlDZMsbOFvIS0pfUizlL8B` and then found no
upload link: the stand-in's answer shape was never checked against the dashboard's.
**Next:** press Publish again on the same project: upload, ready, SHA-256 compare, and a second Publish that sends nothing.

## 2026-12-15 — Sprint SI — bite 5e: read a published set back, delete a set (D181)
**Branch:** claude/project-thread-kcwm36.
**Done:** Nick, 2026-12-14 PT: "Please work with the other lead to make sure their are unblocked and can make this
finsihed". Asked the dashboard lead in the request doc's thread; they build GET and DELETE on a result set. Client
calls 12 and 13, stand-in, `publish.check` after each Publish, "Delete from Nereus" on the Export page. 112 cloud,
Nereus page, export and ingest tests pass in the cloud container.
**Broke/surprised us:** the dashboard draws nothing from result sets yet: no page reads them.
**Next:** when their change is live on staging: delete the two old sets, publish again, read back.

## 2026-12-15 — Sprint SI — bite 5a: Import takes staging's rows as they are (D178)
**Branch:** claude/project-thread-kcwm36.
**Done:** rows with no SHA-256 kept and marked not verified; `application/octet-stream` rows typed by their first
bytes; HEIC photos get a JPEG beside them through macOS `sips` (`app/stages/heic.py`); other kinds are listed as
skipped with a reason. TRACKER: 4e and 2g ticked. 103 cloud, Nereus page, export and ingest tests pass in the cloud container.
**Broke/surprised us:** staging lists an empty string, not null, for a missing SHA-256.
**Next:** a real HEIC photo through Import on the Mac, then bite 5's first write to staging.

## 2026-12-13 — Rules — a PR merges once QC passes it
**Branch:** claude/project-thread-kcwm36.
**Done:** Nick, 2026-12-13 10:37 PM PT: "You should merge once it passes QC, do this moving forward and update our
docs to say this." CLAUDE.md "How this team works" 3 and TRACKER rule 3.4 now say so. PR 299 (SI bites 1 and 2a)
merged as `e0dd9b8` after QC PASS on `c96f2df`.
**Broke/surprised us:** nothing.
**Next:** SI: bring the client, stand-in and request doc in line with the dashboard team's conversion calls.

## 2026-12-14 — Sprint SI — bite 4e: fixes from the Mac's end-to-end test
**Branch:** claude/project-thread-kcwm36.
**Done:** HDR tone mapping (D177), clean job refusals, thumbnails, the MP4's own size and SHA-256, area classes in
auto-labels, camera and time shown for imported media, Overview links, no Pause on a job that cannot pause, and a
test with a frame from the middle of a camera video through Publish. PR 310 (bite 4d) merged as `62f5e8d`.
**Broke/surprised us:** nothing new; all seven came from the Mac run, none from the cloud tests.
**Next:** a look at a real phone clip's tone-mapped web copy on the Mac; bite 5 once staging takes the key.

## 2026-12-14 — Sprint SI — bite 4d: QC notes on the camera video wrap
**Branch:** claude/project-thread-kcwm36.
**Done:** `wrap_h264` reports the rate it timed the frames at; limited range on its re-encode path; an uploaded raw
stream is refused; one more open point in the request doc. PR 309 (bite 4c) merged as `56716e1`.
**Broke/surprised us:** the Mac's ffmpeg 8 measured a 30-a-second copy as 29.94; a frame number worked out from that
would drift on a long video.
**Next:** bite 5, the dashboard's staging, once the staff key is accepted there.

## 2026-12-14 — Sprint SI — bite 4c: the dashboard lead's answers
**Branch:** claude/project-thread-kcwm36.
**Done:** camera video imported from its raw H.264 original and wrapped in an MP4 (D176); the stand-in signs upload
links with the content type; request doc updated. PR 308 (bite 4b) merged as `a6ab29a`.
**Broke/surprised us:** PR 308 left a doubled block of sprint SI lines in TRACKER (a text replace that matched an
earlier sprint's "bite 5"); removed here. A publish page test pressed Publish while the job before it was still
running and passed by luck; it now waits for the job. A copy of a raw stream with B-frames drops frames.
**Next:** bite 5, the dashboard's staging, once the staff key is accepted there.

## 2026-12-14 — Sprint SI — bite 4b: Publish to Nereus on the Export page
**Branch:** claude/project-thread-kcwm36.
**Done:** `app/stages/nereus_publish_worker.py`, the Export page section and 3 page tests (D175). Self-test in headless
Chromium against the stand-in: imported six synthetic stills, wrote SAM results for them, pressed Publish auto-labels;
the panel ended "Published as rs_…: 6 frames, 6 objects" and the set is listed as ready; no console errors.
PR 307 (bite 2e) merged as `13498ad`.
**Broke/surprised us:** nothing.
**Next:** bite 5, the dashboard's staging (needs Nick's Render details and the staff key file).

## 2026-12-14 — Sprint SI — bite 2e: waiting uploads convert as jobs
**Branch:** claude/project-thread-kcwm36.
**Done:** `app/stages/nereus_convert_worker.py` (job + once-a-minute poller, D174), the waiting list on Media Ingest,
3 tests. Self-test in headless Chromium against the stand-in with two 20-second test-pattern uploads: the page listed
both, the job panel ended "web copy ready, 1280 x 720, 600 frames"; no console errors. PR 306 (bite 2b) merged as
`b555143`.
**Broke/surprised us:** nothing.
**Next:** the Publish page (4b).

## 2026-12-14 — Sprint SI — bite 2b: Import from Nereus on Media Ingest
**Branch:** claude/project-thread-kcwm36.
**Done:** the Import section, its job and 3 page tests (D173). Self-test in headless Chromium against the stand-in:
chose a customer, a camera and four days; the job panel ended "4 new still images and 0 new videos imported; 1 camera
video left out"; "4 still images in this project"; no console errors. PR 305 (bite 4a) merged as `f7746c8`.
**Broke/surprised us:** QC PR 306: the first version added the whole shared customer folder, so a second import's
filters meant nothing; fixed (only this run's files), with the form loaded after the page and one import per customer.
**Next:** waiting videos on Media Ingest (rest of 2e), then the Publish page (4b).

## 2026-12-14 — Sprint SI — bite 4a: Publish as a module
**Branch:** claude/project-thread-kcwm36.
**Done:** `app/cloud/publish.py` (D172), 4 tests against the stand-in. PR 304 (bite 2e fix) merged as `67005df`.
**Broke/surprised us:** nothing.
**Next:** the three pages that need the browser on the Mac: Import (2b), waiting videos (2e), Publish (4b).

## 2026-12-14 — Sprint SI — bite 2e: the converter on real clips
**Branch:** claude/project-thread-kcwm36.
**Done:** real 4K HEVC, varying-frame-rate and 5.3K clips converted on the Mac with matching frame counts (D171).
**Broke/surprised us:** every real clip failed with the code as merged: camera video is full range (`yuvj420p`) and
ffmpeg 8 keeps it; the cloud container's ffmpeg 6 and its test pattern never showed that. Fixed with `out_range=tv`.
A plain 8-bit conversion of HDR is washed out, so HDR is refused for now.
**Next:** wire the converter into the app (once a minute, not while a job runs); bite 4 Publish.

## 2026-12-14 — Sprint SI — bite 3: the result-set writer
**Branch:** claude/project-thread-kcwm36.
**Done:** `app/cloud/resultset.py` (D170): the export's COCO file plus Import's records become
`annotations.coco.json` and the manifest; `app/export/rawlabels.py` reads unreviewed OWL and SAM labels for the
SF Bay first deliverable; tests on synthetic projects, one through the stand-in's call 5. The claim renewer now reports
any crash (QC nit, PR 302). PR 302 (bite 2d) merged as `3399b1a`.
**Broke/surprised us:** nothing. The export already carries scores and each frame's source, so no model or image
is touched.
**Next:** bite 2e on the Mac (real clips), then bite 4 Publish.

## 2026-12-14 — Sprint SI — bite 2d: the converter
**Branch:** claude/project-thread-kcwm36.
**Done:** `app/cloud/convert.py` (claim, download, ffmpeg, measure, part upload, complete or fail, claim renewal,
busy rule; D169), 6 tests on ffmpeg's test pattern; stand-in: a repeated fail is safe, call 9 checks the SHA-256
form. PR 301 (bite 2c) merged as `3e9f935`.
**Broke/surprised us:** nothing; the cloud container has ffmpeg with libx264, so the whole path ran there.
**Next:** bite 2e on the Mac: real 4K HEVC, varying-frame-rate and HDR clips.

## 2026-12-14 — Sprint SI — bite 2c: the dashboard's conversion calls
**Branch:** claude/project-thread-kcwm36.
**Done:** the dashboard project put calls 1 to 6 and five conversion calls on its staging and moved video conversion
to the Mac (D168). Client methods and stand-in for calls 7 to 11, 4 tests; request doc brought in line; a refused
redirect on a signed link is now `redirect_refused`, with no fresh-link retry.
**Broke/surprised us:** D166 said the laptop uploads no media; one day later it uploads web copies. The shape of
call 9's answer is assumed (`parts: [{part_number, url}]`) until the dashboard project confirms it.
**Next:** bite 2d, the converter itself, on the Mac with real clips.

## 2026-12-13 — Sprint SI — bite 1: dashboard client and stand-in server
**Branch:** claude/project-thread-kcwm36.
**Done:** `app/cloud/` (settings, client, stand-in), `[cloud]` in config, 11 tests; request doc now six calls under
`/api/v1/ml/local` plus the dashboard's media upload tool (D165, D166).
**Broke/surprised us:** config.example.toml forbids secrets in config.local.toml, so the key moved to its own file
(D165). The cloud container cannot install the app's full environment; only the new tests ran there.
**Also:** bite 2a, `app/cloud/fetch.py` (downloads with checks and resume), 5 tests.
**Next:** SI bite 2b (the Import page on Media Ingest; needs a Mac session for the browser self-test).

## 2026-12-13 — Build 4 plan — Import and Publish (project thread "Plan ML service from API contract")
**Branch:** claude/project-thread-kcwm36 (docs only).
**Done:** SPEC Build 4 goal; hard constraint 1 reworded for Nick's own dashboard and R2 (his approval, 2026-12-13);
TRACKER sprint SI; DESIGN D160–D164; `docs/source/build4_data_api_request.md` (the request handed to the dashboard project).
**Broke/surprised us:** the first plan was a hosted job service behind the dashboard's contract v1; Nick chose the
laptop-only shape the same day, so that contract waits for the remote GPU step.
**Next:** SI bite 1 (dashboard client and stand-in server).
## 2026-12-09 — S12 — Deploy as a four-step install walkthrough (D149)
**Branch:** claude/project-thread-e0o2x0 (on claude/project-thread-ica2j5, PR 291)
**Done:** Deploy walks through Hardware, Model types (one or both), Models on the board (tick to add, untick to remove, one space bar, 5 rows a type with a visible scroll track), and Install (pre-checks for station, board, firmware against the compat file, space; Build first when needed; Install / Test; per-model checks and a green check). Actions come back to the same step.
**Broke/surprised us:** the app's `main h2` style (mono caps with a rule) caught the step titles; overridden for the walkthrough. Dates are blank for the synthetic models in the self-test.
**Next:** QE on the PR; Nick's review from screenshots.

## 2026-12-09 — S12 — Architecture and Size columns on Models and Deploy (D148)
**Branch:** claude/project-thread-ica2j5 (on sprint/12-ui-review-2)
**Done:** Architecture ("YOLOX") and Size ("Nano", "Tiny") after Name on Models and Deploy, both types; Deploy's file size column renamed File.
**Broke/surprised us:** nothing.
**Next:** QE on PR 291.

## 2026-12-09 — S12 — Queue several SAM boxes on a frame, one run (D147)
**Branch:** claude/project-thread-ica2j5 (on sprint/12-ui-review-2)
**Done:** add mode stays on and queues boxes and clicks on the frame (dashed, numbered, class colour); Run SAM · N (Enter) sends them as one sam_add job, SAM loads once, masks appear as each is saved; click one + Delete drops it (else the last), Esc all; the viewer holds the frame while any are queued. Old one-prompt jobs still run.
**Broke/surprised us:** the Add section sits below the panel's fold on a laptop screen, so Run SAM went to the footer in Accept's place.
**Next:** Nick tries it on the review copy; a cost line for Run SAM once click/box timings exist.

## 2026-12-08 — Build 3 S12 — UI review 2, eighth round: one-video datasets split by time (UI review 2 builder)
**Branch:** sprint/12-ui-review-2 (PR 290)
**Done:** Nick's decision card (2:20 PM): with fewer than 3 site-and-dive-date groups the export splits each video by time, first 70 % train, next 20 % valid, last 10 % test (DESIGN D145 dd). Later versions keep each old frame's split and name its group by it (no straddling). The note "scores may read a little high" is on the Dataset row and by the model's scores on Models (all scores). Evaluation treats these as no dive groups.
**Broke/surprised us:** the first build let the straddle rule send a whole train slice to test in version 2 (7/6/7); fixed by naming groups by the kept split.
Nick (2:37 PM): a project always opens on Classes. Run OWL on the review copy failed ("No module named 'transformers'"): the copy ran on the main checkout's .venv, which predates `transformers==5.24.1` in pyproject; it now runs on this worktree's own `uv sync --frozen` .venv (OWLv2 loads and scores there).
QE on a06fa2f: a video added in a later version had its time slices dealt again as new groups; now nothing is dealt again when split by time (`ds_splits.by_time`). Nick (2:52 PM) "the review button is not working": Media Ingest drew Review off while OWL ran and never reloaded when it ended; the job panel now reloads the page on done/error/cancelled.
End-to-end walk on a new one-video project "path_check" on the review copy (OWL, Review, SAM, Review labels, Export, Freeze, Train, evaluate: mAP50 0.36). It found that Accept never ticked Reef Check simplified's lone "urchin", so no urchin trained, and that Train new left it unticked. Fixed (D145 ee, narrowed after QE so D64a stands for lists with urchin types): a list without urchin types ticks every object class on Accept and on Train new. Nick (4:00 PM): Label showed reefcheck_r1's 2,162 old frames, not the 20 he approved from OWL; Label, Review and Export now share one rule for the frames in use (D145 ff), so it shows 20.
Nick (4:52 PM): Accept ticks every class (D145 ee, final), and two review regressions are fixed (D145 gg): Tab after a delete on OWL Review boxes (checked in the browser: delete box 3 of 71, Tab selects the new 3 of 70), and the Space zoom jump (not reproduced in the app's browser; every refit path is now closed). tests/test_review_keys.py pins the wiring, because the tests have no JS runtime.
SAM straight edges (Nick 4:54 PM, D23e): masks whose outline runs straight on a tile seam are looked at again even when a merge pushed their box past it, and SAM's box head (pushed past the cut) replaces D23d's click. On Nick's frame 54054: 3 straight masks → 0 of 22.
Then: one Create dataset button (D145 hh), Review at the top right of Media Ingest and Label (ii), and QE's two nits on 934194c (a failed overlay load no longer lands on another frame; a new score clears Tab's place).
**Next:** QE on the head; Nick presses Run on SAM to redo the 5 classes on 4 frames.

## 2026-12-08 — Build 3 S12 — UI review 2, seventh round: simple Media Ingest, OWL in a project with frames, Dataset table (UI review 2 builder)

- Done (DESIGN D145 z–bb): Media Ingest one table and a picker of new videos only; file names parsed (29 of 29 on the copy); Run OWL adds frames beside existing ones (`extract.run(add_only=True)`); Dataset page leads with a table of frozen datasets in class colours; outside data shows only usable sources, with an Open folder button.
- Checked: tests/test_owl_makes_frames.py adds a batch beside a kept and a dropped_blur clip frame and leaves both as they were.
- Then (D145 cc): Export takes only the videos checked on Media Ingest; the dataset records its videos.
- Open: a one-video dataset is one split group (D43), so it has no valid or test frames; Nick to decide.

## 2026-12-08 — Build 3 S12 — UI review 2, sixth round: Models (all scores) record, Export into Dataset, the new rail (UI review 2 builder)

- Done: Advanced › Models rebuilt as a record grouped by type, a row opens its test frames in the viewer; Train's validation key; Export merged into the Dataset page; rail highlights, numbering, titles, Jobs keeps the project rail, the idle job bar carries the last job (DESIGN D145 u–x).
- Checked on the copy (port 8771) at 1400 px: the record table fits (1124 px in a 1180 px work area); clicking d-005 opened "1 of 13 · … · missed 33 · false 2" in the viewer; Dataset, Train (all settings) and Jobs?p= show the right rail item lit.
- Nick's answers built (D145 y): rail Classes, Media Ingest, Label, Dataset, Models, Deploy; no Overview (/p/<project> redirects); SAM settings under Advanced; Check all / Uncheck all on Media Ingest; datasets shown as "Dataset NNN · name".
- Open: Jobs actions (cancel, resume) return to /jobs without the project rail; Clips, Extract, Ingest and Review frames have no rail link now (addresses kept).

## 2026-12-08 — Build 3 S12 — UI review 2, fourth round: Status column, fixed actions, step 3 classes (UI review 2 builder)
**Branch:** sprint/12-ui-review-2 (PR 290).
**Done:** D145 (o), (p). Models: no deltas, Status column back, actions in one fixed left-aligned column, no Deploy
button; a table action keeps the view (sort, Show stopped). Train new: 1 Model type, 2 Training set, 3 Classes (only
classes with fully-checked train boxes); facts block and legend gone. QE nits: Deploy's Dataset column wider; D145
evidence line.
**Broke/surprised us:** the test fixture's sea stars are on no fully-checked frame, so step 3 rightly leaves them out.
Then D145 (q), Nick's decision: Urchinbot in step 2's list; the start is automatic (best own model of the type,
else Urchinbot, else scratch) with one grey line under Train. A review-copy 500 on Train new came from a template saved
while the server ran the old code; restarted.
Then D145 (r)-(t): Find station / Use on Deploy (no config editing; after QE's FAIL on b466215 it looks only at the listed units and one typed host, never the tailnet), Models cells on one line, validation frames in
the full-screen viewer. Rehearsed on the copy with URCHIN_FAKE_STATIONS=1; no real Pi or board was contacted.
**Broke/surprised us:** restarting the review server interrupted a training run on the copy (s-005, paused 58 %);
Resume continues it.
**Next:** QE on the new head.

## 2026-12-08 — Build 3 S12 — UI review 2: model types apart, Deploy on one page (UI review 2 builder, project thread)
**Branch:** sprint/12-ui-review-2 (on sprint/13-station, PR 286).
**Done:** D145. Models in one block per type with scores (auto-scored), start, devices and sort; Train new shows start,
best so far and time per type; Deploy is one page per device with a space bar, build progress, Pause / Cancel / time
left and Install in the row; Building and station pages redirect to Deploy; Jobs names models and shows its table
first. Rehearsal on a copy (port 8771): scored Detection 5, built it for the AE3 from its row. Tests: full suite green.
**Broke/surprised us:** Detection 2–5 and Segmentation 2–4 in reefcheck_r1 all trained from scratch (the review copy
lacked urchinbot_pretrain); Detection 5 scores 0.17 against Detection 1's 0.83. Install runs name models by path,
which the speed lookup did not parse (fixed).
**Next:** QE on the draft PR; Nick's check on the pages; then S12 bite 3 (Model page).

## 2026-12-07 — Build 3 plan — Train and Deploy MVP (Build 3 lead, project thread)
**Branch:** docs/s12-train-deploy-plan (docs only).
**Done:** SPEC Build 3 goal and Q36–Q41 from Nick's answers; TRACKER S12 (pages on the laptop) and S13 (deploy
station); DESIGN D130–D136. Mockups approved by Nick 2026-12-07 ("ok lets build it").
**Broke/surprised us:** the boards have no program that captures and runs a model by itself; install checks reuse
the bench route (D132).
**Next:** S12 bite 1 (rail and Models page) once Nick merges this PR (goal change: his merge, CLAUDE.md rule 3).

## 2026-12-03 — Sprint 7 — builder 15: review module follow-ups, D126, restyles; SAM ≠ OWL first (D125t)
**Branch:** sprint/7-disagree-first (PRs 270–276 before it).
**Done:** 270 D126 USB reset + one retry on a b'' wedge; 271 class-set Reset and re-look / straddle counts (D125s);
272 and 274 Datasets / Train / Models / bench pages in D125p's look (274 also: the power-cycle message names LAN ssh);
273 usb_reset in images.jsonl and run.json; 275 Accept all on both review grids; 276 the test card page's score table
by the card's own class ids (card 64's HTTP 500). This PR (D125t): Accept all tags untagged urchins purple in the
accept's step; SAM ≠ OWL masks dashed amber in the viewer, chips on tiles, a Show filter, SAM ≠ OWL first by default.
Then (D125u, Nick's feedback on 279): the dashed amber box became the object's own box dotted, with a Diff marks
toggle (M); Accept all names the type it tags with.
**Broke/surprised us:** a scratch server started from a tools folder imported the installed `app`, not the worktree's
(PYTHONPATH fixes it); the first dashed box (2 px) was invisible at the viewer's scale, now 4 px.
**Next:** QE 14's 265 nit (Undo of a dropped still whose boxes were edited brings back OWL's boxes); the SAM viewer
caption still shows the frame file name.

## 2026-12-03 — Build 2 milestone 1: hardware results (cards 51–64)
**Branch:** docs/milestone-1 (docs only).
**Done:** wrote docs/MILESTONE_1.md: what Build 1 and Build 2 built, one hardware table per board (Pi Zero 2W, Pi 5 as
host, N6, AE3) for m1 SiLU, m4 ReLU6, m2, m1 scratch and m3, model-only fps at 24 and 12 tiles, what we learned and the
ranked next steps. Headline: m2 box AP50 0.807 / 0.800 / 0.800 and m3 mask AP50 0.825 / 0.827 / 0.830 on the Pi / N6 /
AE3 (card 64); ms per tile m2 19.62 / 10.67 / 11.42, m3 38.04 / 25.39 / 48.37. DESIGN D127 (Pi 5 is the AE3 host),
D128 (rig ssh over the LAN), D129 (unit 2 bootloader 2026-05-26, card 63). TRACKER: S7 status, a Bugs section,
accuracy bites under S8 (and S10).
**Broke/surprised us:** per frame the boards differ by up to 0.054 (m2) and 0.090 (m3) box AP50, not within ±0.05 on
every frame; whole-set figures agree within their intervals. Small urchins (< 32 px at model scale) are 39 of m2's 74
misses. Bench wall time (15–112 s per frame for the boards on the Pi 5) is mostly the harness's USB output transfer, not the boards.
**Next:** the first S8 "Accuracy after milestone 1" bite: more small-urchin labels from the OWL → SAM frames.
## 2026-12-03 — Sprint SO — SAM masks still cut at tile seams (builder 16)
**Branch:** sprint/so-seam-point (D23d).
**Done:** found Nick's clipped urchins (test_04, 4K frame run at 09:23 on main) are live: they scored 0.41-0.59 in the tile
that cut them and under 0.4 in D23b's re-look, so nothing joined them. The re-look now clicks inside the cut piece with SAM's
interactive head when the text prompt misses (kept if it scores >= the job's confidence). Units from before carry no
`seam_fix`, so Run redoes a class on a frame where an unreviewed mask ends on a seam; reviewed units are never redone.
Real SAM before/after on 10 scratch frames: seam cuts 26 -> 3, other masks unchanged, not slower.
**Broke/surprised us:** OWL box edges were not the cause (no box mask with a straight side on its box). Nick reviewed all
masks on his screenshot frame's urchin class, so Run leaves that frame's cut urchin as he accepted it.
**Next:** QE 14 on the PR; 2 clump cases left (SAM's single-urchin mask scores ~0.1); Nick re-runs SAM on test_04 /
owl_sam_test_01 to fix old frames (Run plan shows them).
## 2026-12-03 — Sprint SO — the review module: one grid and one detail panel for Review boxes and Review masks (builder 15)
**Branches (PRs):** so-review-grid (265, merged 215de30), so-review-panel (266, QE PASS at f293a60), so-review-accept-count (this: QE's 266 nit + this entry).
**Done:** D125r. `_review_grid.html` + `reviewgrid.js`: one band (Review next, "N of M frames", tools; filters on a sub-line), one
Class select, tiles without file names, `reviewGrid.mark` for Accept on both pages. `_review_panel.html` + `reviewpanel.js`: one
side panel and every key; Tab / Shift+Tab on both, close-up only; SAM score slider (picture, class map, click, Tab, legend;
Accept deletes the hidden ones in one undo step); light panel, dark grey backdrop; Accept says "(deletes N)" while the slider hides any.
**Broke/surprised us:** the scratch app serves new templates and JS at once but not new Python: restart it after server.py changes.
`&` in a URL built in a Jinja macro is escaped to `&amp;` (valid HTML; one test string changed).
**Next:** Nick's point 5 on the step pages (Videos + OWL's Sort line, Frames + SAM's Prompts line as a sub-line under the main
button); QE's 265 nit: Undo of a dropped still whose boxes were edited brings back OWL's boxes, not the edits (not new).

## 2026-12-02 — Sprint SO — Nick's first-run fixes and one look for every page (builder 14)
**Branches (PRs, each on main 4675f2b):** so-z-undo (249), so-tab-no-zoom (250), so-white-work (251), so-class-sets-edit (252),
so-sam-box-clip (253), so-estimate (254), so-ingest-in-owl (255), so-class-colours (256), so-classes-table (257), so-uniform (258: all of them + D125p, this entry).
**Done:** grid Z undoes only its own drop (QE 248 nit); Review boxes Tab moves only the close-up; white working area (D125j);
the Set list shows the loaded set, loads on change, Save also saves the set, built-ins as an edited copy (D125k); per-class
colour + picker, Nick's palette on the built-in sets (D125l); "Time 5 frames" and a time that follows the class ticks (D125m);
SAM re-looks at masks cut by a tile seam (D23b); classes to mask as one table (D125o); one set of control surfaces on every page,
Projects page and project overview rebuilt (D125p).
**Broke/surprised us:** Nick's clipped fish was not the OWL box (that frame had no box prompts): the left tile found no "fish"
for its front at all, so D23's seam merge had nothing to join; a tile reaching past the cut found the whole fish (x 806 → 662).
POSTs to the app from curl get 403 (origin check): drive forms from the browser pane.
**Next:** QE on 249-258 (258 holds all); OWL box prompts are still clipped to the tile holding the box centre (232 nit);
small Review boxes thumbnails without decoding 4K; masks-to-check count on Frames + SAM.

## 2026-12-01 — Sprint SO — the rest of the OWL flow: SAM ticks, job bar, Reef Check v10, Review boxes (builder 13)
**Branches:** sprint/so-sam-ticks (PR 234, on 233), sprint/so-job-bar (on main), sprint/so-reefcheck-v10 (235, on 228),
sprint/so-review-boxes (236, on 234, this).
**Done:** SAM page ticks OWL boxes / Text (sam_sources.json; Text off = boxes only on OWL frames, no "to check");
one job bar in every page's header (live.js now in base.html, guarded); "Reef Check v10" = 79 classes, one per row of
the RCCA manual's Tables 3-5, read from the manual's text; Review boxes: checked boxes in owl_review/ beside OWL's
(stills.jsonl untouched), used by Make frames and SAM; list + viewer on viewer.js with an SVG overlay.
**Broke/surprised us:** builder 12 had already pushed PR 231's sidecar fix and merged it down 232-233 (54eeeec,
ead90a9, 46b1ebd). The list row did not update after Accept (data-t "0.0" vs "0"); fixed in the self-test.
**Next:** QE on 228-236 + job bar; then merge main down the stack as each lands; run the whole flow once on a copy
of a real project (lead's test build).

## 2026-12-01 — Sprint SO — OWL boxes → SAM flow: spec approved, bites 1-6 built (builder 12)
**Branches:** sprint/so-classes (PR 228), sprint/so-owl-boxes (229), sprint/so-owl-page (230), sprint/so-owl-frames (231),
sprint/so-sam-boxes (232), sprint/so-to-check (this); 230-233 stacked in that order.
**Done:** research on reefcheck_r1 (OWL boxes MPS 0.4 s / still; SAM text vs OWL boxes on 50 stills: 495 both, 72 / 93
one-sided; box counts as an empty filter), mocks with Nick to an approved spec (PR 227, D125); then Classes page + class
sets, OWL boxes stored by the screen, OWL screen page, Make frames (stills → Extract), SAM from boxes + text with a
source per mask, "to check" on Review labels.
**Broke/surprised us:** whole-still OWL scores keep 87 % of stills (fish fires on open water); SAM 3's box head needs
the MPS CPU fallback; the main checkout's .venv lacks transformers (research ran in another worktree's venv).
**Next:** Review boxes page (step 4), SAM page ticks, job bar on every page, "Reef Check v10" set from the RCCA manual.

## 2026-11-30 — Sprint S11 — Nick's frames: a detector from the Urchinbot start, board files, card 53's scorer (builder 9)
**Branches:** sprint/11-start-other-project (PR 219, D122), sprint/11-yoloxproto-export (PR 220), sprint/11-bench-project-images
(PR 222, D123)
**Done:** a run may start from a model of another project (D122). The Urchinbot pre-training (s8_squares with m4) is
copied into Nick's data folder as urchinbot_pretrain. reefcheck_r1's m2 (ReLU6 Nano from m4, 300 epochs, 33 min) on v1's
test split: AP50 float 0.831, int8 0.807, against 0.290 / 0.372 int8 for the Urchinbot-only m1 / m4. Board files for m2
and builder 10's yoloxproto, calibrated on v1's train split, place fully on the N6 and AE3. The bench card takes a
project version's test split, and yoloxproto board outputs are scored as masks with overlays (D123).
**Broke/surprised us:** telling yoloxproto's maps from its prototypes by "last axis first" misreads a 16x16 map when
K = 16; both layouts are now tried and only the one with equal sides is taken. m2's GPU check passed by very little
(1.523 against 1.528, D65a). onnx2tf without its pre-seed sample file tries a download (card 51's float32 files).
**Next:** QE on PR 222; card 53 on the rig (lead 8); the evaluate job scoring a TFLite file.

## 2026-11-30 — Sprint S10 — Instance segmenter: scored, pictured, first real run; OWL screen queued (builder 10)
**Branches:** sprint/10-instance-trainer (PR 204), sprint/10-instance-eval (PR 218), sprint/10-instance-overlays
(PR 221), all merged; sprint/10-instance-docs (this entry)
**Done:** mask decode, mask validation and the evaluate job for `yoloxproto` (mask AP50, mask IoU per object, D92's
intervals); overlay pictures per test frame (`python -m app.evaluate.overlays`); masks upsampled from the cells around
each box only. On :8000: reefcheck_r1 exported (136 frames, 3,010 urchins), v1 frozen (95/28/13), yoloxproto-nano
256 trained 300 epochs (33 min, Apple GPU), test mask AP50 0.25 [0.19, 0.34], box AP50 0.23; overlays written beside
the eval; handed to builder 9. Reef Check California v10 manual's indicator species read into 21 OWL screen classes
(lead 6's notes, `reefcheck_owl_classes.md`); job 160 screened all 29 videos: 1,886 stills in 962 s, 0.20x footage time.
**Broke/surprised us:** validation slowed from 13 s to 89 s a pass as the model began to find urchins (each mask was
upsampled over the whole tile): fixed in PR 221. The first screen job failed: :8000 ran on a venv without
transformers (lead 8 restarted it on a synced one). A first real model's masks are mostly box-shaped.
**Next:** Compare and the per-frame view for instance models; an overlays button; "Fit to cameras" for instance
models (builder 9); a longer or tiled-differently run once more frames are reviewed.

## 2026-11-29 — Sprint S10 — Instance segmenter trainer, bite 1 (S10 builder 10, paused for budget)
**Branch:** sprint/10-instance-trainer (draft PR, not yet with QE)
**Done:** the `yoloxproto` trainer (D58) as a train job: YOLOX's trainer plus a cropped mask loss on the anchors
SimOTA matched, from the version's COCO outlines (moved with their boxes through crop, mosaic and flip); partly
checked frames per object (D121, Lead call, lead 8); Nano / Tiny + masks on the Train page.
**Broke/surprised us:** the Apple GPU check failed at 4.3e3 for the new branch (losses agreed): picking anchors from a
permuted copy of the coefficients gives wrong gradients on the Apple GPU; indexing in YOLOX's own layout gives 5e-4.
**Next:** full suite, then QE; then mask validation + the evaluate job (bite 2), Compare (bite 3). Handoff:
`builder10_handoff.md` in lead 6's notes folder.

## 2026-11-30 — Sprint S5 — Review labels: side bar, close-up per frame, double Enter (builder 12, D119)
**Branch:** sprint/5-review-sidebar
**Done:** mock from reefcheck_r1 frames 1-2 shown to Nick in this session's chat, approved (Enter option B); then Nick asked
for the bar on the left, fewer words and more space (Roboflow, Edge Impulse; layout now, styling later). Panel is a left side bar (viewer.js fits beside it via `data-inset`); close-up cleared on each frame and
set to the first object; `[` `]` close-up zoom; Space = raw frame; Enter / Enter / Enter = accept, every class fully
checked, next to do. Self-tested on a scratch app copy (synthetic project, port 8012).
**Broke/surprised us:** the close-up's `display: block` overrode `hidden`, which is why an old frame's mask stayed and a
broken icon showed. Enter ticked nothing on reefcheck_r1: its class is plain "urchin", outside D64a.
Then Tab / Shift+Tab through every object (PR 215) and, stacked on it, the frame list filter by class with
most / fewest first (D120, sprint/5-review-filter).
Then Tab keeps its place after X (sprint/5-review-tab-place): Nick lost his place on every delete.
**Next:** QE 14; Nick re-checks on reefcheck_r1 after merge.

## 2026-11-29 — Sprints S7 and S9 — D116 parts 2-4, D116a and D115: real images on the boards, scored (builder 11)
**Branches:** sprint/7-bench-images-pi (PR 203), sprint/7-bench-score (PR 205), sprint/7-bench-images-cameras,
sprint/9-eval-outside-test
**Done:** the Pi runs a card's real images (a tile in the agent's JSON line, raw outputs back; real LiteRT matches the
laptop byte for byte). "Score the images" decodes a run's outputs, compares them with the same int8 file on the laptop
and gives S9's figures, labeled "Urchinbot test split, not your frames" (the test split is now allowed and the default,
Nick via lead 6). The N6 and AE3 route (D116a) on the fake cameras: exact int8 bytes through predict's callable, one
exec per image over `mpremote mount`. D115: a model trained on Urchinbot is evaluated on Urchinbot's own test split;
m1: recall 0.671, precision 0.384, AP50 0.605 on 983 images.
**Broke/surprised us:** a job parameter named `python` becomes the worker's interpreter (the scoring job started in the
conversion environment); renamed. The eval image route did not take `images/<name>` files. OpenMV's ndarray input
truncates instead of rounding, hence the callable. m1's int8 file (builder 9's) misses urchins the float model finds on
the same tiles.
**Next:** a 1-image card per camera (lead 6); the int8 gap to builder 9.

## 2026-11-30 — Sprint S11 — 8-bit accuracy of trained models (D118) and the GPU check for ReLU6 (D65a) (builder 9)
**Branches:** sprint/11-yolox-relu6 (PR 209), sprint/11-int8-clamp (PR 210), sprint/11-relu6-mps (this PR)
**Done:** m1's full-int8 file scored AP50 0.030 against float's 0.605 on Urchinbot's test split. The cause: SiLU
activations 30-50x larger on a few calibration tiles set the 8-bit ranges. A clamp per conv block at p99.9, folded into
the int8 ranges, gives 0.465 with the N6 and AE3 placing it as before (m2 Tiny: 0.656 against 0.710). Int16 activations
match float (0.605) but compile for the AE3 only. ReLU6 Nano is a model type (PR 209). m3 (ReLU6) failed the trainer's GPU
check: ReLU6's gradients swing with rounding on any device (CPU float32 vs float64 0.33), the GPU is closer to float64
than the CPU; the check now measures both against float64 (D65a).
**Broke/surprised us:** with the clamp ops left in, the N6 ran 334 of 471 epochs in software (fixed by the fold). At 192 px
m1 still has 2 Swish layers in software on the N6. The scorer for 8-bit files is a scratch script (the evaluate job
does not load a TFLite file yet).
**Next:** m3 on the GPU (lead), then convert and score it; the evaluate job scoring a TFLite file.

## 2026-11-29 — Sprint S11 — A trained model converted for Pi / N6 / AE3 (builder 9)
**Branch:** sprint/11-trained-fit (PR 202)
**Done:** "Fit to cameras" on the model list: a trained YOLOX detector's best.pt is exported at 192 / 256 / 320 / 416
px into `models/<id>/fit/<key>/` and calibrated on 100 tiles of its own training split, cut as the evaluate job cuts a
frame. The Pi's QDQ file uses the same tiles. fit.json names the weights (sha256) and the calibration set. m1: all 12
cells convert, placement as the untrained Nano at every size.
**Broke/surprised us:** a 192 px file made a second time (after the pre-seed file fix) has a different sha256; cause
not known (the pre-seed file or onnx2tf's own run-to-run variation).
**Next:** m2 and m3 when their training ends; evaluate the 8-bit files on the laptop (S11 item 1's second half).

## 2026-11-29 — Sprints S10 and S7 — Segmenter (bites 1-2b) and D116 part 1 (S9 builder 7, rotating)
**Branches:** sprint/10-segmenter (PR 191, merged), sprint/10-segmenter-page (PR 193, merged), sprint/10-segmenter-eval
(PR 196), sprint/8-gpu-test-import (PR 189), sprint/7-bench-images (PR 199)
**Done:** the per-pixel segmenter (plainseg S / M) trains from `seg_masks/` with "other" (D114), on the Train page with
area classes and its own frame counts, and is evaluated as a job (IoU, cover error per class, largest object % error).
D116 part 1: a bench card's models also run on public outside images (Urchinbot's train or valid split; test waits for
Nick) after the seeded windows, prepared as the evaluate job does, raw outputs saved; fake board only.
**Broke/surprised us:** a frozen dataset version holds no outside test rows (my first REC assumed it did; corrected).
I gave QE a placeholder sha once (corrected at once). The 0.001 GPU-check limit I first picked for the segmenter was
wrong (agreeing devices differ by about 0.004); it uses YOLOX's 0.05.
**Next:** builder 6 takes over (handoff `builder7_handoff.md` in lead 6's notes folder): D116 part 3 (the Pi / N6 /
AE3 `infer` routes), part 2 when Nick answers, then S10 bite 2c (segmenter on Compare).

## 2026-11-29 — Sprint S8 — Outside data's attribution text travels with each model (builder 8)
**Branch:** sprint/8-attribution
**Done:** `outside.attribution_of` / `attributions`. The trainer's `outside_used` and a pre-trained start's
`sources` (with the parent's chain) carry {key, licence, attribution}. The model list and the Train page's model
record show it; older records get the text from SOURCES. A test ties SOURCES' text to THIRD_PARTY_LICENSES.
**Broke/surprised us:** the recorded verdict files hold no ready attribution sentence, only its parts (title, DOI,
licence id). The sentence in SOURCES and THIRD_PARTY_LICENSES is built from them, and `attribution_source` says
where each part is.

---

## 2026-11-29 — Sprint S8 — Review: most SAM objects first (S7 builder 6)
**Branch:** sprint/8-review-sam-sort
**Done:** the Review page orders frames by their SAM objects of one class, most first, with the objects that already
count and a running count toward the 150-200 target, and the row where it reaches each. Read only. Tested on a
synthetic project (fake SAM) through the page.
**Broke/surprised us:** SAM's urchins start untagged, so an urchin type's own count is 0 before review; its SAM
prompt's untagged urchins are counted beside it.

## 2026-11-29 — Sprint S7 — The AE3's "Failed to allocate tensors" is no room (S7 builder 6)
**Branch:** sprint/7-ae3-allocate-no-room
**Done:** a several-models load that hits the AE3's heap with ml.Model's "ValueError: Failed to allocate tensors" is
no room at each of the three loads, so a together card falls back to one after the other; any other ValueError is
still a fault. The stage scripts run in CPython with a stub ml, gc and time in the tests.
**Broke/surprised us:** on the AE3 a load that does not fit can raise ValueError, not MemoryError (cards 36b, 36d).
**Next:** a rig card to rerun 36b / 36d (the lead).

## 2026-11-29 — Sprint S8 — QE PR 125's carried items (S7 builder 6)
**Branch:** sprint/8-jobs-pr125-nits
**Done:** a late item after Cancel keeps "cancelling"; the pausing message never says "item n+1 of n"; a focused
Stop by field no longer freezes its job box (the box follows the job around the field's form). PR 125's pages opened
on a scratch copy with a running CPU training job: the job panel, the model line and the Models table followed the
run without a reload; Cancel asked first and "no" kept it running; Pause read "finishing epoch 20 of 40"; Cancel
while pausing ended it at once.
**Broke/surprised us:** live.js counted a focused button as a field being filled in, so a box froze after a Pause
or Cancel button took focus; now only fields count.

**Next:** lead 6's next item.

## 2026-11-29 — Sprint S8 — Carried QE items from PRs 65 and 71 (builder 8)
**Branch:** sprint/8-qe-carried-2
**Done:**
- A box left under 8 px after the crop becomes an ignore region instead of background.
- The recipe records `augment_key` beside the preset's name.
- The Datasets page's "what training will see" is cached per version, pick and file state.
**Broke/surprised us:** nothing. Training samples change where a box was cut under 8 px (by design), so a run from
before this does not replay byte for byte.
**Next:** lead 6's next item.

---

## 2026-11-29 — Sprint S7 — Bite 7c: the INA3221 meter kind (builder 8)
**Branch:** sprint/7-ina3221
**Done:** kind "ina3221" (address 0x40-0x43, channels 1-3, bus), read by the bench agent's new PowerMonitor (reused
from the earlier power_log.py: probe 0x5449 first, config 0x7527 with read-back). The laptop measures the Pi's clock
offset before and after and writes power.jsonl on its own clock, with power_meter.json. A meter that does not start
leaves the run "not measured". Tested with a fake I2C bus.
**Broke/surprised us:** nothing; the clock question QE 13 left open for a real kind is answered by the round trips.
**Next:** unit 2's config (channels from its wiring), smbus2 on its Pi, and a known-load check card (lead and rig
session). Then the attribution PR (branch sprint/8-attribution, ready).

---

## 2026-11-29 — Sprint S7 — Each inference kept, and builder 6's session end (S7 builder 6)
**Branch:** sprint/7-per-inference
**Done:** a card option keeps each inference's time on the board (N6, AE3, Pi, fake): p50, p95, p99 and the slow ones
(over 2 × the window median) per window in `timing.jsonl`, the times in `inferences.jsonl`, the figures on the card
page; off by default, a diagnostic on a camera. This session also built S7 bite 6 (6a PR 170, 6b PR 174, 6c PR 178:
several models on one camera, D108) and the refused-bootloader stop (PR 185, after card 37a).
**Broke/surprised us:** each PR here met a moved main several times; every DEV_LOG and DESIGN conflict was two new
entries in one place, kept both. One merge commit kept conflict markers (a script skipped the files); caught before
the push and amended.
**Next:** the rig cards for bite 6 and the overhead card for this option (lead 6).

## 2026-11-29 — Sprint S8 — Mosaic as a recipe option, off by default (builder 8)
**Branch:** sprint/8-mosaic
**Done:** `samples.make` can quilt four frames (the earlier v2 `_mosaic`, reused), on its own random stream; the
recipe keeps `mosaic` (default 0) and `mosaic_off_last` (10); the trainer draws a mosaic's frames from the same kind
(fully checked or boxes-only) and stops it for the last 10 epochs; the Train page has the field (YOLOX only).
**Broke/surprised us:** the earlier mosaic kept whole boxes of a frame whose pasted part was cut, so a box could sit on
a neighbour's pixels; here each box is cut to its pasted part (a synthetic test checks every box sits on its own colour).
**Next:** measure it on a real run (S9), then decide the default.

---

## 2026-11-29 — Sprint S8 — Pre-training's pace (S9 builder 7)
**Branch:** sprint/8-pretrain-pace
**Done:** timed each stage of the YOLOX step on a scratch copy of builder 4's Urchinbot run: YOLOX's SimOTA label
assignment on the Apple GPU took 1.0-1.2 s of a 1.6-1.8 s step (the network 0.02 s, the batch 0.4 s). It now runs on the
CPU for an Apple GPU batch (`app/train/yolox_mps.py`): the same matches, loss and gradients, 0.6-0.7 s a step.
**Broke/surprised us:** YOLOX's own "cpu" assignment mode is CUDA-only (`.cuda()`). Builder 4's epochs ran about 1 s a
step slower than this clean measure in most epochs (fastest epoch matched it); not measured why.
**Next:** the next long run shows the real epoch time; the 0.4 s batch is now the largest part of a step.

---

## 2026-11-29 — Sprint S8 — QE PR 120's cache points and the test_limits flake (builder 8)
**Branch:** sprint/8-qe-carried
**Done:**
- The outside-image cache lists its folder once per process: an index, with no glob per load.
- An unreadable copy or a failed write falls back to the original with one line in the job log, and after a failed
  write that process writes no more copies.
- DESIGN says what the cache costs on disk (9,644 copies = 5.2 GB, measured), that stale copies are never removed,
  and that a cold load gives the original's pixels.
- The flake in `test_a_job_runs_with_and_records_its_limits` is found and fixed: ms-rounded epoch stamps (see TRACKER).
**Broke/surprised us:** the flake was the test's own clock arithmetic: the worker's rest was never short.
**Next:** lead 6's next item.

---

## 2026-11-29 — Sprint S7 — A refused bootloader said as it is (S7 builder 6)
**Branch:** sprint/7-dfu-access
**Done:** after QE 13's card 37a check, `LIBUSB_ERROR_ACCESS` from dfu-util stops the card at the first refusal with
dfu-util's line and the udev-rule recovery, not "did not appear within 60 s". Fake N6 test (`dfu_access`).
**Broke/surprised us:** card 37a's agent.log held 58 refusals before the 60 s limit; the old words said the device
never appeared.
**Next:** the udev rule card (lead 6), then 37a again as a new card.

## 2026-11-29 — Sprint S7 — Bite 6c: the several-models headline per camera (S7 builder 6)
**Branch:** sprint/7-bite6c-headline
**Done:** "What runs where" and `/fit/report` read every real several-models run. Each combination lists its runs on
the board, and each camera's headline is "both at once", "one after the other" or "one kind only" where a run
exists (D108), else "not decided yet" (D107). Fake runs written by hand in the tests.
**Broke/surprised us:** no several-models run exists on the rig yet, so on real data every camera still says "not
decided yet"; the rig cards (lead 6) fill it.
**Next:** the rig cards; S7 bite 7 (power) adds the sequence's energy.

## 2026-11-29 — Sprint S9 — Bite 6: RF-DETR Nano as a laptop reference (S9 builder 7)
**Branches:** sprint/9-rfdetr (6a, PR 181, merged), sprint/9-rfdetr-eval (6b, PR 182); before them, sprint/9-compare-shared
(PR 179, QE's 175 nit: the side by side counts only the classes every model scored)
**Done:** 6a RF-DETR Nano on the Train page (256 / 384 px, from scratch), trained on the CPU in its tool environment
(the train job runs on that environment's python; the trainer is the YOLOX trainer's loop with RF-DETR's network, loss and
optimizer groups), with the network refused and counted (QE PR 181), D94a (partly checked frames left out, recorded and
named on Compare). 6b its predictor, in the same environment, so it lines up on the Compare page. Self-test on the scratch
app: Estimate (43 s per epoch on 84 synthetic frames), two 1-epoch runs, both evaluated, Compare with differences,
charts and verdicts.
**Broke/surprised us:** the Apple GPU aborts inside RF-DETR's training step (CPU only). RF-DETR's `training` package
imports PyTorch Lightning, which the tool environment does not have (its param groups are loaded by file). The test
fixture's 5 px urchins fall under the sampler's 8 px minimum at a 128 px canvas, so a separate in-environment check runs
on 50 px boxes. I once edited bite 6 files in PR 179's checkout while its suite ran; that run was discarded and 179's
suite run again in a clean worktree.
**Next:** QE on 182. RF-DETR's published COCO weights wait for Nick (via lead 6); until then, scratch only.

---

## 2026-11-29 — Sprint S8 — The full pre-training run on Urchinbot is done (S7 builder 4)
**Branch:** sprint/8-pretrain-result
**Done:**
- Job 2 (scratch app on :8010) was resumed at 4:31 AM, after the ReefCheck SAM job on Nick's app had ended. It finished
  at 2:55 PM: 120 epochs, model `m1-yolox-nano-conv-256-c1`, val recall 0.677, precision 0.392, loss 4.52.
- DESIGN §Bench results has the second half (epochs 66-120: 10.4 h, median 682 s an epoch; 22.2 h in all). TRACKER
  S8's "a full pre-training run on Urchinbot" is closed.
**Broke/surprised us:** nothing. The pace did not change after the resume, so the open pace item stands.
**Next:** S8's pre-training pace item (what sets about 2.7 s per step), before the next long run.

## 2026-11-29 — Sprint S7 — Docs: telemetry item closed, the n = 2 sweep, D109-D112 (builder 8)
**Branch:** sprint/7-docs-n2
**Done:**
- TRACKER's telemetry-store item is closed. The laptop store and the SSD evidence copy are checked gone; the Pi store's
  deletion is per lead 6's notes.
- DESIGN gets the n = 2 sweep table (Pi, AE3 /flash, AE3 ROMFS0 at 4 sizes, run 1 beside run 2, from each run's
  timing.jsonl; every size within 0.62 %) and Lead calls D109-D112 (27c counts; the update rule; unit 2;
  several-models cards use the page's pick).
**Broke/surprised us:** PRs 176, 177 and 180 had put bench unit names into DESIGN, DEV_LOG, TRACKER and two comments,
against SPEC's "no unit names in git". This PR replaces them with "the bench rig" and "unit 2". Git
history and those PRs' bodies still hold the names; that is lead 6's call.
**Next:** lead 6's next item.

---

## 2026-11-29 — Sprint S7 — Per-unit N6 base (D82i), before card 37 (builder 8)
**Branch:** sprint/7-n6-base
**Done:** `[bench.units.<unit>.n6_base]` (the unit's N6 alt 3 read-back path, sha256, firmware). A unit with one builds
our ROMFS0 image on its entries and ends every N6 card on exactly it; stock v5.0.1 is refused there. The card records
the base and Run refuses a changed one. Units without it (the bench rig) are unchanged. Tested on the fake N6.
**Broke/surprised us:** a timing card on a base unit was at first refused by the old rule "only a restore-only card
can name the backup"; the rule now applies only to the rig's base.
**Next:** card 37 (lead 6) once Part B's read-back passes QE; QE 13's v2 nit (check the board's alt 3 against the base
before any write) is not in this bite.

---

## 2026-11-29 — Sprint S7 — Bite 7: the power add-on on a fake meter (builder 8)
**Branch:** sprint/7-power (7a, PR 176), sprint/7-power-b (7b, on 7a's head)
**Done:**
- 7a: a meter per unit under `[bench.meters.<unit>]` (kind, address, channels per board, hz), with pluggable kinds
  (only "fake" built) and `power.jsonl` per metered run. Each window carries `t0`/`t1`, with an 11 s idle wait before
  it only when a meter is listed. Gross and net mJ per inference come from D86's formula. A run with no meter, no
  channel or several models says "not measured" with why, and a metered one says "not validated".
- 7b: a power-over-time chart under each metered run, a known-load check card (saved pass or fail; a pass validates
  later runs on that channel), and energy on What runs where. Lead calls D86a and D86b (lead 6).
**Broke/surprised us:** the fake board answers at once, so a fake-metered window had no rows inside it. The page said
"not measured" with why. With the fake meter on, a fake window now lasts 0.5 s.
**Next:** a real meter kind once Nick gives unit 2's N6 monitor chip and channel; until board-side marks exist,
every energy number says "window mean, includes session overhead".

---

## 2026-11-29 — Sprint S9 — Bite 5: Compare (S9 builder 7)
**Branches:** sprint/9-compare (5a, PR 172), sprint/9-compare-eval-on (5b, PR 173, on 5a), sprint/9-compare-page
(5c, on 5b)
**Done:** 5a `app/evaluate/compare.py`: test sets (an eval key without `-b<sha>`), a model's eval on one, D92's paired
bootstrap on the eval's own draws with the rank floor, D93's differences and leak flag. 5b `run.params(test_set=)`:
a model scored on another model's test set (another version, or more classes), keyed by the set. 5c the Compare page:
figures with intervals per class, one SVG chart per figure, pair verdicts with reasons, "Evaluate on this test set",
the same frames side by side in the large viewer. Self-test on a scratch app (:8041, synthetic project in
`~/NereusData/urchin_detector_pipeline/scratch/compare_selftest/`, fake predictor): 3 models, a leak flagged, the
missing model evaluated from the page through the real job, 27 pair verdicts, 10 charts, the viewer with 3 overlays.
**Broke/surprised us:** the model list and the combined view never loaded `live.js`, so their job box did not follow
an evaluation (fixed in 5c). Side-by-side labels ran together on 64 px synthetic frames (each panel now as wide as its
label).
**Next:** QE on 5c (173 merged after QE's FAIL was fixed: own-set evals only on the model list and the combined view); bite 6 (RF-DETR Nano as a laptop reference) is the next S9 item.

---

## 2026-11-29 — Sprint S7 — Bite 6b: several models, the real boards' scripts (S7 builder 6)
**Branch:** sprint/7-bite6b-boards (on PR 170's head)
**Done:** the N6 and AE3 run `together` and `sequence` in one exec of three stages (every `ml.Model` kept alive, or
each loaded, timed and freed in turn, timed as a whole); a MemoryError is `no_room`; each model's input checked
(D83a). The Pi agent's `op_together` / `op_sequence`. Fake N6, fake AE3 and the local agent tested.
**Broke/surprised us:** a fake AE3 that resets mid-window gives `restore_failed` (our files cannot be removed from its
bootloader), as a plain window does. QE 13 FAIL at 1cb1b65: a sequence held every model's input image through its
timed stage (more memory than one model at a time) and had no MemoryError catch there; both fixed, and the Pi's
VmHWM is now `process_hwm_bytes`, apart from the cameras' peak.
**Next:** the rig cards (lead 6), then S7 bite 6c (the headline per camera).

## 2026-11-29 — Sprint S7 — Bite 6a: several models on one camera, the runner (S7 builder 6)
**Branch:** sprint/7-bite6-several
**Done:** a "Several models" card (2 or 3 files): each window loads them together in one script with the peak memory,
or, after the first `no_room`, loads, runs and unloads them one after the other in one script, timed as a whole;
`several.jsonl` per run, apart from `timing.jsonl`; the card page shows how it ran, one inference of each model
(median, spread), each model, loads + unloads, peak and lowest free memory. Fake board only (`heap`, `load_ms`,
`unload_ms`); the real boards answer `not_built`.
**Broke/surprised us:** a camera card today loads one `ml.Model` per exec, so "stored together" was never "loaded
together" in memory: that is what bite 6b's scripts add.
**Next:** S7 bite 6b (the real boards' scripts), then 6c (the headline per camera).

---

## 2026-11-28 — Sprint S7 — Bite 8b: the one-page "what runs where" report (S7 builder 6)
**Branch:** sprint/7-bite8b-report (on PR 167's head)
**Done:** `/fit/report`, linked from "What runs where": per kind and camera the headline, each running candidate with
its measured ms (else its estimate), each that does not run with its reason; what it decides (trained per camera,
"timed on the board" or "compiler result only"); several models per camera: "one kind only" / "no kind runs" where the
compiler results settle it, else "not decided yet" until bite 6, beside the stored-together answer. Self-test on the
scratch app with bench_app's and bench_app_2's fit results and bench runs (read only): all three kinds run on all
three cameras by the compiler; only the detector is timed (Pi and AE3); every camera "not decided yet", 4 of 4
combinations stored together.
**Broke/surprised us:** nothing.
**Next:** S7 bite 6 (several models, board half) decides the several-models headline; it needs rig cards.

---

## 2026-11-28 — Sprint S7 — Bite 8a: measured numbers on "What runs where", by input size (S7 builder 6)
**Branch:** sprint/7-bite8-measured
**Done:** `app/fit/measured.py`: per candidate and board the bench's median ms, spread, memory (camera: what the load
took, lowest free heap; Pi: peak VmHWM), the compiler's estimate (ROMFS0: the /rom compile's), "energy not measured",
each linked to its card and run; S9 7b's run rule reused, so a figure equals the combined view's; diagnostics listed
apart (D83i). The main cells list measured candidates; a new by-input-size table (bite 9's row key) says "does not
fit" with the reason. Self-test on a scratch app reading bench_app and bench_app_2 (read only): AE3 192/256/320/416 px
/flash 15.00 / 25.58 / 40.61 / 70.55 ms against estimates 16.24 / 28.11 / 43.24 / 73.29; Pi (LiteRT, 4 threads) 192 /
320 / 416 px 12.82 / 32.89 / 56.39 ms; the N6 has no candidate timed yet.
**Broke/surprised us:** nothing. On the AE3 at 416 px ROMFS0 timed faster than /flash (65.80 against 70.55 ms) though
its estimate is higher; one run each, not explained here.
**Next:** bite 8b, the one-page report.

---

## 2026-11-29 — Sprint S7 — Bite 9: YOLOX Nano + P2 through fit and convert (builder 8)
**Branch:** sprint/7-yolox-p2 (PR 171)
**Done:** `app/modeldefs/yolox.py`: variant `strides: "p2"` (Nano only), YOLOX's own PAFPN with one more top-down step
to stride 4 and YOLOX's own head at strides 4/8/16/32; four sweep sizes as candidates. Tests: four maps; with plain
Nano's weights the stride-8/16/32 maps equal plain Nano's. 24 real convert jobs on a scratch app (:8040, own data
folder): every P2 cell converts and places fully (N6 131 + 3 + 0, AE3 439 NPU + 0 CPU, Pi all built in); 4.05× the
output cells; Vela's estimate about 1.8× plain. Plain Nano's 8-bit files are byte-identical to the rig's. `/fit` shows
the P2 rows beside plain Nano (browser). Suite: 802 passed, 3 skipped.
**Broke/surprised us:** nothing. The N6's compiler memory grows 2.4-3.4× (4.3 MiB at 416 px).
**Next:** QE PR 171; then the lead's rig cards for P2 beside plain Nano.

## 2026-11-28 — Sprint SC — Bite 4: Re-screen and a threshold from accepts (SC builder)
**Branch:** sprint/sc-bite4-rescreen (on PR 165's head)
**Done:** job kind `rescreen` (`app/screen/rescreen_worker.py`): every screened still missing one of the classes'
prompts gets it from its stored top-32 patch features through OWLv2's class head (`Owl.rescore`), with no decode and no
image pass; filled prompts are listed in the still's `rescored`; stills.jsonl rewritten atomically per video. The
threshold offer (D103, `suggest.offer`): the one keeping 90 % of the stills inside accepted spans of the class, shown
only after at least 5 accepted stills and one reject, with how many rejected stills it would still keep; Apply sets it.
Re-screen button and job box on Pick clips. 3 tests. Browser self-test on the scratch app with the stand-in model.
**Broke/surprised us:** my scratch index from an early bite-1 build had `.npy` features (before the `.npz` change), and
Re-screen stopped on it with a plain error; merged code never wrote `.npy`, so I rebuilt the scratch index rather than
add a reader for it.
From QE PR 165's notes: a suggestion counts as decided once decisions of its class cover half of it, measured on the
suggestion each decision was made on (`of_start_s` / `of_end_s`, recorded when it was trimmed), so a small earlier
reject no longer hides a much larger later suggestion, while a trimmed accept still settles its own. Rebased on the
QE fixes of PRs 164 and 165.
**Next:** QE; the real-OWLv2 run after SAM job 111 ends (D105), with acceptance (a)-(c) timed on the real model.

---

## 2026-11-28 — Sprint SC — Bite 3: review and accept suggestions (SC builder)
**Branch:** sprint/sc-bite3-accept (on PR 164's head)
**Done:** `app/screen/accept.py`: accept adds only the parts of a suggestion outside every clip already in clips.json
(hand-marked or accepted earlier), drops parts under 0.5 s, notes them `auto: <class> <score>`, and never changes a
clip; reject adds nothing; every decision in `<project>/screen_decisions.json`, so a decided suggestion is not offered
again (bite 4 reads them, D103). On Pick clips: click a blue suggestion, `I` / `O` trim it, `A` accepts, `X` rejects,
Esc lets go; "Accept all" per class over every video; one lane per class on the timeline so overlapping classes can
each be clicked. 6 tests. Browser self-test on the scratch app with the stand-in model (trim + A, X, Accept all).
**Broke/surprised us:** two classes' bands on one strip hid each other; they have a lane each now.
QE PR 165 fix: `screen_decisions.json` goes through the same helper as the class list (`app/screen/jsonfile.py`): an
unreadable file stops A, X and Accept all with its message, is never saved over, and "Set it aside" keeps it as
`.bad-<time>`; rebased on PR 164's fix.
**Next:** QE; the real-OWLv2 run after SAM job 111 ends (D105); bite 4.

---

## 2026-11-28 — Sprint SC — Bite 2: suggested clips on the timeline (SC builder)
**Branch:** sprint/sc-bite2-suggest (on PR 163's head)
**Done:** `app/screen/suggest.py`: D102's rule (hits at the threshold, default 0.24; joined under 6 s; padded 2 s; at
least 4 s; inside the video; clips that touch once padded become one); a class scores the best of its prompts; a
near-duplicate takes the scores of the screened still before it (QE PR 163). The screen's classes in
`<project>/screen_classes.json` (default: the object classes, one per prompt set, so one "urchin"). The panel on Pick
clips: name, prompts and a threshold slider per class, "N clips, M min" live, add / remove; Suggest screens the
classes' prompts; suggestions drawn blue under the hand-marked bands; a Re-screen hint for classes with no scores; the
last job's wall time with the model load. 8 tests. Browser self-test on the scratch app with the stand-in model.
**Broke/surprised us:** nothing.
QE PR 164 fix: an unreadable `screen_classes.json` is shown on the page, never saved over, and kept as `.bad-<time>`
by "Set it aside" (`app/screen/jsonfile.py`); a broken classes.yaml answers GET /clips/suggest with its message; the
slider goes to 1.0; TRACKER boxes ticked.
**Next:** QE; bite 2 merges only after the real-OWLv2 run (D105), first thing after SAM job 111 ends.

---

## 2026-11-28 — Sprint SC — Bite 1: the screen job and its index (SC builder)
**Branch:** sprint/sc-bite1-screen-job (on PR 162's head, 0feabca)
**Done:** `app/screen/`: keyframes only at 960 px (`ffmpeg -skip_frame nokey`, times from `showinfo`); one still per
2.5 s window, the sharpest by Extract's blur score, near-duplicates dropped by Extract's dHash rule; OWLv2 whole frame,
one pass per still (scores per prompt; top-32 patch features, 32 × 768 float16, and the pooled embedding, 768 float32,
per PR 162's QE fix); job kind `screen` (pause, resume,
cancel, schedule); index under `<project>/screen/`; a "Suggest clips" box on Pick clips (classes, Screen, its job, time
against footage). OWLv2 runs in the app's environment (D104: `transformers==5.24.1` fits torch 2.10.0; the full forward
gave the PoC's scores to 4 decimals on 6 stills). 10 tests with a stand-in model; browser self-test on a scratch app
with the stand-in on 2 Reef Check videos (read only): run, Pause, Resume, done; no still screened twice.
**Broke/surprised us:** D101 said 512 floats per patch; OWLv2 base's `image_embeds` are 768 (fixed in DESIGN). Pick
clips never loaded `live.js`, so a job box there did not update. SAM job 111 holds free memory near its 2 GB guard, so
no real OWLv2 run was safe; the real-model self-test and timings wait for it.
**Next:** QE PR 163 fix 1 settled by Lead call D105 (merge on the stand-in; the real-OWLv2 run first thing after SAM
job 111 ends, before bite 2 merges); QE's three notes went to bite 2; bite 2 on the stand-in meanwhile.

---

## 2026-11-28 — Sprint SC — Plan: Suggest clips, an automatic mode of Pick clips (Build 1 lead)
**Branch:** sprint/sc-suggest-clips
- Nick approved building automatic clip screening (Build 1 lead's chat, 2026-11-28, about 4:35 PM, a message typed mid-turn: "once you answer me there, you are approved to build this"). Added sprint SC to TRACKER
  (4 bites, acceptance (a)–(e), demo) and Lead calls D100–D103 to DESIGN.
- Proof of concept (outside git, `~/NereusData/urchin_detector_pipeline/research/screen/`): OWLv2 whole frame AUC 0.93
  at 0.63 s per still; fast mode 0.95 at 1.33 s; Grounding DINO 0.49–0.57; a classifier trained across videos 0.33–0.81 (whole frame).
- Nick found 1.2× footage time too slow. Measured: decoding every frame was most of it (165 s for a 182 s 4K clip);
  keyframes only took 0.87–8.6 s on 4 videos (`research/screen/keyframes.json`). D100: keyframes + whole frame, about 0.3× footage time (estimate; SC
  acceptance (a) and (b) measure it).
- Next: QE on this plan PR, then an SC builder from bite 1.
## 2026-11-28 — Sprint S7 — D83i: only the plain timing script is compared (S7/S9 builder 6)
**Branch:** sprint/7-comparable-timing (on PR 160's head)
**Done:** `run.diagnostic(card)`: per stage, free first and the probe make a run a diagnostic; `run.summary` says so; the
card page labels it; the combined view leaves it out of ms per tile and lists it in the cell ("only diagnostic runs"
when a board has nothing else). D99 (2)'s per-stage fallback is gone. An end-in-exec card's windows stay comparable.
**Broke/surprised us:** nothing.
**Next:** QE.

---

## 2026-11-28 — Sprint S9 — Bite 7b: the combined view, sensor width × tile size (S7/S9 builder 6)
**Branch:** sprint/9-combined-view (on PR 159's head)
**Done:** `/p/<name>/sizes` (`app/evaluate/combined.py`): per class, each sensor-width eval with its tile, tiles per
frame, share within ±20 % and its interval, ms per frame on the Pi, N6 and AE3 (tiles × the bench's ms per tile), and
recall by urchin size; sorted, with no pass or fail; Evaluate at the widths not done yet. D99 (Lead calls): bench runs
from `[evaluate] bench_data_dirs`, done real runs only, one exec first, per stage as a labeled fallback; on the Pi
LiteRT first, then the most threads. Self-test (:8032, a copy of the bite 3 scratch data, the two bench folders
read only): 11 finished bench runs found; the 256 px model's rows show the AE3's 25.58 ms × tiles, and "not timed" for
the Pi and N6 (no 256 px run there).
**Broke/surprised us:** the scratch test frames are 640 px, so no real simulated width fits them; the widths are
exercised in the unit tests with small stand-ins, as in bite 7a.
**Next:** QE.

---

## 2026-11-28 — Sprint S7 — D83g, D83h: the end in the last exec by default; the end window apart (S7/S9 builder 6)
**Branch:** sprint/7-ae3-end-default (on PR 158's head)
**Done:** lead 2's two calls after Q3: an AE3 /flash one-exec card ends in its last exec unless it asks for a new
session (End: default / on / off; Q1 and Q2 cards default to a new session); such a card times one window more, the
end window, kept out of the median and spread and shown apart on the card page. Self-test on :8031 (fake unit): a
default AE3 card shows the end row, runs 3 + 1 windows, and lists "end window (apart, not in the median)".
**Broke/surprised us:** with D83's 3 windows, leaving the last out would have left no median: hence one more window.
**Next:** QE; then S9 bite 7b.

---

## 2026-11-28 — Sprint S7 — Bite 5b-ii-b: AE3 cards on the ROMFS0 route (S7/S9 builder 6)
**Branch:** sprint/7-ae3-romfs0-cards (on PR 157's head)
**Done:** `[bench] ae3_dfu_serial`; an AE3 card's route (/flash or ROMFS0) on the form, the card and run.json; AE3
`rom_models`; an AE3 restore-only card (the backup's ROMFS0 back, read back, booted: QE 12's must-carry); `open_board`
passes the route and the serial (an unpinned AE3 on ROMFS0 is refused); stop hints on that route. Self-test on a
scratch app (:8031, fake unit): a ROMFS0 card and a restore-only card saved, reviewed and run (done); a plain file on
ROMFS0 and an N6 with a route refused with their reasons.
**Broke/surprised us:** a made-up 24-hex serial in a test tripped the repo's serial guard; it is built at run time now.
**Next:** QE; the rig session sets `ae3_dfu_serial` in the bench app's config; the lead's AE3 restore-only card.

---

## 2026-11-28 — Sprint S7 — The session-hang probe, Q0-Q2 (S7/S9 builder 5)
**Branch:** sprint/7-ae3-session-probe (on PR 156's branch)
**Done:** a card's `probe_sessions` k before (Q0) or after (Q1) the windows, each session's seconds, exit code and
words in `sessions.jsonl`, the first stall stops the card; `free_first` (Q2) ends each window's exec with
`del m; gc.collect()`. 6 tests.
**Broke/surprised us:** the agent's own `find()` opened one more session than asked for; the sessions op now reuses
the known port, since every extra session is another chance of the very stall being counted.
**Next:** QE; the lead writes the Q3, Q0, Q1, Q2 cards; then 5b-ii-b.

---

## 2026-11-28 — Sprint S7 — The session-hang probe, Q3 (S7/S9 builder 5)
**Branch:** sprint/7-ae3-end-in-exec (on PR 155's branch)
**Done:** a card's `end_in_exec` (AE3, /flash, one exec): the last timing frees the model, removes our file, lists
/flash and resets inside its exec; the agent accepts the reset only after the marker; agent.log has each call's start
and duration. 5 tests on the fake AE3.
**Broke/surprised us:** 17b's agent.log timestamps are end times; read as start times they showed a "10 s soft reset"
that is not there.
**Next:** QE; Q0-Q2 (short sessions × k).

---

## 2026-11-28 — Sprint S7 — Bite 5b-ii-a: the AE3's ROMFS0 route, agent and board (S7/S9 builder 5)
**Branch:** sprint/7-ae3-romfs0-route
**Done:** the agent's DFU steps shared by the N6 and the AE3 (alt 6, TOC boot, alts 0 and 7 refused); `AE3Board`'s
ROMFS0 route (backup entries + ours at 16, /rom files only, restore of the backup's ROMFS0, `use_rom`); the fake AE3's
bootloader; 8 tests. Laptop check with the real backup and the 320 px /rom file.
**Broke/surprised us:** nothing.
**Next:** QE; 5b-ii-b (config, card, worker); the session-hang probe after QE 12's review.

---

## 2026-11-28 — Sprint S7 — D82h (an N6 load on stock builds on the stock entries) and D83f (one exec by default) (S7/S9 builder 5)
**Branch:** sprint/7-n6-stock-base
**Done:** `N6Board.base`: a card that ends on stock (D82g, a real unit's default) builds our ROMFS0 image on the stock
image's entries plus ours; one that ends on the backup on the backup's. Three tests on the fake N6. Laptop check with
the real stock image and the N6 YOLOX Nano 256 file: 18 entries, 13.8 MB of 24 MiB, re-encodes to itself. D83f: an
N6 or AE3 card times in one exec unless its new "per stage" box is ticked; cards saved before keep per stage.
**Broke/surprised us:** nothing.
**Next:** QE; then 5b-ii (the AE3's ROMFS0 route).

---

## 2026-11-28 — Sprint S7 — Bite 5b-i: the AE3's /rom file (S7/S9 builder 5)
**Branch:** sprint/7-ae3-romfs0
**Done:** the AE3 compile step also makes the /rom file with OpenMV's /rom Vela config (RTSS_HP_SRAM_OSPI) in
`targets/ae3/rom/`, recorded in `fit.json` as `rom`. Known-good: the earlier nano's 8-bit file reproduces the AE3's
own /rom entry byte for byte. Facts for 5b-ii (alt 6, 16-byte alignment, the backup re-encodes) in DESIGN.
**Broke/surprised us:** the AE3's ROMFS0 holds the earlier work's two stage1 models next to OpenMV's 20 files, and the
partition past the image is not erased.
**Next:** QE; 5b-ii, the ROMFS0 write route.

---

## 2026-11-28 — Sprint S9 — Bite 3: the per-frame view of an eval (S7/S9 builder 5)
**Branch:** sprint/9-per-frame-view
**Done:** `app/evaluate/frames.py` and `/p/<name>/models/<id>/eval/<key>`: every test frame worst first (summed count
error; or missed + false; or by name), per class true / predicted / found, the large viewer with true and predicted
boxes drawn (found / missed, matched / false); linked from the model list. Self-test on a scratch copy of the S9 bite 7
data (`scratch_s9_bite3`, :8030): plain and sensor-width evals render; the view's counts give `metrics.json`'s recall
and precision exactly for all three evals.
**Broke/surprised us:** nothing.
**Next:** QE; PR 151 has main merged and QE 11's one-exec timeout nit folded in, back to QE.

---

## 2026-11-28 — Sprint S7 — The hang probe's "one exec" option (D83e) (S7 builder 4)
**Branch:** sprint/7-one-exec-probe (from PR 148's head)
**Done:** a camera card may time in one exec (D83e, Lead call): the agent joins the stages into one mpremote session,
reads every marker, and names the last one that came on a failure. Card option, card page row, fake AE3 support, tests.
**Broke/surprised us:** nothing.
**Next:** QE; the lead's card P1 (AE3, 320 px, one exec).

---

## 2026-11-28 — Sprint S7 — Card 10's job faults; the N6 ends each card on stock ROMFS0 (D82g) (S7 builder 4)
**Branch:** sprint/7-card10-faults (from PR 145's branch)
**Done:** QE 11's three job faults from card 10: a stage that printed its marker and then hung is reported so
(`printed` in run.json); by-id port names masked everywhere; a restore_failed hint for a board on USB with no raw REPL.
D82g: the N6's restore target is OpenMV v5.0.1's own romfs0.img for a real unit; the October backup is its undo. A restore-only card may name the October backup as its target (QE PR 148: SPEC 9), tested full length. QE PR
145's nits: the end note per board (the AE3's /flash files, not ROMFS0); the by-id port (masked here); the suite-wide
guard: shims for ssh, scp, mpremote, dfu-util and usbreset go first on PATH, and a test that reaches one fails. QE 11's
race in the model list's stale test: it waits for the job to be done before pressing Evaluate again.
**Broke/surprised us:** nothing; the old "from the backup" wording is kept, the target's name filling it in.
**Next:** QE; the lead's question whether a load should build on the stock image's entries now (TRACKER).

---

## 2026-11-28 — Sprint S7 — The rig power cycle as a tool (S7 builder 4)
**Branch:** sprint/7-rig-power-cycle
**Done:** `app/bench/power.py` and a "power cycle" Pi card: the UPS checks, wake_time 2 (not saved), shutdown, the
wait for a new boot, the checks after (services, one AE3 and one N6 by kind), every file in the run folder, two rig-log
changes; FakeRig for the fake unit and the tests. RESTORE.md gained the procedure (outside git).
**Broke/surprised us:** nothing.
**Next:** QE; the rig session runs the first power-cycle card when one is needed.

---

## 2026-11-28 — Sprint S7 — Bite 9: YOLOX Nano at 192 and 416 px as fit candidates (S7 builder 4)
**Branch:** sprint/7-yolox-input-sizes
**Done:** the "What runs where" page offers YOLOX Nano at 192, 256, 320 and 416 px (Tiny keeps 256 and 320), for the
tile-size sweep (D96). Both new sizes build untrained in the conversion environment with the expected maps (192 px:
24/12/6 cells; 416 px: 52/26/13).
**Broke/surprised us:** :8015 was another session's app; the self-test moved to :8016.
**Next:** QE; then the rig session runs the four fits on :8020.

---

## 2026-11-28 — Sprint S7 — Bite 5a: the AE3's /flash route (D82) (S7 builder 4)
**Branch:** sprint/7-ae3-route
**Done:** the agent's AE3 (asked by `omv.board_type()` on its own port only) and `AE3Board`: a load copies the model to
`/flash/nb_<name>.tflite` after the heap check, the space check and a refusal of any name already there, then checks
its size and sha256 on the board; timing is the N6's stages on /flash; the card ends with our file removed and a hard
reset; `open_board` gives a real unit's AE3 its board. Fake AE3 (`tests/fake_ae3.py`) and the tests.
**Broke/surprised us:** five tests said "AE3 not built yet"; one of them, once the AE3 had a route, reached `ssh` on
the laptop ("Could not resolve hostname h"). It now drops the AE3 from [bench] before the run, so nothing reaches
ssh. The suite-wide guard against ssh, scp, dfu-util and mpremote from PATH is still an open TRACKER box.
**Next:** QE; then 5b (the AE3's ROMFS0 route) and the lead's first AE3 card (YOLOX Nano vs 26.4 ms).

---

## 2026-11-28 — Sprint S9 — Bite 4: the model list, with the stale-eval check (S7 builder 4, for S9)
**Branch:** sprint/9-model-list
**Done:** `/p/<name>/models`: every model with kind, type, size, data, date, latest scores, file size and status from
its files (trained → evaluated → converted → bench tested); a stale eval is called out and Evaluate adds a new
eval beside it (`-b<sha>`); notes; archive hides, never removes; Evaluate starts bite 1's job. QE PR 141's two
wording nits are fixed (bins across mixed source widths; D96 cites :99-101).
**Self-test:** scratch app :8013 on a copy of the demo's `s8_squares` (CPU limits; SAM held the GPU on :8000): three
models listed; Evaluate on m2 → done on CPU, scores shown; a note saved; m3 archived ("1 archived model hidden");
a changed `best.pt` → "Stale"; Evaluate again → a second eval `-b9a44e1f4` beside the old one, note gone.
**Broke/surprised us:** the first stale note said "Evaluate again", but Evaluate refused ("already evaluated"):
fixed with the `-b<sha>` key before the PR.
**Next:** bite 3, the per-frame view.

---

## 2026-11-28 — Sprint S9 — Bite 7a: the evaluate job at simulated sensor widths, recall by urchin size (D96) (S7 builder 4, for S9)
**Branch:** sprint/9-sim-sensor-widths
**Done:** an evaluate job may name a sensor width (1280, 1920, 2560, 3840, or the source's own width when wider). The
test frames are resampled to it and tiled at its native pixels; the eval sits beside the plain one (`-w<W>`), and
`metrics.json` adds recall by the urchin's shorter side in px (quartile bins of each class's own boxes). D96's
citation now points at `build2_spec.md` :85-86 and :99-101.
**Self-test:** the real YOLOX path on a scratch copy of the demo's `s8_squares` (frames are 640 px, so the widths were
set to 320/480/640 for the test): four evals done; the same 17 class-1 objects sit in bins of 4/3/5/5 at every
width while their px ranges scale (23-36, 34.5-54, 46-72 px); tiles 12/36/72.
**Broke/surprised us:** no labeled test frames 1280 px or wider exist yet, so the real widths are only in unit tests.
**Next:** bite 7b, the combined view (needs S7 bite 9's ms per tile).

---

## 2026-11-28 — Sprint S5 — Repo licence: Apache-2.0
**Branch:** sprint/5-license
- Done: Nick, Build 1 lead's chat 2026-11-28: "Go With Apache is that aligns woth my use case". `LICENSE` = the Apache
  License 2.0 text as published at https://www.apache.org/licenses/LICENSE-2.0.txt (202 lines, sha256 cfc7749b…3d30),
  unchanged; README "Licence" section (SAM 3 keeps Meta's SAM License, `THIRD_PARTY_LICENSES`); SPEC Q35 and the
  Build 2 "Waiting for Nick" line now quote his answer.
- Broke: nothing (docs only). Next: QE.

## 2026-11-28 — Sprint S5 — Fix: accepting a frame ticks "fully checked" (D64a)
**Branch:** sprint/5-accept-checks
- Done: Nick, 2026-11-28 (lead's chat; "ho with suggestion" for this item, "Go with suggestion" for urchin vs
  anemone): `Enter` (accept) also marks every urchin type and sea
  star fully checked, unless the reviewer unticked that class on this frame (newest tick / untick step in the review
  log). Hand ticks kept; undo takes the new ticks back. `state.auto_checked`; page hint updated. Recorded D49a (urchin
  vs anemone: the spec's higher-score rule stays) and D64a; SPEC: both answered, the "fully checked" waiting item closed.
- Self-test: scratch project, one frame: ticked then unticked red urchin, `Enter` → purple, black urchin and sea star
  ticked, red not; `Z` → none ticked, not accepted.
- Broke: nothing seen. Two older tests' expected `checked` lists now include the auto ticks.

## 2026-11-28 — Sprint S8 — The first long Urchinbot pre-training run, halfway (S7 builder 4, for S8)
**Branch:** sprint/8-pretrain-job2-docs
**Done:** job 2 on a scratch app (:8010) trained YOLOX-Nano on Urchinbot for 65 of 120 epochs (11.8 h of epoch time),
val recall 0.371 → 0.643, precision 0.239 → 0.386, and was paused at 9:41 AM for the ReefCheck SAM job. Results in
DESIGN §Bench results; TRACKER has its status, a box for the pace, and QE 10's four PR 125 nits.
**Broke/surprised us:** the shrunk copies did not change the pace (about 2.7 s per step against 3 s before). The
pause timer's plain POST got a 403 (the app's origin check), so the pause went through the browser.
**Next:** resume job 2 when job 111 has ended; record the finished run.

---

## 2026-11-28 — Sprint S7 — The N6 on stock OpenMV ROMFS0: whole-image cards (D82f, bite 4c) (S7 builder 4)
**Branch:** sprint/7-n6-stock-romfs
**Done:** an N6 card may name a whole ROMFS0 image (OpenMV v5.0.1's `romfs0.img`), checked on save and before the
write; `N6Board.load_image` writes it by the alt 3 route, times its /rom models, and the card ends with the backup
restored. Card form and card page show it. Found, from the rig eval of 2026-10-23: the board's firmware is our own
October build (stock v5.0.1 plus the tag25h9 `#define`). Its ROMFS0 is not v5.0.1's, so the stock model area goes first.
**Self-test:** fake N6 (the stand-in image written, timed, backup put back; four checks send nothing), fake-unit runs
(an image card runs and restores; one with nothing timed; a changed image refused at run), card page in the browser.
**Broke/surprised us:** D93 was already taken (S9), so this is D82f. TRACKER's "bite 5" is the AE3 route, so the
lead's bite 5 is 4c here.
**Next:** QE; the lead writes card c1 and then card 8 on stock.

---

## 2026-11-28 — Sprint S7 — Card 8's job faults (D83d) and QE PR 131's nits (S7 builder 4)
**Branch:** sprint/7-n6-card8-nits
**Done:** the end step's hard reset waits up to 10 s (`SETTLE_S`, agent `--settle-s`) for an N6 that reset itself to
answer on its port before it judges port, bootloader or nothing; run.json keeps the first error's `stage` when the end
step fails as well. The card page's free-memory figure on a CSI-first card says the frame buffer is taken too. D83c's
"on this board" now "on an N6"; DEV_LOG's CSI self-test lists the eight stages. TRACKER: the N6 is stopped (cards 6-8).
**Self-test:** fake N6 with a new `self_recovers` fault (port gone, bootloader 0.3 s later, port back at 1.5 s by
itself, from a helper process): the end step hard-resets it with no boot; with `--settle-s 0` the same test fails with
card 8's "does not answer". Card page (TestClient): the hint shows on a CSI-first card's run only.
**Broke/surprised us:** nothing.
**Next:** QE; the N6 waits on Nick's firmware answer.

---

## 2026-11-28 — Sprint S7 — ONNX Runtime telemetry off everywhere (D85c) (S7 builder 4)
**Branch:** sprint/7-ort-telemetry-off
**Done:** `ORT_DISABLE_TELEMETRY=1` in `app/__init__.py` (`ORT_OFF`), in every child env the app builds (fit's Pi and
convert steps, the job runner, the SAM test), at the top of `to_qdq.py` and the Pi agent, in the agent's install
environment, and in `tests/conftest.py`. `tests/test_ort_telemetry.py`: a stand-in onnxruntime started from an
environment without the switch sees "1" via the app package, the QDQ step and the agent alone; a scan fails any file
that imports onnxruntime without the switch above it and any child env without `ORT_OFF`. With the switch lines
removed, 4 of its 6 tests fail.
**Self-test:** tests only (no page changed). The full suite ran with `ORT_DISABLE_TELEMETRY=1` exported.
**Broke/surprised us:** ONNX Runtime's official builds send telemetry by default (QE 11, card 9); my four earlier suite
runs tonight loaded it on the laptop without the switch. No store deleted.
**Next:** QE; Nick's answer on the stores (the lead's batch).

---

## 2026-11-28 — Sprint S7 — "CSI first" on an N6 card (D83c); a board_reset's text follows what was written (S7 builder)
**Branch:** sprint/7-n6-csi
**Done:** the card option "CSI first" (N6, a card that times something): a stage between the imports and `ml.Model`
with `ml/deploy_probe.py`'s camera set-up ("csi start") and one snapshot ("csi snapshot"), two stages; the input stays
the seeded image. Stage markers are now
numbered per window, and the fake N6 tells stages apart by what they do. A no-write card's `board_reset` no longer says
"the job put ROMFS0 back" (lead 2, card 7).
**Self-test:** fake N6: with CSI first a window runs import, csi start, csi snapshot, ml.Model, … in that order, the
input's sha256 still the laptop's; a reset in the CSI stage names it ("stage 2 (csi start) … last stage that answered:
stage 1 (import)"); the eight stages in CPython (a stand-in `csi`) give the laptop's sha256. *(Corrected after QE PR 131
nit 3: the stage list.)* Card page: see the PR.
**Broke/surprised us:** nothing.
**Next:** QE; the next card (the lead's): `fomo_face_detection.tflite` from /rom with CSI first, no write; then the ORT PR.

---

## 2026-11-27 — Sprint S7 — Bite 3c: ONNX Runtime, the Pi's second runtime (S7 builder)
**Branch:** sprint/7-pi-onnxruntime (on sprint/7-n6-nits, PR 129)
**Done:** the agent's `OnnxRuntime` (CPU provider, the card's threads); `requirements-onnxruntime-1.29.0.txt`, hash-pinned
from PyPI (D89's install path, its own venv); a Pi card's runtime from its files' kind (.tflite / .onnx), shown on the
card and passed to the Pi; D85a (Lead call): S6's Pi step also writes `targets/pi/model_qdq.onnx` (`app/fit/to_qdq.py`),
shown on /fit. Licences read from the five pinned wheels' own files (fetched, sha256 = pins, read only).
**Self-test:** /fit on a scratch copy of YOLOX Nano's `int8/`: "Run" on the Pi cell writes `model_qdq.onnx` (1,512,939 B)
beside the TFLite; the cell reads "1.1 MiB and model_qdq.onnx, 1.4 MiB, for onnxruntime 1.29.0 (4.07 ms on the laptop)".
The agent loads and times a QDQ file under onnxruntime 1.29.0 (conversion environment).
**Broke/surprised us:** onnxruntime's library carries Eigen (MPL-2.0); its notice names Intel MKL under a non-OSI licence
(not in the aarch64 build): stopped and reported to the lead; no Pi install before Nick's word.
**Next:** QE; then the Pi's ONNX Runtime card (the lead's), once Nick has answered on the licences.
*QE PR 132 nits (S7 builder 4, 2026-11-28):* DESIGN's as-built text says D85b; the agent's float input is uniform 0-255
as `to_qdq` calibrates (D55); the QDQ step stops after 600 s; a failed or stopped step leaves no `model_qdq.onnx`;
TRACKER names the file.

---

## 2026-11-27 — Sprint S7 — QE PR 126's nits: no board serial in agent.log; no reset for a board that never answered (S7 builder)
**Branch:** sprint/7-n6-nits
**Done:** the agent writes the N6's serial as `<n6_dfu_serial>` (another board's: its last 4 digits) in `agent.log`
and in every error it returns; `info` from the bootloader no longer returns it. `N6Board.reached` (and the fake
board's): a card whose board never answered ends without the hard reset and without a second error.
**Self-test:** tests only (no page changed): the log after a load and a wrong-serial refusal holds neither serial;
a card failing at `info` has no `finish` in `run.json` and no "hard reset" in its message.
**Broke/surprised us:** nothing.
**Next:** bite 3's ONNX Runtime on the Pi (TRACKER S7's next open builder item).

---

## 2026-11-27 — Sprint S7 — The N6 card ends with a hard reset (D82d); QE PR 123's nit (S7 builder, bite 4b)
**Branch:** sprint/7-n6-reset
**Done:** `N6Board.finish()` and the agent's `hard_reset`: `mpremote reset` on the N6's own port after the end-of-card
restore, on every exit the restore covers (done, Pause, a stop rule, another error) and after a restore-only card; not in
its bootloader; a failed reset is `no_answer`. A refused bootloader check says our N6 stays in its bootloader and how it
gets out. The end-of-card messages name the step that failed.
**Self-test:** no page changed beyond two hints. Tests on the fake N6 and the fake board: the last call is `mpremote
connect <Pyboard port> reset`, the AE3 untouched; a reset in DFU is refused; a failed reset ends the job after the
restore; a restore-only card ends with the reset. QE 10 (after PR 123): an scp to the Pi may take 60 s plus the file
at 100 kB/s (the 24 MiB backup: about 5 min) and its timeout is `no_answer`, not a crash; the agent sends alive lines
while it waits up to 60 s for the bootloader or the boot (a test with a 2 s laptop limit; it fails with them removed). QE 10's card 5 check: every mpremote and dfu-util call
is in `agent.log` (it was 0 bytes); Lead call D82e: the N6 images are stored once by sha256 in `bench/n6_images/`,
not in each run folder, and the backup is copied to the Pi only when it is not there yet.
**Broke/surprised us:** nothing.
**Next:** the next open S7 item.

---

## 2026-11-27 — Sprint S9 — D92a: a collapsed bootstrap shows Wilson on the objects (S7 builder 1, on S9)
**Branch:** sprint/9-d92a
**Done:** the lead's call D92a in `app/evaluate/metrics.py` (`_collapsed`): a zero-width bootstrap interval on
recall, small-object recall or precision becomes the Wilson interval on its objects (or predictions), labeled in
`interval_note`; AP50 and the means keep theirs with "bootstrap gave no spread". TRACKER boxes for QE 10's four
nits on PR 120 (the cache) and its note for bite 3 (an eval goes stale when best.pt changes).
**Self-test:** tests only (no page): 10 of 10 found gives recall 1.0 with Wilson [0.722, 1.0] (scipy 0.72247).
**Broke/surprised us:** nothing.
**Next:** S9 bite 3 (per-frame view), as the lead assigns.

---

## 2026-11-27 — Sprint S7 — The N6's DFU serial out of git (S7 builder, lead 2's ask)
**Branch:** sprint/7-n6-serial-config
**Done:** PR 123 had put the bench N6's real DFU serial in `app/bench/n6_board.py`, against SPEC's hard constraint (no
unit serials in git). It is now `[bench] n6_dfu_serial` in `config.local.toml` (placeholder in `config.example.toml`);
without it `open_board` refuses the N6, and `N6Board` refuses any load or restore before anything is sent. A test fails on
any run of exactly 24 hex digits in app/, tests/, docs/ or the example config. The history keeps the old line (rewriting
it is Nick's call).
**Self-test:** tests only (no page changed); the guard finds the old line's pattern and ignores sha256 values.
**Broke/surprised us:** my own slip in PR 123: I read the serial from the backup and wrote it as a constant.
**Next:** the N6 hard-reset PR (126) on top of this.

---

## 2026-11-27 — Sprint S9 — Bite 2b: how far a figure can be trusted (S7 builder 1, on S9)
**Branch:** sprint/9-intervals (PR 124)
**Done:** D92 in `app/evaluate/metrics.py`: a 95 % interval on every figure (Wilson for frame shares; a seeded
bootstrap, 1,000 draws, for the rest); whole site-and-date groups resampled from 5 groups up, frames below that with
a note; the rank floor per class (10 frames, 30 objects). `run.test_groups` reads the groups from the manifest (none
for a version split by video). QE 10's nit on PR 118: no class ticked on the Train page is red now.
**Self-test:** builder 2's m4 copy, metrics recomputed from its predictions: class 1 recall 0.941 [0.842, 1.0], AP50
0.941 [0.842, 1.0]; class 3 recall 1.0 [1.0, 1.0]; within ±20 % 1.0 [0.610, 1.0] (Wilson, 6 frames); 1 group, so
frames are resampled and the note says so; both classes under the rank floor (6 frames). Train page, every class
unticked: the span has class "problem", border rgb(198, 40, 40).
**Broke/surprised us:** nothing.
**Next:** S9 bite 3 (per-frame view), as the lead assigns.

---

## 2026-11-27 — Sprint S7 — Bite 4b: the N6 write route with a built-in restore of ROMFS0 (S7 builder, bite 4b)
**Branch:** sprint/7-n6-write (PR 123)
**Done:** `N6Board` (`app/bench/n6_board.py`) and the agent's `N6`: our ROMFS0 image built from the checked backup plus
ours (D82a), written with DFU alt 3 only, read back, booted, `/rom` checked; the timing script over `mpremote exec`; any
stop rule after a write may have started runs the restore from the backup itself (read back whole, `/rom` equal to the
backup's), or ends as the new `restore_failed`. QE PR 119 nits 1-3. Lead calls D82b (a restore-only card), D82c (every N6 card ends restored), D83a (the board's
input sha256 checked against the laptop's). A fake N6 (`tests/fake_n6.py`: fake mpremote and
dfu-util over a 64 KiB partition) for every test; nothing touched the rig.
**Self-test:** `tests/test_bench_n6.py` (14): load and time, three failed loads restored, a failed window restored, a
board that never comes back is `restore_failed`, a wrong backup sends nothing, alt 0-2 refused, `input_differs`, the
board script's sha256 equal to the laptop's. With the restore switched off 5 of them fail. Browser (scratch data
folder): a restore-only card on fake / n6 runs to "ROMFS0 restored 1×"; a 3 × 20 fake N6 card ends with the restore in
the rig log. On the laptop: the real backup passes the size, sha256 and re-encode checks, and our
image with `yolox-nano-conv-256-c5` is 11,195,160 bytes with the 10 vendor entries unchanged.
**Broke/surprised us:** an older test (an N6 card on a made-up real unit, ssh host `h`) reached `ssh h` once the N6 had
a board; `h` resolves to nothing here, and the test now uses the AE3. Open for card 4: whether an N6 that cannot boot our image comes back in DFU by itself.
**Changed before merge (QE 10 FAIL on 9467ea0):** the restore copies the backup itself; an N6 in its bootloader is a
normal start; only Pyboard ports are asked; dfu-util pinned to the backup's serial (`-S`, one device only); any other
error after a load ends restored too. QE 10's two probes pass on the fix.
**Next:** the restore-only card, then card 4 (the lead writes both; the rig session runs each after QE's review).

---

## 2026-11-27 — Sprint S9 — Bite 2a: the figures of an eval (S7 builder 1, on S9)
**Branch:** sprint/9-figures (stacked on sprint/9-evaluate, PR 121)
**Done:** `app/evaluate/metrics.py` (D91): count error (mean, mean absolute), within ±20 % and the strict share with
the frames passed by the one-object rule, empty frames with a prediction, precision, recall, AP50, small-object recall,
largest-box % error; each with its frames and objects; written as `metrics.json` by the evaluate worker. Bite 2
split: 2b is the intervals and the rank floor (D92).
**Self-test:** builder 2's m4 copy re-evaluated: class 1 recall 16 / 17, AP50 0.941, within ±20 % 1.0 (strict 0.833,
1 frame by the one-object rule); class 3 recall 10 / 10, AP50 1.0; together the 26 / 27 of bite 1's probe.
**Broke/surprised us:** the pycocotools check first disagreed (0.33 against 0.14): my test gave the boxes of one frame
the same annotation id, so COCO read one box several times; with one id per box they agree to 1e-6.
**Next:** S9 bite 2b (intervals, rank floor).

---

## 2026-11-27 — Sprint S9 — Bite 1: the evaluate job (S7 builder 1, on S9)
**Branch:** sprint/9-evaluate
**Done:** `app/evaluate/` (D90): job kind `evaluate`, one model × one test set → `eval/v<version>-<test hash>/`
(`predictions.jsonl` frame by frame, `eval.json` last); refusals (no best.pt with the Train page's reason, a
pre-training model, no predictor, no fully checked test frame, already evaluated); the eval scale from the recipe or
worked out for older models; tiles from `app/train/tiles.py` with a numpy NMS across seams; scores kept down to 0.01;
the YOLOX predictor on best.pt's EMA weights. Tests with a fake predictor (job, Pause / Resume, refusals, the
recipe's scale and cap carried) and a stand-in detector on painted squares (native boxes back in place).
**Self-test:** builder 2's m4 copy through `JobControl` on the Apple GPU: 6 test frames, factor 0.7586 worked out,
recall 26 / 27 and precision 26 / 26 at 0.3 (DESIGN §Bench results). No page: bite 3 adds the model list.
**Broke/surprised us:** QE 10 found a crash's cut last line in `predictions.jsonl` swallowed the next frame's line,
so a "done" eval could miss a frame silently. Fixed: whole lines on every start, every frame once before
`eval.json`; also one set of weights per eval and boxes clipped to the frame (QE nits 1, 2).
**Next:** S9 bite 2 (the figures, D91, D92).

---

## 2026-11-27 — Sprint S8 — Shrunk copies of outside images (S7 builder 1, on S8)
**Branch:** sprint/8-outside-cache
**Done:** `samples._load` with a cache folder: the smallest stored copy at least the size asked for, else decode
the original and store a copy at twice that size (not when that is the original's size); keyed by path, bytes and
mtime; whole files only. Pre-training samples name `<data_dir>/cache/outside_images/` (`yolox.outside_cache`).
**Self-test:** 64 Urchinbot photos (read only), probe scripts in my scratchpad: 0.093 s per image before; first pass
0.131 (writes 63 copies, 61 MB against 372 MB); then 0.023; epochs 1-3 at new scales 0.024-0.030 with 3, 2, 0 new
copies. Table in DESIGN §Bench results.
**Broke/surprised us:** the first version made no copy: JPEG's draft decode had already shrunk the image, and the
"as large as the original" check looked at that; it now uses the original's size. The trainer's outside-data test
wrote its copies one folder above its own: it now points the cache at its own folder.
**Next:** S9 bite 1 (the evaluate job, D90), on the tiling code.

---

## 2026-11-27 — Sprint S8 — The Train page's frame counts follow the class ticks (S7 builder 1, on S8)
**Branch:** sprint/8-live-counts
**Done:** one counter (`frame_counts` in `app/web/train_pages.py`) and one template (`_frame_counts.html`) for the
page and for `GET /p/<name>/train/counts?version=&classes=`; `train.js` fetches it on every class tick and swaps the
span (a late answer to an older tick is ignored); no class ticked says so; a bad class id or version says why.
**Self-test:** s8_squares copy, version 1: "With the classes ticked: 42 training frames in full, 12 validation
frames."; unticking sea star fetched `counts?version=1&classes=1` (200); unticking both: "Tick at least one class
…"; ticking sea star again: the counts back. (Every class is fully checked there, so the numbers do not move; the
test covers a version where they do.)
**Broke/surprised us:** nothing.
**Next:** shrunk copies of outside images (TRACKER S8).

---

## 2026-11-27 — Sprint S7 — Bites 3a, 3b, 4a and follow-ups (S6 builder 3)
**Branches:** sprint/7-bench-agent (PR 108), sprint/7-pi-runtime (112), sprint/7-pi-install (113), sprint/7-card-threads (115),
sprint/7-bench-nits (117), sprint/7-n6-romfs (119); also sprint/6-camera-order (109)
**Done:** the bench agent (JSON lines, LiteRT, alive lines), the ssh link only from a listed unit with the `ssh -G`
field-unit check, the Pi board for real units, `bad_answer` / `low_memory` / `install_failed` stop rules, `agent.log`;
the Pi's LiteRT environment from a hash-pinned file installed once as a logged rig change (D89); a Pi card's threads
(1-4); unique run folders and the other PR 105 / 113 follow-ups; the N6 model-area image read and written as OpenMV does
(D82a), the backup's image re-encoded byte for byte; Nick's camera order (Pi, N6, AE3) on every /fit table.
**Broke/surprised us:** backports.strenum 1.3.1 requires Python < 3.11, so the Pi resolves 1.2.8 (the rig session's dry run
gave the real versions; tqdm's piwheels file differs from PyPI's, hence PyPI only with hashes). The N6's vendor models are
now built with `atonn-v1.1.0` (firmware v5.0.1) while ours are `STAI-3.0.0` (SDK 1.6.0): D82a's gate did not pass; card 4
answers it on the board (Lead call (a)). The alive test was flaky because of a real fault, found by QE 9: the transport
waited on the pipe and then read a buffered stream, so an answer in the same chunk as an alive line was lost (`no_answer`);
now one reader thread hands over whole lines. I had first blamed Python's start time.
**Next:** S7 bite 4b, the N6 write route with a built-in restore from the backup (handoff: S6_builder3_handoff.md in the
lead's notes folder).

## 2026-11-27 — Sprint S8 — QE PR 111's nits: no best.pt yet, a capped overlap (S7 builder 1, on S8)
**Branch:** sprint/8-val-nits
**Done:** the Train page says when a model has no `best.pt` (taken from validated epochs only) and after which epoch
the first validation runs, and that a cancelled run never gets one; a run with `train.eval_overlap_capped` says
objects longer than the overlap − 5 px may be scored from a cut copy. S9's two halves of the nits are in TRACKER S9
bite 1.
**Self-test:** s8_squares copy: a 40-epoch run with "Validate every 20" cancelled after 2 epochs: the page shows the
note with "the first validation runs after epoch 20"; m5 (12 epochs, has best.pt, overlap 61 not capped) shows
neither note. First wording said "Resume it", which a cancelled run cannot: fixed.
**Next:** PR for the live frame counts (sprint/8-live-counts, done locally), then shrunk outside images.

---

## 2026-11-27 — Sprint S8 — Fixes 2: validation at D90's eval scale, in tiles (S7 builder 1, on S8)
**Branch:** sprint/8-val-tiles
**Done:** `app/train/tiles.py`: the eval factor (44 px over the training split's median shorter box side, clamped to
0.03-1.5: Lead call added to D90; raw and clamped recorded), the tile plan (overlap = largest training box at the
factor + 5 px, at most half a canvas), `cut_by_inner_edge`; `samples.frame_at`; the trainer validates whole frames at
that factor in tiles of the canvas, drops copies cut by an inner tile edge, NMS again across seams; the factor and
overlap are written to `recipe.json` at the first start and kept on resume (tested through the job); drawn validation
frames are whole frames up to 1024 px; the Train page's note says so.
**Self-test:** on a copy of S8 builder 2's synthetic `s8_squares` (scratch data folder): a 15-epoch run from the Train
page (Apple GPU) recorded factor 0.7586 (median side 58 px over 183 boxes), overlap 56 (run before the +5 px margin; 61 now), 72 tiles over 12 validation
frames, 56 objects (the old validation counted 34); the page shows four whole 486 × 364 frames. Builder 2's m4 (400
epochs, a copy) scored by the new validation: recall 0.98, precision 0.83 before the inner-edge drop, 0.95 after (old:
0.94 / 0.97 on 34 objects). Probe scripts in the session scratchpad.
**Broke/surprised us:** the first edge-drop version lost boxes lying whole but within 2 px of an inner edge (the
stand-in detector test caught it: recall 0.67): the overlap now adds that margin.
**Changed before merge (QE FAIL on 1b20435):** with the overlap capped at half a canvas, the inner-edge drop lost large objects in every tile: an edge-touching box is now dropped only up to overlap − 5 px, and the cap is recorded. Lead calls: the drop confirmed in D90; validation every `train.val_every` epochs (default 5) and the last, best.pt from validated epochs only.
**Next:** the other S8 open items in TRACKER, as the lead assigns.

---

## 2026-11-27 — Sprint S7 — Bite 2b: the `bench` job on the fake board (S7 builder 1)
**Branch:** sprint/7-bench-run (on top of 2a, PR 101)
**Done:** job kind `bench` (`app/bench/run.py`, `worker.py`): a reviewed card → `bench/<run id>/` with `card.json`,
`run.json`, `timing.jsonl`; Pause between windows, Resume skips what is on disk, Cancel keeps it; stop rules as job
errors with a hint; model files and the card re-checked by sha256 in the worker; "Run this card" and the runs table
on the card page. `FakeBoard` gained `fail_at` and `delay_s` for the Pause, Cancel and stop-rule tests. QE PR 101 nits: (1) a card for a
real unit must keep D87's "RESTORE.md matches the rig log", at save and at Run; (2) Run re-checks unit and model
files (the worker); (3) a refused card comes back with the form filled in; (4) an unreadable card file is a row,
not a 500; (5) DESIGN says the writer / reviewer check compares typed names only.
**Self-test:** scratch data folder, card 1 (fake / n6, 3 × 300): "Run this card" → "Run queued"; after a few seconds
the card page shows the run "done", 3 of 3 windows, median 10.00 ms, spread 9.97–10.01, 3,090,000 B free after load;
the folder holds card.json, run.json (outcome done, route fake, job 1) and 3 timing lines; Jobs shows the job done
"model_int8: median 10.00 ms over 3 windows"; the rig log has the fake load, before and after.
**Broke/surprised us:** nothing.
**Next:** S7 bite 3 (the bench agent and the Pi).

---

## 2026-11-27 — Sprint S8 — Bites 2a–5 as built; Estimate and validation frames; docs (S8 builders 1 and 2)
**Branch:** sprint/8-docs (docs), sprint/8-train-estimate (PR 87), sprint/8-view-rule (PR 86), sprint/8-pretrain (PR 90), sprint/8-boxes-only (PR 93)
**Done (first S8 builder, merged earlier today, logged here because its docs were held back):** bite 2a dataset
versions and the `freeze` job (PRs 63, 64); 2b the detector loader and "what training will see" (PR 65); 3 outside
data and starting weights as a recorded choice (PR 66); 4a the `train` job kind (PR 67); 4b the training samples
(PR 71) and the YOLOX trainer, on the CPU at that point (PR 72); 5 the Train page (PR 69).
**Done (S8 builder 2):** the Apple GPU fault found and fixed (PR 84, entry below). The Datasets view counts frames
by the trainer's rule through one shared function (PR 86). Bite 5 part 2 (PR 87): Estimate as a short job, the
validation frames with boxes under the curves, form fields that follow the model type. Bite 3's open half (PR 90):
pre-training on a version's outside data, and starting a run from such a model. S8's docs: TRACKER ticks
with what is open, DESIGN "As built" under §Planned for S8, D66 (which frames a run uses), the YOLOX import
dependencies in `THIRD_PARTY_LICENSES`.
**Broke/surprised us:** the OpenCV wheel that YOLOX's import needs carries other libraries' binaries, some under
the LGPL (its own `LICENSE-3RD-PARTY.txt`); recorded, laptop only. On the scratch project one epoch is one step
(42 frames, batch 32), so a 120-epoch run is 120 steps and proves little: the first run with recall well above 0
needed more epochs (numbers in PR 87).
A mistake of mine: PR 84 reached main with three conflict-marker lines in DESIGN (a second conflicted file missed
when merging main in); fixed by PR 89, which adds a test that fails on such markers.
The lead's call D66 (frames with only some classes checked train on their labeled boxes only) is built in PR 93,
with the lead's two further calls: a run with no fully checked training frame is allowed with a visible warning; a
run with no fully checked validation frame is refused.
PR 103 makes the job runner start after the job kinds are registered (TRACKER S8 "Fixes", item 1).
**Open in S8 (each has a box in TRACKER):** feeding outside images faster; mosaic; the haze preset and the warm-up
rule are not measured; a full pre-training run (hours); no run on Nick's real frames yet (no class is fully checked
on them, D64); the attribution text travelling with a model; three small carried QE nits.
**Next:** shrunk copies of outside images; then a full pre-training run on Urchinbot.

---

## 2026-11-27 — Sprint S8 — Fix: the job runner starts after the job kinds are registered (S8 builder 2)
**Branch:** sprint/8-runner-start (PR 103)
**Done:** `JobControl.start()`; the app creates the job module without starting it, registers every kind, then
starts it. Before, a job that was queued or due when the app started could be picked up in between and end "no job
kind … is registered" (QE 8). The tests that reopen a job folder use the same order.
**Broke/surprised us:** the fault showed as one schedule test failing now and then in other PRs' suites.
**Next:** TRACKER S8 "Fixes", item 2 (validation at the evaluation scale with tiles, D90).
## 2026-11-27 — Sprint S6 — Close: sidecar fix, PR 92's nits, the 4.1.0 line, as-built docs (S6 builder 3)
**Branches:** sprint/6-exfat-sidecars (PR 100), sprint/6-recipe-stale (PR 102), sprint/6-st41-page (PR 106),
sprint/6-close (this entry)
**Done:** Nick's data disk is exFAT, where macOS writes a `._<name>` file beside every file: the 8-bit step's
glob matched two files and every 8-bit step said "does not convert" (the Run all of 4:26 PM); `app/sidecars.py`
filters every wildcard glob on data_dir, with a guard test. PR 97 restacked twice onto main, with QE 8's two nits
(a changed `~/.stmai` is a job error). PR 92's nits: results record `made_with` and an older one says "Run
again". The N6's 4.1.0 result as its own line with a button. TRACKER: S6's generic boxes ticked, bite 1 reworded;
DESIGN §S6 as built; the Demo checklist under S6.
**Broke/surprised us:** the exFAT sidecars (any new glob in `app/` that starts with `*` must use
`sidecars.real`; the test fails otherwise). The 7 `tests/test_yolox_trainer.py` failures in this worktree's
venv are a missing `tabulate`, not code (QE ran them green).
**Not done:** 2d stays `[~]` (Nick's Roboflow plan check, PML section 4). QE PR 102 nit 2: at 5:24 PM PST Nick's
data folder held 21 results, all with an `int8.json` export record, so none is beyond the older-recipe check;
the lead's re-run was still writing results then.
**Next:** the lead hands Nick the S6 test build (Demo checklist above).

---

## 2026-11-27 — Sprint S7 — Bite 2a: test cards as data and a page (S7 builder 1)
**Branch:** sprint/7-bench-job
**Done:** bite 2 split in two by the builder: 2a the card (D84), 2b the `bench` job. `app/bench/card.py`: build with
every problem at once, save once under the next number, review in its own file against the card's sha256 (not by
its writer), list; `/bench/cards` (list + new card, D84/D87 stop rules prefilled) and `/bench/cards/<n>` (the card,
"Record the review"); links from the dashboard and the Rig log page. QE PR 98 nits: 1 (field units counted as
written), 2 (an "after" with no "before" is its own row), 3 (tests and self-test in their own data folders), 4 and 5
placed in TRACKER bites 3-5.
**Self-test:** scratch data folder, fake unit. The browser itself blocked windows = 2; card 1 saved with windows 3;
"S7 builder" as reviewer refused ("someone other than its writer"); "QE 8" recorded; the list shows the review.
**Broke/surprised us:** the page showed the model as "model_int8": every S6 candidate's file has that name, so a
model is now named by its candidate folder (tested with two candidates).
**Next:** S7 bite 2b (the `bench` job on the fake board).

---

## 2026-11-27 — Sprint S6 — Bite 2f: ST Edge AI Core 4.1.0 on the RF-DETR family (S6 builder 2)
**Branch:** sprint/6-st-4-1
**Done:** read-only check of Nick's install (v4.1.0-20732, Neural-ART module 12.1.0, macOS build only); the
known-good YOLOX Nano (117 + 2 + 0, as 4.0.0); the five RF-DETR full-integer files, then quantized ONNX for Nano
and Atto: none compiles (table in DESIGN §Bench results). `app/fit/n6_st41.py`: 4.1.0 as a second, guarded N6
compiler step with its tests; `[fit] stedgeai41`.
**Broke/surprised us:** ST's tool collects usage statistics. Its prompt showed after two runs of mine had already
gone with the network open (YOLOX Nano, untrained; no frames or weights are in what it collects). Reported at
once; Nick ruled the same hour (D71). Giving the tool a private HOME does not work (it ignores `$HOME`, and that
try queued one record, which the lead cleared); denying the write to `~/.stmai` in the sandbox does.
The install cannot go into the 4.0.0 route's container (no Linux `stedgeai`; `/Applications` is not shared with
Docker), and natively the relocatable step has no `arm-none-eabi-gcc`: placement only.
**Self-test:** the real step on YOLOX Nano (converts, 117 + 2 + 0) and Atto ("LESS … not supported"), with
`~/.stmai` unchanged by checksum both times (`s6/probe_st41/step_selftest/`).
**Not done:** the page part (a 4.1.0 line and button in the N6 rows): an open TRACKER box.
**Next:** S6's close: TRACKER ticks, DESIGN as-built, the Demo checklist, "Run all" on Nick's data folder.

---

## 2026-11-27 — Sprint S7 — Bite 1: bench units, the Board interface, FakeBoard, the rig log (S7 builder 1)
**Branch:** sprint/7-bench-core
**Done:** `app/bench/` (D81): `[bench]` units read from `config.local.toml` (field units refused by name or ssh host;
any unit not listed refused; no `[bench]` = the fake board only); `Board` with info / load / load-several / time /
reset and `FakeBoard` (seeded timings, memory, failures on request as the card's stop rules); the rig log
(`<data_dir>/bench/rig_log.jsonl`, "before" fsynced before the change, "after" with ok or the error); the "Rig log"
page at `/bench/rig-log`, linked from the dashboard; a commented `[bench]` example in `config.example.toml`.
**Self-test:** the app on a scratch data folder with no `[bench]`: the page says only the fake board can be used;
two fake loads (one done, one failed on request) are hidden until "Show them", then listed with their undo.
**Broke/surprised us:** QE failed it twice on the field-unit refusal (a mistyped or missing `field_units`, letter case, `user@host`, `:port`, an entry listed by its full host name): it now fails closed, with a test per case. No hardware touched; `[bench]` set only in tests' temporary settings with made-up names..
**Next:** S7 bite 2 (test card and the `bench` job).

---
## 2026-11-27 — Sprint S6 — Bite 2c-ii: RTMDet-Ins-tiny candidate (S6 builder 2)
**Branch:** sprint/6-rtmdet-ins
**Done:** licences read at the source first (mmdetection, mmcv, mmengine: Apache-2.0; `THIRD_PARTY_LICENSES`).
`app/modeldefs/rtmdetins.py`: RTMDet-Ins-tiny at 256 px, built untrained from `mmdet` 3.3.0 with the config's
pretrained backbone removed, raw output maps, its own tool environment `mmdet-venv` (in "Set up the tools").
Builder call D72: `mmcv-lite` plus a stand-in for `mmcv.ops` instead of compiling full mmcv.
**Self-test:** built through the app's code with every connection refused: 5,616,362 parameters, 0 network
attempts. Through the real convert job on the three cameras, 3 of 3 "done": N6 130 + 2 + 2 of 134, AE3 323 NPU +
1 CPU, Pi side runs; table in DESIGN §Bench results.
**Broke/surprised us:** `mmcv-lite` does ship `mmcv/ops/*.py`, only not what they load, so the first check for
"full mmcv is installed" was wrong; it now looks for `mmcv._ext`.
**Changed before merge (QE FAIL on 8481b10, two records):** D72 is a Lead call (made by the lead the same day).
The licence record was wrong to say nothing restricted is installed: `mmcv-lite` installs mmcv's operator folder as
source, with 13 NVIDIA-licensed files. Lead call: the set-up step removes `mmcv/ops` after the install and the
environment is "not ready" while it is there; done on the real tools folder, and the model builds the same
afterwards (5,616,362 parameters, 0 network attempts). Also: OpenCV's bundled LGPL libraries are named; the
"0 network attempts" is the by-hand build check's, not the job's; the build test is skipped by the suite and
`mmdet-venv` has no pytest, so that build is checked by hand (the PR says how).
**Not done:** SparseInst (time box). The page was not opened for this bite: it adds one candidate row and no page
code.
**Next:** 2f (the guarded ST Edge AI Core 4.1.0 step), S6's close.

## 2026-11-27 — Sprint S6 — Bite 2e: the RF-DETR family with RF-DETR's own export (S6 builder 2)
**Branch:** sprint/6-rfdetr-retry
**Done:** one retry with one thing changed (Lead call D70). By hand first (`s6/probe_rfdetr_tflite/`), then as the
family's 8-bit step in the convert job: `app/fit/to_int8_rfdetr.py` (RF-DETR's own export to TFLite, then
TensorFlow's full-integer converter on the SavedModel it leaves; network refused and counted), `arch.export.route`,
two Python 3.12 tool environments in "Set up the tools", the licence text written next to every Roboflow-licensed
result, and "how its 8-bit file is made" next to each RF-DETR candidate on the page.
**Self-test:** the six candidates × AE3, N6, Pi through the real job: 18 of 18 "done", 0 network attempts, numbers
equal to the by-hand probe; table in DESIGN §Bench results. Seen in the browser on those results: Detector / Pi
"runs, best: rfdetr-nano-384-c5"; Atto on the AE3 "does not run: compiles, but needs 4.2 MiB of memory against
3.9 MiB (free on the board in the earlier work, not re-measured; S7 measures it on the board); 355 of 2431
operators on the CPU"; Femto on the N6 "the compiler stopped with an internal error", error text folded.
**Broke/surprised us:** RF-DETR's exporter makes no full-integer file (it refuses), so the file the compilers get
is partly our making. On the Apple GPU torch 2.15 crashes inside RF-DETR's export; the step builds on the CPU.
The 256 px Nano's full-integer file makes LiteRT abort without a message; the Pi step now says so.
**Also:** the set-up job was run on the real tools folder: the two new environments, made by hand from the same
requirements files, were checked ("Checked 99 / 101 packages", nothing installed) and marked ready; done in 1 s
(`s6/selftest_2e/jobs_setup/1.log`). The two environments of the route before stay on the laptop, unused.
**Next:** 2c-ii (RTMDet-Ins-tiny), 2f (ST Edge AI Core 4.1.0), S6's close.

## 2026-11-27 — Sprint S6 — Fixes: a LiteRT fault on the Pi step is a job error; Run again (S6 builder 2)
**Branch:** sprint/6-pi-tool-fault
**Done:** QE's nit 1 on PR 79 (must-fix before the test build, Lead call): `pi_run` exits with its own code when
LiteRT cannot be imported or its operator-listing method is gone, and `pi.compile` raises the job error with a
fix ("set the tools up again") for that code. Before, any failure of the run wrote "does not run on the Pi".
A model LiteRT refuses is still a result. Nits 2 and 3: a comment at the private LiteRT call; the laptop note
says the peak memory is the whole Python process.
Also QE's nit 4 on PR 80 (filed to this builder by the lead): "Run again" cleared the candidate's shared 8-bit
file and only that camera's result, so the other cameras' cells described a file that was gone. Now it clears
every camera's result of that candidate, and the page queues the other cameras' cells that had a result again
behind it and says so.
**Self-test:** the real `pi_run` on `plainseg-s-256-c6` in `convert-venv`: still 30 operators, exit 0; with the
app's own Python (no LiteRT): exit 3, "tool fault: ModuleNotFoundError".
**Next:** PRs 80–83, bite 2e, 2c-ii.
## 2026-11-27 — Build 2 — S9 design (Build 2 lead 2)
**Branch:** sprint/9-design (docs only)
**Done:** DESIGN §Planned for S9 and Lead calls D90–D94 (evaluate job with the recipe's tiling, the figures and
the small-count rule, intervals and the paired rank rule, comparing on one test set with the leak flag, RF-DETR
Nano as a time-boxed laptop reference); TRACKER S9 split into 6 bites. Also today: PRs 92, 94, 96 merged on QE
PASS at their heads; Nick's answer 16 recorded (own instance segmenters for the N6).
**Broke/surprised us:** the lead's status log carried guessed clock times (QE caught it; corrected, `date` before
every time from now on).
**Next:** QE on this PR; S6's close and its Demo checklist; S7 bite 1 (S8 builder 3).
## 2026-11-27 — Build 2 — S7 design; lead hand-over (Build 2 lead 2)
**Branch:** sprint/7-design (docs only)
**Done:** took over as Build 2 lead at 3:46 PM (handoff `build2_lead_handoff_1.md` in the notes folder); merged PR 90
on QE PASS at `982e128`; Lead call D66 confirmed (partly checked frames train on their labeled boxes only). Wrote S7's
design: DESIGN §Planned for S7 and Lead calls D80–D86 (bench runner and agent on the Pi, load routes per board,
timing method, test card, Pi runtime order, power as an add-on), from the earlier work's load and timing methods
(read by a helper with file and line); TRACKER S7 split into 8 bites. SPEC "Waiting for Nick": three items added
from the handoff, the ST 4.1 installer item removed (Nick installed it).
**Broke/surprised us:** the two cameras hang on the Pi's USB, not the laptop, so the board side has to run on the
Pi; the earlier repo has no AE3 ROMFS build script and no Pi inference code.
**Next:** QE on this PR; then S7 bite 1 to a builder; S6's close and its Demo checklist.
## 2026-11-27 — Sprint S8 — Bite 4b (part 3): YOLOX trains on the Apple GPU (S8 builder 2)
**Branch:** sprint/8-apple-gpu
**Done:** found why YOLOX's gradients were wrong on the Apple GPU (PR 72's open fault): the trainer's batch was
channels-last in memory, and in YOLOX's training graph the Apple GPU then gives wrong weight gradients (torch
2.10.0 and 2.13.0; which operation is not isolated: a plain conv stack is right in both layouts, QE PR 84; DESIGN
D65 and §Bench results). `app/train/yolox.py` builds a contiguous batch, trains on the
GPU, and checks one small batch on both devices before every start (falls back to the CPU with a warning). A run
paused mid-epoch now keeps its loss sums in the checkpoint, so the epoch's "loss" is the whole epoch's mean (QE PR
72 nit 1). Self-test: 120 epochs on the scratch project through the Train page, 273 s, loss 17.65 → 4.42.
**Broke/surprised us:** the first probes on random images agreed between the devices, because `torch.rand` makes
a contiguous tensor; only the trainer's own batch showed the fault. The lead's fallback (a second environment
with another torch) would not have helped: 2.13.0 has the same fault.
**Next:** the Datasets view by the trainer's frame rule; bite 5 part 2 (Estimate, validation frames on the page);
S8's docs (TRACKER ticks, as-built DESIGN).
## 2026-11-27 — Sprint S6 — RF-DETR through the convert job (S6 builder)
**Branch:** sprint/6-rfdetr-results (docs only)
**Done:** the six RF-DETR candidates × N6 and AE3 through the real job (12 jobs, all "done"), and the Pi step by
hand on the three 8-bit files that were made. Table in DESIGN §Bench results.
**Result:** no RF-DETR size runs on any camera with today's route. Nano and Seg Nano: the N6's compiler fails; the
AE3's compiles them but the files are 33–37 MiB against a 24 MiB area with estimates of 1.5–13.5 s; plain LiteRT
cannot load them (`FlexErf`). Atto / Femto / Pico (Roboflow licence) do not convert with today's route: the 8-bit
step fails in onnx2tf 1.28.8, which is not a compiler verdict. So far the Roboflow licence gains nothing for the
cameras; the conv models are the ones with no software step on the N6 and no CPU operator on the AE3.
**Broke/surprised us:** Vela reports more memory for the 256 px Nano than for the 384 px one (not explained).
**Next:** one later try with RF-DETR's own exporter (onnx2tf 2.4 or newer), if the lead wants it; 2c-ii (RTMDet-Ins).
## 2026-11-27 — Build 2 — Lead's day: S6 and S8 through QE, planning locked (spec lead)
**Branch:** sprint/6-lead-lock (docs only)
**Done:** the spec merged (PR 60); builders for S6 and S8, a QE and a rig test session started; after the spec, 21 Build 2 PRs
merged on QE PASS at their exact heads (62, 67, 61, 63, 68, 64, 73, 65, 74, 71, 66, 75, 69, 76, 72, 77, 78, 79, 80,
81, 86). Lead calls confirmed in DESIGN: D51–D59 (S6), D60–D64 (S8) on main; D65 and D66 are in S8 PRs under review. First "what runs where" results (compilers on
the laptop, untrained models): YOLOX Nano / Tiny, the project's own plain conv segmenter and YOLOX with a mask
branch place with no software step on the N6 (2–3 hybrid steps) and no CPU operator on the AE3; torchvision's
segmenters do not; RF-DETR Nano fits neither OpenMV camera and no
PML size converts. Both first builders rotated with handoffs; successors run. Both cameras of the rig are backed up.
**Broke/surprised us:** the lead gave four sessions a session id it had made up from a folder name (QE caught it;
corrected within minutes). A blind "keep our side" merge would have dropped a licence entry (caught by a patch
compare before any push; builders do stack merges now). Stacked PRs that all edit `THIRD_PARTY_LICENSES`, DESIGN and
DEV_LOG conflict after every squash-merge: one PR per bite on main is cheaper than a stack. YOLOX on the Apple GPU
gave wrong gradients (a channels-last batch; fix in PR 84). A lead cannot start successor sessions while Nick is away.
**Next:** S6: PRs 82, 83, 85, bite 2e's results, RTMDet-Ins, the Demo checklist. S8: PR 84, a first run on real
frames, bite 5 part 2, docs. S7: the Pi image, QE on the backup evidence, then the bench runner's design.
What waits for Nick is listed in SPEC ("Waiting for Nick").

## 2026-11-27 — Sprint S6 — Bite 3d: "Set up the tools" (S6 builder)
**Branch:** sprint/6-tools-setup
**Done:** job kind `tools_setup` and a Tools section on `/fit`: each tool environment and the YOLOX checkout with
"ready" or the reason it is not, the N6 compiler's pieces (SDK, OpenMV tree, Docker image) as found / not found,
one button. An environment is ready only when it was finished by this job for the current requirements files (a
mark file with their hash), so a hand-made or outdated one is made again. A failed install stops the job with
`uv`'s last lines. 7 tests with stand-ins for `uv` and `git`.
**Self-test:** on Nick's real tools folder the page's status reads all four environments "not ready: not finished,
or made by hand" (true: the builder made them by hand) and the YOLOX checkout "ready"; SDK, OpenMV tree and
Docker image "found". Then the job itself on the real folder (after the RF-DETR run had finished): "done", 5 of
5, in 1 s; `uv` installed and removed nothing (the hand-made environments already matched the pins); all five
read "ready" afterwards and `convert-venv` still imports torch 2.13.0 and TensorFlow 2.19.0
(`s6/selftest_3d/jobs/1.log`).
**Next:** RF-DETR results into DESIGN; 2c-ii.
**Changed before merge (S6 builder 2, QE's nits 2–3):** the page says what "ready" means (at least the
requirements; hand-installed extras stay) and Docker is asked at most once a minute, not on every page load.

## 2026-11-27 — Sprint S6 — Bite 4b: several models on one camera, stored together (S6 builder)
**Branch:** sprint/6-stored-together
**Done:** `table.stored_together`: per camera, the best candidate of each kind that runs there (smallest file among
the best), each pair and all three summed against the room left: the 24 MiB model area minus the vendor's models
on the N6 and the AE3, the 512 MB of memory on the Pi. The vendor's share is derived from the earlier work's
images of 2026-08-25 (12.0 MiB on the N6, 8.3 MiB on the AE3; approximate, source in `table.py`). The AE3
time-box note is on the page.
**Self-test in the browser** (real results of bite 3b): N6: detector + segmenter + instance segmenter take 2.5 MiB
and fit with 9.6 MiB left; AE3: 2.1 MiB, 13.6 MiB left; Pi: "only one kind has a candidate that runs here so
far" (only one Pi cell had been run).
**Open, found here:** D51 says setting the tools up is a job with a button; it does not exist yet (TRACKER 3d).
**Next:** 3d, 2c-ii, RF-DETR's cells from the running job, and the stacked PRs through QE.
**Changed before merge (S6 builder 2, QE's nits 1–3):** the vendor's share is each earlier image minus the compiled
YOLOX files it holds (N6 12,577,188 bytes, AE3 9,269,500; read from `~/nereus_ml/romfs_*_stage1/`), not minus
the input files; only permissive candidates are picked; the Pi line says "files (in memory once loaded) against
512 MB of RAM".

## 2026-11-27 — Sprint S6 — Bite 4a: the "What runs where" page (S6 builder)
**Branch:** sprint/6-fit-page
**Done:** `/fit`: the table (model kind × N6 / Pi / AE3) from the `fit.json` files, a headline per cell and per
candidate (rules in `app/fit/table.py`: hybrid steps on the N6 count as "runs", as the measured YOLOX has two), a
detail table per cell, "Run all", Run / Run again, the page reloading while cells wait. Builder call in the
headline rules: a file larger than the model area is "does not run".
**Self-test in the browser** (the app on a copy of bite 3b's real results): the table shows "runs" for all three
kinds on the N6 and the AE3 with the best candidate named, the earlier-work lines with their date under Detector,
and "not tried" for the Pi. DeepLabV3 on the AE3 shows "does not run: its file (35.1 MiB) is larger than the model
area (24.0 MiB)"; LR-ASPP "runs, partly on the CPU" with its one bilinear resize listed. Pressing Run on the Pi
cell of `plainseg-s-256-c6` queued a job and the cell became "runs: 30 operators, all on the CPU, 91 KiB, memory
not measured (limit 512.0 MiB)". The three Roboflow-licensed sizes show "Roboflow licence: evaluation only".
**Broke/surprised us:** the first version made the 8-bit model again for every Run; now only Run again does.
**Changed before merge (S6 builder 2, on QE's nits 1–3 and two Lead calls):** the headline also compares the
memory a model needs with the camera's memory figure (AE3: the 4.09 MB free in the earlier work, a reference,
not re-measured; Pi: 512 MB; the N6 has no figure recorded yet and the page says "not checked"); a cell's best is
ranked among permissive candidates only, the best Roboflow-licensed one sits on its own line; a model that stops
at the 8-bit step reads "does not convert with today's route (8-bit step)", not "does not run"; a compiler that
stops reads "the compiler stopped with an internal error (tool, version)"; the error text is one click away;
"mJ gross". Seen in the browser on the real reports with RF-DETR's added: `rfdetr-nano-256-c5` on the AE3 reads
"compiles, too big for the model area: its file is 32.6 MiB of 24.0 MiB; needs 91.7 MiB of memory against
3.9 MiB …; 296 of 3757 operators on the CPU"; Atto / Femto / Pico read "does not convert with today's route".
Not done (QE nit 4): "Run again" on one camera still rebuilds the shared 8-bit model.
**Next:** bite 4b (several models on one camera: storage check; the AE3 time-box record); RF-DETR's cells from the
running job; 2c-ii.

## 2026-11-27 — Sprint S6 — Bite 3c: the Pi step (S6 builder)
**Branch:** sprint/6-pi-step
**Done:** `app/fit/pi.py` + `pi_run.py`: for the Pi Zero 2W the convert job runs the 8-bit TFLite once under LiteRT
(in `convert-venv`) and reports: runs yes / no, operator count (all on the CPU), any operator that is not built in,
file size, the 512 MB memory limit with its source. Time and peak memory measured there are stored under `laptop`
with a note; `estimate_ms` and `memory_bytes` stay empty, so the page cannot show a laptop number as a Pi number.
**Self-test (by hand on the 10 files of bite 3b's run):** all 10 load and run with only built-in operators; file
sizes 91 KiB (plain s) to 11.0 MiB (DeepLabV3).
**Not done:** ONNX Runtime and ncnn on the laptop. Each needs a different 8-bit file (ONNX QDQ; pnnx), so "the
same model on the three cameras" would no longer hold; they are S7's comparison on the bench Pi (D52).
**Next:** bite 4 (the "What runs where" page, storage check, AE3 time box); 2c-ii (RTMDet-Ins).

## 2026-11-27 — Sprint S6 — Bite 2d: the Roboflow-licensed sizes (S6 builder)
**Branch:** sprint/6-rfdetr-plus
**Done:** shown first, before any use: what `rfdetr[plus]` sends out (DESIGN §Bench results; the finding is also
in the sessions' shared notes). Then, on the spec lead's call (D59): `app/modeldefs/rfdetrplus.py` with Atto,
Femto and Pico at their stock sizes, licence "PML-1.0", mark "Roboflow licence" (a recipe without the mark is
refused), their own tool environment, the PML summary in `THIRD_PARTY_LICENSES` under "NOT PERMISSIVE".
**Broke/surprised us:** "untrained" is not offline by default for these sizes: with no RF-DETR weights named, the
package fetches the backbone's pretrained weights from the Hugging Face Hub. The block held (0 connections), and
the build now uses the package's own `force_no_pretrain`. The plan check TRACKER asks of the builder cannot be done
without Nick's account; it is with the spec lead for Nick.
**Next:** RF-DETR (all six) through the convert job; bite 3c (the Pi); bite 4 (the page).

## 2026-11-27 — Sprint S6 — Bite 3b: N6 and AE3 compilers in the convert job (S6 builder)
**Branch:** sprint/6-compilers
**Done:** `app/fit/n6.py` (ST Edge AI Core 4.0.0 through OpenMV's `modelc.py` in the container, everything but the
output mounted read-only), `app/fit/ae3.py` (Vela 5.0.0 native), `app/fit/reports.py` (Vela summary and log, ST's
"Epochs details", sizes, error lines), tested on excerpts of real reports in `tests/fixtures/fit/`. Limits with
their sources (24 MiB model areas from the boards' `board_config.h`). `[fit]` settings for the toolchain paths. A
missing tool (Docker not running, no SDK, no Vela) is a job error with a fix; a model that fails is a result.
**Self-test:** 10 candidates × 2 cameras through the real job, 20 of 20 "done", table in DESIGN §Bench results.
First findings: a detector, a plain conv segmenter and a conv instance segmenter (YOLOX + prototypes) all have
no software step on the N6 (2–3 hybrid steps each) and no CPU operator on the AE3; torchvision's MobileNetV3 segmenters do not (bilinear resize on the AE3's CPU; 20 software
steps with float convolutions on the N6; DeepLabV3 is too big for the AE3).
**Broke/surprised us:** nothing broke. Vela's estimate for DeepLabV3 on the AE3 is 1.4 s.
**Next:** bite 2d's definition (Atto / Femto / Pico) and RF-DETR through the job, 3c (the Pi), then bite 4's page.

## 2026-11-27 — Sprint S6 — Bite 3a: the convert job and the 8-bit step (S6 builder)
**Branch:** sprint/6-convert-job
**Done:** job kind `convert` on `app/jobctl/` (registered in the app; no page yet): two steps, "8-bit model" and
"compile", each skipped when its file is on disk. `app/fit/to_int8.py` runs in the model's tool environment: seeded
build, ONNX, optional onnxsim (Python call), noise calibration, `onnx2tf -oiqt`, `int8.json` with versions, the
checked code version and the file's sha256. `fit.json` per model × camera; a failed 8-bit step or compile ends
"done" with `converts: false`; a missing tool environment is a job error with a fix. `tools_dir` in
`config.local.toml` (optional). 9 tests with a fake 8-bit step and a fake compiler.
**Self-test (real 8-bit step through the job, fake compiler):** `yolox-nano-conv-256-c5` done in 49 s, 8-bit file
1,163,360 bytes; `plainseg-s-256-c6` in 15 s, 92,912 bytes; outputs in
`~/NereusData/urchin_detector_pipeline/s6/selftest_3a/`.
**Broke/surprised us:** onnx2tf leaves float and half-quantised copies several times the model's size (340 MB for
RF-DETR); the step removes them.
**Next:** bite 3b (N6 and AE3 compiler modules, parsers tested on the known-good run's real reports).

## 2026-11-27 — Sprint S6 — Bite 2c-i: instance-segmenter candidates (S6 builder)
**Branch:** sprint/6-instance-candidates
**Done:** RF-DETR-Seg Nano in `app/modeldefs/rfdetr.py` (same package and licence as the detector; input a multiple
of 12, stock 312 px; outputs 100 boxes, logits and 78 × 78 masks; 33,271,645 parameters) and
`app/modeldefs/yoloxproto.py` (YOLOX Nano / Tiny plus 16 prototype masks and 16 coefficients per box; 974,382 and
5,204,566 parameters), both built untrained in the tool environment (D58).
**Broke/surprised us:** YOLACT's own models are not small (ResNet / Darknet-53 backbones), so the "small conv
instance segmenter" is our own head on YOLOX for now; RTMDet-Ins-tiny is split off as 2c-ii because it needs the
mmdetection stack.
**Next:** bite 2d (what `rfdetr[plus]` sends out, before any use), then bite 3a (the convert job).

## 2026-11-27 — Sprint S6 — Bite 2b: segmenter candidates (S6 builder)
**Branch:** sprint/6-segmenter-candidates
**Done:** `app/modeldefs/tvseg.py` (torchvision LR-ASPP and DeepLabV3 on MobileNetV3-Large, BSD-3-Clause read at
the source, built with no weights) and `app/modeldefs/plainseg.py` (our own plain conv net, sizes `s` and `m`);
six classes (the five plus "other"), 256 px, one raw scores map (D57). These need only torch and torchvision, so
the app's own tests build all four and check the output shapes: LR-ASPP 3,218,988 parameters, DeepLabV3
11,021,622, plain `s` 53,030, plain `m` 126,966. A test proves the plain net holds only conv, batch-norm, ReLU6
and nearest upsampling.
**Broke/surprised us:** nothing.
**Next:** bite 2c (instance segmenters: RF-DETR-Seg Nano and one or two small conv ones).

## 2026-11-27 — Sprint S6 — Bite 2a-ii: RF-DETR Nano candidate (S6 builder)
**Branch:** sprint/6-rfdetr-nano
**Done:** `app/modeldefs/rfdetr.py`: RF-DETR Nano (Apache-2.0, read at the source) as a detector candidate at 384 px
(stock) and 256 px, built untrained from the `rfdetr` 1.9.4 package in its own tool environment (`rfdetr-venv`,
`requirements-rfdetr.txt`); per-candidate export settings (D56). Shown before anything else: with every network
connection refused, the model builds and runs with 0 connection attempts (weights are only fetched when a weights
file is named; Nano loads no DINOv2 weights). First look by hand (DESIGN §Bench results): converts to 8-bit only
after an onnxsim pass (31.3 MB); Vela puts 92.8% of operators on the NPU but it needs 17 MB of memory and a 35 MB
file; ST Edge AI Core 4.0.0 stops with an internal error.
**Broke/surprised us:** RF-DETR's input must be a multiple of 32 (its backbone refuses 336). onnxsim's command line
crashes while printing its summary, after saving a good file. `rfdetr` ships its own TFLite exporter, which asks
for onnx2tf 2.4.0 or newer on Python 3.12 (its package metadata); the known-good route here is 1.28.8, so that
exporter is a later one-variable try if the table needs it.
**Next:** bite 2b (segmenters: torchvision LR-ASPP and DeepLabV3 on MobileNetV3, and one plain conv net).

## 2026-11-27 — Sprint S6 — Bite 2a-i: model definitions, YOLOX candidates (S6 builder)
**Branch:** sprint/6-detector-candidates
**Done:** `app/modeldefs/` (plain data + PyTorch, imports nothing else from `app`; a test checks): candidates as
the `arch` part of a recipe (D54), `arch_key` folder names (D53), checks that say what is wrong, `build()` for the
exported module. YOLOX Nano / Tiny (plain first layer, three raw maps) at 256 and 320 px with the five Build 2
classes, adapted from the earlier `yolox_urchin/model.py`. YOLOX is an unmodified checkout at `6ddff48` in
`<tools_dir>/third_party/YOLOX` (LICENSE sha256 `0ec3668d…`, Apache-2.0). Self-test in the conversion environment:
all four candidates build; outputs (1, 10, px/8 … px/32); 896,238 parameters (Nano), 5,032,086 (Tiny).
**Broke/surprised us:** importing YOLOX needs `loguru`, `tabulate` and `cv2`; the app's environment has none of
them, so the two build tests skip there (S8's trainer will need them if it trains in the app's environment).
Cloning YOLOX on macOS warns about two demo files whose names differ only by case; the model code is not affected.
**Next:** bite 2a-ii (RF-DETR Nano), then 2b (segmenters).

## 2026-11-27 — Sprint S8 — Bite 1: prior art, licences, `datasets/` layout (S8 builder)
**Branch:** sprint/8-prior-art (docs only)
**Done:** re-read `ADIN_SPI_OpenMV/ml/yolox_urchin/` at `994b8c2` (trainer, model, data, tests, export, decode,
eval, model card) and wrote what S8 reuses (DESIGN §Planned for S8): the training loop and its numbers, the
sample / augmentation code, the blur tests; not its control page (the job module replaces it), not its corpus or
weights (DUO). YOLOX's licence read at the source and added to `THIRD_PARTY_LICENSES` with the starting-weights
record. `datasets/` layout and the split-carrying rule logged as D60 and D61.
**Broke/surprised us:** the export is rebuilt from scratch on every Export, so "frames by reference" cannot point
into `export/`: frames are stored once per project under their content hash instead (D60). YOLOX's published COCO
weights carry no licence statement of their own and COCO's images stay under Flickr's terms: not offered. The
earlier work left haze augmentation out on purpose (it hurt Nano); TRACKER 4b asks for it, so 4b measures it.
RF100 (verdict GO, CC BY 4.0) shares DUO's URPC image lineage: raised with the spec lead before bite 3.
**Later the same day (code in draft PRs, not merged; their DESIGN / TRACKER notes follow each merge):** bite 2a =
PR 63 (`app/datasets/versions.py`, `splits.py`) + PR 64 (Datasets page, `freeze` job); 2b = PR 65 (loader and "what
training will see"); 3 = PR 66 (outside data: Urchinbot and RF100 allowed, DUO and the rest refused with reasons;
starting weights as a recorded choice); 4a = PR 67 (`train` job kind with a fake trainer, no torch). Self-tests in
the browser on a scratch copy of the S5 project, data folder `~/NereusData/urchin_detector_pipeline/scratch_s8_builder/`.
**Also seen:** on that real project no class is marked "fully checked" on any detector frame, so by the spec's rule
training would see 0 objects: the demo needs those boxes ticked. The full suite must run at normal priority: under
`nice -n 10` the job tests time out (319 passed without it).
**Next:** bite 4b (YOLOX trainer) once S6 bite 2a's `app/modeldefs/` YOLOX definition exists; bite 5 (Train page).
## 2026-11-27 — Sprint S6 — Bite 1: prior art, toolchains, known-good reproduction (S6 builder)
**Branch:** sprint/6-toolchains (docs, licence records and one requirements file; no app code)
**Done:** read `ADIN_SPI_OpenMV/ml/` (export, compile scripts, gate report, STAGE1) and `~/nereus_ml/`; what is
reused is a table in DESIGN §Planned for S6. Known-good first: the earlier untrained and trained YOLOX-Nano 8-bit
files recompiled with the earlier container route are byte-identical to the earlier outputs on both compilers (N6
116 + 2 + 0 of 118 and 117 + 2 + 0 of 119; AE3 one `ethos-u` operator). Then one change at a time: export again with
noise calibration (0 software steps still); a new `convert-venv` with the same pins (byte-identical files); Vela
5.0.0 native on macOS (byte-identical to the container). Numbers: DESIGN §Bench results. Decisions D51–D55: tool
environments under `tools_dir`, compilers, `models/` and `fit/` layout, `recipe.json`, noise calibration for
untrained candidates. Licences of every tool in `THIRD_PARTY_LICENSES`; ST's terms read (4.0.0: SLA0104; 4.1.0:
SLA0044) and saved under `tools/licences/`. Three stale "Nick merges the spec" lines corrected (PR 60 is merged).
**Broke/surprised us:** ST Edge AI Core 4.1.0 is not installed: the builder session's permission system refused
running ST's installer. OpenMV's current SDK still bundles 4.0 and Vela 5.0.0, so the known-good versions are also
what the cameras' firmware is built against. The N6 step count changes with weights and calibration (118 / 119 /
122 for one network). Vela 5.2.0 halves the time estimate (12.2 ms against 28.1 ms; the board measured 24–26 ms).
The SSD is exFAT, so tool environments live on the laptop's disk.
**Next:** bite 2a (detector candidates: YOLOX Nano / Tiny, RF-DETR Nano as model definitions in `app/modeldefs/`).

## 2026-11-26 — Build 2 — Spec written with Nick (spec lead)
**Branch:** sprint/6-build2-spec (docs only)
**Done:** `docs/source/build2_spec.md` (train, evaluate, compare, fit to the cameras, bench test, in the same app);
SPEC goal, inventory, hard constraints 1, 6 and new 9, non-goals, Q19–Q24; TRACKER ladder S6–S11. Nick answered seven
questions in the spec lead's chat (instance segmentation laptop first; permissive only; test frames may go to his bench
units; two of his rigs as bench units, he runs bench tests; frames from file first; outside data from his earlier work).
Prior art read: `ADIN_SPI_OpenMV/ml/` (YOLOX on both NPUs, measured), its `pi/hil/` rig and dataset licence records.
Licences and toolchain facts carry "lead" (read at the source by the spec lead) or "helper" (to be re-read by the
builder) in the spec.
**Broke/surprised us:** hard constraint 1 ("images never leave the laptop") ruled out any bench test with real frames
until Nick allowed bench units. ST's own zoo models may run only on ST chips, so they cannot be the shared model.
Ultralytics is AGPL for trained models too. The Pi has no inference code in any of Nick's repos yet.
**2026-11-27, Nick's comments:** "what hardware can run each type of model" comes first, so the ladder is reordered
(S6–S7 the "what runs where" table for three kinds × three cameras, untrained models; training from S8); RF-DETR Nano
and the sizes below it become candidates, the PML sizes for evaluation only; the table also answers whether a camera can hold and run several models at once. Nick has a Roboflow
account and agreed to its terms, so the PML sizes can be tested (no email to Roboflow). Power monitoring on the Pi 5
is an optional bench metric he wires later; the software does not wait for it. Nick wants to be left out of the
build and test cycle: one team test session owns the Pi Zero 2W rig, backs it up fully first (Pi image over SSH, the
cameras' flash, model area and firmware), may then change anything, and restores it after. Training covers sea stars and urchins only for now. Read at the source: PML 1.0 needs an
accepted Roboflow platform plan and allows usage tracking; RF-DETR-Seg is Apache-2.0 at every size.
**Next:** S6 bite 1 (the spec PR, 60, was merged on 2026-11-27 as `c0e69f3` by the spec lead for Nick, answer 15).

## 2026-11-26 — Sprint S5 — Fix: add a missing urchin type (D50)
**Branch:** sprint/5-add-urchin-type
- Done: projects made before D39 have no black urchin, so the Review page had no B key (found in Nick's S5 test).
  The Review page now names each missing starting urchin type with one button, "Add black urchin": it appends the
  class to the end of `classes.yaml` (id 10 if unused, else the next new id) with the usual checks; the other classes
  and SAM results stay as they are. `classes.missing_types` / `add_type`, route `POST /p/<name>/labels/add-type`,
  tests `tests/test_missing_type.py`; full suite 296 passed.
- Self-test: a scratch copy of the S5 project with the black urchin line removed showed the note; the button
  appended id 10 at the end, the note went away, and the frame's panel showed "black urchin (B)".
- QE PR 58 nit fixed: a type removed after it had SAM results gets back the id its results hold (a new id would be
  refused by the D6 check); test added, full suite 297 passed.
- Broke: nothing seen. Next: Nick clicks the button on his older project.

## 2026-11-26 — Sprint S5 — Bites 4b, 5b, 6a, 6b (builder, overnight)
**Branch:** sprint/5-fast-tagging (PR 54), 5-add-on-page (PR 55), 5-export-page (PR 56), 5-licences-readme (PR 57)
**Done:** fast urchin tagging on the Review page (Tab zooms to the next untagged urchin, P / R / B tag and move on,
close-up panel, "Tag all remaining as purple"); add a missed object on the page (click or drag a box → a `sam_add`
job; real SAM added a missed urchin, score 0.94); the Export page (Export as a job, checks PASS / FAIL, splits, the
D43 warning, per-class counts); `THIRD_PARTY_LICENSES`, README, the CVAT check (docs only, not tested end to end),
9 of 10 acceptance boxes ticked with evidence. Lead calls D47–D49 logged by the lead (PR 53).
**Broke/surprised us:** the close-up `<img>` took the viewer's absolute-position rule and covered the panel; a
clicked button kept focus so Enter could press it twice; the Export page did not refresh after the job until
`data-reload-on` was added. Stacking PRs on merge commits made rebases slow: prefer one parent per PR.
**Next:** the lead hands Nick the S5 test build; the open box is his `frame_metrics.csv` spot check on 5 frames.

## 2026-11-26 — Sprint S5 — Bites 3a, 3b, 5a (builder, overnight)
**Branch:** sprint/5-review-page (PR 50), 5-review-checks (PR 51), 5-add-object (PR 52)
**Done:** the label Review page (`/p/<name>/labels`): frame list, S2's viewer reused with a click hook, picture
modes, click to select, class picker, X / Enter / Z, collapsible panel; split check, fully checked per class, running
totals over accepted frames; add-a-missed-object backend (SAM 3 click / box on a crop, job kind `sam_add`). Browser
self-tests on the scratch copy with real SAM results; a real-SAM click: 16.9 s per add (D46: no kept worker).
**Broke/surprised us:** the browser pane's viewport (1024x768) is not the screenshot frame (800x600): click by
element reference, not by screenshot coordinates. PRs 47 and 50 both add an as-built bullet at the same place in
DESIGN, so the second to merge needs a rebase. QE PR 44: a deleted mask hid another class (fixed: own run unit only).
**Next:** bite 4b (P / R / B, Tab zoom, close-up, tag all) on the Review page; 5b (click / box on the page); 6.

## 2026-11-25 — Sprint S5 — Bites 1, 2, 4a, 7 (builder, overnight)
**Branch:** sprint/5-review-state (PR 44), 5-export (PR 46), 5-urchin-tagging (PR 47), 5-sam-quality (PR 49)
**Done:** review state in `state.sqlite` with stable mask ids, final masks after review, accept rule, undo (bite 1);
export writers + splits + metrics + checks (bite 2; new dependency contourpy for COCO outlines); black urchin, renames
that keep the id, tagging helpers (bite 4a, backend of bite 4); areas on the whole frame at 2016 px and the anemone
prompt, from a 10-frame real-SAM bench (bite 7, Lead calls proposed). Self-tests on a scratch copy of an S4 project
(16 real 4K frames): export checks PASS, polygon IoU median 0.997; rename re-runs nothing; Preview re-ran areas only.
**Broke/surprised us:** a run unit's key is the class name, so a rename would have orphaned its results
(`follow_renames` re-keys on save). macOS `._*` files on the exFAT SSD tripped the split check. "sea anemone" takes
27 of 94 urchins under rule 1; whole-frame areas miss on 2 of 10 frames. QE: a deleted mask hid another class (fixed).
**Next:** bite 3 (Review page) now that S4's page PRs are merged; then 4b, 5, 6.

## 2026-11-25 — Sprint S4 — Closed (planning lead)
**Branch:** sprint/4-close (docs only)
**Done:** S4 marked `[x]`. Nick passed the checklist at 10:13 PM (lead chat). His feedback from the test went in as
bites 6 (PR 41: Run panel order, Cancel at once, harmless CPU fallback in the log), 6b (PR 42: Resume, progress,
pages in sync, memory-guard message and auto-resume, project page) and 6c (PR 45: "Labelled so far", project row
from disk); Nick re-checks them in the S5 test build. Lead calls D34a, D36a–D36c.
**Broke/surprised us:** the memory guard paused Nick's run while he used the laptop (1.8 GB free); the reason was in
the log only, now on every page, with auto-resume.
**Next:** S5 bites, overnight.

## 2026-11-25 — Sprint S4 — Bite 6c: Labeled so far, project row from disk (builder)
**Branch:** sprint/4-labeled (stacked on sprint/4-feedback-b)
**Done:** Nick's items 9, 9a, 8a: a "Labeled so far" grid on the Labeling page (newest first, live while Run goes
on, legend and large viewer shared with the preview), and the project page's SAM labeling row counted from disk.
Self-tested with real SAM: a new frame appeared first in the grid during Run with no page reload.
**Broke/surprised us:** the large viewer only existed with a preview; it is now always on the page. I first
numbered this "bite 8"; renamed to the lead's 6c.
**Next:** QE on PRs 42 and 45; the lead closes S4 after they merge.

## 2026-11-25 — Sprint S4 — Bite 6b: live job boxes, Resume, memory-guard auto-resume (builder)
**Branch:** sprint/4-feedback-b (stacked on sprint/4-feedback)
**Done:** Nick's items 4–8: one job panel and banner (`_job.html`) on every page, live fragments + `live.js`
instead of reloads, progress bar with a running sign and "done by", Resume next to the state and in a banner,
memory-guard reason on the job and auto-resume (D36c), job status on the project page. Self-tested with real SAM:
paused from the Jobs tab, the Labeling tab followed with no reload; resumed from the banner, it followed back;
a 40 GB limit gave "Paused by the memory guard: 22.6 GB free (limit 40 GB)" on the page.
**Broke/surprised us:** Preview / Run stayed greyed after a pause until reload: buttons now follow the job
(`data-job-lock`). A background tab stops polling and catches up within 2 s when shown.
**Next:** QE on PR 42; then bite 6c (Labelled so far, project row).

## 2026-11-25 — Sprint S5 — Plan (planning lead)
**Branch:** sprint/5-plan (docs only)
**Done:** S4's test checklist passed (Nick, lead chat, 10:13 PM: "I've tested everything in the check list and it
passes"); his feedback items are S4's last bites, re-checked in the S5 test build. S5 planned under CLAUDE.md
rule 7: seven bites in TRACKER S5 (review state, export writers, review page, urchin types and fast tagging, add a
missed object, export page + licences + README, SAM quality), DESIGN §Planned for S5, Lead calls D40–D46 (SPEC Q9,
Q11). Nick saw straight edges on area masks at tile seams on several frames: bite 7 (D45).
**Broke/surprised us:** there is no page yet to see a finished run's frames; S4's "Labelled so far" item covers it.
**Next:** QE on the plan; the S5 builder starts bite 1 tonight.

## 2026-11-25 — Sprint S4 — Bite 6: Nick's test-build feedback (builder)
**Branch:** sprint/4-feedback
**Done:** Run panel reordered (time, finish clock time, then a class | frames-to-run table), Estimate, Preview and
job status lines in the same order; Cancel ends the worker at once, also while pausing (D34a), and a pausing job
says what it waits for; `aten::_assert_async` goes to the job log only (D36b). Self-tested with real SAM on the
scratch folder: Pause, then Cancel while pausing ended the job 3 s after the click; frame 9 was not written.
**Broke/surprised us:** the first try was paused by the memory guard (1.8 GB free) while the test suite ran
alongside, which is the guard working; a quiet second try passed. "pausing — pausing: …" read twice; reworded.
**Next:** QE on the PR, then Nick's S4 re-test.

## 2026-11-25 — Sprint S4 — Bites 1a–5b (builder)
**Branch:** sprint/4-jobctl-core, 4-sam-jobs, 4-extract-jobs, 4-estimate, 4-limits, 4-schedule, 4-awake (PRs 32–37, 39)
**Done:** job control as `app/jobctl/` (one queue, records in `<data_dir>/jobs/`, workers in their own session with
`pause` on stdin, interrupted after a quit, one app per data folder); SAM, extraction and playback copies on it
(`app/jobs.py` removed; Stop became Pause); Jobs page and dashboard "Unfinished job"; Estimate (1 + 5 frames) and
rolling remaining time; limits (device, threads, nice, pause, memory guard on psutil available, measured: D36a
2 GB) and the CPU-fallback warning; Start at / Stop by with Start now and missed; keep awake, per-job summary,
morning summary, log page. Each bite self-tested in the browser, most with real SAM on the scratch data folder.
QE found real races: a quick restart + Resume ran an item twice (fixed: worker PID kept in the row, the queue
waits for it); an Apply while paused was undone on Resume; Resume dropped a future Stop by.
**Broke/surprised us:** my scripted TRACKER edit once matched S2's "Bite 2" and pasted 117 lines (fixed; edits are
now scoped to the S4 section). `vm_stat` "Pages free" reaches 0 GB in ordinary SAM runs; psutil available does not.
A test raced the runner (files ready before the job row said done); fixed. The laptop was on battery during the
keep-awake self-test: the warning showed, and macOS listed the process's idle and system sleep assertions.
**Next:** QE on PRs 37 and 39; then the lead hands Nick the S4 test build (TRACKER Demo).

## 2026-11-25 — Sprint S4 — Plan (planning lead)
**Branch:** sprint/4-plan (docs only)
**Done:** S4 (job control) planned under CLAUDE.md rule 7: five bites in TRACKER S4, DESIGN §Planned for S4, Lead
calls D32–D38 (module `app/jobctl/` with one queue and records in `<data_dir>/jobs/`; worker protocol with `pause`
on stdin and progress from the artifacts; pause / resume / interrupted jobs; estimate 1 + 5 frames; limits and a
measured memory guard; schedule; keep awake). SPEC Q10 points at D36.
**Broke/surprised us:** a hook on this laptop blocks shell commands that name the macOS keep-awake tool: builders
test keep awake through the app, and tests use a fake command (DESIGN §Planned for S4).
**Next:** the S4 builder starts bite 1a.

## 2026-11-25 — Sprint S3 — Demo passed
**Branch:** sprint/3-demo-passed (docs only)
**Done:** Nick ran the S3 test build on `main` at `49e1db8` and wrote "S3 passes" in the planning lead's chat
(5:03 PM). Bites 1–6 merged: PRs 20, 21, 22, 24, 27, 28; docs PRs 19, 23, 25, 26. Lead calls D22–D29, D31; Nick's
class form D30 replaced D25. S3 marked `[x]`; bites 1–3 ticked with their PRs.
**Broke/surprised us:** kelp prompts are weak (n = 6 frames; shoots come in pieces): re-check on more footage
later (icebox). Whole-frame SAM on a 5.3K frame peaked at 26.7 GB Apple GPU memory (input for S4's memory guard).
Two builders were briefly started for bites 5–6; the duplicate was archived before it changed anything.
**Next:** S4 (job control), planned by the lead.

## 2026-11-25 — Sprint S3 — Bite 6: class editor form
**Branch:** sprint/3-class-form (from sprint/3-viewer, bite 5)
**Done:** the YAML text box is replaced by a form: rows with name, kind, prompt chips, group and "pixels
count as" drop-downs, ↑ ↓, Remove, "+ Add class" with the next free id, and the SAM settings as labelled
number fields. Every change is checked on the server with the same checks as classes.yaml; Save is off
while there is a problem. A fuzz test (1,200 random form inputs) shows no input saves a file that fails
the checks, and a refused save leaves the file untouched. 168 tests.
**Broke/surprised us:** leaving a text box redrew the table and dropped the click on the next box; the
redraw now waits for the focus to move and gives it back.
**Next:** QE on the bite 5 and 6 PRs.

## 2026-11-25 — Sprint S3 — Bite 5: large viewer and class legend on the Labeling page
**Branch:** sprint/3-viewer (PR 27; built on bite 4's branch, `main` merged in after PR 24's squash)
**Done:** clicking a preview frame opens S2's viewer on the page (arrows, Esc, zoom, pan) with the masks;
a class legend (toggle, "only", final class map) drives the tiles and the viewer together; objects boxed,
areas not, and the legend says so. Masks are decoded inside their box only and cached: on a synthetic 5.3K
frame with 150 masks a toggle went from 1.9 s to 0.01–0.05 s (0.5 s the first time). 161 tests.
**Broke/surprised us:** a class toggle in the viewer reset the zoom; `viewerShow(i, true)` now keeps it.
**Next:** QE on the bite 5 PR; then bite 6 (class editor form).

## 2026-11-25 — Sprint S3 — Bite 4: Run, Stop, re-run only what changed, overlap rules
**Branch:** sprint/3-run (PR 24)
**Done:** Run on every kept frame with Stop and carry-on; the page lists the classes that will run and those
unchanged; `app/sam/overlap.py` (D22) with a "final class map" toggle. Self-test with real SAM on 8 4K frames:
Stop at frame 2, Run carried on; a new class ran alone, and the other classes' results stayed unchanged.
**Broke/surprised us:** the first estimate (preview s/frame × the share of units) said 1 min for one new class;
it took 3 min 43 s, because reading, tiling and image encoding cost about 21 s per frame however few units run.
The estimate is now a fixed cost per frame plus a per-unit cost.
QE fixes (PR 24 FAIL at `77b11bd`): class ids capped at 254 (the class map is one byte, 255 = untagged);
a frame with an unreadable `sam_raw` file is skipped and named instead of stopping Run; Stop only shows during a
Run; D31 in `overlap.py` (a reviewed mask beats an unreviewed one at IoU > 0.5).
Nick's feedback on the Labeling page (viewer, mask legend, class editor) is captured separately.
**Next:** QE on PR 24; then Nick's feedback items.

## 2026-11-25 — Sprint S3 — Bite 3 bench: kelp prompts, D10 re-check, minimum mask area
**Branch:** sprint/3-preview (main merged in after PR 21's squash, `c24dba4`)
**Done:** kelp prompts picked from the overlays of 6 restoration frames: kelp shoot "young kelp", kelp area
"kelp" ("kelp stipe" found nothing; "kelp forest" covered open water). D10 re-checked on 9 urchin frames from
5 videos (3 sites): tiles keep 3–4× more urchins on dense 4K frames, the same on close 5.3K frames, at 4–8× the
time; D10 holds. D24: the smallest of 580 urchin masks is 948 px and the small ones are real, so
`min_mask_area_px` 500 (a floor for specks). Numbers in DESIGN §Bench results.
**Broke/surprised us:** whole-frame SAM on 5312 px frames peaked at 26.7 GB Apple GPU memory (tiles 16.3 GB).
Three test site A videos are 1280×960, so they are never tiled.
**Next:** draft PR for bite 3 to QE; then bite 4 (Run, re-run, overlap rules).

## 2026-11-25 — Sprint S3 — Bites 1–2 built, bite 3 preview in progress; builder rotates
**Branch:** sprint/3-classes (PR 20, merged `373521d`), sprint/3-sam-runner (PR 21), sprint/3-preview (no PR yet)
**Done:** bite 1: `classes.yaml` with checks naming the line, Labeling page with edit / Save / Reload, upright
EXIF helper (review thumbnails fixed). Bite 2: SAM worker process, `sam_raw/<frame file>.json`, tile-edge
duplicates (D23, cut pieces unioned after QE), area masks one per prompt, re-run by settings key. Bite 3 code:
Preview on 3 frames with toggles, counts, s per frame and peak memory; ran with real SAM in the browser
(65 s per 4K frame, 12.8 GB Apple GPU). 132 tests.
**Broke/surprised us:** the bench frames from 3 videos showed urchins on 2 frames only; "kelp stipe" found
nothing on 6 restoration frames. macOS `._` files appear in `sam_raw/` on the exFAT SSD.
**Next:** bite 3's kelp prompts, D10 re-check on more urchin frames, D24 minimum area, PR (handoff note in the notes folder).

## 2026-11-25 — Sprint S3 — Plan
**Branch:** sprint/3-plan (docs only)
**Done:** planning lead wrote the S3 plan (CLAUDE.md rule 7): four bites in TRACKER (classes, SAM runner and
results files, prompt preview, run + re-run + overlap rules), DESIGN §Planned for S3, Lead calls D22–D27
(SPEC Q2 overlap rules and kelp shoot; Q10 SAM defaults; classes edited in the browser; preview frames;
EXIF orientation of stills).
**Broke/surprised us:** nothing.
**Next:** QE reviews the plan; then the S3 builder starts bite 1.

## 2026-11-25 — Sprint S2 — Demo passed
**Branch:** sprint/2-demo-passed (docs only)
**Done:** Nick ran the S2 test build and wrote "the demo passes" in the builder chat (12:09 PM).
Every S2 PR is merged (last code PR: PR 15, filter rows, `4fad379`; then docs PR 17, `106f867`). S2 marked `[x]` in TRACKER.
**Broke/surprised us:** nothing new.
**Next:** S3 (SAM on single frames), planned by the lead.

## 2026-11-25 — Sprint S2 — Bites 4 (review frames) and 5 (stills + resume) merged
**Branch:** sprint/2-frames-4 (PR 14), sprint/2-frames-5 (PR 16), sprint/2-frames-45-done (docs only)
**Done:** Bite 4: `app/stages/review.py`; grid of 640 px copies with a 1–8 per-row slider, arrows,
`D` (to `rejected/`), `K`, `Z`; full-screen viewer shared with Extract (`viewer.js`); "Show dropped"
with `K` = `kept_hand` (D20); Skip and Done. QE Lows fixed: undo keeps a step whose frame Extract
changed (the hand mark survives a plan change); preview and status counts use the plan. Bite 5:
still-image folders copied byte for byte into `frames/`, counted apart, skipping clips, extraction
and filters (D21, Lead call); a truncated JPEG is counted unreadable (QE Medium); Extract shows how
far a stopped run got and carries on. 94 tests. S2 Demo run end to end in the builder's browser
on the bite 5 head (notes folder, `s2-demo-run-2026-11-25.md`).
**Broke/surprised us:** force-push is blocked in builder sessions, so branches take `main` by
merge, not rebase; PR 16 was stacked on PR 14 and retargeted after the squash merge.
S2 Demo re-run on `main` at `4fad379` (after PR 15): 37 kept + 3 blurry + 0 duplicate = 40 = live
count; D / Z / D; restart kept all four stages and the frame in `rejected/`; 6 stills in review.
**Next:** Nick's S2 test build; the checklist is `s2-test-build-checklist.md` in the notes folder.

## 2026-11-25 — Sprint S2 — Filter rows simplified (Nick's feedback on 3b)
**Branch:** sprint/2-filter-rows (from main `87310c0`)
**Done:** Nick found the filter examples too much and their labels confusing ("the sharpest
frames dropped"). Now one row per filter showing every frame it would drop, scrolling sideways; click
opens the viewer. Order (Nick's second look): most blurry and least unique (fewest bits
differing from the last kept frame) on the left. The blur row follows the setting at which each
frame drops, so a stronger blur only adds on the right (QE); the duplicate row can still gain
frames mid-row.
After PR 14 (bite 4) merged: main merged in, `kept_hand` kept (never ranked by blur, still a
duplicate anchor), and the rows load the 640 px `/framethumbs/` copies; the viewer still opens
the full-size frame. 89 tests. The kept-side and paired examples are gone. Browser
check on the scratch project at 30 % / 20: rows of 12 and 14 in order (sharpness 4 → 141,
11 → 19 bits). 82 tests.
**Broke/surprised us:** Nick's app on port 8000 was an old copy from the previous builder's
folder, so he saw no filters at first.
**Next:** QE reviews the draft PR; the lead merges.

## 2026-11-25 — Sprint S2 — Bite 3b merged; builder rotates
**Branch:** sprint/2-frames-3b-done (docs only)
**Done:** PR 9 (bite 3b) merged by the lead as `1284232`, matching QE's PASS on `5a72243`, under
the new working rules (PR 10, `36b499f`). TRACKER 3b items marked done.
**Broke/surprised us:** Nick did not run the 3b manual test before the merge; under the new rules
it moves into the S2 test build (the four filter steps in PR 9's description).
**Next:** bite 4 (review frames) by the next builder session; handoff note in the session notes.

## 2026-11-25 — Sprint S2 — Bite 3a merged; bite 3b: blur and duplicate filters
**Branch:** sprint/2-frames-3b (from main `f9f14b2`, after PR 7 merged)
**Done:** PR 7 (bite 3a) merged as `f9f14b2` after QE PASS on `5a3d96d` and Nick's word. Bite 3b
plan approved by Nick. `extract.py`: a pure filter rule (per video, blur first, then duplicates
against the last kept frame), a read-only preview with examples at each cut-off, and Apply,
which moves files between `frames/`, `dropped/blurry/` and `dropped/duplicate/` (never erasing)
and repairs a file left in the wrong folder by a stop. Extract applies the saved values at its
end and never decodes a frame already in one of those folders (QE PR 7 watch item). Extract
page: two sliders with live counts, example frames (click opens the viewer), Apply. 8 new tests
(82 in total). Browser check on the scratch copy of 44 real frames: 30 % / 20 bits gave
18 + 12 + 14 = 44 and the folders held 18 / 12 / 14 files; Extract again decoded nothing;
0 % / 0 brought all 44 back.
**Broke/surprised us:** with the default duplicate value an older test's synthetic video lost a
frame as a duplicate (its frames look alike), so that test turns the filters off. Example
frames are full-size 4K files and take a moment to appear.
QE PASS-with-nits on `845ec27`: rebased on main, decision renumbered D19 (D18 is the urchin type from PR 8), a non-integer duplicate value now gets 400.
**Next:** QE reviews the draft PR; Nick runs the 3b manual test; then bite 4 (review frames).

## 2026-11-25 — Sprint S2 — Bite 3a: QE findings fixed
**Branch:** sprint/2-frames-3 (PR 7, still a draft)
**Done:** QE PASS-with-nits at c182fa2 had three findings. (1) Frames from earlier settings stayed `kept`
  (12 kept for a plan of 3): they now move to `dropped/unplanned/` and come back if asked for again (D17a).
  (2) Rotated videos would fail every frame: decoding goes through a PPM pipe, so frames come out upright.
  (3) TRACKER 3a items marked [x]. Two tests added; 72 pass.
  Nick asked for an in-page frame viewer (like iPhoto): click a frame to see it large, arrows or < > move
  through every kept frame, Esc or Close leaves. Then full screen (browser Fullscreen API), no frame
  around the image; click zooms to actual pixels at that point, scroll / pinch zooms, drag pans, 0 fits.
  Nick did not see the changes: the browser kept old saved copies of the scripts. Script and style
  links now carry a content hash (`?v=`) and /static answers `Cache-Control: no-cache`.
  QE PASS-with-nits at 730b58e; its Low finding fixed: a stop between moving a frame and updating its
  row is repaired on the next run (test added, 74 pass). The 3b watch item is in TRACKER.
**Broke:** nothing known.
**Next:** QE verdict on the new head (new QE session not running yet); Nick's manual test; then bite 3b.

## 2026-11-24 — Sprint S2 — Bite 3a: sampling plan, extraction, counts
**Branch:** sprint/2-frames-3
**Done:** Nick said to keep working in this session (instead of rotating). `app/stages/extract.py`:
sample times inside clips (whole video if none), cap spread evenly over all samples; frames
decoded from the original with ffmpeg and saved by Pillow at JPEG quality 95 as
`<video-stem>_<path-code>_<ms>.jpg` (spaces in the stem become _); blur score and dHash stored per
frame with its video and timestamp; temp name first, one database row per frame, so a re-run only
makes missing frames. Extract page: settings, live count while typing, background job with
progress, counts, the first 12 frames. 7 new tests (70 in total). Real run on 2 SSD videos
(scratch project): 44 frames as planned, 3840 px wide, 46 MB, 20 s; blur scores 4.5–584.
**Broke/surprised us:** nothing.
**Next:** QE reviews the draft PR; Nick runs the 3a manual test; then bite 3b (filters).

## 2026-11-24 — Sprint S2 — Bite 2 merged; bite 3 planned (session rotates)
**Branch:** sprint/2-frames-3 (from main `c730e20`)
**Done:** PR 6 (bite 2b) merged as `c730e20` after QE PASS on `5e52833` and Nick's "ship it".
Bite 3 plan approved by Nick: split 3a / 3b, blur cut-off per video, dropped frames moved to
`dropped/` folders (DESIGN D17). Measured on two SSD videos (scratch output only): full-size frame
0.5 s (4K) / 0.8 s (5.3K) by seek; JPEG q95 save 0.02–0.04 s, 1.5 / 2.0 MB; blur + dHash ~0.03 s.
**Broke/surprised us:** sharpness scores differ ~5x between videos (why D17 is per video). A running
app copy serves new templates with old code after a branch switch (500s in Nick's log); restart fixes it.
**Next:** bite 3a in a fresh builder session (TEAM_RULES 9: this one covered bites 1–2).

## 2026-11-24 — Sprint S2 — Bite 2b: clip marks (I / O), clips.json, counts
**Branch:** sprint/2-frames-2b (from main `9b296cd`, after PR 5 merged)
**Done:** plan approved by Nick. Timeline under the player with clip bands and a playhead
(click to jump); keys I / O / Space / arrows (Shift = 5 s), ignored while typing a note; clip list
with note, Go to, Start = now, End = now, Delete; every change saved at once to `clips.json`
(atomic). Server checks each video's clips: order, overlap, at least 0.5 s, inside the video.
Counts per video and in total at one frame every 2 s (whole video when unmarked); Pick clips row
on the project page shows "N clips, M:SS marked". 4 new tests (61 in total). Browser check with
real key presses on a real video: I at 0:05, O at 0:15 made the clip; an overlapping clip was
refused with its message; a note survived a reload; Delete returned the video to "whole video".
From Nick's manual test: clearer refusal messages and button names (Set start here / Set end
here, hover hints); a clip's band and its row light up together when either is clicked; each row
shows the clip's first frame (made from the copy at that time, cached in `clipthumbs/`), which
changes when the start is trimmed. 63 tests.
**Broke/surprised us:** Nick's 2a test found an empty strip: macOS writes `._` shadow files next
to every file on the SSD (fixed in PR 5).
**Next:** QE reviews the draft PR; Nick runs the 2b manual test; then bite 3 (extract frames).

## 2026-11-24 — Sprint S2 — Bite 2a: playback copies and player
**Branch:** sprint/2-frames-2a (from main `4d11e30`)
**Done:** bite 2 plan approved by Nick: split 2a (player) / 2b (marks), copies 960 px wide.
`app/jobs.py`: one background worker, jobs queued and run one at a time with percent and time
left. `app/stages/clips.py`: 960 px H.264 playback copy (Mac's built-in encoder; a GoPro .LRV
is repackaged instead) and a strip of one thumbnail every 5 s made from the copy, both written to
temporary names first. Pick clips page: video list with progress, the player, the strip (click to
jump). 6 new tests (55 in total). Browser check on 2 real 4K videos: the copy was made in the
background, the page reloaded when ready, clicking the 0:20 thumbnail jumped the player to 20 s.
**Broke/surprised us:** measured before coding: decoding the originals with the Mac's video chip
was slower on 5.3K and failed on 4K, so originals are decoded in software. GoPro files carry a
data track that has to be left out of the copy.
**Next:** QE reviews the draft PR; Nick runs the 2a manual test; then bite 2b (I / O marks).

## 2026-11-24 — Sprint S2 — Bite 1b: ingest page
**Branch:** sprint/2-frames-1b (from main `b00be85`, after PR 3 merged)
**Done:** plan approved by Nick. `app/stages/ingest.py`: find .MP4 / .MOV under a folder and its
subfolders, skip `._` files, .LRV / .THM and hidden folders; ffprobe details plus a one-frame
decode check; GoPro chapters grouped; same name + size counted once ("also in"). Ingest page with
a folder browser (starts at `video_roots`, or a pasted path), tick boxes, add / remove; the
project's Ingest row shows "done · N videos (M recordings)". 12 new tests (43 in total), one
proving source files are byte-identical with the same modified time afterwards.
On the SSD: 29 videos listed, 17 with "also in", none failing the decode check. The first page
load takes ~6.6 s (ffprobe + decode of 29 videos); later loads ~0.1 s (cached while the app runs).
Nick's manual test (2 videos added) worked; he asked for a Finder-style thumbnail per video:
added (one frame 10 % in, 240 px, cached in `<data_dir>/thumbs/`); the first load that builds all
29 took ~16 s, later loads reuse them.
**Broke/surprised us:** of two copies, the one in the folder that sorts first is the one listed.
`uv run app` right after stopping a copy said "port in use" (closing connections); fixed.
**Next:** Nick runs the 1b manual test; QE reviews the draft PR; then bite 2 (clip picker).

## 2026-11-24 — Sprint S2 — Bite 1a: app skeleton (start, settings errors, projects)
**Branch:** sprint/2-frames
**Done:** bite 1 plan approved by Nick, split into 1a (skeleton) and 1b (ingest); same-name,
same-size videos will count as one. `uv run app` serves on 127.0.0.1:8000 and opens the dashboard.
Settings problems show as a red box in the browser and the settings file is re-read on every
page load. Projects: create / open / list under `<data_dir>/projects/`, with `project.json` and
`state.sqlite`; the project page lists the six stages. 14 new tests (31 in total) pass.
**Broke/surprised us:** FastAPI form posts need `python-multipart` (Apache-2.0), which the
plan did not list. The SSD's video folder holds 46 videos but only 29 distinct ones: 17 are
copies in a second folder. No GoPro-named files there, so chapter grouping can only be tested on
made-up names.
**Next:** Nick runs the 1a manual test; QE reviews the draft PR; then bite 1b (ingest).

## 2026-11-24 — Sprint S2 — Plan written (planning lead)
**Branch:** sprint/2-frames
**Done:** S1 merged to main as `a362495` (QE PASS on `db29464`; Nick ran the demo). S2 plan
approved by Nick: five bites in TRACKER, planned design in DESIGN, D12. Kelp and kelp shoot are
starting classes again (D11). SPEC Q1, Q6, Q13 and part of Q10 answered.
**Broke/surprised us:** the S1 demo video had almost no urchins but did have kelp.
**Next:** S2 bite 1, plan nibble — Nick gate.

## 2026-11-24 — Sprint S1 — SAM test runner built; Apple GPU works with run-time fixes
**Branch:** sprint/1-sam-test
**Done:** plan approved by Nick. `pyproject.toml` (uv, Python 3.12, torch 2.10.0, Meta's sam3
pinned at `31cb7e6`). `app/sam_test/`: frame pull, one worker process per attempt, report page
with overlays embedded, click and box test. 9 unit tests on synthetic images (13 by the end of S1). Smoke test with
untrained weights: text, click and box prompts run on the Apple GPU (~2.3 s per 1008 px image).
Dry run on a real video: frames extracted; report shows the "download the weights" error.
**Broke/surprised us:** torch 2.15.0 aborts on the Apple GPU on macOS 14.6 → pinned 2.10.0 (D7).
Meta's image code needs six run-time fixes off-CUDA plus PyTorch's CPU fallback (D8). The bite
is ~630 lines of app code, about twice the plan's ~340, because of the fixes and the worker.
Later the same day: Nick's first real run found nothing — my bfloat16 replacement gave NaN
scores on the Apple GPU (fixed, CPU and GPU now agree). Added `--tile` and `--cutoff`, one folder
per setting combination and an all-runs index page. SAM 3.1 at 504 px tiles: 233 s per frame,
finds urchins only in patches and calls many urchins "sea anemone" (DESIGN, Bench results).
The Hugging Face `LICENSE` for `facebook/sam3.1` matches the GitHub one word for word.
Then (Nick approved the download): SAM 3 gives the same text results as 3.1, but its click
model works (clean urchin outline from one click). The prompt word "urchin" finds far more than
"sea urchin" (DESIGN, Bench results). Added `--prompts`. Licence of `facebook/sam3` = GitHub text.
Nick chose SAM 3 + "urchin" as defaults and to close S1 (D10). Smaller crops do not help
mid-range urchins (504 → 4, 336 → 2, 252 → 0 kept on one hazy patch).
**Next:** Nick runs the S1 demo; QE reviews the draft PR; then S2 plan.

## 2026-11-24 — Sprint S0 — Spec review edits, QE fixes, SAM test sprint added
**Branch:** sprint/0-scaffold
**Done:** Nick ran the S0 demo (3 checks passed). QE gave PASS-with-nits on 51dabf1; its 12
findings are fixed or answered. Ten spec edits from Nick's review written to
`docs/source/mvp_spec.md`. New sprint S1 "SAM test on the laptop" added; later sprints moved
down one. `uv` installed; Nick logged in to Hugging Face and confirmed access to `facebook/sam3.1`.
**Broke/surprised us:** `brew install hf uv` started building `llvm` and `rust` from source on
macOS 14 — stopped; use the standalone `uv` installer and `uvx hf`. The SAM 3 readme lists a
CUDA GPU as a prerequisite and does not mention Apple chips.
**Next:** S1, plan nibble — Nick gate.

## 2026-11-24 — Pre-work — Project scaffolded

**Branch:** n/a
**Done:** docs created from `template_LLM_project`; SPEC and sprint ladder filled from
`docs/source/mvp_spec.md`; `.gitignore` and `config.example.toml` added. Planning session, no app code.
**Broke/surprised us:** nothing yet.
**Next:** Nick runs the S0 demo; then S1 plan nibble — Nick gate.
