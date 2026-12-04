# MILESTONE_1.md — Build 2, milestone 1: hardware results (2026-12-03)

*Written 2026-12-03 for the next team. It closes the first major milestone: a labeling app, real labels on Nick's
own frames, trained detectors and instance segmenters, and the same models run and scored on all three bench
boards. Read this, then docs/TRACKER.md (the next open items), then DESIGN's decision log for the details.*

**How to read the numbers.** Every number below comes from a file named next to it. "n/a" means not measured.
Run folders are under `~/NereusData/urchin_detector_pipeline/bench_app_3/bench/` (unit 2, the Pi 5) or
`bench_app_4/bench/` (unit 1, the Pi Zero 2W); they stay out of git. Card results files (`rig_test_5_card*.md`,
`rig_test_6_card*.md`) and the lead's log (`build2_spec_lead_status.md`) live in the Build 2 lead's side-session
notes folder on Nick's laptop, also out of git. "Card" = a QE-reviewed bench test card (D83).

---

## 1. What we built

**The labeling app (Build 1, sprints S0–S5, done).** A local browser app on Nick's laptop: ingest videos, pick
clips, extract frames, review frames, SAM 3.1 labeling on the laptop, review labels, export COCO boxes and
per-pixel masks (TRACKER S0–S5; SPEC §Goal). Images never leave the laptop except to the bench boards, which Nick
approved for his frames (lead log, 2026-11-30 9:24 PM; D123).

**The OWL → SAM flow (sprint SO, D125).** OWLv2 screens every video for stills worth labeling, its boxes prompt
SAM, and Nick reviews boxes and masks on two shared review pages (D125, D125r; PRs
[227](https://github.com/nickraymond/urchin_detector_pipeline/pull/227),
[238](https://github.com/nickraymond/urchin_detector_pipeline/pull/238),
[247](https://github.com/nickraymond/urchin_detector_pipeline/pull/247),
[258](https://github.com/nickraymond/urchin_detector_pipeline/pull/258),
[265](https://github.com/nickraymond/urchin_detector_pipeline/pull/265),
[266](https://github.com/nickraymond/urchin_detector_pipeline/pull/266)). The screen keeps one still per 2.5 s
window (D100). One full screen: 29 videos, 1,886 stills, 962 s wall, 0.20× footage time, 0 errors (lead log,
2026-11-30 10:51 PM). SAM masks cut at tile seams were fixed twice: OWL box prompts not cut at tile edges (D23c,
[PR 260](https://github.com/nickraymond/urchin_detector_pipeline/pull/260)) and a click inside a cut piece when the
text prompt misses (D23d, [PR 269](https://github.com/nickraymond/urchin_detector_pipeline/pull/269); seam cuts
26 → 3 on 10 frames, DEV_LOG 2026-12-03 builder 16).

**Datasets and training (S8, S10, S11).**
- Urchinbot pre-training set (`s8_squares` v2, outside data, D115): m1 and m4 below were trained on it.
- Nick's own labels: project `reefcheck_r1`, 136 frames, 3,010 urchins; version v1 split by site-date: train
  95 frames / 2,415 urchins, valid 28 / 357, test 13 / 238 (lead log, 2026-11-30 9:27 PM). Every Nick's-frames
  number below is on these 13 test frames.
- Training runs on the laptop's Apple GPU as a job (S8), with a GPU-vs-float64 check (D65a,
  [PR 214](https://github.com/nickraymond/urchin_detector_pipeline/pull/214)).
- A model may start from another project's model (D122,
  [PR 219](https://github.com/nickraymond/urchin_detector_pipeline/pull/219)); an instance segmenter may start
  from a YOLOX detector's weights (D124, [PR 226](https://github.com/nickraymond/urchin_detector_pipeline/pull/226)).
- Board files are full int8 with a p99.9 clamp per conv folded into the int8 ranges (D118,
  [PRs 209](https://github.com/nickraymond/urchin_detector_pipeline/pull/209) and
  [210](https://github.com/nickraymond/urchin_detector_pipeline/pull/210)).

**The bench / HIL (S7, S11).** Two bench units, driven from the laptop by test cards (D81–D86):
- **Unit 1:** a Pi Zero 2W (runs models on its CPU with LiteRT, 4 threads) hosting AE3 #1 and an N6.
- **Unit 2:** a Pi 5 hosting an ST N6 (OpenMV) and, since 2026-12-03, AE3 #2. The Pi 5 is the AE3 host from now
  on (D127).
- The bench agent sends prepared 256-px tiles to a board, reads raw outputs back over USB CDC, and the laptop
  scores them against the laptop's own int8 run (D116, D116a, D123). Output lines are numbered and hashed and
  re-asked when cut (PR [211](https://github.com/nickraymond/urchin_detector_pipeline/pull/211)). A wedged AE3 USB
  link gets one USB reset and one retry (D126, [PR 270](https://github.com/nickraymond/urchin_detector_pipeline/pull/270);
  records in [PR 273](https://github.com/nickraymond/urchin_detector_pipeline/pull/273)).

### The models

| Name | Model type | Trained on | Start | Source |
|---|---|---|---|---|
| m1 SiLU | YOLOX-Nano detector, SiLU, 256 px | Urchinbot (`s8_squares` v2) | scratch, 120 epochs | lead log 2026-11-29 |
| m4 ReLU6 | YOLOX-Nano detector, ReLU6, 256 px | Urchinbot, m1's recipe | scratch | lead log 2026-11-30 8:09 AM, 1:21 PM |
| m2 | YOLOX-Nano detector, ReLU6, 256 px (`rc1-yolox-nano-relu6-conv-256-c1`) | Nick's frames, reefcheck_r1 v1 | from m4, 300 epochs | lead log 2026-11-30 10:03 PM |
| m1 scratch (seg) | yoloxproto-nano instance segmenter, 256 px (`rc1-yoloxproto-nano-conv-256-c1`) | Nick's frames | scratch, 300 epochs | lead log 2026-11-30 9:27 PM |
| m3 (seg) | yoloxproto-nano instance segmenter, 256 px (`rc1m3-yoloxproto-nano-conv-256-c1`) | Nick's frames | from Urchinbot m1 (D124) | lead log 2026-12-01 10:15 AM |

---

## 2. Hardware summary

**Common facts.** Every model is 256 px input, int8 on the boards (one float32 row on the Pi, card 51). Every
Nick's test frame is resized by 0.603 to 772 × 579 and cut into **24 tiles** of 256 px (`images.jsonl` of every
image run on Nick's frames, cards 53, 54, 56, 58, 59, 62–64: `scale` 0.60274, `resized` [772, 579], 24 tiles). Urchinbot test images are cut into
35 or 48 tiles (`images.jsonl` of runs 20261129-234142-card18, 20261130-004014-card38). "ms per tile" is the
median of 3 windows × 300 inferences on the board (`timing.jsonl`). "Model-only s per frame" = tiles × ms, the
board's compute alone. "Bench wall s per frame" = the median `seconds` per frame in `images.jsonl`: the whole test
harness, mostly moving raw outputs back over USB (section 3). Box AP50 is at IoU 0.5, score ≥ 0.3, with a 95 %
bootstrap interval; R = recall, P = precision.

**Test sets.** m2, m1 scratch and m3: Nick's 13 test frames (238 urchins). m1 SiLU and m4: the first 20 Urchinbot
test images (100 urchins), so their accuracy is not comparable with m2's.

### Pi Zero 2W (unit 1, CPU, LiteRT, 4 threads)

| Model | Type | Input px | int8 / float | ms per tile | Tiles per frame | Model-only s per frame | Bench wall s per frame | Box AP50 [95 %] | Mask AP50 | Recall | Precision | Source |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| m1 SiLU | YOLOX-Nano det | 256 | int8 | 21.42 | 35–48 | 0.75–1.03 | 4.97 | 0.332 [0.196–0.466] | n/a | 0.330 | 0.359 | card 46f, run 20261129-234142-card18 |
| m1 SiLU | YOLOX-Nano det | 256 | float32 | 57.93 | 35–48 | 2.03–2.78 | n/a | 0.558 [0.431–0.667] | n/a | 0.58 | 0.372 | card 51c (rig_test_5_card51_results.md) |
| m4 ReLU6 | YOLOX-Nano det | 256 | int8 | 19.80 | 35–48 | 0.69–0.95 | 5.20 | 0.396 [0.276–0.503] | n/a | 0.42 | 0.365 | card 52c, run 20261130-132403-card44 |
| m2 | YOLOX-Nano det (ReLU6) | 256 | int8 | 19.62 | 24 | 0.47 | 2.87 | 0.807 [0.729–0.872] | n/a | 0.689 | 0.816 | card 54a, run 20261201-000620-card50 |
| m1 scratch | yoloxproto-nano seg | 256 | int8 | 38.01 | 24 | 0.91 | 5.09 | 0.239 | 0.254 [0.195–0.331] | 0.252 | 0.429 | card 53a, run 20261201-000328-card49 |
| m3 | yoloxproto-nano seg | 256 | int8 | 38.04 | 24 | 0.91 | 5.14 | 0.821 [0.753–0.874] | 0.825 [0.757–0.880] | 0.651 | 0.842 | card 56a, run 20261201-120016-card52 |

The Pi's int8 outputs equal the laptop's int8 run exactly on every card (0 difference; e.g. 184/184 boxes, card 56a).

### Pi 5 (unit 2, as the AE3 and N6 host)

The Pi 5 ran no model itself in this milestone; it only hosts the boards. Its column that matters is bench wall
time: the same AE3 board work takes about 5× less wall time on the Pi 5 than on the Pi Zero (section 4).

| Model | Type | Input px | int8 / float | ms per tile | Tiles per frame | Model-only s per frame | Bench wall s per frame (board on the Pi 5) | Box AP50 | Mask AP50 | Recall | Precision | Source |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| m1 SiLU | YOLOX-Nano det | 256 | n/a | n/a | n/a | n/a | N6: 25.78 | n/a | n/a | n/a | n/a | run 20261130-004014-card38 |
| m4 ReLU6 | YOLOX-Nano det | 256 | n/a | n/a | n/a | n/a | N6: 27.73 | n/a | n/a | n/a | n/a | run 20261130-133016-card42 |
| m2 | YOLOX-Nano det | 256 | n/a | n/a | n/a | n/a | AE3 #2: 17.2–20.5 (6 runs); N6: 15.0 | n/a | n/a | n/a | n/a | runs 20261203-114445/124529/125054/141129/141750/144933-card49; 20261201-004258-card47 |
| m1 scratch | yoloxproto-nano seg | 256 | n/a | n/a | n/a | n/a | N6: 112.3 | n/a | n/a | n/a | n/a | run 20261201-000923-card46 |
| m3 | yoloxproto-nano seg | 256 | n/a | n/a | n/a | n/a | AE3 #2: 112.2, 109.4; N6: 106.1 | n/a | n/a | n/a | n/a | runs 20261203-121834-card50, 20261203-150201-card50, 20261201-120437-card48 |

### ST N6 (OpenMV, on unit 2's Pi 5)

| Model | Type | Input px | int8 / float | ms per tile | Tiles per frame | Model-only s per frame | Bench wall s per frame | Box AP50 [95 %] | Mask AP50 | Recall | Precision | Source |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| m1 SiLU | YOLOX-Nano det | 256 | int8 | 10.53 | 35–48 | 0.37–0.51 | 25.78 | 0.359 [0.212–0.496] | n/a | 0.38 | 0.41 | cards 46a2/46d (lead log 2026-11-30 12:37 AM, 1:04 AM), run 20261130-004014-card38 |
| m4 ReLU6 | YOLOX-Nano det | 256 | int8 | 10.67 | 35–48 | 0.37–0.51 | 27.73 | 0.397 [0.268–0.496] | n/a | 0.43 | 0.384 | card 52a, run 20261130-133016-card42 |
| m2 | YOLOX-Nano det (ReLU6) | 256 | int8 | 10.67 | 24 | 0.26 | 15.0 | 0.800 [0.722–0.863] | n/a | 0.689 | 0.804 | card 54b, run 20261201-004258-card47 |
| m1 scratch | yoloxproto-nano seg | 256 | int8 | 24.47 | 24 | 0.59 | 112.3 | 0.233 | 0.243 [0.185–0.319] | 0.252 | 0.420 | card 53b, run 20261201-000923-card46 |
| m3 | yoloxproto-nano seg | 256 | int8 | 25.39 | 24 | 0.61 | 106.1 | 0.838 [0.779–0.888] | 0.827 [0.761–0.884] | 0.664 | 0.836 | card 56b, run 20261201-120437-card48 |

### Alif AE3 (OpenMV; AE3 #1 on the Pi Zero, AE3 #2 on the Pi 5)

| Model | Type | Input px | int8 / float | ms per tile | Tiles per frame | Model-only s per frame | Bench wall s per frame | Box AP50 [95 %] | Mask AP50 | Recall | Precision | Source |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| m1 SiLU | YOLOX-Nano det | 256 | int8 | 24.18 (/flash), 25.74 (/rom) | 35–48 | 0.85–1.16 (/flash), 0.90–1.24 (/rom) | 209.3 (Pi Zero, 7 of 20 images, then a stall) | 0.495 [0.163–0.705] (7 images only) | n/a | 0.571 | 0.293 | cards 46b2, 46e, 48c; run 20261130-003636-card24 |
| m4 ReLU6 | YOLOX-Nano det | 256 | int8 | 11.65 | 35–48 | 0.41–0.56 | n/a (timing only) | n/a | n/a | n/a | n/a | card 52b, run 20261130-132714-card45 |
| m2 | YOLOX-Nano det (ReLU6) | 256 | int8 | 11.50 (Pi Zero) / 11.42 (Pi 5) | 24 | 0.28 / 0.27 | 106.9 (Pi Zero) / 17.2–20.5 (Pi 5) | 0.800 [0.724–0.864] (Pi 5) | n/a | 0.689 | 0.796 | cards 58a/58b, 62, 63, 64; runs 20261203-115109-card54, 20261203-*-card49 |
| m1 scratch | yoloxproto-nano seg | 256 | int8 | 45.91 (Pi Zero) | 24 | 1.10 | n/a (stalled at frame 1) | n/a | n/a | n/a | n/a | card 53c, run 20261201-005416-card51 |
| m3 | yoloxproto-nano seg | 256 | int8 | 48.39 (Pi Zero) / 48.37 (Pi 5) | 24 | 1.16 | n/a (Pi Zero) / 109.4–112.2 (Pi 5) | 0.823 [0.760–0.876] (Pi 5) | 0.830 | 0.668 | 0.837 | cards 56c, 59a, 64; runs 20261201-123606-card53, 20261203-121834-card50, 20261203-150201-card50 |

Laptop int8 on the same test sets, for comparison: m2 0.807 / 0.689 / 0.816 (AP50 / R / P); m3 box 0.821, mask
0.825 (rig_test_5_card53_54_results.md, rig_test_6_card56_results.md). On Nick's 13 frames the laptop int8 of the
Urchinbot-only detectors scored much lower: m1 0.290, m4 0.372 (lead log, 2026-11-30 10:49 PM).

---

## 3. Real time on video

Model-only frames per second = 1 / (tiles × ms per tile), from the ms above (m2 and m3; computed, not measured as
a video stream).

| Board | m2 detector, 24 tiles | m2, 12 tiles | m3 segmenter, 24 tiles | m3, 12 tiles |
|---|---|---|---|---|
| Pi Zero 2W (CPU) | 2.1 fps (0.47 s) | 4.2 fps | 1.1 fps (0.91 s) | 2.2 fps |
| ST N6 | 3.9 fps (0.26 s) | 7.8 fps | 1.6 fps (0.61 s) | 3.3 fps |
| Alif AE3 | 3.6 fps (0.27 s) | 7.3 fps | 0.86 fps (1.16 s) | 1.7 fps |

Lighter options:
- **Fewer tiles.** 24 tiles is a 128-px stride (tile origins x 0, 128, 256, 384, 512, 516; y 0, 128, 256, 323:
  `miss.py` output). 12 tiles with less overlap (4 × 3; 256 px tiles still overlap to cover 772 × 579) halves the work; whether accuracy holds at tile edges is
  not measured. Shrinking the whole frame into one tile is against Nick's call (TRACKER S7 bite 9: "the urchin are
  too small to shrink the scene").
- **The OWL flow's survey rate, 1 still per 2.5 s (D100).** At that rate every board runs both models on all 24
  tiles inside the 2.5 s with room left: the slowest case is m3 on the AE3 at 1.16 s. The 2.5 s budget holds 127
  m2 tiles on the Pi Zero, 234 on the N6 and 218 on the AE3; 65, 98 and 51 m3 tiles.

**What these numbers are not.** Bench wall time (15–112 s per frame for the N6 and AE3 on the Pi 5; 107–209 s for the AE3 on the Pi Zero;
2.9–5.2 s for the Pi Zero's own CPU) is mostly the test harness: every raw output
tensor of every tile goes back to the laptop as text over USB CDC (e.g. m3 on the AE3: 619,008 output lines for 13
frames, card 64 Part 2). A camera that decodes on the board sends a few boxes. On-device capture, resize, decode
and post-processing (NMS, mask decode) are **not measured** on any board; they are the next timing gap.

---

## 4. What we learned

1. **The AE3 "reboot" is a USB CDC wedge, and D126's automatic reset recovers it.** The MCU keeps running
   (`ticks_ms` 494,370 through a stall) while its USB CDC data path stops answering after a session ends; a USB
   port reset with no power loss clears it; 7 of 7 stalls had the same signature on both hosts and both boards
   (card 60, rig_test_6_card58_results.md). With D126 on main: 2 resets in 4 runs, both recovered in about 2 s,
   13/13 frames each (cards 62a, 63 smoke, 62b and 64b: 0) (rig_test_6_card64_results.md). The outputs did not
   change: m2's three AE3 runs, two with a reset, have identical output-hash sets (card 64). The wedge's trigger
   inside the board is still unknown, and it follows short execs too (card 63).
2. **The Pi Zero corrupts about 3 % of CDC lines and is 5× slower than the Pi 5 host.** Same m2 card: AE3 #1 on
   the Pi Zero 2.74 % of output lines corrupted (1,476 / 53,892) and 105–115 s per frame; AE3 #2 on the Pi 5
   0 / 52,416 and 20.3–23.4 s per frame, 5.2× (card 58). Earlier Pi Zero AE3 runs: 3.56 % (53c) and 2.79 % (46e).
   The boards compute the same (11.42 vs 11.50 ms). So the Pi 5 is the AE3 host (D127).
3. **SiLU vs ReLU6 on the AE3: 24.18 vs 11.65 ms per tile** (m1 vs m4, cards 46b2 and 52b). ReLU6 halves the AE3
   time; it barely changes the N6 (10.53 vs 10.67) or the Pi (21.42 vs 19.80) (lead log, 2026-11-30 1:47 PM). ReLU6
   keeps int8 close to float (m4 float 0.473, int8 0.456) where SiLU lost more (m1 float 0.604, int8 0.465), but it
   lost 0.13 float AP50 on Urchinbot (lead log, 2026-11-30 1:21 PM). m2 (ReLU6, from m4) reached 0.807 int8 on
   Nick's frames, so ReLU6 is the detector to keep.
4. **Float vs int8 on the Pi (card 51).** Nano (m1) at 4 threads: int8 21.55 ms (card 51f; 21.42 in card 46c, section 2), float32 57.93 ms (2.7×); 20-image
   AP50 int8 0.332 vs float32 0.558. Tiny: int8 105.65 ms, float32 about 203 ms cool, sliding to about 253 ms as
   the Pi throttles (68.8 °C); AP50 int8 0.688 vs float32 0.697 (rig_test_5_card51_results.md). Float32 is a fix
   for SiLU's int8 loss on the Pi only; the NPUs need int8. The Pi's float32 output equals the laptop's float32
   exactly.
5. **Starting the segmenter from Urchinbot weights took mask AP50 from 0.25 to about 0.83.** m1 scratch:
   0.254 (Pi), 0.243 (N6). m3 from Urchinbot m1 (D124): 0.825 (Pi), 0.827 (N6), 0.830 (AE3) (cards 53, 56, 64).
   Laptop eval job: 0.25 → 0.84 [0.78–0.90], mean mask IoU 0.22 → 0.67 (lead log, 2026-12-01 10:15 AM; a different
   scale and pipeline from the bench scorer's 0.825).
6. **The three boards agree, so hardware is not the accuracy limit.** Whole test set: m2 box AP50 0.807 / 0.800 /
   0.800 (Pi / N6 / AE3); m3 box 0.821 / 0.838 / 0.823, mask 0.825 / 0.827 / 0.830; all inside each other's
   intervals (card 64). Per frame, the boards' box AP50 differ by at most 0.054 for m2 and 0.090 for m3 (frame 7:
   0.64 / 0.73 / 0.65 on the Pi / N6 / AE3), and within 0.05 on 11 of 13 frames for m2 and 10 of 13 for m3 (cut sheet `pf.json`). The
   Pi equals the laptop's int8 exactly; the NPUs differ in many raw values but not in score (cards 46d, 52a, 56b).
7. **Small urchins are the main source of misses.** 66 of the 238 test urchins are under 32 px (definition here:
   longest box side × the model-scale factor 0.603 < 32 px; card 64's "120 small" uses another definition). On the AE3's m2 run they are 39 of the 74 misses: recall 0.41 for small urchins vs
   0.80 for the rest; m3: 43 of 79, recall 0.35 vs 0.79 (computed 2026-12-03 from runs 20261203-144933-card49 and
   20261203-150201-card50 with `app.evaluate.metrics.match`, the method of the cut sheet's `miss.py`). On the three
   worst m2 frames (6, 7, 13), 13 of 25 misses are under 32 px and 5 are at the frame edge (`miss.py` output).
8. **False positives: fish and dark crevices (one frame, by eye).** Frame 11 has 3 urchins, all found, and for m2
   7 false positives on every board, so its AP50 is 0.68 (0.63 on the N6) (`pf.json`; m3 has 4 / 5 / 3 on the
   Pi / N6 / AE3 there, AP50 1.0). Rig test 6 read the cut sheet
   as boxes "on a fish and dark crevices" and said some may be real unlabeled urchins that need Nick's eye
   (rig test 6's chat, 2026-12-03). Not counted over the test set.
9. **The test set is small.** 13 frames give a 95 % interval of about ±0.06–0.07 on AP50 (m2 0.807
   [0.729–0.872]; m3 mask 0.825 [0.757–0.880]). A 0.03 change between two models is not a result.
10. **Unit 1's N6 re-enumerates under heavy Pi load.** It rebooted during every float32 4-thread card and card 47c
   (int8, 4 threads, images), and once in 53a1 (int8, 4 threads, timing only); never on card 51's int8 timing-only
   cards (51f, 51l) or its 1–2 thread cards (rig_test_5_card51_results.md, rig_test_5_card53_54_results.md). Cause unknown (power suspected).

---

## 5. Where we go next (ranked)

1. **More small-urchin labels** from the OWL → SAM frames, then retrain m2 and m3 on the larger version. Small
   urchins are half the misses (finding 7), and the flow that makes new labels is built (D125).
2. **A larger test set.** 13 frames is about ±0.06–0.07; aim for an interval near ±0.03 before comparing models
   (finding 9).
3. **Larger input or smaller tiles for small urchins** (e.g. 320 px tiles, or the same 256 px at a larger scale),
   then re-time on all three boards: more tiles per frame cost linear time (section 3).
4. **Hard negatives:** fish, crevices and kelp frames without urchins in training (finding 8), after Nick checks
   frame 11's false positives (some may be unlabeled urchins).
5. **Time the on-device path:** capture, resize, decode and post-processing on the N6 and AE3, with on-board decode
   so only boxes come back. Then the real fps on video replaces section 3's model-only figures.
6. **The AE3 wedge's trigger** inside the board (D126 recovers it; it does not prevent it), and unit 1's N6
   reboots under heavy Pi load.
7. **Power per inference** on unit 2 (bite 7c: the INA3221 kind is built; channel wiring waits on Nick).
8. **Pick per camera** (S11): with the boards agreeing, the pick is speed, power and cost, not accuracy.

---

## 6. Links

Decision log (docs/DESIGN.md §Decision log): D118 (int8 clamp-fold, ReLU6), D121 (partly checked frames for the
instance segmenter), D122 / D122a (pre-trained start from another project), D123 / D123a (project test frames on
the bench), D124 (segmenter from a YOLOX detector), D125 and D125a–D125s (OWL → SAM flow), D126 (AE3 USB reset),
D23c / D23d (SAM tile seams), D127 (Pi 5 as AE3 host), D128 (rig ssh over the LAN), D129 (unit 2 bootloader).

PRs: [202](https://github.com/nickraymond/urchin_detector_pipeline/pull/202) (fit to cameras),
[204](https://github.com/nickraymond/urchin_detector_pipeline/pull/204) /
[218](https://github.com/nickraymond/urchin_detector_pipeline/pull/218) (instance segmenter),
[209](https://github.com/nickraymond/urchin_detector_pipeline/pull/209) /
[210](https://github.com/nickraymond/urchin_detector_pipeline/pull/210) (D118),
[211](https://github.com/nickraymond/urchin_detector_pipeline/pull/211) /
[212](https://github.com/nickraymond/urchin_detector_pipeline/pull/212) /
[213](https://github.com/nickraymond/urchin_detector_pipeline/pull/213) (bench output and scoring),
[219](https://github.com/nickraymond/urchin_detector_pipeline/pull/219) (D122),
[222](https://github.com/nickraymond/urchin_detector_pipeline/pull/222) /
[224](https://github.com/nickraymond/urchin_detector_pipeline/pull/224) /
[225](https://github.com/nickraymond/urchin_detector_pipeline/pull/225) (D123, D123a),
[226](https://github.com/nickraymond/urchin_detector_pipeline/pull/226) (D124),
[227](https://github.com/nickraymond/urchin_detector_pipeline/pull/227) (D125 spec),
[260](https://github.com/nickraymond/urchin_detector_pipeline/pull/260) (D23c),
[269](https://github.com/nickraymond/urchin_detector_pipeline/pull/269) (D23d),
[270](https://github.com/nickraymond/urchin_detector_pipeline/pull/270) /
[273](https://github.com/nickraymond/urchin_detector_pipeline/pull/273) (D126),
[276](https://github.com/nickraymond/urchin_detector_pipeline/pull/276) (bench card page fix).

Pictures (outside git): the cut sheet of best and worst frames for m2 and m3 on all three boards,
`~/NereusData/urchin_detector_pipeline/bench_overlays/2026-12-03_cutsheet/` (README there); per-run overlays in
each image run's `overlays/` folder.
