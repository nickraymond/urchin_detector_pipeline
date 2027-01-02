# Urchin tracking prototype (2026-12-28)

One ID per urchin over a video, from the int8 nano detector run on every sixth frame (5 looks a second at 30 fps).
Not part of the app. Outputs: `<data_dir>/tracking_2026-12-28/`.

- `detect.py` runs the detector on a 720p window: 8 tiles at 0.60 scale (the scale the model learned at) and 3 at 0.36
  for large urchins. 11 tiles x 10.7 ms (N6 bench, 2026-12-09) is about 118 ms a look; estimated, not run on the N6.
- `track.py` has two trackers that share everything but motion: `plain` (each box keeps its own speed) and `camera`
  (all boxes move with the picture's shift, turn and zoom, measured on a 320x180 gray copy of every frame).
- `render.py` draws box, ID, trail and count. `eye_count.py` scores against urchins Claude marked by eye.

Settings are first guesses checked on South Wreck 21-7-30 f9 (40, 85, 130 s). They were not changed after the
golden-set clips were run.

| clip | urchins by eye | tracker | IDs | urchins with an ID | IDs on something else | second IDs | switches |
|---|---|---|---|---|---|---|---|
| IMG_8811 0-6 s | 25 | plain / camera | 26 / 26 | 18 / 18 | 6 / 6 | 2 / 2 | 0 / 0 |
| IMG_8811 6-13 s | 24 | plain / camera | 34 / 30 | 24 / 24 | 6 / 6 | 4 / 0 | 0 / 0 |
| IMG_8811 13.5-18.7 s | 26 | plain / camera | 23 / 27 | 17 / 20 | 5 / 6 | 1 / 1 | 0 / 0 |

Limits: marks are by eye on 4 frames a clip, carried between them by the same motion estimate, and not reviewed by Nick;
three edge urchins were added after a tracker's box pointed them out. A box is used on the frame it was found in; on the
camera it would arrive about 0.1 to 0.2 s later. Tracker time on the M1 Max: about 2.7 ms a frame for motion, 0.9 ms a look for matching.

Run (Python = `<tools_dir>/convert-venv/bin/python`):

    python detect.py clip.mov boxes.json --model model_int8.tflite --t0 6 --seconds 7 --window 640 360
    python render.py boxes.json out.mp4 --mode camera --dump tracks.json

`track.py` also keeps `ease` per track for drawing (added after dd4d105); IDs and boxes are identical to dd4d105 on the
whole of IMG_8811.

## Use another detector

`render.py` and `eye_count.py` read only the boxes file, so any detector works if it writes the same JSON:

    {"video": "clip.mov", "t0": 0, "seconds": 6, "window": [0, 200], "stride": 1, "pre": null,
     "boxes": {"0": [[x0, y0, x1, y1, score], ...], "6": [...]}}

- Keys are frame numbers counted from `t0` at 30 fps; only frames the detector looked at have a key (an empty list means
  it looked and found nothing). Boxes are pixels of the 1280x720 window; scores are 0 to 1.
- `window` is the crop's top left corner; `stride` 2 halves a 60 fps source; `pre` resizes the source to that width first
  (1280 = the whole frame of a 1080p clip). `detect.frames()` gives exactly these frames.
- Another int8 YOLOX with one class and 256 px tiles runs through `detect.py --model`. Add its scale to `LOOKS` if it was
  not trained at 0.60.
- START 0.40 and KEEP 0.15 are cut-offs on the nano's scores. Another model's scores mean something else, so set them on
  footage outside the golden set before comparing.

## How the eye count works

1. Four frames of a clip were opened as stills and each urchin given a name, center and radius by hand (`MARKS`). The
   same urchin keeps its name in every frame.
2. Between those frames a mark is carried by the camera motion from both sides. The camera tracker uses the same motion
   estimate, so this favors it slightly.
3. An ID belongs to the urchin its box overlaps (IoU 0.25 or more) most often. It is "on something else" if over 60 % of
   its frames match no mark, "switched" if it sits on two urchins for 12 frames each, and a "second ID" if the urchin
   already had one.

Marks fit only the three IMG_8811 windows above. Run: `python eye_count.py DIR`, with boxes in `DIR/det/<clip>.json` and
tracks in `DIR/out/<clip>_<plain|camera>.json`, clips named steady, pan and most.

## Demo video

`6-demo.mp4` is IMG_8811, whole clip, whole frame, camera tracker, every tracked box drawn:

    python detect.py IMG_8811.mov demo.json --model model_int8.tflite --seconds 18.6 --pre 1280
    python render.py demo.json 6-demo.mp4 --clean

## Masks (a segmenter)

`detect.py --model` also takes a yoloxproto segmenter and adds `masks` to the boxes file: per box, its outlines in window
pixels. `render.py --clean` then fills each ID's mask instead of drawing a box. `track.py` is not changed for this and
never sees a mask: a mask comes with the detection its track used, and is moved by the tracker's own camera motion in
between. Mask shapes fade from one detection to the next when drawn.

Cut-offs for m3 (`--start 0.32 --keep 0.10`) come from `cutoffs.py`: on 28 dive validation frames, the lowest scores at
which m3 is as precise as the nano is at 0.40 and 0.15 (0.90 and 0.53). KEEP stops at 0.10, the lowest score saved.

## Baseline on IMG_8811 (whole clip, whole frame, camera tracker)

Files: `<data_dir>/tracking_baseline_2026-12-28/`, one folder a run, `settings.json` beside them.

| | m2 nano, 5 looks/s | m3 segmenter, 5 looks/s | m3 segmenter, 3 looks/s |
|---|---|---|---|
| IDs given | 64 | 54 | 46 |
| average time an ID is on screen | 7.2 s | 7.5 s | 8.0 s |
| IDs on the sea star / rock / window or wall | 2 / 6 / 7 | 2 / 6 / 2 | 1 / 6 / 0 |
| model time a look on the N6, 11 tiles (computed) | 117 ms | 234 to 279 ms | same |
| look on the Mac, one thread | 42 ms | 65 ms | same |

IDs on other things were judged by Claude from one picture per ID, not by Nick. No accuracy: true counts are not settled.
The tracker counts in looks, so at 3 a second it waits 5 s for a lost urchin instead of 3 s; part of the lower ID count
is that. N6 tile times: m2 10.67 ms; m3 25.39 ms (card 56b) and 21.3 ms (2026-12-09). 3 looks a second is an estimate:
m3's 234 to 279 ms plus the 83 ms a look that the nano leaves for everything else at 5 a second. Not run on the N6.

    python detect.py IMG_8811.mov boxes.json --model model_int8.tflite --seconds 18.6 --pre 1280 --every 6
    python render.py boxes.json demo.mp4 --clean --start 0.32 --keep 0.10 --dump tracks.json

## Tiny against RF-DETR Large (2027-01-01)

`two_models.py` runs both segmenters on one clip and on the same labeled stills, with the app's own tiling and predictors;
`two_draw.py` tracks and draws them (`track.py` unchanged, one tracker per class). Clip: FullersResto-2022-10-15 leadline2,
143 to 168 s, a Validate video of s-007 that neither model trained on. Files: `<data_dir>/tracking_tiny_vs_rfdetr_2027-01-01/`.

| | Tiny (Urchin-Detector m18) | RF-DETR Seg Large (RF-DETR-Reef-Check m1) |
|---|---|---|
| outline AP50, urchins, 119 Validate stills | 0.634 | 0.874 |
| found / wrong of 185 at the video's cut-off | 136 / 238 (0.53) | 116 / 13 (0.59) |
| found / wrong of 185 at the app's 0.30 | 157 / 491 | 161 / 59 |
| a 4K frame on the M1 Max GPU, tiles overlapping by half | 208 ms (153 tiles) | 918 ms (18 tiles) |
| the same, overlapping by a fifth; outline AP50 | 110 ms (66 tiles); 0.608 | 425 ms (8 tiles); 0.865 |
| urchin IDs in the clip; average time on screen | 188; 1.74 s | 85; 1.80 s |

Times leave out reading the video. The tracker adds 2 ms a frame for motion and 1 to 3 ms a look for matching. 163 of the 185
urchins are in the clip's own video, some inside the clip, and both models chose their best round on stills of that dive.
Cut-offs come from saved results on the Test dive (rule in `CUTS`). ID counts are not true counts.

    PYTHONPATH=<app checkout at bd47520> <python> two_models.py look tiny clip.json look_tiny.json     # also speed, score
    python two_draw.py pair look_tiny.json look_rfdetr.json compare.mp4 --labels Tiny "RF-DETR Large" --dump tracks.json

Tiny runs in the app's own environment, RF-DETR in `<tools_dir>/rfdetr-train-venv`, drawing in `convert-venv`.

### Both models at the same cut-off, 0.30 (Nick, 2027-01-01)

Urchins on the 119 Validate stills (185 labeled): both found 145, only RF-DETR 16, only Tiny 12, both missed 12. Wrong finds:
only Tiny 452, only RF-DETR 20, both on the same spot 39. Some labels look missing in the FullersResto video (in still 147147,
21 of 28 wrong finds look like real urchins, judged by eye), so both wrong counts are too high by an unknown amount.

On the clip, `--cut 0.3` gives 187 urchin IDs for Tiny and 104 for RF-DETR (mean 1.71 s and 1.93 s on screen). RF-DETR also
draws 2 "fish" that look like dark background shapes, not fish.

    python two_draw.py pair look_tiny.json look_rfdetr.json compare.mp4 --labels "Tiny, cut-off 0.30" "RF-DETR Large, cut-off 0.30" --cut 0.3
    python two_draw.py one look_tiny.json urchins_tiny.mp4 --plain --cut 0.3 --crf 14        # website: urchin masks, no IDs or text

## Nano against RF-DETR Large, trained on the same data (2027-01-01)

Both trained on s-007 with the same four classes (Nano is RF-DETR-Reef-Check m3). Same clip, tracker and cut-off (0.30) as above.
Files: `<data_dir>/tracking_nano_vs_rfdetr_2027-01-01/`; Nano's finds, scores and speed: `<data_dir>/yolox_sizes_2027-01-01/`.

| | Nano | RF-DETR Seg Large |
|---|---|---|
| outline AP50, urchins: 119 Validate stills / 476 Test stills | 0.667 / 0.828 | 0.874 / 0.946 |
| a 4K frame on the M1 Max GPU, tiles overlapping by half | 131 ms (120 tiles) | 918 ms (18 tiles) |
| IDs in the clip: urchin, sea star, anemone, fish | 247, 6, 13, 67 | 104, 3, 1, 2 |
| average time an urchin ID is on screen | 1.48 s | 1.93 s |
| fish finds over the clip's 125 looks | 946 | 23 |

Nano's fish are background: in a random sample of 60 of the 946, judged by eye, almost all are rocks, shadows, gaps in the sand or
loose algae, and none is clearly a fish. None of RF-DETR's 23 is clearly a fish either. ID counts are not true counts.

    python two_draw.py pair look_nano.json look_rfdetr.json compare.mp4 --labels "Nano, cut-off 0.30" "RF-DETR Large, cut-off 0.30" --cut 0.3 --by-class
    ... --only urchin        # the version without the other classes
