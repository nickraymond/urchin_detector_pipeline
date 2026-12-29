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
