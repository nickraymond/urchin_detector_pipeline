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
