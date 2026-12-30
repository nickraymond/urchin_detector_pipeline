# camera_settings.json: how a camera should use a model

The Optimize page (D221, D222) writes one file per ticked model:
`<project>/models/<model id>/camera_settings.json`, next to the model's `recipe.json`. It is written when Deploy opens on the ticked runs
and again when a tick changes. For the BM camera, Deploy packs the chosen run's file with the model (D238). The camera's program reads it from the package since
2026-12-30; its values count from the next clip on, and a new file replaces values that were set by command before. **Install does not copy it to a station's board.** Written by `app/optimize/handoff.py`; `tests/test_optimize_handoff.py` checks it against this page.

## Example

```json
{
  "format": 1,
  "model": "m12-yolox-nano-relu6-conv-256-c1", "code": "d-012", "type": "detector", "size": "Nano",
  "input": [256, 256], "classes": ["purple urchin"], "class_ids": [1],
  "camera": "n6", "compensation": true, "tracking": true,
  "tracker": {"start": 0.33, "continue": 0.05, "estimate": true},
  "dataset": "s-003", "optimize_run": 4, "written": "2026-12-30T01:20:00",
  "merge": {"edge_px": 3, "same_iou": 0.45, "inside_smaller": 0.7},
  "default_use": "live",
  "setups": [
    {"use": "live", "best": true,
     "recording": {"width": 1280, "height": 720},
     "look": {"width": 768, "height": 432, "overlap": 64,
              "windows": [[0, 0], [171, 0], [341, 0], [512, 0], [0, 176], [171, 176], [341, 176], [512, 176]]},
     "second_look": null,
     "score_limit": 0.33, "detections_per_s": 3,
     "speed": {"looks_per_s": 3.01, "estimate": false},
     "validate": {"purple urchin": {"found": 0.52, "wrong": 0.05}}}
  ]
}
```

## Fields

| Field | Meaning |
|---|---|
| `format` | 1. It goes up when a field changes its meaning or goes away; a reader should refuse a number it does not know. New fields may appear without that. |
| `type` | `detector` (boxes) or `instance` (boxes and masks). |
| `input` | The model's window, width and height in pixels. |
| `classes` | The names, in the order of the model's class outputs. |
| `class_ids` | The same classes' permanent numbers, in the same order. A class keeps its number in every dataset and model of a project. |
| `tracking` | `true`: count animals over the looks, so one seen five times counts once. |
| `tracker` | A track starts at a detection with the score `start` or more and goes on with `continue` or more. `estimate: false`: the pair was tested for this model. `true`: `start` is the model's `score_limit` and `continue` 0.15 of it, not tested. |
| `compensation` | `true`: the camera moves, so the tracker should correct for the camera's own motion. `false`: it is mounted. |
| `merge` | How the boxes of all windows of one look are put together, see below. |
| `default_use` | The mode that was picked, `live` or `after`. **A camera runs one model in one mode, never both; the mode is chosen before recording starts.** |
| `setups` | One or more. The first one belongs to `default_use`. A file made for one camera also holds the same model's best setup for the other mode, for when a person switches the mode. In the file next to `recipe.json` there may be more, one per ticked run. |
| `use` | `live`: while recording. `after`: on the finished recording. |
| `best` | Optimize's own suggestion for this type and use. `false`: a person ticked it. |
| `recording` | The video's size. |
| `look` | Shrink the whole picture to `width` x `height`, then run the model on a window at each `[x, y]` (top left corner, in the shrunk picture). `overlap` is the least the windows share; it is already worked into `windows`. |
| `second_look` | The same once more at a coarser size, for large animals; `null` for none. |
| `score_limit` | Keep detections with this score or more. Set per model, not per setup. It is the limit for a single still. |
| `detections_per_s` | How many looks a second to ask for, a whole number from 1 to 10. **Our files say 5 or fewer**, because everything we measured and counted is at up to 5. Live: `looks_per_s` rounded; the camera makes about 3 to 5 whatever it is asked for. After: looks for each second of video. Asked for 10 with an older Nano (m4), the camera made 8.6 to 9 in 5 s clips, 7.7 in a 12 s clip and 7 at 1080p (N6 project, 2026-12-30). A camera with software older than live63 refuses a file with more than 5. |
| `speed` | Live: looks a second while recording. After: `looks_per_video_s` looks for each second of video, and the wait in seconds for 5 s of video. `estimate: false` only where it was measured on an N6. |
| `validate` | Per class, the share of the animals found and the share of the detections that were wrong, on the Validate stills. `null`: the stills had none. |

## Putting a look's boxes together

As the scores in this file were made (`app/optimize/look.py`, `app/evaluate/golden.py`), per class:

1. In each window, drop a box that comes nearer than `edge_px` (strictly less, in pixels of the shrunk picture) to a window edge that is not also the picture's edge: the
   neighbouring window sees that animal whole.
2. Move the boxes to the full picture, those of the second look too.
3. From the highest score down, keep a box and drop every other box whose overlap with it is `same_iou` or more (shared
   area over joined area), or `inside_smaller` or more (shared area over the smaller box).
