# First RF-DETR-Seg Large training (2026-12-31), for the app version

Code and settings of the run started 2026-12-31 11:16 PM PT outside the app. No pictures, still lists or weights here: they are on the Mac in
`~/NereusData/urchin_detector_pipeline/rfdetr_first/` (`dataset/manifest.json`, `dataset/SUMMARY.md`, `set/`, `run/`). The copies here differ from the
ones that ran only in the home folder's path; `manifest.json` has the checksums of the scripts that built the set.

Order: `gather.py` and `build.py set` and `freeze.py` (app environment), then `train.py check` and `start.py` (RF-DETR environment: torch 2.13.0,
rfdetr 1.9.4, transformers 5.15.1, see `run_info.json`).

## What a run folder holds
- `settings.json`: model, input, classes, starting weights, every training setting, the stopping rule. `run_info.json`: versions, sha256 of the weights.
- `rounds.jsonl`: one line a round: round, seconds, train loss, every Validate loss and score (`val/ema_segm_mAP_50_95` picks the best).
- `run/last.ckpt`: everything needed to carry on, written after every round. `run/checkpoint_best_ema.pth`: best averaged (EMA) weights.
  `run/checkpoint_best_regular.pth`: best plain weights. `run/checkpoint_best_total.pth`: the better of the two, written at the end.
- Classes by the set's category ids 1 to 4: urchin, anemone, fish, sea star (app class ids in `manifest.json`).
- No dataset version of the app: its Create dataset deals the dives itself, and this set needed a split chosen by whole dives.

## Settings
Tile = still height / 1.8, a fifth of overlap, saved at 640 px, network input 504. One in four empty tiles kept. To check, Can't tell, Several merged and
animals mostly outside a tile are painted gray (114). Batch 2, 8 batches a step (16 tiles), cosine learning rate, lr 1e-4 and 1.5e-4 for the encoder
(package defaults), EMA, at most 40 rounds, stops after 10 rounds without 0.001 better. Augmentation is the package's default. Seed 1.

## Lessons
- **Memory decides the speed.** M1 Max, 32 GB. Batch 4 grew the GPU cache to 30 GB, because the pictures change size (multi-scale): the Mac swapped and a
  step of 4 tiles took 3.5 s. Seconds a tile in `bench.py`: batch 4, cache emptied every step 0.56; batch 2, emptied every step 0.70; batch 2, never
  emptied 0.52 over 90 steps. The run uses batch 2 and empties it every 50 steps (7 to 9 GB).
- **Two environments.** The app pins rfdetr 1.12.1 for Nano. This ran on 1.9.4 with torch 2.13; torch 2.15 did not work on this GPU earlier.
- **Carry on** with `resume=run/last.ckpt` and the same output folder keeps optimizer, EMA and best score (tested). The round under way is lost.
- **Pausing:** do not wait for the child inside a SIGTERM handler while the main code waits for it: it locks up.
- The library's `train/loss` is not readable during a round; take the step's own output.
- Give `pretrain_weights` a full path. The package downloads again on its own if it thinks a file is broken, so check the checksum first.
- Stopping helpers by name is dangerous: macOS `pkill` takes options after the pattern as more patterns. Stop by process id.

## Result (2027-01-01)
Stage 1 stopped after 16 rounds (best: round 6), stage 2 ran 8 rounds from that checkpoint at a fifth of the learning rate (`stage2/`, started by
`when_stage1_stops.py`). Chosen on Validate only: stage 2, round 7, plain weights. Test was scored once. `result.json` has all figures.

| mAP | Outlines at 50 % | Outlines 50-95 | Boxes 50-95: urchin | anemone | fish | sea star |
|---|---|---|---|---|---|---|
| Validate | 0.836 | 0.675 | 0.743 | 0.703 | 0.795 | 0.648 |
| Test | 0.838 | 0.648 | 0.698 | 0.655 | 0.716 | 0.674 |

Found on Test at half overlap, per tile: urchin 93 %, fish 79 %, sea star 79 %, anemone 64 %. Test is one dive, and unsettled animals are painted gray.

- `score.py run`: repeats Validate for the chosen checkpoint, stops if it differs, scores Test, then writes `result.json` last.
- `pick.py` (app environment), then `differ.py valid`: where the model and the labels agree and differ, per still, for the app's map. Matching at 0.3 overlap.

More lessons:
- Stage 2 gained 0.007 on Validate over stage 1, which could be chance. One round took 28 minutes.
- Validate has 27 anemones and 24 sea stars, so their scores move by several points from round to round.
- On whole stills, parts of a large animal from neighboring tiles must be joined, else they count as false finds.
- A wait loop with `pgrep -f name` finds its own shell and never ends. Wait for the output file or a process id.
