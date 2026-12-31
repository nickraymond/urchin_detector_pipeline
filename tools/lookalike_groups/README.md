# Look-alike groups (prototype, 2026-12-31)

Nick's phone review of look-alike groups and the class map, as run on his Mac. Reference for building the groups into
Clean up; not part of the app and not tested in CI. Code only: pictures, vectors and labels stay on the Mac.

1. `1_closeups.py`: a 224 px close-up of every mask (box x 1.5, black past the still's edge).
2. `2_vectors.py`: one DINOv2-base vector per close-up (mean of the patch tokens, 768 numbers; 18,015 in 6.4 min on the Mac GPU).
3. `3_likely_anemones.py`: logistic regression on the centered, length-1 vectors. Positives: the approved anemones less
   one bad one, plus the 60 masks nearest to them (looked at by eye). Negatives: the other approved masks and 3,000
   random suggested ones, less those the first fit called anemones. Output `p.npy`.
4. `prep.py`: groups of at most 20 by repeated 2-means splits, likeliest first. Part 1 = suggested masks with p > 0.2,
   part 2 = waiting masks with p > 0.5. Outline-only close-ups (`look.py`): a tint hides the color that tells an anemone
   from an urchin.
5. `serve.py` + `page.html`: the page. Answers go to a file; Save writes them through the app's own review functions
   (`phone.answer`, `state.set_class`, `state.delete`), after a backup. Go back changes answers already saved.
   `fish/`: the same page for the fish of two dives (its `serve.py` is this one with class 6 added).
6. `class_map/`: PCA to 50, t-SNE, labels read live from the project; `sep.py` measures the separation in the full vectors.
7. `export_rows.py`: `vectors.npy` and `rows.json` in the same order, written on the Mac only.

Paths: `URCHIN_PROJECT` = the project folder; the scripts expect the Mac's folder layout next to them.

Learned: masks answered "Can't tell" or "Several merged" are deleted, so Create dataset does not list them in
`ignore_boxes` although an animal is there; training then learns that place as background.
