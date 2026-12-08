# USER_BRIEF.md: who this tool is for

*Draft, 2026-12-08, from Nick's brief. Nick edits the live copy (Claude Doc "Who this is for: user brief");
this file is updated to match once he approves it. Every UI bite and every nightly review is judged against it.*

## Who the users are

Marine and ecosystem scientists: smart, busy, expert in their field, not in computer vision. They have hours of
archival and new underwater video and want answers from it, not a new technical hobby.

They want:
- Video and images turned into counts, trends and alerts without hand-labeling everything.
- Evidence they can put in reports, grant proposals and papers.
- Answers to hard questions, such as whether a kelp forest is collapsing and how fast urchins spread.

They don't want:
- The daily grind of computer vision: tuning, re-running, reading logs, choosing between ten model variants.
- Choices they can't judge.
- A black box they can't defend to a reviewer.

## What the product is

A "getting started with machine vision" tool for a specific set of camera hardware. It takes a scientist from
raw video to a model running on their camera, so they start getting alerts and tracking trends.

1. Bring in video and images.
2. Label them, with the tool doing most of the work.
3. Train a model and see how good it is.
4. Deploy it to the camera (Raspberry Pi Zero 2W, OpenMV N6, OpenMV AE3).
5. Get alerts and watch trends over time.

Our value is the packaging: a hard, many-step process becomes a few simple steps that lead to strong outcomes.

## Design principles

Less is more: less text and fewer decisions on every screen.
- **One step to the next.** Each screen has one job and one obvious next action.
- **Fewer decisions.** The tool picks defaults (model size, image size, epochs, thresholds, quantization). The
  user picks only what they can judge: which data, boxes or outlines, which camera.
- **Real terms, no knobs.** Industry-standard names (detector, instance segmentation, precision, recall, mAP50,
  int8) so experts recognize the work. No tuning settings exposed.
- **Don't hide the science.** Technical detail shows where it matters to a result, in plain words.
- **Short words on screen.** A label or one line beats a paragraph; explanations go behind a hover.

## Trust through rigor

We show the numbers, not "trust us, we're the experts". A scientist must be able to defend the result, and a
computer vision expert should look at our screens and nod.
- **Standard metrics, every time:** precision, recall and mAP50 per model, on a held-out test set, with its size.
- **Show improvement:** each new model is compared with the last: what went up or down, and by how much.
- **Laptop vs camera:** how much accuracy the quantized camera model keeps, side by side.
- **Examples, not just numbers:** a few correct and missed detections next to the metrics.
- **Honest limits:** small test sets, weak classes and drops after quantization are stated plainly.

## How a reviewer uses this brief

Judge each screen against these questions. A finding that doesn't connect to one is low value.
1. Could a scientist with no CV background finish this step without help?
2. Is there exactly one obvious next action?
3. Is any decision here one the tool should make instead?
4. Can any text be cut, shortened or moved behind a hover?
5. Are the terms industry standard and used correctly?
6. Does the screen show the metrics and improvement a CV expert would expect?
7. Does the step move the user closer to alerts and trends on their camera?

| High value | Generic (skip) |
| --- | --- |
| "Train asks for image size; the tool should pick 640 for the N6." | "Consider improving the UX." |
| "Results show mAP50 but no test set size, so an expert can't judge it." | "Add more metrics." |
| "Step 3 has two fuchsia buttons; the next step is unclear." | "Buttons could be clearer." |
| "Labeling 200 frames takes 14 min; batch accept would cut it to 3." | "Performance could be better." |

Each finding names the screen, what the user sees, why it matters to the scientist, and one suggested fix.
