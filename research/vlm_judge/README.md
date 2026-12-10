# VLM judge PoC

Question (Nick, 2026-12-10): can a local vision-language model accept the SAM masks it is sure
of and send only the uncertain ones to human review?

- `judge.py` asks the model about one object mask at a time (plain crop + crop with the mask
  outlined, class name) and writes one JSON line per mask. Read-only on the project; resumable.
- `summarise.py` compares the answers with the reviewer's own decisions (kept / deleted /
  moved to another class on accepted frames) and finds, for a target rate of wrong masks among
  the auto-accepted ones (1 %, 2 %, 5 %), the rule that auto-accepts the most. SAM's score alone
  is the baseline.

Model: chosen by Nick from a shortlist (2026-12-10: trusted maker, licence fit for commercial use,
images now and video later, self-hostable). First pick: Gemma 4 26B-A4B (Google, Apache-2.0),
second opinion Mistral Small 3.2 24B (Mistral AI, Apache-2.0). Qwen models are out (Nick).
Any local OpenAI-compatible server works (mlx-vlm, llama.cpp `llama-server`, LM Studio). The script refuses any endpoint other than 127.0.0.1 / localhost: images never leave
the laptop. On the 32 GB M1 Max it only runs while no SAM or training job is running.

Ground truth: phase 1 uses the masks already reviewed in `reefcheck_r1` (urchins, 136 frames)
and `test_04` (urchin, fish, sea star, anemone; 19 frames), about 4,000 masks. Phase 2 uses a
new project from Reef Check videos not yet labeled, with every object class, reviewed by Nick.

Limits: the judge only rejects; it cannot find objects SAM missed. Areas (kelp, rock) are left
out of this PoC.
