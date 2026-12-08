# Nightly review run

Every night at 10 PM a local Claude scheduled task on Nick's Mac starts the app on its own port and sandbox
data folder, drives the whole pipeline in a headless browser, and writes a morning report of bugs, UX
friction and optimizations, judged against `docs/USER_BRIEF.md`. It changes no code. Nick picks the fixes.

| File | What it is |
| --- | --- |
| `NIGHTLY_TASK.md` | The run's instructions (the task's prompt points here) |
| `REPORT_TEMPLATE.md` | The morning report's shape |
| `settings.nightly.json` | The allow list the run needs, installed (8 Dec) as the repo's local `.claude/settings.local.json` (gitignored) |

## Where things live

- Sandbox: `/Volumes/Nick_R_SSD/NereusData/urchin_nightly/` (its own `data/`, `runs/<date>/`, `reports/`).
  Nick's projects and data folder are never opened.
- Report: `urchin_nightly/reports/latest.md`, one file per night beside it. The run's session (Claude app,
  Code tab, Scheduled) ends with the top three findings.
- App: port 8765 with `config.nightly.toml` (no `[bench]`), so it can't reach any board and doesn't clash with
  Nick's own app on 8000.

## Needs on the Mac

- Awake at 10 PM with the Claude app open (Settings: Keep computer awake; the lid closed still sleeps it).
- The data SSD mounted. Without it the run writes `~/NereusData/urchin_nightly_missed/<date>.md` and stops.
- A run missed while asleep is caught up once on wake; after 5 AM a catch-up run only checks the app starts.

## Set up the task (once, about 2 minutes)

Claude app → Code → Scheduled → New task (Local / Only on this computer):
- Name: `urchin-nightly-review`
- Instructions: `Follow docs/nightly/NIGHTLY_TASK.md as it is on origin/main (git fetch origin main, then read it with git show origin/main:docs/nightly/NIGHTLY_TASK.md).`
- Folder: `~/Documents/GitHub/urchin_detector_pipeline` · Permission mode: **Don't ask** (anything not on the
  allow list is skipped and listed under "Blocked", so a run never stalls on a prompt)
- Schedule: Daily, 10:00 PM. Then Edit → tick **Worktree**, so each run gets its own copy and never touches
  the main checkout.
- Click **Run now** once to check it end to end.
