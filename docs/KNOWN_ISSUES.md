# Known issues and their fixes

**Read this before debugging anything, and before touching the rig.** Each entry has the symptom as you will see it,
the cause (or "unknown"), what fixes or works around it, and where the evidence is. When you find a new problem, or
learn more about one here, add or update its entry **in the same PR** as the fix. Decision ids point at
docs/DESIGN.md §Decision log. Firmware per board: docs/BOARD_FIRMWARE.md. No unit names, hosts or serials here
(SPEC hard constraint 9).

## Cameras over USB (N6, AE3)

| Symptom | Cause | Fix / workaround | Evidence |
|---|---|---|---|
| `mpremote` prints `b''` and "could not enter raw repl"; the board's port is still there; the board looks like it rebooted | **USB CDC wedge**: the board's USB data path stops after a session ends. The MCU keeps running (ticks_ms continues). The trigger inside the board is unknown | Reset **that board's USB device** (no power loss), then retry once: automatic in the agent (**D126**). A power cycle is the last resort (a reviewed card) | MILESTONE_1 §4.1; cards 58–64; D126 |
| An `mpremote exec` prints its answer (`NB:{…}`) and then never ends. The next session gets no raw REPL. On the Pi 5 station (2026-12-08) this hit about every second session on both boards, and the first session after a USB reset always ended | The same family as the wedge, seen at session end. Cause unknown. A Pi 5 reboot did not cure it. It happens in plain mpremote 1.29.0, outside our code | The agent keeps the answer, resets the board's USB and goes on. A stall with no answer gets one reset and one retry (**D140**). Fewer sessions help: one exec per card (**D83e/D83f**) | stall rates in the data folder's rig_backup/2026-12-07_pi5_v501; D83e (cards 10, 13b, 17b) |
| An N6 on the Pi Zero unit re-enumerates (drops off USB) during heavy cards | Pi Zero load or power is suspected; not proven | Use 1–2 threads on that unit; heavy cards go on the Pi 5 | MILESTONE_1 §4.10 |
| About 3 % of output lines from a camera are corrupted, and frames take 5× longer | The Pi Zero's USB CDC under load | The Pi 5 hosts the cameras (**D127**) | MILESTONE_1 §4.2; card 58 |
| A model loads, then the board resets | Custom firmware (the Pi Zero's N6 in October: v5.0.1 plus a tag25h9 setting) | Stock firmware only | docs/BOARD_FIRMWARE.md |
| The AE3 refuses a model with "not a name of ours (nb_*.tflite)", and nothing is written | The model's /flash name came from its whole path and went over the agent's 120 characters | Long names keep their tail plus an 8-character hash (`ae3_board.flash_name`, PR 286) | rig run 2026-12-08, card 10 |

## Rig access and the station

| Symptom | Cause | Fix / workaround | Evidence |
|---|---|---|---|
| ssh to a bench unit hangs or asks for a browser sign-in | Tailscale's extra sign-in check | Use plain LAN ssh with the units' `.local` names (**D128**) | D128 |
| The app refuses a unit as a "field unit" | It is listed under `[bench] field_units` in config.local.toml | Only Nick says what is a field unit. The Pi 5 station is not one (Nick, 2026-12-08) | rig run 2026-12-08 |
| A station run went to the wrong Pi | The station picked units in alphabetical order | Config order, and refused units are skipped (**D139**, PR 286). Check the unit on the page before Install | rig run 2026-12-08 |
| Firmware "differences" that make no sense | Reading one unit's board as another's | Check docs/BOARD_FIRMWARE.md and the unit name first | rig run 2026-12-08 |
| A Pi 5 reboot changes its bootloader unexpectedly | A pending EEPROM update applies at the next reboot | Unit 2's update was done on purpose and kept (**D129**) | D129, card 63 |
| The app says the project "cannot be read" | The data folder is on Nick's external SSD, and it is not mounted | Ask Nick to plug the SSD in | rig run 2026-12-08 |
| An N6 build fails at compile | Docker is not running (the N6 compiler runs in the `firmware-builder` container) | Start Docker. The Deploy page names the missing tool (**D136**) | D52, D136 |
| An agent cannot reboot a Pi or edit `field_units` | Claude's auto mode blocks these | Ask Nick for an explicit OK in the thread, or ask him to do it | rig run 2026-12-08 |

## Models and the app

| Symptom | Cause | Fix / workaround | Evidence |
|---|---|---|---|
| int8 on a camera loses nearly all its AP50 | SiLU activations reach 30–50× their usual size on a few tiles, so int8 ranges are wasted | Use ReLU6 detectors for full-int8 boards (**D118**) | D118; MILESTONE_1 §4.3 |
| A scratch app shows new templates but old Python behaviour | The server does not reload Python | Restart it after any `.py` change | DEV_LOG |
| A scratch server runs the installed `app`, not your worktree's | It was started from a tools folder | Start it from the worktree | DEV_LOG |
