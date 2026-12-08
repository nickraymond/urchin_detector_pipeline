# OpenMV board firmware: what each board runs, what our models need, and what was done

Read this before any work that touches a camera board, or before a bench card or a deploy station run. It records
what each board's firmware is and why, so a session never has to guess. **Update the "Now" table and the log in the
same change as any firmware change.** Unit names, hosts and serials stay in `config.local.toml`, never here (SPEC
hard constraint 9).

## The rule (Nick, 2026-12-07)

- Every OpenMV board on the bench and on the deploy station runs **OpenMV's latest stock release**: today
  **v5.0.1** ([release notes](https://openmv.io/blogs/news/openmv-ide-v5-1-0-and-firmware-v5-0-1-released)). It is not
  a custom build, and no extra settings are baked in.
- Our models never need custom firmware. They go into the board's model area: the N6's ROMFS0 (D82, D82a, D82h), or the
  AE3's /flash or ROMFS0 (D82). The firmware itself is never written by a bench card.
- A firmware change is done by the rig test session only, with a backup of the board before it. After it, a fresh
  read-only backup becomes the base that every card ends on (`[bench.units.<unit>.n6_base]`, D82i). The change is
  logged in the rig log and in the log below.
- When OpenMV ships a newer release, the first step is not to flash it. First recompile one known-good model (m2) with
  the toolchain below, run it on one board, and record the result here. Only then move the boards.

## How the app uses this (the firmware label)

- `app/bench/firmware_compat.toml` (in git) lists, per board, the firmware our model types are measured to run on:
  `openmv` (the board's `omv.version_string()`) or `micropython` (in its `sys.version`), `models` (model types; none =
  all), `status` and `evidence`.
- The station's Found and install pages say **"Loading onto untested firmware"** when no entry marks the board's
  firmware as working for the model's type. It never blocks the install (Nick, 2026-12-07).
- After an install whose checks all pass on untested firmware, **"Mark firmware as working for <type>"** adds this
  laptop's mark to `<data_dir>/bench/firmware_marks.toml`, with the run id as evidence. Move a mark into the git file,
  with a line in the log below, once it should hold for everyone.

## What our model files are built with

| Board | Compiler | Where it runs | Decision |
|---|---|---|---|
| OpenMV N6 | ST Edge AI Core 4.0.0 (`v4.0.0-20500`), through OpenMV's `tools/modelc.py` in the `firmware-builder` container, with `openmv-sdk-1.6.0` and the OpenMV tree at `7d4dbf7` | laptop (Docker) | D52 |
| OpenMV N6 (second, placement only) | ST Edge AI Core 4.1.0 | laptop | D71 |
| OpenMV AE3 | Arm Vela 5.0.0 with OpenMV's `tools/vela.ini` (ROMFS0 compiles: the OSPI profile) | laptop | D52, bite 5b-i |
| Raspberry Pi Zero 2W | LiteRT, the plain int8 file (no compile) | laptop check, then the Pi | D85 |

The N6's NPU runtime is in the firmware. A model compiled with one ST Edge AI version is only known to work on a
firmware where it was run (see "Known to work").

## Known to work (measured)

| Board | Firmware | Models run | Evidence |
|---|---|---|---|
| OpenMV N6 on the Pi 5 station | factory v5.0.0 (MicroPython v1.28.0-49, built 2026-07-02) | m2 (YOLOX-Nano ReLU6, 10.67 ms per tile), m3 (yoloxproto-nano, 25.39 ms per tile) | cards 47 and 48, 2026-12-01; docs/MILESTONE_1.md |
| OpenMV AE3 on the Pi 5 station | v5.0.1 (MicroPython v1.28.0-64, built 2026-09-05) | m2 (11.42 ms per tile), m3 (48.37) | D127; cards 58, 59, 62–64 (docs/MILESTONE_1.md) |
| OpenMV N6 on the Pi 5 station | stock v5.0.1 | m2 (10.6 ms per tile), m3 (23.6) | station installs 2026-12-08, cards 15 and 16; every check passed, 10 of 10 frames the same as the laptop |
| OpenMV AE3 on the Pi 5 station | stock v5.0.1 | m2 (11.9 ms per tile), m3 (48.4) | station installs 2026-12-08, cards 13 and 14; every check passed, 10 of 10 frames the same |

## Now

| Board | Host | Firmware | Base backup the cards end on |
|---|---|---|---|
| OpenMV N6 | Pi 5 station | stock v5.0.1 since 2026-12-08: FIRMWARE and ROMFS0 read back byte-equal to the release | its v5.0.1 ROMFS0 read-back (partition sha256 7710c6ff…; the file's sha256 is in config.local.toml) |
| OpenMV AE3 | Pi 5 station | stock v5.0.1 firmware (HP and HE byte-equal to the release); its TOC, ROMFS0 and ROMFS1 are **not** the release's (other vendor model builds) | none: AE3 installs use /flash and remove their file at the end |
| OpenMV N6 | Pi Zero unit | stock v5.0.1 | OpenMV v5.0.1 `romfs0.img`, sha256 16a4e3bc… (D82g) |

## How to check what a board really runs

The version string is a label, not a fingerprint: a custom build made from the v5.0.1 tag prints the same
`OpenMV v5.0.1; MicroPython v1.28.0-64`. To know, read the partitions over DFU and compare them with the release zip
(`firmware_v5.0.1.zip` from OpenMV's GitHub release; its sha256 1338b960… is GitHub's asset digest):

- N6: `machine.bootloader()` over mpremote, then `dfu-util -d 37c5:9206 -S <serial> -a 1 -U fw.bin` (FIRMWARE) and
  `-a 3` (ROMFS0). Compare the first `len(OPENMV_N6/firmware.bin)` bytes and the first `len(OPENMV_N6/romfs0.img)`
  bytes. Leave the bootloader with `-a 2 -U x.bin -R`. Every read is 4 bytes longer than its partition.
- AE3: `machine.bootloader()`, then `dfu-util -d 37c5:96e3 -a HP -U hp.bin` (also `HE`, `TOC`, `ROMFS0`, `ROMFS1`).
  Compare with `OPENMV_AE3/firmware_M55_HP.bin`, `firmware_M55_HE.bin`, `firmware_pad.toc`, `romfs0.img`,
  `romfs1.img`. Boot with `-a TOC -U x.bin -R` (ADIN_SPI_OpenMV `pi/ae3_flash/flash_ae3.py`, header).
- The reads, the backups and every step of a change go in the rig backup folder in the data folder, never in git.

## Known issues

- **2026-12-08, worked around (D140): Look hangs on the Pi 5 station.** On stock v5.0.1, the agent's info script prints its line and
  then `mpremote exec` does not end (60 s); the board then refuses raw REPL until a USB reset of its device (D126).
  Both the N6 and the AE3 do it. It is intermittent in plain mpremote 1.29.0 on the Pi too, outside the agent (the
  same command ends in 0 s one time and hangs the next); not stdin, not the working folder. It blocks Install and test.
  The 2026-11-29 note in that unit's RESTORE.md describes the same symptom on v5.0.0 (then put down to usb-storage).
  The agent now keeps an answer that was printed before the hang and resets that board's USB (D140). The 4 installs
  on 2026-12-08 had 0 to 2 resets each, all of which recovered. The root cause is still open. See docs/KNOWN_ISSUES.md.

## Log (newest first)

- **2026-12-08**: Nick: "put both openMV on the latest stock firmware, 5.0.1 and then we test". The Pi 5 station's N6
  goes from factory v5.0.0 to stock v5.0.1, and its AE3 to stock v5.0.1 (a bench comment called its earlier image "its
  own build", which was never confirmed to be stock). Each board is backed up before and after. Why: the deploy station
  should test the firmware we ship. Earlier sessions lost time guessing which firmware each board had.
  Result (rig test session, test card and rig log in the data folder's `rig_backup/2026-12-07_pi5_v501/`):
  - N6: before, factory v5.0.0, with its FIRMWARE equal to the 2026-11-29 backup; its ROMFS0 held the base plus m2 and
    m3, left there by other work after 2026-12-03 (no bench card wrote them). All four partitions were read twice
    before the flash. FIRMWARE and ROMFS0 were written with the release's `firmware.bin` and `romfs0.img` and read back
    byte-equal; the bootloader and /flash were not touched. It boots v5.0.1. The fresh read-back is the unit's
    `n6_base` (firmware v5.0.1).
  - AE3: its HP and HE were already byte-equal to the release, so nothing was written. Its TOC, ROMFS0 and ROMFS1
    differ from the release's (for example, ROMFS0 has 17 vendor entries, without person_detect and movenet). They are
    not used by our /flash installs and were left as found; read twice and kept.
  - m2 and m3 on v5.0.1, through the app's Install and test (sprint/13-station with D140 to D142): all 4 pass.
    AE3: m2, card 13, 11.9 ms per tile; m3, card 14, 48.4 ms. N6: m2, card 15, 10.6 ms; m3, card 16, 23.6 ms.
    Every frame matches the laptop. Card 12 first failed because the AE3 removed the model before the images stage
    (fixed in D141). Card 13 first failed on 5 boxes right at the 0.3 threshold, which is int8 rounding (D142).
    `app/bench/firmware_compat.toml` marks N6 v5.0.1 compatible.
- **2026-12-07**: the first deploy station run went to the Pi Zero unit instead of the Pi 5. The station picked units in
  alphabetical order; this is fixed in PR 286 (config order, D139). A session then took the Pi Zero's N6 (v5.0.1) for the
  Pi 5's (v5.0.0). Lesson: check this file, and the unit a page names, before reading firmware differences.
- **2026-11-29**: Nick reset the Pi 5's N6 to factory v5.0.0. Its ROMFS0 read-back is its own base (D82i, D111).
- **2026-11-28**: every N6 card on the Pi Zero unit ends on OpenMV v5.0.1's stock `romfs0.img` (D82g, D82h).
- **October 2026**: the Pi Zero unit's N6 ran a custom build: stock v5.0.1 plus one `tag25h9` setting. It reset when
  loading models, so the team moved it to stock v5.0.1. The rig backup of 2026-11-27 keeps the October state.
