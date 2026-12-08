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
| OpenMV N6 and AE3 on the Pi 5 station | stock v5.0.1 | (to fill in by the 2026-12-08 run) | |

## Now

| Board | Host | Firmware | Base backup the cards end on |
|---|---|---|---|
| OpenMV N6 | Pi 5 station | moving to stock v5.0.1 (2026-12-08) | (new read-back after the flash; sha256 in config.local.toml) |
| OpenMV AE3 | Pi 5 station | moving to stock v5.0.1 (2026-12-08) | (new read-back after the flash) |
| OpenMV N6 | Pi Zero unit | stock v5.0.1 | OpenMV v5.0.1 `romfs0.img`, sha256 16a4e3bc… (D82g) |

## Log (newest first)

- **2026-12-08**: Nick: "put both openMV on the latest stock firmware, 5.0.1 and then we test". The Pi 5 station's N6
  goes from factory v5.0.0 to stock v5.0.1, and its AE3 to stock v5.0.1 (a bench comment called its earlier image "its
  own build", which was never confirmed to be stock). Each board is backed up before and after. Why: the deploy station
  should test the firmware we ship. Earlier sessions lost time guessing which firmware each board had. (Results go here.)
- **2026-12-07**: the first deploy station run went to the Pi Zero unit instead of the Pi 5. The station picked units in
  alphabetical order; this is fixed in PR 286 (config order, D139). A session then took the Pi Zero's N6 (v5.0.1) for the
  Pi 5's (v5.0.0). Lesson: check this file, and the unit a page names, before reading firmware differences.
- **2026-11-29**: Nick reset the Pi 5's N6 to factory v5.0.0. Its ROMFS0 read-back is its own base (D82i, D111).
- **2026-11-28**: every N6 card on the Pi Zero unit ends on OpenMV v5.0.1's stock `romfs0.img` (D82g, D82h).
- **October 2026**: the Pi Zero unit's N6 ran a custom build: stock v5.0.1 plus one `tag25h9` setting. It reset when
  loading models, so the team moved it to stock v5.0.1. The rig backup of 2026-11-27 keeps the October state.
