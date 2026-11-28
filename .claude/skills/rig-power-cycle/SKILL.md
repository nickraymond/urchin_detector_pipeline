---
name: rig-power-cycle
description: Power-cycle the bench rig (Pi Zero 2W and both cameras on its USB) through its LiFePO4wered/Pi+ UPS when a camera hangs (port present but no raw REPL, or no port and no bootloader) and only a power cut clears it. Use when a bench card ends with a hung N6 or AE3, or when asked to "power cycle the rig", "reboot the rig" or "unstick the camera". Bench rig only, never a field unit.
---

# Rig power cycle

Nick, 2026-11-28, in Build 2 lead 2's chat, said: "you can send it commands to set a reboot and wake at a future clock... so you can power cycle the whole rig". He added: "Use that as a tool for future sessions so others can power cycle the rig when needed". That is a standing OK for the bench rig only. Each run still needs a QE-reviewed step and the rig owner (SPEC hard constraint 9).

## Who runs it

- Only the session that owns the rig (the team test session) runs the commands.
- Any other session asks that session for the cycle and gives the reason.
- QE pre-reviews the card or the reason before the first command (this repo's rule for rig writes).

## Facts this relies on

Read on the Pi; re-read before you trust them:

- The UPS is a LiFePO4wered/Pi+. Its CLI is `/usr/local/bin/lifepo4wered-cli`, and its source is `~/LiFePO4wered-Pi` (commit 25e8161).
- `AUTO_BOOT = 2` is `AUTO_BOOT_VBAT_SMART` (`lifepo4wered-data.h`). After a software shutdown the Pi stays off. Only the wake timer, or a press of the UPS button, brings it back.
- That the wake timer boots the Pi under `AUTO_BOOT = 2` with input power present is Nick's word, not in the docs; card 12 (2026-11-28) is its first test.
- `WAKE_TIME` is in minutes (README: "set wake_time 60" is an hour).
- Whether the timer counts from the write or from power-off is not known. 2 minutes covers both cases. Never use less than 2.
- The cameras take their power from the Pi's USB, so the cycle cuts them too.

## Before

1. No bench job is running on any app (`/live/jobs` on each bench app).
2. Run `lifepo4wered-cli get` and check:
   - `AUTO_BOOT` is 2;
   - `VIN` is above `VIN_THRESHOLD`;
   - `VBAT` is above `VBAT_BOOT`;
   - `PI_RUNNING` is 1.
   If any of these is off, stop and report.
3. Save `ls /dev/serial/by-id` on the laptop, so the cameras can be checked afterwards. Never paste the names: they hold serials.

## Steps

One ssh command each (`ssh_host` from `config.local.toml` `[bench.units.<unit>]`). Log each one in the rig log:

1. `lifepo4wered-cli set wake_time 2`, then `lifepo4wered-cli get wake_time`, which must read 2. Never run `set cfg_write`: nothing is saved to the UPS's flash.
2. `sudo shutdown -h now`.
3. Try ssh read-only once a minute. Do nothing else.
4. When ssh answers, check:
   - `uptime` shows a fresh boot;
   - `wake_time` reads 0;
   - `lifepo4wered-cli get pi_running` reads 1 and `systemctl is-active lifepo4wered-daemon` is active;
   - the services `field-power-log`, `video-review` and `workbench` are active;
   - `ls /dev/serial/by-id` shows both cameras.
   Save `journalctl -k -b` on the laptop.
5. Ask the cameras nothing. The next contact with a camera is its own reviewed card.

## If it does not come back

If ssh is not back after 10 minutes, first check whether it stops at the Tailscale browser check. If it does, the Pi is up: the lead asks Nick to pass that check, and to press the button only if the Pi is still not up after that. Otherwise, stop. Only the UPS's button brings it back. Tell the lead in one line, so the lead can tell Nick. Long jobs on the laptop, such as SAM, are not affected.

## After

- `RESTORE.md`: "power cycle (rig-power-cycle skill): no change kept; wake_time not saved".
- Report to the lead in one line: minutes until it was back, services, cameras present.
