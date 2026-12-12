# Urchin Detector launchers (Launchpad icons)

Nick, 2026-12-12: "an icon on my launchpad that I could click to launch the app, like a real program", one
for v1.0 (the frozen app he keeps using) and one for v2.0 (new work). DESIGN D151.

Each `Urchin Detector vN.app` is a small stay-open AppleScript app built with tools that ship with macOS
(`osacompile`, `sips`, `iconutil`). It holds a copy of `launch.sh` and its own `settings.env`:

| Click | What happens |
|---|---|
| Open (Launchpad, Dock, Finder) | starts `uv run app --config <its config> --port <its port> --no-open` in its own checkout, in the background; opens the browser once the page answers (first start can take minutes while uv installs) |
| Already running | just opens the browser |
| Quit (Dock menu, Cmd-Q) | stops the server listening on its port (SIGTERM, as Ctrl-C) |

Log: `~/Library/Logs/UrchinDetector/Urchin_Detector_vN.log`. Port taken by another program, a missing
checkout or no `uv`: a macOS alert says which.

## Build and install (on the Mac)

```bash
python tools/launcher/icon.py           # icon_v1.svg / icon_v2.svg; make_launchers renders the PNG (gitignored)
tools/launcher/make_launchers.sh v1 <v1 checkout> <v1 config.local.toml> 8000
tools/launcher/make_launchers.sh v2 <v2 checkout> <v2 config.local.toml> 8200
```

Installs into `/Applications` (shown in Launchpad), or `~/Applications` if that is not writable. Running it
again replaces the app. v1 and v2 never share a checkout, a settings file, a data folder or a port.

Icon: a smiling urchin in the style guide's colours (urchin `#e0218a`, Fuchsia `#c026d3`, violet `#7c3aed`)
on the light-grey ground, square edges; the corner badge is ink for v1 and teal for v2.
