#!/bin/bash
# Build "Urchin Detector vN.app" for Launchpad and the Dock (macOS only). Each app starts its version's
# server from its own checkout, settings file and port, opens the browser, and stops the server on Quit.
#
#   tools/launcher/make_launchers.sh v1 <checkout> <config.local.toml> <port>
#   tools/launcher/make_launchers.sh v2 <checkout> <config.local.toml> <port>
#
# Uses only what ships with macOS: osacompile (a stay-open AppleScript app), sips and iconutil (the icon).
# Installs into /Applications (shown in Launchpad); falls back to ~/Applications if that is not writable.
set -euo pipefail
[ "$(uname)" = "Darwin" ] || { echo "macOS only" >&2; exit 2; }
[ $# -eq 4 ] || { echo "usage: $0 v1|v2 <checkout> <config.local.toml> <port>" >&2; exit 2; }
VER="$1"; CHECKOUT="$(cd "$2" && pwd)"; CONFIG="$(cd "$(dirname "$3")" && pwd)/$(basename "$3")"; PORT="$4"
HERE="$(cd "$(dirname "$0")" && pwd)"
NAME="Urchin Detector $VER"
PNG="$HERE/icon_$VER.png"   # PNGs are gitignored (*.png); render the committed SVG with macOS Quick Look
if [ ! -f "$PNG" ]; then
  qlmanage -t -s 1024 -o "$HERE" "$HERE/icon_$VER.svg" >/dev/null 2>&1 && mv "$HERE/icon_$VER.svg.png" "$PNG"
fi
[ -f "$PNG" ] || { echo "could not render icon_$VER.svg to PNG (python tools/launcher/icon.py writes the SVG)" >&2; exit 1; }
[ -f "$CONFIG" ] || { echo "settings file not found: $CONFIG" >&2; exit 1; }

DEST=/Applications; [ -w "$DEST" ] || { DEST="$HOME/Applications"; mkdir -p "$DEST"; }
WORK="$(mktemp -d)"; APP="$WORK/$NAME.app"

cat > "$WORK/main.applescript" <<OSA
on launcher(act)
	set res to (path to me as text) & "Contents:Resources:"
	do shell script "/bin/bash " & quoted form of (POSIX path of (res & "launch.sh")) & " " & act & " " & quoted form of (POSIX path of (res & "settings.env"))
end launcher
on run
	launcher("start")
end run
on reopen
	launcher("open")
end reopen
on quit
	try
		launcher("stop")
	end try
	continue quit
end quit
OSA
osacompile -s -o "$APP" "$WORK/main.applescript"

cp "$HERE/launch.sh" "$APP/Contents/Resources/launch.sh"
cat > "$APP/Contents/Resources/settings.env" <<ENV
NAME="$NAME"
CHECKOUT="$CHECKOUT"
CONFIG="$CONFIG"
PORT="$PORT"
ENV

ICONSET="$WORK/icon.iconset"; mkdir "$ICONSET"
for s in 16 32 128 256 512; do
  sips -z $s $s "$HERE/icon_$VER.png" --out "$ICONSET/icon_${s}x${s}.png" >/dev/null
  sips -z $((s*2)) $((s*2)) "$HERE/icon_$VER.png" --out "$ICONSET/icon_${s}x${s}@2x.png" >/dev/null
done
iconutil -c icns "$ICONSET" -o "$APP/Contents/Resources/applet.icns"
/usr/libexec/PlistBuddy -c "Set :CFBundleIdentifier com.nereus.urchin-detector.$VER" "$APP/Contents/Info.plist" 2>/dev/null \
  || /usr/libexec/PlistBuddy -c "Add :CFBundleIdentifier string com.nereus.urchin-detector.$VER" "$APP/Contents/Info.plist"

if [ -e "$DEST/$NAME.app" ]; then
  mv "$DEST/$NAME.app" "$WORK/replaced.app"   # the old copy stays in the temp folder, never erased by hand here
fi
mv "$APP" "$DEST/"
touch "$DEST/$NAME.app"
echo "installed: $DEST/$NAME.app  ($CHECKOUT, port $PORT, settings $CONFIG)"
