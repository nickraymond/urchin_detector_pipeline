#!/bin/bash
# Urchin Detector launcher: start, stop or open one version of the app (v1, v2) from its own checkout,
# settings file and port. make_launchers.sh copies this file and the version's settings into each
# "Urchin Detector vN.app"; the app calls it on open (start), on a Dock click (open) and on Quit (stop).
#
#   launch.sh start|open|stop|status <settings.env>
#
# settings.env (written by make_launchers.sh, never in git):
#   NAME="Urchin Detector v1"   CHECKOUT=/path/to/its/worktree   CONFIG=/path/to/its/config.local.toml   PORT=8000
set -u
ACTION="${1:-}"; ENV_FILE="${2:-}"
[ -f "$ENV_FILE" ] || { echo "settings file not found: $ENV_FILE" >&2; exit 2; }
# shellcheck disable=SC1090
. "$ENV_FILE"
export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"   # uv and ffmpeg (an app starts with a bare PATH)
URL="http://127.0.0.1:$PORT"
LOGDIR="$HOME/Library/Logs/UrchinDetector"; mkdir -p "$LOGDIR"
LOG="$LOGDIR/$(echo "$NAME" | tr ' ' '_').log"

up() { curl -s -o /dev/null --max-time 2 "$URL/"; }
listener() { lsof -ti "tcp:$PORT" -sTCP:LISTEN 2>/dev/null | head -1; }
alert() { osascript -e "display alert \"$NAME\" message \"$1\" as critical" >/dev/null 2>&1 || echo "$1" >&2; }

case "$ACTION" in
  start)
    if up; then open "$URL"; exit 0; fi
    if [ -n "$(listener)" ]; then
      alert "Port $PORT is taken by another program. Quit it, or pick another port in make_launchers.sh."; exit 1
    fi
    [ -d "$CHECKOUT" ] || { alert "The app's folder is missing: $CHECKOUT"; exit 1; }
    command -v uv >/dev/null || { alert "uv is not installed (README: Setup)."; exit 1; }
    echo "=== $(date '+%F %T') start $NAME: $CHECKOUT port $PORT config $CONFIG" >> "$LOG"
    ( cd "$CHECKOUT" && nohup uv run app --config "$CONFIG" --port "$PORT" --no-open >> "$LOG" 2>&1 & ) > /dev/null 2>&1   # let go of the app's pipe, or the app hangs until the server stops
    # Wait in the background so the app icon answers at once; the first start can take minutes (uv installs packages).
    (
      for _ in $(seq 1 600); do
        if up; then open "$URL"; exit 0; fi
        sleep 1
      done
      alert "The app did not start within 10 minutes. Log: $LOG"
    ) > /dev/null 2>&1 &
    ;;
  open)
    if up; then open "$URL"; else "$0" start "$ENV_FILE"; fi
    ;;
  stop)
    pid="$(listener)"
    if [ -n "$pid" ]; then
      echo "=== $(date '+%F %T') stop $NAME (pid $pid)" >> "$LOG"
      kill -TERM "$pid" 2>/dev/null   # the app's server stops its jobs' workers as on Ctrl-C
    fi
    ;;
  status)
    if up; then echo "running: $URL"; else echo "stopped"; fi
    ;;
  *)
    echo "usage: launch.sh start|open|stop|status <settings.env>" >&2; exit 2
    ;;
esac
