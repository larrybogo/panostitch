#!/bin/sh
set -eu

PROJECT_ROOT="/home/des/Panostitch"
VERSION="1.0.20"
PYTHON="/home/des/panostitch-venv/bin/python"

export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"

version_matches() {
    curl -fsS --max-time 1 "http://127.0.0.1:$1/api/version" 2>/dev/null \
        | grep -Fq '"version": "'"$VERSION"'"'
}

# Reuse this build if it is already running.  If an older build is still
# listening on the default port, use the next free local port instead of
# accidentally opening the stale program from the dock.
port=8765
while [ "$port" -le 8775 ]; do
    if version_matches "$port"; then
        URL="http://127.0.0.1:$port/"
        xdg-open "$URL" >/dev/null 2>&1 &
        exit 0
    fi
    if ! curl -fsS --max-time 1 "http://127.0.0.1:$port/" >/dev/null 2>&1; then
        break
    fi
    port=$((port + 1))
done

URL="http://127.0.0.1:$port/"

env MPLCONFIGDIR=/tmp/panostitch-mplconfig "$PYTHON" -m panostitch gui \
    --no-browser --host 127.0.0.1 --port "$port" &
server_pid=$!
trap 'kill "$server_pid" 2>/dev/null || true' INT TERM EXIT

attempt=0
while [ "$attempt" -lt 50 ]; do
    if version_matches "$port"; then
        xdg-open "$URL" >/dev/null 2>&1 &
        wait "$server_pid"
        exit $?
    fi
    if ! kill -0 "$server_pid" 2>/dev/null; then
        wait "$server_pid"
        exit $?
    fi
    attempt=$((attempt + 1))
    sleep 0.1
done

wait "$server_pid"
