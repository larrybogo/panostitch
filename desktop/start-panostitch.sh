#!/bin/sh
set -eu

URL="http://127.0.0.1:8765/"
PYTHON="/home/des/panostitch-venv/bin/python"

if curl -fsS --max-time 1 "$URL" >/dev/null 2>&1; then
    xdg-open "$URL" >/dev/null 2>&1 &
    exit 0
fi

env MPLCONFIGDIR=/tmp/panostitch-mplconfig "$PYTHON" -m panostitch gui --no-browser &
server_pid=$!
trap 'kill "$server_pid" 2>/dev/null || true' INT TERM EXIT

attempt=0
while [ "$attempt" -lt 50 ]; do
    if curl -fsS --max-time 1 "$URL" >/dev/null 2>&1; then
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
