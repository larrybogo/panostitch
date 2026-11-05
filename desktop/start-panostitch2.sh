#!/bin/sh
# Launcher for the panostitch2 fork.  Kept separate from the original
# /home/des/Panostitch install (different venv, port and state directory) so
# both builds can be run side by side.
set -eu

PROJECT_ROOT="/home/des/Downloads/deeepseek Projects/panostitch2"
VERSION="2.0.0.dev0"
PYTHON="$PROJECT_ROOT/.venv/bin/python"
PORT="${PANOSTITCH2_PORT:-8766}"

export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PROJECT_ROOT/.cache/mpl}"

if [ ! -x "$PYTHON" ]; then
    echo "panostitch2: no interpreter at $PYTHON" >&2
    echo "create it with: python3 -m venv \"$PROJECT_ROOT/.venv\" && \"$PROJECT_ROOT/.venv/bin/pip\" install -r \"$PROJECT_ROOT/requirements.txt\"" >&2
    exit 1
fi

version_matches() {
    curl -fsS --max-time 1 "http://127.0.0.1:$1/api/version" 2>/dev/null \
        | grep -Fq '"version": "'"$VERSION"'"'
}

# Reuse this build if it is already running; if an older build holds the
# port, move along instead of opening the stale program.
port="$PORT"
while [ "$port" -le $((PORT + 10)) ]; do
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

"$PYTHON" -m panostitch2 gui --no-browser --host 127.0.0.1 --port "$port" &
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
