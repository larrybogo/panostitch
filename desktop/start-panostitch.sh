#!/bin/sh
# Run this checkout. The Python launcher recognizes the current build, reuses
# its own server and chooses another port if something else is listening.
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
PYTHON=${PANOSTITCH_PYTHON:-"$ROOT/.venv/bin/python"}
if [ ! -x "$PYTHON" ]; then
    printf '%s\n' "Panostitch needs a Python environment. From $ROOT run:" \
        "  python3 -m venv .venv" \
        "  .venv/bin/python -m pip install -r requirements.txt" >&2
    exit 1
fi
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONSAFEPATH=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-$ROOT/.cache/mpl}"
exec "$PYTHON" -m panostitch gui --host 127.0.0.1 --port "${PANOSTITCH_PORT:-8766}" "$@"
