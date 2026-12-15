#!/bin/bash
# Build a desktop venv for the desk rig (P2 B2): the HAL and the local teleop portal, from the
# bench Orin's HAL lock, so the desk runs the same package versions as the bench.
#
#   bash scripts/desk-rig/build-desk-venv.sh [--python PY] [--venv DIR]
#
# Installs P1's scripts/jetson/krabby-bench-hal/requirements.lock minus pyzed and Cython (the
# ZED SDK is aarch64-only; the desk rig's camera is the stand-in) with --no-deps, so exactly the
# lock, then `pip check`. The local portal needs only aiohttp, which the lock has.
# Defaults: python3.12, ~/krabby/desk-venv. The bench gates' desk run wants the Orin's 3.10:
# pass --python python3.10 (not installed on the desktop yet). Desk only: nothing here touches
# a CAN interface, a board port or either Orin.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd -P)
REPO=$(cd "$HERE/../.." && pwd -P)
LOCK="$REPO/scripts/jetson/krabby-bench-hal/requirements.lock"
PY=python3.12
VENV="$HOME/krabby/desk-venv"
while [ $# -gt 0 ]; do
    case "$1" in
        --python) PY=$2; shift 2 ;;
        --venv) VENV=$2; shift 2 ;;
        -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
        *) echo "build-desk-venv: unknown argument $1"; exit 2 ;;
    esac
done
[ -e "$VENV" ] && { echo "build-desk-venv: $VENV exists; remove it or pass --venv"; exit 1; }

DESK_LOCK=$(mktemp)
trap 'rm -f "$DESK_LOCK"' EXIT
grep -viE '^\s*(pyzed|cython)\b' "$LOCK" > "$DESK_LOCK"

"$PY" -m venv "$VENV"
"$VENV/bin/python" -m pip install --no-input --upgrade pip
"$VENV/bin/python" -m pip install --no-input --no-deps -r "$DESK_LOCK"
"$VENV/bin/python" -m pip check
# The firmware host library (the rig's boards and the stand-in camera's C wait).
make -C "$REPO/firmware" host-stm >/dev/null
echo "build-desk-venv: OK $VENV ($("$VENV/bin/python" -V 2>&1))"
echo "build-desk-venv: lock sha256 $(sha256sum "$LOCK" | cut -c1-64) (minus pyzed, Cython)"
echo "build-desk-venv: run with PYTHONPATH=$REPO"
