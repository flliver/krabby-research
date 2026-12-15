#!/bin/bash
# Build the HAL venv from requirements.lock, beside any live one. Run as the HAL user on the
# bench Orin. Not robot-affecting: it never touches ~/krabby-hal/venv (the symlink the unit runs)
# or ~/v03venv. The deploy swaps the symlink, on your yes.
#
#   bash build-venv.sh [lock]      # default lock: requirements.lock beside this script
#
# Builds ~/krabby-hal/venvs/<first 12 of the lock's sha256> with /usr/bin/python3, installs the
# lock with --no-deps (exactly the lock), then checks `pip freeze` names exactly the lock's pins,
# `pip check` finds every requirement met, and pyzed imports. Only then does it write .lock-ok
# (the lock's sha256), which krabby-bench-hal-check requires at every HAL start; any failed check
# removes it. An existing venv with .lock-ok is checked again, not rebuilt. Prints the venv path,
# the lock's sha256 and the freeze's sha256 for the test log.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd -P)
LOCK=$(readlink -f "${1:-$HERE/requirements.lock}")
ROOT=${KRABBY_HAL_ROOT:-$HOME/krabby-hal}
LOCK_SHA=$(sha256sum "$LOCK" | cut -c1-64)
VENV="$ROOT/venvs/${LOCK_SHA:0:12}"

# pip itself, as ~/v03venv had it (the stock 3.10 venv's pip is older); pip freeze doesn't list it.
PIP_VERSION=26.3.1

# A failed check takes .lock-ok away, so the unit refuses this venv and the next run rebuilds it.
reject() { rm -f "$VENV/.lock-ok"; echo "build-venv: REJECTED $VENV: $*"; exit 1; }

# No .lock-ok: never built, or interrupted, or rejected. Build from scratch.
if [ ! -e "$VENV/.lock-ok" ]; then
    [ "$(readlink -f "$ROOT/venv" 2>/dev/null)" != "$VENV" ] || { echo "build-venv: $VENV is live and incomplete; stop"; exit 1; }
    rm -rf "$VENV"
    mkdir -p "$ROOT/venvs"
    /usr/bin/python3 -m venv "$VENV"
    "$VENV/bin/python" -m pip install --no-input "pip==$PIP_VERSION"
    "$VENV/bin/python" -m pip install --no-deps --no-input -r "$LOCK"
fi

# The lock's pins (name==version, and pyzed's direct URL), lower-cased, against the venv's freeze.
# pyzed is compared by name only here; pip checked the wheel against the lock's #sha256= at install.
norm() { tr 'A-Z_' 'a-z-' | sed -E 's/^pyzed @ .*/pyzed @ direct-url/' | sort; }
want=$(grep -vE '^\s*(#|$)' "$LOCK" | sed -E 's/\s+#.*$//' | norm)
have=$("$VENV/bin/python" -m pip freeze | norm)
if [ "$want" != "$have" ]; then
    diff <(echo "$want") <(echo "$have") || true
    reject "freeze does not match the lock (diff above: < lock, > venv)"
fi
# --no-deps installs exactly the lock, so a lock that leaves out a requirement would still match
# the freeze above: pip check catches that.
"$VENV/bin/python" -m pip check || reject "pip check failed: the lock misses a requirement"
"$VENV/bin/python" -c 'import pyzed.sl as sl; print("build-venv: pyzed", sl.__file__)' || reject "pyzed doesn't import"
echo "$LOCK_SHA" > "$VENV/.lock-ok"
echo "build-venv: OK $VENV"
echo "build-venv: lock sha256 $LOCK_SHA"
echo "build-venv: freeze sha256 $("$VENV/bin/python" -m pip freeze | sha256sum | cut -c1-64)"
echo "build-venv: python $("$VENV/bin/python" -V 2>&1), $(readlink -f "$VENV/bin/python")"
