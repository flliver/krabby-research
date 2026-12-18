#!/usr/bin/env bash
# Leg slop: run ONE Kit script of this campaign under the house rules, in the foreground.
#   - refuses while any Isaac python runs (anchored ps pattern, never pgrep -f);
#   - KRABBY_* / SH_* / SN_* / PYTHONPATH stripped (the script sets its own env from the H19 eval env + --set);
#   - systemd-run --scope MemoryMax=24G MemorySwapMax=0, timeout SIGTERM only (never a KILL of Kit);
#   - stdout/stderr to <out>/kit.log.
# usage: kit_run.sh <timeout_s> <out_dir> <script.py> [script args...]
set -u
TMO=${1:?timeout}; OUT=${2:?out}; SCRIPT=${3:?script}; shift 3
PY=/home/nickmagus/krabby/isaac_venv/bin/python
# a Kit process = an isaac_venv python started with --headless (CPU-only pythons, e.g. pytest, are not Kit)
if ps -ww -eo args | grep -E '^[^ ]*isaac_venv/bin/python[0-9.]* .* --headless( |$)' >/dev/null; then
  echo "kit_run.sh: an Isaac python is running; refused" >&2
  ps -ww -eo pid,etime,args | grep -E '[i]saac_venv/bin/python' >&2
  exit 3
fi
mkdir -p "$OUT"
UNSETS=()
while IFS='=' read -r k _; do
  case "$k" in KRABBY_*|SH_*|SN_*|P2_*|RT_*|RSD_*|TP_*|HWC_*) UNSETS+=(-u "$k");; esac
done < <(env)
UNIT="slop-kit-$(date +%s)"
echo "# $(date '+%F %T') $SCRIPT $* (unit $UNIT, timeout ${TMO}s)" | tee -a "$OUT/kit.log"
env -u PYTHONPATH "${UNSETS[@]}" OMNI_KIT_ACCEPT_EULA=yes PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TERM=xterm \
  systemd-run --user --scope -q "--unit=$UNIT" -p MemoryMax=24G -p MemorySwapMax=0 \
  timeout --signal=TERM "$TMO" "$PY" -B "$SCRIPT" --out "$OUT" "$@" --headless >> "$OUT/kit.log" 2>&1
RC=$?
echo "# $(date '+%F %T') rc=$RC" | tee -a "$OUT/kit.log"
exit $RC
