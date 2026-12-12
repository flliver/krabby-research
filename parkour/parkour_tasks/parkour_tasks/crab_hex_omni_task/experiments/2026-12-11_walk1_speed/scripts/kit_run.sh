#!/usr/bin/env bash
# walk1 (copied from sn3 scripts/kit_run.sh): run ONE Kit script of this experiment under the house rules (foreground; detach the caller with setsid nohup).
#   - refuses while any Isaac python runs (anchored ps pattern, never pgrep -f);
#   - refuses with < 30 GB free on / or a Kit DerivedDataCache over 75 GB (host update 1);
#   - KRABBY_* / SH_* / SN_* / PYTHONPATH stripped (the script sets its own env: walk1_sweep.py composes it);
#   - systemd-run --scope MemoryMax=45G MemorySwapMax=0, timeout SIGTERM only;
#   - stdout/stderr to <out>/kit.log; the sentinel lines "WALK1KIT START" / "WALK1KIT END rc=" bracket the run.
# usage: kit_run.sh <timeout_s> <out_dir> <script.py> [script args...]
set -u
TMO=${1:?timeout}; OUT=${2:?out}; SCRIPT=${3:?script}; shift 3
PY=/home/nickmagus/krabby/isaac_venv/bin/python
if ps -ww -eo args | grep -E '^[^ ]*isaac_venv/bin/python[0-9.]* .* --headless( |$)' >/dev/null; then
  echo "kit_run.sh: an Isaac python is running; refused" >&2
  exit 3
fi
FREE_GB=$(df -BG --output=avail / | tail -1 | tr -dc '0-9')
DDC=/home/nickmagus/krabby/isaac_venv/lib/python3.11/site-packages/isaacsim/kit/cache/DerivedDataCache
DDC_GB=0
if [ -d "$DDC" ]; then DDC_GB=$(du -s -BG "$DDC" 2>/dev/null | cut -f1 | tr -dc '0-9'); fi
if [ "${FREE_GB:-0}" -lt 30 ] || [ "${DDC_GB:-0}" -gt 75 ]; then
  echo "kit_run.sh: disk free ${FREE_GB} GB / DDC ${DDC_GB} GB outside the launch rule; refused" >&2
  exit 4
fi
mkdir -p "$OUT"
UNSETS=()
while IFS='=' read -r k _; do
  case "$k" in KRABBY_*|SH_*|SN_*|P2_*|RT_*|RSD_*|TP_*|HWC_*) UNSETS+=(-u "$k");; esac
done < <(env)
UNIT="walk1-kit-$(date +%s)"
echo "# $(date '+%F %T') WALK1KIT START $SCRIPT $* (unit $UNIT, timeout ${TMO}s, free ${FREE_GB} GB, DDC ${DDC_GB} GB)" | tee -a "$OUT/kit.log"
env -u PYTHONPATH "${UNSETS[@]}" OMNI_KIT_ACCEPT_EULA=yes PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TERM=xterm \
  systemd-run --user --scope -q "--unit=$UNIT" -p MemoryMax=45G -p MemorySwapMax=0 \
  timeout --signal=TERM "$TMO" "$PY" -B "$SCRIPT" --out "$OUT" "$@" --headless >> "$OUT/kit.log" 2>&1
RC=$?
echo "# $(date '+%F %T') WALK1KIT END rc=$RC" | tee -a "$OUT/kit.log"
exit $RC
