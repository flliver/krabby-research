#!/usr/bin/env bash
# hw1124 full retrain, before the bake decision (CHARTER 2026-11-29, Nick "1" = measure, then bake; report-only): PICK
# vs the record's C1S on the RT screen's slopes / ledge_down rows, es1-2, each launched twice (hw_rt.py run --block
# szs), then the CPU read (hw_rt.py szs-read), as ONE detached serial runner holding the queue lock (no chain runner can
# start meanwhile). Sentinels: <out>/queue/szs.log (HWS ...).
#   bash hw_szs_launch.sh ABS_CHAIN_CONFIG
set -u
CFG=${1:?absolute chain config}
HERE=$(cd "$(dirname "$0")" && pwd)
PY=/home/nickmagus/krabby/isaac_venv/bin/python
RES=$(dirname "$CFG")
OUT=$("$PY" -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["out"]["root"])' "$CFG" 2>/dev/null || true)
[ -n "$OUT" ] || OUT=/home/nickmagus/krabby/krabby-research/parkour/outputs/omni_plan/hw1124_$(basename "$RES")
mkdir -p "$OUT/queue/stages"
LOG=$OUT/queue/szs.log
W=$(cd "$HERE/../../../../../../.." && pwd)
UNSETS=$(env | grep -oE '^(KRABBY_|TP_|RSD_|RT_TP_|RTQ_)[A-Za-z0-9_]*' | sed 's/^/-u /' | tr '\n' ' ')
cd "$W"
setsid nohup flock -n "$RES/queue.lock" env -u PYTHONPATH $UNSETS HWC_CONFIG="$CFG" PYTHONDONTWRITEBYTECODE=1 \
  bash -c '
    say() { echo "HWS $* $(date -Iseconds)" >> "'"$LOG"'"; }
    step() { local n=$1; shift; say STEP $n; "$@" >> "'"$OUT"'/queue/stages/szs_$n.log" 2>&1; local rc=$?; say RC $n rc=$rc; return $rc; }
    say START
    step rt_rows "'"$PY"'" -I -B "'"$HERE"'/hw_rt.py" run --block szs || { say STOP rt_rows; exit 1; }
    step read "'"$PY"'" -I -B "'"$HERE"'/hw_rt.py" szs-read || say FAIL read
    say END
  ' > "$OUT/queue/szs.launch.log" 2>&1 < /dev/null &
echo "HWS_LAUNCH setsid_pid=$! log=$LOG"
