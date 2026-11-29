#!/usr/bin/env bash
# hw1124 full retrain, PLAN step 8 (report-only): the zero-shot control -- the record's C1S / c1 on the N rows, SH_RT
# beside c1 (its own walker) on the SH head's rows + table test, c1 on the RT screen rows -- then the reads, as ONE detached serial
# runner holding the queue lock (no chain runner can start meanwhile). Sentinels: <out>/queue/zs.log (HWZ ...).
#   bash hw_zs_launch.sh ABS_CHAIN_CONFIG
set -u
CFG=${1:?absolute chain config}
HERE=$(cd "$(dirname "$0")" && pwd)
PY=/home/nickmagus/krabby/isaac_venv/bin/python
RES=$(dirname "$CFG")
OUT=$("$PY" -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["out"]["root"])' "$CFG" 2>/dev/null || true)
[ -n "$OUT" ] || OUT=/home/nickmagus/krabby/krabby-research/parkour/outputs/omni_plan/hw1124_$(basename "$RES")
mkdir -p "$OUT/queue/stages"
LOG=$OUT/queue/zs.log
W=$(cd "$HERE/../../../../../../.." && pwd)
UNSETS=$(env | grep -oE '^(KRABBY_|TP_|RSD_|RT_TP_|RTQ_)[A-Za-z0-9_]*' | sed 's/^/-u /' | tr '\n' ' ')
cd "$W"
setsid nohup flock -n "$RES/queue.lock" env -u PYTHONPATH $UNSETS HWC_CONFIG="$CFG" PYTHONDONTWRITEBYTECODE=1 \
  bash -c '
    say() { echo "HWZ $* $(date -Iseconds)" >> "'"$LOG"'"; }
    step() { local n=$1; shift; say STEP $n; "$@" >> "'"$OUT"'/queue/stages/zs_$n.log" 2>&1; local rc=$?; say RC $n rc=$rc; return $rc; }
    say START
    step n_rows "'"$PY"'" -I -B "'"$HERE"'/hw_p2.py" zs-rows || { say STOP n_rows; exit 1; }
    step stand_rows "'"$PY"'" -I -B "'"$HERE"'/hw_p2.py" stand zs_rows --line main || { say STOP stand_rows; exit 1; }
    step rt_rows "'"$PY"'" -I -B "'"$HERE"'/hw_rt.py" run --block zs || { say STOP rt_rows; exit 1; }
    step n_read "'"$PY"'" -I -B "'"$HERE"'/hw_p2.py" zs-read || say FAIL n_read
    say END
  ' > "$OUT/queue/zs.launch.log" 2>&1 < /dev/null &
echo "HWZ_LAUNCH setsid_pid=$! log=$LOG"
