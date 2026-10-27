#!/bin/bash
# SEN0581 step 9 rerun of part (c) with per-step table poses (the first full run saved the step-0 pose only, which
# broke the dense <= corner check on table rows), then the readers: part (c) into the shared results, and part (a)
# seed 2 (pools seeds 1+2). Sentinel: "QFC2_DONE rc=..".
set -u
CAMP=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
FL=$CAMP/probe_floor
W=$(cd "$CAMP/../../../../../.." && pwd)
PY=/home/nickmagus/krabby/isaac_venv/bin/python
PYP=$W/parkour/parkour_tasks:$W/parkour:$W/parkour/parkour_tasks/parkour_tasks/crab_hex_forward_task/scripts
OUT=$FL/runs/full_$(date -u +%Y%m%dT%H%M%SZ)_c
bash "$FL/run_floor.sh" --parts c --no-read --out "$OUT"
rc=$?
echo "QFC2 c rc=$rc out=$OUT"
cd "$FL" || exit 2
env CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PYP" "$PY" -B read_floor.py --run "$OUT" --results results \
  > "$OUT/reader.log" 2>&1
r1=$?
echo "QFC2 read c rc=$r1"
A2=$(ls -d "$FL"/runs/full_*_a2 | tail -1)
env CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PYP" "$PY" -B read_floor.py --run "$A2" --results results \
  > "$A2/reader.log" 2>&1
r2=$?
echo "QFC2 read a2 rc=$r2 ($A2)"
echo "QFC2_DONE rc=$((rc + r1 + r2))"
