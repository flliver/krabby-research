#!/bin/bash
# SEN0581 Phase C training + read (LOG.md amendments 1-2). Waits for the collector (PID given) to exit, then:
#   GPU: main training (rigs + ZERO + SHUF, beta 10 cm), then ZERO + SHUF at beta 2 cm;
#   CPU (in parallel, memory-capped): the geometric baseline at 100 and 50 px (test numbers written, read at the end);
#   then the per-metric comparator choice (validation only) and the two reads.
# Sentinels: "QT <stage> rc=..", last line "QUEUE_PHASEC_TRAIN_DONE rc=..".
set -u
COLLECTOR_PID=$1
CAMP=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
RC=$CAMP/probe_recon
W=$(cd "$CAMP/../../../../../.." && pwd)
PY=/home/nickmagus/krabby/isaac_venv/bin/python
export PYTHONPATH=$W/parkour/parkour_tasks:$W/parkour:$W/parkour/parkour_tasks/parkour_tasks/crab_hex_forward_task/scripts
export PYTHONDONTWRITEBYTECODE=1
RIGS=R_S2_E1,R_S3_E1,R_S4_E1,C0
CAP="systemd-run --user --scope -q -p MemoryMax=24G -p MemorySwapMax=0"
cd "$RC" || exit 2
while kill -0 "$COLLECTOR_PID" 2>/dev/null; do sleep 30; done
grep -q "S81RECON END rc=0" runs/phaseC/run_recon.log && echo "QT collect ok" || echo "QT collect NOT ok (see runs/phaseC/run_recon.log)"
fail=0
( env CUDA_VISIBLE_DEVICES="" $CAP "$PY" -B s81_recon_geom.py --data runs/phaseC --rigs "$RIGS" --out results/geom_phaseC \
    --res 100 --oracle --threads 12 --include-test > geom_phaseC.log 2>&1; echo "QT geom100 rc=$?"
  env CUDA_VISIBLE_DEVICES="" $CAP "$PY" -B s81_recon_geom.py --data runs/phaseC --rigs "$RIGS" --out results/geom_phaseC_50 \
    --res 50 --threads 12 --include-test > geom_phaseC_50.log 2>&1; echo "QT geom50 rc=$?" ) &
GEOM=$!
CUDA_VISIBLE_DEVICES=0 "$PY" -B s81_recon_train.py --data runs/phaseC --out train/phaseC --rigs "$RIGS" \
  --shuffle-seeds 1,2 --res-seeds "" > train_phaseC.log 2>&1; r=$?; echo "QT train_main rc=$r"; fail=$((fail + r))
CUDA_VISIBLE_DEVICES=0 "$PY" -B s81_recon_train.py --data runs/phaseC --out train/phaseC_b02 --rigs R_S2_E1 \
  --seeds "" --zero-seeds 1,2 --shuffle-seeds 1,2 --res-seeds "" --loss-beta 0.2 > train_phaseC_b02.log 2>&1
r=$?; echo "QT train_b02 rc=$r"; fail=$((fail + r))
"$PY" -B select_comparator.py --main train/phaseC --alt train/phaseC_b02 --out train > select_comparator.log 2>&1
r=$?; echo "QT select rc=$r"; fail=$((fail + r))
for m in ring_mae hazard_mae; do
  CUDA_VISIBLE_DEVICES="" "$PY" -B s81_recon_read.py --train "train/read_$m" --out "results/read_$m" > "read_$m.log" 2>&1
  r=$?; echo "QT read_$m rc=$r"; fail=$((fail + r))
done
wait "$GEOM"
echo "QUEUE_PHASEC_TRAIN_DONE rc=$fail"
