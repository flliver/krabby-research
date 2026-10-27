#!/bin/bash
# SEN0581 Phase C (PLAN step 11), pre-registered in LOG.md: one detached serial queue.
#   1. pilot collection (holes, cadence 10)        -> runs/phaseC/holes
#   2. pilot training (R_S2_E1 + ZERO) and read    -> train/pilot, results/pilot   (information only)
#   3. full collection (the other 4 rows, cadence 20; holes reused)
#   4. full training: 3 finalist rigs + C0 (2 seeds), ZERO (2), SHUF (2); no resolution arm yet
#   5. read                                        -> results/
# Isaac launches go through isaac_gate.sh (inside run_recon.sh); plain-torch training runs only after the collector
# has returned, so no Isaac process is up. Sentinels: "QC <stage> rc=..", last line "QUEUE_PHASEC_DONE rc=..".
set -u
CAMP=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
RC=$CAMP/probe_recon
W=$(cd "$CAMP/../../../../../.." && pwd)
PY=/home/nickmagus/krabby/isaac_venv/bin/python
export PYTHONPATH=$W/parkour/parkour_tasks:$W/parkour:$W/parkour/parkour_tasks/parkour_tasks/crab_hex_forward_task/scripts
export PYTHONDONTWRITEBYTECODE=1
RIGS=R_S2_E1,R_S3_E1,R_S4_E1,C0
cd "$RC" || exit 2
fail=0
bash run_recon.sh --tag phaseC --cameras-json cameras/phaseC.json --pilot --cad holes=10; r=$?; echo "QC collect_pilot rc=$r"; fail=$((fail + r))
CUDA_VISIBLE_DEVICES=0 "$PY" -B s81_recon_train.py --data runs/phaseC --out train/pilot --rigs R_S2_E1 --pilot \
  > train_pilot.log 2>&1; r=$?; echo "QC train_pilot rc=$r"; fail=$((fail + r))
CUDA_VISIBLE_DEVICES="" "$PY" -B s81_recon_read.py --train train/pilot --out results/pilot > read_pilot.log 2>&1
r=$?; echo "QC read_pilot rc=$r"; fail=$((fail + r))
bash run_recon.sh --tag phaseC --cameras-json cameras/phaseC.json --cad holes=10; r=$?; echo "QC collect_full rc=$r"; fail=$((fail + r))
CUDA_VISIBLE_DEVICES=0 "$PY" -B s81_recon_train.py --data runs/phaseC --out train/phaseC --rigs "$RIGS" \
  --shuffle-seeds 1,2 --res-seeds "" > train_phaseC.log 2>&1; r=$?; echo "QC train_full rc=$r"; fail=$((fail + r))
cp train/phaseC/train_meta.json train/phaseC/train_meta_main.json 2>/dev/null
CUDA_VISIBLE_DEVICES="" "$PY" -B s81_recon_read.py --train train/phaseC --out results > read_phaseC.log 2>&1
r=$?; echo "QC read_full rc=$r"; fail=$((fail + r))
echo "QUEUE_PHASEC_DONE rc=$fail"
