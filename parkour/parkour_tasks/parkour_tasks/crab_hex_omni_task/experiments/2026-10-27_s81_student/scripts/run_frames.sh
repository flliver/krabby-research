#!/bin/bash
# s81 student PLAN step 3b, the frame dump alone (s81_student_frames.py) on the new rig, through the gate.
#   run_frames.sh OUTDIR [ENV_FILE]   (default env: envs/s81.field_hard.env)
set -u
EXP=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
W=$(cd "$EXP/../../../../../.." && pwd)
PY=/home/nickmagus/krabby/isaac_venv/bin/python
OUTD=$1
ENVF=${2:-$EXP/envs/s81.field_hard.env}
export PYTHONPATH=$W/parkour/parkour_tasks:$W/parkour
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$OUTD"
envs=$(grep -E '^KRABBY_[A-Z0-9_]+=' "$ENVF" | tr '\n' ' ')
unset_args=$(env | grep -oE '^KRABBY_[A-Z0-9_]+' | sed 's/^/-u /' | tr '\n' ' ')
cd "$W/parkour" || exit 2
bash "$EXP/scripts/isaac_gate.sh" "$OUTD/frames.log" env $unset_args OMNI_KIT_ACCEPT_EULA=yes TERM=xterm \
  PYTHONUNBUFFERED=1 $envs systemd-run --user --scope -q -p MemoryMax=45G -p MemorySwapMax=0 \
  timeout --signal=TERM 1800 "$PY" "$EXP/scripts/s81_student_frames.py" --headless --out "$OUTD"
rc=$?
grep -h "\[s81 frames\]\|\[S81\]\|Traceback\|Error" "$OUTD/frames.log" | tail -5
echo "RUN_FRAMES_DONE rc=$rc"
exit $rc
