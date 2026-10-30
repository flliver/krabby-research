#!/bin/bash
# Construction-site teacher, step 8: start the frozen early-read watchers (scripts/early_watch.py) for one run, one
# detached CPU process per read iteration (results/r7/early_watch.md "Launch"). Relaunch with the same command after a
# `pipeline.py continue` if a watcher exited NOT_REACHED (queue parked before p2a).
#   bash launch_early_watch.sh A 3000 6000
# Logs results/step8/early_watch_<N>.log; final line "EARLY_READ it=<N> verdict=...".
set -u
EXP=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)                      # CAMP
PY=/home/nickmagus/krabby/isaac_venv/bin/python
RUN=${1:?run}; shift
mkdir -p "$EXP/results/step8"
for N in "$@"; do
  LOG=$EXP/results/step8/early_watch_$N.log
  [ -e "$LOG" ] && mv "$LOG" "$LOG.$(stat -c %Y "$LOG")"
  CUDA_VISIBLE_DEVICES="" setsid nohup "$PY" -B "$EXP/scripts/early_watch.py" --run "$RUN" \
    --spec "$EXP/chain/pipeline_site.yaml" --read-it "$N" > "$LOG" 2>&1 < /dev/null &
  echo "early_watch run=$RUN it=$N pid=$! log=$LOG"
done
