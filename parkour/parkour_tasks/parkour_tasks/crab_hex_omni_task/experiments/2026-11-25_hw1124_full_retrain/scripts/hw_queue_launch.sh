#!/bin/bash
# hw1124 full retrain, PLAN step 4: start the post-T* chain's ONE queue runner DETACHED (setsid nohup; survives the
# session), the rt_launch.sh shape: the lock probe BEFORE rotating the log, env -u PYTHONPATH, -I -B.
#
#   bash hw_queue_launch.sh CONFIG [hw_queue.py run args...]      e.g.  bash hw_queue_launch.sh .../chain_config.json
#                                                                       bash hw_queue_launch.sh CONFIG --ack S3_g1
#                                                                       bash hw_queue_launch.sh CONFIG control tctl
# ("control tctl" runs hw_queue.py control tctl: the TCTL arm while the queue is held at g1; no decision recorded)
# CONFIG = results/<run>/chain_config.json (hw_queue.py config writes it). Log: <out>/queue/queue.launch.log (rotated
# to .<mtime>); the runner's sentinels (HWQ START|STEP|DONE|DECIDE|STOP|NOTIFY|END) also go to <out>/queue/queue.log.
# Watch the log with a sentinel watcher (grep the log file for "HWQ END" / "HWQ STOP"), NEVER `pgrep -f`: a pattern
# that appears in the watcher's own command line matches the watcher itself (lost 5.4 GPU-h, 2026-09-29).
# NOTE: the pid printed is setsid's (`$!` after `setsid nohup`), not the runner's; the runner records nothing by pid.
# A held stop is resumed only by the parent: `bash hw_queue_launch.sh CONFIG --ack <stop id> [--resolve STAGE=ACTION]`.
# Never rewrite hw_queue.py while a runner is live: edit a copy, stop the queue between stages (touch
# results/<run>/STOP_QUEUE), then relaunch.
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PY=/home/nickmagus/krabby/isaac_venv/bin/python
CFG=${1:?usage: hw_queue_launch.sh CONFIG [run args... | control tctl]}; shift
CMD=run
[ "${1:-}" = "control" ] && { CMD=control; shift; }
case "$CFG" in /*) ;; *) echo "HWQ_LAUNCH refused: CONFIG must be absolute"; exit 2 ;; esac
[ -f "$CFG" ] || { echo "HWQ_LAUNCH refused: no $CFG"; exit 2; }
RES=$(dirname "$CFG")
OUT=$(HWC_CONFIG=$CFG "$PY" -I -B -c "import sys; sys.path.insert(0, '$HERE'); import hw_chain as H; print(H.load_config(required=True)['out']['queue'])") \
  || { echo "HWQ_LAUNCH refused: the chain config does not load"; exit 2; }
mkdir -p "$OUT"
LOCK=$RES/queue.lock
if [ -e "$LOCK" ] && ! flock -n "$LOCK" true; then
  echo "HWQ_LAUNCH refused: another runner holds $LOCK; nothing rotated"; exit 3
fi
LOG=$OUT/queue.launch.log
[ -e "$LOG" ] && mv "$LOG" "$LOG.$(stat -c %Y "$LOG")"
setsid nohup env -u PYTHONPATH HWC_CONFIG="$CFG" PYTHONDONTWRITEBYTECODE=1 "$PY" -I -B "$HERE/hw_queue.py" "$CMD" "$@" \
  > "$LOG" 2>&1 < /dev/null &
echo "HWQ_LAUNCH setsid_pid=$! (setsid's pid, not the runner's) config=$CFG log=$LOG sentinels=$OUT/queue.log cmd=$CMD args=$*"
