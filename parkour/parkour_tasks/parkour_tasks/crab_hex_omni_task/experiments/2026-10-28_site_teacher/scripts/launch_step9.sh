#!/bin/bash
# Construction-site teacher, step 9: start scripts/queue_step9.sh detached (setsid nohup; survives the session).
#   bash launch_step9.sh [queue_step9.sh args...]      e.g. --block es34, --from LABEL
# Log: OUT/logs/queue_step9.log (es12) or queue_step9_es34.log (--block es34); an existing log is rotated.
# Watch it with scripts/wait_step9.sh (log sentinel, never pgrep).
set -u
EXP=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)                      # CAMP
LOGD=/home/nickmagus/krabby/krabby-research/parkour/outputs/site_teacher/logs
mkdir -p "$LOGD"
LOG=$LOGD/queue_step9.log
case " $* " in *" es34 "*) LOG=$LOGD/queue_step9_es34.log ;; esac
[ -e "$LOG" ] && mv "$LOG" "$LOG.$(stat -c %Y "$LOG")"
setsid nohup bash "$EXP/scripts/queue_step9.sh" "$@" > "$LOG" 2>&1 < /dev/null &
echo "queue_step9 pid=$! log=$LOG args=$*"
