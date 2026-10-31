#!/bin/bash
# Wait on the step-9 queue log for an event after line FROM (log sentinel only; never pgrep).
#   bash wait_step9.sh LOG FROM [MAX_HOURS]
# Exits (printing the event lines) on: the N.canary sentinel, any "Q9 ... rc=<non-zero>", or the QUEUE_STEP9*_DONE
# line; "WAIT_STEP9 TIMEOUT" after MAX_HOURS (default 8). Last line "WAIT_STEP9 lines=<n>" = the next FROM.
set -u
LOG=${1:?log}; FROM=${2:?from line}; MAXH=${3:-8}
end=$(( $(date +%s) + MAXH * 3600 ))
while :; do
  if [ -f "$LOG" ]; then
    hit=$(tail -n +"$((FROM + 1))" "$LOG" | grep -nE '^Q9 N\.canary |^Q9 [^ ]+ rc=[1-9]|^QUEUE_STEP9(_ES34)?_DONE' | head -20)
    if [ -n "$hit" ]; then
      echo "$hit" | while IFS= read -r l; do echo "WAIT_STEP9 line=$(( FROM + ${l%%:*} )) ${l#*:}"; done
      echo "WAIT_STEP9 lines=$(wc -l < "$LOG")"; exit 0
    fi
  fi
  [ "$(date +%s)" -ge "$end" ] && { echo "WAIT_STEP9 TIMEOUT lines=$( [ -f "$LOG" ] && wc -l < "$LOG" || echo 0)"; exit 0; }
  sleep 60
done
