#!/bin/bash
# Construction-site teacher, step 8: block until the next decision-relevant sentinel, print it, exit (a one-shot
# log-sentinel watcher; re-arm after each event). Never uses pgrep (GPU-queue-chaining rule).
#   bash wait_sentinel.sh <run> <from_line> [max_hours]
# Events: queue-log lines after <from_line> matching LIVE|GATE|HALT|PARKED|END|STOPPED|NOTIFY, and any final
# "EARLY_READ it=" line in results/step8/early_watch_*.log not reported before (state file results/step8/.seen_early).
# Prints "WAIT_SENTINEL line=<n> <event>" lines, or "WAIT_SENTINEL TIMEOUT ..." after max_hours (default 5) with the
# last tfevents mtime, so a silent hang is noticed.
set -u
EXP=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
RUN=${1:?run}; FROM=${2:?from_line}; MAXH=${3:-5}
Q=$EXP/chain/$RUN/pipeline_queue.log
SEEN=$EXP/results/step8/.seen_early
touch "$SEEN"
deadline=$(( $(date +%s) + MAXH * 3600 ))
while :; do
  hit=0
  if [ -f "$Q" ]; then
    n=$(wc -l < "$Q")
    if [ "$n" -gt "$FROM" ]; then
      ev=$(tail -n +"$((FROM + 1))" "$Q" | head -n "$((n - FROM))" | grep -nE 'T4PIPE (LIVE|GATE|HALT|PARKED|END|STOPPED|NOTIFY) ')
      if [ -n "$ev" ]; then
        echo "$ev" | while IFS= read -r l; do echo "WAIT_SENTINEL line=$((FROM + ${l%%:*})) ${l#*:}"; done
        echo "WAIT_SENTINEL qlog_lines=$n"
        hit=1
      fi
    fi
  fi
  for f in "$EXP"/results/step8/early_watch_*.log; do
    [ -f "$f" ] || continue
    e=$(grep -m1 '^EARLY_READ it=' "$f" || true)
    if [ -n "$e" ] && ! grep -qxF "$e" "$SEEN"; then echo "$e" >> "$SEEN"; echo "WAIT_SENTINEL $e"; hit=1; fi
  done
  [ "$hit" = 1 ] && exit 0
  if [ "$(date +%s)" -ge "$deadline" ]; then
    last=$(find "$EXP/../../../../../logs/rsl_rl" -name 'events.out.tfevents.*' -newer "$Q" -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -1)
    echo "WAIT_SENTINEL TIMEOUT ${MAXH}h qlog_lines=$(wc -l < "$Q" 2>/dev/null) newest_tfevents=${last:-none}"
    exit 0
  fi
  sleep 30
done
