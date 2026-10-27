#!/bin/bash
# SEN0581 campaign: PLAN steps 8 + 9 on the GPU, one detached serial queue (every Isaac launch inside goes through
# scripts/isaac_gate.sh). Order: the hole row first (checklist 12), the other step-8 rows, then the step-9 floor parts
# (a seed 1, b, c seeds 1 2) and an extra part-(a) seed 2 (doubles the post-trigger fall sample; review note).
# Sentinel lines: "Q8 END rc=..", "Q9 END rc=..", "Q9A2 END rc=..", "QUEUE_P8P9_DONE".
set -u
CAMP=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
bash "$CAMP/probe_isaac/run_rows.sh" --rows "holes suite field_hard hwalkstop hraise"
echo "Q8 END rc=$?"
bash "$CAMP/probe_floor/run_floor.sh" --out "$CAMP/probe_floor/runs/full_$STAMP"
echo "Q9 END rc=$? out=$CAMP/probe_floor/runs/full_$STAMP"
bash "$CAMP/probe_floor/run_floor.sh" --parts a --seed-a 2 --no-read --out "$CAMP/probe_floor/runs/full_${STAMP}_a2"
echo "Q9A2 END rc=$? out=$CAMP/probe_floor/runs/full_${STAMP}_a2"
echo "QUEUE_P8P9_DONE"
