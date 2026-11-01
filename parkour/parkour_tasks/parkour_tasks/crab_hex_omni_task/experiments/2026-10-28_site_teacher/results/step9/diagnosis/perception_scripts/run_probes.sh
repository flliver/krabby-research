#!/bin/bash
# report-only probes on the shallow d00_03 es1 banks, both teachers (CPU only)
export CUDA_VISIBLE_DEVICES=""
PY=/home/nickmagus/krabby/isaac_venv/bin/python
EXP=/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-10-28_site_teacher
OUT=$EXP/results/step9/diagnosis
LOG=/tmp/claude-1000/-home-nickmagus-krabby-krabby-research/f57d7025-4aef-4989-b72c-be2878927e96/scratchpad/b9diag/perception/logs
mkdir -p "$LOG"
ROWS=/home/nickmagus/krabby/krabby-research/parkour/outputs/site_teacher/rows/lr
NEWCK=/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/logs/rsl_rl/crab_hex_omni_teacher/2026-10-31_09-56-26_seed19_X08_p3b_A15pB/model_28992.pt
TSCK=/home/nickmagus/krabby/krabby-research/parkour/logs/rsl_rl/crab_hex_omni_teacher/2026-10-22_11-14-00_seed19_X08_p3b_A15pB/model_25992.pt
NEWSUITE=$ROWS/SITE9_new/suite__omni/seed001/2026-10-31_22-08-40/site_rec
TSSUITE=$ROWS/SITE9_tstar/suite__omni/seed001/2026-10-31_20-50-48/site_rec
run() {  # name ckpt bank kind ref scen
  local t0=$(date +%s)
  $PY -I $EXP/scripts/probes.py --ckpt "$2" --bank-dir "$3" --kind "$4" --ref-bank-dir "$5" --ig --out "$OUT/probes_$1.$6.es1.json" > "$LOG/$1.$6.log" 2>&1
  local rc=$?
  echo "$1 $6 rc=$rc secs=$(( $(date +%s) - t0 ))" >> "$LOG/summary.txt"
  grep '^PROBES' "$LOG/$1.$6.log" >> "$LOG/summary.txt"
}
run SITE9_new "$NEWCK" $ROWS/SITE9_new/site_trench_d00_03__omni/seed001/2026-10-31_23-30-51/site_rec trench "$NEWSUITE" site_trench_d00_03__omni
run SITE9_tstar "$TSCK" $ROWS/SITE9_tstar/site_trench_d00_03__omni/seed001/2026-10-30_00-49-44/site_rec trench "$TSSUITE" site_trench_d00_03__omni
run SITE9_new "$NEWCK" $ROWS/SITE9_new/site_ledge_down_d00_03__omni/seed001/2026-10-31_23-38-55/site_rec ledge_down "$NEWSUITE" site_ledge_down_d00_03__omni
run SITE9_tstar "$TSCK" $ROWS/SITE9_tstar/site_ledge_down_d00_03__omni/seed001/2026-10-30_00-57-32/site_rec ledge_down "$TSSUITE" site_ledge_down_d00_03__omni
echo ALLDONE >> "$LOG/summary.txt"
