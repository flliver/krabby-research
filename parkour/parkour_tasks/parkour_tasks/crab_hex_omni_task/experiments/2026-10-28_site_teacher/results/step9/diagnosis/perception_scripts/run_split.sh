#!/bin/bash
export CUDA_VISIBLE_DEVICES=""
PY=/home/nickmagus/krabby/isaac_venv/bin/python
SC=/tmp/claude-1000/-home-nickmagus-krabby-krabby-research/f57d7025-4aef-4989-b72c-be2878927e96/scratchpad/b9diag/perception
EXP=/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-10-28_site_teacher
R=/home/nickmagus/krabby/krabby-research/parkour/outputs/site_teacher/rows/lr
NEWCK=/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/logs/rsl_rl/crab_hex_omni_teacher/2026-10-31_09-56-26_seed19_X08_p3b_A15pB/model_28992.pt
TSCK=/home/nickmagus/krabby/krabby-research/parkour/logs/rsl_rl/crab_hex_omni_teacher/2026-10-22_11-14-00_seed19_X08_p3b_A15pB/model_25992.pt
$PY -I $SC/falling_split.py $EXP/results/step9/diagnosis/saliency_split_es1.json $SC/cache \
  "SITE9_new=$NEWCK=$R/SITE9_new/suite__omni/seed001/2026-10-31_22-08-40/site_rec" \
  "SITE9_tstar=$TSCK=$R/SITE9_tstar/suite__omni/seed001/2026-10-31_20-50-48/site_rec" \
  --rows \
  "SITE9_new:trench:site_trench__omni:$R/SITE9_new/site_trench__omni/seed001/2026-10-31_20-16-35/site_rec" \
  "SITE9_tstar:trench:site_trench__omni:$R/SITE9_tstar/site_trench__omni/seed001/2026-10-30_00-41-28/site_rec" \
  "SITE9_new:ledge_down:site_ledge_down__omni:$R/SITE9_new/site_ledge_down__omni/seed001/2026-10-31_21-55-33/site_rec" \
  "SITE9_tstar:ledge_down:site_ledge_down__omni:$R/SITE9_tstar/site_ledge_down__omni/seed001/2026-10-30_00-48-33/site_rec" \
  "SITE9_new:trench:site_trench_d00_03__omni:$R/SITE9_new/site_trench_d00_03__omni/seed001/2026-10-31_23-30-51/site_rec" \
  "SITE9_tstar:trench:site_trench_d00_03__omni:$R/SITE9_tstar/site_trench_d00_03__omni/seed001/2026-10-30_00-49-44/site_rec" \
  "SITE9_new:ledge_down:site_ledge_down_d00_03__omni:$R/SITE9_new/site_ledge_down_d00_03__omni/seed001/2026-10-31_23-38-55/site_rec" \
  "SITE9_tstar:ledge_down:site_ledge_down_d00_03__omni:$R/SITE9_tstar/site_ledge_down_d00_03__omni/seed001/2026-10-30_00-57-32/site_rec" \
  "SITE9_new:trench:site_trench_d03_06__omni:$R/SITE9_new/site_trench_d03_06__omni/seed001/2026-10-31_23-46-46/site_rec" \
  "SITE9_tstar:trench:site_trench_d03_06__omni:$R/SITE9_tstar/site_trench_d03_06__omni/seed001/2026-10-30_00-53-40/site_rec" \
  "SITE9_new:ledge_down:site_ledge_down_d03_06__omni:$R/SITE9_new/site_ledge_down_d03_06__omni/seed001/2026-10-31_23-54-56/site_rec" \
  "SITE9_tstar:ledge_down:site_ledge_down_d03_06__omni:$R/SITE9_tstar/site_ledge_down_d03_06__omni/seed001/2026-10-30_01-01-23/site_rec" \
  > $SC/logs/split.log 2>&1
echo "rc=$?" >> $SC/logs/split.log
