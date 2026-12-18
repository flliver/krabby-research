#!/usr/bin/env bash
# usage: run_fit_round.sh <round_dir>   (designs in <round_dir>/designs; one Kit job at a time)
set -u   # sn3r1 queue: the 4 Kit jobs of one fit round, serial (kit_run.sh refuses a second Isaac job)
W=/home/nickmagus/krabby/krabby-research/.claude/worktrees/mystifying-hermann-9facdb
E=$W/parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-12-09_sn3_real_stand
O=$1; D=$O/designs; R=$E/results/run11_replay
$E/scripts/kit_run.sh 2400 $O/r1207 $E/scripts/sn3_replay.py --combos $D/combos_1207.json --reps ${REPS_1207:-4} --crn --no-downs
$E/scripts/kit_run.sh 1500 $O/b8_2 $E/scripts/sn3_r11_replay.py --robot $R/robot_8b_210915.json --designs $D/designs_k.json
$E/scripts/kit_run.sh 1500 $O/b8_3 $E/scripts/sn3_r11_replay.py --robot $R/robot_8b_212118.json --designs $D/designs_k.json
$E/scripts/kit_run.sh 1500 $O/r11 $E/scripts/sn3_r11_replay.py --robot $R/robot_run11.json --designs $D/designs_k.json
echo "ROUND DONE $O" > $O/ROUND_DONE
