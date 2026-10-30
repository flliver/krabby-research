#!/bin/bash
# Construction-site teacher, PF2 add-on (CHARTER 2026-10-29 "PF2 PASS"): ONE Student-Play `--policy-role teacher` row on
# PF2's critic-armed v2 p3a head. PF2's own stage rows run on Omni-Walk-Play, so they never loaded a critic-armed
# checkpoint through the student runner cfg (decision 5's fix). Step 9's paired rows do, so this row confirms that load on
# the GPU while code_sha may still move. PASS = gate_row.sh rc 0 with a complete stamp whose run_meta names the head.
#   setsid nohup bash queue_pf2_splay.sh > $OUT/logs/queue_pf2_splay.log 2>&1 < /dev/null &
# Sentinel last line: "QUEUE_PF2_SPLAY_DONE fail=<n>".
set -u
EXP=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)                      # CAMP
W=$(cd "$EXP/../../../../../.." && pwd)                                     # this worktree's root
E=parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments
PY=/home/nickmagus/krabby/isaac_venv/bin/python
GATE=$EXP/scripts/isaac_gate.sh
OUT=/home/nickmagus/krabby/krabby-research/parkour/outputs/site_teacher
LOGD=$OUT/logs
HEAD=$W/parkour/logs/rsl_rl/crab_hex_omni_teacher/2026-10-29_18-05-28_seed19_X04_p3a_A15pB/model_196.pt
ENVF=$EXP/chain/preflight/PF2/envs/p3a.field_hard.env
MAN=$W/$E/2026-10-07_omni_phase2/scenarios_p2.yaml
export PYTHONPATH=$W/parkour/parkour_tasks:$W/parkour
export PYTHONDONTWRITEBYTECODE=1
unset TP_LEVEL_FILE TP_STRIP_KEYS TP_REC_ARGS TP_ROW_DRY TP_ROW_TIMEOUT KIT_LEVEL_FILE KIT_RUN_DRY KIT_TIMEOUT
DRY=0; [ "${1:-}" = --dry-run ] && DRY=1
mkdir -p "$LOGD"
newlog() { [ -e "$1" ] && mv "$1" "$1.$(stat -c %Y "$1")"; echo "$1"; }
STRIP=$(CUDA_VISIBLE_DEVICES="" "$PY" -I "$EXP/scripts/step6_envs.py" strip-keys) || { echo "QUEUE_PF2_SPLAY_DONE fail=1 (strip keys)"; exit 1; }
echo "QUEUE_PF2_SPLAY start $(date -Is) dry=$DRY head=$HEAD"
if [ "$DRY" = 1 ]; then
  TP_OUT=$OUT/preflight/PF2 TP_STRIP_KEYS="$STRIP" TP_ROW_DRY=1 bash "$W/$E/tools/pipeline/gate_row.sh" \
    T4PF2_p3a_splay "$HEAD" "$ENVF" "$MAN" field_hard__omni 1 --task Isaac-Crab-Hex-Omni-Student-Play-v0 --policy-role teacher
  r=$?
else
  # try 1 (pre-fix) refused at runner construction and Kit then hung to the 5400-s default: cap the check row at 1800 s
  TP_OUT=$OUT/preflight/PF2 TP_STRIP_KEYS="$STRIP" TP_ROW_TIMEOUT=1800 bash "$GATE" "$(newlog "$LOGD/PF2.p3a_splay.gate.log")" bash "$W/$E/tools/pipeline/gate_row.sh" \
    T4PF2_p3a_splay "$HEAD" "$ENVF" "$MAN" field_hard__omni 1 --task Isaac-Crab-Hex-Omni-Student-Play-v0 --policy-role teacher
  r=$?
  tail -1 "$LOGD/PF2.p3a_splay.gate.log"
fi
echo "QPF2S p3a_splay rc=$r"
echo "QUEUE_PF2_SPLAY_DONE fail=$([ "$r" = 0 ] && echo 0 || echo 1)"
