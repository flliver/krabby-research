#!/bin/bash
# Construction-site teacher PLAN_rev1 R4: the step-6 class rule after the field_hard neutrality FAIL (CHARTER 2026-10-29
# "R4 neutrality FAIL"). The same rows and method as queue_step6.sh's neutrality stage: T* field_hard es1 through
# gate_row.sh (Student-Play, --policy-role teacher, F19 p3b.field_hard.env, scenarios_p2.yaml), interleaved
#   base1 (CLEAN checkout 2bcc01ae's gate_row.sh), edit2 (this worktree), base2, edit3
# then v0_classes.py (raw-npz bitwise classes) over the saved F19 row, the two bases and the three new-code rows (edit1 =
# R4's SITE9_tstar row). Rule (PLAN step 6 / PLAN_rev1 R4): re-anchor only if the new-code rows match a class a
# same-day base launch is in; otherwise HALT.
#   setsid nohup bash queue_r4_classes.sh > $OUT/logs/queue_r4_classes.log 2>&1 < /dev/null &
# Sentinels "QR4C <label> rc=<n>"; last line "QUEUE_R4_CLASSES_DONE fail=<n>".
set -u
EXP=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)                      # CAMP
W=$(cd "$EXP/../../../../../.." && pwd)                                     # this worktree's root
E=parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments
PY=/home/nickmagus/krabby/isaac_venv/bin/python
GATE=$EXP/scripts/isaac_gate.sh
OUT=/home/nickmagus/krabby/krabby-research/parkour/outputs/site_teacher
ROWS=$OUT/rows
LOGD=$OUT/logs
R4D=$OUT/r4
B=/tmp/claude-1000/-home-nickmagus-krabby-krabby-research/f57d7025-4aef-4989-b72c-be2878927e96/scratchpad/sitebase
BASE_SHA=2bcc01ae
TSTAR=/home/nickmagus/krabby/krabby-research/parkour/logs/rsl_rl/crab_hex_omni_teacher/2026-10-22_11-14-00_seed19_X08_p3b_A15pB/model_25992.pt
SAVED_TSTAR=/home/nickmagus/krabby/krabby-research/parkour/outputs/omni_plan/task4/F19/lr/T4F19_sel_tstar/field_hard__omni/seed001/2026-10-23_16-23-09
CLASSES=$W/$E/2026-10-27_s81_student/scripts/v0_classes.py
F19E=$E/2026-10-16_task4_pipeline/F19/envs
P2=$E/2026-10-07_omni_phase2/scenarios_p2.yaml
SPLAY=Isaac-Crab-Hex-Omni-Student-Play-v0
export PYTHONDONTWRITEBYTECODE=1
unset TP_LEVEL_FILE TP_STRIP_KEYS TP_REC_ARGS TP_ROW_DRY TP_ROW_TIMEOUT KIT_LEVEL_FILE KIT_RUN_DRY KIT_TIMEOUT
fail=0
q() { echo "QR4C $1 rc=$2${3:+ $3}"; [ "$2" = 0 ] || fail=$((fail + 1)); }
newlog() { [ -e "$1" ] && mv "$1" "$1.$(stat -c %Y "$1")"; echo "$1"; }
stamp_of() { local d s=""; for d in $(ls -d "$ROWS/lr/$1/$2/$(printf 'seed%03d' "$3")"/*/ 2>/dev/null | sort); do
  [ -f "$d/tp_row.json" ] && s=${d%/}; done; echo "$s"; }
mkdir -p "$LOGD" "$R4D"
echo "QUEUE_R4_CLASSES start $(date -Is)"
head=$(git -C "$B" rev-parse HEAD 2>/dev/null); dirty=$(git -C "$B" status --porcelain --untracked-files=no -- parkour 2>/dev/null | head -3)
r=0; case "$head" in "$BASE_SHA"*) ;; *) r=2 ;; esac; [ -z "$dirty" ] || r=2
q checkout "$r" "(baseline $B HEAD=${head:-none} changes under parkour/: ${dirty:-none})"
[ "$r" = 0 ] || { echo "QUEUE_R4_CLASSES_DONE fail=$fail (baseline checkout not clean $BASE_SHA)"; exit 1; }
# one row: LABEL CHECKOUT NAME   (the launcher and env file come from that checkout, PYTHONPATH from gate_row.sh's own root)
row() {
  local label=$1 co=$2 name=$3 have
  have=$(stamp_of "$name" field_hard__omni 1)
  if [ -n "$have" ]; then q "$label" 0 "(slot already complete: $have; skipped)"; return 0; fi
  TP_OUT=$ROWS TP_ROW_TIMEOUT=1800 bash "$GATE" "$(newlog "$LOGD/$label.gate.log")" bash "$co/$E/tools/pipeline/gate_row.sh" \
    "$name" "$TSTAR" "$co/$F19E/p3b.field_hard.env" "$co/$P2" field_hard__omni 1 --task "$SPLAY" --policy-role teacher
  r=$?
  q "$label" "$r" "stamp=$(stamp_of "$name" field_hard__omni 1)"
}
row r4c.base1 "$B" SITE9_nbase1
row r4c.edit2 "$W" SITE9_nedit2
row r4c.base2 "$B" SITE9_nbase2
row r4c.edit3 "$W" SITE9_nedit3
b1=$(stamp_of SITE9_nbase1 field_hard__omni 1); b2=$(stamp_of SITE9_nbase2 field_hard__omni 1)
e1=$(stamp_of SITE9_tstar field_hard__omni 1); e2=$(stamp_of SITE9_nedit2 field_hard__omni 1); e3=$(stamp_of SITE9_nedit3 field_hard__omni 1)
if [ -z "$b1" ] || [ -z "$b2" ] || [ -z "$e1" ] || [ -z "$e2" ] || [ -z "$e3" ]; then
  q classes 9 "(a row is missing)"
else
  CUDA_VISIBLE_DEVICES="" "$PY" -I "$CLASSES" --saved "$SAVED_TSTAR" --base "$b1" --base "$b2" --edit "$e1" --edit "$e2" \
    --edit "$e3" --out "$R4D/classes.json" > "$(newlog "$LOGD/r4c.classes.log")" 2>&1
  r=$?; sed 's/^/  /' "$LOGD/r4c.classes.log"
  q classes "$r" "json=$R4D/classes.json"
fi
echo "QUEUE_R4_CLASSES_DONE fail=$fail"
