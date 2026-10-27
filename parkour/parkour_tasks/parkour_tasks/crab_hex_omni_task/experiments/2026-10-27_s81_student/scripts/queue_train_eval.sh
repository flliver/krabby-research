#!/bin/bash
# s81 student PLAN steps 4-6, one serial queue (detached; a watcher waits on the last line). Every Isaac launch goes
# through scripts/isaac_gate.sh with the worktree's code first on PYTHONPATH.
#   4. new-rig distill   S81ST_rig   (T* model_25992, envs/s81.distill.env, seed 19, 192 envs, 1009 its)
#   5. zero-depth control S81ST_zero (the same + agent.depth_encoder.zero_depth=true)
#      A distill that dies is rerun ONCE from T* under NAME_r2 (never --resume: AUDIT item 3).
#   6. the evaluation rows, rig and zero interleaved (PLAN step 6): field_hard@1 at +808 / +908 / +1008, field_hard@2
#      at +1008, a repeat field_hard@1 launch at +1008; rig only: suite@1 and holes@1 at +1008; T* holes@1; T*
#      field_hard@2 only when the step-3b anchor was NOT bitwise equal to the saved row (pass --tstar-es2).
# Knob parity is re-checked before the first launch. Sentinels "QT <stage> rc=.."; last line "QUEUE_TRAIN_EVAL_DONE fail=<n>".
#   queue_train_eval.sh [--tstar-es2] [--from STAGE]
set -u
EXP=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
W=$(cd "$EXP/../../../../../.." && pwd)
E=parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments
GATE=$EXP/scripts/isaac_gate.sh
OUT=/home/nickmagus/krabby/krabby-research/parkour/outputs/s81_student
LOGD=$OUT/logs
TSTAR=/home/nickmagus/krabby/krabby-research/parkour/logs/rsl_rl/crab_hex_omni_teacher/2026-10-22_11-14-00_seed19_X08_p3b_A15pB/model_25992.pt
P2MAN=$W/$E/2026-10-07_omni_phase2/scenarios_p2.yaml
SUITEMAN=$W/$E/eval/scenarios_omni.yaml
HOLESMAN=$W/$E/2026-10-26_sen0581_cameras/probe_isaac/manifests/scenarios_s81p8.yaml
SPLAY=Isaac-Crab-Hex-Omni-Student-Play-v0
CATS=stand,fwd,side,back,diag,turn,move_turn
ITERS=1009
export PYTHONPATH=$W/parkour/parkour_tasks:$W/parkour
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$LOGD"
TSTAR_ES2=0; FROM=parity
while [ $# -gt 0 ]; do case "$1" in --tstar-es2) TSTAR_ES2=1; shift ;; --from) FROM=$2; shift 2 ;; *) echo "bad arg $1"; exit 2 ;; esac; done
on=0; fail=0
want() { [ "$1" = "$FROM" ] && on=1; [ "$on" = 1 ]; }

if want parity; then
  ref=$(grep -E '^KRABBY_OMNI_(CAMERA_RIG|S81_[A-Z_]+)=' "$EXP/envs/s81.distill.env" | sort)
  bad=0
  for f in "$EXP"/envs/s81.field_hard.env "$EXP"/envs/s81.suite.env "$EXP"/envs/s81.holes.env; do
    [ "$ref" = "$(grep -E '^KRABBY_OMNI_(CAMERA_RIG|S81_[A-Z_]+)=' "$f" | sort)" ] || { echo "PARITY MISMATCH $f"; bad=1; }
  done
  [ "$(printf '%s\n' "$ref" | grep -c .)" = 9 ] || bad=1
  echo "QT parity rc=$bad"
  [ "$bad" = 0 ] || { echo "QUEUE_TRAIN_EVAL_DONE fail=1 (knob parity)"; exit 1; }
fi

distill() {  # distill NAME [HYDRA...]  -> sets RUN_<NAME> via the run dir; one rerun from T* on failure
  local name=$1; shift
  local try
  for try in "$name" "${name}_r2"; do
    TP_DISTILL_OUT=$OUT/distill bash "$GATE" "$LOGD/$try.gate.log" bash "$W/$E/tools/pipeline/distill.sh" \
      --name "$try" --checkpoint "$TSTAR" --env-file "$EXP/envs/s81.distill.env" --seed 19 --iterations "$ITERS" \
      --num-envs 192 ${1:+-- "$@"}
    local r=$?
    local run; run=$(ls -d "$W"/parkour/logs/rsl_rl/crab_hex_omni_student/*_"$try" 2>/dev/null | sort | tail -1)
    echo "QT distill $try rc=$r run=$run last=$(ls "$run"/model_*.pt 2>/dev/null | sort -V | tail -1 | xargs -r basename)"
    grep -m1 "\[OMNI_STUDENT\]" "$OUT/distill/$try.log" 2>/dev/null | sed 's/^/  /'
    if [ "$r" = 0 ] && [ -f "$run/model_27000.pt" ] && [ -f "$run/model_26800.pt" ] && [ -f "$run/model_26900.pt" ]; then
      echo "$run" > "$LOGD/$name.run"; return 0
    fi
    fail=$((fail + 1))
  done
  return 1
}
want rig && distill S81ST_rig
want zero && distill S81ST_zero agent.depth_encoder.zero_depth=true

row() {  # row NAME CKPT ENV MANIFEST SCENARIO SEED ROLE [extra...]
  local name=$1 ck=$2 envf=$3 man=$4 sc=$5 es=$6 role=$7; shift 7
  TP_OUT=$OUT/eval bash "$GATE" "$LOGD/$name.$sc.$es.gate.log" bash "$W/$E/tools/pipeline/gate_row.sh" "$name" "$ck" \
    "$envf" "$man" "$sc" "$es" --task "$SPLAY" --policy-role "$role" "$@"
  local r=$?; echo "QT row $name $sc es$es rc=$r"; fail=$((fail + (r != 0)))
}
if want eval; then
  RIG=$(cat "$LOGD/S81ST_rig.run" 2>/dev/null); ZERO=$(cat "$LOGD/S81ST_zero.run" 2>/dev/null)
  FH=$EXP/envs/s81.field_hard.env
  for c in 26800 26900 27000; do
    [ -n "$RIG" ] && row "S81ST_rig_c$c" "$RIG/model_$c.pt" "$FH" "$P2MAN" field_hard__omni 1 student
    [ -n "$ZERO" ] && row "S81ST_zero_c$c" "$ZERO/model_$c.pt" "$FH" "$P2MAN" field_hard__omni 1 student
  done
  [ -n "$RIG" ] && row S81ST_rig_c27000 "$RIG/model_27000.pt" "$FH" "$P2MAN" field_hard__omni 2 student
  [ -n "$ZERO" ] && row S81ST_zero_c27000 "$ZERO/model_27000.pt" "$FH" "$P2MAN" field_hard__omni 2 student
  [ -n "$RIG" ] && row S81ST_rig_c27000_rep "$RIG/model_27000.pt" "$FH" "$P2MAN" field_hard__omni 1 student
  [ -n "$ZERO" ] && row S81ST_zero_c27000_rep "$ZERO/model_27000.pt" "$FH" "$P2MAN" field_hard__omni 1 student
  [ -n "$RIG" ] && row S81ST_rig_c27000 "$RIG/model_27000.pt" "$EXP/envs/s81.suite.env" "$SUITEMAN" suite__omni 1 student \
    --trained-categories "$CATS"
  [ -n "$RIG" ] && row S81ST_rig_c27000 "$RIG/model_27000.pt" "$EXP/envs/s81.holes.env" "$HOLESMAN" holes__omni 1 student
  row S81ST_tstar "$TSTAR" "$EXP/envs/s81.holes.env" "$HOLESMAN" holes__omni 1 teacher
  [ "$TSTAR_ES2" = 1 ] && row S81ST_tstar_fh "$TSTAR" "$FH" "$P2MAN" field_hard__omni 2 teacher
fi
echo "QUEUE_TRAIN_EVAL_DONE fail=$fail"
