#!/bin/bash
# s81 student PLAN step 3 (GPU checks), one serial queue; every Isaac launch through scripts/isaac_gate.sh.
#   0. knob parity (CPU): the KRABBY_OMNI_CAMERA_RIG / KRABBY_OMNI_S81_* lines of envs/s81.distill.env and every eval
#      env file are byte-identical (PLAN §3); a mismatch stops the queue before any launch.
#   3a. v0 F19 student replay (c28000, field_light__omni seed 1, the saved 2026-10-23 row's shape), interleaved:
#      base (clean main checkout ab390e6f), edit (this worktree), base, edit; then scripts/v0_classes.py.
#   3b. new-rig distill smoke (20 its, 192 envs, F19 recipe) with an nvidia-smi peak sampler; the frame dump
#      (s81_student_frames.py); the eval path on the smoke checkpoint (one student field_hard@1 row); the T* anchor
#      (T* field_hard@1 on the new-rig env) vs the saved F19 row.
# Sentinels "Q3 <stage> rc=.." per stage; last line "QUEUE_STEP3_DONE fail=<n>".
#   queue_step3.sh [--from STAGE]   (stages: parity base1 edit1 base2 edit2 classes smoke frames evalrow anchor)
set -u
EXP=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
W=$(cd "$EXP/../../../../../.." && pwd)
E=parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments
B=/tmp/claude-1000/-home-nickmagus-krabby-krabby-research/f57d7025-4aef-4989-b72c-be2878927e96/scratchpad/v0base
PY=/home/nickmagus/krabby/isaac_venv/bin/python
GATE=$EXP/scripts/isaac_gate.sh
OUT=/home/nickmagus/krabby/krabby-research/parkour/outputs/s81_student
LOGD=$OUT/logs
F19CK=/home/nickmagus/krabby/krabby-research/parkour/logs/rsl_rl/crab_hex_omni_student/2026-10-22_23-41-17_T4F19_st_a2/model_28000.pt
SAVED_V0=/home/nickmagus/krabby/krabby-research/parkour/outputs/omni_plan/task4/F19/lr/T4F19_sel_c28000/field_light__omni/seed001/2026-10-23_17-01-31
TSTAR=/home/nickmagus/krabby/krabby-research/parkour/logs/rsl_rl/crab_hex_omni_teacher/2026-10-22_11-14-00_seed19_X08_p3b_A15pB/model_25992.pt
SAVED_TSTAR=/home/nickmagus/krabby/krabby-research/parkour/outputs/omni_plan/task4/F19/lr/T4F19_sel_tstar/field_hard__omni/seed001/2026-10-23_16-23-09
P2MAN=$W/$E/2026-10-07_omni_phase2/scenarios_p2.yaml
SPLAY=Isaac-Crab-Hex-Omni-Student-Play-v0
# the worktree's code first (the venv's editable installs point at the main checkout; distill.sh adds none)
export PYTHONPATH=$W/parkour/parkour_tasks:$W/parkour
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$LOGD"
FROM=${2:-parity}; [ "${1:-}" = --from ] || FROM=parity
STAGES="parity base1 edit1 base2 edit2 classes smoke frames evalrow anchor"
on=0; fail=0
want() { [ "$1" = "$FROM" ] && on=1; [ "$on" = 1 ]; }
stamp_of() { ls -d "$1"/*/ 2>/dev/null | sort | tail -1 | sed 's#/$##'; }
# PLAN §3 import check. line_ok LOG ROOT: the [OMNI_STUDENT] line's step_module AND parkour_isaaclab (a loaded
# submodule's file) both under ROOT. meta_ok STAMP ROOT: the harness's run_meta student.module under ROOT (the clean
# baseline's code predates the [OMNI_STUDENT] line). Each prints one line; non-zero = fail.
line_ok() {
  local line sm pk
  line=$(grep -m1 "\[OMNI_STUDENT\]" "$1" 2>/dev/null) || { echo "  PATHS FAIL: no [OMNI_STUDENT] line in $1"; return 1; }
  sm=$(printf '%s\n' "$line" | sed -n 's/.*step_module=\([^ ]*\).*/\1/p')
  pk=$(printf '%s\n' "$line" | sed -n 's/.*parkour_isaaclab=\([^ ]*\).*/\1/p')
  case "$sm" in "$2"/*) ;; *) echo "  PATHS FAIL: step_module=$sm not under $2"; return 1 ;; esac
  case "$pk" in "$2"/*) ;; *) echo "  PATHS FAIL: parkour_isaaclab=$pk not under $2"; return 1 ;; esac
  echo "  PATHS ok: $sm | $pk"
}
meta_ok() {
  local m
  m=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]+'/run_meta.json'))['student']['module'])" "$1" 2>/dev/null)
  case "$m" in "$2"/*) echo "  META ok: $m" ;; *) echo "  META FAIL: student.module=$m not under $2"; return 1 ;; esac
}

if want parity; then
  ref=$(grep -E '^KRABBY_OMNI_(CAMERA_RIG|S81_[A-Z_]+)=' "$EXP/envs/s81.distill.env" | sort)
  bad=0
  for f in "$EXP"/envs/s81.field_hard.env "$EXP"/envs/s81.suite.env "$EXP"/envs/s81.holes.env; do
    got=$(grep -E '^KRABBY_OMNI_(CAMERA_RIG|S81_[A-Z_]+)=' "$f" | sort)
    [ "$ref" = "$got" ] || { echo "PARITY MISMATCH $f"; bad=1; }
  done
  [ "$(printf '%s\n' "$ref" | grep -c .)" = 9 ] || { echo "PARITY: distill file has $(printf '%s\n' "$ref" | grep -c .) rig lines, expected 9"; bad=1; }
  echo "Q3 parity rc=$bad"
  [ "$bad" = 0 ] || { echo "QUEUE_STEP3_DONE fail=1 (knob parity)"; exit 1; }
fi

v0row() {  # v0row NAME CHECKOUT_ROOT
  TP_OUT=$OUT/v0replay bash "$GATE" "$LOGD/$1.gate.log" bash "$2/$E/tools/pipeline/gate_row.sh" "$1" "$F19CK" \
    "$2/$E/2026-10-16_task4_pipeline/F19/envs/p3b.field_light.env" "$2/$E/2026-10-07_omni_phase2/scenarios_p2.yaml" \
    field_light__omni 1 --task "$SPLAY" --policy-role student
  local r=$?; echo "Q3 $1 rc=$r"; fail=$((fail + (r != 0)))
}
want base1 && v0row S81ST_v0_base1 "$B"
want edit1 && v0row S81ST_v0_edit1 "$W"
want base2 && v0row S81ST_v0_base2 "$B"
want edit2 && v0row S81ST_v0_edit2 "$W"
if want classes; then
  V=$OUT/v0replay/lr
  "$PY" -I "$EXP/scripts/v0_classes.py" --saved "$SAVED_V0" \
    --base "$(stamp_of "$V/S81ST_v0_base1/field_light__omni/seed001")" --base "$(stamp_of "$V/S81ST_v0_base2/field_light__omni/seed001")" \
    --edit "$(stamp_of "$V/S81ST_v0_edit1/field_light__omni/seed001")" --edit "$(stamp_of "$V/S81ST_v0_edit2/field_light__omni/seed001")" \
    --out "$OUT/v0replay/classes.json" > "$LOGD/v0_classes.log" 2>&1
  r=$?; tail -1 "$LOGD/v0_classes.log"; echo "Q3 classes rc=$r"; fail=$((fail + (r != 0)))
  for n in base1 base2; do meta_ok "$(stamp_of "$V/S81ST_v0_$n/field_light__omni/seed001")" "$B" || fail=$((fail + 1)); done
  for n in edit1 edit2; do
    meta_ok "$(stamp_of "$V/S81ST_v0_$n/field_light__omni/seed001")" "$W" || fail=$((fail + 1))
    line_ok "$V/S81ST_v0_$n.field_light__omni.seed001.log" "$W" || fail=$((fail + 1))
  done
fi

if want smoke; then
  ( peak=0; while :; do m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)
      [ -n "$m" ] && [ "$m" -gt "$peak" ] && { peak=$m; echo "$peak" > "$LOGD/smoke.gpu_peak_mib"; }; sleep 2; done ) &
  SAMPLER=$!
  TP_DISTILL_OUT=$OUT/distill bash "$GATE" "$LOGD/smoke.gate.log" bash "$W/$E/tools/pipeline/distill.sh" \
    --name S81ST_smoke --checkpoint "$TSTAR" --env-file "$EXP/envs/s81.distill.env" --seed 19 --iterations 20 --num-envs 192
  r=$?; kill "$SAMPLER" 2>/dev/null; wait "$SAMPLER" 2>/dev/null
  echo "Q3 smoke rc=$r gpu_peak_mib=$(cat "$LOGD/smoke.gpu_peak_mib" 2>/dev/null)"; fail=$((fail + (r != 0)))
  SL=$OUT/distill/S81ST_smoke.log
  line_ok "$SL" "$W" || fail=$((fail + 1))
  grep -m1 "\[S81\]" "$SL"
  grep -E "Iteration time" "$SL" | tail -n +3 | awk '{s+=$3; n++} END {if (n) printf "  smoke s/it mean (its 3+): %.2f over %d\n", s/n, n}'
  echo "  nan lines: $(grep -ciE 'loss[^:]*: *nan|: nan$' "$SL")"
fi
SMOKE_RUN=$(ls -d "$W"/parkour/logs/rsl_rl/crab_hex_omni_student/*_S81ST_smoke 2>/dev/null | sort | tail -1)
SMOKE_CK=$(ls "$SMOKE_RUN"/model_*.pt 2>/dev/null | sort -V | tail -1)

if want frames; then
  bash "$EXP/scripts/run_frames.sh" "$OUT/frames" "$EXP/envs/s81.field_hard.env"
  r=$?; echo "Q3 frames rc=$r"; fail=$((fail + (r != 0)))
fi

if want evalrow; then
  if [ -z "$SMOKE_CK" ]; then echo "Q3 evalrow rc=2 (no smoke checkpoint under $SMOKE_RUN)"; fail=$((fail + 1))
  else
    TP_OUT=$OUT/step3 bash "$GATE" "$LOGD/evalrow.gate.log" bash "$W/$E/tools/pipeline/gate_row.sh" S81ST_smoke_fh "$SMOKE_CK" \
      "$EXP/envs/s81.field_hard.env" "$P2MAN" field_hard__omni 1 --task "$SPLAY" --policy-role student
    r=$?; echo "Q3 evalrow rc=$r ck=$SMOKE_CK"; fail=$((fail + (r != 0)))
    line_ok "$OUT/step3/lr/S81ST_smoke_fh.field_hard__omni.seed001.log" "$W" || fail=$((fail + 1))
  fi
fi

if want anchor; then
  TP_OUT=$OUT/step3 bash "$GATE" "$LOGD/anchor.gate.log" bash "$W/$E/tools/pipeline/gate_row.sh" S81ST_tstar_fh "$TSTAR" \
    "$EXP/envs/s81.field_hard.env" "$P2MAN" field_hard__omni 1 --task "$SPLAY" --policy-role teacher
  r=$?; echo "Q3 anchor rc=$r"; fail=$((fail + (r != 0)))
  A=$(stamp_of "$OUT/step3/lr/S81ST_tstar_fh/field_hard__omni/seed001")
  if [ -n "$A" ]; then
    "$PY" -I $EXP/scripts/cmp_raw.py \
      "$SAVED_TSTAR" "$A" > "$LOGD/anchor_cmp.log" 2>&1
    echo "  anchor vs saved T* row: $(tail -1 "$LOGD/anchor_cmp.log")"
  fi
fi
echo "QUEUE_STEP3_DONE fail=$fail"
