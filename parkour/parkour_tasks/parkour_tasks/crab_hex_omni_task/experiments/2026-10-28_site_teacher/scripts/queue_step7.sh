#!/bin/bash
# Construction-site teacher PLAN step 7 (GPU): the PILOT and the STOP-1 rows, one serial queue (detached; a watcher waits
# on the last line). Same machinery as queue_step6.sh: every Isaac launch through scripts/isaac_gate.sh (flock + wait
# while any Isaac python runs), the worktree's code first on PYTHONPATH, launchers that unset parent KRABBY_*, cap
# memory and bound wall time with SIGTERM only. Binding design: PLAN step 7; CHARTER 2026-10-29 "STOP 0" + "step 7".
#
#   P.check   CPU: step6_envs.py check (envs/pilot.train.env = F19 p3b.distill.env + GEOM site + the STOP-0 task doses)
#   P.train   resume T* model_25992, 2000 iterations, train.py --task Isaac-Crab-Hex-Omni-Teacher-v0 --headless
#             --num_envs 256 --seed 19 --max_iterations 2000 --resume --checkpoint T* --run_name SITE7_pilot (cwd
#             parkour/); post-run checks as the smokes (final model_27991.pt, >= 2000 Iteration time lines, no NaN, site
#             telemetry, the [KNOB] lines); the checkpoint path is written to $OUT/pilot/ckpt.txt
#   P rows    NAME SITE7_pilot, the pilot checkpoint, T*'s launchers and recorder args per env seed (CHARTER like-for-like
#             rule; readout's pairing check makes anything else INVALID): primaries site_trench / site_ledge_down es1
#             (site_row.sh --banks) and es2 (site_row.sh); their _flat twins es1-2 (site_row.sh); field_hard es1-2
#             (gate_row.sh, scenarios_p2.yaml); site_blockers es1 (site_row.sh --banks); suite es1 (site_row.sh --banks:
#             the pilot's own gate-d reference bank)
#   P.probes  CPU: probes.py on the pilot's es1 primary banks vs its own suite es1 bank -> results/probes/SITE7_pilot.*
#   P.read    CPU: readout.py --stop1 --pilot-run <run dir> --out results/stop1/stop1_read.json
# A row whose slot already holds a complete stamp is SKIPPED (one complete stamp per slot). Sentinels "Q7 <label> rc=<n>";
# last line "QUEUE_STEP7_DONE fail=<n>".
#   queue_step7.sh [--from LABEL] [--dry-run] [--list]
set -u
EXP=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)                      # CAMP
W=$(cd "$EXP/../../../../../.." && pwd)                                     # this worktree's root
E=parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments
PY=/home/nickmagus/krabby/isaac_venv/bin/python
GATE=$EXP/scripts/isaac_gate.sh
KIT=$EXP/scripts/kit_run.sh
ENVS6=$EXP/scripts/step6_envs.py
OUT=/home/nickmagus/krabby/krabby-research/parkour/outputs/site_teacher
ROWS=$OUT/rows
LOGD=$OUT/logs
PIL=$OUT/pilot
TSTAR=/home/nickmagus/krabby/krabby-research/parkour/logs/rsl_rl/crab_hex_omni_teacher/2026-10-22_11-14-00_seed19_X08_p3b_A15pB/model_25992.pt
TSTAR_ITER=25992
PITS=2000
WANT_IT=$((TSTAR_ITER + PITS - 1))
F19E=$E/2026-10-16_task4_pipeline/F19/envs
P2=$E/2026-10-07_omni_phase2/scenarios_p2.yaml
SUITEMAN=$W/$E/eval/scenarios_omni.yaml
SITEMAN=$EXP/manifests/scenarios_site.yaml
SITE_ENV=$EXP/envs/tstar.site_eval.env
PENV=$EXP/envs/pilot.train.env
SPLAY=Isaac-Crab-Hex-Omni-Student-Play-v0
TTASK=Isaac-Crab-Hex-Omni-Teacher-v0
CATS=stand,fwd,side,back,diag,turn,move_turn
PNAME=SITE7_pilot
PRIM="trench ledge_down"
export PYTHONPATH=$W/parkour/parkour_tasks:$W/parkour
export PYTHONDONTWRITEBYTECODE=1
unset TP_LEVEL_FILE TP_STRIP_KEYS TP_REC_ARGS TP_ROW_DRY TP_ROW_TIMEOUT KIT_LEVEL_FILE KIT_RUN_DRY KIT_TIMEOUT

FROM=""; DRY=0; LIST=0
while [ $# -gt 0 ]; do
  case "$1" in
    --from) FROM=${2:-}; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    --list) LIST=1; shift ;;
    *) echo "bad option $1"; exit 2 ;;
  esac
done
ALL="P.check P.train"
for k in $PRIM; do ALL="$ALL P.site_$k.es1 P.site_$k.es2 P.site_${k}_flat.es1 P.site_${k}_flat.es2"; done
ALL="$ALL P.field_hard.es1 P.field_hard.es2 P.site_blockers.es1 P.suite.es1 P.probes P.read"
if [ "$LIST" = 1 ]; then printf '%s\n' $ALL; exit 0; fi
if [ -n "$FROM" ]; then case " $ALL " in *" $FROM "*) ;; *) echo "--from '$FROM' is not a label:$ALL"; exit 2 ;; esac; fi
on=0; [ -z "$FROM" ] && on=1
want() { [ "$1" = "$FROM" ] && on=1; [ "$on" = 1 ]; }
fail=0
q7() { echo "Q7 $1 rc=$2${3:+ $3}"; [ "$2" = 0 ] || fail=$((fail + 1)); }
done_exit() { echo "QUEUE_STEP7_DONE fail=$fail${1:+ ($1)}"; exit "${2:-0}"; }
[ "$DRY" = 1 ] || mkdir -p "$LOGD" "$ROWS" "$PIL" "$EXP/results/probes" "$EXP/results/stop1"
newlog() { [ -e "$1" ] && mv "$1" "$1.$(stat -c %Y "$1")"; echo "$1"; }
gate() {
  local label=$1; shift
  if [ "$DRY" = 1 ]; then
    echo "# [$label] ${TP_OUT:+TP_OUT=$TP_OUT }${TP_STRIP_KEYS:+TP_STRIP_KEYS=($(echo $TP_STRIP_KEYS | wc -w) keys) }${TP_REC_ARGS:+TP_REC_ARGS=$TP_REC_ARGS }$*"
    "$@"; return $?
  fi
  bash "$GATE" "$(newlog "$LOGD/$label.gate.log")" "$@"
}
cpu() { CUDA_VISIBLE_DEVICES="" "$PY" -I "$@"; }
STRIP=$(cpu "$ENVS6" strip-keys) || { echo "cannot read site_keys.eval_strip_keys()"; exit 1; }
stamp_of() { local d s=""; for d in $(ls -d "$ROWS/lr/$1/$2/$(printf 'seed%03d' "$3")"/*/ 2>/dev/null | sort); do
  [ -f "$d/tp_row.json" ] && s=${d%/}; done; echo "$s"; }

# ---- one eval row: LAUNCHER(gate|site) LABEL NAME CKPT ENV_FILE MANIFEST SCENARIO ES [harness args...]  (env REC, STRIPK)
row() {
  local how=$1 label=$2 name=$3 ck=$4 envf=$5 man=$6 sc=$7 es=$8; shift 8
  local launcher="$W/$E/tools/pipeline/gate_row.sh"
  [ "$how" = site ] && launcher="$EXP/scripts/site_row.sh"
  local have; have=$(stamp_of "$name" "$sc" "$es")
  if [ -n "$have" ]; then
    if [ "$DRY" = 1 ]; then echo "# [$label] NOTE: slot already complete ($have); a real run skips it"
    else q7 "$label" 0 "(slot already complete: $have; skipped)"; return 0; fi
  fi
  local clog=stdout r
  if [ "$DRY" = 1 ]; then
    cpu "$ENVS6" compose --env-file "$envf" --manifest "$man" --scenario "$sc" --strip ${STRIPK:-} 2>&1 | tail -1; r=${PIPESTATUS[0]}
  else
    clog=$(newlog "$LOGD/$label.compose.log")
    cpu "$ENVS6" compose --env-file "$envf" --manifest "$man" --scenario "$sc" --strip ${STRIPK:-} > "$clog" 2>&1; r=$?
    tail -1 "$clog" | sed 's/^/  /'
  fi
  if [ "$r" != 0 ]; then q7 "$label" 7 "(composed env refused; $clog)"; return 7; fi
  TP_OUT=$ROWS TP_STRIP_KEYS="${STRIPK:-}" TP_REC_ARGS="${REC:-}" TP_ROW_DRY=$DRY gate "$label" bash "$launcher" \
    "$name" "$ck" "$envf" "$man" "$sc" "$es" --task "$SPLAY" --policy-role teacher "$@"
  r=$?
  q7 "$label" "$r" "$([ "$DRY" = 1 ] || echo "stamp=$(stamp_of "$name" "$sc" "$es")")"
  return $r
}

TASK_LINES='KRABBY_SITE_PROMOTE=1 consumed
KRABBY_SITE_CRASH_N=50 consumed
KRABBY_SITE_VOID_W=-1\.0 consumed
KRABBY_SITE_BLOCKER_W=-0\.5 consumed
KRABBY_SITE_SLACK=1 consumed
KRABBY_PAYLOAD_KG=0:180
KRABBY_FLAT_TERRAIN_FLAT_FRAC=[^ ]+ ignored \(geometry is site'
FORBID="KRABBY_SITE_EDGE_W KRABBY_SITE_IMPACT KRABBY_OMNI_SCAN_ABLATE KRABBY_OMNI_OBS_LAYOUT KRABBY_SITE_GROUND_COMBINE KRABBY_SITE_FOOT_FRICTION KRABBY_SITE_FOOT_DYN_RATIO KRABBY_SITE_FOOT_RESTITUTION KRABBY_SITE_ACTION_DELAY KRABBY_SITE_PROP_NOISE KRABBY_SITE_ROD_SCALE KRABBY_SITE_CAM_SCALE"

train_read() {  # LOG T0 -> 0 when the pilot run is complete and as configured; writes $PIL/ckpt.txt, $PIL/run.txt
  local log=$1 t0=$2 bad=0 run d ck n sit nan line v
  run=""; for d in $(ls -d "$W"/parkour/logs/rsl_rl/*/*_"$PNAME" 2>/dev/null | sort); do
    [ "$(stat -c %Y "$d")" -ge "$t0" ] && run=$d; done
  ck=$(ls "$run"/model_*.pt 2>/dev/null | sort -V | tail -1)
  n=$(grep -c 'Iteration time:' "$log")
  sit=$(grep 'Iteration time:' "$log" | tail -n +3 | awk '{gsub("s","",$3); s+=$3; k++} END {if (k) printf "%.3f", s/k}')
  nan=$(grep -ciE 'loss[^:]*: *nan|: nan$' "$log")
  {
    echo "pilot ($PNAME): run=$run"
    echo "  final checkpoint: $(basename "${ck:-none}") (want model_$WANT_IT.pt)"
    echo "  Iteration time lines: $n (want >= $PITS); s/it mean (its 3+): ${sit:-n/a}"
    echo "  NaN lines: $nan"
    echo "  site telemetry lines: $(grep -c 'base_parkour/site_level/' "$log")"
    echo "  [KNOB] lines:"; grep -F '[KNOB]' "$log" | sed 's/^.*\[KNOB\]/    [KNOB]/' | sort -u
  } > "$PIL/summary.txt"
  cat "$PIL/summary.txt"
  [ -n "$run" ] || { echo "  FAIL no run dir *_$PNAME newer than the launch"; bad=1; }
  [ "$(basename "${ck:-x}")" = "model_$WANT_IT.pt" ] || { echo "  FAIL final checkpoint is not model_$WANT_IT.pt"; bad=1; }
  [ "$n" -ge "$PITS" ] || { echo "  FAIL $n Iteration time lines (< $PITS)"; bad=1; }
  [ "$nan" = 0 ] || { echo "  FAIL NaN loss lines"; bad=1; }
  grep -q 'base_parkour/site_level/' "$log" || { echo "  FAIL no site_level telemetry"; bad=1; }
  while IFS= read -r line; do
    [ -n "$line" ] || continue
    grep -qE "\[KNOB\] $line" "$log" || { echo "  FAIL missing [KNOB] line: $line"; bad=1; }
  done <<< "$TASK_LINES"
  for v in $FORBID; do grep -qE "\[KNOB\] $v=" "$log" && { echo "  FAIL a [KNOB] line for $v (must be off)"; bad=1; }; done
  [ "$bad" = 0 ] && { echo "$ck" > "$PIL/ckpt.txt"; echo "$run" > "$PIL/run.txt"; }
  return $bad
}

echo "QUEUE_STEP7 start $(date -Is) from='${FROM:-}' dry=$DRY out=$OUT"
want P.check >/dev/null; if :; then   # the CPU audit always runs (a --from restart included)
  if [ "$DRY" = 1 ]; then cpu "$ENVS6" check | tail -1; r=${PIPESTATUS[0]}
  else cpu "$ENVS6" check > "$(newlog "$LOGD/P.check.log")" 2>&1; r=$?; tail -1 "$LOGD/P.check.log"; fi
  q7 P.check "$r"; [ "$r" = 0 ] || done_exit "P.check failed: nothing launched" 1
fi
if want P.train; then
  t0=$(date +%s)
  KIT_TIMEOUT=10800 KIT_RUN_DRY=$DRY gate P.train bash "$KIT" "$PENV" "$W/parkour/scripts/rsl_rl/train.py" --task "$TTASK" \
    --headless --num_envs 256 --seed 19 --max_iterations "$PITS" --resume --checkpoint "$TSTAR" --run_name "$PNAME"
  r=$?
  if [ "$DRY" = 1 ]; then echo "# [P.train] post-run: model_$WANT_IT.pt, >= $PITS iteration lines, no NaN, [KNOB] lines"; q7 P.train "$r" "(dry)"
  else
    [ "$r" = 0 ] && { train_read "$LOGD/P.train.gate.log" "$t0"; r=$?; [ "$r" = 0 ] || r=8; }
    q7 P.train "$r" "summary=$PIL/summary.txt"; [ "$r" = 0 ] || done_exit "pilot training failed: no row launched" 1
  fi
fi
PCK=$( [ "$DRY" = 1 ] && echo "$TSTAR" || cat "$PIL/ckpt.txt" 2>/dev/null )   # dry: T* stands in (absolute, exists)
[ -n "$PCK" ] || done_exit "no pilot checkpoint ($PIL/ckpt.txt)" 1
for k in $PRIM; do
  sc=site_${k}__omni
  want "P.site_$k.es1" && STRIPK=$STRIP REC=--banks row site "P.site_$k.es1" "$PNAME" "$PCK" "$SITE_ENV" "$SITEMAN" "$sc" 1
  want "P.site_$k.es2" && STRIPK=$STRIP REC="" row site "P.site_$k.es2" "$PNAME" "$PCK" "$SITE_ENV" "$SITEMAN" "$sc" 2
  for es in 1 2; do
    want "P.site_${k}_flat.es$es" && STRIPK=$STRIP REC="" row site "P.site_${k}_flat.es$es" "$PNAME" "$PCK" "$SITE_ENV" \
      "$SITEMAN" "${sc}_flat" "$es"
  done
done
for es in 1 2; do
  want "P.field_hard.es$es" && STRIPK=$STRIP row gate "P.field_hard.es$es" "$PNAME" "$PCK" "$W/$F19E/p3b.field_hard.env" \
    "$W/$P2" field_hard__omni "$es"
done
want P.site_blockers.es1 && STRIPK=$STRIP REC=--banks row site P.site_blockers.es1 "$PNAME" "$PCK" "$SITE_ENV" "$SITEMAN" \
  site_blockers__omni 1
want P.suite.es1 && STRIPK=$STRIP REC=--banks row site P.suite.es1 "$PNAME" "$PCK" "$W/$F19E/p3b.env" "$SUITEMAN" suite__omni 1 \
  --trained-categories "$CATS"
if want P.probes; then
  r=0
  for k in $PRIM; do
    sc=site_${k}__omni
    if [ "$DRY" = 1 ]; then echo "# [P.probes] $PY -I $EXP/scripts/probes.py --ckpt $PCK --bank-dir <$PNAME $sc es1>/site_rec --kind $k --ref-bank-dir <$PNAME suite es1>/site_rec --ig --out $EXP/results/probes/$PNAME.$sc.es1.json"
    else
      cpu "$EXP/scripts/probes.py" --ckpt "$PCK" --bank-dir "$(stamp_of "$PNAME" "$sc" 1)/site_rec" --kind "$k" \
        --ref-bank-dir "$(stamp_of "$PNAME" suite__omni 1)/site_rec" --ig --out "$EXP/results/probes/$PNAME.$sc.es1.json" \
        > "$(newlog "$LOGD/P.probes.$k.log")" 2>&1 || r=$?
      grep '^PROBES' "$LOGD/P.probes.$k.log" | sed 's/^/  /'
    fi
  done
  q7 P.probes "$r"
fi
if want P.read; then
  if [ "$DRY" = 1 ]; then echo "# [P.read] $PY -I $EXP/scripts/readout.py --stop1 --pilot-run <run dir> --out $EXP/results/stop1/stop1_read.json"; r=0
  else
    cpu "$EXP/scripts/readout.py" --stop1 --pilot-run "$(cat "$PIL/run.txt")" --out "$EXP/results/stop1/stop1_read.json" \
      > "$(newlog "$LOGD/P.read.log")" 2>&1; r=$?
    tail -40 "$LOGD/P.read.log" | sed 's/^/  /'
  fi
  q7 P.read "$r" "json=$EXP/results/stop1/stop1_read.json"
fi
done_exit
