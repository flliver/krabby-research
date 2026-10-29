#!/bin/bash
# Construction-site teacher PLAN_rev1 R5 + R6 (GPU): PILOT-2 and its STOP-1b rows, then the STOP-1b read, one serial
# queue. WRITTEN, NOT RUN: launch it detached and watch the log for the last line, e.g.
#   setsid nohup bash queue_step7b.sh > $OUT/logs/queue_step7b.log 2>&1 < /dev/null &
# Same machinery as queue_step7.sh: every Isaac launch through scripts/isaac_gate.sh (flock + wait while any Isaac
# python runs: one Isaac process at a time), the worktree's code first on PYTHONPATH, launchers (kit_run.sh,
# gate_row.sh, site_row.sh) that unset parent KRABBY_*, cap memory (systemd scope, MemoryMax) and bound wall time with
# SIGTERM only. Binding design: PLAN_rev1 R5 / R6 / "STOP 1b"; queue_r4.sh ran T*'s same ten rows first.
#
#   P2.check   CPU: step6_envs.py check (envs/pilot2.train.env = envs/pilot.train.env + exactly KRABBY_SITE_SLACK_GEOM=
#              corridor, KRABBY_SITE_PROMOTE_RULE=loc, KRABBY_SITE_LADDER=b4) and readout.py --check-lines (the frozen
#              pilot2_lines.json validates; its sha256 is printed for the CHARTER comparison); always runs
#   P2.train   an exact replica of step 7 (queue_step7.sh P.train) on the pilot-2 env: resume T* model_25992, 2000
#              iterations, train.py --task Isaac-Crab-Hex-Omni-Teacher-v0 --headless --num_envs 256 --seed 19
#              --max_iterations 2000 --resume --checkpoint T* --run_name SITE7b_pilot2 (obs v1, F19 DR, payload 0-180 kg,
#              default site mix, the STOP-0 doses; no site DR, no critic group); post-run checks: final model_27991.pt,
#              >= 2000 Iteration time lines, no NaN, the site telemetry incl. A2's count tags, the [KNOB] lines (the
#              three new knobs consumed; the half-width, M1 and critic knobs absent); writes $OUT/pilot2/{ckpt,run}.txt
#   P2 rows    NAME SITE7b_pilot2, the pilot-2 checkpoint, es1, the SAME ten rows, launchers and recorder args as
#              queue_r4.sh: field_hard (gate_row.sh), trench / blockers / ledge_down / the four U2 rows / straddle /
#              ledge_up (site_row.sh --banks)
#   P2.read    CPU: readout.py --stop1b --pilot-run <run dir> --out results/stop1b/stop1b_read.json: every STOP 1b line
#              from pilot2_lines.json, the decision table, one "STOP1B VERDICT" line (rc 0 decided, 2 INCOMPLETE)
# A row whose slot already holds a complete stamp is SKIPPED (one complete stamp per slot). Sentinels "Q7B <label>
# rc=<n>"; last line "QUEUE_STEP7B_DONE fail=<n>".
#   queue_step7b.sh [--from LABEL] [--dry-run] [--list]
set -u
EXP=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)                      # CAMP
W=$(cd "$EXP/../../../../../.." && pwd)                                     # this worktree's root
E=parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments
PY=/home/nickmagus/krabby/isaac_venv/bin/python
GATE=$EXP/scripts/isaac_gate.sh
KIT=$EXP/scripts/kit_run.sh
ENVS6=$EXP/scripts/step6_envs.py
READOUT=$EXP/scripts/readout.py
OUT=/home/nickmagus/krabby/krabby-research/parkour/outputs/site_teacher
ROWS=$OUT/rows
LOGD=$OUT/logs
PIL=$OUT/pilot2
TSTAR=/home/nickmagus/krabby/krabby-research/parkour/logs/rsl_rl/crab_hex_omni_teacher/2026-10-22_11-14-00_seed19_X08_p3b_A15pB/model_25992.pt
TSTAR_ITER=25992
PITS=2000
WANT_IT=$((TSTAR_ITER + PITS - 1))
F19E=$E/2026-10-16_task4_pipeline/F19/envs
P2=$E/2026-10-07_omni_phase2/scenarios_p2.yaml
SITEMAN=$EXP/manifests/scenarios_site.yaml
LOWMAN=$EXP/manifests/scenarios_site_lowband.yaml
SITE_ENV=$EXP/envs/tstar.site_eval.env
PENV=$EXP/envs/pilot2.train.env
LINES=$EXP/pilot2_lines.json
SPLAY=Isaac-Crab-Hex-Omni-Student-Play-v0
TTASK=Isaac-Crab-Hex-Omni-Teacher-v0
PNAME=SITE7b_pilot2
LOWROWS="site_trench_d00_03 site_trench_d03_06 site_ledge_down_d00_03 site_ledge_down_d03_06"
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
ALL="P2.check P2.train P2.field_hard.es1 P2.site_trench.es1 P2.site_blockers.es1 P2.site_ledge_down.es1"
for k in $LOWROWS; do ALL="$ALL P2.$k.es1"; done
ALL="$ALL P2.site_straddle.es1 P2.site_ledge_up.es1 P2.read"
if [ "$LIST" = 1 ]; then printf '%s\n' $ALL; exit 0; fi
if [ -n "$FROM" ]; then case " $ALL " in *" $FROM "*) ;; *) echo "--from '$FROM' is not a label:$ALL"; exit 2 ;; esac; fi
on=0; [ -z "$FROM" ] && on=1
want() { [ "$1" = "$FROM" ] && on=1; [ "$on" = 1 ]; }
fail=0
q7b() { echo "Q7B $1 rc=$2${3:+ $3}"; [ "$2" = 0 ] || fail=$((fail + 1)); }
done_exit() { echo "QUEUE_STEP7B_DONE fail=$fail${1:+ ($1)}"; exit "${2:-0}"; }
[ "$DRY" = 1 ] || mkdir -p "$LOGD" "$ROWS" "$PIL" "$EXP/results/stop1b"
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

# ---- one eval row: LAUNCHER(gate|site) LABEL CKPT ENV_FILE MANIFEST SCENARIO ES [harness args...]  (env REC)
row() {
  local how=$1 label=$2 ck=$3 envf=$4 man=$5 sc=$6 es=$7; shift 7
  local launcher="$W/$E/tools/pipeline/gate_row.sh"
  [ "$how" = site ] && launcher="$EXP/scripts/site_row.sh"
  local have; have=$(stamp_of "$PNAME" "$sc" "$es")
  if [ -n "$have" ]; then
    if [ "$DRY" = 1 ]; then echo "# [$label] NOTE: slot already complete ($have); a real run skips it"
    else q7b "$label" 0 "(slot already complete: $have; skipped)"; return 0; fi
  fi
  local clog=stdout r
  if [ "$DRY" = 1 ]; then
    cpu "$ENVS6" compose --env-file "$envf" --manifest "$man" --scenario "$sc" --strip $STRIP 2>&1 | tail -1; r=${PIPESTATUS[0]}
  else
    clog=$(newlog "$LOGD/$label.compose.log")
    cpu "$ENVS6" compose --env-file "$envf" --manifest "$man" --scenario "$sc" --strip $STRIP > "$clog" 2>&1; r=$?
    tail -1 "$clog" | sed 's/^/  /'
  fi
  if [ "$r" != 0 ]; then q7b "$label" 7 "(composed env refused; $clog)"; return 7; fi
  TP_OUT=$ROWS TP_STRIP_KEYS="$STRIP" TP_REC_ARGS="${REC:-}" TP_ROW_DRY=$DRY gate "$label" bash "$launcher" \
    "$PNAME" "$ck" "$envf" "$man" "$sc" "$es" --task "$SPLAY" --policy-role teacher "$@"
  r=$?
  q7b "$label" "$r" "$([ "$DRY" = 1 ] || echo "stamp=$(stamp_of "$PNAME" "$sc" "$es")")"
  return $r
}

TASK_LINES='KRABBY_SITE_PROMOTE=1 consumed
KRABBY_SITE_CRASH_N=50 consumed
KRABBY_SITE_VOID_W=-1\.0 consumed
KRABBY_SITE_BLOCKER_W=-0\.5 consumed
KRABBY_SITE_SLACK=1 consumed
KRABBY_SITE_SLACK_GEOM=corridor consumed
KRABBY_SITE_PROMOTE_RULE=loc consumed
KRABBY_SITE_LADDER=b4 consumed
KRABBY_PAYLOAD_KG=0:180
KRABBY_FLAT_TERRAIN_FLAT_FRAC=[^ ]+ ignored \(geometry is site'
FORBID="KRABBY_SITE_EDGE_W KRABBY_SITE_IMPACT KRABBY_SITE_SLACK_HALFW KRABBY_MAX_INIT_TERRAIN_LEVEL KRABBY_SITE_CRITIC_OBS KRABBY_OMNI_SCAN_ABLATE KRABBY_OMNI_OBS_LAYOUT KRABBY_SITE_GROUND_COMBINE KRABBY_SITE_FOOT_FRICTION KRABBY_SITE_FOOT_DYN_RATIO KRABBY_SITE_FOOT_RESTITUTION KRABBY_SITE_ACTION_DELAY KRABBY_SITE_PROP_NOISE KRABBY_SITE_ROD_SCALE KRABBY_SITE_CAM_SCALE"
#: the telemetry the STOP-1b read needs (A2's count / metres / blocker-step tags, the levels)
TAGS="site_level/ site_cnt_end/ site_cnt_up/ site_cnt_down/ site_cnt_crossed/ site_cnt_failed/ site_cnt_end_l0/ site_cnt_crash_l0/ site_metres/ site_blk_t4_steps/ site_blk_t4_blocked/"

train_read() {  # LOG T0 -> 0 when the pilot-2 run is complete and as configured; writes $PIL/ckpt.txt, $PIL/run.txt
  local log=$1 t0=$2 bad=0 run d ck n sit nan line v t
  run=""; for d in $(ls -d "$W"/parkour/logs/rsl_rl/*/*_"$PNAME" 2>/dev/null | sort); do
    [ "$(stat -c %Y "$d")" -ge "$t0" ] && run=$d; done
  ck=$(ls "$run"/model_*.pt 2>/dev/null | sort -V | tail -1)
  n=$(grep -c 'Iteration time:' "$log")
  sit=$(grep 'Iteration time:' "$log" | tail -n +3 | awk '{gsub("s","",$3); s+=$3; k++} END {if (k) printf "%.3f", s/k}')
  nan=$(grep -ciE 'loss[^:]*: *nan|: nan$' "$log")
  {
    echo "pilot-2 ($PNAME): run=$run"
    echo "  final checkpoint: $(basename "${ck:-none}") (want model_$WANT_IT.pt)"
    echo "  Iteration time lines: $n (want >= $PITS); s/it mean (its 3+): ${sit:-n/a}"
    echo "  NaN lines: $nan"
    for t in $TAGS; do echo "  telemetry lines base_parkour/$t: $(grep -c "base_parkour/$t" "$log")"; done
    echo "  [KNOB] lines:"; grep -F '[KNOB]' "$log" | sed 's/^.*\[KNOB\]/    [KNOB]/' | sort -u
  } > "$PIL/summary.txt"
  cat "$PIL/summary.txt"
  [ -n "$run" ] || { echo "  FAIL no run dir *_$PNAME newer than the launch"; bad=1; }
  [ "$(basename "${ck:-x}")" = "model_$WANT_IT.pt" ] || { echo "  FAIL final checkpoint is not model_$WANT_IT.pt"; bad=1; }
  [ "$n" -ge "$PITS" ] || { echo "  FAIL $n Iteration time lines (< $PITS)"; bad=1; }
  [ "$nan" = 0 ] || { echo "  FAIL NaN loss lines"; bad=1; }
  for t in $TAGS; do grep -q "base_parkour/$t" "$log" || { echo "  FAIL no base_parkour/$t telemetry"; bad=1; }; done
  while IFS= read -r line; do
    [ -n "$line" ] || continue
    grep -qE "\[KNOB\] $line" "$log" || { echo "  FAIL missing [KNOB] line: $line"; bad=1; }
  done <<< "$TASK_LINES"
  for v in $FORBID; do grep -qE "\[KNOB\] $v=" "$log" && { echo "  FAIL a [KNOB] line for $v (must be off)"; bad=1; }; done
  [ "$bad" = 0 ] && { echo "$ck" > "$PIL/ckpt.txt"; echo "$run" > "$PIL/run.txt"; }
  return $bad
}

echo "QUEUE_STEP7B start $(date -Is) from='${FROM:-}' dry=$DRY out=$OUT"
want P2.check >/dev/null; if :; then   # the CPU audits always run (a --from restart included)
  if [ "$DRY" = 1 ]; then cpu "$ENVS6" check | tail -1; r=${PIPESTATUS[0]}
  else cpu "$ENVS6" check > "$(newlog "$LOGD/P2.check.log")" 2>&1; r=$?; tail -1 "$LOGD/P2.check.log"; fi
  if [ "$r" = 0 ]; then
    cpu "$READOUT" --check-lines --lines "$LINES" 2>&1 | tail -3 | sed 's/^/  /'; r=${PIPESTATUS[0]}
  fi
  q7b P2.check "$r"
  [ "$r" = 0 ] || [ "$DRY" = 1 ] || done_exit "P2.check failed (env audit or the lines file): nothing launched" 1
fi
if want P2.train; then
  t0=$(date +%s)
  KIT_TIMEOUT=10800 KIT_RUN_DRY=$DRY gate P2.train bash "$KIT" "$PENV" "$W/parkour/scripts/rsl_rl/train.py" --task "$TTASK" \
    --headless --num_envs 256 --seed 19 --max_iterations "$PITS" --resume --checkpoint "$TSTAR" --run_name "$PNAME"
  r=$?
  if [ "$DRY" = 1 ]; then echo "# [P2.train] post-run: model_$WANT_IT.pt, >= $PITS iteration lines, no NaN, telemetry tags, [KNOB] lines"; q7b P2.train "$r" "(dry)"
  else
    [ "$r" = 0 ] && { train_read "$LOGD/P2.train.gate.log" "$t0"; r=$?; [ "$r" = 0 ] || r=8; }
    q7b P2.train "$r" "summary=$PIL/summary.txt"; [ "$r" = 0 ] || done_exit "pilot-2 training failed: no row launched" 1
  fi
fi
PCK=$( [ "$DRY" = 1 ] && echo "$TSTAR" || cat "$PIL/ckpt.txt" 2>/dev/null )   # dry: T* stands in (absolute, exists)
[ -n "$PCK" ] || done_exit "no pilot-2 checkpoint ($PIL/ckpt.txt)" 1
want P2.field_hard.es1 && REC="" row gate P2.field_hard.es1 "$PCK" "$W/$F19E/p3b.field_hard.env" "$W/$P2" field_hard__omni 1
want P2.site_trench.es1 && REC=--banks row site P2.site_trench.es1 "$PCK" "$SITE_ENV" "$SITEMAN" site_trench__omni 1
want P2.site_blockers.es1 && REC=--banks row site P2.site_blockers.es1 "$PCK" "$SITE_ENV" "$SITEMAN" site_blockers__omni 1
want P2.site_ledge_down.es1 && REC=--banks row site P2.site_ledge_down.es1 "$PCK" "$SITE_ENV" "$SITEMAN" site_ledge_down__omni 1
for k in $LOWROWS; do
  want "P2.$k.es1" && REC=--banks row site "P2.$k.es1" "$PCK" "$SITE_ENV" "$LOWMAN" "${k}__omni" 1
done
want P2.site_straddle.es1 && REC=--banks row site P2.site_straddle.es1 "$PCK" "$SITE_ENV" "$SITEMAN" site_straddle__omni 1
want P2.site_ledge_up.es1 && REC=--banks row site P2.site_ledge_up.es1 "$PCK" "$SITE_ENV" "$SITEMAN" site_ledge_up__omni 1
if want P2.read; then
  if [ "$DRY" = 1 ]; then echo "# [P2.read] $PY -I $READOUT --stop1b --lines $LINES --pilot-run <run dir> --out $EXP/results/stop1b/stop1b_read.json"; r=0
  else
    cpu "$READOUT" --stop1b --lines "$LINES" --pilot-run "$(cat "$PIL/run.txt")" --out "$EXP/results/stop1b/stop1b_read.json" \
      > "$(newlog "$LOGD/P2.read.log")" 2>&1; r=$?
    grep '^STOP1B VERDICT' "$LOGD/P2.read.log" | sed 's/^/  /'
    [ "$r" = 3 ] && tail -20 "$LOGD/P2.read.log" | sed 's/^/  /'
  fi
  q7b P2.read "$r" "json=$EXP/results/stop1b/stop1b_read.json"
fi
done_exit
