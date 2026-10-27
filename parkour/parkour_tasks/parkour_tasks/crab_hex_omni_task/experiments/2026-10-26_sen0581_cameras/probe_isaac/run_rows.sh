#!/bin/bash
# SEN0581 campaign PLAN step 8: run the Isaac candidate-camera probe rows SERIALLY, one Isaac process at a time, each
# through scripts/isaac_gate.sh (the campaign lock + "no other Isaac python" wait), then the CPU reader + cross-check.
#
#   run_rows.sh [--rows "suite field_hard holes hwalkstop hraise"] [--stride ROW=N ...] [--cadence N] [--force]
#               [--no-read] [--dry]
#   run_rows.sh --shake [--dry]       the shakedown: shake_on (16 envs, timing sweep, race check), shake_off (the same
#                                     row camera-free: rollout neutrality), shake_stand (the stand-net launcher path,
#                                     4 envs, 4-s episodes); then compare_rollouts + reader + cross-check.
#
# ENV DISCIPLINE (gate_row.sh): the process env is EXACTLY the row's KRABBY_* file (every ambient KRABBY_* removed with
# `env -u`), set BEFORE Kit starts; P2R_* / SH_* / SN_STAND_* / SN_WALKER_* are removed too and the stand rows get only
# SN_WALKER_SPEC (envs/stand_walker_spec.json = the Task 4 pipeline's T* walker spec). cd parkour/, this checkout's
# code on PYTHONPATH, memory-capped scope, `timeout --signal=TERM` (never a KILL).
# SUCCESS is judged by the files, never by the exit code alone: rc 0 AND probe/probe_meta.json "complete": true (not on
# a --cameras none run) AND a NEW stamp dir with run_meta.json + scenario_metrics.json + summary.md + raw/ (+
# complete.json on a category-suite row). Then runs/<row>/row_done.json is written (a done row is skipped unless
# --force). Each row prints "S81P8ROW <row> rc=<rc> stamp=<dir>"; the LAST line is
#   S81P8 END rc=<0|1> done=<rows> failed=<rows>
#
# T* = F19 p3b model_25992 (Task 4 T*, Student-Play task, --policy-role teacher); stand rows = SH_T4F19 (stand_net,
# manifest command, restore armed, mask 1, deadband 0.25) on the T* walker, the Walk-Play task (their manifest's).
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CAMP=$(cd "$HERE/.." && pwd)
R=$(cd "$HERE/../../../../../../.." && pwd)
PY=/home/nickmagus/krabby/isaac_venv/bin/python
PYP=$R/parkour/parkour_tasks:$R/parkour:$R/parkour/parkour_tasks/parkour_tasks/crab_hex_forward_task/scripts
GATE=$CAMP/scripts/isaac_gate.sh
EXP=$R/parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments
ENVS=$EXP/2026-10-16_task4_pipeline/F19/envs
TSTAR=/home/nickmagus/krabby/krabby-research/parkour/logs/rsl_rl/crab_hex_omni_teacher/2026-10-22_11-14-00_seed19_X08_p3b_A15pB/model_25992.pt
SHCK=/home/nickmagus/krabby/krabby-research/parkour/outputs/omni_plan/stand_height/runs/SH_T4F19_sh_s19/model_5000.pt
RUNS=$HERE/runs
LOGALL=$RUNS/run_rows.log
CAP=(systemd-run --user --scope -q -p MemoryMax=45G -p MemorySwapMax=0)
TASKARGS=(--task Isaac-Crab-Hex-Omni-Student-Play-v0 --policy-role teacher)
SHARGS=(--sh-controller stand_net --sh-command manifest --sh-restore armed --stand-ckpt "$SHCK" --stand-mask 1 --sh-deadband 0.25)

# defaults (PLAN step 8 budget ~2 GPU-h; see results/shakedown.md for the cost model they come from)
ROWS="suite field_hard holes hwalkstop hraise"
CADENCE=5
declare -A STRIDE=([suite]=2 [field_hard]=1 [holes]=1 [hwalkstop]=2 [hraise]=2 [shake_on]=1 [shake_stand]=1)
declare -A CAD=([shake_stand]=25)
declare -A TO=([shake_cost]=1800 [suite]=10800 [field_hard]=7200 [holes]=7200 [hwalkstop]=10800 [hraise]=7200 [shake_on]=1800 [shake_off]=1800 [shake_stand]=1800)
FORCE=0; READ=1; DRY=0; SHAKE=0
while [ $# -gt 0 ]; do
  case "$1" in
    --rows) ROWS=$2; shift 2 ;;
    --stride) STRIDE[${2%%=*}]=${2#*=}; shift 2 ;;
    --cadence) CADENCE=$2; shift 2 ;;
    --force) FORCE=1; shift ;;
    --no-read) READ=0; shift ;;
    --dry) DRY=1; shift ;;
    --shake) SHAKE=1; ROWS="shake_on shake_off shake_stand shake_cost"; shift ;;
    *) echo "run_rows: unknown argument $1" >&2; echo "S81P8 END rc=2 done= failed=args"; exit 2 ;;
  esac
done
[ -f "$TSTAR" ] && [ -f "$SHCK" ] || { echo "S81P8 END rc=2 done= failed=checkpoints-missing"; exit 2; }
mkdir -p "$RUNS"
say() { echo "$*"; echo "$* $(date -Is)" >> "$LOGALL"; }

spec() {  # ROW -> LAUNCHER ENVF MAN SC PROBEOPTS[] ROWARGS[] XENV[]
  LAUNCHER=harness; PROBEOPTS=(); ROWARGS=("${TASKARGS[@]}"); XENV=()
  case "$1" in
    suite) ENVF=$ENVS/p3b.env; MAN=$EXP/eval/scenarios_omni.yaml; SC=suite__omni
           ROWARGS+=(--trained-categories stand,fwd,side,back,diag,turn,move_turn) ;;
    field_hard) ENVF=$ENVS/p3b.field_hard.env; MAN=$EXP/2026-10-07_omni_phase2/scenarios_p2.yaml; SC=field_hard__omni ;;
    holes) ENVF=$HERE/envs/p3b.holes.env; MAN=$HERE/manifests/scenarios_s81p8.yaml; SC=holes__omni ;;
    hwalkstop|hraise) LAUNCHER=sh; ENVF=$ENVS/p3b.env; MAN=$EXP/2026-10-13_stand_height/scenarios_sh.yaml
           SC=${1}__omni; ROWARGS=("${SHARGS[@]}")
           XENV=("SN_WALKER_SPEC=$(cat "$HERE/envs/stand_walker_spec.json")") ;;
    shake_on) ENVF=$ENVS/p3b.env; MAN=$HERE/manifests/scenarios_s81p8.yaml; SC=s81shake__omni
           PROBEOPTS=(--timing-sweep --race-check-samples 3) ;;
    shake_off) ENVF=$ENVS/p3b.env; MAN=$HERE/manifests/scenarios_s81p8.yaml; SC=s81shake__omni
           PROBEOPTS=(--cameras none) ;;
    shake_cost) ENVF=$ENVS/p3b.env; MAN=$HERE/manifests/scenarios_s81p8.yaml; SC=s81shake__omni
           PROBEOPTS=(--timing-sweep --race-check-samples 0); ROWARGS+=(--episodes 48) ;;
    shake_stand) LAUNCHER=sh; ENVF=$ENVS/p3b.env; MAN=$EXP/2026-10-13_stand_height/scenarios_sh.yaml; SC=hraise__omni
           ROWARGS=(--episodes 2 "${SHARGS[@]}")
           XENV=("SN_WALKER_SPEC=$(cat "$HERE/envs/stand_walker_spec.json")") ;;
    *) return 1 ;;
  esac
}

judge() {  # ROW OUT T0 CAMERAS -> rc (0 ok, 8 files missing); sets STAMP
  local row=$1 out=$2 t0=$3 cams=$4 d c
  STAMP=""
  for c in $(ls -d "$out"/"$SC"/seed*/*/ 2>/dev/null); do
    [ "$(stat -c %Y "$c")" -ge "$t0" ] && STAMP=${c%/}
  done
  [ -n "$STAMP" ] || return 8
  for f in run_meta.json scenario_metrics.json summary.md; do [ -f "$STAMP/$f" ] || return 8; done
  [ -d "$STAMP/raw" ] || return 8
  if python3 -c "import json,sys;sys.exit(0 if json.load(open(sys.argv[1])).get('suite') else 1)" "$STAMP/run_meta.json"; then
    [ -f "$STAMP/complete.json" ] || return 8
  fi
  if [ "$cams" != none ]; then
    python3 -c "import json,sys;sys.exit(0 if json.load(open(sys.argv[1])).get('complete') is True else 1)" \
      "$out/probe/probe_meta.json" 2>/dev/null || return 8
  fi
  return 0
}

done_rows=""; failed=""
for row in $ROWS; do
  spec "$row" || { say "S81P8ROW $row rc=2 stamp= (unknown row)"; failed="$failed $row"; continue; }
  out=$RUNS/$row
  if [ "$FORCE" = 0 ] && [ -f "$out/row_done.json" ]; then say "S81P8ROW $row rc=0 (already done, skipped)"; done_rows="$done_rows $row"; continue; fi
  cams=step8
  case " ${PROBEOPTS[*]-} " in *" none "*) cams=none ;; esac
  stride=${STRIDE[$row]:-1}
  mapfile -t envs < <(grep -E '^KRABBY_[A-Z0-9_]+=' "$ENVF")
  unset_args=()
  for v in $(env | grep -oE '^(KRABBY_[A-Z0-9_]+|P2R_[A-Z0-9_]+|SH_[A-Z0-9_]+|SN_STAND_[A-Z0-9_]+|SN_WALKER_[A-Z0-9_]+)='); do
    unset_args+=(-u "${v%=}")
  done
  probe_cmd=("$PY" -u "$HERE/s81_probe8.py" --probe-out "$out/probe" --launcher "$LAUNCHER" --cadence "${CAD[$row]:-$CADENCE}"
             --env-stride "$stride" ${PROBEOPTS[@]+"${PROBEOPTS[@]}"} --
             --headless --manifest "$MAN" --scenario "$SC" --env-seed 1 --checkpoint "$TSTAR" --save-raw --no-plot
             --output-root "$out" "${ROWARGS[@]}")
  cmd=(env "${unset_args[@]}" OMNI_KIT_ACCEPT_EULA=yes TERM=xterm PYTHONUNBUFFERED=1 PYTHONPATH="$PYP" "${envs[@]}"
       ${XENV[@]+"${XENV[@]}"} "${CAP[@]}" timeout --signal=TERM "${TO[$row]:-7200}" "${probe_cmd[@]}")
  if [ "$DRY" = 1 ]; then
    echo "# $row: env file $ENVF (${#envs[@]} KRABBY_* keys), launcher $LAUNCHER, stride $stride, cadence ${CAD[$row]:-$CADENCE}"
    printf '%q ' bash "$GATE" "$out/$row.log" "${cmd[@]}"; echo; continue
  fi
  if [ "$FORCE" = 1 ] && [ -d "$out" ]; then mv "$out" "$out.prev.$(date +%s)"; fi
  mkdir -p "$out"
  say "S81P8ROW $row start (launcher $LAUNCHER, stride $stride, cadence ${CAD[$row]:-$CADENCE}, cameras $cams)"
  t0=$(date +%s)
  ( cd "$R/parkour" && bash "$GATE" "$out/$row.log" "${cmd[@]}" )
  rc=$?
  if [ "$rc" = 0 ]; then judge "$row" "$out" "$t0" "$cams"; rc=$?; else judge "$row" "$out" "$t0" "$cams"; fi
  if [ "$rc" = 0 ]; then
    python3 - "$out/row_done.json" "$row" "$STAMP" "$t0" <<'PY'
import json, sys, time, datetime
p, row, stamp, t0 = sys.argv[1:5]
json.dump({"row": row, "stamp": stamp, "rc": 0, "wall_s": time.time() - float(t0),
           "written_at": datetime.datetime.now().isoformat(timespec="seconds")}, open(p, "w"), indent=1)
PY
    done_rows="$done_rows $row"
  else
    failed="$failed $row"
  fi
  say "S81P8ROW $row rc=$rc stamp=${STAMP:-} wall=$(( $(date +%s) - t0 ))s log=$out/$row.log"
done

if [ "$DRY" = 0 ] && [ "$SHAKE" = 1 ] && [ -f "$RUNS/shake_on/row_done.json" ] && [ -f "$RUNS/shake_off/row_done.json" ]; then
  a=$(python3 -c "import json;print(json.load(open('$RUNS/shake_on/row_done.json'))['stamp'])")
  b=$(python3 -c "import json;print(json.load(open('$RUNS/shake_off/row_done.json'))['stamp'])")
  CUDA_VISIBLE_DEVICES="" "$PY" -B "$HERE/compare_rollouts.py" "$a" "$b" --out "$HERE/results/rollout_neutrality_shake.json" \
    > "$RUNS/compare_rollouts.log" 2>&1
  say "S81P8 rollout neutrality (shake_on vs shake_off) rc=$? -> results/rollout_neutrality_shake.json"
fi
if [ "$DRY" = 0 ] && [ "$READ" = 1 ] && [ -n "$done_rows" ]; then
  rr=""
  for r_ in $done_rows; do [ -f "$RUNS/$r_/probe/probe_meta.json" ] && rr="$rr $r_"; done
  if [ -n "$rr" ]; then
    CUDA_VISIBLE_DEVICES="" "$PY" -B "$HERE/reader.py" --xcheck --rows $rr > "$RUNS/reader.log" 2>&1
    say "S81P8 reader rc=$? rows=[$rr] -> results/summary.md (log runs/reader.log)"
  fi
fi
fail=0; [ -n "$failed" ] && fail=1
say "S81P8 END rc=$fail done=[${done_rows# }] failed=[${failed# }]"
exit $fail
