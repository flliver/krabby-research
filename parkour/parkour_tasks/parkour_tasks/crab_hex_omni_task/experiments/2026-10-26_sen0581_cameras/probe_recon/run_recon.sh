#!/bin/bash
# SEN0581 campaign PLAN step 11: collect the reconstruction-probe rows SERIALLY, one Isaac process at a time, each
# through scripts/isaac_gate.sh. A copy of probe_isaac/run_rows.sh's row spec + env discipline + judging (that file is
# not edited), with the entry s81_recon_collect.py and a camera-list JSON.
#
#   run_recon.sh --tag TAG --cameras-json FILE [--rows "suite field_hard holes hwalkstop hraise"] [--pilot]
#                [--cadence N] [--cad ROW=N ...] [--stride ROW=N ...] [--chunk N] [--extrinsics on|off] [--force] [--dry]
#   --cadence      default sampled-step cadence for every row (20 = 0.4 s); --cad ROW=N overrides one row
#   --pilot        = --rows holes (checklist 11: hole-field episodes only, before the full run)
#   --rows shake   the shakedown row (recon_shake__omni: the hole field, 8 envs, ~575 steps);
#   --rows shake_stand   the stand-net launcher path (hraise__omni, 2 episodes, cadence 25).
#   --rows shake_off     the shake row camera-free (--no-cameras): rollout-neutrality reference for shake.
#   --rows holes8        holes__omni with 8 episodes (the full schedule: reaches the holes; GT check on pits).
#   --episodes ROW=N     harness --episodes override for one row (check rows only; never for a data row).
#
# Output: runs/TAG/<row>/{recon/ (parts, draws, recon_meta.json), <scenario>/seed001/<stamp>/ (the harness stamp),
# <row>.log, row_done.json}. ENV DISCIPLINE (gate_row.sh / run_rows.sh): the process env is EXACTLY the row's KRABBY_*
# file (every ambient KRABBY_* / P2R_* / SH_* / SN_STAND_* / SN_WALKER_* removed with `env -u`) set BEFORE Kit starts;
# stand rows get only SN_WALKER_SPEC (probe_isaac/envs/stand_walker_spec.json). cd parkour/, this checkout's code on
# PYTHONPATH, `systemd-run --user --scope -q -p MemoryMax=45G -p MemorySwapMax=0`, `timeout --signal=TERM` (never KILL).
# SUCCESS is judged by files: recon/recon_meta.json "complete": true AND a NEW stamp dir with run_meta.json +
# scenario_metrics.json + summary.md + raw/ (+ complete.json on a category-suite row). Each row prints
# "S81RECONROW <row> rc=<rc> stamp=<dir>"; the LAST line is "S81RECON END rc=<0|1> done=<rows> failed=<rows>".
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CAMP=$(cd "$HERE/.." && pwd)
PI=$CAMP/probe_isaac
R=$(cd "$HERE/../../../../../../.." && pwd)
PY=/home/nickmagus/krabby/isaac_venv/bin/python
PYP=$R/parkour/parkour_tasks:$R/parkour:$R/parkour/parkour_tasks/parkour_tasks/crab_hex_forward_task/scripts
GATE=$CAMP/scripts/isaac_gate.sh
EXP=$R/parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments
ENVS=$EXP/2026-10-16_task4_pipeline/F19/envs
TSTAR=/home/nickmagus/krabby/krabby-research/parkour/logs/rsl_rl/crab_hex_omni_teacher/2026-10-22_11-14-00_seed19_X08_p3b_A15pB/model_25992.pt
SHCK=/home/nickmagus/krabby/krabby-research/parkour/outputs/omni_plan/stand_height/runs/SH_T4F19_sh_s19/model_5000.pt
CAP=(systemd-run --user --scope -q -p MemoryMax=45G -p MemorySwapMax=0)
TASKARGS=(--task Isaac-Crab-Hex-Omni-Student-Play-v0 --policy-role teacher)
SHARGS=(--sh-controller stand_net --sh-command manifest --sh-restore armed --stand-ckpt "$SHCK" --stand-mask 1 --sh-deadband 0.25)

ROWS="suite field_hard holes hwalkstop hraise"
TAG=""; CAMS=""; CADENCE=20; CHUNK=25; EXTR=on
declare -A STRIDE=([suite]=2 [field_hard]=1 [holes]=1 [hwalkstop]=2 [hraise]=2 [shake]=1 [shake_stand]=1)
declare -A CAD=([shake_stand]=25)
declare -A EPIS=([holes8]=8)
declare -A TO=([suite]=10800 [field_hard]=7200 [holes]=7200 [hwalkstop]=10800 [hraise]=7200 [shake]=1800 [shake_stand]=1800)
FORCE=0; DRY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --tag) TAG=$2; shift 2 ;;
    --cameras-json) CAMS=$(readlink -f "$2"); shift 2 ;;
    --rows) ROWS=$2; shift 2 ;;
    --pilot) ROWS=holes; shift ;;
    --cadence) CADENCE=$2; shift 2 ;;
    --chunk) CHUNK=$2; shift 2 ;;
    --extrinsics) EXTR=$2; shift 2 ;;
    --stride) STRIDE[${2%%=*}]=${2#*=}; shift 2 ;;
    --cad) CAD[${2%%=*}]=${2#*=}; shift 2 ;;
    --episodes) EPIS[${2%%=*}]=${2#*=}; shift 2 ;;
    --force) FORCE=1; shift ;;
    --dry) DRY=1; shift ;;
    *) echo "run_recon: unknown argument $1" >&2; echo "S81RECON END rc=2 done= failed=args"; exit 2 ;;
  esac
done
[ -n "$TAG" ] && [ -n "$CAMS" ] && [ -f "$CAMS" ] || { echo "run_recon: --tag and an existing --cameras-json are required" >&2; echo "S81RECON END rc=2 done= failed=args"; exit 2; }
[ -f "$TSTAR" ] && [ -f "$SHCK" ] || { echo "S81RECON END rc=2 done= failed=checkpoints-missing"; exit 2; }
RUNS=$HERE/runs/$TAG
LOGALL=$RUNS/run_recon.log
mkdir -p "$RUNS"
say() { echo "$*"; echo "$* $(date -Is)" >> "$LOGALL"; }

spec() {  # ROW -> LAUNCHER ENVF MAN SC ROWARGS[] XENV[] NOCAM
  LAUNCHER=harness; ROWARGS=("${TASKARGS[@]}"); XENV=(); NOCAM=0
  case "$1" in
    holes8) ENVF=$PI/envs/p3b.holes.env; MAN=$PI/manifests/scenarios_s81p8.yaml; SC=holes__omni ;;
    shake_off) ENVF=$PI/envs/p3b.holes.env; MAN=$HERE/manifests/scenarios_recon.yaml; SC=recon_shake__omni; NOCAM=1 ;;
    suite) ENVF=$ENVS/p3b.env; MAN=$EXP/eval/scenarios_omni.yaml; SC=suite__omni
           ROWARGS+=(--trained-categories stand,fwd,side,back,diag,turn,move_turn) ;;
    field_hard) ENVF=$ENVS/p3b.field_hard.env; MAN=$EXP/2026-10-07_omni_phase2/scenarios_p2.yaml; SC=field_hard__omni ;;
    holes) ENVF=$PI/envs/p3b.holes.env; MAN=$PI/manifests/scenarios_s81p8.yaml; SC=holes__omni ;;
    shake) ENVF=$PI/envs/p3b.holes.env; MAN=$HERE/manifests/scenarios_recon.yaml; SC=recon_shake__omni ;;
    hwalkstop|hraise) LAUNCHER=sh; ENVF=$ENVS/p3b.env; MAN=$EXP/2026-10-13_stand_height/scenarios_sh.yaml
           SC=${1}__omni; ROWARGS=("${SHARGS[@]}")
           XENV=("SN_WALKER_SPEC=$(cat "$PI/envs/stand_walker_spec.json")") ;;
    shake_stand) LAUNCHER=sh; ENVF=$ENVS/p3b.env; MAN=$EXP/2026-10-13_stand_height/scenarios_sh.yaml; SC=hraise__omni
           ROWARGS=(--episodes 2 "${SHARGS[@]}")
           XENV=("SN_WALKER_SPEC=$(cat "$PI/envs/stand_walker_spec.json")") ;;
    *) return 1 ;;
  esac
}

judge() {  # ROW OUT T0 -> rc (0 ok, 8 files missing); sets STAMP
  local row=$1 out=$2 t0=$3 c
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
  [ "$NOCAM" = 1 ] && return 0
  python3 -c "import json,sys;sys.exit(0 if json.load(open(sys.argv[1])).get('complete') is True else 1)" \
    "$out/recon/recon_meta.json" 2>/dev/null || return 8
  return 0
}

done_rows=""; failed=""
for row in $ROWS; do
  spec "$row" || { say "S81RECONROW $row rc=2 stamp= (unknown row)"; failed="$failed $row"; continue; }
  out=$RUNS/$row
  if [ "$FORCE" = 0 ] && [ -f "$out/row_done.json" ]; then say "S81RECONROW $row rc=0 (already done, skipped)"; done_rows="$done_rows $row"; continue; fi
  stride=${STRIDE[$row]:-1}
  cad=${CAD[$row]:-$CADENCE}
  mapfile -t envs < <(grep -E '^KRABBY_[A-Z0-9_]+=' "$ENVF")
  unset_args=()
  for v in $(env | grep -oE '^(KRABBY_[A-Z0-9_]+|P2R_[A-Z0-9_]+|SH_[A-Z0-9_]+|SN_STAND_[A-Z0-9_]+|SN_WALKER_[A-Z0-9_]+)='); do
    unset_args+=(-u "${v%=}")
  done
  if [ "$NOCAM" = 1 ]; then CAMARGS=(--no-cameras); else CAMARGS=(--cameras-json "$CAMS"); fi
  EPARGS=(); [ -n "${EPIS[$row]:-}" ] && EPARGS=(--episodes "${EPIS[$row]}")
  probe_cmd=("$PY" -u "$HERE/s81_recon_collect.py" --probe-out "$out/recon" "${CAMARGS[@]}" --launcher "$LAUNCHER"
             --cadence "$cad" --env-stride "$stride" --env-chunk "$CHUNK" --extrinsics "$EXTR" --
             --headless --manifest "$MAN" --scenario "$SC" --env-seed 1 --checkpoint "$TSTAR" --save-raw --no-plot
             --output-root "$out" "${ROWARGS[@]}" ${EPARGS[@]+"${EPARGS[@]}"})
  cmd=(env "${unset_args[@]}" OMNI_KIT_ACCEPT_EULA=yes TERM=xterm PYTHONUNBUFFERED=1 PYTHONPATH="$PYP" "${envs[@]}"
       ${XENV[@]+"${XENV[@]}"} "${CAP[@]}" timeout --signal=TERM "${TO[$row]:-7200}" "${probe_cmd[@]}")
  if [ "$DRY" = 1 ]; then
    echo "# $row: env file $ENVF (${#envs[@]} KRABBY_* keys), launcher $LAUNCHER, stride $stride, cadence $cad"
    printf '%q ' bash "$GATE" "$out/$row.log" "${cmd[@]}"; echo; continue
  fi
  if [ "$FORCE" = 1 ] && [ -d "$out" ]; then mv "$out" "$out.prev.$(date +%s)"; fi
  mkdir -p "$out"
  say "S81RECONROW $row start (launcher $LAUNCHER, stride $stride, cadence $cad, cameras $CAMS)"
  t0=$(date +%s)
  ( cd "$R/parkour" && bash "$GATE" "$out/$row.log" "${cmd[@]}" )
  rc=$?
  judge "$row" "$out" "$t0"; jrc=$?
  [ "$jrc" != 0 ] && rc=$jrc
  if [ "$jrc" = 0 ]; then
    python3 - "$out/row_done.json" "$row" "$STAMP" "$t0" "$rc" <<'PY'
import json, sys, time, datetime
p, row, stamp, t0, rc = sys.argv[1:6]
json.dump({"row": row, "stamp": stamp, "gate_rc": int(rc), "wall_s": time.time() - float(t0),
           "written_at": datetime.datetime.now().isoformat(timespec="seconds")}, open(p, "w"), indent=1)
PY
    done_rows="$done_rows $row"
  else
    failed="$failed $row"
  fi
  say "S81RECONROW $row rc=$rc judge=$jrc stamp=${STAMP:-} wall=$(( $(date +%s) - t0 ))s log=$out/$row.log"
done
fail=0; [ -n "$failed" ] && fail=1
say "S81RECON END rc=$fail done=[${done_rows# }] failed=[${failed# }]"
exit $fail
