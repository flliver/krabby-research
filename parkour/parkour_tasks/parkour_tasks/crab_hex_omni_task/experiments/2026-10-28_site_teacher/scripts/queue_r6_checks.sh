#!/bin/bash
# Construction-site teacher, STOP 1b answer (CHARTER 2026-10-30 "STOP 1b decisions"): the eval-only pre-checks before
# R7 / step 8. No training. Six rows at code_sha 525161a7, with T*'s and pilot-2's launchers and recorder args
# (like-for-like rule: site rows es1 `site_row.sh --banks`, es2 `site_row.sh` crash recorder only):
#   K.p1.trench_lo.es1   pilot-1 (SITE7_pilot model_27991) site_trench_d00_03 es1 --banks   -> does B4 / loc cause the
#   K.p1.ledge_lo.es1    pilot-1 site_ledge_down_d00_03 es1 --banks                            shallow-trench regression?
#   K.p2.trench_lo.es2   pilot-2 site_trench_d00_03 es2;  K.ts.trench_lo.es2  T* the same     -> the pair replicates?
#   K.p2.blockers.es2    pilot-2 site_blockers es2;       K.ts.blockers.es2   T* the same     -> gate e's falls rise real?
#   setsid nohup bash queue_r6_checks.sh > $OUT/logs/queue_r6_checks.log 2>&1 < /dev/null &
# Sentinels "QR6 <label> rc=<n>"; last line "QUEUE_R6_CHECKS_DONE fail=<n>". A complete slot is skipped.
set -u
EXP=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)                      # CAMP
W=$(cd "$EXP/../../../../../.." && pwd)                                     # this worktree's root
E=parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments
PY=/home/nickmagus/krabby/isaac_venv/bin/python
GATE=$EXP/scripts/isaac_gate.sh
ENVS6=$EXP/scripts/step6_envs.py
OUT=/home/nickmagus/krabby/krabby-research/parkour/outputs/site_teacher
ROWS=$OUT/rows
LOGD=$OUT/logs
SITEMAN=$EXP/manifests/scenarios_site.yaml
LOWMAN=$EXP/manifests/scenarios_site_lowband.yaml
SITE_ENV=$EXP/envs/tstar.site_eval.env
SPLAY=Isaac-Crab-Hex-Omni-Student-Play-v0
TSTAR=/home/nickmagus/krabby/krabby-research/parkour/logs/rsl_rl/crab_hex_omni_teacher/2026-10-22_11-14-00_seed19_X08_p3b_A15pB/model_25992.pt
P1CK=$W/parkour/logs/rsl_rl/crab_hex_omni_teacher/2026-10-29_03-14-29_SITE7_pilot/model_27991.pt
P2CK=$W/parkour/logs/rsl_rl/crab_hex_omni_teacher/2026-10-29_21-14-18_SITE7b_pilot2/model_27991.pt
export PYTHONPATH=$W/parkour/parkour_tasks:$W/parkour
export PYTHONDONTWRITEBYTECODE=1
unset TP_LEVEL_FILE TP_STRIP_KEYS TP_REC_ARGS TP_ROW_DRY TP_ROW_TIMEOUT KIT_LEVEL_FILE KIT_RUN_DRY KIT_TIMEOUT
DRY=0; [ "${1:-}" = --dry-run ] && DRY=1
fail=0
q() { echo "QR6 $1 rc=$2${3:+ $3}"; [ "$2" = 0 ] || fail=$((fail + 1)); }
newlog() { [ -e "$1" ] && mv "$1" "$1.$(stat -c %Y "$1")"; echo "$1"; }
cpu() { CUDA_VISIBLE_DEVICES="" "$PY" -I "$@"; }
stamp_of() { local d s=""; for d in $(ls -d "$ROWS/lr/$1/$2/$(printf 'seed%03d' "$3")"/*/ 2>/dev/null | sort); do
  [ -f "$d/tp_row.json" ] && s=${d%/}; done; echo "$s"; }
[ "$DRY" = 1 ] || mkdir -p "$LOGD" "$ROWS"
STRIP=$(cpu "$ENVS6" strip-keys) || { echo "QUEUE_R6_CHECKS_DONE fail=1 (strip keys)"; exit 1; }
# one site row: LABEL NAME CKPT MANIFEST SCENARIO ES   (env REC: --banks or empty)
row() {
  local label=$1 name=$2 ck=$3 man=$4 sc=$5 es=$6 have r clog
  have=$(stamp_of "$name" "$sc" "$es")
  if [ -n "$have" ]; then q "$label" 0 "(slot already complete: $have; skipped)"; return 0; fi
  if [ "$DRY" = 1 ]; then
    cpu "$ENVS6" compose --env-file "$SITE_ENV" --manifest "$man" --scenario "$sc" --strip $STRIP 2>&1 | tail -1; r=${PIPESTATUS[0]}
  else
    clog=$(newlog "$LOGD/$label.compose.log")
    cpu "$ENVS6" compose --env-file "$SITE_ENV" --manifest "$man" --scenario "$sc" --strip $STRIP > "$clog" 2>&1; r=$?
    tail -1 "$clog" | sed 's/^/  /'
  fi
  if [ "$r" != 0 ]; then q "$label" 7 "(composed env refused)"; return 7; fi
  if [ "$DRY" = 1 ]; then
    TP_OUT=$ROWS TP_STRIP_KEYS="$STRIP" TP_REC_ARGS="${REC:-}" TP_ROW_DRY=1 bash "$EXP/scripts/site_row.sh" \
      "$name" "$ck" "$SITE_ENV" "$man" "$sc" "$es" --task "$SPLAY" --policy-role teacher | tail -1; r=${PIPESTATUS[0]}
  else
    TP_OUT=$ROWS TP_STRIP_KEYS="$STRIP" TP_REC_ARGS="${REC:-}" TP_ROW_TIMEOUT=2400 bash "$GATE" "$(newlog "$LOGD/$label.gate.log")" \
      bash "$EXP/scripts/site_row.sh" "$name" "$ck" "$SITE_ENV" "$man" "$sc" "$es" --task "$SPLAY" --policy-role teacher
    r=$?
  fi
  q "$label" "$r" "$([ "$DRY" = 1 ] || echo "stamp=$(stamp_of "$name" "$sc" "$es")")"
}
echo "QUEUE_R6_CHECKS start $(date -Is) dry=$DRY"
REC=--banks row K.p1.trench_lo.es1 SITE7_pilot "$P1CK" "$LOWMAN" site_trench_d00_03__omni 1
REC=--banks row K.p1.ledge_lo.es1 SITE7_pilot "$P1CK" "$LOWMAN" site_ledge_down_d00_03__omni 1
REC="" row K.p2.trench_lo.es2 SITE7b_pilot2 "$P2CK" "$LOWMAN" site_trench_d00_03__omni 2
REC="" row K.ts.trench_lo.es2 SITE9_tstar "$TSTAR" "$LOWMAN" site_trench_d00_03__omni 2
REC="" row K.p2.blockers.es2 SITE7b_pilot2 "$P2CK" "$SITEMAN" site_blockers__omni 2
REC="" row K.ts.blockers.es2 SITE9_tstar "$TSTAR" "$SITEMAN" site_blockers__omni 2
echo "QUEUE_R6_CHECKS_DONE fail=$fail"
