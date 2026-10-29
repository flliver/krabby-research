#!/bin/bash
# Construction-site teacher PLAN_rev1 R4 (GPU 1): T*'s neutrality at the new code_sha, then T*'s ten STOP-1b rows (part
# of SITE9_tstar), one serial queue. WRITTEN, NOT RUN: launch it detached and watch the log for the last line, e.g.
#   setsid nohup bash queue_r4.sh > $OUT/logs/queue_r4.log 2>&1 < /dev/null &
# Same machinery as queue_step7.sh: every Isaac launch through scripts/isaac_gate.sh (flock + wait while any Isaac
# python runs: one Isaac process at a time), the worktree's code first on PYTHONPATH, launchers (gate_row.sh,
# site_row.sh) that unset parent KRABBY_*, cap memory (systemd scope, MemoryMax) and bound wall time with SIGTERM only.
# Binding design: PLAN_rev1 R4; CHARTER 2026-10-29 "step-6 smokes and neutrality" (the like-for-like recorder rule).
#
#   R.check            CPU: step6_envs.py check (env files, the 19-key strip list, manifests); always runs
#   R.field_hard.es1   NEUTRALITY 1: T* field_hard__omni es1 (gate_row.sh, F19 p3b.field_hard.env, scenarios_p2.yaml),
#                      NAME SITE9_tstar
#   R.neutral_fh       CPU: 2026-10-27_s81_student/scripts/v0_classes.py --saved <F19's saved T* row> --edit <it>
#                      -> $OUT/r4/neutrality_field_hard.json; PASS = the new row's raw-npz digest == the saved row's ==
#                      367b1f4e... (CHARTER:96-97). v0_classes' own "pass" needs >= 2 base launches and is not read.
#   R.site_trench.es1  NEUTRALITY 2: T* site_trench__omni es1 site_row.sh --banks (envs/tstar.site_eval.env)
#   R.neutral_trench   CPU: rec_pair_cmp.py --wrapped <it> --unwrapped <SITE6_tstar trench es1> -> $OUT/r4/
#                      rec_pair_trench.json (the two-tier rule: rollout bitwise, reported forces <= 4 ULP)
#                      Either neutrality FAIL stops the queue: apply the step-6 class rule (clean-checkout base launches,
#                      v0_classes); HALT if no class matches. No further row runs.
#   then T* es1 with T*'s step-6 launcher and recorder args (site rows es1: site_row.sh --banks; CHARTER like-for-like):
#     R.site_blockers.es1, R.site_ledge_down.es1, the four U2 rows (manifests/scenarios_site_lowband.yaml, d 0-0.3 /
#     0.3-0.6, KRABBY_SITE_LADDER b4 in their manifest block), R.site_straddle.es1, R.site_ledge_up.es1
# Ten rows in all (field_hard, trench, blockers, ledge_down, 4 U2, straddle, ledge_up); pilot-2 (queue_step7b.sh) runs
# the same ten at es1 with the same launchers and recorder args. Every row strips site_keys.eval_strip_keys() (19).
# A row whose slot already holds a complete stamp is SKIPPED (one complete stamp per slot). Sentinels "QR4 <label>
# rc=<n>"; last line "QUEUE_R4_DONE fail=<n>".
#   queue_r4.sh [--from LABEL] [--dry-run] [--list]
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
R4D=$OUT/r4
TSTAR=/home/nickmagus/krabby/krabby-research/parkour/logs/rsl_rl/crab_hex_omni_teacher/2026-10-22_11-14-00_seed19_X08_p3b_A15pB/model_25992.pt
SAVED_TSTAR=/home/nickmagus/krabby/krabby-research/parkour/outputs/omni_plan/task4/F19/lr/T4F19_sel_tstar/field_hard__omni/seed001/2026-10-23_16-23-09
DIGEST=367b1f4ea5942ebb244b0bd63616ccd92b4fb4dac79f27209d4ac618c771914f
CLASSES=$W/$E/2026-10-27_s81_student/scripts/v0_classes.py
F19E=$E/2026-10-16_task4_pipeline/F19/envs
P2=$E/2026-10-07_omni_phase2/scenarios_p2.yaml
SITEMAN=$EXP/manifests/scenarios_site.yaml
LOWMAN=$EXP/manifests/scenarios_site_lowband.yaml
SITE_ENV=$EXP/envs/tstar.site_eval.env
SPLAY=Isaac-Crab-Hex-Omni-Student-Play-v0
TNAME=SITE9_tstar
OLDNAME=SITE6_tstar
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
ALL="R.check R.field_hard.es1 R.neutral_fh R.site_trench.es1 R.neutral_trench R.site_blockers.es1 R.site_ledge_down.es1"
for k in $LOWROWS; do ALL="$ALL R.$k.es1"; done
ALL="$ALL R.site_straddle.es1 R.site_ledge_up.es1"
if [ "$LIST" = 1 ]; then printf '%s\n' $ALL; exit 0; fi
if [ -n "$FROM" ]; then case " $ALL " in *" $FROM "*) ;; *) echo "--from '$FROM' is not a label:$ALL"; exit 2 ;; esac; fi
on=0; [ -z "$FROM" ] && on=1
want() { [ "$1" = "$FROM" ] && on=1; [ "$on" = 1 ]; }
fail=0
qr() { echo "QR4 $1 rc=$2${3:+ $3}"; [ "$2" = 0 ] || fail=$((fail + 1)); }
done_exit() { echo "QUEUE_R4_DONE fail=$fail${1:+ ($1)}"; exit "${2:-0}"; }
[ "$DRY" = 1 ] || mkdir -p "$LOGD" "$ROWS" "$R4D"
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

# ---- one eval row: LAUNCHER(gate|site) LABEL ENV_FILE MANIFEST SCENARIO ES [harness args...]  (env REC; STRIP always)
row() {
  local how=$1 label=$2 envf=$3 man=$4 sc=$5 es=$6; shift 6
  local launcher="$W/$E/tools/pipeline/gate_row.sh"
  [ "$how" = site ] && launcher="$EXP/scripts/site_row.sh"
  local have; have=$(stamp_of "$TNAME" "$sc" "$es")
  if [ -n "$have" ]; then
    if [ "$DRY" = 1 ]; then echo "# [$label] NOTE: slot already complete ($have); a real run skips it"
    else qr "$label" 0 "(slot already complete: $have; skipped)"; return 0; fi
  fi
  local clog=stdout r
  if [ "$DRY" = 1 ]; then
    cpu "$ENVS6" compose --env-file "$envf" --manifest "$man" --scenario "$sc" --strip $STRIP 2>&1 | tail -1; r=${PIPESTATUS[0]}
  else
    clog=$(newlog "$LOGD/$label.compose.log")
    cpu "$ENVS6" compose --env-file "$envf" --manifest "$man" --scenario "$sc" --strip $STRIP > "$clog" 2>&1; r=$?
    tail -1 "$clog" | sed 's/^/  /'
  fi
  if [ "$r" != 0 ]; then qr "$label" 7 "(composed env refused; $clog)"; return 7; fi
  TP_OUT=$ROWS TP_STRIP_KEYS="$STRIP" TP_REC_ARGS="${REC:-}" TP_ROW_DRY=$DRY gate "$label" bash "$launcher" \
    "$TNAME" "$TSTAR" "$envf" "$man" "$sc" "$es" --task "$SPLAY" --policy-role teacher "$@"
  r=$?
  qr "$label" "$r" "$([ "$DRY" = 1 ] || echo "stamp=$(stamp_of "$TNAME" "$sc" "$es")")"
  return $r
}

echo "QUEUE_R4 start $(date -Is) from='${FROM:-}' dry=$DRY out=$OUT"
want R.check >/dev/null; if :; then   # the CPU audit always runs (a --from restart included)
  if [ "$DRY" = 1 ]; then cpu "$ENVS6" check | tail -1; r=${PIPESTATUS[0]}
  else cpu "$ENVS6" check > "$(newlog "$LOGD/R.check.log")" 2>&1; r=$?; tail -1 "$LOGD/R.check.log"; fi
  qr R.check "$r"; [ "$r" = 0 ] || done_exit "R.check failed: nothing launched" 1
fi
# ---- neutrality first (PLAN_rev1 R4): a FAIL stops the queue
want R.field_hard.es1 && { REC="" row gate R.field_hard.es1 "$W/$F19E/p3b.field_hard.env" "$W/$P2" field_hard__omni 1 ||
  done_exit "T* field_hard es1 failed to run: no further row" 1; }
if want R.neutral_fh; then
  if [ "$DRY" = 1 ]; then
    echo "# [R.neutral_fh] $PY -I $CLASSES --saved $SAVED_TSTAR --edit <$TNAME field_hard es1> --out $R4D/neutrality_field_hard.json"
    echo "#   PASS = rows.edit1.digest == rows.saved.digest == $DIGEST"; r=0
  else
    cpu "$CLASSES" --saved "$SAVED_TSTAR" --edit "$(stamp_of "$TNAME" field_hard__omni 1)" \
      --out "$R4D/neutrality_field_hard.json" > "$(newlog "$LOGD/R.neutral_fh.log")" 2>&1
    sed 's/^/  /' "$LOGD/R.neutral_fh.log"
    cpu -c "import json,sys;d=json.load(open(sys.argv[1]))['rows'];s,e=d['saved']['digest'],d['edit1']['digest'];print('  digest saved',s[:16],'new',(e or '-')[:16]);sys.exit(0 if s and e==s and s==sys.argv[2] else 9)" \
      "$R4D/neutrality_field_hard.json" "$DIGEST"; r=$?
  fi
  qr R.neutral_fh "$r" "json=$R4D/neutrality_field_hard.json"
  [ "$r" = 0 ] || done_exit "NEUTRALITY FAIL (field_hard): apply the step-6 class rule; HALT if no class matches" 1
fi
want R.site_trench.es1 && { REC=--banks row site R.site_trench.es1 "$SITE_ENV" "$SITEMAN" site_trench__omni 1 ||
  done_exit "T* trench es1 failed to run: no further row" 1; }
if want R.neutral_trench; then
  if [ "$DRY" = 1 ]; then
    echo "# [R.neutral_trench] $PY -I $EXP/scripts/rec_pair_cmp.py --wrapped <$TNAME trench es1> --unwrapped <$OLDNAME trench es1 = $(stamp_of "$OLDNAME" site_trench__omni 1)> --out $R4D/rec_pair_trench.json"; r=0
  else
    old=$(stamp_of "$OLDNAME" site_trench__omni 1)
    if [ -z "$old" ]; then echo "  no $OLDNAME site_trench__omni es1 stamp"; r=9
    else
      cpu "$EXP/scripts/rec_pair_cmp.py" --wrapped "$(stamp_of "$TNAME" site_trench__omni 1)" --unwrapped "$old" \
        --out "$R4D/rec_pair_trench.json" > "$(newlog "$LOGD/R.neutral_trench.log")" 2>&1; r=$?
      sed 's/^/  /' "$LOGD/R.neutral_trench.log"
    fi
  fi
  qr R.neutral_trench "$r" "json=$R4D/rec_pair_trench.json"
  [ "$r" = 0 ] || done_exit "NEUTRALITY FAIL (trench rec pair): apply the step-6 class rule; HALT if no class matches" 1
fi
# ---- T*'s STOP-1b rows, es1, T*'s step-6 launcher and recorder args (site rows es1: --banks)
want R.site_blockers.es1 && REC=--banks row site R.site_blockers.es1 "$SITE_ENV" "$SITEMAN" site_blockers__omni 1
want R.site_ledge_down.es1 && REC=--banks row site R.site_ledge_down.es1 "$SITE_ENV" "$SITEMAN" site_ledge_down__omni 1
for k in $LOWROWS; do
  want "R.$k.es1" && REC=--banks row site "R.$k.es1" "$SITE_ENV" "$LOWMAN" "${k}__omni" 1
done
want R.site_straddle.es1 && REC=--banks row site R.site_straddle.es1 "$SITE_ENV" "$SITEMAN" site_straddle__omni 1
want R.site_ledge_up.es1 && REC=--banks row site R.site_ledge_up.es1 "$SITE_ENV" "$SITEMAN" site_ledge_up__omni 1
done_exit
