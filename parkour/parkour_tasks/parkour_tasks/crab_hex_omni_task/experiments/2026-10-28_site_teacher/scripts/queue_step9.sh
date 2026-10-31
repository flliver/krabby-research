#!/bin/bash
# Construction-site teacher PLAN step 9 / PLAN_rev1 R9 (GPU): the gate read's rows, one serial queue. WRITTEN, NOT RUN.
# Launch detached and watch the log for the last line (never pgrep):
#   setsid nohup bash queue_step9.sh               > $OUT/logs/queue_step9.log      2>&1 < /dev/null &
#   setsid nohup bash queue_step9.sh --block es34  > $OUT/logs/queue_step9_es34.log 2>&1 < /dev/null &   (gated, below)
# Same machinery as queue_r4.sh / queue_step7.sh / queue_r6_checks.sh: every Isaac launch through scripts/isaac_gate.sh
# (flock on CAMP/.isaac.lock + wait while any Isaac python runs: one Isaac process at a time), this worktree's code
# first on PYTHONPATH and the worktree's own launchers (gate_row.sh / site_row.sh set PYTHONPATH from their own
# location), which unset parent KRABBY_*, cap memory (systemd-run scope MemoryMax=48G, no swap) and bound wall time
# with SIGTERM only (TP_ROW_TIMEOUT 2400 s here; the longest row, a suite row, takes ~450 s). No RecordVideo.
# Binding design: PLAN step 9 + Gates; PLAN_rev1 R9 (SITE9_tstar remainder FIRST, then step 9 + the U2 rows);
# CHARTER 2026-10-29 like-for-like rule (site rows es1 site_row.sh --banks / es2 site_row.sh; suite es1 --banks / es2
# crash only; field_light site_row.sh; field_hard gate_row.sh), STOP 0 (TSTAR_RERUN), 2026-10-30 shallow gate (v1.2),
# 2026-10-31 decision 3 (step 9 on p3b model_28992; es3-4 only if b AND c pass at es1-2; field_hard es1-4 always).
#
#   --block es12 (default)
#     Q9.check        CPU, ALWAYS (a --from restart included); any FAIL = nothing launched:
#                     step6_envs.py check; build_check.py (live code_sha / eval_sha = the p3b head's, clean);
#                     make_thresholds_v1_2.py --check; make_step9_fill.py --check (the fill copy,
#                     sha pinned below = the CHARTER's) -> results/step9/fill_check.<label>.json; step9_envs.py check (new-teacher
#                     envs = T*'s + exactly OBS_LAYOUT v2 / HIST_FRAMES 10 / SITE_CRITIC_OBS 1, per launched scenario;
#                     checkpoint sha; the _sitedr manifest); readout.py / readout_v1_2.py at their frozen sha256
#     N.site_trench.es1 + N.canary   FIRST (reorder, CHARTER step-9 launch entry): the first v2 site row + its pairing check
#     T.*             SITE9_tstar (T* model_25992, F19 envs, tstar.site_eval.env): every T* slot the read needs, gating
#                     rows first; the 12 R4 / R6 rows already complete are skipped, so 28 run (17 gating + 11 report:
#                     U2 es2 and the secondary report rows)
#     N.*             SITE9_new (seed A p3b model_28992, chain/A envs, envs/site9_new.site_eval.env). The canary
#                     (N.site_trench.es1, then N.canary: CPU readout.compare vs T*'s row -- one build, one launcher,
#                     identical layers + spawns; a FAIL STOPS the queue: every new site row would read INVALID) runs
#                     before the T* rows; then the 29 gating rows, then 18 report-only rows (U2, secondary, _sitedr)
#     RL.*            the PLAN step-9 class-check relaunches of SITE9_new trench es1, ledge_down es1, field_hard es1
#                     under NAME SITE9_newrl (a second complete stamp in a SITE9_new slot would make the read BAD)
#     Q9.probes       CPU: probes.py (gate d) for SITE9_tstar and SITE9_new on both primaries (es1 banks vs own suite
#                     es1 bank) -> results/probes/<NAME>.site_<k>__omni.es1.json
#     Q9.classes      CPU: rec_pair_cmp.py (two-tier) + step9_envs.py classes (digest, paired diffs) -> results/step9/
#     Q9.read         CPU: readout_v1_2.py --gates es12 --thresholds FILL -> results/step9/gates_es12.json; prints the
#                     verdicts and "Q9 ES34 allowed=yes|no" (decision 3)
#     Q9.lowband      CPU: readout.py --lowband --who new --ess 1 2 --thresholds FILL (U2 report)
#     Q9.sitedr       CPU: step9_envs.py sitedr (site-DR report rows; report only)
#   --block es34      REFUSED (nothing launched) unless results/step9/gates_es12.json was read on the pinned fill sha
#                     and reads verdicts b == PASS and c == PASS. Then E.check (as Q9.check), 16 rows (primaries + _flat
#                     twins at es3-4, both teachers, site_row.sh with NO recorder args -- banks are es1-only), E.read
#                     (readout_v1_2.py --gates es34)
# A row whose slot (lr/NAME/SCENARIO/seed00k) already holds a complete stamp (tp_row.json) is SKIPPED (one complete
# stamp per slot), which is what makes --from restarts safe. Every row strips site_keys.eval_strip_keys() (19). After
# every SITE9_new / SITE9_newrl row: step9_envs.py idcheck (the frozen file has no ckpts.new); a FAIL stops the queue.
# A failed row is counted and the queue goes on (the read then says INCOMPLETE), except the canary and idcheck.
# Sentinels "Q9 <label> rc=<n>"; last line "QUEUE_STEP9_DONE fail=<n>" (es12) / "QUEUE_STEP9_ES34_DONE fail=<n>".
# Watcher (log sentinel, never pgrep):  until grep -qE '^QUEUE_STEP9(_ES34)?_DONE' LOG; do sleep 60; done
#   queue_step9.sh [--block es12|es34] [--from LABEL] [--dry-run] [--list]
set -u
EXP=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)                      # CAMP
W=$(cd "$EXP/../../../../../.." && pwd)                                     # this worktree's root
E=parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments
PY=/home/nickmagus/krabby/isaac_venv/bin/python
GATE=$EXP/scripts/isaac_gate.sh
ENVS6=$EXP/scripts/step6_envs.py
S9=$EXP/scripts/step9_envs.py
OUT=/home/nickmagus/krabby/krabby-research/parkour/outputs/site_teacher
ROWS=$OUT/rows
LOGD=$OUT/logs
RES=$EXP/results/step9
PROBED=$EXP/results/probes
FILL=$EXP/thresholds_site_v1_2_fill9.json
FILL_SHA=0c983169baf95899d16e437bcfb6c8bc2712ec8d2c01ac356e351290604a3c37      # = the CHARTER step-9 fill entry
RO_SHA=d9d1ee7e1791bbeeba1e83655efaa0f102a91423435930d62ed41075e52e4c83        # readout.py, frozen (step8_early_lines)
RO12_SHA=7d68db673d10d3335934d050d1be7c295c2be4ce829219f998a443b5485cddf0      # readout_v1_2.py (CHARTER 2026-10-30)
TSTAR=/home/nickmagus/krabby/krabby-research/parkour/logs/rsl_rl/crab_hex_omni_teacher/2026-10-22_11-14-00_seed19_X08_p3b_A15pB/model_25992.pt
NEWCK=$W/parkour/logs/rsl_rl/crab_hex_omni_teacher/2026-10-31_09-56-26_seed19_X08_p3b_A15pB/model_28992.pt
F19E=$W/$E/2026-10-16_task4_pipeline/F19/envs                                 # T*'s eval envs
AE=$EXP/chain/A/envs                                                          # SITE9_new's (= F19's + the 3 layout keys)
P2=$W/$E/2026-10-07_omni_phase2/scenarios_p2.yaml
SUITEMAN=$W/$E/eval/scenarios_omni.yaml
SIDEMAN=$W/$E/2026-09-28_side_bisect/scenarios_side_lr.yaml
SITEMAN=$EXP/manifests/scenarios_site.yaml
LOWMAN=$EXP/manifests/scenarios_site_lowband.yaml
SDRMAN=$EXP/manifests/scenarios_site_sitedr.yaml
TSITE=$EXP/envs/tstar.site_eval.env
NSITE=$EXP/envs/site9_new.site_eval.env
SPLAY=Isaac-Crab-Hex-Omni-Student-Play-v0
CATS=stand,fwd,side,back,diag,turn,move_turn
TNAME=SITE9_tstar
NNAME=SITE9_new
RLNAME=SITE9_newrl
PRIM="trench ledge_down"
SEC="pits ledge_up terraces snags rubble"
ROWTMO=2400
DDC=/home/nickmagus/krabby/isaac_venv/lib/python3.11/site-packages/isaacsim/kit/cache/DerivedDataCache
DDC_MAX_GB=110   # 69 GiB at launch (+0 over the last 24 h of rows), 188 GB disk free; a corrupt DDC balloons ~2.4 GB/s
export PYTHONPATH=$W/parkour/parkour_tasks:$W/parkour
export PYTHONDONTWRITEBYTECODE=1
unset TP_LEVEL_FILE TP_STRIP_KEYS TP_REC_ARGS TP_ROW_DRY TP_ROW_TIMEOUT KIT_LEVEL_FILE KIT_RUN_DRY KIT_TIMEOUT

BLOCK=es12; FROM=""; DRY=0; LIST=0
while [ $# -gt 0 ]; do
  case "$1" in
    --block) BLOCK=${2:-}; shift 2 ;;
    --from) FROM=${2:-}; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    --list) LIST=1; shift ;;
    *) echo "bad option $1"; exit 2 ;;
  esac
done
case "$BLOCK" in es12|es34) ;; *) echo "--block must be es12 or es34"; exit 2 ;; esac
DONE_TAG=QUEUE_STEP9_DONE; [ "$BLOCK" = es34 ] && DONE_TAG=QUEUE_STEP9_ES34_DONE

# ---- the run order: one entry per launch / CPU step   LABEL|HOW|WHO|ENV_FILE|MANIFEST|SCENARIO|ES|REC|CATS
#      HOW gate (gate_row.sh) | site (site_row.sh) | cpu (a function below); WHO tstar | new | rl
SEQ=()
add() { SEQ+=("$1|$2|${3:-}|${4:-}|${5:-}|${6:-}|${7:-}|${8:-}|${9:-}"); }
if [ "$BLOCK" = es12 ]; then
  add Q9.check cpu
  # == SITE9_new canary FIRST (CHARTER 2026-10-31 step-9 launch entry: a reorder only): the first v2 site_row.sh row and
  #    its pairing check against T*'s existing SITE9_tstar trench es1 row, so a canary FAIL costs one row, not the 28 T*
  #    rows a code move would force to re-run
  add N.site_trench.es1 site new "$NSITE" "$SITEMAN" site_trench__omni 1 --banks
  add N.canary cpu
  # == SITE9_tstar (PLAN_rev1 R9 first; T*'s step-6 launchers and recorder args). EVERY T* slot the read needs is
  #    listed: the 12 R4 / R6 rows already complete at 525161a7 are SKIPPED (the skip line proves the slot), the 28
  #    others run. Gating rows first:
  for es in 1 2 3 4; do add "T.field_hard.es$es" gate tstar "$F19E/p3b.field_hard.env" "$P2" field_hard__omni "$es"; done
  for es in 1 2; do add "T.field_light.es$es" site tstar "$F19E/p3b.field_light.env" "$P2" field_light__omni "$es"; done
  for r in ring_obst field_turn; do for es in 1 2; do
    add "T.$r.es$es" gate tstar "$F19E/p3b.$r.env" "$P2" "${r}__omni" "$es"; done; done
  add T.suite.es1 site tstar "$F19E/p3b.env" "$SUITEMAN" suite__omni 1 --banks cats     # gate a suite + T*'s gate-d pool
  for k in $PRIM blockers; do
    add "T.site_$k.es1" site tstar "$TSITE" "$SITEMAN" "site_${k}__omni" 1 --banks       # es1 present (R4)
    add "T.site_$k.es2" site tstar "$TSITE" "$SITEMAN" "site_${k}__omni" 2               # blockers es2 present (R6)
  done
  for k in $PRIM; do for es in 1 2; do
    add "T.site_${k}_flat.es$es" site tstar "$TSITE" "$SITEMAN" "site_${k}__omni_flat" "$es"; done; done
  for k in site_trench_d00_03 site_ledge_down_d00_03; do                                  # gate a shallow lines
    add "T.$k.es1" site tstar "$TSITE" "$LOWMAN" "${k}__omni" 1 --banks                  # present (R4)
    add "T.$k.es2" site tstar "$TSITE" "$LOWMAN" "${k}__omni" 2                          # trench present (R6)
  done
  # -- report-only T* rows (U2 d 0.3-0.6; secondary report)
  for k in site_trench_d03_06 site_ledge_down_d03_06; do
    add "T.$k.es1" site tstar "$TSITE" "$LOWMAN" "${k}__omni" 1 --banks                  # present (R4)
    add "T.$k.es2" site tstar "$TSITE" "$LOWMAN" "${k}__omni" 2
  done
  for k in $SEC; do
    add "T.site_$k.es1" site tstar "$TSITE" "$SITEMAN" "site_${k}__omni" 1 --banks       # ledge_up present (R4)
    add "T.site_$k.es2" site tstar "$TSITE" "$SITEMAN" "site_${k}__omni" 2
  done
  # == SITE9_new (the canary ran first, above)
  # -- gating rows
  add N.site_ledge_down.es1 site new "$NSITE" "$SITEMAN" site_ledge_down__omni 1 --banks
  for k in $PRIM; do add "N.site_$k.es2" site new "$NSITE" "$SITEMAN" "site_${k}__omni" 2; done
  for k in $PRIM; do for es in 1 2; do
    add "N.site_${k}_flat.es$es" site new "$NSITE" "$SITEMAN" "site_${k}__omni_flat" "$es"; done; done
  add N.suite.es1 site new "$AE/p3b.env" "$SUITEMAN" suite__omni 1 --banks cats
  add N.suite.es2 site new "$AE/p3b.env" "$SUITEMAN" suite__omni 2 "" cats
  for es in 1 2; do add "N.suite_flat.es$es" gate new "$AE/p3b.env" "$SITEMAN" suite__omni_flat "$es" "" cats; done
  add N.site_blockers.es1 site new "$NSITE" "$SITEMAN" site_blockers__omni 1 --banks
  add N.site_blockers.es2 site new "$NSITE" "$SITEMAN" site_blockers__omni 2
  for es in 1 2 3 4; do add "N.field_hard.es$es" gate new "$AE/p3b.field_hard.env" "$P2" field_hard__omni "$es"; done
  for es in 1 2; do add "N.field_light.es$es" site new "$AE/p3b.field_light.env" "$P2" field_light__omni "$es"; done
  for r in ring_obst field_turn; do for es in 1 2; do
    add "N.$r.es$es" gate new "$AE/p3b.$r.env" "$P2" "${r}__omni" "$es"; done; done
  add N.side22.es1 gate new "$AE/p3b.env" "$SIDEMAN" side22_25lr__omni 1
  for k in site_trench_d00_03 site_ledge_down_d00_03; do
    add "N.$k.es1" site new "$NSITE" "$LOWMAN" "${k}__omni" 1 --banks
    add "N.$k.es2" site new "$NSITE" "$LOWMAN" "${k}__omni" 2
  done
  # -- report-only SITE9_new rows (U2, secondary report, site DR)
  for k in site_trench_d03_06 site_ledge_down_d03_06; do
    add "N.$k.es1" site new "$NSITE" "$LOWMAN" "${k}__omni" 1 --banks
    add "N.$k.es2" site new "$NSITE" "$LOWMAN" "${k}__omni" 2
  done
  for k in $SEC; do
    add "N.site_$k.es1" site new "$NSITE" "$SITEMAN" "site_${k}__omni" 1 --banks
    add "N.site_$k.es2" site new "$NSITE" "$SITEMAN" "site_${k}__omni" 2
  done
  for k in $PRIM; do for es in 1 2; do
    add "N.site_${k}_sitedr.es$es" site new "$NSITE" "$SDRMAN" "site_${k}__omni_sitedr" "$es"; done; done
  # == the PLAN step-9 class-check relaunches (same launcher and args as the originals, another NAME)
  for k in $PRIM; do add "RL.site_$k.es1" site rl "$NSITE" "$SITEMAN" "site_${k}__omni" 1 --banks; done
  add RL.field_hard.es1 gate rl "$AE/p3b.field_hard.env" "$P2" field_hard__omni 1
  add Q9.probes cpu; add Q9.classes cpu; add Q9.read cpu; add Q9.lowband cpu; add Q9.sitedr cpu
else
  add E.check cpu
  for es in 3 4; do for k in $PRIM; do
    add "E.T.site_$k.es$es" site tstar "$TSITE" "$SITEMAN" "site_${k}__omni" "$es"
    add "E.T.site_${k}_flat.es$es" site tstar "$TSITE" "$SITEMAN" "site_${k}__omni_flat" "$es"
  done; done
  for es in 3 4; do for k in $PRIM; do
    add "E.N.site_$k.es$es" site new "$NSITE" "$SITEMAN" "site_${k}__omni" "$es"
    add "E.N.site_${k}_flat.es$es" site new "$NSITE" "$SITEMAN" "site_${k}__omni_flat" "$es"
  done; done
  add E.read cpu
fi
ALL=""; for s in "${SEQ[@]}"; do ALL="$ALL ${s%%|*}"; done
if [ "$LIST" = 1 ]; then for s in "${SEQ[@]}"; do echo "$s"; done; exit 0; fi
if [ -n "$FROM" ]; then case " $ALL " in *" $FROM "*) ;; *) echo "--from '$FROM' is not a label of block $BLOCK:$ALL"; exit 2 ;; esac; fi
on=0; [ -z "$FROM" ] && on=1
want() { [ "$1" = "$FROM" ] && on=1; [ "$on" = 1 ]; }
fail=0
q9() { echo "Q9 $1 rc=$2${3:+ $3}"; [ "$2" = 0 ] || fail=$((fail + 1)); }
done_exit() { echo "$DONE_TAG fail=$fail${1:+ ($1)}"; exit "${2:-0}"; }
[ "$DRY" = 1 ] || mkdir -p "$LOGD" "$ROWS" "$RES" "$PROBED"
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
name_of() { case "$1" in tstar) echo "$TNAME" ;; new) echo "$NNAME" ;; rl) echo "$RLNAME" ;; esac; }
ck_of() { case "$1" in tstar) echo "$TSTAR" ;; *) echo "$NEWCK" ;; esac; }
sha_is() { [ "$(sha256sum "$1" 2>/dev/null | cut -d' ' -f1)" = "$2" ]; }

# ---- one eval row: LABEL HOW WHO ENV_FILE MANIFEST SCENARIO ES REC CATS   (STRIP always)
row() {
  local label=$1 how=$2 who=$3 envf=$4 man=$5 sc=$6 es=$7 rec=$8 cats=$9
  local name ck extra=() launcher="$W/$E/tools/pipeline/gate_row.sh"
  name=$(name_of "$who"); ck=$(ck_of "$who")
  [ "$how" = site ] && launcher="$EXP/scripts/site_row.sh"
  [ "$cats" = cats ] && extra=(--trained-categories "$CATS")
  local have; have=$(stamp_of "$name" "$sc" "$es")
  if [ -n "$have" ]; then
    if [ "$DRY" = 1 ]; then echo "# [$label] NOTE: slot already complete ($have); a real run skips it"
    else q9 "$label" 0 "(slot already complete: $have; skipped)"; return 0; fi
  fi
  local clog=stdout r gb
  if [ "$DRY" = 1 ]; then
    cpu "$ENVS6" compose --env-file "$envf" --manifest "$man" --scenario "$sc" --strip $STRIP 2>&1 | tail -1; r=${PIPESTATUS[0]}
  else
    clog=$(newlog "$LOGD/$label.compose.log")
    cpu "$ENVS6" compose --env-file "$envf" --manifest "$man" --scenario "$sc" --strip $STRIP > "$clog" 2>&1; r=$?
    tail -1 "$clog" | sed 's/^/  /'
  fi
  if [ "$r" != 0 ]; then q9 "$label" 7 "(composed env refused; $clog)"; return 7; fi
  gb=$(du -s --block-size=1G "$DDC" 2>/dev/null | cut -f1); gb=${gb:-0}
  if [ "$gb" -gt "$DDC_MAX_GB" ]; then q9 "$label" 5 "(Kit DerivedDataCache ${gb} GB > $DDC_MAX_GB: quarantine it first)"
    done_exit "DerivedDataCache too big: queue stopped before $label" 1; fi
  TP_OUT=$ROWS TP_STRIP_KEYS="$STRIP" TP_REC_ARGS="$rec" TP_ROW_DRY=$DRY TP_ROW_TIMEOUT=$ROWTMO gate "$label" bash "$launcher" \
    "$name" "$ck" "$envf" "$man" "$sc" "$es" --task "$SPLAY" --policy-role teacher ${extra[@]+"${extra[@]}"}
  r=$?
  if [ "$r" = 0 ] && [ "$DRY" != 1 ] && [ "$who" != tstar ]; then   # the frozen file has no ckpts.new: check it here
    cpu "$S9" idcheck "$(stamp_of "$name" "$sc" "$es")" | sed 's/^/  /'
    [ "${PIPESTATUS[0]}" = 0 ] || { q9 "$label" 6 "(identity check failed)"; done_exit "SITE9_new identity check failed at $label: queue stopped" 1; }
  fi
  q9 "$label" "$r" "$([ "$DRY" = 1 ] || echo "stamp=$(stamp_of "$name" "$sc" "$es")")"
  return $r
}

# ---- CPU steps
pre_check() {  # LABEL: the audits before any launch (always run, a --from restart included)
  local label=$1 r=0 x
  if [ "$DRY" = 1 ]; then cpu "$ENVS6" check | tail -1; x=${PIPESTATUS[0]}
  else cpu "$ENVS6" check > "$(newlog "$LOGD/$label.step6.log")" 2>&1; x=$?; tail -1 "$LOGD/$label.step6.log"; fi
  [ "$x" = 0 ] || r=1
  cpu "$EXP/scripts/build_check.py" | tail -1; [ "${PIPESTATUS[0]}" = 0 ] || r=1     # the live build is the p3b head's
  cpu "$EXP/scripts/make_thresholds_v1_2.py" --check | tail -1; [ "${PIPESTATUS[0]}" = 0 ] || r=1
  if [ -f "$FILL" ] && sha_is "$FILL" "$FILL_SHA"; then
    if [ "$DRY" = 1 ]; then cpu "$EXP/scripts/make_step9_fill.py" --check "$FILL" | tail -1; x=${PIPESTATUS[0]}
    else cpu "$EXP/scripts/make_step9_fill.py" --check "$FILL" --json "$(newlog "$RES/fill_check.$label.json")" | tail -1
      x=${PIPESTATUS[0]}; fi
    [ "$x" = 0 ] || r=1
  else echo "  fill copy $FILL missing or sha256 != pinned $FILL_SHA"; r=1; fi
  if [ "$DRY" = 1 ]; then cpu "$S9" check | tail -1; x=${PIPESTATUS[0]}
  else cpu "$S9" check > "$(newlog "$LOGD/$label.step9.log")" 2>&1; x=$?; tail -1 "$LOGD/$label.step9.log"; fi
  [ "$x" = 0 ] || r=1
  sha_is "$EXP/scripts/readout.py" "$RO_SHA" || { echo "  readout.py is not at its frozen sha256 $RO_SHA"; r=1; }
  sha_is "$EXP/scripts/readout_v1_2.py" "$RO12_SHA" || { echo "  readout_v1_2.py is not at sha256 $RO12_SHA"; r=1; }
  q9 "$label" "$r"; [ "$r" = 0 ] || done_exit "$label failed: nothing launched" 1
}
es34_allowed() {  # decision 3: es3-4 only if gates b AND c both PASS at es1-2 (read on the pinned fill)
  cpu -c "import json,sys;d=json.load(open(sys.argv[1]));v=d.get('verdicts') or {};s=(d.get('roots') or {}).get('thresholds_sha256')
ok=s==sys.argv[2] and v.get('b')=='PASS' and v.get('c')=='PASS'
print(f\"Q9 ES34 allowed={'yes' if ok else 'no'} b={v.get('b')} c={v.get('c')} a={v.get('a')} d={v.get('d')} e={v.get('e')} fill_sha_ok={s==sys.argv[2]}\");sys.exit(0 if ok else 1)" \
    "$RES/gates_es12.json" "$FILL_SHA" 2>/dev/null
}
canary() {
  local r
  if [ "$DRY" = 1 ]; then echo "# [N.canary] $PY -I $S9 canary --fill $FILL   (STOPS the queue unless CANARY OK)"; r=0
  else cpu "$S9" canary --fill "$FILL" > "$(newlog "$LOGD/N.canary.log")" 2>&1; r=$?; sed 's/^/  /' "$LOGD/N.canary.log"; fi
  q9 N.canary "$r"
  [ "$r" = 0 ] || done_exit "CANARY: SITE9_new site rows do not pair with SITE9_tstar's (build / launcher / layers / spawns): queue stopped" 1
}
probes() {
  local r=0 who name ck k sc
  for who in tstar new; do
    name=$(name_of "$who"); ck=$(ck_of "$who")
    for k in $PRIM; do
      sc=site_${k}__omni
      if [ "$DRY" = 1 ]; then echo "# [Q9.probes] $PY -I $EXP/scripts/probes.py --ckpt $ck --bank-dir <$name $sc es1>/site_rec --kind $k --ref-bank-dir <$name suite__omni es1>/site_rec --ig --out $PROBED/$name.$sc.es1.json"
      else
        cpu "$EXP/scripts/probes.py" --ckpt "$ck" --bank-dir "$(stamp_of "$name" "$sc" 1)/site_rec" --kind "$k" \
          --ref-bank-dir "$(stamp_of "$name" suite__omni 1)/site_rec" --ig --out "$PROBED/$name.$sc.es1.json" \
          > "$(newlog "$LOGD/Q9.probes.$name.$k.log")" 2>&1 || r=$?
        grep '^PROBES' "$LOGD/Q9.probes.$name.$k.log" | sed 's/^/  /'
      fi
    done
  done
  q9 Q9.probes "$r"
}
classes() {
  local r=0 k
  for k in $PRIM; do
    if [ "$DRY" = 1 ]; then echo "# [Q9.classes] $PY -I $EXP/scripts/rec_pair_cmp.py --wrapped <$RLNAME site_${k}__omni es1> --unwrapped <$NNAME site_${k}__omni es1> --out $RES/class_rec_$k.json"
    else
      cpu "$EXP/scripts/rec_pair_cmp.py" --wrapped "$(stamp_of "$RLNAME" "site_${k}__omni" 1)" \
        --unwrapped "$(stamp_of "$NNAME" "site_${k}__omni" 1)" --out "$RES/class_rec_$k.json" \
        > "$(newlog "$LOGD/Q9.classes.$k.log")" 2>&1 || r=$?
      tail -1 "$LOGD/Q9.classes.$k.log" | sed 's/^/  /'
    fi
  done
  if [ "$DRY" = 1 ]; then echo "# [Q9.classes] $PY -I $S9 classes --fill $FILL --rl-name $RLNAME --out $RES/classes.json"
  else cpu "$S9" classes --fill "$FILL" --rl-name "$RLNAME" --out "$RES/classes.json" > "$(newlog "$LOGD/Q9.classes.log")" 2>&1 || r=$?
    sed 's/^/  /' "$LOGD/Q9.classes.log"; fi
  q9 Q9.classes "$r" "(report: a class difference is disclosed, never a gate; json=$RES/classes.json)"
}
read_gates() {  # LABEL es12|es34
  local label=$1 which=$2 r
  if [ "$DRY" = 1 ]; then echo "# [$label] $PY -I $EXP/scripts/readout_v1_2.py --gates $which --thresholds $FILL --rows-root $ROWS/lr --out $RES/gates_$which.json"; r=0
  else
    cpu "$EXP/scripts/readout_v1_2.py" --gates "$which" --thresholds "$FILL" --rows-root "$ROWS/lr" --out "$RES/gates_$which.json" \
      > "$(newlog "$LOGD/$label.log")" 2>&1; r=$?
    sed 's/^/  /' "$LOGD/$label.log"
    cpu -c "import json,sys;d=json.load(open(sys.argv[1]));s=(d.get('roots') or {}).get('thresholds_sha256');print('  roots.thresholds_sha256', s, 'OK' if s==sys.argv[2] else 'MISMATCH');sys.exit(0 if s==sys.argv[2] else 9)" \
      "$RES/gates_$which.json" "$FILL_SHA" || r=9
  fi
  q9 "$label" "$r" "json=$RES/gates_$which.json"
  if [ "$which" = es12 ] && [ "$DRY" != 1 ]; then es34_allowed; fi
}
lowband() {
  local r
  if [ "$DRY" = 1 ]; then echo "# [Q9.lowband] $PY -I $EXP/scripts/readout.py --lowband --who new --ess 1 2 --thresholds $FILL --rows-root $ROWS/lr --out $RES/lowband_new.json"; r=0
  else cpu "$EXP/scripts/readout.py" --lowband --who new --ess 1 2 --thresholds "$FILL" --rows-root "$ROWS/lr" \
      --out "$RES/lowband_new.json" > "$(newlog "$LOGD/Q9.lowband.log")" 2>&1; r=$?; tail -30 "$LOGD/Q9.lowband.log" | sed 's/^/  /'; fi
  q9 Q9.lowband "$r" "(report only; json=$RES/lowband_new.json)"
}
sitedr() {
  local r
  if [ "$DRY" = 1 ]; then echo "# [Q9.sitedr] $PY -I $S9 sitedr --fill $FILL --out $RES/sitedr_report.json"; r=0
  else cpu "$S9" sitedr --fill "$FILL" --out "$RES/sitedr_report.json" > "$(newlog "$LOGD/Q9.sitedr.log")" 2>&1; r=$?
    sed 's/^/  /' "$LOGD/Q9.sitedr.log"; fi
  q9 Q9.sitedr "$r" "(report only; json=$RES/sitedr_report.json)"
}

echo "QUEUE_STEP9 start $(date -Is) block=$BLOCK from='${FROM:-}' dry=$DRY out=$OUT fill=$FILL"
if [ "$BLOCK" = es34 ]; then   # decision 3, checked BEFORE anything else (a --from restart included)
  if [ "$DRY" = 1 ] && [ ! -f "$RES/gates_es12.json" ]; then echo "# [E.gate] (dry) no $RES/gates_es12.json yet: a real run refuses"
  else es34_allowed || done_exit "es3-4 not allowed: decision 3 needs gates b AND c PASS at es1-2 on the pinned fill (nothing launched)" 1; fi
fi
for s in "${SEQ[@]}"; do
  IFS='|' read -r label how who envf man sc es rec cats <<< "$s"
  case "$how" in
    cpu)
      case "$label" in
        Q9.check|E.check) want "$label" >/dev/null; pre_check "$label" ;;      # always, a --from restart included
        N.canary) want N.canary >/dev/null; canary ;;                          # always once reached (CPU, cheap)
        Q9.probes) want Q9.probes && probes ;;
        Q9.classes) want Q9.classes && classes ;;
        Q9.read) want Q9.read && read_gates Q9.read es12 ;;
        E.read) want E.read && read_gates E.read es34 ;;
        Q9.lowband) want Q9.lowband && lowband ;;
        Q9.sitedr) want Q9.sitedr && sitedr ;;
      esac ;;
    *)
      want "$label" || continue
      row "$label" "$how" "$who" "$envf" "$man" "$sc" "$es" "$rec" "$cats"
      r=$?
      if [ "$label" = N.site_trench.es1 ] && [ "$r" != 0 ] && [ "$DRY" != 1 ]; then
        done_exit "the canary row (first v2 site_row.sh row) failed: queue stopped" 1; fi ;;
  esac
done
done_exit
