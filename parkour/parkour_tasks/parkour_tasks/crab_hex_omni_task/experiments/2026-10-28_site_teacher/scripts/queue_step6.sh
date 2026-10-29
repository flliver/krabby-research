#!/bin/bash
# Construction-site teacher PLAN step 6 (GPU), one serial queue (detached; a watcher waits on the last line). Every
# Isaac launch goes through scripts/isaac_gate.sh (flock on CAMP/.isaac.lock + wait while any Isaac python runs), with
# the worktree's code first on PYTHONPATH; the launchers (gate_row.sh, site_row.sh, kit_run.sh) unset every parent
# KRABBY_*, cap memory (systemd scope, MemoryMax=48G, no swap) and bound the wall time with SIGTERM only.
# Binding design: CHARTER 2026-10-28 "step-6 design (frozen now)"; PLAN step 6 + Gates; DESIGN 8, 10.4.
#
#   smokes      (DESIGN 10.4; the queue STOPS at the first failure)
#               smk.check     CPU: step6_envs.py check (env files, knob parsers, preset expansion vs F19's records,
#                             manifest = make_site_manifest.py output, ids, twins, no site training key in any row);
#                             smk.check / A.check / B.check run on EVERY invocation of their stage (--from included)
#               smk.obs_*     obs_dump.py v1 / v2 on the stripped eval env (F19 p3b.field_hard.env) and on it + the
#                             135 kg payload level keys (F19 levels/L135.env), then --compare (v1 vs v2, stripped)
#               smk.dr        site_dr_smoke.py on the chain smoke's env (v2 + site DR at the PLAN doses)
#               smk.pilot     50-it training smoke, PILOT path: resume T* model_25992 with T*'s own training env
#                             (F19 p3b.distill.env = run_phases.train's launch env of X08) + GEOM site (default mix:
#                             flat + legacy field) + site task knobs; obs v1; F19 DR; no site DR; impact OFF
#               smk.chain     50-it training smoke, CHAIN path: from scratch, seed 19, F19 p2a's 2a preset + overlay,
#                             obs v2 + GEOM site + site task knobs + site DR (PLAN doses); KRABBY_EDGE_W=0
#               both training smokes: run_phases.train's command shape (train.py --task Isaac-Crab-Hex-Omni-Teacher-v0
#               --headless --num_envs 256 --seed 19 --max_iterations 50 [--resume --checkpoint T*] --run_name NAME),
#               cwd parkour/; the summary records s/it (Iteration time lines, its 3+), the [KNOB] lines, the final
#               checkpoint, NaN lines and the GPU memory peak
#   neutrality  T* field_hard__omni es1, Student-Play --policy-role teacher, F19 p3b.field_hard.env, scenarios_p2.yaml,
#               neu.checkout (the clean checkout is at 2bcc01ae with no change under parkour/; else nothing launches),
#               interleaved: neu.base1 (CLEAN checkout 2bcc01ae's gate_row.sh), neu.edit1 (this worktree's gate_row.sh;
#               NAME SITE6_tstar: the T* field_hard es1 row of record at the new code), neu.base2, neu.edit2; neu.classes
#               = 2026-10-27_s81_student/scripts/v0_classes.py vs the saved F19 row (raw-npz bitwise classes; a teacher
#               row's npz holds numeric arrays only, so the script is used unchanged) + the code_sha split; neu.rec =
#               the same row through site_row.sh with TP_REC_ARGS=--banks, neu.reccmp = rec_pair_cmp.py (bitwise vs
#               edit1 / edit2). A FAIL stops a chained stage list (PLAN step 6: HALT and find the leak).
#   A           A.check (CPU, as smk.check), then T* on every site row of manifests/scenarios_site.yaml (DIFF 0.6:1.0):
#               es1 with --banks, es2 without (site_row.sh, envs/tstar.site_eval.env); A.suite.es1 --banks
#               (site_row.sh: the saliency reference pool) and A.suite.es2 (site_row.sh, no banks); A.field_light.es1-2
#               (site_row.sh: its crash recorder is the STOP-0 crash-force rule's input); A.field_hard.es2 (gate_row.sh).
#               The validity rows run at BOTH env seeds: readout.py --stop0 reads them at stop0.env_seeds (1-2).
#               Every row NAME SITE6_tstar.
#   B ROW...    (a separate later invocation, alone) T*-flat twins of the given site rows (ids site_<kind>__omni or
#               <kind>; blockers / ramps refused: they cannot qualify at STOP 0) at es1-2 (site_row.sh), plus T*-flat
#               suite es1-2, field_light es1-2, field_hard es1-2 (gate_row.sh). NAME SITE6_tstar.
# A row whose slot (lr/NAME/SCENARIO/seed00k) already holds a complete stamp (tp_row.json) is SKIPPED, so a restart
# never makes a second complete stamp (readout.py: more than one = BAD). Before every row the composed env (env file
# - strip + manifest block) is checked by step6_envs.py compose (no training-only site key; _flat twins carry
# KRABBY_OMNI_SCAN_ABLATE=flat, nothing else does); A / B rows pass TP_STRIP_KEYS = site_keys.eval_strip_keys().
# Outputs: rows $OUT/rows (TP_OUT), logs $OUT/logs, smoke JSONs + summaries $OUT/smokes, neutrality reads
# $OUT/neutrality. Sentinels "Q6 <label> rc=<n>" per launch / check; last line "QUEUE_STEP6_DONE fail=<n>".
#   queue_step6.sh --stage smokes|neutrality|A|B[,STAGE...] [--from LABEL] [--dry-run] [--list] [ROW ...]
#     --dry-run   every launcher in its own dry mode (TP_ROW_DRY=1 / KIT_RUN_DRY=1): prints the composed envs and the
#                 commands; nothing waits, nothing launches, nothing is written under $OUT
#     --list      print the labels of the selected stages (the --from values) and exit
set -u
EXP=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)                      # CAMP
W=$(cd "$EXP/../../../../../.." && pwd)                                     # this worktree's root
E=parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments
B=/tmp/claude-1000/-home-nickmagus-krabby-krabby-research/f57d7025-4aef-4989-b72c-be2878927e96/scratchpad/sitebase
BASE_SHA=2bcc01ae
PY=/home/nickmagus/krabby/isaac_venv/bin/python
GATE=$EXP/scripts/isaac_gate.sh
KIT=$EXP/scripts/kit_run.sh
ENVS6=$EXP/scripts/step6_envs.py
OUT=/home/nickmagus/krabby/krabby-research/parkour/outputs/site_teacher
ROWS=$OUT/rows
LOGD=$OUT/logs
SMK=$OUT/smokes
NEU=$OUT/neutrality
TSTAR=/home/nickmagus/krabby/krabby-research/parkour/logs/rsl_rl/crab_hex_omni_teacher/2026-10-22_11-14-00_seed19_X08_p3b_A15pB/model_25992.pt
TSTAR_ITER=25992
SAVED_TSTAR=/home/nickmagus/krabby/krabby-research/parkour/outputs/omni_plan/task4/F19/lr/T4F19_sel_tstar/field_hard__omni/seed001/2026-10-23_16-23-09
F19E=$E/2026-10-16_task4_pipeline/F19/envs                                   # relative: $W/... or $B/...
P2=$E/2026-10-07_omni_phase2/scenarios_p2.yaml
SUITEMAN=$W/$E/eval/scenarios_omni.yaml
SITEMAN=$EXP/manifests/scenarios_site.yaml
SITE_ENV=$EXP/envs/tstar.site_eval.env
CLASSES=$W/$E/2026-10-27_s81_student/scripts/v0_classes.py
SPLAY=Isaac-Crab-Hex-Omni-Student-Play-v0
TTASK=Isaac-Crab-Hex-Omni-Teacher-v0
CATS=stand,fwd,side,back,diag,turn,move_turn
TNAME=SITE6_tstar
SITE_KINDS="pits trench ledge_down ledge_up terraces snags straddle rubble ramps blockers"
export PYTHONPATH=$W/parkour/parkour_tasks:$W/parkour
export PYTHONDONTWRITEBYTECODE=1
unset TP_LEVEL_FILE TP_STRIP_KEYS TP_REC_ARGS TP_ROW_DRY TP_ROW_TIMEOUT KIT_LEVEL_FILE KIT_RUN_DRY KIT_TIMEOUT

STAGES=""; FROM=""; DRY=0; LIST=0; BROWS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --stage) STAGES=${2:-}; shift 2 ;;
    --from) FROM=${2:-}; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    --list) LIST=1; shift ;;
    --*) echo "bad option $1"; exit 2 ;;
    *) BROWS+=("$1"); shift ;;
  esac
done
STAGES=${STAGES//,/ }
[ -n "$STAGES" ] || { echo "usage: queue_step6.sh --stage smokes|neutrality|A|B[,...] [--from LABEL] [--dry-run] [--list] [ROW ...]"; exit 2; }
for s in $STAGES; do case "$s" in smokes|neutrality|A|B) ;; *) echo "unknown stage '$s'"; exit 2 ;; esac; done
case " $STAGES " in *" B "*) [ "$STAGES" = B ] || { echo "stage B runs alone (it takes STOP-0 row ids)"; exit 2; }
  [ ${#BROWS[@]} -gt 0 ] || { echo "stage B needs the candidate row ids (site_<kind>__omni or <kind>)"; exit 2; } ;;
  *) [ ${#BROWS[@]} -eq 0 ] || { echo "row ids are stage B's arguments only"; exit 2; } ;; esac
prev=""; for s in $STAGES; do   # canonical order only
  case "$prev:$s" in :*|smokes:neutrality|smokes:A|neutrality:A) ;; *) echo "stages must be in the order smokes,neutrality,A"; exit 2 ;; esac
  prev=$s; done

# ---- stage B rows: site_<kind>__omni or <kind>; must have a _flat twin in the manifest; never blockers / ramps
BKINDS=""
for r in "${BROWS[@]}"; do
  k=${r#site_}; k=${k%__omni}
  case " $SITE_KINDS " in *" $k "*) ;; *) echo "stage B: '$r' is not a site row (kinds: $SITE_KINDS)"; exit 2 ;; esac
  case "$k" in blockers|ramps) echo "stage B: '$r' cannot qualify at STOP 0 (blockers: own gate e; ramps: blind-traversable) -- refused"; exit 2 ;; esac
  grep -q "^- id: site_${k}__omni_flat\$" "$SITEMAN" || { echo "stage B: no site_${k}__omni_flat in $SITEMAN"; exit 2; }
  case " $BKINDS " in *" $k "*) ;; *) BKINDS="$BKINDS $k" ;; esac
done

labels() {  # labels STAGE -> the stage's sub-stage labels, in run order
  case "$1" in
    smokes) echo "smk.check smk.obs_v1_stripped smk.obs_v2_stripped smk.obs_v1_payload smk.obs_v2_payload smk.obs_compare smk.dr smk.pilot smk.chain" ;;
    neutrality) echo "neu.checkout neu.base1 neu.edit1 neu.base2 neu.edit2 neu.classes neu.rec neu.reccmp" ;;
    A) local o="A.check" k; for k in $SITE_KINDS; do o="$o A.site_$k.es1 A.site_$k.es2"; done
       echo "$o A.suite.es1 A.suite.es2 A.field_light.es1 A.field_light.es2 A.field_hard.es2" ;;
    B) local o="B.check" k; for k in $BKINDS; do o="$o B.site_${k}_flat.es1 B.site_${k}_flat.es2"; done
       echo "$o B.suite_flat.es1 B.suite_flat.es2 B.field_light_flat.es1 B.field_light_flat.es2 B.field_hard_flat.es1 B.field_hard_flat.es2" ;;
  esac
}
ALL=""; for s in $STAGES; do ALL="$ALL $(labels "$s")"; done
if [ "$LIST" = 1 ]; then printf '%s\n' $ALL; exit 0; fi
if [ -n "$FROM" ]; then case " $ALL " in *" $FROM "*) ;; *) echo "--from '$FROM' is not a label of stages '$STAGES':$ALL"; exit 2 ;; esac; fi
on=0; [ -z "$FROM" ] && on=1
want() { [ "$1" = "$FROM" ] && on=1; [ "$on" = 1 ]; }
fail=0
q6() { echo "Q6 $1 rc=$2${3:+ $3}"; [ "$2" = 0 ] || fail=$((fail + 1)); }
[ "$DRY" = 1 ] || mkdir -p "$LOGD" "$SMK" "$NEU" "$ROWS"
newlog() { [ -e "$1" ] && mv "$1" "$1.$(stat -c %Y "$1")"; echo "$1"; }   # one log per attempt
gate() {  # gate LABEL CMD...  : through the Isaac gate (dry: the launcher's own dry mode, straight to stdout)
  local label=$1; shift
  if [ "$DRY" = 1 ]; then
    echo "# [$label] ${TP_OUT:+TP_OUT=$TP_OUT }${TP_STRIP_KEYS:+TP_STRIP_KEYS=($(echo $TP_STRIP_KEYS | wc -w) keys) }${TP_REC_ARGS:+TP_REC_ARGS=$TP_REC_ARGS }${KIT_LEVEL_FILE:+KIT_LEVEL_FILE=$KIT_LEVEL_FILE }$*"
    "$@"; return $?
  fi
  bash "$GATE" "$(newlog "$LOGD/$label.gate.log")" "$@"
}
cpu() { CUDA_VISIBLE_DEVICES="" "$PY" -I "$@"; }
STRIP=$(cpu "$ENVS6" strip-keys) || { echo "cannot read site_keys.eval_strip_keys()"; exit 1; }
json_pass() { python3 -c "import json,sys;d=json.load(open(sys.argv[1]));sys.exit(0 if d.get('complete') is not False and d.get('pass') is True else 1)" "$1" 2>/dev/null; }
stamp_of() { local d s=""; for d in $(ls -d "$ROWS/lr/$1/$2/$(printf 'seed%03d' "$3")"/*/ 2>/dev/null | sort); do
  [ -f "$d/tp_row.json" ] && s=${d%/}; done; echo "$s"; }
code_sha_of() { python3 -c "import json,sys;print(json.load(open(sys.argv[1]+'/code_state.json'))['code_sha'][:12])" "$1" 2>/dev/null; }

# ---- one eval row: LAUNCHER(gate|site) LABEL CHECKOUT NAME ENV_FILE MANIFEST SCENARIO ES [harness args...]
#      env: REC (site_row recorder options), STRIPK (TP_STRIP_KEYS)
row() {
  local how=$1 label=$2 co=$3 name=$4 envf=$5 man=$6 sc=$7 es=$8; shift 8
  local launcher="$co/$E/tools/pipeline/gate_row.sh"
  [ "$how" = site ] && launcher="$co/$E/2026-10-28_site_teacher/scripts/site_row.sh"
  local have; have=$(stamp_of "$name" "$sc" "$es")
  if [ -n "$have" ]; then
    if [ "$DRY" = 1 ]; then echo "# [$label] NOTE: slot already complete ($have); a real run skips it"
    else q6 "$label" 0 "(slot already complete: $have; skipped)"; return 0; fi
  fi
  local clog=stdout r
  if [ "$DRY" = 1 ]; then
    cpu "$ENVS6" compose --env-file "$envf" --manifest "$man" --scenario "$sc" --strip ${STRIPK:-} 2>&1; r=$?
  else
    clog=$(newlog "$LOGD/$label.compose.log")
    cpu "$ENVS6" compose --env-file "$envf" --manifest "$man" --scenario "$sc" --strip ${STRIPK:-} > "$clog" 2>&1; r=$?
    tail -1 "$clog" | sed 's/^/  /'
  fi
  if [ "$r" != 0 ]; then q6 "$label" 7 "(composed env refused; $clog)"; return 7; fi
  TP_OUT=$ROWS TP_STRIP_KEYS="${STRIPK:-}" TP_REC_ARGS="${REC:-}" TP_ROW_DRY=$DRY gate "$label" bash "$launcher" \
    "$name" "$TSTAR" "$envf" "$man" "$sc" "$es" --task "$SPLAY" --policy-role teacher "$@"
  r=$?
  q6 "$label" "$r" "$([ "$DRY" = 1 ] || echo "stamp=$(stamp_of "$name" "$sc" "$es")")"
  return $r
}

# ---- one Kit smoke script through kit_run.sh: LABEL ENV_FILE TIMEOUT SCRIPT [ARGS...]   (env: LVL = level file)
kit() {
  local label=$1 envf=$2 tmo=$3; shift 3
  KIT_LEVEL_FILE="${LVL:-}" KIT_TIMEOUT=$tmo KIT_RUN_DRY=$DRY gate "$label" bash "$KIT" "$envf" "$@"
}
smoke_stop() { echo "QUEUE_STEP6_DONE fail=$fail (smokes stopped at $1)"; exit 1; }

# ---- the training-smoke read: LABEL NAME LOG T0 EXPECT_CKPT_ITER REQUIRED_KNOB_LINES FORBIDDEN_KNOB_VARS
smoke_read() {
  local label=$1 name=$2 log=$3 t0=$4 want_it=$5 req=$6 forb=$7 bad=0 run d ck n sit nan line v
  run=""; for d in $(ls -d "$W"/parkour/logs/rsl_rl/*/*_"$name" 2>/dev/null | sort); do
    [ "$(stat -c %Y "$d")" -ge "$t0" ] && run=$d; done
  ck=$(ls "$run"/model_*.pt 2>/dev/null | sort -V | tail -1)
  n=$(grep -c 'Iteration time:' "$log")
  sit=$(grep 'Iteration time:' "$log" | tail -n +3 | awk '{gsub("s","",$3); s+=$3; k++} END {if (k) printf "%.3f", s/k}')
  nan=$(grep -ciE 'loss[^:]*: *nan|: nan$' "$log")
  {
    echo "smoke $label ($name): run=$run"
    echo "  final checkpoint: $(basename "${ck:-none}") (want model_$want_it.pt)"
    echo "  Iteration time lines: $n (want >= 50); s/it mean (its 3+): ${sit:-n/a}; first two: $(grep 'Iteration time:' "$log" | head -2 | awk '{print $3}' | tr '\n' ' ')"
    echo "  GPU memory peak MiB: $(cat "$SMK/$name.gpu_peak_mib" 2>/dev/null || echo n/a)"
    echo "  NaN lines: $nan"
    echo "  site telemetry lines (Metrics/base_parkour/site_level/): $(grep -c 'base_parkour/site_level/' "$log")"
    echo "  [KNOB] lines:"; grep -F '[KNOB]' "$log" | sed 's/^.*\[KNOB\]/    [KNOB]/' | sort -u
  } > "$SMK/$name.summary.txt"
  cat "$SMK/$name.summary.txt"
  [ -n "$run" ] || { echo "  FAIL no run dir *_$name newer than the launch"; bad=1; }
  [ "$(basename "${ck:-x}")" = "model_$want_it.pt" ] || { echo "  FAIL final checkpoint is not model_$want_it.pt"; bad=1; }
  [ "$n" -ge 50 ] || { echo "  FAIL $n Iteration time lines (< 50)"; bad=1; }
  [ "$nan" = 0 ] || { echo "  FAIL NaN loss lines"; bad=1; }
  grep -q 'base_parkour/site_level/' "$log" || { echo "  FAIL no Metrics/base_parkour/site_level/ telemetry (site mode not on?)"; bad=1; }
  while IFS= read -r line; do
    [ -n "$line" ] || continue
    grep -qE "\[KNOB\] $line" "$log" || { echo "  FAIL missing [KNOB] line: $line"; bad=1; }
  done <<< "$req"
  for v in $forb; do
    grep -qE "\[KNOB\] $v=" "$log" && { echo "  FAIL a [KNOB] line for $v (must be off on this path)"; bad=1; }
  done
  return $bad
}
TASK_LINES='KRABBY_SITE_PROMOTE=1 consumed
KRABBY_SITE_CRASH_N=50 consumed
KRABBY_SITE_VOID_W=-1\.0 consumed
KRABBY_SITE_EDGE_W=-0\.3 consumed
KRABBY_SITE_BLOCKER_W=-0\.5 consumed
KRABBY_SITE_SLACK=1 consumed
KRABBY_FLAT_TERRAIN_FLAT_FRAC=[^ ]+ ignored \(geometry is site'
DR_LINES='KRABBY_SITE_GROUND_COMBINE=multiply consumed
KRABBY_SITE_FOOT_FRICTION=0\.25:1\.25 consumed
KRABBY_SITE_FOOT_DYN_RATIO=0\.7:1\.0 consumed
KRABBY_SITE_FOOT_RESTITUTION=0:0\.5 consumed
KRABBY_SITE_ACTION_DELAY=0:2 consumed
KRABBY_SITE_PROP_NOISE=1\.0 consumed
KRABBY_SITE_ROD_SCALE=0\.8:1\.2 consumed
KRABBY_SITE_CAM_SCALE=0\.8:1\.2 consumed'
DR_VARS="KRABBY_SITE_GROUND_COMBINE KRABBY_SITE_FOOT_FRICTION KRABBY_SITE_FOOT_DYN_RATIO KRABBY_SITE_FOOT_RESTITUTION KRABBY_SITE_ACTION_DELAY KRABBY_SITE_PROP_NOISE KRABBY_SITE_ROD_SCALE KRABBY_SITE_CAM_SCALE"

# ---- one 50-iteration training smoke: LABEL NAME ENV_FILE WANT_ITER REQ FORB [--resume CKPT]
tsmoke() {
  local label=$1 name=$2 envf=$3 want_it=$4 req=$5 forb=$6; shift 6
  local extra=(); [ "${1:-}" = --resume ] && extra=(--resume --checkpoint "$2")
  local t0; t0=$(date +%s)
  local sampler=""
  if [ "$DRY" != 1 ]; then
    rm -f "$SMK/$name.gpu_peak_mib"
    ( peak=0; while :; do m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)
        [ -n "$m" ] && [ "$m" -gt "$peak" ] && { peak=$m; echo "$peak" > "$SMK/$name.gpu_peak_mib"; }; sleep 2; done ) &
    sampler=$!
  fi
  kit "$label" "$envf" 3600 "$W/parkour/scripts/rsl_rl/train.py" --task "$TTASK" --headless --num_envs 256 --seed 19 \
    --max_iterations 50 "${extra[@]}" --run_name "$name"
  local r=$?
  [ -n "$sampler" ] && { kill "$sampler" 2>/dev/null; wait "$sampler" 2>/dev/null; }
  if [ "$DRY" = 1 ]; then
    echo "# [$label] post-run checks: final model_$want_it.pt, >= 50 'Iteration time' lines, no NaN, site_level telemetry,"
    echo "#   [KNOB] lines required (regex): $(printf '%s' "$req" | tr '\n' '|')"
    echo "#   any [KNOB] line forbidden for: $forb"
    q6 "$label" "$r" "(dry)"; return $r
  fi
  if [ "$r" = 0 ]; then smoke_read "$label" "$name" "$LOGD/$label.gate.log" "$t0" "$want_it" "$req" "$forb"; r=$?
    [ "$r" = 0 ] || r=8; fi
  q6 "$label" "$r" "summary=$SMK/$name.summary.txt"
  return $r
}

run_smokes() {
  local FH=$W/$F19E/p3b.field_hard.env L135=$W/$F19E/levels/L135.env r lay tag
  want smk.check >/dev/null; if :; then   # the CPU audit always runs (a --from restart included)
    if [ "$DRY" = 1 ]; then cpu "$ENVS6" check; r=$?; else cpu "$ENVS6" check > "$(newlog "$LOGD/smk.check.log")" 2>&1; r=$?; tail -1 "$LOGD/smk.check.log"; fi
    q6 smk.check "$r"; [ "$r" = 0 ] || smoke_stop smk.check
  fi
  for tag in stripped payload; do for lay in v1 v2; do
    want "smk.obs_${lay}_${tag}" || continue
    local lvl=""; [ "$tag" = payload ] && lvl=$L135
    LVL=$lvl kit "smk.obs_${lay}_${tag}" "$FH" 1800 "$EXP/scripts/obs_dump.py" --headless --layout "$lay" --tag "$tag" \
      --out "$SMK/obs_dump_${lay}_${tag}.json"
    r=$?
    if [ "$DRY" != 1 ] && [ "$r" = 0 ]; then json_pass "$SMK/obs_dump_${lay}_${tag}.json" || r=8
      grep -E '^\[obs_dump\] (PASS|FAIL)' "$LOGD/smk.obs_${lay}_${tag}.gate.log" | sed 's/^/  /'; fi
    q6 "smk.obs_${lay}_${tag}" "$r" "$([ "$DRY" = 1 ] && echo '(dry)' || echo "json=$SMK/obs_dump_${lay}_${tag}.json")"
    [ "$r" = 0 ] || smoke_stop "smk.obs_${lay}_${tag}"
  done; done
  if want smk.obs_compare; then
    if [ "$DRY" = 1 ]; then echo "# [smk.obs_compare] $PY -I $EXP/scripts/obs_dump.py --compare $SMK/obs_dump_v1_stripped.json $SMK/obs_dump_v2_stripped.json"; r=0
    else cpu "$EXP/scripts/obs_dump.py" --compare "$SMK/obs_dump_v1_stripped.json" "$SMK/obs_dump_v2_stripped.json" \
        > "$(newlog "$LOGD/smk.obs_compare.log")" 2>&1; r=$?
      [ "$r" = 0 ] && { json_pass "$SMK/obs_dump_stripped_compare.json" || r=8; }
      sed 's/^/  /' "$LOGD/smk.obs_compare.log"; fi
    q6 smk.obs_compare "$r"; [ "$r" = 0 ] || smoke_stop smk.obs_compare
  fi
  if want smk.dr; then
    kit smk.dr "$EXP/envs/smoke_chain.train.env" 1800 "$EXP/scripts/site_dr_smoke.py" --headless --out "$SMK/site_dr_smoke.json"
    r=$?
    if [ "$DRY" != 1 ] && [ "$r" = 0 ]; then json_pass "$SMK/site_dr_smoke.json" || r=8
      python3 -c "import json,sys;d=json.load(open(sys.argv[1]));print('  defaulted_knobs:', d.get('defaulted_knobs'))" "$SMK/site_dr_smoke.json"; fi
    q6 smk.dr "$r"; [ "$r" = 0 ] || smoke_stop smk.dr
  fi
  if want smk.pilot; then
    tsmoke smk.pilot SITE6_smoke_pilot "$EXP/envs/smoke_pilot.train.env" $((TSTAR_ITER + 49)) \
      "$TASK_LINES"$'\n''KRABBY_PAYLOAD_KG=0:180' "$DR_VARS KRABBY_OMNI_OBS_LAYOUT KRABBY_SITE_IMPACT KRABBY_OMNI_SCAN_ABLATE" \
      --resume "$TSTAR" || smoke_stop smk.pilot
  fi
  if want smk.chain; then
    tsmoke smk.chain SITE6_smoke_chain "$EXP/envs/smoke_chain.train.env" 49 \
      "$TASK_LINES"$'\n'"$DR_LINES"$'\n''KRABBY_OMNI_OBS_LAYOUT=v2 consumed' \
      "KRABBY_SITE_IMPACT KRABBY_OMNI_SCAN_ABLATE KRABBY_PAYLOAD_KG" || smoke_stop smk.chain
  fi
}

NEU_OK=1
run_neutrality() {
  local r b1 b2 e1 e2 head dirty
  want neu.checkout >/dev/null; if :; then   # always (read-only git): the baseline must be the clean HEAD 2bcc01ae
    head=$(git -C "$B" rev-parse HEAD 2>/dev/null); dirty=$(git -C "$B" status --porcelain --untracked-files=no -- parkour 2>/dev/null | head -3)
    r=0; case "$head" in "$BASE_SHA"*) ;; *) r=2 ;; esac; [ -z "$dirty" ] || r=2
    q6 neu.checkout "$r" "(baseline $B HEAD=${head:-none} changes under parkour/: ${dirty:-none})"
    [ "$r" = 0 ] || { echo "QUEUE_STEP6_DONE fail=$fail (neutrality: the clean baseline checkout is not 2bcc01ae / not clean)"; exit 1; }
  fi
  want neu.base1 && STRIPK="" row gate neu.base1 "$B" SITE6_nbase1 "$B/$F19E/p3b.field_hard.env" "$B/$P2" field_hard__omni 1
  want neu.edit1 && STRIPK="" row gate neu.edit1 "$W" "$TNAME" "$W/$F19E/p3b.field_hard.env" "$W/$P2" field_hard__omni 1
  want neu.base2 && STRIPK="" row gate neu.base2 "$B" SITE6_nbase2 "$B/$F19E/p3b.field_hard.env" "$B/$P2" field_hard__omni 1
  want neu.edit2 && STRIPK="" row gate neu.edit2 "$W" SITE6_nedit2 "$W/$F19E/p3b.field_hard.env" "$W/$P2" field_hard__omni 1
  if want neu.classes; then
    b1=$(stamp_of SITE6_nbase1 field_hard__omni 1); b2=$(stamp_of SITE6_nbase2 field_hard__omni 1)
    e1=$(stamp_of "$TNAME" field_hard__omni 1); e2=$(stamp_of SITE6_nedit2 field_hard__omni 1)
    if [ "$DRY" = 1 ]; then
      echo "# [neu.classes] $PY -I $CLASSES --saved $SAVED_TSTAR --base <SITE6_nbase1 es1> --base <SITE6_nbase2 es1> --edit <$TNAME es1> --edit <SITE6_nedit2 es1> --out $NEU/classes.json"
      echo "#   + code_sha split: base1 == base2 (clean 2bcc01ae), edit1 == edit2 (worktree), base != edit"
      q6 neu.classes 0 "(dry)"
    else
      cpu "$CLASSES" --saved "$SAVED_TSTAR" --base "$b1" --base "$b2" --edit "$e1" --edit "$e2" --out "$NEU/classes.json" \
        > "$(newlog "$LOGD/neu.classes.log")" 2>&1
      r=$?; sed 's/^/  /' "$LOGD/neu.classes.log"
      local cb1 cb2 ce1 ce2; cb1=$(code_sha_of "$b1"); cb2=$(code_sha_of "$b2"); ce1=$(code_sha_of "$e1"); ce2=$(code_sha_of "$e2")
      echo "  code_sha base1=$cb1 base2=$cb2 edit1=$ce1 edit2=$ce2"
      if [ -z "$cb1" ] || [ "$cb1" != "$cb2" ] || [ -z "$ce1" ] || [ "$ce1" != "$ce2" ] || [ "$cb1" = "$ce1" ]; then
        echo "  CODE_SHA split FAIL (want base1 == base2 != edit1 == edit2)"; [ "$r" = 0 ] && r=9; fi
      q6 neu.classes "$r" "json=$NEU/classes.json"; [ "$r" = 0 ] || NEU_OK=0
    fi
  fi
  want neu.rec && STRIPK="" REC=--banks row site neu.rec "$W" SITE6_nrec "$W/$F19E/p3b.field_hard.env" "$W/$P2" field_hard__omni 1
  if want neu.reccmp; then
    if [ "$DRY" = 1 ]; then
      echo "# [neu.reccmp] $PY -I $EXP/scripts/rec_pair_cmp.py --wrapped <SITE6_nrec es1> --unwrapped <$TNAME es1> --unwrapped <SITE6_nedit2 es1> --out $NEU/rec_pair.json"
      q6 neu.reccmp 0 "(dry)"
    else
      cpu "$EXP/scripts/rec_pair_cmp.py" --wrapped "$(stamp_of SITE6_nrec field_hard__omni 1)" \
        --unwrapped "$(stamp_of "$TNAME" field_hard__omni 1)" --unwrapped "$(stamp_of SITE6_nedit2 field_hard__omni 1)" \
        --out "$NEU/rec_pair.json" > "$(newlog "$LOGD/neu.reccmp.log")" 2>&1
      r=$?; sed 's/^/  /' "$LOGD/neu.reccmp.log"; q6 neu.reccmp "$r" "json=$NEU/rec_pair.json"; [ "$r" = 0 ] || NEU_OK=0
    fi
  fi
}

run_check() {  # LABEL: the CPU audit before a row stage
  local r
  if [ "$DRY" = 1 ]; then cpu "$ENVS6" check | tail -3; r=${PIPESTATUS[0]}
  else cpu "$ENVS6" check > "$(newlog "$LOGD/$1.log")" 2>&1; r=$?; tail -1 "$LOGD/$1.log"; fi
  q6 "$1" "$r"; return $r
}

run_A() {
  local k sc es
  want A.check >/dev/null; if :; then run_check A.check || { echo "QUEUE_STEP6_DONE fail=$fail (A.check failed: no row launched)"; exit 1; }; fi
  for k in $SITE_KINDS; do
    sc=site_${k}__omni
    want "A.site_$k.es1" && STRIPK=$STRIP REC=--banks row site "A.site_$k.es1" "$W" "$TNAME" "$SITE_ENV" "$SITEMAN" "$sc" 1
    want "A.site_$k.es2" && STRIPK=$STRIP REC="" row site "A.site_$k.es2" "$W" "$TNAME" "$SITE_ENV" "$SITEMAN" "$sc" 2
  done
  want A.suite.es1 && STRIPK=$STRIP REC=--banks row site A.suite.es1 "$W" "$TNAME" "$W/$F19E/p3b.env" "$SUITEMAN" suite__omni 1 \
    --trained-categories "$CATS"
  want A.suite.es2 && STRIPK=$STRIP REC="" row site A.suite.es2 "$W" "$TNAME" "$W/$F19E/p3b.env" "$SUITEMAN" suite__omni 2 \
    --trained-categories "$CATS"
  for es in 1 2; do   # es1 + es2: STOP 0's validity control and crash-force rule read stop0.env_seeds (1-2)
    want "A.field_light.es$es" && STRIPK=$STRIP REC="" row site "A.field_light.es$es" "$W" "$TNAME" \
      "$W/$F19E/p3b.field_light.env" "$W/$P2" field_light__omni "$es"
  done
  want A.field_hard.es2 && STRIPK=$STRIP row gate A.field_hard.es2 "$W" "$TNAME" "$W/$F19E/p3b.field_hard.env" "$W/$P2" \
    field_hard__omni 2
  return 0
}

run_B() {
  local k es
  want B.check >/dev/null; if :; then run_check B.check || { echo "QUEUE_STEP6_DONE fail=$fail (B.check failed: no row launched)"; exit 1; }; fi
  for k in $BKINDS; do for es in 1 2; do
    want "B.site_${k}_flat.es$es" && STRIPK=$STRIP REC="" row site "B.site_${k}_flat.es$es" "$W" "$TNAME" "$SITE_ENV" "$SITEMAN" \
      "site_${k}__omni_flat" "$es"
  done; done
  for es in 1 2; do   # the validity twins at both env seeds (readout.py --stop0 reads stop0.env_seeds)
    want "B.suite_flat.es$es" && STRIPK=$STRIP row gate "B.suite_flat.es$es" "$W" "$TNAME" "$W/$F19E/p3b.env" "$SITEMAN" \
      suite__omni_flat "$es" --trained-categories "$CATS"
  done
  for es in 1 2; do
    want "B.field_light_flat.es$es" && STRIPK=$STRIP row gate "B.field_light_flat.es$es" "$W" "$TNAME" \
      "$W/$F19E/p3b.field_light.env" "$SITEMAN" field_light__omni_flat "$es"
  done
  for es in 1 2; do
    want "B.field_hard_flat.es$es" && STRIPK=$STRIP row gate "B.field_hard_flat.es$es" "$W" "$TNAME" "$W/$F19E/p3b.field_hard.env" \
      "$SITEMAN" field_hard__omni_flat "$es"
  done
  return 0
}

echo "QUEUE_STEP6 start $(date -Is) stages='$STAGES' from='${FROM:-}' dry=$DRY rows='${BKINDS# }' out=$OUT"
for s in $STAGES; do
  case "$s" in
    smokes) run_smokes ;;
    neutrality) run_neutrality
      if [ "$NEU_OK" != 1 ]; then echo "Q6 neutrality HALT (classes or site_rec pair failed: PLAN step 6 -- find the leak)"
        echo "QUEUE_STEP6_DONE fail=$fail (neutrality HALT; later stages not run)"; exit 1; fi ;;
    A) run_A ;;
    B) run_B ;;
  esac
done
echo "QUEUE_STEP6_DONE fail=$fail"
