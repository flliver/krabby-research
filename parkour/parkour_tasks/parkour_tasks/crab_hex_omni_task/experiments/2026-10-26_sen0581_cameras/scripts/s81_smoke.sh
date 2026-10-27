#!/bin/bash
# SEN0581 campaign PLAN step 5: the s81 rig's Isaac smoke + correctness checks (s81_smoke.py). WRITTEN, NOT YET RUN.
# One Isaac process at a time (waits while any Isaac python runs), each in a memory-capped scope, headless, every
# KRABBY_* knob set in the LAUNCH env before Kit starts (memory: eval-process-state-sensitivity) -- the env is EXACTLY
# the row env file (default: the F19 T* p3b row env) plus the camera knobs of that run, with every other KRABBY_*
# variable removed. Runs from <checkout>/parkour with this checkout's code on PYTHONPATH (the venv's editable install
# points at the MAIN checkout).
#
#   s81_smoke.sh [OUTDIR] [ENV_FILE]
#     OUTDIR    default <campaign>/smoke/<UTC time>
#     ENV_FILE  KEY=VALUE lines (default 2026-10-16_task4_pipeline/F19/envs/p3b.env)
#
# Runs (each writes <OUTDIR>/<name>.json with "complete": true LAST, and <OUTDIR>/<name>.log):
#   geom      R_S1_E1, sensor/timing/extrinsics OFF  --check a b c   8 envs, 150 steps (18 lazy probe cameras)
#   bench_b1  R_S1_E1, sensor on, BINN 1             --check d       192 envs (16 eager probe cameras)
#   bench_b2  R_S1_E1, sensor on, BINN 2             --check d       192 envs
#   timing    R_S2_E1, sensor/timing/extrinsics on   --check e       32 envs, 300 steps, 2 s episodes
# The v0 BITWISE replay (PLAN step 5, done criterion 1) is NOT here: replay one recorded F19 student eval row on the
# v0 rig through the existing eval path (gate_row.sh, the saved row's manifest shape and seed) and compare the raw npz.
# Run the bench with no other GPU job up (PLAN audit item 16). Prints "S81SMOKE END ..." as its last line.
set -u
R=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../../../.." && pwd)  # this checkout's root, from the script's own location
CAMP=$R/parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-10-26_sen0581_cameras
SMOKE=$CAMP/scripts/s81_smoke.py
PY=/home/nickmagus/krabby/isaac_venv/bin/python
PYP=$R/parkour/parkour_tasks:$R/parkour:$R/parkour/parkour_tasks/parkour_tasks/crab_hex_forward_task/scripts
OUT=${1:-$CAMP/smoke/$(date -u +%Y%m%dT%H%M%SZ)}
ENVF=${2:-$R/parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-10-16_task4_pipeline/F19/envs/p3b.env}
CAP="systemd-run --user --scope -q -p MemoryMax=45G -p MemorySwapMax=0"
ISAAC_PAT='^[^ ]*[i]saac_venv/bin/python3?( -[^ ]+)* [^ ]*(run_phases|run_candidates|eval_crab_hex_gait|train|play|play_stream_video|record_categories|crab_hex_phase_cfg_dump|sh_[A-Za-z0-9_]+|sn_[A-Za-z0-9_]+|s81_[A-Za-z0-9_]+|t4_[A-Za-z0-9_]+)\.py'

ENVF=$(realpath -m -- "$ENVF")
OUT=$(realpath -m -- "$OUT")
[ -f "$ENVF" ] || { echo "S81SMOKE END rc=2 (no env file $ENVF)"; exit 2; }
mkdir -p "$OUT"
envs=$(grep -E '^KRABBY_[A-Z0-9_]+=' "$ENVF" | grep -vE '^KRABBY_OMNI_(CAMERA_RIG|S81_[A-Z_]+)=' | tr '\n' ' ')
unset_args=$(env | grep -oE '^KRABBY_[A-Z0-9_]+' | sed 's/^/-u /' | tr '\n' ' ')

run() {  # run NAME "CAMERA KNOBS" SMOKE-ARGS...   (S81SMOKE_ONLY="geom timing" runs only the named runs)
  local name=$1 knobs=$2; shift 2
  case " ${S81SMOKE_ONLY:-$name} " in *" $name "*) ;; *) return 0 ;; esac
  while ps -eo args | grep -qE "$ISAAC_PAT"; do sleep 20; done
  echo "S81SMOKE RUN $name knobs=[$knobs] start $(date -Is)"
  ( cd "$R/parkour" && env $unset_args OMNI_KIT_ACCEPT_EULA=yes TERM=xterm PYTHONUNBUFFERED=1 PYTHONPATH="$PYP" \
      $envs $knobs $CAP timeout 3600 "$PY" -u "$SMOKE" --headless --out "$OUT/$name.json" "$@" ) > "$OUT/$name.log" 2>&1
  local rc=$?
  # success is the JSON's, never the exit code alone
  if [ "$rc" = 0 ] && ! python3 -c "import json,sys;sys.exit(0 if json.load(open(sys.argv[1])).get('complete') else 1)" \
      "$OUT/$name.json" 2>/dev/null; then rc=8; fi
  echo "S81SMOKE RUN $name rc=$rc end $(date -Is)"
  return $rc
}

fail=0
run geom "KRABBY_OMNI_CAMERA_RIG=R_S1_E1 KRABBY_OMNI_S81_SENSOR=off KRABBY_OMNI_S81_TIMING=off KRABBY_OMNI_S81_EXTRINSICS=off" \
  --check a b c --num-envs 8 --steps 150 || fail=1
run bench_b1 "KRABBY_OMNI_CAMERA_RIG=R_S1_E1 KRABBY_OMNI_S81_BINN=1" --check d --num-envs 192 --steps 120 || fail=1
run bench_b2 "KRABBY_OMNI_CAMERA_RIG=R_S1_E1 KRABBY_OMNI_S81_BINN=2" --check d --num-envs 192 --steps 120 || fail=1
run timing "KRABBY_OMNI_CAMERA_RIG=R_S2_E1" --check e --num-envs 32 --steps 300 --episode-s 2.0 || fail=1
python3 - "$OUT" <<'EOF'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
for p in sorted(out.glob("*.json")):
    j = json.loads(p.read_text())
    checks = {k: v.get("pass") for k, v in j.items() if isinstance(v, dict) and "pass" in v}
    print(f"S81SMOKE {p.stem}: complete={j.get('complete')} all_pass={j.get('all_pass')} {checks}")
EOF
echo "S81SMOKE END rc=$fail out=$OUT"
exit $fail
