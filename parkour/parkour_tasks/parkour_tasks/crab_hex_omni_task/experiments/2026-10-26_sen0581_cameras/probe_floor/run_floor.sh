#!/bin/bash
# SEN0581 campaign PLAN step 9: the FLOOR-STRIKE probe. Runs the parts SERIALLY, each Isaac launch through
# scripts/isaac_gate.sh (exclusive lock, waits for any other Isaac python) with the gate_row.sh env discipline:
# every ambient KRABBY_* removed, the env = EXACTLY the part's composed row env file (or none, part c, whose driver
# replaces KRABBY_* from the walker's REFS stamp before Kit itself), `cd <checkout>/parkour`, this checkout's code on
# PYTHONPATH, a memory-capped scope, `timeout --signal=TERM` (never KILL), python -B (no bytecode written).
#
#   run_floor.sh [--parts "a b c"] [--out DIR] [--shakedown] [--seed-a 1] [--seeds-c "1 2"] [--angles LIST]
#                [--no-read]
#     a  T* field_hard__omni (seed --seed-a), crab_failure held 5 s past its trigger (s81_floor_fall.py wrapping the
#        unmodified eval harness; gate_row's harness args; output root DIR/a/stamps/lr/T4F19_floor_tstar)
#     b  limp drop, drives off, roll x pitch grid (both signs of --angles, default 0,15,30,45,60,75,85,90 -> 225 cells),
#        3 s (s81_floor_limp.py on Isaac-Crab-Hex-Omni-Walk-Play-v0 under the F19 p3b base row env)
#     c  SH_T4F19 K3 table / ground stand-up cells (s81_floor_table.py wrapping the unmodified sh_table_test.py:
#        stand_net, all 15 cells x 100 envs, --jitter, deadband 0.25, env seeds 1 and 2 as the recorded K3 stamp
#        2026-10-23_18-59-15_full (--seeds-c), beside T* via SN_WALKER_*)
#   --shakedown: a = 8 envs (the full 73.5-s schedule), a FORCED trigger on env 0 at step 100 (hold ends
#                at 350; the harness refuses an episode shorter than the schedule); b = angles 0,45,85 (25 cells); c = sh_table_test --smoke (3 cells x 2 envs, 2-s episodes)
# Writes DIR/<part>.json {"part", "rc", "complete": true, ...} per part (complete only when the run's own outputs
# exist and say complete), then (unless --no-read) the CPU reader (read_floor.py -> probe_floor/results/ for a full
# run, DIR/results/ for a shakedown), and prints
# "S81FLOOR END rc=N out=DIR" as its LAST line (rc 0 = every part complete and the reader ran).
set -u -o pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
R=$(cd "$HERE/../../../../../../.." && pwd)                     # this checkout's root
CAMP=$(cd "$HERE/.." && pwd)
GATE=$CAMP/scripts/isaac_gate.sh
PY=/home/nickmagus/krabby/isaac_venv/bin/python
PYP=$R/parkour/parkour_tasks:$R/parkour:$R/parkour/parkour_tasks/parkour_tasks/crab_hex_forward_task/scripts
MAIN=/home/nickmagus/krabby/krabby-research
ENVS=$R/parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-10-16_task4_pipeline/F19/envs
MAN=$R/parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-10-07_omni_phase2/scenarios_p2.yaml
CK=$MAIN/parkour/logs/rsl_rl/crab_hex_omni_teacher/2026-10-22_11-14-00_seed19_X08_p3b_A15pB/model_25992.pt
SCK=$MAIN/parkour/outputs/omni_plan/stand_height/runs/SH_T4F19_sh_s19/model_5000.pt
WST=$MAIN/parkour/logs/rsl_rl/gait_eval/omni_phases/F19/seed19_X08_p3b_A15pB/suite__omni/seed001/2026-10-22_16-32-02
CAP="systemd-run --user --scope -q -p MemoryMax=45G -p MemorySwapMax=0"

PARTS="a b c"; OUT=""; SHAKE=0; SEED_A=1; SEEDS_C="1 2"; ANGLES="0,15,30,45,60,75,85,90"; READ=1
while [ $# -gt 0 ]; do
  case "$1" in
    --parts) PARTS=$2; shift 2 ;;
    --out) OUT=$2; shift 2 ;;
    --shakedown) SHAKE=1; shift ;;
    --seed-a) SEED_A=$2; shift 2 ;;
    --seeds-c) SEEDS_C=$2; shift 2 ;;
    --angles) ANGLES=$2; shift 2 ;;
    --no-read) READ=0; shift ;;
    *) echo "run_floor.sh: unknown option $1" >&2; echo "S81FLOOR END rc=2 out="; exit 2 ;;
  esac
done
[ -n "$OUT" ] || OUT=$HERE/runs/$([ "$SHAKE" = 1 ] && echo shakedown || echo full)_$(date -u +%Y%m%dT%H%M%SZ)
OUT=$(realpath -m -- "$OUT")
mkdir -p "$OUT"
for f in "$GATE" "$CK" "$SCK" "$MAN" "$ENVS/p3b.field_hard.env" "$ENVS/p3b.env" "$WST/run_meta.json"; do
  [ -e "$f" ] || { echo "run_floor.sh: missing $f"; echo "S81FLOOR END rc=2 out=$OUT"; exit 2; }
done
unset_args=$(env | grep -oE '^KRABBY_[A-Z0-9_]+' | sed 's/^/-u /' | tr '\n' ' ')
row_env() { grep -E '^KRABBY_[A-Z0-9_]+=' "$1" | tr '\n' ' '; }
say() { echo "[$(date -Is)] $*" | tee -a "$OUT/run_floor.log"; }

# the walker override of the stand rows beside T* (policy/README "Stand network of record" -> "Evaluate it")
WSPEC=$(python3 - "$MAIN" "$R" <<'EOF'
import json, sys
m, r = sys.argv[1], sys.argv[2]
ov = {"KRABBY_ACTION_BOUND": "1.1", "KRABBY_ACTION_BOUND_LOSS": "0.001", "KRABBY_ACTION_BOUND_RAMP": "0.0001:0.001:500",
      "KRABBY_ACTION_RATE_W": "-0.05", "KRABBY_APEX_W": "0.001", "KRABBY_CLOCK_W": "0.001", "KRABBY_ENTROPY_COEF": "0.0025",
      "KRABBY_FIELD_BLOCKS": "14:28", "KRABBY_FIELD_EDGES": "wall", "KRABBY_FIELD_KINDS": "0.4:0.4:0.2",
      "KRABBY_FIELD_PAD_R": "1.7", "KRABBY_FLAT_TERRAIN_DIFF": "0.20:1.0", "KRABBY_FLAT_TERRAIN_GEOM": "field",
      "KRABBY_INIT_STD": "0.8", "KRABBY_OMNI_CLOCK_HIDE": "1",
      "KRABBY_OMNI_CMD_POOL": "stand:0.15,fwd:0.14,side_l:0.09,side_r:0.09,back:0.09,omni:0.14,turn:0.1,fwd_turn:0.06,side_l_turn:0.035,side_r_turn:0.035,omni_turn:0.07",
      "KRABBY_OMNI_DIR_BAND": "", "KRABBY_OMNI_FACING": "0.2:1.2", "KRABBY_OMNI_MIRROR_IMAGES": "fa",
      "KRABBY_OMNI_SLOTS": "0.15:0.55:0.1:0.2", "KRABBY_OMNI_SPEED_ELLIPSE": "0.35:0.35:0.25", "KRABBY_PHASEOUT": "",
      "KRABBY_PPO_HAND_DIAG": "1", "KRABBY_RSI_FRAC": "0", "KRABBY_STD_PARAM": "soft", "KRABBY_TERRAIN_PROMOTE": "0.7:0.4",
      "KRABBY_YAW_W": "0.2"}
st = f"{m}/parkour/logs/rsl_rl/gait_eval/omni_phases/F19/seed19_X08_p3b_A15pB/suite__omni/seed001/2026-10-22_16-32-02"
run = f"{m}/parkour/logs/rsl_rl/crab_hex_omni_teacher/2026-10-22_11-14-00_seed19_X08_p3b_A15pB"
print(json.dumps({"CANDIDATES": f"{r}/parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-10-16_task4_pipeline/F19/candidates.yaml",
                  "OVERLAY_CHAIN": "F19_p2a", "REFS_ENV_STAMP": st, "REFS_NAME": "REFS_T4F19",
                  "S1_AGENT_YAML": f"{run}/params/agent.yaml", "S1_CKPT": f"{run}/model_25992.pt", "S1_OVERLAY": ov,
                  "S1_SHA256": "03b6009a6e952133f6c21c36c8d315b76f945d431615ef6d6798b7f4a5f59fc7"}, sort_keys=True))
EOF
)

# complete-JSON writer: part rc floor_json [required paths...]
mark() {
  local part=$1 rc=$2 fj=$3; shift 3
  python3 - "$OUT/$part.json" "$part" "$rc" "$fj" "$@" <<'EOF'
import json, sys, os, datetime
out, part, rc, fj, *req = sys.argv[1:]
rc = int(rc)
miss = [p for p in req if not os.path.exists(p)]
fl = {}
try:
    fl = json.load(open(fj))
except Exception as e:
    miss.append(f"{fj} ({e})")
ok = rc == 0 and not miss and bool(fl.get("complete"))
json.dump({"part": part, "rc": rc, "floor_json": fj, "required": req, "missing": miss,
           "floor_complete": bool(fl.get("complete")), "steps_recorded": fl.get("steps_recorded"),
           "num_envs": fl.get("num_envs"), "hook_wall_s": fl.get("hook_wall_s"), "ok": ok,
           "written_at": datetime.datetime.now().isoformat(timespec="seconds"), "complete": ok}, open(out, "w"), indent=1)
print(f"S81FLOOR PART {part} rc={rc} ok={ok} missing={miss}")
sys.exit(0 if ok else 1)
EOF
}

say "run_floor.sh parts='$PARTS' shakedown=$SHAKE out=$OUT"
fail=0
if ! CUDA_VISIBLE_DEVICES="" "$PY" -B "$HERE/floor_geom.py" >> "$OUT/run_floor.log" 2>&1; then
  say "floor_geom.py failed (envelope self-check)"; echo "S81FLOOR END rc=3 out=$OUT"; exit 3
fi
cp "$HERE/results/envelopes.npz" "$HERE/results/envelopes.json" "$OUT/" 2>/dev/null

for part in $PARTS; do
  case "$part" in
  a)
    d=$OUT/a; mkdir -p "$d"
    extra=""; [ "$SHAKE" = 1 ] && extra="--episodes 8"
    test=""; [ "$SHAKE" = 1 ] && test="--test-trigger-step 100 --test-trigger-env 0"
    say "part a start (field_hard__omni seed $SEED_A)"
    ( cd "$R/parkour" && bash "$GATE" "$d/a.log" env $unset_args OMNI_KIT_ACCEPT_EULA=yes TERM=xterm PYTHONUNBUFFERED=1 \
        PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PYP" $(row_env "$ENVS/p3b.field_hard.env") \
        $CAP timeout --signal=TERM 3600 "$PY" -B -u "$HERE/s81_floor_fall.py" --floor-out "$d" --floor-tag fall $test \
        --headless --manifest "$MAN" --scenario field_hard__omni --env-seed "$SEED_A" --checkpoint "$CK" --save-raw \
        --no-plot --output-root "$d/stamps/lr/T4F19_floor_tstar" --task Isaac-Crab-Hex-Omni-Student-Play-v0 \
        --policy-role teacher $extra )
    rc=$?
    stamp=$(ls -d "$d"/stamps/lr/T4F19_floor_tstar/field_hard__omni/seed*/*/ 2>/dev/null | tail -1)
    mark a "$rc" "$d/fall_floor.json" "$d/fall_floor.npz" "$d/fall_terrain_mesh.npz" "${stamp}run_meta.json" "${stamp}raw" \
      | tee -a "$OUT/run_floor.log" || fail=1
    ;;
  b)
    d=$OUT/b; mkdir -p "$d"
    ang=$ANGLES; [ "$SHAKE" = 1 ] && ang="0,45,85"
    say "part b start (angles $ang)"
    ( cd "$R/parkour" && bash "$GATE" "$d/b.log" env $unset_args OMNI_KIT_ACCEPT_EULA=yes TERM=xterm PYTHONUNBUFFERED=1 \
        PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PYP" $(row_env "$ENVS/p3b.env") \
        $CAP timeout --signal=TERM 1800 "$PY" -B -u "$HERE/s81_floor_limp.py" --headless --out "$d" --tag limp \
        --angles "$ang" --seconds 3.0 )
    rc=$?
    mark b "$rc" "$d/limp_floor.json" "$d/limp_floor.npz" "$d/limp_terrain_mesh.npz" | tee -a "$OUT/run_floor.log" || fail=1
    ;;
  c)
    for s in $SEEDS_C; do
      d=$OUT/c_s$s; mkdir -p "$d"
      if [ "$SHAKE" = 1 ]; then
        cargs="--cells table_0p635__knee_folded,ground__rod_min,table_0p6985__random --envs-per-cell 2 --episode-s 2 --smoke"
      else
        cargs="--cells all --envs-per-cell 100"
      fi
      say "part c start (seed $s)"
      ( cd "$R/parkour" && bash "$GATE" "$d/c.log" env $unset_args OMNI_KIT_ACCEPT_EULA=yes TERM=xterm PYTHONUNBUFFERED=1 \
          PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PYP" SN_WALKER_CK="$CK" SN_WALKER_ST="$WST" P2_REANCHOR=1 \
          SN_WALKER_SPEC="$WSPEC" \
          $CAP timeout --signal=TERM 3600 "$PY" -B -u "$HERE/s81_floor_table.py" --floor-out "$d" --floor-tag table \
          --body-stride 10 --headless --controller stand_net $cargs --seed "$s" --jitter --stand-ckpt "$SCK" \
          --label SH_T4F19_floor --deadband 0.25 --out "$d/sht" --prefix "stats_stand_net_s$s" )
      rc=$?
      mark "c_s$s" "$rc" "$d/table_floor.json" "$d/table_floor.npz" "$d/table_terrain_mesh.npz" \
        "$d/sht/stats_stand_net_s${s}_summary.json" | tee -a "$OUT/run_floor.log" || fail=1
    done
    ;;
  *) say "unknown part $part"; fail=1 ;;
  esac
done

if [ "$READ" = 1 ]; then
  RES=$OUT/results; [ "$SHAKE" = 1 ] || RES=$HERE/results
  say "reader start -> $RES"
  if CUDA_VISIBLE_DEVICES="" "$PY" -B "$HERE/read_floor.py" --run "$OUT" --results "$RES" >> "$OUT/read_floor.log" 2>&1; then
    say "reader done -> $RES"
  else
    say "reader FAILED (see $OUT/read_floor.log)"; fail=1
  fi
fi
echo "S81FLOOR END rc=$fail out=$OUT" | tee -a "$OUT/run_floor.log"
exit $fail
