#!/bin/bash
# PLAN step 8 (CPU, offline): regenerate and validate the chain spec and its reduced preflight spec. Nothing launches,
# nothing waits on the GPU.
#   offline_checks.sh [--no-gen]
#     make_preflight   chain/make_preflight.py (derive preflight/pipeline_preflight.yaml) -- skipped by --no-gen
#     gen              pipeline.py gen on both specs (writes chain/A and chain/preflight/PF) -- skipped by --no-gen
#     *_check          make_preflight --check; gen --check (byte equality of every generated file with its spec)
#     check_A / check_PF   pipeline.py check (graph, placeholders, the driver's own strict validator on the generated
#                    candidates, gen equality, the pin guard against each spec's lock)
#     audit            chain/spec_audit.py --row-dry (F19 delta audit, preflight-vs-chain audit, declared blocks, lock
#                    scope, gate_row.sh TP_ROW_DRY=1 row compositions)
#     trigger          chain/site_ext_trigger.py on the live pilot run dir (slope read; exit 0 / 3 = read OK) and on
#                    run A (no site head yet: exit 2 expected)
# Last line: "OFFLINE_CHECKS fail=<n>".
set -u
CHAIN=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CAMP=$(cd "$CHAIN/.." && pwd)
W=$(cd "$CAMP/../../../../../.." && pwd)
PY=/home/nickmagus/krabby/isaac_venv/bin/python
TP=$W/parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/tools/pipeline/pipeline.py
SPEC=$CHAIN/pipeline_site.yaml
PRE=$CHAIN/preflight/pipeline_preflight.yaml
PILOT=$W/parkour/logs/rsl_rl/crab_hex_omni_teacher/2026-10-29_03-14-29_SITE7_pilot
export CUDA_VISIBLE_DEVICES=
export PYTHONPATH=$W/parkour/parkour_tasks:$W/parkour
export PYTHONDONTWRITEBYTECODE=1
fail=0
step() { local label=$1; shift; echo "== $label"; "$@"; local rc=$?; echo "== $label rc=$rc"; [ "$rc" = 0 ] || fail=$((fail + 1)); }
step_rc() { local label=$1 want=$2; shift 2; echo "== $label"; "$@"; local rc=$?; echo "== $label rc=$rc (want $want)"; case " $want " in *" $rc "*) ;; *) fail=$((fail + 1));; esac; }
cd "$W" || exit 2
if [ "${1:-}" != "--no-gen" ]; then
  step make_preflight "$PY" "$CHAIN/make_preflight.py"
  step gen_A "$PY" "$TP" gen --spec "$SPEC"
  step gen_PF "$PY" "$TP" gen --spec "$PRE"
fi
step make_preflight_check "$PY" "$CHAIN/make_preflight.py" --check
step gen_check_A "$PY" "$TP" gen --check --spec "$SPEC"
step gen_check_PF "$PY" "$TP" gen --check --spec "$PRE"
step check_A "$PY" "$TP" check --spec "$SPEC" --run A
step check_PF "$PY" "$TP" check --spec "$PRE" --run PF
step audit "$PY" "$CHAIN/spec_audit.py" --row-dry
if [ -d "$PILOT" ]; then
  step_rc trigger_pilot "0 3" "$PY" "$CHAIN/site_ext_trigger.py" --spec "$SPEC" --run-dir "$PILOT"
fi
step_rc trigger_A_no_head "2" "$PY" "$CHAIN/site_ext_trigger.py" --spec "$SPEC" --run A
echo "OFFLINE_CHECKS fail=$fail"
[ "$fail" = 0 ]
