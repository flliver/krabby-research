#!/bin/bash
# SEN0581 campaign: run ONE command as the only Isaac process on this machine.
#   isaac_gate.sh LOGFILE CMD [ARGS...]
# 1. waits for the step-5 smoke chain's sentinel (SMOKE_CHAIN_DONE in $S81_CHAIN_LOG, if that file exists);
# 2. takes an exclusive flock on <campaign>/.isaac.lock (every campaign Isaac launch goes through here);
# 3. inside the lock, waits while any other Isaac python runs (anchored `ps -ww -eo args`, never `pgrep -f`);
# 4. runs CMD with stdout+stderr to LOGFILE and returns its exit code.
# The caller sets the env (KRABBY_* knobs in the LAUNCH env, the worktree PYTHONPATH) and the memory cap
# (`systemd-run --user --scope -q -p MemoryMax=45G -p MemorySwapMax=0`) and a `timeout` in CMD itself.
set -u
[ $# -ge 2 ] || { echo "usage: isaac_gate.sh LOGFILE CMD [ARGS...]" >&2; exit 2; }
LOG=$1; shift
CAMP=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
CHAIN_LOG=${S81_CHAIN_LOG:-/tmp/claude-1000/-home-nickmagus-krabby-krabby-research/f57d7025-4aef-4989-b72c-be2878927e96/scratchpad/v0replay/chain2.log}
ISAAC_PAT='^[^ ]*[i]saac_venv/bin/python3?( -[^ ]+)* [^ ]*(run_phases|run_candidates|eval_crab_hex_gait|train|play|play_stream_video|record_categories|crab_hex_phase_cfg_dump|sh_[A-Za-z0-9_]+|sn_[A-Za-z0-9_]+|s81_[A-Za-z0-9_]+|t4_[A-Za-z0-9_]+)\.py'
if [ -f "$CHAIN_LOG" ]; then
  until grep -q '^SMOKE_CHAIN_DONE' "$CHAIN_LOG"; do sleep 20; done
fi
mkdir -p "$(dirname "$LOG")"
exec 9>"$CAMP/.isaac.lock"
flock 9
while ps -ww -eo args | grep -qE "$ISAAC_PAT"; do sleep 20; done
echo "ISAAC_GATE start $(date -Is) cmd: $*" >> "$LOG"
"$@" >> "$LOG" 2>&1
rc=$?
echo "ISAAC_GATE end $(date -Is) rc=$rc" >> "$LOG"
exit $rc
