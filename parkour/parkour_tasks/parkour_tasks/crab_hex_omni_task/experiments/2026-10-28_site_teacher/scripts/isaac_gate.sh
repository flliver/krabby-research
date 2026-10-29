#!/bin/bash
# Site-teacher campaign: run ONE command as the only Isaac process on this machine. A copy of
# 2026-10-27_s81_student/scripts/isaac_gate.sh (itself the SEN0581 campaign's), changed in two places only:
#   * ISAAC_PAT also matches this campaign's Kit entry points (site_rec.py -- the runpy wrapper site_row.sh launches
#     --, obs_dump.py, site_dr_smoke.py), which no repo launcher's pattern knows, so the wait sees them too;
#   * the optional chain log is SITE_CHAIN_LOG (was S81_CHAIN_LOG).
#   isaac_gate.sh LOGFILE CMD [ARGS...]
# 1. if SITE_CHAIN_LOG is set, waits for its "SMOKE_CHAIN_DONE" sentinel line;
# 2. takes an exclusive flock on <experiment>/.isaac.lock (every launch of this experiment goes through here);
# 3. inside the lock, waits while any other Isaac python runs (anchored `ps -ww -eo args`, never `pgrep -f`);
# 4. runs CMD with stdout+stderr appended to LOGFILE and returns its exit code.
# The caller sets the env (KRABBY_* knobs via the launcher's env file, the worktree PYTHONPATH); gate_row.sh,
# site_row.sh and kit_run.sh add the memory cap and the `timeout` (SIGTERM only) themselves.
set -u
[ $# -ge 2 ] || { echo "usage: isaac_gate.sh LOGFILE CMD [ARGS...]" >&2; exit 2; }
LOG=$1; shift
EXP=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
CHAIN_LOG=${SITE_CHAIN_LOG:-}
ISAAC_PAT='^[^ ]*[i]saac_venv/bin/python3?( -[^ ]+)* [^ ]*(run_phases|run_candidates|eval_crab_hex_gait|train|play|play_stream_video|record_categories|crab_hex_phase_cfg_dump|site_rec|obs_dump|site_dr_smoke|sh_[A-Za-z0-9_]+|sn_[A-Za-z0-9_]+|s81_[A-Za-z0-9_]+|t4_[A-Za-z0-9_]+)\.py'
if [ -n "$CHAIN_LOG" ] && [ -f "$CHAIN_LOG" ]; then
  until grep -q '^SMOKE_CHAIN_DONE' "$CHAIN_LOG"; do sleep 20; done
fi
mkdir -p "$(dirname "$LOG")"
exec 9>"$EXP/.isaac.lock"
flock 9
while ps -ww -eo args | grep -qE "$ISAAC_PAT"; do sleep 20; done
echo "ISAAC_GATE start $(date -Is) cmd: $*" >> "$LOG"
"$@" >> "$LOG" 2>&1
rc=$?
echo "ISAAC_GATE end $(date -Is) rc=$rc" >> "$LOG"
exit $rc
