#!/usr/bin/env bash
# PLAN G launcher: run_phaseout.py under systemd-run (same hardening as the PLAN F
# launcher it forks: teardown wait, service mode not --scope, OOMPolicy=continue).
# Pass-through args reach the orchestrator (e.g. --start-rounds after the user
# approves the post-scout schedule).
for _ in $(seq 120); do
  pgrep -f "isaac_venv/bin/python" >/dev/null || break
  sleep 5
done
# A service unit (--unit without --scope) starts from the user manager's environment, so the caller's PYTHONPATH never
# reaches the driver; ``scripts.*`` and ``parkour_isaaclab.*`` would then resolve through the editable .pth to the MAIN
# checkout while this checkout's code is only partly on the path (a mixed tree). Pin THIS checkout explicitly; in the
# main checkout it equals the .pth.
REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../../.." && pwd)  # this checkout's root (a worktree's own, never a hard-coded main path)
exec systemd-run --user --unit "gait-phaseout-$(date +%s)" -p OOMPolicy=continue \
  --setenv=PYTHONPATH="$REPO_ROOT/parkour/parkour_tasks:$REPO_ROOT/parkour" \
  --working-directory /home/nickmagus/krabby/krabby-research \
  timeout -k 300 172800 \
  /home/nickmagus/krabby/isaac_venv/bin/python \
  "$(cd "$(dirname "$0")" && pwd)/run_phaseout.py" "$@"
