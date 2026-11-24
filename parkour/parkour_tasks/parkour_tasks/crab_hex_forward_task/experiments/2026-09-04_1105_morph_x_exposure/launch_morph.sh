#!/usr/bin/env bash
# Morphology x exposure launcher (systemd-run, same hardening as the PLAN G/H launchers).
# Pass-through args: --skip-smoke, --start-p2 [--top A15,A20,A15+B], --seed2 <cfg>.
for _ in $(seq 120); do
  pgrep -f "isaac_venv/bin/python [^ ]*(eval_crab_hex_gait|rsl_rl/train|training_timeline_probe)\.py" >/dev/null || break
  sleep 5
done
# A service unit (--unit without --scope) starts from the user manager's environment, so the caller's PYTHONPATH never
# reaches the driver; ``scripts.*`` and ``parkour_isaaclab.*`` would then resolve through the editable .pth to the MAIN
# checkout while this checkout's code is only partly on the path (a mixed tree). Pin THIS checkout explicitly; in the
# main checkout it equals the .pth.
REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../../.." && pwd)  # this checkout's root (a worktree's own, never a hard-coded main path)
exec systemd-run --user --unit "morph-x-exposure-$(date +%s)" -p OOMPolicy=continue \
  --setenv=PYTHONPATH="$REPO_ROOT/parkour/parkour_tasks:$REPO_ROOT/parkour" \
  --working-directory /home/nickmagus/krabby/krabby-research \
  timeout -k 300 345600 \
  /home/nickmagus/krabby/isaac_venv/bin/python \
  "$(cd "$(dirname "$0")" && pwd)/run_morph_exposure.py" "$@"
