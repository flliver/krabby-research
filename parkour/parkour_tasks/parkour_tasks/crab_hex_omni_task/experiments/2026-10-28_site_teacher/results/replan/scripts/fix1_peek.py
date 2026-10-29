"""Plan-fixer pass 1: print line ranges of evidence files. Usage: fix1_peek.py relpath:a-b ..."""
import sys, os
D = "/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-10-28_site_teacher"
R = "/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour"
for spec in sys.argv[1:]:
    p, rng = spec.rsplit(":", 1)
    a, b = (int(x) for x in rng.split("-"))
    for base in (D, R, ""):
        fp = os.path.join(base, p) if base else p
        if os.path.exists(fp):
            break
    print(f"===== {fp}:{a}-{b}")
    with open(fp) as f:
        for i, line in enumerate(f, 1):
            if a <= i <= b:
                print(f"{i}: {line}", end="")
