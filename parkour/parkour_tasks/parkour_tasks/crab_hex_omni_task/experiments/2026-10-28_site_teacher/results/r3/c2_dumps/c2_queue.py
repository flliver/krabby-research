"""Serial C2 dump queue: every input x {new, premove}, one Kit process at a time via isaac_gate.sh + kit_run.sh."""
import os
import subprocess
import sys
from pathlib import Path

W = "/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras"
X = "/tmp/claude-1000/-home-nickmagus-krabby-krabby-research/f57d7025-4aef-4989-b72c-be2878927e96/scratchpad/premove"
CAMPREL = "parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-10-28_site_teacher"
CAMP = f"{W}/{CAMPREL}"
D = f"{CAMP}/results/r3/c2_dumps"
GATE = f"{CAMP}/scripts/isaac_gate.sh"
P2 = f"{W}/parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-10-07_omni_phase2/scenarios_p2.yaml"
names = ["pilot"] + [f"chainA_{s}" for s in ("s1", "c4", "c5", "c6", "c6x", "p2a", "p3a", "p3b")] + ["tstar_field_hard_es1"]
only = sys.argv[1:]
env = {k: v for k, v in os.environ.items() if not k.startswith("KRABBY_")}
env["KIT_TIMEOUT"] = "3600"
fails = []
for name in names:
    for tree, root in (("new", W), ("premove", X)):
        if only and f"{tree}/{name}" not in only:
            continue
        out = f"{D}/{tree}/{name}"
        if Path(out, "env.yaml").is_file() and Path(out, "agent.yaml").is_file():
            print(f"C2Q {tree}/{name} skip (done)", flush=True)
            continue
        if name.startswith("tstar"):
            extra = ["--mode", "eval", "--task", "Isaac-Crab-Hex-Omni-Student-Play-v0", "--manifest", P2,
                     "--scenario", "field_hard__omni", "--env-seed", "1"]
        else:
            # the stage's training task = its omni phase's PhaseSpec.task (1a/1b/1c -> Omni-Walk, 2a/2b/2c -> Omni-Teacher)
            ph = [l.split("=", 1)[1] for l in Path(f"{D}/envs/{name}.env").read_text().splitlines()
                  if l.startswith("KRABBY_OMNI_PHASE=")][0]
            task = "Isaac-Crab-Hex-Omni-Walk-v0" if ph.startswith("1") else "Isaac-Crab-Hex-Omni-Teacher-v0"
            extra = ["--mode", "train", "--task", task, "--seed", "19", "--num_envs", "256"]
        log = f"{D}/logs/{tree}_{name}.log"
        cmd = [GATE, log, f"{root}/{CAMPREL}/scripts/kit_run.sh", f"{D}/envs/{name}.env",
               f"{root}/{CAMPREL}/scripts/c2_dump.py", "--headless", *extra, "--out", out]
        rc = subprocess.run(cmd, env=env).returncode
        ok = Path(out, "meta.json").is_file() and "C2DUMP END rc=0" in Path(log).read_text(errors="replace")
        print(f"C2Q {tree}/{name} task={extra[3]} rc={rc} dump_ok={ok}", flush=True)
        if rc != 0 or not ok:
            fails.append(f"{tree}/{name}")
print(f"C2Q_DONE fails={fails}", flush=True)
