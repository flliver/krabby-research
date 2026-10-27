"""CPU check: the probe manifest parses and compiles with the harness's own scheduler, and the hole env file equals
p3b.field_hard.env except the three hole knobs (and agrees with the manifest's env block).

    CUDA_VISIBLE_DEVICES="" ~/krabby/isaac_venv/bin/python -B tests/check_manifest.py
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PI = HERE.parent
TASKS = PI.parents[3]
sys.path.insert(0, str(TASKS / "crab_hex_forward_task" / "scripts"))
from gait_eval import schedule as S  # noqa: E402


def envfile(p):
    return dict(l.strip().split("=", 1) for l in open(p) if l.strip().startswith("KRABBY_"))


sc, hdr = S.load_manifest(PI / "manifests" / "scenarios_s81p8.yaml")
for s in sc:
    c = S.compile_schedule(s, dt=0.02, num_envs=2)
    print(s.id, "episodes", s.episodes, "steps", c.n_steps, "labels", c.hold_labels, "env", s.env_vars)
fh = envfile(PI.parents[1] / "2026-10-16_task4_pipeline" / "F19" / "envs" / "p3b.field_hard.env")
ho = envfile(PI / "envs" / "p3b.holes.env")
diff = {k: (fh.get(k), ho.get(k)) for k in set(fh) | set(ho) if fh.get(k) != ho.get(k)}
print("holes env vs field_hard env:", diff)
want = {"KRABBY_FIELD_KINDS": ("0.4:0.4:0.2", "0:0:1"), "KRABBY_FLAT_TERRAIN_DIFF": ("0.70:1.0", "4.0:6.0"),
        "KRABBY_FIELD_SIZE_SCALE": (None, "0.6")}
holes = [s for s in sc if s.id == "holes__omni"][0]
bad = [k for k, v in holes.env_vars.items() if ho.get(k) != v]
ok = diff == want and not bad
print("manifest block == env file:", not bad, bad)
sys.exit(0 if ok else 1)
