"""CRITIC check: the crossing-ceiling MC with the yaw correlation the verifier flagged (CPU, seconds).

Same protocol as curriculum_reach_mc.py (pool, speeds, 4 x 10 s, floor 0.21, ellipse 0.35/0.35/0.25), but the
world direction of the axis-pinned types (fwd / side_l / side_r / back and their _turn variants) is body-relative
to a yaw that is NOT redrawn per segment. Three yaw models bracket the truth:
  iid        : yaw uniform per segment (the original MC; lower bound on C)
  facing     : yaw_k = yaw_{k-1} +- U(0.2, 1.2) per segment (KRABBY_OMNI_FACING=0.2:1.2, applied every segment)
  frozen     : yaw constant over the episode (upper bound on C)
omni / omni_turn draw a uniform world direction in every model. Segment paths are straight, so r_max is the max
radius over the segment end-points (r along a straight line is convex). Writes critic_reach_mc.json.
"""
import json
import math
from pathlib import Path

import numpy as np

rng = np.random.default_rng(0)
N = 400_000
SEG_S, N_SEG = 10.0, 4
FLOOR = 0.21
A, B, C = 0.35, 0.35, 0.25
POOL = [("stand", .15, None), ("fwd", .14, 0.0), ("side_l", .09, math.pi / 2), ("side_r", .09, -math.pi / 2),
        ("back", .09, math.pi), ("omni", .14, "U"), ("turn", .10, None), ("fwd_turn", .06, 0.0),
        ("side_l_turn", .035, math.pi / 2), ("side_r_turn", .035, -math.pi / 2), ("omni_turn", .07, "U")]
W = np.array([p[1] for p in POOL]); W = W / W.sum()
RADII = [3.0, 3.2, 3.35, 3.5, 4.0, 4.1]
OFF = np.array([0.0 if (p[2] is None or p[2] == "U") else p[2] for p in POOL])
MOVING = np.array([p[2] is not None for p in POOL])
IS_U = np.array([p[2] == "U" for p in POOL])


def cap(phi):
    a = np.where(np.cos(phi) >= 0, A, C)
    return a * B / np.sqrt((B * np.cos(phi)) ** 2 + (a * np.sin(phi)) ** 2)


def run(rho, yaw_model):
    x = np.zeros(N); y = np.zeros(N); rmax = np.zeros(N)
    yaw = rng.uniform(-math.pi, math.pi, N)
    for k in range(N_SEG):
        if k > 0:
            if yaw_model == "iid":
                yaw = rng.uniform(-math.pi, math.pi, N)
            elif yaw_model == "facing":
                yaw = yaw + np.where(rng.uniform(0, 1, N) < 0.5, -1.0, 1.0) * rng.uniform(0.2, 1.2, N)
        t = rng.choice(len(POOL), size=N, p=W)
        moving, off, is_u = MOVING[t], OFF[t], IS_U[t]
        phi = np.where(is_u, rng.uniform(-math.pi, math.pi, N), off)        # body-frame direction
        sp = np.where(moving, FLOOR + rng.uniform(0, 1, N) * (cap(phi) - FLOOR), 0.0)
        th = yaw + phi                                                      # world direction
        x = x + rho * sp * SEG_S * np.cos(th)
        y = y + rho * sp * SEG_S * np.sin(th)
        rmax = np.maximum(rmax, np.hypot(x, y))
    return rmax


def fstar(Cc, q):
    return {"F_cross": Cc * q / (1 + Cc * q), "F_void": Cc * q / (Cc * q + 1 - Cc)}


out = {}
for model in ("iid", "facing", "frozen"):
    for rho in (0.8, 1.0):
        rmax = run(rho, model)
        key = f"{model}_rho{rho}"
        out[key] = {"P(r_max>=R)": {str(R): float((rmax >= R).mean()) for R in RADII},
                    "r_max_mean": float(rmax.mean())}
        out[key]["fstar_R4.1_q0.85"] = fstar(out[key]["P(r_max>=R)"]["4.1"], 0.85)
        out[key]["fstar_R3.2_q0.85"] = fstar(out[key]["P(r_max>=R)"]["3.2"], 0.85)
        print(key, json.dumps(out[key]))
(Path(__file__).resolve().parents[1] / "critic_reach_mc.json").write_text(json.dumps(out, indent=1))
