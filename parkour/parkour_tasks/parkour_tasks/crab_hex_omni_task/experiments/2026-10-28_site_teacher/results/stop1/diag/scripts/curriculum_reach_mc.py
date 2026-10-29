"""Monte-Carlo ceiling on the training curriculum's "crossed" input under the pilot's command protocol (CPU).

Flat ground, no falls: what fraction of 40-s training episodes would EVER bring the root to r >= R from the tile
centre, if the robot tracked every command perfectly (rho = 1.0) or at the pilot's median tracking ratio (0.8)?

Protocol (pilot params/env.yaml + envs/pilot.train.env): spawn at the tile centre, yaw U(-pi, pi); episode 40 s;
the command resamples every 10 s (resampling_time_range 10:10) -> 4 segments; per segment one draw from
KRABBY_OMNI_CMD_POOL (stand .15, fwd .14, side_l .09, side_r .09, back .09, omni .14, turn .10, fwd_turn .06,
side_l_turn .035, side_r_turn .035, omni_turn .07); moving types travel along a world direction fixed at the
draw (body offset 0 / +-pi/2 / pi, omni uniform) at speed floor + U * (cap(phi) - floor), floor = 0.21 m/s
(omni_walk_floor = lin_vel_clip 0.2 + 0.01), cap = the piecewise ellipse 0.35 fwd / 0.35 lat / 0.25 back
(KRABBY_OMNI_SPEED_ELLIPSE). The robot's yaw at each draw is uniform (spawn yaw uniform; turning slots only rotate
it further), so world directions are iid uniform per segment. Per-step re-cap during move_turn is ignored
(it can only lower the speed -> the numbers are an upper bound). Also reported: the active rule (cmd >= 1.0 m).
"""
import json
import math
from pathlib import Path

import numpy as np

rng = np.random.default_rng(0)
N = 200_000
SEG_S, N_SEG, DT = 10.0, 4, 0.1
FLOOR = 0.21
A, B, C = 0.35, 0.35, 0.25
POOL = [("stand", .15, None, False), ("fwd", .14, 0.0, False), ("side_l", .09, math.pi / 2, False),
        ("side_r", .09, -math.pi / 2, False), ("back", .09, math.pi, False), ("omni", .14, "U", False),
        ("turn", .10, None, True), ("fwd_turn", .06, 0.0, True), ("side_l_turn", .035, math.pi / 2, True),
        ("side_r_turn", .035, -math.pi / 2, True), ("omni_turn", .07, "U", True)]
W = np.array([p[1] for p in POOL]); W = W / W.sum()
RADII = [2.4, 2.9, 3.0, 3.1, 3.2, 3.35, 3.5, 4.0, 4.1, 4.5]


def cap(phi):
    a = np.where(np.cos(phi) >= 0, A, C)
    return a * B / np.sqrt((B * np.cos(phi)) ** 2 + (a * np.sin(phi)) ** 2)


def run(rho, n_seg=N_SEG, seg_s=SEG_S):
    x = np.zeros(N); y = np.zeros(N); rmax = np.zeros(N); cmd = np.zeros(N)
    steps = int(round(seg_s / DT))
    for _ in range(n_seg):
        t = rng.choice(len(POOL), size=N, p=W)
        moving = np.array([POOL[i][2] is not None for i in range(len(POOL))])[t]
        off = np.array([0.0 if (POOL[i][2] is None or POOL[i][2] == "U") else POOL[i][2] for i in range(len(POOL))])[t]
        is_u = np.array([POOL[i][2] == "U" for i in range(len(POOL))])[t]
        phi = np.where(is_u, rng.uniform(-math.pi, math.pi, N), off)
        sp = np.where(moving, FLOOR + rng.uniform(0, 1, N) * (cap(phi) - FLOOR), 0.0)
        th = rng.uniform(-math.pi, math.pi, N)          # world direction (uniform yaw + body offset)
        vx, vy = rho * sp * np.cos(th), rho * sp * np.sin(th)
        cmd += sp * seg_s
        for _ in range(steps):
            x += vx * DT; y += vy * DT
            rmax = np.maximum(rmax, np.hypot(x, y))
    return rmax, cmd


out = {}
for label, rho, n_seg, seg_s in (("rho1.0_40s", 1.0, 4, 10.0), ("rho0.8_40s", 0.8, 4, 10.0), ("rho0.8_80s", 0.8, 8, 10.0),
                                  ("rho0.8_40s_resample20", 0.8, 2, 20.0)):
    rmax, cmd = run(rho, n_seg, seg_s)
    out[label] = {"P(r_max>=R)": {str(R): float((rmax >= R).mean()) for R in RADII},
                  "r_max_p10_50_90": [float(np.percentile(rmax, q)) for q in (10, 50, 90)],
                  "P(active cmd>=1m)": float((cmd >= 1.0).mean()), "r_max_mean": float(rmax.mean())}
    print(label, json.dumps(out[label]))
(Path(__file__).resolve().parents[1] / "curriculum_reach_mc.json").write_text(json.dumps(out, indent=1))
