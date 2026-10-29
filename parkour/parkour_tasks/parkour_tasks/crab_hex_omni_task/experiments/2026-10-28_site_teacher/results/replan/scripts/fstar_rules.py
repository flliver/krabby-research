"""Probe C (1b): break-even flat fall rate F* of the curriculum under the CURRENT site rule and the candidates.

CPU only. Command protocol identical to diag/scripts/critic_reach_mc.py (yaw models iid / facing / frozen; "facing"
= KRABBY_OMNI_FACING=0.2:1.2, the critic's best estimate): spawn at the tile centre, 40-s episode, 4 x 10-s segments,
KRABBY_OMNI_CMD_POOL weights, speed U[0.21, cap(phi)] on the 0.35/0.35/0.25 ellipse. Added per episode:

* a hazard-INDEPENDENT ("flat") fall with probability F at a time U(0, 40 s); the episode is truncated there.
  F* is the flat fall rate at which a column whose policy treats the hazard like flat ground has zero drift;
* the robot path = rho x the ghost path (ghost = commanded velocity integrated, rho = 1); "ratio > 0.7" as an
  independent Bernoulli q (the diag's q);
* the causal ghost reach (r_max of the ghost up to the episode end: what a training accumulator knows) and the
  planned ghost reach over all 40 s (knowable only if the segment schedule is pre-drawn at reset).

Rules (one vote per episode):
  CUR_CROSS  up = act & q & ~fall & crossed      down = fall                        (site_task_math.py:145-154)
  CUR_VOID   up = same                           down = fall & ~crossed
  B3         up = same                           down = fall & ~crossed & ghost_causal >= R
  B3_plan    up = same                           down = fall & ~crossed & ghost_planned >= R
  B3loc      up = same                           down = fall & ~crossed & r_root(t_fall) >= r_haz - L_REACH
  F19        up = act & q                        down = act & ratio < 0.4 (never here: a fall does not lower the
                                                 ratio, which integrates only until the fall)
Common random numbers: the fall draw u and time are fixed per episode, so F only moves the mask (bisection is exact
to the MC). Writes ../fstar_rules.json.
"""
import json
import math
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "fstar_rules.json"
N = 200_000
SEG_S, N_SEG, T_EP = 10.0, 4, 40.0
FLOOR = 0.21
A, B, C = 0.35, 0.35, 0.25
POOL = [("stand", .15, None), ("fwd", .14, 0.0), ("side_l", .09, math.pi / 2), ("side_r", .09, -math.pi / 2),
        ("back", .09, math.pi), ("omni", .14, "U"), ("turn", .10, None), ("fwd_turn", .06, 0.0),
        ("side_l_turn", .035, math.pi / 2), ("side_r_turn", .035, -math.pi / 2), ("omni_turn", .07, "U")]
W = np.array([p[1] for p in POOL]); W = W / W.sum()
OFF = np.array([0.0 if (p[2] is None or p[2] == "U") else p[2] for p in POOL])
MOVING = np.array([p[2] is not None for p in POOL])
IS_U = np.array([p[2] == "U" for p in POOL])
MIN_CMD = 1.0
RHO = 0.8
L_REACH = 1.2            # root-to-toe reach: spawn feet at r 0.98-1.06 m (diag curriculum_spawn_feet.json) + margin
#: kind -> (R_cross, inner hazard radius r_haz) at level 0 (site_terrains.py LADDERS / radii, d_site = 0)
KINDS = {
    "trench": (2.4 + 0.075 + 0.5, 2.4 - 0.075),
    "ledge_down": (1.7 + 1.5, 1.7),
    "ledge_up": (1.7 + 1.5, 1.7),
    "straddle": (2.6 + 0.175 + 0.5, 2.6 - 0.175),
    "snags": (3.5, 2.2 - 0.08),
    "terraces": (4.0, 1.7),
    "pits": (4.1, 2.0),
    "rubble": (4.1, 2.0),
    "ramps": (4.1, 2.0),
}
VOID = {"trench", "pits"}


def cap(phi):
    a = np.where(np.cos(phi) >= 0, A, C)
    return a * B / np.sqrt((B * np.cos(phi)) ** 2 + (a * np.sin(phi)) ** 2)


def ghost_paths(rng, yaw_model):
    pts = np.zeros((N, N_SEG + 1, 2))
    sp_all = np.zeros((N, N_SEG))
    yaw = rng.uniform(-math.pi, math.pi, N)
    for k in range(N_SEG):
        if k > 0:
            if yaw_model == "iid":
                yaw = rng.uniform(-math.pi, math.pi, N)
            elif yaw_model == "facing":
                yaw = yaw + np.where(rng.uniform(0, 1, N) < 0.5, -1.0, 1.0) * rng.uniform(0.2, 1.2, N)
        t = rng.choice(len(POOL), size=N, p=W)
        phi = np.where(IS_U[t], rng.uniform(-math.pi, math.pi, N), OFF[t])
        sp = np.where(MOVING[t], FLOOR + rng.uniform(0, 1, N) * (cap(phi) - FLOOR), 0.0)
        th = yaw + phi
        pts[:, k + 1, 0] = pts[:, k, 0] + sp * SEG_S * np.cos(th)
        pts[:, k + 1, 1] = pts[:, k, 1] + sp * SEG_S * np.sin(th)
        sp_all[:, k] = sp
    return pts, sp_all


def pos_at(pts, t):
    k = np.clip((t // SEG_S).astype(int), 0, N_SEG - 1)
    frac = np.clip((t - k * SEG_S) / SEG_S, 0.0, 1.0)
    a = pts[np.arange(N), k]
    b = pts[np.arange(N), k + 1]
    return a + frac[:, None] * (b - a)


def rmax_until(pts, t_end):
    """max radius of the piecewise-linear ghost path over [0, t_end] (convex along each segment)."""
    r = np.zeros(N)
    for k in range(N_SEG):
        t0 = k * SEG_S
        started = t_end >= t0
        frac = np.clip((t_end - t0) / SEG_S, 0.0, 1.0)
        a = pts[:, k]
        b = pts[:, k] + frac[:, None] * (pts[:, k + 1] - pts[:, k])
        r = np.maximum(r, np.where(started, np.maximum(np.hypot(*a.T), np.hypot(*b.T)), 0.0))
    return r


def cmd_dist_until(sp, t_end):
    d = np.zeros(N)
    for k in range(N_SEG):
        d += sp[:, k] * np.clip(t_end - k * SEG_S, 0.0, SEG_S)
    return d


def precompute(pts, sp, rng_ep):
    u = rng_ep.uniform(0, 1, N)
    tf = rng_ep.uniform(0, T_EP, N)
    qd = rng_ep.uniform(0, 1, N)
    full = np.full(N, T_EP)
    return {
        "u": u, "qd": qd,
        "g_full": rmax_until(pts, full), "g_tf": rmax_until(pts, tf),
        "act_full": cmd_dist_until(sp, full) >= MIN_CMD, "act_tf": cmd_dist_until(sp, tf) >= MIN_CMD,
        "r_tf": np.hypot(*pos_at(pts, tf).T) * RHO,
    }


def votes(P, F, q, R, rh):
    fall = P["u"] < F
    g_causal = np.where(fall, P["g_tf"], P["g_full"])
    rob = g_causal * RHO                          # robot r_max (scaled ghost path)
    act = np.where(fall, P["act_tf"], P["act_full"])
    qq = P["qd"] < q
    crossed = rob >= R
    up = act & qq & ~fall & crossed
    return {
        "CUR_CROSS": (up, fall),
        "CUR_VOID": (up, fall & ~crossed),
        "B3": (up, fall & ~crossed & (g_causal >= R)),
        "B3_plan": (up, fall & ~crossed & (P["g_full"] >= R)),
        "B3loc": (up, fall & ~crossed & (P["r_tf"] >= rh - L_REACH)),
        "F19": (act & qq, np.zeros(N, bool)),
    }


def fstar(P, rule, q, R, rh):
    def dr(F):
        u, d = votes(P, F, q, R, rh)[rule]
        return u.mean() - d.mean()
    if dr(1.0) > 0:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if dr(mid) > 0 else (lo, mid)
    return 0.5 * (lo + hi)


def main():
    out = {"protocol": f"rho {RHO}; N={N}; L_REACH {L_REACH} m; flat (hazard-independent) falls U(0,40 s)",
           "kinds": {}}
    for model in ("facing", "iid", "frozen"):
        pts, sp = ghost_paths(np.random.default_rng(0), model)
        P = precompute(pts, sp, np.random.default_rng(1))
        for kind, (R, rh) in KINDS.items():
            cur = "CUR_VOID" if kind in VOID else "CUR_CROSS"
            for q in ((0.7, 0.85, 1.0) if model == "facing" else (0.85,)):
                rec = {"R": R, "r_haz": rh}
                for rule in ("CUR", "B3", "B3_plan", "B3loc", "F19"):
                    rr = cur if rule == "CUR" else rule
                    u, d = votes(P, 0.227, q, R, rh)[rr]
                    rec[rule] = {"F_star": round(fstar(P, rr, q, R, rh), 4),
                                 "at_F0.227": {"p_up": round(float(u.mean()), 4), "p_down": round(float(d.mean()), 4),
                                               "vote_frac": round(float((u | d).mean()), 4)}}
                out["kinds"].setdefault(kind, {}).setdefault(model, {})[f"q{q}"] = rec
                print(model, kind, q, {k: rec[k]["F_star"] for k in ("CUR", "B3", "B3_plan", "B3loc", "F19")},
                      flush=True)
    OUT.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
