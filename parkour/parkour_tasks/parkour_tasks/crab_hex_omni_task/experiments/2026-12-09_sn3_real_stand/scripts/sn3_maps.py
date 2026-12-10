#!/usr/bin/env python3
"""REQ sn3 (2026-12-09), PLAN-DRAFT step 4: the hw1124 count <-> angle maps and the RE-ANCHORED posture map q(h).

Numpy only at import of the pure functions; the fit (:func:`fit_q`) and the export (``python sn3_maps.py export``) load
``sh_kin`` on the measured-leg plant (``KRABBY_PLANT=A15+B_hw1124`` + ``KRABBY_LEG_GEOMETRY=hw_2026_11_24`` +
``KRABBY_HIP_ACTUATOR=yh8_500`` on the command; :func:`_plant_env_ok` refuses otherwise).

MAPS (refit v4, ``crab_hex_dimensions.HW_FIT_2026_11_24``; the plant's own linkage, pinned below against sh_kin):

* hip: hall counts ``c`` out from the curl switch (robot ``out``; 0 = rod retracted = femur curled up) -> equivalent
  rod length ``Lh0 + c / hip_cpm / 25.4`` in -> femur angle below horizontal (sim hip joint angle, + = femur down, the
  same on every leg).
* knee: map counts ``k`` (0 = the leg's curl stop, rod extended; the 11-24 fit session's FL, whose retract switch read
  785 that session, CHARTER of 2026-11-24_stand_retrain "DATA k1 point 6") -> rod ``rod0 - k / 5.33 / 25.4`` in ->
  interior angle -> sim knee angle LEFT convention ``90 deg - interior`` (+ folds the toe inboard). Right legs' sim knee
  joint = -left (IO-MAP sign table). The robot feeds ``k = out + 785 - S[leg]`` (switch-aligned: the rod's retract
  switch is the actuator's fixed point; ``S`` = that leg's measured curl-to-switch stroke). So the knee frame is 785.
* actions (hw1124, femur-mounted knee: the knee angle does not depend on the hip): ``angle = default + 0.25 * a`` for
  hips and left-convention knees exactly (rods inside their windows), defaults = mid-stroke: hip 534.5 counts
  (-1.6585 deg), knee 389.5 counts (+11.2731 deg left).

RE-ANCHORED q(h) (SIM-MATCH row 3). The robot's loaded standing poses (RUN-SU ups 4-6 and RUN-Q's climb, belly = typed
table + mean corner gap, joints at the counts read when the gaps were typed; bundle ``derived/belly_gaps.csv``) sit a
near-constant ``DELTA`` below the rigid hw1124 model height of their mean pose (2.815 in after 17dc59f5's knee-frame
fix; the fitted values are in q_table.json's fit block; 10 points from two runs), with the toe reach falling linearly with height. So ``q(h)`` = the left-leg action whose rigid pose puts the toe
centre at reach ``u(h) = U_A + U_B (h - 0.8)`` with the rigid (pad-corner) model height ``h + DELTA`` (sh_kin's IK and
tilted-pad drop). It is ABSOLUTE action units about the mid-stroke defaults (no zero anchor in range). E 15 stays
``(h_lim - H0) / 0.4`` with ``H0`` = the hw1124 settled height 0.9134 (the warm start's own encoding; unchanged).
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
TASK = HERE.parents[2]
SH_SCRIPTS = TASK / "experiments" / "2026-10-13_stand_height" / "scripts"

IN = 0.0254
BELLY_BELOW_ROOT_M = 0.15875          # root = belly + 0.15875 m (sh_kin BODY_HALF_Z_M; PLAN, IO-MAP E 15)
HEIGHT_OBS_SCALE = 0.4
H0 = 0.9134                           # hw1124 settled root height = the E 15 anchor (crab_hex_phases SETTLED_ROOT_Z_M)
KNEE_SWITCH_COUNT = 785               # the knee map's count frame: k = out + 785 - S[leg]
ROD_SCALE = 0.25                      # rad per action unit (hip and knee)

# refit v4 (copy; export() pins it to crab_hex_dimensions.HW_FIT_2026_11_24)
FIT = {"a_f": 6.7296, "dp": -3.18149, "uA": 0.678564, "zA": 6.69509, "Lh0": 5.16579, "hip_cpm": 5.27336,
       "r": 3.44963, "dk": 17.0837, "D": 17.1406, "b0": 19.5308}
KNEE_CPM = 5.33
HIP_FULL = 1069
KNEE_FULL = 779

# q(h) grid (0.5 mm), root height m
Q_H_LO, Q_H_HI, Q_STEP = 0.700, 0.900, 0.0005


# ------------------------------------------------------------------------------------------------- count <-> angle
def hip_rod_in(c):
    return FIT["Lh0"] + np.asarray(c, dtype=np.float64) / FIT["hip_cpm"] / 25.4


def hip_angle_rad(c):
    """Sim hip joint angle (rad, + = femur down) at hip counts ``c`` (out from the curl)."""
    mag = math.hypot(FIT["uA"], FIT["zA"])
    L = hip_rod_in(c)
    ca = np.clip((mag * mag + FIT["a_f"] ** 2 - L * L) / (2.0 * mag * FIT["a_f"]), -1.0, 1.0)
    return np.arccos(ca) - math.atan2(FIT["zA"], FIT["uA"]) + math.radians(FIT["dp"])


def _knee_rod0():
    return math.sqrt(FIT["D"] ** 2 + FIT["r"] ** 2 + 2.0 * FIT["r"] * FIT["D"] * math.cos(math.radians(FIT["b0"] + FIT["dk"])))


def knee_rod_in(k):
    return _knee_rod0() - np.asarray(k, dtype=np.float64) / KNEE_CPM / 25.4


def knee_angle_left_rad(k):
    """Sim knee joint angle, LEFT convention (rad, + folds the toe inboard) at knee map counts ``k``."""
    rod = knee_rod_in(k)
    ca = np.clip((rod * rod - FIT["D"] ** 2 - FIT["r"] ** 2) / (2.0 * FIT["r"] * FIT["D"]), -1.0, 1.0)
    interior = np.arccos(ca) - math.radians(FIT["dk"])
    return math.pi / 2.0 - interior


def _invert(fn, y, lo, hi, increasing):
    """Counts (float) with fn(counts) = y by bisection on [lo, hi] (fn monotone)."""
    y = np.asarray(y, dtype=np.float64)
    a = np.full(y.shape, float(lo))
    b = np.full(y.shape, float(hi))
    for _ in range(80):
        m = 0.5 * (a + b)
        f = fn(m)
        go_right = (f < y) if increasing else (f > y)
        a = np.where(go_right, m, a)
        b = np.where(go_right, b, m)
    return 0.5 * (a + b)


def hip_counts(angle_rad):
    return _invert(hip_angle_rad, angle_rad, -200.0, HIP_FULL + 200.0, increasing=True)


def knee_counts(angle_left_rad):
    return _invert(knee_angle_left_rad, angle_left_rad, -200.0, KNEE_FULL + 200.0, increasing=False)


HIP_DEFAULT_COUNTS = 534.5            # mid-stroke (pinned below)
KNEE_DEFAULT_COUNTS = 389.5
HIP_DEFAULT_RAD = float(hip_angle_rad(HIP_DEFAULT_COUNTS))
KNEE_DEFAULT_LEFT_RAD = float(knee_angle_left_rad(KNEE_DEFAULT_COUNTS))


def hip_action(c):
    return (hip_angle_rad(c) - HIP_DEFAULT_RAD) / ROD_SCALE


def knee_action_left(k):
    return (knee_angle_left_rad(k) - KNEE_DEFAULT_LEFT_RAD) / ROD_SCALE


def hip_counts_from_action(a):
    return hip_counts(HIP_DEFAULT_RAD + ROD_SCALE * np.asarray(a, dtype=np.float64))


def knee_counts_from_action_left(a):
    return knee_counts(KNEE_DEFAULT_LEFT_RAD + ROD_SCALE * np.asarray(a, dtype=np.float64))


def knee_k_from_out(out, S):
    """The knee map input on the robot: switch-aligned ``k = out + 785 - S``."""
    return np.asarray(out, dtype=np.float64) + KNEE_SWITCH_COUNT - np.asarray(S, dtype=np.float64)


# ------------------------------------------------------------------------------------------------- the fit
#: loaded standing points: (label, belly in, hips FL ML RL FR MR RR, knees FL ML RL FR MR RR) -- bundle
#: derived/belly_gaps.csv rows (belly_mean_in, *_out at the typing). RUN-Q's up 1 was typed twice (tables 21.5 / 21.75,
#: belly 22.8125 / 23.0625): their mean. RUN-Q 'free' = json step6 belly_free 22.0 (robot standing, gap ~0).
LOADED_POINTS = (
    ("SU up4", 23.6875, (454, 437, 470, 487, 503, 507), (258, 263, 284, 289, 309, 319)),
    ("SU up5", 24.5625, (491, 472, 506, 519, 534, 538), (272, 278, 299, 303, 324, 331)),
    ("SU up6", 25.6875, (525, 506, 538, 549, 564, 572), (290, 294, 315, 317, 339, 347)),
    ("Q free", 22.0, (402, 403, 463, 402, 401, 406), (235, 252, 257, 253, 267, 273)),
    ("Q gate", 21.875, (400, 406, 463, 402, 402, 405), (232, 251, 248, 249, 261, 269)),
    ("Q up1", 22.9375, (430, 428, 487, 434, 436, 442), (247, 262, 269, 265, 281, 288)),
    ("Q up2", 23.5625, (456, 454, 509, 464, 469, 474), (257, 271, 277, 278, 295, 299)),
    ("Q up3", 24.5, (481, 475, 529, 493, 500, 505), (268, 281, 287, 291, 307, 316)),
    ("Q up4", 25.125, (507, 495, 549, 521, 528, 535), (279, 290, 297, 304, 321, 330)),
    ("Q up5", 25.9375, (530, 517, 568, 544, 555, 566), (290, 299, 307, 317, 340, 344)),
)
#: the order of the six values in LOADED_POINTS' hips / knees (belly_gaps.csv column order)
POINT_LEG_ORDER = ("FL", "ML", "RL", "FR", "MR", "RR")
#: knee strokes S by leg name (climb_file.py:88, the table the runner uses; FR / MR are the boards' pre-swap values,
#: kept for the run: IO-MAP:53, SIM-MATCH row 14). k = out + 785 - S[leg]. Must equal sn3_wrapper.S_KNEE.
S_KNEE = {"FL": 777, "FR": 790, "ML": 792, "MR": 807, "RL": 797, "RR": 812}
LEGS_SIM = ("FL", "FR", "ML", "MR", "RL", "RR")
#: SIM-MATCH row 3: RUN-SU's up-6 GOALS, means per joint type (standup-climb.json increment 6), robot OUT frame
#: (knee goals per leg 290 296 317 318 341 350 out; their k-frame mean = 318.7 + mean(785 - S) = 307.87)
UP6_GOAL_MEAN = (543.7, 318.7)
UP6_KNEE_GOAL_MEAN_K = UP6_GOAL_MEAN[1] + (KNEE_SWITCH_COUNT - sum(S_KNEE.values()) / 6.0)   # 307.87
ROW3_TOL = (15.0, 8.0)
ROW3_ROOT_M = 0.597 + 0.159 + 0.056   # 0.812 (table 23.5 + belly-root + mean gap 2.19 in), SIM-MATCH row 3
ENVELOPE_HIP_MAX_L150 = 605.0


def _plant_env_ok():
    want = {"KRABBY_PLANT": "A15+B_hw1124", "KRABBY_LEG_GEOMETRY": "hw_2026_11_24", "KRABBY_HIP_ACTUATOR": "yh8_500"}
    bad = {k: os.environ.get(k) for k, v in want.items() if os.environ.get(k, "").strip() != v}
    if bad:
        raise RuntimeError(f"sn3_maps: the fit needs the hw1124 plant env on the command: {want}; got {bad}")


def load_sh_kin():
    _plant_env_ok()
    if str(SH_SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SH_SCRIPTS))
    import sh_kin  # noqa: PLC0415
    if not sh_kin.HW_LEG:
        raise RuntimeError("sn3_maps: sh_kin did not load the measured leg")
    return sh_kin


def fit_q(K=None) -> dict:
    """Fit DELTA (rigid - loaded, m) and u(h) from :data:`LOADED_POINTS` with sh_kin's rigid model."""
    K = K or load_sh_kin()
    rows = []
    for label, belly, hips, knees in LOADED_POINTS:
        th = hip_angle_rad(np.array(hips, float))
        k_map = knee_k_from_out(np.array(knees, float), [S_KNEE[l] for l in POINT_LEG_ORDER])   # robot out -> map k
        tk = knee_angle_left_rad(k_map)
        u, z = K.toe_uz(th, tk)
        hg = K.h_geom(th, tk)
        rows.append(dict(label=label, belly_in=belly, h_meas=belly * IN + BELLY_BELOW_ROOT_M, u_mean=float(np.mean(u)),
                         h_rigid_mean=float(np.mean(hg)), rigid_toe_dev_in=[round(float(x), 3) for x in
                                                                              (hg - np.mean(hg)) / IN],
                         hip_mean=float(np.mean(hips)), knee_out_mean=float(np.mean(knees)),
                         knee_k_mean=float(np.mean(k_map))))
    h = np.array([r["h_meas"] for r in rows])
    d = np.array([r["h_rigid_mean"] for r in rows]) - h
    u = np.array([r["u_mean"] for r in rows])
    A = np.vstack([np.ones_like(h), h - 0.8]).T
    (ua, ub), *_ = np.linalg.lstsq(A, u, rcond=None)
    for r, di in zip(rows, d):
        r["delta_in"] = round(float(di / IN), 4)
    return dict(delta_m=float(d.mean()), delta_sd_m=float(d.std()), u_a=float(ua), u_b=float(ub),
                u_resid_sd_m=float(np.std(u - A @ np.array([ua, ub]))), points=rows)


def q_pose(h, fit, K=None):
    """(hip_rad, knee_left_rad) of the re-anchored posture at root height(s) ``h``."""
    K = K or load_sh_kin()
    h = np.asarray(h, dtype=np.float64)
    u = fit["u_a"] + fit["u_b"] * (h - 0.8)
    hm = h + fit["delta_m"]
    z = -(hm - K.PAD_HALF_AXIAL_M)
    for _ in range(60):
        th, tk, ok = K.ik_toe(u, z)
        z = -(hm - K.pad_drop(th, tk))
    th, tk, ok = K.ik_toe(u, z)
    if not np.all(ok):
        raise RuntimeError("sn3_maps: q pose unreachable")
    return th, tk


def q_table(fit, K=None):
    h = np.round(np.arange(Q_H_LO, Q_H_HI + Q_STEP / 2, Q_STEP), 6)
    th, tk = q_pose(h, fit, K)
    qh = (th - HIP_DEFAULT_RAD) / ROD_SCALE
    qk = (tk - KNEE_DEFAULT_LEFT_RAD) / ROD_SCALE
    if not (np.all(np.diff(qh) > 0) and np.all(np.diff(qk) < 0)):
        raise RuntimeError("sn3_maps: q not monotone (hip rising, knee-left action falling with h)")
    return h, qh, qk


def q_interp(h, table):
    """Linear interpolation in a q table (h clamped to its range): (q_hip, q_knee_left) action units."""
    th, tqh, tqk = (np.asarray(x, dtype=np.float64) for x in table)
    hc = np.clip(np.asarray(h, dtype=np.float64), th[0], th[-1])
    return np.interp(hc, th, tqh), np.interp(hc, th, tqk)


def knee_out_per_leg(k):
    """Robot knee OUT counts per leg (FL FR ML MR RL RR) for map count k: out = k - 785 + S[leg]."""
    return [float(k) - KNEE_SWITCH_COUNT + S_KNEE[l] for l in LEGS_SIM]


def row3_gate(table) -> dict:
    """SIM-MATCH row 3 in ONE frame per joint: hips in out counts (no S); knees in map k against the k-frame mean of
    the up-6 goals, and (the same check) the six legs' out counts against the out-frame mean 318.7."""
    qh, qk = q_interp(ROW3_ROOT_M, table)
    hc, kc = float(hip_counts_from_action(qh)), float(knee_counts_from_action_left(qk))
    k_out_mean = float(np.mean(knee_out_per_leg(kc)))
    h_top = 23.0 * IN + 3.0 * IN + BELLY_BELOW_ROOT_M
    qh_top, qk_top = q_interp(h_top, table)
    hip_top = float(hip_counts_from_action(qh_top))
    k_top = float(knee_counts_from_action_left(qk_top))
    err = (hc - UP6_GOAL_MEAN[0], kc - UP6_KNEE_GOAL_MEAN_K)
    return {"root_m": ROW3_ROOT_M,
            "frames": "hip: robot out counts (= map counts); knee: map k = out + 785 - S[leg] (S by leg name)",
            "q_counts": [round(hc, 2), round(kc, 2)], "target_counts": [UP6_GOAL_MEAN[0], round(UP6_KNEE_GOAL_MEAN_K, 2)],
            "err_counts": [round(err[0], 2), round(err[1], 2)], "tol_counts": list(ROW3_TOL),
            "knee_out_frame": {"q_out_six_leg_mean": round(k_out_mean, 2), "target_out_mean": UP6_GOAL_MEAN[1],
                               "err": round(k_out_mean - UP6_GOAL_MEAN[1], 2)},
            "pass_anchor": abs(err[0]) <= ROW3_TOL[0] and abs(err[1]) <= ROW3_TOL[1],
            "reproduction_note": "the gate point (RUN-SU up 6, 0.812 m) is one of the ten fit points: a reproduction "
                                 "check; leave_one_out gives the error with that point left out of the fit",
            "top_root_m": round(h_top, 5), "top_hip_counts": round(hip_top, 2), "top_knee_k": round(k_top, 2),
            "top_pose_out_per_leg": {"legs": list(LEGS_SIM), "hip_out": [round(hip_top, 2)] * 6,
                                     "knee_out": [round(x, 2) for x in knee_out_per_leg(k_top)]},
            "envelope_hip_max": ENVELOPE_HIP_MAX_L150, "pass_envelope": hip_top <= ENVELOPE_HIP_MAX_L150}


def round_trip(fit, table) -> dict:
    """Knees only (fix list r1 item 1): at each fit point, q(h_meas)'s knee k -> per-leg out -> six-leg mean, minus the
    measured six-leg mean out. Pass: ten-point mean within +-2 counts and every point within +-8."""
    res = []
    for r in fit["points"]:
        _, qk = q_interp(r["h_meas"], table)
        k = float(knee_counts_from_action_left(qk))
        res.append(round(float(np.mean(knee_out_per_leg(k))) - r["knee_out_mean"], 3))
    m = float(np.mean(res))
    return {"per_point_counts": dict(zip([r["label"] for r in fit["points"]], res)), "mean_counts": round(m, 3),
            "pass": abs(m) <= 2.0 and all(abs(x) <= 8.0 for x in res), "tol": {"mean": 2.0, "each": 8.0}}


def leave_one_out(K, label="SU up6") -> dict:
    """Refit without one point and read row 3 at 0.812 m."""
    global LOADED_POINTS
    keep = LOADED_POINTS
    try:
        LOADED_POINTS = tuple(p for p in keep if p[0] != label)
        f = fit_q(K)
        h, qh, qk = q_table(f, K)
        g = row3_gate((h, qh, qk))
    finally:
        LOADED_POINTS = keep
    return {"left_out": label, "q_counts": g["q_counts"], "err_counts": g["err_counts"],
            "delta_in": round(f["delta_m"] / IN, 4)}


def maps_table():
    hc = np.arange(0, HIP_FULL + 1, dtype=np.float64)
    kc = np.arange(0, KNEE_FULL + 1 + (KNEE_SWITCH_COUNT - KNEE_FULL), dtype=np.float64)   # 0..785
    ha = hip_angle_rad(hc)
    ka = knee_angle_left_rad(kc)
    # counts per action unit (local slope), central differences
    hs = 1.0 / np.gradient(hip_action(hc), hc)
    ks = 1.0 / np.gradient(knee_action_left(kc), kc)
    return hc, ha, hs, kc, ka, ks


def export(out_dir: Path) -> dict:
    K = load_sh_kin()
    # pins: this module's maps against the plant's own dims and sh_kin linkage
    d = K.dims
    for k_, v in FIT.items():
        if abs(d.HW_FIT_2026_11_24[k_] - v) > 0:
            raise RuntimeError(f"sn3_maps: FIT[{k_}] {v} != dims {d.HW_FIT_2026_11_24[k_]}")
    for c in (0.0, 300.0, 534.5, 900.0, 1069.0):
        if abs(float(hip_angle_rad(c)) - math.radians(d.hw_hip_deg(c))) > 1e-12:
            raise RuntimeError("sn3_maps: hip map != dims")
    for c in (0.0, 157.0, 389.5, 779.0):
        if abs(float(knee_angle_left_rad(c)) - math.radians(90.0 - d.hw_knee_interior_deg(c))) > 1e-12:
            raise RuntimeError("sn3_maps: knee map != dims")
    if abs(HIP_DEFAULT_RAD - K.TH0) > 1e-9 or abs(KNEE_DEFAULT_LEFT_RAD - K.TK0) > 1e-9:
        raise RuntimeError(f"sn3_maps: defaults {HIP_DEFAULT_RAD} {KNEE_DEFAULT_LEFT_RAD} != sh_kin {K.TH0} {K.TK0}")
    fit = fit_q(K)
    h, qh, qk = q_table(fit, K)
    gate = row3_gate((h, qh, qk))
    rt = round_trip(fit, (h, qh, qk))
    loo = leave_one_out(K)
    if not rt["pass"]:
        raise RuntimeError(f"sn3_maps: knee round trip fails {rt}")
    out_dir.mkdir(parents=True, exist_ok=True)
    qrows = [[round(float(a), 6), float(b), float(c), round(float(hip_counts_from_action(b)), 3),
              round(float(knee_counts_from_action_left(c)), 3)] for a, b, c in zip(h, qh, qk)]
    qdoc = {
        "schema": "sn3-q-v0",
        "plant": "A15+B_hw1124",
        "what": "re-anchored posture map q(h): the loaded robot's standing pose at root height h (SIM-MATCH row 3)",
        "columns": ["h_root_m", "q_hip_action", "q_knee_left_action", "hip_out_counts", "knee_map_counts_k (robot out = k - 785 + S[leg])"],
        "h_range_m": [Q_H_LO, Q_H_HI], "grid_step_m": Q_STEP,
        "outside_range": "clamp h to the range before interpolating (linear)",
        "action_units": "absolute about the mid-stroke defaults (angle = default + 0.25 rad x action); right legs' "
                        "knee action = -q_knee_left; no node has q = 0 (h0 = 0.9134 is outside the range)",
        "h0_m": H0, "height_obs_scale": HEIGHT_OBS_SCALE,
        "e15": "E 15 = (h_lim - h0) / height_obs_scale, current step only",
        "fit": {k_: v for k_, v in fit.items() if k_ != "points"}, "fit_points": fit["points"],
        "row3_gate": gate, "knee_round_trip": rt, "row3_leave_one_out": loo,
        "knee_S": dict(S_KNEE), "knee_S_source": "climb_file.py:88 (the runner's table); refuse a runner whose S "
                                                 "differs (refit then)",
        "knee_out_rule": "robot knee out = k - 785 + S[leg]",
        "rows": qrows,
    }
    hc, ha, hs, kc, ka, ks = maps_table()
    mdoc = {
        "schema": "sn3-maps-v0",
        "plant": "A15+B_hw1124 (refit v4, crab_hex_dimensions.HW_FIT_2026_11_24)",
        "per": "joint TYPE (the six legs share one map in the plant); per-leg differences are the robot's own (homes, "
               "S, floors) and reach the network through its inputs",
        "hip": {"input": "hip out = OUT_SIGN x (count - home), OUT_SIGN -1 (counts out from the curl switch)",
                "valid_counts": [0, HIP_FULL], "angle": "sim hip joint angle, rad, + = femur down, all legs",
                "default_counts": HIP_DEFAULT_COUNTS, "default_rad": HIP_DEFAULT_RAD,
                "counts_per_action_unit": "column 3 (local slope, counts per 0.25 rad)",
                "columns": ["counts", "angle_rad", "counts_per_action_unit"],
                "rows": [[int(a), float(b), round(float(c), 4)] for a, b, c in zip(hc, ha, hs)]},
        "knee": {"input": "k = out + knee_switch_count - S[leg], out = +1 x (count - home) (switch-aligned)",
                 "knee_switch_count": KNEE_SWITCH_COUNT,
                 "valid_counts": [0, KNEE_SWITCH_COUNT],
                 "plant_rod_window_counts": [0, KNEE_FULL],
                 "angle": "sim knee joint angle, LEFT convention, rad (+ folds the toe inboard); for the right legs "
                          "FR, MR, RR the obs column and the action are -left (the runner negates them)",
                 "default_counts": KNEE_DEFAULT_COUNTS, "default_left_rad": KNEE_DEFAULT_LEFT_RAD,
                 "columns": ["k", "angle_left_rad", "counts_per_action_unit"],
                 "rows": [[int(a), float(b), round(float(c), 4)] for a, b, c in zip(kc, ka, ks)]},
        "action": "angle_target = default + 0.25 x action (hip; knee left convention); exact on hw1124 (the knee "
                  "rides on the femur, no hip coupling), rods clamped to their windows",
        "obs": "E 29-34 hips, 35-40 knees = angle - default (rad), right knees negated; velocities x 0.05",
    }
    (out_dir / "q_table.json").write_text(json.dumps(qdoc, indent=1) + "\n")
    (out_dir / "maps.json").write_text(json.dumps(mdoc, indent=1) + "\n")
    return {"fit": {k_: v for k_, v in fit.items() if k_ != "points"}, "row3_gate": gate, "knee_round_trip": rt, "row3_leave_one_out": loo}


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "export":
        out = Path(sys.argv[2]) if len(sys.argv) > 2 else EXP / "exports" / "step4"
        print(json.dumps(export(out), indent=1))
    else:
        print(__doc__)
