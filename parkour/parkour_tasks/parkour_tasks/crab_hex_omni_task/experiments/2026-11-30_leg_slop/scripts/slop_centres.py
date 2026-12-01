#!/usr/bin/env python3
"""Leg slop, PLAN step 1: centres from the robot logs + checks (a) (b) (c). CPU only, minutes.

Inputs (read through git, nothing downloaded):
* the 2026-11-30 stand_drive runs on ``feat/hall-calibration-end-detection`` @ 9922c9e3
  (``firmware/fixround-inputs/2026-11-30/runs/``; run 8 = ``standdrive-20261130-143045``);
* the laptop's 11-30 per-leg toe-offset fit (runs 3-8, floor and tilt included), quoted in PLAN §1 #3;
* the hw1124 plant's own kinematics (``2026-10-13_stand_height/scripts/sh_kin.py``, ``crab_hex_foot_fk.py``), loaded
  with ``KRABBY_PLANT=A15+B_hw1124`` set in THIS process only.

Model (stated, not fitted):
* each leg is two joint springs in series (hip pitch k_h, knee k_k, N*m/rad); a vertical toe load F gives a vertical
  toe deflection F * (J_h^2 / k_h + J_k^2 / k_k), J_j = dz_toe / dtheta_j (horizontal toe motion free). "Vertical-
  equivalent stiffness" k_v = 1 / that compliance;
* the hip / knee split is ROD-AXIAL: each joint's spring is an axial spring in its actuator's load path (screw, nut,
  clevis pins, mounts), k_j = k_rod_j * (dL_j / dtheta_j)^2, with the knee / hip rod-stiffness ratio drawn wide. (A
  split of the VERTICAL compliance is ill-conditioned here: the tibia is near vertical at the stand poses, so the
  knee's vertical lever is 0.03-0.28 m and a knee carrying most of the sag would be 18 N*m/rad, floppy sideways);
* the joint stiffness is the physical constant: it is identified at run 8's per-leg stand pose (stand_zero counts) and
  re-evaluated at the net's poses;
* stance pitch / roll stability: vertical springs at the toes against the gravity destabilizer m g h (h = the settled
  root height, an upper bound on the CoM height).

    python -I -B slop_centres.py        -> results/slop_params_v0.json, results/slop_centres.md; exit 0, 3 = STOP flag
"""
from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
# THIS process only (never exported): the measured-leg plant, before any crab_hex module loads.
os.environ["KRABBY_PLANT"] = "A15+B_hw1124"
os.environ["KRABBY_LEG_GEOMETRY"] = "hw_2026_11_24"
os.environ["KRABBY_HIP_ACTUATOR"] = "yh8_500"

import csv  # noqa: E402
import gzip  # noqa: E402
import importlib.util  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import statistics as st  # noqa: E402
import subprocess  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
CAMP = HERE.parent
EXPS = CAMP.parent
TASKS = EXPS.parents[1]
REPO = EXPS.parents[4]
SH_KIN = EXPS / "2026-10-13_stand_height" / "scripts" / "sh_kin.py"
FOOT_FK = TASKS / "crab_hex_forward_task" / "mdp" / "crab_hex_foot_fk.py"
RUNS_REF = "9922c9e3"
RUNS_DIR = "firmware/fixround-inputs/2026-11-30/runs"
RUN8 = "standdrive-20261130-143045"
OUT_JSON = CAMP / "results" / "slop_params_v0.json"
OUT_MD = CAMP / "results" / "slop_centres.md"

G = 9.81
IN = 0.0254
LEGS = ("FL", "FR", "ML", "MR", "RL", "RR")
MASS_RANGE_KG = (128.0, 159.3)            # Nick 2026-11-30 (128 kg no batteries, 159.3 with)
EXPLICIT_STABLE_K = 2000.0                # crab_hex_scene_cfg.py:111-115 (explicit drives at dt 0.005)
KV_RANGE = (2500.0, 10000.0)              # PLAN §3 (0.5-2x the 5 kN/m centre)
KV_CENTRE = 5000.0
ROD_RATIO = (1.0 / 3.0, 3.0)              # knee / hip rod-axial stiffness, drawn log-uniform
TOE_FIT_IN = {"FL": -2.67, "FR": -2.38, "ML": -5.12, "MR": -1.54, "RL": -4.16, "RR": -1.84}   # laptop 11-30
K1_HEIGHTS = (0.602, 0.713, 0.822, 0.9134, 1.074, 1.184, 1.270)   # scenarios_sh.yaml hwalkstop, A15+B_hw1124
STAND_NET_NEUTRAL_H = 0.9134


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


K = _load(SH_KIN, "_slop_sh_kin")
FK = _load(FOOT_FK, "_slop_foot_fk")
D = K.dims
assert D.LEG_GEOMETRY_NAME == "hw_2026_11_24" and abs(K.H_SETTLED - 0.9134) < 1e-9, (D.LEG_GEOMETRY_NAME, K.H_SETTLED)


def git_gz(name: str) -> bytes:
    raw = subprocess.run(["git", "show", f"{RUNS_REF}:{RUNS_DIR}/{name}.gz"], cwd=REPO, capture_output=True,
                         check=True).stdout
    return gzip.decompress(raw)


def run_json(stamp: str) -> dict:
    return json.loads(git_gz(f"{stamp}.json"))


def angles_from_counts(hip_c: float, knee_c: float) -> tuple[float, float]:
    """Sim left-convention (th, tk), rad, at hall counts (hip from curl, knee from its curl stop)."""
    return math.radians(D.hw_hip_deg(hip_c)), math.radians(90.0 - D.hw_knee_interior_deg(knee_c))


def jac_z(th: float, tk: float) -> tuple[float, float]:
    phi = th + tk
    return (-K.FEMUR_LEN_M * math.cos(th) + K.TIBIA_LEN_M * math.sin(phi), K.TIBIA_LEN_M * math.sin(phi))


def rod_arms(th: float, tk: float) -> tuple[float, float]:
    """|dL/dtheta| (m/rad) of the hip and knee rods at a pose (femur-mounted knee: dLk/dth = 0)."""
    return abs(float(K.dLh_dth(th))), abs(float(K.dLk_dtk(th, tk)))


def joint_k(kv: float, ratio: float, jh: float, jk: float, rh: float, rk: float) -> tuple[float, float]:
    """Joint stiffness (N*m/rad) giving vertical k_v at a pose with toe levers (jh, jk), rod arms (rh, rk) and knee/hip
    rod-stiffness ratio: k_rod_hip = k_v * (jh^2 / rh^2 + jk^2 / (ratio * rk^2))."""
    k_rod_h = kv * (jh * jh / (rh * rh) + jk * jk / (ratio * rk * rk))
    return k_rod_h * rh * rh, ratio * k_rod_h * rk * rk


def hip_share(kh: float, kk: float, jh: float, jk: float) -> float:
    return (jh * jh / kh) / (jh * jh / kh + jk * jk / kk)


def vertical_k(kh: float, kk: float, jh: float, jk: float) -> float:
    return 1.0 / (jh * jh / kh + jk * jk / kk)


def neutral_angles(h: float) -> tuple[float, float]:
    th, tk, ok = K.stance_angles(h)
    assert bool(ok), h
    return float(th), float(tk)


def main() -> int:
    out: dict = {"_what": "leg-slop PLAN step 1: centres from runs 2-8 + checks (a)(b)(c), hw1124 kinematics",
                 "inputs": {"runs": f"{RUNS_REF}:{RUNS_DIR}", "run8": RUN8, "toe_fit_in": TOE_FIT_IN,
                            "mass_range_kg": MASS_RANGE_KG, "sh_kin": str(SH_KIN.relative_to(REPO))}}
    stop: list[str] = []
    r8 = run_json(RUN8)

    # ---------------------------------------------------------------- mass (#7)
    body, total = float(D.BODY_MASS_KG), float(D.TOTAL_MASS_KG)
    out["mass"] = {"plant_total_kg": total, "body_link_kg": body,
                   "dr_mass_additive_kg": [MASS_RANGE_KG[0] - total, MASS_RANGE_KG[1] - total],
                   "note": "KRABBY_DR_MASS adds kg to the body link at startup, per env (not per episode)"}

    # ---------------------------------------------------------------- stiffness (#1), run 8 step 6
    s6 = r8["step6"]
    pins, free = s6["pins"], float(s6["belly_free"])
    delta_in = {leg: float(pins[leg]) - free for leg in LEGS}
    sum_delta_m = sum(delta_in.values()) * IN
    k_common = [m * G / sum_delta_m for m in MASS_RANGE_KG]
    k_equal = {leg: [m * G / 6.0 / (delta_in[leg] * IN) for m in MASS_RANGE_KG] for leg in LEGS}
    sz = r8["stand_zero"]
    pose8 = {leg: angles_from_counts(sz[f"{leg}HL"], sz[f"{leg}KL"]) for leg in LEGS}
    jac8 = {leg: jac_z(*pose8[leg]) for leg in LEGS}
    arm8 = {leg: rod_arms(*pose8[leg]) for leg in LEGS}
    th_n, tk_n = neutral_angles(STAND_NET_NEUTRAL_H)
    jac_n = jac_z(th_n, tk_n)
    box = []          # joint stiffness over the (k_v, s) box at run 8's poses, and k_v they give at the neutral
    for leg in LEGS:
        for kv in KV_RANGE:
            for ratio in ROD_RATIO:
                kh, kk = joint_k(kv, ratio, *jac8[leg], *arm8[leg])
                box.append({"leg": leg, "kv": kv, "ratio": ratio, "kh": kh, "kk": kk,
                            "hip_share_run8": hip_share(kh, kk, *jac8[leg]),
                            "kv_neutral": vertical_k(kh, kk, *jac_n)})
    kc = {leg: joint_k(KV_CENTRE, 1.0, *jac8[leg], *arm8[leg]) for leg in LEGS}
    kh_all, kk_all = [b["kh"] for b in box], [b["kk"] for b in box]
    out["stiffness"] = {
        "run8_pins_in": pins, "belly_free_in": free, "delta_in": delta_in, "sum_delta_in": sum(delta_in.values()),
        "k_common_n_per_m": k_common, "k_equal_load_n_per_m": k_equal,
        "k_equal_load_span": [min(min(v) for v in k_equal.values()), max(max(v) for v in k_equal.values())],
        "run8_pose_deg": {leg: [math.degrees(a) for a in pose8[leg]] for leg in LEGS},
        "run8_jz_m_per_rad": {leg: list(jac8[leg]) for leg in LEGS},
        "neutral_pose_deg": [math.degrees(th_n), math.degrees(tk_n)], "neutral_jz_m_per_rad": list(jac_n),
        "run8_rod_arm_m_per_rad": {leg: list(arm8[leg]) for leg in LEGS},
        "kv_range_n_per_m": KV_RANGE, "kv_centre": KV_CENTRE, "rod_ratio": ROD_RATIO,
        "hip_share_span_run8": [min(b["hip_share_run8"] for b in box), max(b["hip_share_run8"] for b in box)],
        "centre_joint_k": {leg: {"kh": kc[leg][0], "kk": kc[leg][1]} for leg in LEGS},
        "joint_k_span": {"kh": [min(kh_all), max(kh_all)], "kk": [min(kk_all), max(kk_all)]},
        "kv_at_neutral_span": [min(b["kv_neutral"] for b in box), max(b["kv_neutral"] for b in box)],
        "reading_error_in": 0.25,
        "note": "two load points (first contact, belly free), reading error +-0.25 in per entry: linearity unknown",
    }
    # (a) the drawn joint stiffness vs the explicit-stable k (decides #6's rule)
    out["check_a"] = {
        "explicit_stable_k": EXPLICIT_STABLE_K,
        "kh_span": [min(kh_all), max(kh_all)], "kk_span": [min(kk_all), max(kk_all)],
        "all_explicit_stable": max(kh_all) <= EXPLICIT_STABLE_K and max(kk_all) <= EXPLICIT_STABLE_K,
        "share_above": sum(1 for b in box if max(b["kh"], b["kk"]) > EXPLICIT_STABLE_K) / len(box),
    }

    # ---------------------------------------------------------------- (b) stance pitch / roll stability at the neutral
    toes = {leg: FK.leg_points(leg, 0.0, th_n, tk_n)["toe"] for leg in LEGS}
    xs = np.array([toes[l][0] for l in LEGS])
    ys = np.array([toes[l][1] for l in LEGS])
    xs_c, ys_c = xs - xs.mean(), ys - ys.mean()
    h_c = float(K.H_SETTLED)
    rows_b = []
    for kv in (KV_RANGE[0], KV_CENTRE, KV_RANGE[1]):
        worst = None
        for s in np.exp(np.linspace(math.log(ROD_RATIO[0]), math.log(ROD_RATIO[1]), 13)):
            # joint k at each leg's run-8 pose at (kv, ratio), then the MEAN k_v those give at the neutral
            kvn = float(np.mean([vertical_k(*joint_k(kv, float(s), *jac8[l], *arm8[l]), *jac_n) for l in LEGS]))
            kp, kr = kvn * float((xs_c ** 2).sum()), kvn * float((ys_c ** 2).sum())
            for m in MASS_RANGE_KG:
                ratio_p = kp / (m * G * h_c)
                if worst is None or ratio_p < worst["pitch_ratio"]:
                    worst = {"kv_run8": kv, "ratio": float(s), "kv_neutral": kvn, "mass": m,
                             "pitch_stiffness": kp, "roll_stiffness": kr, "destab": m * G * h_c,
                             "pitch_ratio": ratio_p, "roll_ratio": kr / (m * G * h_c)}
        rows_b.append(worst)
    # the floor: smallest run-8 k_v whose worst-case pitch ratio is 1
    lo_case = rows_b[0]
    floor_kv = KV_RANGE[0] / lo_case["pitch_ratio"]
    out["check_b"] = {"toe_x_m": dict(zip(LEGS, xs.tolist())), "toe_y_m": dict(zip(LEGS, ys.tolist())),
                      "h_com_bound_m": h_c, "rows": rows_b, "stable_floor_kv_run8": floor_kv,
                      "run8_secant_lo": k_common[0],
                      "rule": "PLAN: floor above run 8's secant -> STOP and ask; floor inside (2.5 kN/m, secant] -> "
                              "raise the low end to the floor and report"}
    if floor_kv > k_common[0]:
        stop.append(f"check (b): the stable floor {floor_kv:.0f} N/m is above run 8's secant {k_common[0]:.0f} N/m")
    kv_lo = max(KV_RANGE[0], floor_kv * 1.0)

    # ---------------------------------------------------------------- hanging gravity torque (the spring's rest angle)
    tau_h, tau_k = K.stance_joint_torques(th_n, tk_n, 0.0, leg_weight=True)
    out["hanging"] = {"tau_hip_nm": float(tau_h), "tau_knee_nm": float(tau_k),
                      "sag_deg_at_centre": {leg: [math.degrees(abs(float(tau_h)) / kc[leg][0]),
                                                  math.degrees(abs(float(tau_k)) / kc[leg][1])] for leg in LEGS},
                      "note": "femur + tibia + pad weight at the neutral (sh_kin.stance_joint_torques, no toe load); "
                              "the actuator point masses are left out. The spring's rest angle is offset against "
                              "this sag so a hanging leg settles at the rod-side (map) angle"}

    # ---------------------------------------------------------------- (c) height error over the K1 heights
    toe_mean_in = -float(np.mean(list(TOE_FIT_IN.values())))
    rows_c = []
    for h in K1_HEIGHTS:
        th, tk = neutral_angles(h)
        jz = jac_z(th, tk)
        row = {"h_cmd": h, "pose_deg": [math.degrees(th), math.degrees(tk)]}
        for tag, kv in (("lo", kv_lo), ("centre", KV_CENTRE), ("hi", KV_RANGE[1])):
            kvn = float(np.mean([vertical_k(*joint_k(kv, 1.0, *jac8[l], *arm8[l]), *jz) for l in LEGS]))
            sag = [m * G / 6.0 / kvn for m in MASS_RANGE_KG]
            row[f"kv_{tag}"] = kvn
            row[f"sag_in_{tag}"] = [x / IN for x in sag]
            row[f"net_in_{tag}"] = [toe_mean_in - x / IN for x in sag]
        rows_c.append(row)
    out["check_c"] = {"toe_drop_mean_in": toe_mean_in, "rows": rows_c,
                      "sign": "net = toe drop (body higher) - sag (body lower); + = the body stands above h_cmd",
                      "run8_observed": "stood within about +-1 in of the map (laptop, 11-30)",
                      "note": "the posture-map correction is sized from step 5's centre cell, never from this"}

    # ---------------------------------------------------------------- #2 home offsets, #5 dead zone / breakaway
    homes = {}
    for stamp in ("094426", "110713", "111558", "114016", "133534", "133742", "140421", "143045"):
        for j, v in (run_json(f"standdrive-20261130-{stamp}").get("homes") or {}).items():
            if abs(v) <= 30:      # partial-home events (|v| 160-540) are not offsets
                homes.setdefault(j, []).append(v)
    back = [v for c in r8["cycles"] for v in c["back_vs_zero"].values()]
    held = [v for c in r8["cycles"] for v in c["held_vs_up"].values()]
    stops_loaded, stops_air, coasts = [], [], []
    for rec in r8["records"]:
        for j, m in rec["joints"].items():
            if m.get("state") == "settled" and m.get("stop_error") is not None:
                (stops_loaded if rec.get("loaded") else stops_air).append(float(m["stop_error"]))
            if m.get("coast") is not None and m.get("state") == "settled":
                coasts.append(float(m["coast"]))
    out["home_offsets"] = {"homes_by_joint": homes,
                           "knee_home_span": [min(v for j, l in homes.items() if j.endswith("KL") for v in l),
                                              max(v for j, l in homes.items() if j.endswith("KL") for v in l)],
                           "hip_home_span": [min(v for j, l in homes.items() if j.endswith("HL") for v in l),
                                             max(v for j, l in homes.items() if j.endswith("HL") for v in l)],
                           "laptop": "knee curl-end +-15 counts boot to boot, push-dependent to ~20; bolts shift "
                                     "travel 11-30 counts",
                           "range_counts": {"knee": 20, "hip": 15}}
    out["dead_zone"] = {"run8_back_vs_zero": [min(back), max(back)], "run8_held_vs_up": [min(held), max(held)],
                        "stop_error_loaded": [min(stops_loaded), max(stops_loaded)] if stops_loaded else None,
                        "stop_error_air": [min(stops_air), max(stops_air)] if stops_air else None,
                        "coast": [min(coasts), max(coasts)] if coasts else None,
                        "firmware": "Kp 1, deadband 12, PWM floor 20 (README item 4); host skips moves within "
                                    "max(coast, 12)",
                        "half_width_range_counts": [5, 20]}
    out["breakaway"] = breakaway_from_csv(r8)

    # ---------------------------------------------------------------- the draw spec step 2 builds
    out["draws"] = {
        "kv_n_per_m": {"per": "leg", "range": [kv_lo, KV_RANGE[1]], "centre": KV_CENTRE,
                       "at": "run 8's per-leg stand pose -> joint k (constant); re-evaluated at the live pose"},
        "rod_ratio_knee_over_hip": {"per": "leg", "range": list(ROD_RATIO), "centre": 1.0, "draw": "log-uniform",
                                    "use": "k_j = k_rod_j * (dL_j/dtheta_j)^2 at run 8's pose; k_rod_hip from k_v"},
        "zeta": {"per": "joint", "range": [0.1, 1.0], "centre": 0.5,
                 "reference": "stance heave: omega_n = sqrt(k_v / (m / 6)); joint d = k_joint * 2 zeta / omega_n"},
        "pin_play_toe_in": {"per": "joint", "range": [0.0, 1.0], "centre": 0.5},
        "yaw_backlash_counts_full_width": {"per": "leg", "range": [15, 40], "centre": 27,
                                           "deg_per_count": 3.0 / 26.5},
        "home_offset_counts": {"per": "joint", "knee": [-20, 20], "hip": [-15, 15]},
        "toe_drop_in": {"per": "leg", "range": [0.0, 5.5], "centre": toe_mean_in},
        "dead_zone_half_width_counts": {"per": "joint", "range": [5, 20], "centre": 12},
        "breakaway_delay_s": {"per": "joint", "range": [0.0, 0.8], "centre": 0.3},
        "breakaway_ramp_s": {"per": "joint", "range": [0.2, 1.0], "centre": 0.5},
        "mass_total_kg": {"per": "env (startup)", "range": list(MASS_RANGE_KG)},
    }
    out["stop"] = stop
    OUT_JSON.write_text(json.dumps(out, indent=1, default=float) + "\n")
    OUT_MD.write_text(render_md(out))
    print(f"SLOP_CENTRES wrote {OUT_JSON.name}, {OUT_MD.name}; stop={stop}")
    return 3 if stop else 0


def breakaway_from_csv(r8: dict) -> dict:
    """Loaded step-8 moves: seconds from the goal change to the first move of >= 2 counts, and the PWM ramp rate."""
    rows = list(csv.DictReader(io.StringIO(git_gz(f"{RUN8}.csv").decode())))
    joints = [k[:-6] for k in rows[0] if k.endswith("_count") and k[2:4] in ("HL", "KL")]
    delays, ramps = [], []
    for j in joints:
        prev_goal, t_goal, c0, moved, pwm_hist = None, None, None, False, []
        for r in rows:
            if r["step"] != "8":
                prev_goal = r[f"{j}_goal"]
                continue
            g = r[f"{j}_goal"]
            t = float(r["t"])
            c = float(r[f"{j}_count"]) if r[f"{j}_count"] not in ("", None) else None
            if g and g != prev_goal:
                t_goal, c0, moved, pwm_hist = t, c, False, []
            prev_goal = g
            if t_goal is None or c is None or c0 is None or moved:
                continue
            pwm = r[f"{j}_pwm"]
            if pwm not in ("", None):
                pwm_hist.append((t, abs(float(pwm))))
            if abs(c - c0) >= 2:
                moved = True
                dt = t - t_goal
                if dt < 3.0:
                    delays.append(dt)
                if len(pwm_hist) >= 2 and pwm_hist[-1][0] > pwm_hist[0][0]:
                    ramps.append((pwm_hist[-1][1] - pwm_hist[0][1]) / (pwm_hist[-1][0] - pwm_hist[0][0]))
    q = (lambda xs, p: float(np.percentile(xs, p)) if xs else None)
    return {"n": len(delays), "first_2_counts_s": {"p10": q(delays, 10), "p50": q(delays, 50), "p90": q(delays, 90),
                                                   "max": max(delays) if delays else None},
            "pwm_ramp_per_s_p50": q(ramps, 50),
            "note": "host-tick timing (batches ~0.16 s): the delay is detector- and batching-dependent"}


def render_md(o: dict) -> str:
    s, b, c = o["stiffness"], o["check_b"], o["check_c"]
    L = [
        "# Leg slop, step 1: centres and checks (generated by `scripts/slop_centres.py`)",
        "",
        f"**STOP flags:** {o['stop'] or 'none'}",
        "",
        "## #1 stiffness (run 8, step 6)",
        f"- Pins {s['run8_pins_in']}, belly free {s['belly_free_in']} in: per-leg sag {s['delta_in']} "
        f"(sum {s['sum_delta_in']:.1f} in).",
        f"- Common-k secant: {s['k_common_n_per_m'][0]:.0f}-{s['k_common_n_per_m'][1]:.0f} N/m per leg "
        f"(128-159.3 kg); equal loads: {s['k_equal_load_span'][0]:.0f}-{s['k_equal_load_span'][1]:.0f} N/m.",
        f"- Joint stiffness over k_v {s['kv_range_n_per_m']} x knee/hip rod ratio {s['rod_ratio']} at run 8's poses: hip "
        f"{s['joint_k_span']['kh'][0]:.0f}-{s['joint_k_span']['kh'][1]:.0f}, knee "
        f"{s['joint_k_span']['kk'][0]:.0f}-{s['joint_k_span']['kk'][1]:.0f} N*m/rad; at the net's neutral that is "
        f"k_v {s['kv_at_neutral_span'][0]:.0f}-{s['kv_at_neutral_span'][1]:.0f} N/m; hip share of the vertical sag at "
        f"run 8 {s['hip_share_span_run8'][0]:.2f}-{s['hip_share_span_run8'][1]:.2f}.",
        "",
        "## (a) explicit-stable limit",
        f"- Every drawn joint stiffness <= {o['check_a']['explicit_stable_k']:.0f}: "
        f"**{o['check_a']['all_explicit_stable']}** (share of box corners above: {o['check_a']['share_above']:.2f}).",
        "",
        "## (b) stance stability at the neutral (vertical toe springs, CoM bound = the settled root height)",
        "| run-8 k_v | worst rod ratio | k_v at neutral | mass | pitch ratio | roll ratio |",
        "|---|---|---|---|---|---|",
    ]
    for r in b["rows"]:
        L.append(f"| {r['kv_run8']:.0f} | {r['ratio']:.2f} | {r['kv_neutral']:.0f} | {r['mass']:.1f} | "
                 f"{r['pitch_ratio']:.2f} | {r['roll_ratio']:.2f} |")
    L += [f"- Stable floor (pitch ratio 1): run-8 k_v {b['stable_floor_kv_run8']:.0f} N/m; run 8's secant "
          f"{b['run8_secant_lo']:.0f}.",
          "",
          "## (c) height error over the K1 heights (+ = body above h_cmd; toe drop mean "
          f"{c['toe_drop_mean_in']:.2f} in)",
          "| h_cmd | sag lo / centre / hi (in, 159 kg) | net lo / centre / hi (in, 159 kg) |",
          "|---|---|---|"]
    for r in c["rows"]:
        L.append(f"| {r['h_cmd']:.3f} | {r['sag_in_lo'][1]:.2f} / {r['sag_in_centre'][1]:.2f} / "
                 f"{r['sag_in_hi'][1]:.2f} | {r['net_in_lo'][1]:+.2f} / {r['net_in_centre'][1]:+.2f} / "
                 f"{r['net_in_hi'][1]:+.2f} |")
    h, d, br = o["hanging"], o["dead_zone"], o["breakaway"]
    L += ["", "## Hanging leg (the spring's rest angle)",
          f"- Gravity torque at the neutral: hip {h['tau_hip_nm']:.1f}, knee {h['tau_knee_nm']:.1f} N*m.",
          "", "## #2 home offsets, #5 dead zone and breakaway",
          f"- Homes (|v| <= 30): knee {o['home_offsets']['knee_home_span']}, hip {o['home_offsets']['hip_home_span']}"
          " counts; laptop: knee +-15 boot to boot, to ~20 with push.",
          f"- Run 8 after the loaded cycles: back-vs-zero {d['run8_back_vs_zero']}, held-vs-up {d['run8_held_vs_up']}"
          f" counts; stop errors loaded {d['stop_error_loaded']}, air {d['stop_error_air']}; coast {d['coast']}.",
          f"- Breakaway (loaded step 8, n {br['n']}): first 2 counts after the goal change {br['first_2_counts_s']}"
          f" s; PWM ramp p50 {br['pwm_ramp_per_s_p50']} /s.",
          "", "## The draw spec (step 2 builds this)", "```json", json.dumps(o["draws"], indent=1), "```", ""]
    return "\n".join(L)


if __name__ == "__main__":
    sys.exit(main())
