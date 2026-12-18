#!/usr/bin/env python3
"""sn3 step 4: bands of the residual-0 stream (SIM-MATCH section 2) from sn3_res0.py's res0.json + res0_series.npz.

Per env, then per quantity: the nominal envs' median and range, the spread envs' 5 / 50 / 95 %, and the REFERENCE band
= [min(spread p5, nominal min), max(spread p95, nominal max)] (Nick 2026-12-10 round 1). Which rows 8b scores, and
their edges, is sn3_bands8b.py's ``triggers`` list (Nick rounds 3b / 3b-2); every row here is reference.

Quantities (PLAN step 8b's trigger list; robot layout FL FR ML MR RL RR, firmware tilt frame):
* rise_root_in: root rise over step N (start -> T_end after h_lim reaches h_cmd); gap_mean_in: the mean of the four
  belly-corner gaps above the table at that time, and each corner's gap;
* d_roll_fw_deg / d_pitch_fw_deg: the body tilt change over step N (firmware frame = -sim); hold_imu_change_deg: the
  largest of |roll|, |pitch| change over the 60-s hold (PLAN section 3's pass: under 0.5 deg);
* pauses per joint (first trips per env), with the far-hip share of HIP pauses (a hip breakaway trip whose move started
  past 558; 0 of 0 reads 0.0 = n/a); re-drive trips (re-drives that tripped again; re-drives sent are not counted);
  clamps per joint (goal ticks clamped by the envelope); plant-driven stops (a joint not cleared in 10 s);
* E 83-88 per leg (the shared function's leg value, max(hip, knee) - 0.5) and per joint c, selected by ROBOT-OBSERVABLE
  rules only (fix list r1 item 3; the robot has no toe load): t = step-N time from its first T write (tick 0), gate =
  the shared function's gate of that joint, computed identically on both sides from en / pwm / time:
  - FIRST-JUMP c (``c_jump_<joint>``): gate = 1 and t <= 1.0 s; first-jump E (``E_jump_<leg>``): either joint of the
    leg at gate > 0 (max of the hip and knee gates > 0) and t <= 1.0 s. Per joint (not pooled); the pooled LEFT/RIGHT row pools ML MR RL RR hips and knees per env.
  - LIFT c (``c_lift_<joint>``): gate = 1 and t >= 3.0 s in step N; LIFT E (``E_lift_<leg>``): the leg's gate = 1 and
    t >= 3.0 s.
  - PWM-150 point: RRHL's c under the lift rule (``pwm150_RRHL_lift_c``) and the first-jump c pooled (all joints /
    LEFT-RIGHT).
  The sim's true toe load only CHECKS the rules (``toe_load_check``): per joint, the share of selected samples with
  toe load < 0.15 x weight / 6 (first-jump rows: "air") or >= 0.7 (lift rows: "loaded"). A first-jump row whose
  samples are mostly loaded tests touchdown time, not the air law: it is labelled ``touchdown_dominated`` and its band
  "no data (air)"; FRONT first-jump rows are "no data" (row 20's FRONT group drop puts c near 0 when all twelve
  drive); rows with no nominal samples or under 5 spread envs are "no data" too. Rows are never dropped.
* step-N END: (h_cmd - h_start) / rate + T_end from step N's first tick (the runner's rule; the sim moves h_lim per
  0.02-s net tick, step-first). T_end evidence (``last_motion``): per env, the last sample with a joint in WAIT / MOVE
  and the last out change, from the time h_lim reaches h_cmd; envs still driving at J0 are CENSORED (reported as
  ">= x s, n still driving").

    python -I sn3_res0_read.py RUN_DIR [--out bands.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

LEGS = ("FL", "FR", "ML", "MR", "RL", "RR")
JOINTS = tuple(f"{l}HL" for l in LEGS) + tuple(f"{l}KL" for l in LEGS)
AIR_LF, LIFT_LF = 0.15, 0.7          # toe-load CHECK thresholds only (not selection)
JUMP_S, LIFT_FROM_S = 1.0, 3.0         # the robot-observable windows (step-N time from the first T write)
MIN_SPREAD_ENVS = 5
FRONT_J = {"FLHL", "FRHL", "FLKL", "FRKL"}


def summary(vals, nominal):
    v = np.asarray(vals, dtype=float)
    nm = np.asarray(nominal, dtype=bool)
    ok = ~np.isnan(v)
    vs, vn = v[ok & ~nm], v[ok & nm]
    if vs.size == 0 and vn.size == 0:
        return None
    out = {"n_spread": int(vs.size), "n_nominal": int(vn.size)}
    if vn.size:
        out.update(nominal_median=float(np.median(vn)), nominal_min=float(vn.min()), nominal_max=float(vn.max()))
    if vs.size:
        out.update(spread_p5=float(np.percentile(vs, 5)), spread_p50=float(np.median(vs)),
                   spread_p95=float(np.percentile(vs, 95)))
    lo = min([x for x in (out.get("spread_p5"), out.get("nominal_min")) if x is not None])
    hi = max([x for x in (out.get("spread_p95"), out.get("nominal_max")) if x is not None])
    out["band_reference"] = [round(lo, 4), round(hi, 4)]
    return out


def masked_median(x, m, axis=0):
    """median of x over axis where m; nan where none."""
    x = np.where(m, x, np.nan)
    with np.errstate(all="ignore"):
        import warnings  # noqa: PLC0415

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmedian(x, axis=axis)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--out")
    o = ap.parse_args(argv)
    d = Path(o.run_dir)
    r = json.loads((d / "res0.json").read_text())
    z = np.load(d / "res0_series.npz")
    nom = np.asarray(r["draws"]["nominal"], dtype=bool)
    labels = r["corner_labels"]                      # sim corner order -> robot corner names
    N = r["N"]
    per_env = {}
    gN = np.asarray(r["gaps_N_in"])
    per_env["rise_root_in"] = r["root_rise_N_in"]
    per_env["gap_mean_in"] = gN.mean(1)
    for i, lab in enumerate(labels):
        per_env[f"gap_{lab}_in"] = gN[:, i]
    per_env["d_roll_fw_deg"] = r["d_roll_fw_N_deg"]
    per_env["d_pitch_fw_deg"] = r["d_pitch_fw_N_deg"]
    hr = np.asarray(r["d_roll_fw_hold_end_deg"]) - np.asarray(r["d_roll_fw_N_deg"])
    hp = np.asarray(r["d_pitch_fw_hold_end_deg"]) - np.asarray(r["d_pitch_fw_N_deg"])
    per_env["hold_imu_change_deg"] = np.maximum(np.abs(hr), np.abs(hp))
    st = {k: np.asarray(v) for k, v in r["stats_N"].items()}
    per_env["pauses_total"] = st["pauses"].sum(1)
    per_env["redrives_total"] = st["redrives"].sum(1)
    per_env["clamps_total"] = st["clamps"].sum(1)
    per_env["starts_total"] = st["starts"].sum(1)
    for j, name in enumerate(JOINTS):
        per_env[f"pauses_{name}"] = st["pauses"][:, j]
        per_env[f"clamps_{name}"] = st["clamps"][:, j]
    lgs = np.asarray(r["leg_gate_share_N"])
    for i, leg in enumerate(LEGS):
        per_env[f"gate_share_{leg}"] = lgs[:, i]

    # E 83-88 and c from the 0.1-s samples
    ph = z["phase"]
    t = z["t"]
    inN = ph == 1
    tN0 = t[inN][0] - 5 * r["dt"]
    tn = t - tN0
    lf = z["lf"]                                   # (T, N, 6)
    lf12 = np.concatenate([lf, lf], axis=2)        # (T, N, 12) the joint's leg
    gate = z["gate"]
    c = z["c"]
    E = z["E"]
    on = gate >= 1.0
    jump = (inN & (tn <= JUMP_S + 1e-6))[:, None, None]
    late = (inN & (tn >= LIFT_FROM_S - 1e-6))[:, None, None]
    sel_jump = on & jump
    sel_lift = on & late
    c_jump = masked_median(c, sel_jump)            # (N, 12)
    c_lift = masked_median(c, sel_lift)
    leg_on = (gate[..., :6] >= 1.0) | (gate[..., 6:] >= 1.0)
    leg_gate_pos = (gate[..., :6] > 0.0) | (gate[..., 6:] > 0.0)
    sel_Ejump = leg_gate_pos & jump[..., :6]
    sel_Elift = leg_on & late[..., :6]
    E_jump = masked_median(E, sel_Ejump)
    E_lift = masked_median(E, sel_Elift)
    for j, name in enumerate(JOINTS):
        per_env[f"c_jump_{name}"] = c_jump[:, j]
        per_env[f"c_lift_{name}"] = c_lift[:, j]
    for i, leg in enumerate(LEGS):
        per_env[f"E_jump_{leg}"] = E_jump[:, i]
        per_env[f"E_lift_{leg}"] = E_lift[:, i]
    rr = JOINTS.index("RRHL")
    per_env["pwm150_RRHL_lift_c"] = c_lift[:, rr]
    lr = np.array([0, 0, 1, 1, 1, 1] * 2, dtype=bool)            # LEFT/RIGHT boards (ML MR RL RR), hips and knees
    per_env["c_jump_leftright_pooled"] = masked_median(c[..., lr].transpose(0, 2, 1).reshape(-1, N),
                                                       sel_jump[..., lr].transpose(0, 2, 1).reshape(-1, N))
    per_env["c_jump_all_pooled"] = masked_median(c.transpose(0, 2, 1).reshape(-1, N),
                                                 sel_jump.transpose(0, 2, 1).reshape(-1, N))

    # the toe-load CHECK of every selection (sim only)
    def share(sel, cond):
        n = sel.sum()
        return (float((sel & cond).sum() / n) if n else None), int(n)

    tlc = {}
    for j, name in enumerate(JOINTS):
        a_s, a_n = share(sel_jump[..., j], lf12[..., j] < AIR_LF)
        l_s, l_n = share(sel_lift[..., j], lf12[..., j] >= LIFT_LF)
        tlc[f"c_jump_{name}"] = {"air_share": a_s, "samples": a_n,
                                 "nominal_envs": int((sel_jump[..., j].any(0) & nom).sum()),
                                 "spread_envs": int((sel_jump[..., j].any(0) & ~nom).sum())}
        tlc[f"c_lift_{name}"] = {"loaded_share": l_s, "samples": l_n,
                                 "nominal_envs": int((sel_lift[..., j].any(0) & nom).sum()),
                                 "spread_envs": int((sel_lift[..., j].any(0) & ~nom).sum())}
    for i, leg in enumerate(LEGS):
        a_s, a_n = share(sel_Ejump[..., i], lf[..., i] < AIR_LF)
        l_s, l_n = share(sel_Elift[..., i], lf[..., i] >= LIFT_LF)
        tlc[f"E_jump_{leg}"] = {"air_share": a_s, "samples": a_n,
                                "nominal_envs": int((sel_Ejump[..., i].any(0) & nom).sum()),
                                "spread_envs": int((sel_Ejump[..., i].any(0) & ~nom).sum())}
        tlc[f"E_lift_{leg}"] = {"loaded_share": l_s, "samples": l_n,
                                "nominal_envs": int((sel_Elift[..., i].any(0) & nom).sum()),
                                "spread_envs": int((sel_Elift[..., i].any(0) & ~nom).sum())}

    for key, msk in (("c_jump_leftright_pooled", lr), ("c_jump_all_pooled", np.ones(12, dtype=bool))):
        a_s, a_n = share(sel_jump[..., msk], lf12[..., msk] < AIR_LF)
        tlc[key] = {"air_share": a_s, "samples": a_n, "nominal_envs": int((sel_jump[..., msk].any((0, 2)) & nom).sum()),
                    "spread_envs": int((sel_jump[..., msk].any((0, 2)) & ~nom).sum())}

    # T_end evidence: last motion after h_lim reaches h_cmd (censored at J0)
    st_ser = z["state"]                             # (T, N, 12) 0 idle 1 wait 2 move 3 coast 4 paused
    out_ser = z["out"]
    tN = tn[inN]
    t_ramp = float(r["t_ramp_s"])
    drv = ((st_ser == 1) | (st_ser == 2))[inN].any(axis=2)        # (Tn, N)
    mov = np.zeros_like(drv)
    mov[1:] = (np.abs(np.diff(out_ser[inN], axis=0)) > 0.05).any(axis=2)
    def last_t(m):
        idx = np.where(m.any(0), m.shape[0] - 1 - np.argmax(m[::-1], axis=0), -1)
        return np.where(idx >= 0, tN[np.clip(idx, 0, None)] - t_ramp, np.nan)
    lst, lmo = last_t(drv), last_t(mov)
    still = drv[-1]
    last_motion = {"t_ramp_s": t_ramp, "t_end_s": float(r["t_N_s"]) - t_ramp, "sample_s": float(tN[1] - tN[0]),
                   "state_last_s": {"nominal_max": float(np.nanmax(lst[nom])) if nom.any() else None,
                                    "spread_p50": float(np.nanmedian(lst[~nom])), "spread_p95": float(np.nanpercentile(lst[~nom], 95)),
                                    "max": float(np.nanmax(lst))},
                   "motion_last_s": {"nominal_max": float(np.nanmax(lmo[nom])) if nom.any() else None,
                                     "spread_p50": float(np.nanmedian(lmo[~nom])), "spread_p95": float(np.nanpercentile(lmo[~nom], 95)),
                                     "max": float(np.nanmax(lmo))},
                   "still_driving_at_J0": {"n": int(still.sum()), "of": int(N), "nominal": int(still[nom].sum())},
                   "reading": "a 'max' equal to the last step-N sample is CENSORED: report '>= x s, n still driving'"}
    fj = np.asarray(r["first_jump_counts"])
    for j, name in enumerate(JOINTS):
        per_env[f"first_jump_{name}_counts"] = fj[:, j]

    bands = {k: summary(v, nom) for k, v in per_env.items()}
    for k, b_ in bands.items():
        chk = tlc.get(k)
        if b_ is None or chk is None and not k.startswith(("c_jump_", "E_jump_")):
            continue
        why = None
        jn = k.split("_", 2)[-1]
        if (k.startswith("c_jump_") and jn in FRONT_J) or k in ("E_jump_FL", "E_jump_FR"):
            why = "no data: FRONT first-jump c / E (row 20's FRONT group drop puts c near 0 when all twelve drive)"
        elif chk is not None and k.startswith(("c_jump_", "E_jump_")) and (chk["air_share"] or 0.0) < 0.5:
            why = (f"no data (air): touchdown_dominated, only {100 * (chk['air_share'] or 0):.0f} % of the selected "
                   "samples are in the air; tests touchdown time, not the air law")
        elif chk is not None and (chk["nominal_envs"] == 0 or chk["spread_envs"] < MIN_SPREAD_ENVS):
            why = f"no data: {chk['nominal_envs']} nominal / {chk['spread_envs']} spread envs"
        b_["status"] = why or "reference"
        if chk is not None:
            b_["toe_load_check"] = chk
    hip_p = st["pauses"][:, :6]
    far = st["pauses_far_hip"][:, :6]
    pooled = {
        "far_hip_share_of_hip_pauses": {
            "nominal": float(far[nom].sum() / max(hip_p[nom].sum(), 1)),
            "spread": float(far[~nom].sum() / max(hip_p[~nom].sum(), 1)),
            "hip_pauses": {"nominal": int(hip_p[nom].sum()), "spread": int(hip_p[~nom].sum())}},
        "plant_stop_share": {"nominal": float(np.mean(np.asarray(r["plant_stop_N"])[nom])),
                             "spread": float(np.mean(np.asarray(r["plant_stop_N"])[~nom]))},
        "pause_rate_per_start": {"nominal": float(st["pauses"][nom].sum() / max(st["starts"][nom].sum(), 1)),
                                 "spread": float(st["pauses"][~nom].sum() / max(st["starts"][~nom].sum(), 1))},
    }
    doc = {"schema": "sn3-res0-bands-v0", "source": str(d), "N": N, "n_nominal": int(nom.sum()),
           "h_start_m": r["h_start"], "h_cmd_m": r["h_cmd"], "t_reach_s": r["t_reach_s"], "t_N_s": r["t_N_s"],
           "goal_hz": r["goal_hz"], "limiter_step_first": r["limiter_step_first"], "l1_cell": r["l1_cell"],
           "band_rule": "reference = [min(spread p5, nominal min), max(spread p95, nominal max)] (Nick 2026-12-10 round 1); 8b scores only sn3_bands8b.py's triggers",
           "definitions": __doc__, "pooled": pooled, "last_motion": last_motion, "bands": bands}
    if o.out:
        Path(o.out).write_text(json.dumps(doc, indent=1) + "\n")
    show = ["rise_root_in", "gap_mean_in"] + [f"gap_{lab}_in" for lab in ("FL", "FR", "RL", "RR")] + [
        "d_roll_fw_deg", "d_pitch_fw_deg", "hold_imu_change_deg", "pauses_total", "redrives_total", "clamps_total",
        "starts_total"] + [f"gate_share_{l}" for l in LEGS] + [f"E_jump_{l}" for l in LEGS] + [
        f"E_lift_{l}" for l in LEGS] + ["c_jump_RRHL", "c_lift_RRHL", "c_lift_RLHL", "pwm150_RRHL_lift_c",
                                        "c_jump_all_pooled", "c_jump_leftright_pooled"]
    for k in show:
        b = bands.get(k)
        if b is None:
            print(f"{k:24s} none")
            continue
        print(f"{k:24s} nom {b.get('nominal_median', float('nan')):+7.3f} spread p5/50/95 "
              f"{b.get('spread_p5', float('nan')):+7.3f} {b.get('spread_p50', float('nan')):+7.3f} "
              f"{b.get('spread_p95', float('nan')):+7.3f}  band {b['band_reference']} {b.get('status', '')}")
    print("pooled", json.dumps(pooled))
    print("last motion", json.dumps(last_motion))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
