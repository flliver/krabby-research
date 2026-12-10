#!/usr/bin/env python3
"""sn3 step 4: bands of the residual-0 stream (SIM-MATCH section 2) from sn3_res0.py's res0.json + res0_series.npz.

Per env, then per quantity: the nominal envs' median and range, the spread envs' 5 / 50 / 95 %, and the PROPOSED band
= [min(spread p5, nominal min), max(spread p95, nominal max)] (ASSUMED rule; Nick OKs the bands, PLAN section 1).

Quantities (PLAN step 8b's trigger list; robot layout FL FR ML MR RL RR, firmware tilt frame):
* rise_root_in: root rise over step N (start -> T_end after h_lim reaches h_cmd); gap_mean_in: the mean of the four
  belly-corner gaps above the table at that time, and each corner's gap;
* d_roll_fw_deg / d_pitch_fw_deg: the body tilt change over step N (firmware frame = -sim); hold_imu_change_deg: the
  largest of |roll|, |pitch| change over the 60-s hold (PLAN section 3's pass: under 0.5 deg);
* pauses per joint (first trips per env), with the far-hip share (hip pauses whose start was past 558); re-drives;
  clamps per joint (goal ticks clamped by the envelope); plant-driven stops (a joint not cleared in 10 s);
* E 83-88 per leg (the shared function's leg value, max(hip, knee) - 0.5) and per joint c: first-jump AIR c (step N's
  first 3 s, the joint's gate = 1 frames with its leg's toe load < 0.15 of body weight / 6; ungated frames read c ~ 0
  from the IS lag and the filter fill; most toes touch down before the 0.4-s gate opens, so few envs have them: n is
  reported) and first-jump air E (gate > 0); LIFT c and E (step N, gate = 1, toe load >= 0.7); the share of step-N time
  with gate = 1 per leg; the FRONT joints' air c sits near 0 when all twelve drive (row 20's FRONT group drop);
* PWM-150 point (SIM-MATCH section 2): RRHL's loaded c at L 150 (gate = 1, RR load >= 0.15) and the air c of every
  joint at L 150 (gate-1 air frames as above; should sit about 0.1).

    python -I sn3_res0_read.py RUN_DIR [--out bands.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

LEGS = ("FL", "FR", "ML", "MR", "RL", "RR")
JOINTS = tuple(f"{l}HL" for l in LEGS) + tuple(f"{l}KL" for l in LEGS)
AIR_LF, LIFT_LF, FIRST_JUMP_S = 0.15, 0.7, 3.0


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
    out["band_proposed"] = [round(lo, 4), round(hi, 4)]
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
    first = (inN & (tn <= FIRST_JUMP_S))[:, None, None]
    air = on & first & (lf12 < AIR_LF)
    lift = on & inN[:, None, None] & (lf12 >= LIFT_LF)
    c_air = masked_median(c, air)                  # (N, 12)
    c_lift = masked_median(c, lift)
    leg_on = (gate[..., :6] >= 1.0) | (gate[..., 6:] >= 1.0)
    leg_gate_pos = (gate[..., :6] > 0.0) | (gate[..., 6:] > 0.0)
    E_air = masked_median(E, leg_gate_pos & first[..., :6] & (lf < AIR_LF))
    E_lift = masked_median(E, leg_on & inN[:, None, None] & (lf >= LIFT_LF))
    for j, name in enumerate(JOINTS):
        per_env[f"c_air_{name}"] = c_air[:, j]
        per_env[f"c_lift_{name}"] = c_lift[:, j]
    for i, leg in enumerate(LEGS):
        per_env[f"E_air_{leg}"] = E_air[:, i]
        per_env[f"E_lift_{leg}"] = E_lift[:, i]
    rr = JOINTS.index("RRHL")
    loaded_rr = on[..., rr] & inN[:, None] & (lf[..., 5] >= AIR_LF)
    per_env["pwm150_RRHL_loaded_c"] = masked_median(c[..., rr], loaded_rr)
    lr = np.array([0, 0, 1, 1, 1, 1] * 2, dtype=bool)            # LEFT/RIGHT boards (ML MR RL RR), hips and knees
    air_lr = air[..., lr]
    per_env["pwm150_air_c_leftright"] = masked_median(c[..., lr].transpose(0, 2, 1).reshape(-1, N),
                                                      air_lr.transpose(0, 2, 1).reshape(-1, N))
    per_env["pwm150_air_c_all"] = masked_median(c.reshape(c.shape[0], N, 12).transpose(0, 2, 1).reshape(-1, N),
                                                air.transpose(0, 2, 1).reshape(-1, N))
    fj = np.asarray(r["first_jump_counts"])
    for j, name in enumerate(JOINTS):
        per_env[f"first_jump_{name}_counts"] = fj[:, j]

    bands = {k: summary(v, nom) for k, v in per_env.items()}
    n_air = air.sum(0)                                             # (N, 12) gate-1 air frames per env x joint
    pooled_air = {name: {"frames": int(n_air[:, j].sum()), "envs": int((n_air[:, j] > 0).sum()),
                         "median_c": (float(np.median(c[..., j][air[..., j]])) if air[..., j].any() else None)}
                  for j, name in enumerate(JOINTS)}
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
           "band_rule": "PROPOSED = [min(spread p5, nominal min), max(spread p95, nominal max)] (ASSUMED)",
           "definitions": __doc__, "pooled": pooled, "first_jump_air_c_pooled": pooled_air, "bands": bands}
    if o.out:
        Path(o.out).write_text(json.dumps(doc, indent=1) + "\n")
    show = ["rise_root_in", "gap_mean_in"] + [f"gap_{lab}_in" for lab in ("FL", "FR", "RL", "RR")] + [
        "d_roll_fw_deg", "d_pitch_fw_deg", "hold_imu_change_deg", "pauses_total", "redrives_total", "clamps_total",
        "starts_total"] + [f"gate_share_{l}" for l in LEGS] + [f"E_air_{l}" for l in LEGS] + [
        f"E_lift_{l}" for l in LEGS] + ["c_air_RRHL", "c_lift_RRHL", "c_lift_RLHL", "pwm150_RRHL_loaded_c",
                                        "pwm150_air_c_all", "pwm150_air_c_leftright"]
    for k in show:
        b = bands.get(k)
        if b is None:
            print(f"{k:24s} none")
            continue
        print(f"{k:24s} nom {b.get('nominal_median', float('nan')):+7.3f} spread p5/50/95 "
              f"{b.get('spread_p5', float('nan')):+7.3f} {b.get('spread_p50', float('nan')):+7.3f} "
              f"{b.get('spread_p95', float('nan')):+7.3f}  band {b['band_proposed']}")
    print("pooled", json.dumps(pooled))
    print("first-jump air c pooled", json.dumps(pooled_air))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
