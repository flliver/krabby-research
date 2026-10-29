"""PROBE K (re-plan, review rec 8): static per-second payoff of QUIET STAND vs MARCH IN PLACE vs PUSH at the steps
where the redesigned blocked-path slack (geometry GB, probe S) is TRUE, with every nonzero-weight reward term of the
pilot's ``params/env.yaml`` that can be computed from the eval recorder's raw arrays.

CPU only, read-only on the eval rows; reuses ``probe_slack.py`` (imported, not modified) for the GB predicate.

Behaviours, evaluated per step and averaged (a term's per-second value = weight x mean per-step value):
  push   the obedient policy's own steps (T* / pilot) at GB-blocked steps, with the slack's effective target;
  march  the same policy's own steps in its eval STAND hold (seg 0, zero command, steady mask): the behaviour it
         produces at zero command, i.e. stepping at ~zero net velocity; evaluated with the effective target 0;
  stand  a synthetic quiet stand: v = 0, wz = 0, vz = 0, six feet loaded, constant action and torque (rate 0), no
         link contact; tibia deviation taken from the march's loaded-foot mean (x 6 feet) as an upper estimate, and
         0 (default pose) as the lower.
Contexts: moving holds (fwd / lat_l / diag / back) planar-latched; move_turn planar-latched (yaw twin on / off);
turn holds yaw-blocked.

Two readings of the gate that the ``*_when_forward`` twins use (``_cmd_gate`` = max(|c_xy|, 1.2 |c_wz|) > 0.12):
  'one'   one c_eff tensor: planar cols zeroed when planar-blocked, col 2 zeroed when yaw-blocked (every twin sees it);
  'today' today's c_eff: col 2 always the RAW wz (``site_rewards.py:265-274``), the yaw twin only in the yaw terms.
Also a RAW-keyed counterfactual (no swap at all) for the gait terms, to show what the swap set removes.

Writes ../probe_stand.json. Run:
  CUDA_VISIBLE_DEVICES= PYTHONPATH=<wt>/parkour/parkour_tasks:<wt>/parkour <venv>/python probe_stand.py

PRODUCT MODE (PLAN_rev1 C3; ``--product [--out PATH] [LABEL ...]``): GB through probe S's PRODUCT MODE
(``PS.use_product``), and the 'one' reading's effective command is the product's ONE tensor,
``site_task_math.effective_command_corridor(cmd, latched, yaw)`` (cols 0-1 zeroed when planar-blocked, col 2 when
yaw-blocked), not this probe's np.where; 'today' keeps the raw wz in col 2 as before. Writes
``../probe_stand_product.json`` (C3: quiet stand - march >= +0.15 per s on the moving, move_turn and turn holds under
'one'), with each context's stand - march / stand - push beside ``probe_stand.json``'s. The default run is unchanged.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPLAN = HERE.parent
sys.path.insert(0, str(HERE))
import probe_slack as PS  # noqa: E402  (module import only; its main() is not run)

AT = PS.AT
PS.KNEE.update(json.loads((REPLAN / "probe_slack.json").read_text())["knee"])
GB = dict(w=("fixed", 1.4), lead=0.5, yaw_margin=0.15)

ROWS = PS.ROWS
STAMPS = dict(PS.BLOCKER_STAMPS)

# weights: pilot params/env.yaml (line of the term key) -- stand_terms.py prints them
W = {
    "track_lin_vel_xy_exp": 1.25,          # :1548 std 0.2 (slack twin)
    "penalty_tracking_error_l1": -2.0,     # :2578 (slack twin)
    "penalty_lin_vel_y": -3.0,             # :1560 cross-command, gate |c_xy| > 0.12 (slack twin)
    "reward_forward_progress": 0.6,        # :1588 gate 0.12, clip 1.05 (slack twin)
    "reward_feet_air_time_positive": 0.8,  # :1894 threshold 0.38 s, gate |c_xy| > 0.1 (slack twin)
    "penalty_foot_idle_when_forward": -0.12,   # :2046 max_idle 90, _cmd_gate (slack twin)
    "penalty_excess_feet_contact_forward": -0.2,  # :2083 max 4 feet, _cmd_gate (slack twin)
    "penalty_tibia_deviation_in_stance": -0.28,   # :1983 command-free
    "reward_action_rate": -0.05,           # :2389 command-free
    "reward_delta_torques": -1e-6,         # :2416 command-free
    "reward_lin_vel_z": -0.15,             # :1810 command-free (x0.5 off parkour_flat)
    "reward_collision": -2.0,              # :2195 body / Hip / Femur |F| > 0.1, command-free
    "track_ang_vel_z_exp": 1.0,            # :1554 std 0.5, KEEP (raw) today
    "reward_yaw_progress": 1.0,            # :2775 clip 0.3, KEEP (raw) today
    "reward_tracking_yaw": 0.2,            # :2254 exp(-|facing err|), KEEP (raw) today
    "penalty_site_blocker_contact": -0.5,  # :2897
}
CLOCK_BOUND = 0.002   # reward_clock_schedule + reward_clock_swing_apex: 0.001 each x income in [0, 1] (:1675, :1736)
STD2, STD_ANG2 = 0.2 ** 2, 0.5 ** 2
R_TURN, GATE = 1.2, 0.12
TIB0 = np.array([0.31020612922871676, -0.31020612922871676] * 3)  # FL FR ML MR RL RR default (env.yaml:168-173)
FORCE_CONTACT = 0.1   # contact_force_threshold of the twins / tibia / collision terms
FORCE_AIR = 1.0       # contact sensor force_threshold (env.yaml:1143): air time / first contact
MOVING_SEGS, TURN_SEGS, MT_SEG, STAND_SEG = (1, 2, 3, 4), (5, 6), 7, 0


def gate(cxy, cwz):
    return np.maximum(np.linalg.norm(cxy, axis=-1), R_TURN * np.abs(cwz)) > GATE


def air_time_income(contact, dt):
    """(n,) sum over feet of relu(last_air - 0.38) at first contact (contact = force > 1 N)."""
    n, F = contact.shape
    out = np.zeros(n)
    air = np.zeros(F)
    for t in range(n):
        c = contact[t]
        first = c & (air > 0)
        out[t] = np.sum(np.maximum(air - 0.38, 0.0) * first)
        air = np.where(c, 0.0, air + dt)
    return out


def idle_excess(contact):
    n, F = contact.shape
    out = np.zeros(n)
    idle = np.zeros(F)
    for t in range(n):
        idle = np.where(contact[t], 0.0, idle + 1.0)
        out[t] = np.sum(np.maximum(idle - 90.0, 0.0))
    return out


def per_step_terms(X, cxy, cwz_gate, cwz_yaw, he_eff, nb):
    """Per-step weighted terms (per-second units) for an actual trajectory X under the given effective target."""
    v = X["vb"][:, :2]
    e = np.linalg.norm(cxy - v, axis=1)
    sp = np.linalg.norm(cxy, axis=1)
    dirb = np.where(sp[:, None] > 1e-9, cxy / np.maximum(sp, 1e-9)[:, None], 0.0)
    cross = v[:, 0] * (-dirb[:, 1]) + v[:, 1] * dirb[:, 0]
    prog = np.clip(np.sum(v * dirb, axis=1), 0.0, 1.05)
    g = gate(cxy, cwz_gate)
    out = {
        "track_lin_vel_xy_exp": W["track_lin_vel_xy_exp"] * np.exp(-(e * e) / STD2),
        "penalty_tracking_error_l1": W["penalty_tracking_error_l1"] * e,
        "penalty_lin_vel_y": W["penalty_lin_vel_y"] * cross ** 2 * (sp > GATE),
        "reward_forward_progress": W["reward_forward_progress"] * prog * (sp > GATE),
        "reward_feet_air_time_positive": W["reward_feet_air_time_positive"] * X["air"] * (sp > 0.1),
        "penalty_foot_idle_when_forward": W["penalty_foot_idle_when_forward"] * X["idle"] * g,
        "penalty_excess_feet_contact_forward": W["penalty_excess_feet_contact_forward"]
        * np.maximum(X["nc"] - 4.0, 0.0) * g,
        "penalty_tibia_deviation_in_stance": W["penalty_tibia_deviation_in_stance"] * X["tib"],
        "reward_action_rate": W["reward_action_rate"] * X["arate"],
        "reward_delta_torques": W["reward_delta_torques"] * X["dtq"],
        "reward_lin_vel_z": W["reward_lin_vel_z"] * 0.5 * X["vz"] ** 2,
        "reward_collision": W["reward_collision"] * X["coll"],
        "track_ang_vel_z_exp": W["track_ang_vel_z_exp"] * np.exp(-((cwz_yaw - X["wz"]) ** 2) / STD_ANG2),
        "reward_yaw_progress": W["reward_yaw_progress"] * np.clip(X["wz"] * np.sign(cwz_yaw), -0.3, 0.3)
        * (cwz_yaw != 0),
        "reward_tracking_yaw": W["reward_tracking_yaw"] * np.exp(-np.abs(he_eff)),
        "penalty_site_blocker_contact": W["penalty_site_blocker_contact"] * nb,
    }
    return out


def traj_arrays(stamp, ep, A, leg_names):
    ei, n = A["ei"], A["n"]
    with np.load(stamp / "raw" / f"episode_{ei:02d}.npz") as z:
        act = z["actions"][:n].astype(np.float64)
        tq = z["applied_torque"][:n].astype(np.float64)
        jp = z["joint_pos"][:n].astype(np.float64)
        ff = z["foot_force_norm"][:n].astype(np.float64)
        vz = z["root_lin_vel_b"][:n, 2].astype(np.float64)
        lcf = z["leg_contact_force"][:n].astype(np.float64)
        steady = z["steady_mask"][:n].astype(bool)
        jn = None
    return act, tq, jp, ff, vz, lcf, steady


def build_X(act, tq, jp, ff, vz, lcf, crash_body_f, A, tib_idx, hipfem_idx, dt):
    n = A["n"]
    arate = np.zeros(n)
    arate[1:] = np.linalg.norm(np.diff(act, axis=0), axis=1)
    dtq = np.zeros(n)
    dtq[1:] = np.sum(np.diff(tq, axis=0) ** 2, axis=1)
    c01 = ff > FORCE_CONTACT
    tib = np.sum((jp[:, tib_idx] - TIB0[None]) ** 2 * c01, axis=1)
    coll = np.sum(lcf[:, hipfem_idx] > FORCE_CONTACT, axis=1) + (crash_body_f > FORCE_CONTACT)
    return {"vb": A["vb"], "wz": A["wb"], "vz": vz, "nc": c01.sum(1).astype(float), "arate": arate, "dtq": dtq,
            "tib": tib, "coll": coll.astype(float), "air": air_time_income(ff > FORCE_AIR, dt),
            "idle": idle_excess(c01), "c01": c01, "tib_per_loaded": np.sum((jp[:, tib_idx] - TIB0[None]) ** 2 * c01,
                                                                          axis=1) / np.maximum(c01.sum(1), 1)}


def mean_terms(dlist):
    keys = dlist[0].keys()
    out = {k: float(np.concatenate([d[k] for d in dlist]).mean()) for k in keys}
    out["TOTAL"] = float(sum(out.values()))
    return out


def stand_terms(n_ctx, cxy_zero, cwz_gate, cwz_yaw, he_eff, tib_stand):
    """Quiet stand: synthetic per-step values (vectors so the raw-wz context terms average correctly)."""
    z = np.zeros(n_ctx)
    X = {"vb": np.zeros((n_ctx, 3)), "wz": z, "vz": z, "nc": np.full(n_ctx, 6.0), "arate": z, "dtq": z,
         "tib": np.full(n_ctx, tib_stand), "coll": z, "air": z, "idle": z}
    return per_step_terms(X, cxy_zero, cwz_gate, cwz_yaw, he_eff, z)


def row(label, stamp):
    rm = json.loads((stamp / "run_meta.json").read_text())
    jn = rm["joint_names"]
    leg = rm["leg_link_names"]
    tib_idx = [jn.index(f"{f}_Femur_Tibia_RevoluteJoint") for f in ("FL", "FR", "ML", "MR", "RL", "RR")]
    hipfem_idx = [i for i, nm in enumerate(leg) if nm.endswith(("_Hip", "_Femur"))]
    eps = AT.load_episodes(stamp)
    R = PS.Ras(stamp / "site_rec" / "layers.npz")
    crash = AT.load_crash(stamp / "site_rec")
    AT.attach_crash(eps, crash)
    cbody = [str(s) for s in crash["body_names"]].index("body")
    tnames = sorted(set(str(s) for s in np.asarray(R.d.get("terrain_names", np.array([]))).ravel())) \
        if "terrain_names" in R.d else None
    acc = {k: [] for k in ("march", "push_mov", "push_mt", "push_turn")}
    ctx = {k: {"cxy": [], "wz_raw": [], "he": [], "yaw": []} for k in ("mov", "mt", "turn")}
    gait = {"steps": 0, "touchdowns": 0, "six_down": 0, "speed": [], "lift_max": [], "tib_loaded": [], "eps": 0,
            "steps_zero_feet_moving": 0}
    pay_raw_march = []   # raw-keyed counterfactual: march under the RAW moving command of the blocked steps
    n_live = 0
    for ep in eps:
        n = ep["n_steps"]
        if n <= 1:
            continue
        n_live += 1
        dt = ep["dt"]
        A = PS.episode_arrays(stamp, ep, crash)
        act, tq, jp, ff, vz, lcf, steady = traj_arrays(stamp, ep, A, leg)
        bf = crash["f_xy"][:n, A["ei"], cbody].astype(np.float64)
        X = build_X(act, tq, jp, ff, vz, lcf, bf, A, tib_idx, hipfem_idx, dt)
        hit = PS.crash_bodysteps(ep, R, crash, n)
        nb = hit.sum(1).astype(float)
        pr = PS.predicate(R, A, GB)
        valid = np.ones(n, bool)
        valid[0] = False
        if AT.is_fall(ep):
            valid[AT.fall_window(ep)[0]:] = False
        seg = A["seg"]
        cmd = A["cmd"]
        lat, yaw = pr["lat"], pr["yaw"]
        if PRODUCT:                                         # the product's one effective-command tensor
            ce = PS.stm.effective_command_corridor(PS.torch.as_tensor(cmd), PS.torch.as_tensor(lat),
                                                   PS.torch.as_tensor(yaw)).numpy()
            cxy_eff, cwz_eff = ce[:, :2], ce[:, 2]
        else:
            cxy_eff = np.where(lat[:, None], 0.0, cmd[:, :2])
            cwz_eff = np.where(yaw, 0.0, cmd[:, 2])
        he_eff = np.where(yaw, 0.0, A["he"])
        # ---- march: the stand hold (zero command), steady steps
        ms = (seg == STAND_SEG) & steady & valid
        if ms.any():
            idx = np.where(ms)[0]
            Xm = {k: (v[idx] if isinstance(v, np.ndarray) and v.shape[:1] == (n,) else v) for k, v in X.items()}
            zero2 = np.zeros((idx.size, 2))
            zero1 = np.zeros(idx.size)
            acc["march"].append(per_step_terms(Xm, zero2, zero1, zero1, A["he"][idx], zero1))
            gait["eps"] += 1
            gait["steps"] += idx.size
            c = X["c01"][idx]
            gait["touchdowns"] += int(np.sum(c[1:] & ~c[:-1]))
            gait["six_down"] += int(np.sum(c.all(1)))
            gait["speed"].append(np.linalg.norm(A["vb"][idx, :2], axis=1))
            gait["tib_loaded"].append(X["tib_per_loaded"][idx])
            # raw-keyed counterfactual: the march under a moving 0.25 m/s fwd command, no swap
            raw_c = np.tile(np.array([[0.25, 0.0]]), (idx.size, 1))
            pay_raw_march.append(per_step_terms(Xm, raw_c, zero1, zero1, A["he"][idx], zero1))
        # ---- push contexts
        mov = np.isin(seg, MOVING_SEGS) & lat & valid
        mt = (seg == MT_SEG) & lat & valid
        tn = np.isin(seg, TURN_SEGS) & yaw & valid
        for key, m, ck in (("push_mov", mov, "mov"), ("push_mt", mt, "mt"), ("push_turn", tn, "turn")):
            if not m.any():
                continue
            idx = np.where(m)[0]
            Xc = {k: (v[idx] if isinstance(v, np.ndarray) and v.shape[:1] == (n,) else v) for k, v in X.items()}
            acc[key].append({"one": per_step_terms(Xc, cxy_eff[idx], cwz_eff[idx], cwz_eff[idx], he_eff[idx], nb[idx]),
                             "today": per_step_terms(Xc, cxy_eff[idx], cmd[idx, 2], cwz_eff[idx], he_eff[idx],
                                                     nb[idx])})
            ctx[ck]["cxy"].append(cxy_eff[idx])
            ctx[ck]["wz_raw"].append(cmd[idx, 2])
            ctx[ck]["he"].append(he_eff[idx])
            ctx[ck]["yaw"].append(yaw[idx])
    # ---- assemble
    res = {"n_live": n_live, "terrain_names": tnames}
    sp = np.concatenate(gait["speed"]) if gait["speed"] else np.zeros(0)
    tl = np.concatenate(gait["tib_loaded"]) if gait["tib_loaded"] else np.zeros(0)
    res["march_gait"] = {
        "episodes": gait["eps"], "steps": gait["steps"], "seconds": gait["steps"] * 0.02,
        "touchdowns_per_s_all_feet": gait["touchdowns"] / max(1e-9, gait["steps"] * 0.02),
        "six_down_share": gait["six_down"] / max(1, gait["steps"]),
        "planar_speed_mean": float(sp.mean()) if sp.size else None,
        "planar_speed_p90": float(np.quantile(sp, 0.9)) if sp.size else None,
        "tibia_dev_sq_per_loaded_foot_mean": float(tl.mean()) if tl.size else None,
    }
    tib_up = 6.0 * (float(tl.mean()) if tl.size else 0.0)
    res["march_terms_per_s"] = mean_terms(acc["march"]) if acc["march"] else None
    res["march_raw_keyed_counterfactual_per_s"] = mean_terms(pay_raw_march) if pay_raw_march else None
    # stand under the raw moving command, no swap (counterfactual)
    if pay_raw_march:
        nn = sum(len(d["track_lin_vel_xy_exp"]) for d in pay_raw_march)
        raw_c = np.tile(np.array([[0.25, 0.0]]), (nn, 1))
        z = np.zeros(nn)
        Xs = {"vb": np.zeros((nn, 3)), "wz": z, "vz": z, "nc": np.full(nn, 6.0), "arate": z, "dtq": z,
              "tib": np.full(nn, tib_up), "coll": z, "air": z, "idle": z}
        res["stand_raw_keyed_counterfactual_per_s"] = mean_terms([per_step_terms(Xs, raw_c, z, z, z, z)])
    for ck, pk in (("mov", "push_mov"), ("mt", "push_mt"), ("turn", "push_turn")):
        if not acc[pk]:
            res[ck] = None
            continue
        cxy = np.concatenate(ctx[ck]["cxy"])
        wzr = np.concatenate(ctx[ck]["wz_raw"])
        he = np.concatenate(ctx[ck]["he"])
        yw = np.concatenate(ctx[ck]["yaw"])
        cwz_eff = np.where(yw, 0.0, wzr)
        out = {"n_steps": int(cxy.shape[0]), "seconds": cxy.shape[0] * 0.02,
               "share_yaw_blocked": float(yw.mean()),
               "share_raw_wz_gate_on": float((R_TURN * np.abs(wzr) > GATE).mean()),
               "share_eff_wz_gate_on_one": float((R_TURN * np.abs(cwz_eff) > GATE).mean())}
        zero2 = np.zeros_like(cxy)
        for g in ("one", "today"):
            cg = cwz_eff if g == "one" else wzr
            push = mean_terms([d[g] for d in acc[pk]])
            stand_hi = mean_terms([stand_terms(len(cxy), zero2, cg, cwz_eff, he, tib_up)])
            stand_lo = mean_terms([stand_terms(len(cxy), zero2, cg, cwz_eff, he, 0.0)])
            # march in this context: the march's per-step gait values, paired by resampling to the context's length
            if acc["march"]:
                mvals = {k: np.concatenate([d[k] for d in acc["march"]]) for k in acc["march"][0]}
                # re-evaluate the context-dependent terms with the context's gate / yaw targets: excess feet, idle,
                # track_ang (march wz vs the context's effective wz), yaw_progress, facing (context he)
                rng = np.random.default_rng(0)
                pick = rng.integers(0, len(mvals["track_lin_vel_xy_exp"]), len(cxy))
                m = {k: v[pick] for k, v in mvals.items()}
                gk = gate(zero2, cg)
                m["penalty_excess_feet_contact_forward"] = W["penalty_excess_feet_contact_forward"] * \
                    MARCH_EXCESS[label][pick] * gk
                m["penalty_foot_idle_when_forward"] = W["penalty_foot_idle_when_forward"] * MARCH_IDLE[label][pick] * gk
                m["track_ang_vel_z_exp"] = W["track_ang_vel_z_exp"] * np.exp(-((cwz_eff - MARCH_WZ[label][pick]) ** 2)
                                                                             / STD_ANG2)
                m["reward_yaw_progress"] = W["reward_yaw_progress"] * np.clip(
                    MARCH_WZ[label][pick] * np.sign(cwz_eff), -0.3, 0.3) * (cwz_eff != 0)
                m["reward_tracking_yaw"] = W["reward_tracking_yaw"] * np.exp(-np.abs(he))
                march = {k: float(v.mean()) for k, v in m.items()}
                march["TOTAL"] = float(sum(march.values()))
            else:
                march = None
            out[g] = {"push": push, "stand_tib_upper": stand_hi, "stand_tib_default": stand_lo, "march": march,
                      "stand_minus_march": (stand_hi["TOTAL"] - march["TOTAL"]) if march else None,
                      "stand_minus_push": stand_hi["TOTAL"] - push["TOTAL"],
                      "clock_pair_bound": CLOCK_BOUND}
        res[ck] = out
    return res


MARCH_EXCESS, MARCH_IDLE, MARCH_WZ = {}, {}, {}
#: PRODUCT MODE (module docstring): set by :func:`product_main`
PRODUCT = False


def collect_march_raw(label, stamp):
    """Per-step raw counts of the march (stand hold) for re-gating in other contexts."""
    rm = json.loads((stamp / "run_meta.json").read_text())
    leg = rm["leg_link_names"]
    eps = AT.load_episodes(stamp)
    crash = AT.load_crash(stamp / "site_rec")
    ex, idl, wz = [], [], []
    for ep in eps:
        n = ep["n_steps"]
        if n <= 1:
            continue
        A = PS.episode_arrays(stamp, ep, crash)
        _act, _tq, _jp, ff, _vz, _lcf, steady = traj_arrays(stamp, ep, A, leg)
        valid = np.ones(n, bool)
        valid[0] = False
        if AT.is_fall(ep):
            valid[AT.fall_window(ep)[0]:] = False
        c01 = ff > FORCE_CONTACT
        idle = idle_excess(c01)
        ms = (A["seg"] == STAND_SEG) & steady & valid
        ex.append(np.maximum(c01.sum(1) - 4.0, 0.0)[ms])
        idl.append(idle[ms])
        wz.append(A["wb"][ms])
    MARCH_EXCESS[label] = np.concatenate(ex)
    MARCH_IDLE[label] = np.concatenate(idl)
    MARCH_WZ[label] = np.concatenate(wz)


def main():
    t0 = time.time()
    out = {"weights": W, "clock_pair_bound_per_s": CLOCK_BOUND, "variant": "GB_w1.4_lead0.5", "rows": {}}
    for label, stamp in STAMPS.items():
        collect_march_raw(label, stamp)
        out["rows"][label] = row(label, stamp)
        print(label, f"{time.time() - t0:.0f}s", flush=True)
        (REPLAN / "probe_stand.json").write_text(json.dumps(out, indent=1, default=float))
    print("done", f"{time.time() - t0:.0f}s")


def product_main(labels=None, out_path=None) -> dict:
    """PRODUCT MODE (module docstring): the stand / march / push payoffs with GB and the effective command through
    the product functions."""
    global PRODUCT
    t0 = time.time()
    PS.use_product()
    PRODUCT = True
    ref = json.loads((REPLAN / "probe_stand.json").read_text())
    out = {"mode": "product", "weights": W, "clock_pair_bound_per_s": CLOCK_BOUND, "variant": "GB_w1.4_lead0.5",
           "rows": {}, "c3": {}}
    for label, stamp in STAMPS.items():
        if labels and label not in labels:
            continue
        collect_march_raw(label, stamp)
        out["rows"][label] = r = row(label, stamp)
        rr = ref["rows"].get(label) or {}
        out["c3"][label] = {ck: {g: {"stand_minus_march": (r[ck] or {}).get(g, {}).get("stand_minus_march"),
                                     "stand_minus_push": (r[ck] or {}).get(g, {}).get("stand_minus_push"),
                                     "reference_stand_minus_march": ((rr.get(ck) or {}).get(g) or {}).get(
                                         "stand_minus_march")} for g in ("one", "today")}
                            for ck in ("mov", "mt", "turn")}
        out["c3"][label]["compare_one_today"] = PS.leaf_compare({ck: r[ck] for ck in ("mov", "mt", "turn")},
                                                                {ck: rr.get(ck) for ck in ("mov", "mt", "turn")})
        print(label, f"{time.time() - t0:.0f}s", json.dumps({ck: v["one"]["stand_minus_march"] for ck, v in
                                                            out["c3"][label].items() if ck != "compare_one_today"}),
              flush=True)
    (out_path or REPLAN / "probe_stand_product.json").write_text(json.dumps(out, indent=1, default=float))
    print("PROBE_STAND_PRODUCT", f"{time.time() - t0:.0f}s", flush=True)
    return out


if __name__ == "__main__":
    if "--product" in sys.argv[1:]:
        product_main(*PS.product_args(sys.argv[1:]))
    else:
        main()
