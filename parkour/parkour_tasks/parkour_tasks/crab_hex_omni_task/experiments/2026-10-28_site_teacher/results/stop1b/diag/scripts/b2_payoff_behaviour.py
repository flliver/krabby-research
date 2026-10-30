"""Q2 + Q3 (STOP 1b diag, angle "blockers"): the incentive pilot-2 actually experienced on its own eval blocker row,
and its behaviour before / at contact, vs T* (SITE9, same code_sha) and pilot-1 (SITE7). CPU only, read-only.

Q2: probe S's blocker_row in PRODUCT MODE (``probe_slack.use_product``: GB through ``site_task_math.corridor_flags``,
    ``latch_sequence``, ``blocker_distance_field``) on the three es1 blocker rows -- GB share of crash body-steps,
    first crash, the static push / stop payoff at crash steps and before contact (planar terms + blocker term at
    W -0.5 / -1.0). Probe K (``probe_stand.row``, PRODUCT, 'one' tensor) for the stand / march / push payoff with
    every computable term.
Q3: per-episode along-command speed v_par = v_b . c_hat (body frame) in the 2 s before the first crash, on GB-latched
    moving steps (pre-contact, no crash step), by time since the latch onset and by root distance to the nearest
    blocker cell; unlatched moving steps as the gait baseline. Paired by env index (same terrain, env seed 1).

argv: out.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CAMP = HERE.parents[3]
sys.path.insert(0, str(CAMP / "results" / "replan" / "scripts"))
import probe_slack as PS  # noqa: E402
import probe_stand as PK  # noqa: E402

AT = PS.AT
ROWS = Path("/home/nickmagus/krabby/krabby-research/parkour/outputs/site_teacher/rows/lr")
STAMPS = {
    "pilot2_es1": ROWS / "SITE7b_pilot2/site_blockers__omni/seed001/2026-10-30_02-34-47",
    "tstar9_es1": ROWS / "SITE9_tstar/site_blockers__omni/seed001/2026-10-30_00-43-01",
    "pilot1_es1": ROWS / "SITE7_pilot/site_blockers__omni/seed001/2026-10-29_08-46-29",
}
OUT = Path(sys.argv[1])
ONLY = sys.argv[2:] or None
MOVING_SEGS = (1, 2, 3, 4, 7)   # fwd lat_l diag back move_turn (run_meta hold_labels)
TURN_SEGS = (5, 6)


def q(v, qs=(0.1, 0.5, 0.9)):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return {f"p{int(x * 100)}": float(np.quantile(v, x)) for x in qs} | {"mean": float(v.mean()), "n": int(v.size)} \
        if v.size else {"n": 0}


def behaviour(label, stamp):
    PS.use_product()
    GB = {k: v for k, v in PS.variants().items() if k == "GB_w1.4_lead0.5"}["GB_w1.4_lead0.5"]
    eps = AT.load_episodes(stamp)
    R = PS.Ras(stamp / "site_rec" / "layers.npz")
    crash = AT.load_crash(stamp / "site_rec")
    AT.attach_crash(eps, crash)
    per_ep = {}
    pool = {k: [] for k in ("lat_pre_vpar_ratio", "lat_pre_speed", "unlat_mov_vpar_ratio", "contact_vpar_ratio",
                            "lat_pre_stopped", "unlat_mov_stopped", "turn_yawblk_wz_ratio", "turn_free_wz_ratio")}
    since = {b: [] for b in ("0-0.5", "0.5-1", "1-2", "2-4", "4+")}
    dband = {b: [] for b in ("0-0.8", "0.8-1.2", "1.2-1.6", "1.6-2.0", "2.0+")}
    for ep in eps:
        n = ep["n_steps"]
        if n <= 1:
            continue
        A = PS.episode_arrays(stamp, ep, crash)
        hit = PS.crash_bodysteps(ep, R, crash, n)
        st = hit.any(1)
        pr = PS.predicate(R, A, GB)
        lat, yaw = pr["lat"], pr["yaw"]
        valid = np.ones(n, bool)
        valid[0] = False
        if AT.is_fall(ep):
            valid[AT.fall_window(ep)[0]:] = False
        c = A["cmd"][:, :2]
        sp = np.linalg.norm(c, axis=1)
        chat = np.where(sp[:, None] > 1e-9, c / np.maximum(sp, 1e-9)[:, None], 0.0)
        v = A["vb"][:, :2]
        vpar = np.sum(v * chat, axis=1)
        ratio = np.where(sp > 0.05, vpar / np.maximum(sp, 1e-9), np.nan)
        vabs = np.linalg.norm(v, axis=1)
        mov = np.isin(A["seg"], MOVING_SEGS) & (sp >= 0.05) & valid
        tf = int(np.argmax(st)) if st.any() else None
        pre = np.ones(n, bool) if tf is None else (np.arange(n) < tf)
        rd = R.at(R.dist_blk, A["root"][:, 0], A["root"][:, 1], np.inf)
        e = {"crash": tf is not None, "t_first_s": None if tf is None else tf * ep["dt"]}
        if tf is not None:
            w = np.arange(max(0, tf - 100), tf)
            w = w[mov[w]]
            e["pre2s_vpar_ratio"] = float(np.nanmean(ratio[w])) if w.size else None
            e["pre2s_speed"] = float(vabs[w].mean()) if w.size else None
            e["pre2s_cmd"] = float(sp[w].mean()) if w.size else None
            e["pre2s_lat_share"] = float(lat[w].mean()) if w.size else None
            e["first_crash_moving"] = bool(mov[tf])
        m_lp = mov & lat & pre & ~st
        m_um = mov & ~lat & ~yaw & pre & ~st
        m_ct = mov & st
        e["lat_pre_vpar_ratio"] = float(np.nanmean(ratio[m_lp])) if m_lp.any() else None
        e["unlat_mov_vpar_ratio"] = float(np.nanmean(ratio[m_um])) if m_um.any() else None
        pool["lat_pre_vpar_ratio"].append(ratio[m_lp])
        pool["lat_pre_speed"].append(vabs[m_lp])
        pool["unlat_mov_vpar_ratio"].append(ratio[m_um])
        pool["contact_vpar_ratio"].append(ratio[m_ct])
        pool["lat_pre_stopped"].append((vabs[m_lp] < 0.05).astype(float))
        pool["unlat_mov_stopped"].append((vabs[m_um] < 0.05).astype(float))
        # time since the latch onset (moving, latched, pre-contact)
        on = np.full(n, -1)
        last = -1
        for t in range(n):
            if lat[t] and (t == 0 or not lat[t - 1]):
                last = t
            on[t] = last if lat[t] else -1
        ts = (np.arange(n) - on) * ep["dt"]
        for b, (lo, hi) in zip(since, ((0, 0.5), (0.5, 1), (1, 2), (2, 4), (4, 1e9))):
            mm = m_lp & (ts >= lo) & (ts < hi)
            since[b].append(ratio[mm])
        for b, (lo, hi) in zip(dband, ((0, 0.8), (0.8, 1.2), (1.2, 1.6), (1.6, 2.0), (2.0, 1e9))):
            mm = m_lp & (rd >= lo) & (rd < hi)
            dband[b].append(ratio[mm])
        # turn holds: yaw rate ratio, yaw-blocked vs free
        wz_c = A["cmd"][:, 2]
        tn = np.isin(A["seg"], TURN_SEGS) & (np.abs(wz_c) >= 0.05) & valid & pre & ~st
        wr = np.where(np.abs(wz_c) > 1e-9, A["wb"] / np.where(np.abs(wz_c) > 1e-9, wz_c, 1.0), np.nan)
        pool["turn_yawblk_wz_ratio"].append(wr[tn & yaw])
        pool["turn_free_wz_ratio"].append(wr[tn & ~yaw])
        per_ep[int(A["ei"])] = e
    out = {k: q(np.concatenate(v)) for k, v in pool.items() if not k.endswith("stopped")}
    out["lat_pre_stopped_share"] = float(np.concatenate(pool["lat_pre_stopped"]).mean())
    out["unlat_mov_stopped_share"] = float(np.concatenate(pool["unlat_mov_stopped"]).mean())
    out["lat_pre_by_time_since_onset_vpar_ratio"] = {b: q(np.concatenate(v)) for b, v in since.items()}
    out["lat_pre_by_root_dist_vpar_ratio"] = {b: q(np.concatenate(v)) for b, v in dband.items()}
    cr = [e for e in per_ep.values() if e["crash"] and e.get("pre2s_vpar_ratio") is not None]
    out["pre2s"] = {k: q([e[k] for e in cr]) for k in ("pre2s_vpar_ratio", "pre2s_speed", "pre2s_cmd",
                                                        "pre2s_lat_share")}
    return out, per_ep


def paired(per, a, b, key):
    common = sorted(set(per[a]) & set(per[b]))
    d = [per[a][i][key] - per[b][i][key] for i in common
         if per[a][i].get(key) is not None and per[b][i].get(key) is not None]
    d = np.asarray(d, float)
    return {"n": int(d.size), "mean_diff": float(d.mean()) if d.size else None,
            "se": float(d.std(ddof=1) / np.sqrt(d.size)) if d.size > 1 else None}


def main():
    t0 = time.time()
    res = {"stamps": {k: str(v) for k, v in STAMPS.items()}, "probe_s_product": {}, "probe_k_product": {},
           "behaviour": {}, "paired": {}}
    per = {}
    PS.use_product()
    V = {k: v for k, v in PS.variants().items() if k == "GB_w1.4_lead0.5"}
    PK.PRODUCT = True
    for label, stamp in STAMPS.items():
        if ONLY and label not in ONLY:
            continue
        b, per[label] = behaviour(label, stamp)
        res["behaviour"][label] = b
        print(label, "behaviour", f"{time.time() - t0:.0f}s", flush=True)
        r = PS.blocker_row(label, stamp, V)
        res["probe_s_product"][label] = {k: (v if not isinstance(v, dict) else {
            kk: vv for kk, vv in v.items() if not kk.startswith("closing_band")} | {
            "closing_band_latched_share": v.get("closing_band_latched_share")}) for k, v in r.items()}
        print(label, "probe S", f"{time.time() - t0:.0f}s", flush=True)
        PK.collect_march_raw(label, stamp)
        rk = PK.row(label, stamp)
        res["probe_k_product"][label] = rk
        print(label, "probe K", f"{time.time() - t0:.0f}s", flush=True)
        OUT.write_text(json.dumps(res, indent=1, default=float))
    for a, b in (("pilot2_es1", "tstar9_es1"), ("pilot1_es1", "tstar9_es1"), ("pilot2_es1", "pilot1_es1")):
        if a in per and b in per:
            res["paired"][f"{a}-{b}"] = {k: paired(per, a, b, k) for k in (
                "pre2s_vpar_ratio", "pre2s_speed", "lat_pre_vpar_ratio", "unlat_mov_vpar_ratio", "t_first_s")}
    res["per_episode"] = {k: {str(i): e for i, e in v.items()} for k, v in per.items()}
    OUT.write_text(json.dumps(res, indent=1, default=float))
    print("done", f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
