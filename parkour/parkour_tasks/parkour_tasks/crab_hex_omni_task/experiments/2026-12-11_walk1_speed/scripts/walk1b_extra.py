import json, numpy as np
import sys
R = sys.argv[1] if len(sys.argv) > 1 else "/home/nickmagus/krabby/krabby-research/parkour/outputs/omni_plan/walk1b"
CPC = 0.123 / 19.5
PH = dict(stepN_settled=1, pre=2, walk=3, post=4, hb_pre=5, hb=6, hold=7, done=8)
name = {2: "TDR pre (cmd 0)", 3: "walk", 4: "TDR post (cmd 0)", 5: "hand-back", 6: "hand-back", 7: "hold", 8: "hold"}
import os
for arm in [a for a in "SDV" if os.path.isfile(f"{R}/{a}/walk1b_{a}.json")]:
    j = json.load(open(f"{R}/{arm}/walk1b_{arm}.json")); z = np.load(f"{R}/{arm}/walk1b_{arm}.npz")
    ph = z["phase"].astype(int); g = np.asarray(j["per_env"]["group"])
    print(f"=== arm {arm}: sn3 ckpt {j['stand_ckpt']['sha256'][:16]}, TDR {j['tdr_ckpt']['sha256'][:16]}")
    for grp in j["groups"]:
        if grp.startswith("K"): continue
        m = g == grp; P = ph[:, m]
        tdr = np.isin(P, (2, 3, 4)); wk = P == 3
        cq = z["cam_q"][:, m]; cv = z["cam_v"][:, m]
        # stand angle = last stepN sample
        last_n = np.array([np.nonzero(P[:, i] <= 1)[0].max() for i in range(m.sum())])
        q0 = cq[last_n, np.arange(m.sum())]          # (n,6)
        d = cq - q0[None]
        dmin = np.where(tdr[..., None], d, np.inf).min((0, 1)); dmax = np.where(tdr[..., None], d, -np.inf).max((0, 1))
        qmin = np.where(tdr[..., None], cq, np.inf).min((0, 1)); qmax = np.where(tdr[..., None], cq, -np.inf).max((0, 1))
        vpk = np.where(tdr[..., None], np.abs(cv), 0).max((0, 1))
        print(f"\n{grp}")
        print("  cam stand angle rad (env median) FL..RR", np.round(np.median(q0, 0), 3).tolist())
        print("  cam min/max rad (TDR phase, all envs)", [f"{a:.3f}/{b:.3f}" for a, b in zip(qmin, qmax)])
        print("  cam delta from stand rad min/max", [f"{a:+.3f}/{b:+.3f}" for a, b in zip(dmin, dmax)],
              " counts", [f"{a/CPC:+.0f}/{b/CPC:+.0f}" for a, b in zip(dmin, dmax)])
        print("  cam peak |rate| rad/s", np.round(vpk, 2).tolist())
        pe = j["per_env"]
        ws = np.asarray(pe["pos"]["walk_start"])[m]; we = np.asarray(pe["pos"]["walk_end"])[m]
        dyaw = np.rad2deg(np.angle(np.exp(1j * (np.asarray(pe["yaw"]["walk_end"])[m] - np.asarray(pe["yaw"]["walk_start"])[m]))))
        dyt = np.rad2deg(np.angle(np.exp(1j * (np.asarray(pe["yaw"]["walk_end"])[m] - np.asarray(pe["yaw"]["tdr_start"])[m]))))
        dy = (we - ws)[:, 1]
        print("  yaw change over walk deg p10/p50/p90", np.round(np.percentile(dyaw, [10, 50, 90]), 1).tolist(),
              "| |yaw| max", round(float(np.abs(dyaw).max()), 1), "| hand-in->walk end p50", round(float(np.median(dyt)), 1))
        print("  sideways (sim +y = toward FR side) m p10/p50/p90", np.round(np.percentile(dy, [10, 50, 90]), 3).tolist())
        h = z["h_plane"][:, m][wk]
        print("  root above floor while walking m p10/p50/p90", np.round(np.percentile(h, [10, 50, 90]), 3).tolist())
        H = z["h_plane"][:, m]
        hmin = np.where(np.isin(P, (2, 3, 4, 5, 6, 7, 8)), H, np.inf).min(0)
        last = np.array([np.nonzero(P[:, i] >= 7)[0].max() if (P[:, i] >= 7).any() else -1 for i in range(m.sum())])
        hend = np.array([H[k, i] if k >= 0 else np.nan for i, k in enumerate(last)])
        print("  root above floor, minimum after hand-in m p10/p50/min", np.round([np.percentile(hmin, 10), np.median(hmin), hmin.min()], 3).tolist(),
              "| at the hold end p10/p50/min", np.round([np.nanpercentile(hend, 10), np.nanmedian(hend), np.nanmin(hend)], 3).tolist())
        bf = z["body_f"][:, m]; gap = z["gap_min"][:, m]
        cont = (bf > 5.0) & np.isin(P, (2, 3, 4, 5, 6, 7, 8))
        envs = cont.any(0)
        first = [int(P[np.nonzero(cont[:, i])[0][0], i]) for i in range(m.sum()) if envs[i]]
        fc = {}
        for f in first: fc[name[f]] = fc.get(name[f], 0) + 1
        anyph = {}
        for code in (2, 3, 4, 5, 7):
            k = (cont & (np.isin(P, (code, code + 1)) if code in (5, 7) else cont & (P == code))).any(0).sum()
            anyph[name[code]] = int(k)
        depth = -gap[cont] / 0.0254 if cont.any() else np.array([0.0])
        per_env_depth = np.array([(-gap[cont[:, i], i]).max() / 0.0254 for i in range(m.sum()) if envs[i]]) if envs.any() else np.array([])
        tsec = cont.sum(0)[envs] * 0.04
        print(f"  belly contact (body force > 5 N, after hand-in): {int(envs.sum())}/{m.sum()} envs; first contact in {fc}; envs touching per phase {anyph}")
        if envs.any():
            print("   corner depth below table top at contact, per-env max, in p50/p90/max", np.round(np.percentile(per_env_depth, [50, 90, 100]), 2).tolist(),
                  " contact time per env s p50/max", np.round([np.median(tsec), tsec.max()], 2).tolist())
