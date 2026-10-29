"""PROBE F (re-plan; lit review OA rec 2 + rec 3): force-proportional blocker contact and approach-velocity / TTC
terms, replayed on the saved blocker rows' crash recorders (CPU only, read-only on the rows).

Terms (per policy step, value = the per-second reward rate before the env's dt scaling, as in probe S):
  A   today's site term: -W * sum_links 1[|F_xy| > 50 N and near]        (W = 0.5; also 1.0 / 2.0 for reference)
      near = link origin (chassis: any of its 9 footprint points) on the blocker raster dilated by 2 px
      (site_rewards.py:207-238, site_task_math.blocker_contact). Tibia included.
  B   force-proportional: -w * sum_links near * max(0, |F_xy| - 50) / F_REF, F_REF = 500 N; w chosen so the mean
      penalty per crash body-step equals A's 0.5 (pooled over the three rows), then 2x and 4x. B_cap: the same with
      the per-link excess clipped at CAP_N (the force tail is heavy; see the json).
  C_root  -k * max(0, v_root . n_hat) while the root is within R_REL (GB's latch radius, 1.96 m) of a blocker cell;
          n_hat = unit vector from the root's pixel to the nearest blocker pixel (distance transform), v_root =
          root_lin_vel_b[:2] rotated by the recorded heading. C_rootP: the same gated by GB's predicate P instead.
  C_link  -k * sum_links max(0, v_link . n_hat_link) for non-foot links within LINK_NEAR of a blocker cell
          (v_link = finite difference of the recorder's link xy).
  C_ttc   REASAN-style -q * exp(-2 * t_TC): t_TC = the distance the knee ellipse (p99 semi-axes + 0.16 m dilation)
          can translate along the root velocity before a blocker cell enters it, divided by |v| (inf when |v| <
          0.02 m/s or moving away; 0 when a cell is already inside the ellipse and the motion is toward it).
GB predicate = probe_slack.predicate with GB_w1.4_lead0.5 (knee from probe_slack.json).

Outputs ../probe_force.json. Run:
  CUDA_VISIBLE_DEVICES= PYTHONPATH=<wt>/parkour/parkour_tasks:<wt>/parkour <venv>/python probe_force.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe_slack as PS  # noqa: E402

AT = PS.AT
REPLAN = PS.REPLAN
CRASH_N = 50.0
F_REF = 500.0
CAP_N = 1000.0                 # B_cap: per-link excess clipped at 1000 N (= 2 F_REF)
LINK_NEAR = 0.5
V_MIN = 0.02
W_A = 0.5
GB = "GB_w1.4_lead0.5"
FORCE_BANDS = [(50, 150), (150, 300), (300, 500), (500, 600), (600, 1000), (1000, 1e9)]
RUN_GAP = 5                    # merge crash-step runs separated by <= 5 steps (0.1 s)
RUN_BRUSH_S, RUN_PUSH_S = 0.5, 2.0
K_GRID = (1.0, 2.0, 4.0, 8.0)
Q_GRID = (0.5, 1.0, 2.0)


class Ras2(PS.Ras):
    def __init__(self, path):
        super().__init__(path)
        if self.blk.any():
            d, idx = ndimage.distance_transform_edt(~self.blk, return_indices=True)
            self.nix, self.niy = idx[0], idx[1]
        else:
            self.nix = self.niy = None

    def nearest(self, x, y):
        """(dist m, unit dir (.., 2)) from the pixel of (x, y) to the nearest blocker pixel (pixel axes = world)."""
        gx, gy, on = self.px(x, y)
        if self.nix is None:
            return np.full(np.shape(x), np.inf), np.zeros(np.shape(x) + (2,))
        d = np.where(on, self.dist_blk[gx, gy], np.inf)
        vx = (self.nix[gx, gy] - gx).astype(np.float64)
        vy = (self.niy[gx, gy] - gy).astype(np.float64)
        nn = np.hypot(vx, vy)
        u = np.stack([vx, vy], -1) / np.maximum(nn, 1e-9)[..., None]
        u[nn < 1e-9] = 0.0
        return d, u


def q(v, qs=(0.1, 0.5, 0.9)):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"n": 0}
    return {"n": int(v.size), "mean": float(v.mean()), **{f"p{int(x * 100)}": float(np.quantile(v, x)) for x in qs}}


def runs(flag, gap):
    """[(a, b)) runs of True with gaps <= gap merged."""
    idx = np.where(flag)[0]
    if idx.size == 0:
        return []
    out, a, prev = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - prev > gap + 1:
            out.append((a, prev + 1))
            a = i
        prev = i
    out.append((a, prev + 1))
    return out


def ttc(R, A, kx, ky):
    """Per-step t_TC (s) of the dilated knee ellipse along the root velocity (module docstring)."""
    n = A["n"]
    ax, ay = kx + PS.DIL, ky + PS.DIL
    rad = max(ax, ay) + 1.0
    disc = PS.disc_local(rad)
    pMp = disc[:, 0] ** 2 / ax ** 2 + disc[:, 1] ** 2 / ay ** 2
    out = np.full(n, np.inf)
    vb = A["vb"][:, :2]
    sp = np.linalg.norm(vb, axis=1)
    rd = R.at(R.dist_blk, A["root"][:, 0], A["root"][:, 1], np.inf)
    cand = np.where((sp >= V_MIN) & (rd <= rad))[0]
    CH = 400
    for s0 in range(0, cand.size, CH):
        ii = cand[s0:s0 + CH]
        pw = PS.to_world(disc, A["root"][ii], A["hd"][ii])
        blk = np.isin(R.at(R.kind, pw[..., 0], pw[..., 1], 0), (7, 8))
        u = vb[ii] / sp[ii, None]
        pMu = disc[None, :, 0] * u[:, None, 0] / ax ** 2 + disc[None, :, 1] * u[:, None, 1] / ay ** 2
        uMu = (u[:, 0] ** 2 / ax ** 2 + u[:, 1] ** 2 / ay ** 2)[:, None]
        c = pMp[None] - 1.0
        dsc = pMu ** 2 - uMu * c
        with np.errstate(invalid="ignore"):
            t = (pMu - np.sqrt(np.maximum(dsc, 0.0))) / uMu
        t = np.where((c > 0) & (dsc >= 0) & (pMu > 0) & (t >= 0), t, np.inf)
        t = np.where((c <= 0) & (pMu > 0), 0.0, t)
        t = np.where(blk, t, np.inf)
        out[ii] = t.min(1) / sp[ii]
    return out


def planar(c, v):
    return PS.planar(c, v)


def episode_terms(stamp, ep, R, crash, ti_names):
    n, ei = ep["n_steps"], ep["env_index"]
    A = PS.episode_arrays(stamp, ep, crash)
    names = [str(s) for s in crash["body_names"]]
    xy = crash["xy"][:n, ei].astype(np.float64)
    f = crash["f_xy"][:n, ei].astype(np.float64)
    f = np.where(np.isfinite(f), f, 65504.0)
    hd = crash["heading"][:n, ei].astype(np.float64)
    near = R.at(R.near, xy[..., 0], xy[..., 1], False).astype(bool)
    ci = names.index("body")
    import torch
    pts = PS.stm.chassis_points(torch.as_tensor(xy[:, ci], dtype=torch.float32),
                                torch.as_tensor(hd, dtype=torch.float32)).numpy()
    near[:, ci] = R.at(R.near, pts[..., 0], pts[..., 1], False).astype(bool).any(1)
    hit = near & (f > CRASH_N)                                # env-term semantics: every step
    fw = AT.fall_window(ep)[0] if AT.is_fall(ep) else n
    gate = hit.copy()
    gate[fw:] = False                                          # official crash body-steps (probe S)
    exc = np.where(near, np.maximum(0.0, f - CRASH_N), 0.0)    # (n, B) N
    # GB predicate
    pr = PS.predicate(R, A, PS.variants()[GB])
    # root approach velocity
    c_, s_ = np.cos(A["hd"]), np.sin(A["hd"])
    vw = np.stack([c_ * A["vb"][:, 0] - s_ * A["vb"][:, 1], s_ * A["vb"][:, 0] + c_ * A["vb"][:, 1]], -1)
    rd, ru = R.nearest(A["root"][:, 0], A["root"][:, 1])
    vn = np.maximum(0.0, (vw * ru).sum(1))
    r_rel = PS.KNEE["kr"] + PS.DIL + 0.5
    c_root = np.where(rd <= r_rel, vn, 0.0)
    c_rootP = np.where(pr["P"], vn, 0.0)
    # link approach velocity (finite difference of link xy)
    vl = np.zeros_like(xy)
    vl[1:] = (xy[1:] - xy[:-1]) / ep["dt"]
    ld, lu = R.nearest(xy[..., 0], xy[..., 1])
    c_link = np.where(ld <= LINK_NEAR, np.maximum(0.0, (vl * lu).sum(-1)), 0.0).sum(1)
    c_link[0] = 0.0
    t_tc = ttc(R, A, PS.KNEE["kx"], PS.KNEE["ky"])
    c_ttc = np.exp(-2.0 * t_tc)
    # reward_collision lower bound: non-tibia non-foot links with horizontal force > 0.1 N (any surface)
    nt = np.array([not nm.endswith("Tibia") for nm in names])
    rc_lb = (f[:, nt] > 0.1).sum(1)
    return dict(A=A, n=n, f=f, near=near, hit=hit, gate=gate, exc=exc, pr=pr, vn=vn, rd=rd, c_root=c_root,
                c_rootP=c_rootP, c_link=c_link, t_tc=t_tc, c_ttc=c_ttc, rc_lb=rc_lb, fw=fw, names=names)


def row(label, stamp):
    rm = json.loads((stamp / "run_meta.json").read_text())
    holds = rm["hold_labels"]
    turn_ids = [i for i, h in enumerate(holds) if h.startswith("turn")]
    eps = AT.load_episodes(stamp)
    R = Ras2(stamp / "site_rec" / "layers.npz")
    crash = AT.load_crash(stamp / "site_rec")
    out = []
    for ep in eps:
        if ep["n_steps"] <= 1:
            continue
        T = episode_terms(stamp, ep, R, crash, None)
        T["reason"], T["is_fall"], T["ei"] = ep["reason"], AT.is_fall(ep), ep["env_index"]
        T["turn"] = np.isin(T["A"]["seg"], turn_ids)
        T["dt"] = ep["dt"]
        out.append(T)
    return out


def body_group(nm):
    return "chassis" if nm == "body" else nm.split("_")[1].lower()


def main():
    t0 = time.time()
    PS.KNEE.update(json.loads((REPLAN / "probe_slack.json").read_text())["knee"])
    data = {}
    for label, stamp in PS.BLOCKER_STAMPS.items():
        data[label] = row(label, stamp)
        print(label, len(data[label]), f"{time.time() - t0:.0f}s", flush=True)
    res = {"consts": {"CRASH_N": CRASH_N, "F_REF": F_REF, "CAP_N": CAP_N, "LINK_NEAR": LINK_NEAR, "R_REL":
                      PS.KNEE["kr"] + PS.DIL + 0.5, "W_A": W_A, "knee": dict(PS.KNEE), "run_gap_steps": RUN_GAP,
                      "brush_s": RUN_BRUSH_S, "push_s": RUN_PUSH_S}, "rows": {}}

    # ---- dose matching for B (pooled crash body-steps, official gate definition)
    ex_all = np.concatenate([T["exc"][T["gate"]] for L in data.values() for T in L])
    exc_cap = np.minimum(ex_all, CAP_N)
    w_eq = W_A / float(np.mean(ex_all / F_REF))
    w_eq_cap = W_A / float(np.mean(exc_cap / F_REF))
    res["dose"] = {"crash_bodysteps_pooled": int(ex_all.size),
                   "excess_N_per_crash_bodystep": q(ex_all, (0.1, 0.25, 0.5, 0.75, 0.9, 0.99)),
                   "force_N_per_crash_bodystep": q(ex_all + CRASH_N, (0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 0.999)),
                   "share_excess_gt_cap": float(np.mean(ex_all > CAP_N)),
                   "B_w_eq_Fref500": w_eq, "B_w_eq_Fref100": w_eq * 100.0 / F_REF,
                   "Bcap_w_eq_Fref500": w_eq_cap}
    print("dose", res["dose"], flush=True)
    doses = {"A_0.5": ("A", 0.5), "A_1.0": ("A", 1.0), "A_2.0": ("A", 2.0),
             "B_1x": ("B", w_eq), "B_2x": ("B", 2 * w_eq), "B_4x": ("B", 4 * w_eq),
             "Bcap_1x": ("Bc", w_eq_cap), "Bcap_2x": ("Bc", 2 * w_eq_cap), "Bcap_4x": ("Bc", 4 * w_eq_cap)}
    for k in K_GRID:
        doses[f"Croot_k{k:g}"] = ("Cr", k)
        doses[f"CrootP_k{k:g}"] = ("CrP", k)
        doses[f"Clink_k{k:g}"] = ("Cl", k)
    for qq in Q_GRID:
        doses[f"Cttc_q{qq:g}"] = ("Ct", qq)

    def pen(T, kind, w, sl=slice(None)):
        """per-step penalty (positive number = cost per s) of term kind at weight w."""
        if kind == "A":
            return w * T["hit"][sl].sum(-1)
        if kind == "B":
            return w * T["exc"][sl].sum(-1) / F_REF
        if kind == "Bc":
            return w * np.minimum(T["exc"][sl], CAP_N).sum(-1) / F_REF
        if kind == "Cr":
            return w * T["c_root"][sl]
        if kind == "CrP":
            return w * T["c_rootP"][sl]
        if kind == "Cl":
            return w * T["c_link"][sl]
        if kind == "Ct":
            return w * T["c_ttc"][sl]
        raise KeyError(kind)

    for label, L in data.items():
        r = {"n_live": len(L)}
        # ---- force distribution, body groups, reward_collision lower bound
        names = L[0]["names"]
        grp = np.array([body_group(nm) for nm in names])
        bs_f = np.concatenate([T["f"][T["gate"]] for T in L])
        bs_g = np.concatenate([np.broadcast_to(grp, T["gate"].shape)[T["gate"]] for T in L])
        r["force_crash_bodysteps"] = q(bs_f, (0.1, 0.25, 0.5, 0.75, 0.9, 0.99))
        r["force_band_share_of_bodysteps"] = {f"{a}-{b:g}": float(np.mean((bs_f > a) & (bs_f <= b)))
                                              for a, b in FORCE_BANDS}
        exc_bs = np.maximum(0, bs_f - CRASH_N)
        r["share_of_penalty_by_band"] = {
            f"{a}-{b:g}": {"A": float(np.mean((bs_f > a) & (bs_f <= b))),
                           "B": float(exc_bs[(bs_f > a) & (bs_f <= b)].sum() / exc_bs.sum()),
                           "Bcap": float(np.minimum(exc_bs, CAP_N)[(bs_f > a) & (bs_f <= b)].sum()
                                         / np.minimum(exc_bs, CAP_N).sum())} for a, b in FORCE_BANDS}
        r["share_of_penalty_by_body_group"] = {
            g: {"A": float(np.mean(bs_g == g)), "B": float(exc_bs[bs_g == g].sum() / exc_bs.sum()),
                "force_p50": float(np.median(bs_f[bs_g == g])) if (bs_g == g).any() else None}
            for g in ("chassis", "hip", "femur", "tibia")}
        cs = np.concatenate([T["gate"].any(1) for T in L])
        rc = np.concatenate([T["rc_lb"] for T in L])
        r["reward_collision_lb_links_at_crash_steps"] = q(rc[cs])
        r["crash_steps"] = int(cs.sum())
        r["bodies_per_crash_step"] = float(np.concatenate([T["gate"].sum(1) for T in L])[cs].mean())

        # ---- runs: brush vs push
        run_rows = []
        for T in L:
            st = T["gate"].any(1)
            for a, b in runs(st, RUN_GAP):
                dur = (b - a) * T["dt"]
                fmax = T["f"][a:b][T["gate"][a:b]].max() if T["gate"][a:b].any() else 0.0
                rr = {"dur": dur, "fmax": float(fmax),
                      "fmed": float(np.median(T["f"][a:b][T["gate"][a:b]])),
                      "turn": bool(T["turn"][a:b].mean() > 0.5)}
                for dn, (kind, w) in doses.items():
                    p = pen(T, kind, w, slice(a, b))
                    rr[dn] = (float(p.mean()), float(p.sum() * T["dt"]))
                # approach in the 2 s before the run (C terms are pre-contact)
                a0 = max(0, a - int(round(2.0 / T["dt"])))
                for dn, (kind, w) in doses.items():
                    if kind in ("Cr", "CrP", "Cl", "Ct"):
                        rr["pre_" + dn] = float(pen(T, kind, w, slice(a0, a)).sum() * T["dt"])
                run_rows.append(rr)
        dur = np.array([x["dur"] for x in run_rows])
        cls = {"brush_lt0.5s": dur < RUN_BRUSH_S, "mid_0.5-2s": (dur >= RUN_BRUSH_S) & (dur < RUN_PUSH_S),
               "push_ge2s": dur >= RUN_PUSH_S}
        rr_out = {"n_runs": len(run_rows), "dur_s": q(dur, (0.1, 0.25, 0.5, 0.75, 0.9)),
                  "fmax_N": q([x["fmax"] for x in run_rows], (0.1, 0.5, 0.9))}
        for cn, m in cls.items():
            sub = [x for x, mm in zip(run_rows, m) if mm]
            d = {"n": len(sub), "share_of_crash_time": float(dur[m].sum() / dur.sum()),
                 "fmax_N": q([x["fmax"] for x in sub]), "fmed_N": q([x["fmed"] for x in sub])}
            for dn in doses:
                d[dn] = {"per_s_in_run": q([x[dn][0] for x in sub]),
                         "total_per_run": q([x[dn][1] for x in sub])}
                if "pre_" + dn in (sub[0] if sub else {}):
                    d[dn]["pre2s_total"] = q([x["pre_" + dn] for x in sub])
            rr_out[cn] = d
        # share of each term's in-run penalty mass that lands on push runs (vs brush)
        rr_out["penalty_mass_share"] = {
            dn: {cn: float(sum(x[dn][1] for x, mm in zip(run_rows, m) if mm) /
                           max(1e-12, sum(x[dn][1] for x in run_rows))) for cn, m in cls.items()}
            for dn in doses}
        r["runs"] = rr_out

        # ---- static payoff at crash steps, moving holds (probe S method) + turn holds
        pay = {}
        for slack in ("GB_on", "off"):
            for subset in ("all", "GB_uncovered", "f_ge500", "f_500_600", "f_lt150"):
                acc = {"push_planar": [], "stop_planar": [], **{dn: [] for dn in doses}}
                for T in L:
                    tt = np.where(T["gate"].any(1))[0]
                    A = T["A"]
                    mv = np.linalg.norm(A["cmd"][tt, :2], axis=1) >= PS.MIN_SPEED
                    mv &= ~T["turn"][tt]
                    fm = np.where(T["gate"][tt], T["f"][tt], 0).max(1)
                    sel = mv.copy()
                    if subset == "GB_uncovered":
                        sel &= ~T["pr"]["P"][tt]
                    elif subset == "f_ge500":
                        sel &= fm >= 500
                    elif subset == "f_500_600":
                        sel &= (fm >= 500) & (fm < 600)
                    elif subset == "f_lt150":
                        sel &= fm < 150
                    ii = tt[sel]
                    if ii.size == 0:
                        continue
                    c = A["cmd"][ii, :2]
                    if slack == "GB_on":
                        c = np.where(T["pr"]["lat"][ii][:, None], 0.0, c)
                    acc["push_planar"].append(planar(c, A["vb"][ii, :2]))
                    acc["stop_planar"].append(planar(c, np.zeros_like(c)))
                    for dn, (kind, w) in doses.items():
                        acc[dn].append(pen(T, kind, w, ii))
                if not acc["push_planar"]:
                    pay[f"{slack}:{subset}"] = {"n": 0}
                    continue
                pp = np.concatenate(acc["push_planar"])
                sp = np.concatenate(acc["stop_planar"])
                d = {"n": int(pp.size), "planar_push": float(pp.mean()), "planar_stop": float(sp.mean()),
                     "stop_minus_push_no_term": float((sp - pp).mean()),
                     "share_stop_beats_push_no_term": float(np.mean(sp > pp))}
                for dn in doses:
                    pn = np.concatenate(acc[dn])
                    d[dn] = {"pen_per_s": float(pn.mean()), "stop_minus_push": float((sp - pp + pn).mean()),
                             "share_stop_beats_push": float(np.mean(sp > pp - pn))}
                pay[f"{slack}:{subset}"] = d
        # pre-contact (before the first crash, GB P TRUE, moving): continue as done vs stop
        for slack in ("GB_on", "off"):
            acc = {"cont": [], "stop": [], **{dn: [] for dn in doses}}
            for T in L:
                st = T["gate"].any(1)
                if not st.any():
                    continue
                t1 = int(np.argmax(st))
                A = T["A"]
                mv = np.linalg.norm(A["cmd"][:t1, :2], axis=1) >= PS.MIN_SPEED
                ii = np.where(T["pr"]["P"][:t1] & mv & ~T["turn"][:t1])[0]
                if ii.size == 0:
                    continue
                c = A["cmd"][ii, :2]
                if slack == "GB_on":
                    c = np.where(T["pr"]["lat"][ii][:, None], 0.0, c)
                acc["cont"].append(planar(c, A["vb"][ii, :2]))
                acc["stop"].append(planar(c, np.zeros_like(c)))
                for dn, (kind, w) in doses.items():
                    acc[dn].append(pen(T, kind, w, ii))
            cont, stp = np.concatenate(acc["cont"]), np.concatenate(acc["stop"])
            d = {"n": int(cont.size), "stop_minus_continue_no_term": float((stp - cont).mean())}
            for dn in doses:
                pn = np.concatenate(acc[dn])
                d[dn] = {"pen_per_s": float(pn.mean()), "stop_minus_continue": float((stp - cont + pn).mean()),
                         "share_stop_beats_continue": float(np.mean(stp > cont - pn))}
            pay[f"precontact:{slack}"] = d
        # turn holds at crash steps (yaw terms; twin on = GB yaw)
        for slack in ("GB_on", "off"):
            acc = {"push": [], "stop": [], **{dn: [] for dn in doses}}
            for T in L:
                tt = np.where(T["gate"].any(1) & T["turn"])[0]
                if tt.size == 0:
                    continue
                A = T["A"]
                yb = T["pr"]["yaw"][tt] if slack == "GB_on" else np.zeros(tt.size, bool)
                cw = np.where(yb, 0.0, A["cmd"][tt, 2])
                er = np.where(yb, 0.0, A["he"][tt])
                acc["push"].append(PS.yawval(cw, A["wb"][tt], er))
                acc["stop"].append(PS.yawval(cw, 0.0, er))
                for dn, (kind, w) in doses.items():
                    acc[dn].append(pen(T, kind, w, tt))
            pu, stp = np.concatenate(acc["push"]), np.concatenate(acc["stop"])
            d = {"n": int(pu.size), "stop_minus_push_no_term": float((stp - pu).mean())}
            for dn in doses:
                pn = np.concatenate(acc[dn])
                d[dn] = {"pen_per_s": float(pn.mean()), "stop_minus_push": float((stp - pu + pn).mean())}
            pay[f"turn:{slack}"] = d
        r["payoff"] = pay

        # ---- exposure (C terms fire before contact): share of moving steps with a nonzero value
        expo = {}
        for key in ("c_root", "c_rootP", "c_link", "c_ttc"):
            mvs = np.concatenate([np.linalg.norm(T["A"]["cmd"][:, :2], axis=1) >= PS.MIN_SPEED for T in L])
            vals = np.concatenate([T[key] for T in L])
            nc = np.concatenate([np.full(T["n"], not T["gate"].any()) for T in L])
            expo[key] = {"share_moving_steps_gt0": float(np.mean(vals[mvs] > (0.01 if key == "c_ttc" else 0))),
                         "mean_on_moving_steps": float(vals[mvs].mean()),
                         "mean_in_never_crash_episodes": float(vals[nc].mean()) if nc.any() else None,
                         "mean_on_crash_steps": float(np.concatenate([T[key][T["gate"].any(1)] for T in L]).mean())}
        r["exposure"] = expo
        # approach speed at crash steps and pre-contact
        r["vn_root_at_crash_steps"] = q(np.concatenate([T["vn"][T["gate"].any(1)] for T in L]))
        r["ttc_at_crash_steps"] = q(np.concatenate([T["t_tc"][T["gate"].any(1)] for T in L]))
        pre = []
        for T in L:
            st = T["gate"].any(1)
            if st.any():
                t1 = int(np.argmax(st))
                pre.append(T["vn"][max(0, t1 - 50):t1])
        r["vn_root_2s_before_first_crash"] = q(np.concatenate(pre)) if pre else None

        # ---- STOP-0 replay gate: fallen (degenerate) episode mean >= 3 x completed (healthy) episode mean
        gate = {}
        comp = [T for T in L if T["reason"] == "schedule_complete"]
        fall = [T for T in L if T["is_fall"]]
        gate["n_completed"], gate["n_fallen"] = len(comp), len(fall)
        gate["completed_with_crash"] = float(np.mean([T["gate"].any() for T in comp])) if comp else None
        for dn, (kind, w) in {"A": ("A", 1.0), "B": ("B", 1.0), "Bcap": ("Bc", 1.0), "C_root": ("Cr", 1.0),
                              "C_rootP": ("CrP", 1.0), "C_link": ("Cl", 1.0), "C_ttc": ("Ct", 1.0)}.items():
            for win in ("all_steps", "pre_fall_window"):
                def epm(T):
                    p = pen(T, kind, w)
                    if win == "pre_fall_window":
                        p = p[:T["fw"]]
                    return float(p.mean()) if p.size else 0.0
                h = np.array([epm(T) for T in comp])
                dg = np.array([epm(T) for T in fall])
                ratio = float(dg.mean() / h.mean()) if h.size and h.mean() > 0 else None
                gate[f"{dn}:{win}"] = {"healthy_ep_mean": float(h.mean()) if h.size else None,
                                       "degenerate_ep_mean": float(dg.mean()) if dg.size else None,
                                       "ratio": ratio, "verdict": None if ratio is None else
                                       ("PASS" if ratio >= 3.0 else "FAIL")}
        r["replay_gate_3x"] = gate
        res["rows"][label] = r
        print(label, "done", f"{time.time() - t0:.0f}s", flush=True)
        (REPLAN / "probe_force.json").write_text(json.dumps(res, indent=1, default=float))

    # ---- false positives: kind-gated terms on non-blocker rows; and an UNGATED contact_forces-style control
    res["fp_rows"] = {}
    for label, stamp in PS.FP_STAMPS.items():
        sr_dir = stamp / "site_rec"
        R = Ras2(sr_dir / "layers.npz")
        d = {"blocker_cells": int(R.blk.sum()), "near_cells": int(np.asarray(R.near).sum())}
        if not (sr_dir / "crash_w00.npz").exists():
            d["crash_recorder"] = False
            res["fp_rows"][label] = d
            continue
        crash = AT.load_crash(sr_dir)
        eps = AT.load_episodes(stamp)
        names = [str(s) for s in crash["body_names"]]
        tib = np.array([nm.endswith("Tibia") for nm in names])
        near_any, steps, ung_steps, ung_exc, ung_tib, eps_any = 0, 0, 0, [], 0, 0
        for ep in eps:
            n, ei = ep["n_steps"], ep["env_index"]
            if n <= 1:
                continue
            f = crash["f_xy"][1:n, ei].astype(np.float64)       # step 0 dropped (reset transient)
            f = np.where(np.isfinite(f), f, 65504.0)
            xy = crash["xy"][1:n, ei].astype(np.float64)
            nr = R.at(R.near, xy[..., 0], xy[..., 1], False).astype(bool)
            near_any += int((nr & (f > CRASH_N)).sum())
            steps += n - 1
            hi = f > CRASH_N
            ung_steps += int(hi.any(1).sum())
            ung_tib += int(hi[:, tib].any(1).sum())
            ung_exc.append(np.maximum(0, f - CRASH_N).sum(1))
            eps_any += int(hi.any())
        ue = np.concatenate(ung_exc)
        d.update(crash_recorder=True, steps=steps, kind_gated_A_B_nonzero_bodysteps=near_any,
                 ungated_share_steps_any_link_gt50N=ung_steps / max(1, steps),
                 ungated_share_steps_tibia_gt50N=ung_tib / max(1, steps),
                 ungated_episodes_any=eps_any,
                 ungated_B1x_mean_per_s=float(w_eq * ue.mean() / F_REF),
                 ungated_B1x_mean_per_s_on_contact_steps=float(w_eq * ue[ue > 0].mean() / F_REF) if (ue > 0).any()
                 else 0.0)
        res["fp_rows"][label] = d
        print("fp", label, d, flush=True)
        (REPLAN / "probe_force.json").write_text(json.dumps(res, indent=1, default=float))
    (REPLAN / "probe_force.json").write_text(json.dumps(res, indent=1, default=float))
    print("done", f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
