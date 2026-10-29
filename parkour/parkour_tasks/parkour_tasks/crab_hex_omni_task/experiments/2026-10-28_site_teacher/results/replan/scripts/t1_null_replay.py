"""PLAN_rev1 R2 (A2-4, P3-2): T1's null replay -- the trench / ledge_down level chains under the PRODUCT B3loc rule
and the PRODUCT B4 ladder for pilot-2's 2000 its, with a policy that gains NO skill. CPU only, numpy + torch (CPU).

The null fall model is READ from ``pilot2_lines.json`` (``t1.null_model``), where it was pinned before this script
first ran (``make_pilot2_lines.py pin``); its canonical sha256 goes into the output, and ``make_pilot2_lines.py
freeze`` refuses a replay whose model hash differs from the file's. Per episode on a column at B4 level L (metres x =
``site_terrains.primary_metres(kind, L / 9, "b4")``):

* total fail rate F(x) = flat + (F_pool - flat) (x - x0) / (x_bar - x0), clipped to [flat, 1]: linear through the flat
  rate at B4 level 0 (x0) and pilot-1's pooled whole-run fail rate at pilot-1's whole-run mean realised depth (x_bar);
* one uniform u per episode. u < flat: a hazard-INDEPENDENT ("flat") fall at t ~ U(0, 40 s) (fstar_rules' own draw);
* otherwise, with conditional probability p_c(L) = min(1, (F - flat) / ((1 - flat) P_reach(L))), a localised RIM fall
  on the episodes whose root path reaches r_rim = r_haz - ``rim_offset_m`` within the horizon, at that first reach
  (rounded up to the next policy step). P_reach(L) is that reach share over the episode pool, so the unconditional
  fail rate is F(x) until the cap 0.227 + 0.773 P_reach binds (both recorded per level). r_rim >= r_haz - L_REACH and
  r_rim < R_cross, so every rim fall is a B3loc down vote (asserted through the product rule, not assumed);
* every other episode runs to its horizon (no fall).

Episodes are fstar_rules' ghost paths (facing yaw model, rho 0.8, 4 x 10-s segments, the command pool) and its
product-mode vote inputs: cmd = 2 m where active (cmd distance >= 1 m) else 0.5 m, track = 0.9 / 0.5 x cmd for q /
not q (q = 0.85), ``policy_cls`` VOID (trench) / CROSS (ledge_down), ``r_end`` = the root radius at the episode end,
``r_haz`` = ``site_task_math.hazard_inner_radius(kind, R)``; the vote is ``site_task_math.promotion_site_rule("loc",
...)``. Trench R = ``TRENCH_R_M + w / 2 + 0.5`` with the B4 width at L (``_layout_trench``), ledge_down R =
``PAD_R_M + 1.5`` (``_layout_ledge``).

The chain (``omni_parkour_event.py:767-772``): start U{0, 1, 2} (M1 unset), level += up - down, level >= 10 ->
U{0..9}, clip at 0. First episode: ``init_at_random_ep_len`` (``scripts/rsl_rl/train.py:197``) -> horizon
40 s - U{0..1999} steps. Time in iterations: 24 policy steps of 0.02 s. The T1 statistic per replica = the mean over
its 1900-1999 of the per-iteration column mean of primary metres (each env's own level, read at the end of the
iteration: A2's ``site_metres/<kind>``). Also M's two inputs (last-100 mean level; up / (up + down) over its
1700-1999) and, report only, a sensitivity with the rim fall at the vote-zone edge (r_haz - L_REACH).

    t1_null_replay.py [--lines J] [--out J] [--replicas N]
"""
import argparse
import ast
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fstar_rules as FR  # noqa: E402

CAMP = HERE.parents[2]                                                 # 2026-10-28_site_teacher
LINES = CAMP / "pilot2_lines.json"
OUT = HERE.parent / "t1_null_replay.json"
SITE_TERRAINS_PY = HERE.parents[7] / "parkour_isaaclab" / "terrains" / "omni" / "site_terrains.py"
N_LEVELS = 10
LAST = 100                   # T1's window (its)
VOTE_WIN = 300               # M's vote window (its)


def null_model_sha(nm: dict) -> str:
    """sha256 of the canonical JSON of the pinned null model (``make_pilot2_lines.py`` checks it at freeze)."""
    return hashlib.sha256(json.dumps(nm, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def product_ladder():
    """``site_terrains``' ladder literals and its own ``_check_ladder`` / ``ladder_value`` / ``primary_metres``
    source, executed from THIS checkout's file (the module itself imports the terrain package, which a CPU run
    cannot)."""
    want = {"PAD_R_M", "DROP_CAP_M", "RISE_CAP_M", "GAP_CAP_M", "STRADDLE_CAP_M", "LADDERS", "CAPS", "LADDER_KNEE_D",
            "SITE_LADDER_BOTTOMS", "PRIMARY_PARAM", "TRENCH_R_M"}
    funcs = {"_check_ladder", "ladder_value", "primary_metres"}
    body = []
    for node in ast.parse(SITE_TERRAINS_PY.read_text()).body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            tgt = node.targets[0] if isinstance(node, ast.Assign) else node.target
            if isinstance(tgt, ast.Name) and tgt.id in want:
                body.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in funcs:
            body.append(node)
    ns = {"math": math}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(SITE_TERRAINS_PY), "exec"), ns)  # noqa: S102
    missing = sorted((want | funcs) - set(ns))
    if missing:
        raise RuntimeError(f"{SITE_TERRAINS_PY}: no module-level {missing}")
    return ns


def geometry(kind: str, ST: dict, STM) -> list:
    """Per B4 level: d, primary metres, R_cross, r_haz (product)."""
    out = []
    for L in range(N_LEVELS):
        d = L / (N_LEVELS - 1)
        x = float(ST["primary_metres"](kind, d, "b4"))
        if kind == "trench":
            R = ST["TRENCH_R_M"] + 0.5 * float(ST["ladder_value"]("trench", "width_m", d, "b4")) + 0.5
        elif kind == "ledge_down":
            R = ST["PAD_R_M"] + 1.5
        else:
            raise ValueError(kind)
        out.append({"level": L, "d": d, "x_m": x, "R": R, "r_haz": float(STM.hazard_inner_radius(kind, R))})
    return out


def first_reach(pts, r_robot, dt):
    """First time (s) the ROBOT root (rho x ghost) reaches radius ``r_robot`` along the piecewise-linear path, rounded
    up to the next policy step inside its segment; inf when it never does in 40 s. Along a segment |a + s (b - a)| is
    convex in s, so past its first upward crossing it only grows: the rounded-up step still has radius >= r_robot."""
    g = r_robot / FR.RHO
    n = pts.shape[0]
    t = np.full(n, np.inf)
    for k in range(FR.N_SEG):
        a, b = pts[:, k], pts[:, k + 1]
        dv = b - a
        A = (dv ** 2).sum(1)
        B = 2 * (a * dv).sum(1)
        C = (a ** 2).sum(1) - g * g
        disc = B * B - 4 * A * C
        ok = (A > 0) & (disc >= 0)
        s = np.where(ok, (-B + np.sqrt(np.where(ok, disc, 0.0))) / (2 * np.where(A > 0, A, 1.0)), np.inf)
        s = np.where(C >= 0, 0.0, s)                     # already outside at the segment start
        hit = np.isinf(t) & (s >= 0) & (s <= 1)
        tk = (k + s) * FR.SEG_S
        tk = np.minimum(np.ceil(tk / dt - 1e-9) * dt, (k + 1) * FR.SEG_S)
        t = np.where(hit, tk, t)
    return t


def pos_at(pts, idx, t):
    k = np.clip((t // FR.SEG_S).astype(int), 0, FR.N_SEG - 1)
    frac = np.clip((t - k * FR.SEG_S) / FR.SEG_S, 0.0, 1.0)
    a = pts[idx, k]
    b = pts[idx, k + 1]
    return a + frac[:, None] * (b - a)


def rmax_until(pts, idx, t_end):
    r = np.zeros(len(idx))
    for k in range(FR.N_SEG):
        t0 = k * FR.SEG_S
        frac = np.clip((t_end - t0) / FR.SEG_S, 0.0, 1.0)
        a = pts[idx, k]
        b = a + frac[:, None] * (pts[idx, k + 1] - a)
        r = np.maximum(r, np.where(t_end >= t0, np.maximum(np.hypot(*a.T), np.hypot(*b.T)), 0.0))
    return r


def cmd_dist_until(sp, idx, t_end):
    d = np.zeros(len(idx))
    for k in range(FR.N_SEG):
        d += sp[idx, k] * np.clip(t_end - k * FR.SEG_S, 0.0, FR.SEG_S)
    return d


class Column:
    """One kind's pinned null model on the episode pool: per-level tables and the per-episode outcome + vote."""

    def __init__(self, kind, nm, pool, ST, STM, rim_offset):
        self.kind, self.STM = kind, STM
        self.pts, self.sp, self.tf = pool
        self.flat = float(nm["flat_share"])
        self.q = float(nm["q"])
        self.dt = float(nm["policy_dt_s"])
        self.geo = geometry(kind, ST, STM)
        x0, xb = float(nm["x0_m"][kind]), float(nm["x_bar_m"][kind])
        fp = float(nm["pilot1_pooled_fail"][kind])
        self.pc = STM.POLICY_VOID if kind in FR.VOID else STM.POLICY_CROSS
        self.t_rim = np.zeros((N_LEVELS, self.pts.shape[0]))
        self.p_c = np.zeros(N_LEVELS)
        for g in self.geo:
            L = g["level"]
            g["r_rim"] = g["r_haz"] - rim_offset
            if not g["r_haz"] - STM.L_REACH_M <= g["r_rim"] < g["R"]:
                raise ValueError(f"{kind} L{L}: r_rim {g['r_rim']} outside [r_haz - L_REACH, R)")
            self.t_rim[L] = first_reach(self.pts, g["r_rim"], self.dt)
            g["P_reach"] = float(np.mean(self.t_rim[L] <= FR.T_EP))
            g["F_total_model"] = float(min(1.0, max(self.flat, self.flat + (fp - self.flat) * (g["x_m"] - x0)
                                                    / (xb - x0))))
            self.p_c[L] = min(1.0, (g["F_total_model"] - self.flat) / ((1.0 - self.flat) * max(g["P_reach"], 1e-12)))
            g["p_rim_given_reach"] = float(self.p_c[L])
            g["F_total_realised"] = float(self.flat + (1.0 - self.flat) * g["P_reach"] * self.p_c[L])
        self.R = np.array([g["R"] for g in self.geo])
        self.rh = np.array([g["r_haz"] for g in self.geo])

    def episodes(self, rng, lv, horizon):
        """``(up, down, dur_s, failed, rim)`` for one episode per env at levels ``lv`` with horizons ``horizon`` (s)."""
        import torch  # noqa: PLC0415

        n = len(lv)
        idx = rng.integers(0, self.pts.shape[0], n)
        u, v, qd = rng.uniform(0, 1, n), rng.uniform(0, 1, n), rng.uniform(0, 1, n)
        tf = self.tf[idx]
        tr = self.t_rim[lv, idx]
        flat = (u < self.flat) & (tf < horizon)
        rim = (u >= self.flat) & (v < self.p_c[lv]) & (tr < horizon)
        failed = flat | rim
        t_end = np.where(flat, tf, np.where(rim, tr, horizon))
        t_end = np.maximum(t_end, self.dt)
        R, rh = self.R[lv], self.rh[lv]
        crossed = rmax_until(self.pts, idx, t_end) * FR.RHO >= R
        act = cmd_dist_until(self.sp, idx, t_end) >= FR.MIN_CMD
        r_end = np.hypot(*pos_at(self.pts, idx, t_end).T) * FR.RHO
        cmd = np.where(act, 2.0, 0.5)
        track = np.where(qd < self.q, 0.9, 0.5) * cmd
        T = lambda a, dt=torch.float64: torch.as_tensor(a, dtype=dt)  # noqa: E731
        up, down = self.STM.promotion_site_rule("loc", T(track), T(cmd), T(failed, torch.bool), T(crossed, torch.bool),
                                                torch.zeros(n, dtype=torch.bool),
                                                torch.full((n,), self.pc, dtype=torch.long), T(r_end), T(rh), 0.7,
                                                0.4, FR.MIN_CMD)
        return up.numpy(), down.numpy(), t_end, failed, rim


def level_tables(col, rng, n=200_000):
    """Per level, the full-horizon episode outcome shares (report)."""
    out = []
    for L in range(N_LEVELS):
        up, dn, t, fl, rim = col.episodes(rng, np.full(n, L), np.full(n, FR.T_EP))
        g = dict(col.geo[L])
        g.update({"p_up": float(up.mean()), "p_down": float(dn.mean()), "vote_frac": float((up | dn).mean()),
                  "fail": float(fl.mean()), "rim_fall": float(rim.mean()),
                  "rim_falls_not_down": int((rim & ~dn).sum()), "mean_episode_s": float(t.mean())})
        out.append(g)
    return out


def chain(col, nm, n_env, reps, seed, metres):
    """``reps`` replicas of an ``n_env`` column for ``its`` iterations: per replica the T1 statistic and M's inputs."""
    rng = np.random.default_rng(seed)
    its = int(nm["its"])
    it_s = float(nm["policy_dt_s"]) * int(nm["num_steps_per_env"])
    max_steps = int(round(FR.T_EP / float(nm["policy_dt_s"])))
    n = reps * n_env
    lv = rng.integers(0, 3, n)
    hist = np.repeat(lv[:, None], LAST, 1)
    t = np.zeros(n)                                                   # its
    horizon = (max_steps - rng.integers(0, max_steps, n)) * float(nm["policy_dt_s"])
    ups, votes = np.zeros(n), np.zeros(n)
    unrecorded_rim_up = 0
    cols = np.arange(LAST)[None, :]
    while True:
        a = np.flatnonzero(t < its)
        if a.size == 0:
            break
        up, dn, dur, _fl, rim = col.episodes(rng, lv[a], horizon[a])
        unrecorded_rim_up += int((rim & ~dn).sum())
        te = t[a] + dur / it_s
        new = lv[a] + up.astype(int) - dn.astype(int)
        loop = new >= N_LEVELS
        new = np.where(loop, rng.integers(0, N_LEVELS, a.size), np.clip(new, 0, None))
        inside = te < its
        win = inside & (te >= its - VOTE_WIN)
        ups[a] += win & up
        votes[a] += win & (up | dn)
        j0 = np.clip(np.ceil(te - 1.0) - (its - LAST), 0, LAST).astype(int)
        sel = inside & (j0 < LAST)
        rows = a[sel]
        hist[rows] = np.where(cols >= j0[sel][:, None], new[sel][:, None], hist[rows])
        lv[a] = np.where(inside, new, lv[a])
        t[a] = te
        horizon[a] = FR.T_EP
    m_tab = np.asarray(metres)
    per_it_m = m_tab[hist].reshape(reps, n_env, LAST).mean(1)          # column mean per iteration
    per_it_l = hist.reshape(reps, n_env, LAST).mean(1)
    up_r, vo_r = ups.reshape(reps, n_env).sum(1), votes.reshape(reps, n_env).sum(1)
    return {"t1_m": per_it_m.mean(1), "level": per_it_l.mean(1),
            "up_share": np.where(vo_r > 0, up_r / np.maximum(vo_r, 1), np.nan), "votes": vo_r,
            "rim_falls_not_down": unrecorded_rim_up}


def summary(x):
    x = np.asarray(x, float)
    q = np.quantile(x, [0.05, 0.5, 0.95, 0.99])
    return {"mean": float(x.mean()), "sd": float(x.std(ddof=1)), "p05": float(q[0]), "p50": float(q[1]),
            "p95": float(q[2]), "p99": float(q[3]), "max": float(x.max())}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--lines", type=Path, default=LINES)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--replicas", type=int, default=None, help="override the pinned replica count (smoke only)")
    a = ap.parse_args()
    doc = json.loads(a.lines.read_text())
    nm = doc["t1"]["null_model"]
    reps = a.replicas or int(nm["replicas_per_column_size"])
    FR.STM = FR.load_stm()
    STM = FR.STM
    ST = product_ladder()
    pts, sp = FR.ghost_paths(np.random.default_rng(int(nm["pool_seeds"][0])), nm["yaw_model"])
    tf = _flat_times(nm)
    out = {"lines_file": str(a.lines), "null_model_sha256": null_model_sha(nm), "null_model": nm,
           "replicas_per_column_size": reps, "pool_N": FR.N, "kinds": {}}
    for kind in doc["t1"]["kinds"]:
        rec = {}
        for label, off in (("pinned", float(nm["rim_offset_m"])), ("sensitivity_zone_edge", float(STM.L_REACH_M))):
            col = Column(kind, nm, (pts, sp, tf), ST, STM, off)
            metres = [g["x_m"] for g in col.geo]
            tab = level_tables(col, np.random.default_rng(int(nm["chain_seed"]) + 1000))
            sizes = {}
            for n_env in nm["envs_per_column"]:
                r = chain(col, nm, int(n_env), reps, int(nm["chain_seed"]) + int(n_env), metres)
                m_ok = (r["level"] >= doc["m"]["level_min"]) & (r["up_share"] >= doc["m"]["up_share"][0]) & \
                    (r["up_share"] <= doc["m"]["up_share"][1])
                sizes[str(n_env)] = {"t1_last100_mean_m": summary(r["t1_m"]),
                                     "last100_mean_level": summary(r["level"]),
                                     "up_share_last300": summary(r["up_share"][np.isfinite(r["up_share"])]),
                                     "votes_last300": summary(r["votes"]),
                                     "share_meeting_plan_line": float(np.mean(r["t1_m"] >= doc["t1"]["line_m"][kind])),
                                     "share_meeting_M": float(np.mean(m_ok)),
                                     "rim_falls_not_down": r["rim_falls_not_down"]}
                print(kind, label, n_env, json.dumps({k: sizes[str(n_env)]["t1_last100_mean_m"][k]
                                                      for k in ("mean", "p50", "p95")}), flush=True)
            p95 = max(s["t1_last100_mean_m"]["p95"] for s in sizes.values())
            rec[label] = {"rim_offset_m": off, "levels": tab, "column_sizes": sizes, "p95_m": p95}
        rec["null_p95_m"] = rec["pinned"]["p95_m"]
        out["kinds"][kind] = rec
    bad = [(k, lab, s) for k, r in out["kinds"].items() for lab in ("pinned", "sensitivity_zone_edge")
           for s, v in r[lab]["column_sizes"].items() if v["rim_falls_not_down"]] + \
        [(k, lab, g["level"]) for k, r in out["kinds"].items() for lab in ("pinned", "sensitivity_zone_edge")
         for g in r[lab]["levels"] if g["rim_falls_not_down"]]
    out["rim_falls_all_vote_down"] = not bad
    out["null_p95_m"] = {k: round(r["null_p95_m"], 6) for k, r in out["kinds"].items()}
    print("T1_NULL_REPLAY p95", json.dumps(out["null_p95_m"]), "rim falls all down", out["rim_falls_all_vote_down"],
          flush=True)
    a.out.write_text(json.dumps(out, indent=1))


def _flat_times(nm):
    """The flat-fall times U(0, 40 s) per pool episode: fstar_rules.precompute's own ``tf`` draw (its second draw on
    the pool's episode rng; ``u`` and ``qd`` are redrawn per chain episode here)."""
    rng = np.random.default_rng(int(nm["pool_seeds"][1]))
    rng.uniform(0, 1, FR.N)
    return rng.uniform(0, FR.T_EP, FR.N)


if __name__ == "__main__":
    main()
