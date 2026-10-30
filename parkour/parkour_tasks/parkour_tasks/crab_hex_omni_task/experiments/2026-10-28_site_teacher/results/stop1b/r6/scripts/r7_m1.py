"""PLAN_rev1 R7, M1 re-sort estimate (CPU only; no Kit, no GPU, no product-code import beyond the path-loaded
``site_task_math`` / ``site_terrains`` literals the replan replays already use).

Question. p3a and p3b start every env at a terrain level drawn from U{0..max_init} (``payload.training``
``KRABBY_MAX_INIT_TERRAIN_LEVEL: '9'`` in ``chain/pipeline_site.yaml``; ``pipeline.Spec.overlay`` adds it to the
``overlay_from`` stages only, and ``terrain_importer._compute_env_origins_curriculum`` draws
``randint(0, max_init + 1)``). Envs above their competence fall and demote (``omni_parkour_event._resample_command``:
level += up - down, >= 10 -> U{0..9}, clip 0; the vote is ``site_task_math.promotion_site_rule("loc", ...)``). Does
that transient bring the LIVE collapse rule (``live_watch.judge_collapse``: after +300, rolling-200
``Episode_Termination/crab_failure`` > 0.6 or rolling-200 ``Train/mean_episode_length`` < 0.5 x the source stage's
last-200 mean) within PLAN_rev1 R7's 0.2 margin?

Which geometry. p3a / p3b are ``overlay_from: p2a`` (the SITE stage): their overlay is the site stage's verbatim
(``KRABBY_FLAT_TERRAIN_GEOM: site``, default 20-column site mix, B4 ladder, rule loc) plus the payload keys. So the
SITE fall table applies, not F19's field / ring geometry (F19's own p3a / p3b ran F19's p2a field overlay with
max_init 2; they are read here as the empirical M1 = 2, payload-only reference).

Model (a Markov re-sort, one replica = the 256-env, 20-column population of one stage process):
* columns: ``omni_terrain_knobs.DEFAULT_SITE_MIX`` (flat 4, field_sparse 2, field_dense 2, pits 2, one each of the
  other ten kinds), envs assigned ``floor(i / (256 / 20))`` (terrain_importer), classes ``site_raster.SITE_KIND_POLICY``;
* episodes: ``fstar_rules`` ghost paths (facing yaw, rho 0.8, 4 x 10-s segments, the command pool, N 200 000) and the
  pinned T1-null vote inputs (cmd 2 m / 0.5 m, track 0.9 / 0.5 x cmd at q 0.85), exactly as ``t1_null_replay.py``;
* falls: CROSS / VOID kinds -- a hazard-independent fall at U(0, 40 s) with the condition's flat rate ``f``, else a
  localised rim fall (first reach of ``r_haz - 0.2 m``, the pinned null's offset) with conditional probability
  ``p_c(kind, level)``; a non-fallen episode that geometrically crosses counts as crossed with probability
  ``xc(kind, level)`` (eval rows at d 0.6-1 cross ~0: T* X = 0.00 on every kind but ramps). LEGACY (flat, fields) and
  BLOCKER kinds: one fall at U(0, 40 s) with total rate ``F(kind, level)``;
* first episode horizon 40 s - U{0..1999} steps (``init_at_random_ep_len``); ``Episode_Termination/crab_failure`` =
  the mean over ALL envs of "the env's last finished episode ended on crab_failure" (IsaacLab
  ``TerminationManager.reset``: ``_last_episode_dones.mean``; zero until an env finishes once);
  ``Train/mean_episode_length`` = the mean of the last 100 finished episode lengths in steps (rsl_rl lenbuffer; the
  first episode counts steps since the runner start);
* the LIVE rule exactly as ``live_watch.judge_collapse`` (rolling-200 over the stage's own logged points), read at
  EVERY iteration in [300, its) (a superset of the 120-s polls).

Fall tables (per kind, by level 0-9; d_site = L / 9; B4 ladder):
* high anchor (levels >= 6, d >= 0.667): ``results/replan/promo_replay.json`` T* (SITE6_tstar) site rows at d 0.6-1,
  ``failed`` as p_c and ``crossed / (1 - failed)`` as xc (pilot-1 rows exist for trench / ledge_down only: 1.00 both);
* mid anchor (trench / ledge_down only): the U2 low-band rows of ``results/stop1b/stop1b_read.json`` (d 0-0.3 at
  L 1.35, d 0.3-0.6 at L 4.05; ``a`` = pilot-2, ``b`` = T*);
* low anchor: training telemetry at the column's mean level -- table ``pilot2`` (and ``pilot2_late``,
  ``pilot2_early``): pilot-2's zero-filled count tags (``site_cnt_failed / site_cnt_end``, readout's count = logged x
  24) and ``site_level`` over a window; table ``tstar``: T*'s own U2 rows for trench / ledge_down and pilot-1's
  training (T* + 2000 site its; old ladder, its level mapped to the B4 level of equal primary metres) for the rest.
  ``p_c = (F_obs - f_obs) / ((1 - f_obs) P_reach)``, f_obs the same window's flat-column fail rate;
* between anchors linear in L, constant outside; LEGACY fields linear from f at L 0 through the observed excess at
  L_obs (clip 0.9), flat columns and blockers level-independent (f + observed excess).

Conditions (hazard-independent rate ``f`` per stage). Payload deltas are F19's own ``crab_failure_flat`` tails (p3a
- p2a, p3b - p2a). ``main``: p3b = pilot-2's measured flat-column rate (payload 0-180, the p3b condition), p3a = that
- (delta_3b - delta_3a), the site-stage source = that - delta_3b. ``src_0.227`` / ``src_0.34``: the site stage's own
rate at the pinned null flat share / at the B5 early-read line (the worst a site stage can carry without a stop and
ask), the payload deltas on top.

Sensitivities: tables (pilot2 / pilot2_early / pilot2_late / tstar), conditions, ``deloc`` (every hazard fall at a
uniform time, so a fall votes down only if the root ended inside the vote zone: the slowest demotion), and a scan of
M1 in {2, 3, 5, 7, 9} for the main case. Reference rows: F19's p3a / p3b (M1 = 2 on the field) and pilot-1 / pilot-2
(M1 = 2 on the site) its 300-500 read with ``live_watch``'s own judge; a model replica of pilot-2 for calibration.

Writes ``../r7_m1.json``.

    python -B r7_m1.py [--replicas N] [--its N] [--out PATH]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CAMP = HERE.parents[3]                                                 # 2026-10-28_site_teacher
EXPS = CAMP.parent
REPLAN = CAMP / "results" / "replan" / "scripts"
sys.path.insert(0, str(REPLAN))
import fstar_rules as FR  # noqa: E402
import t1_null_replay as TN  # noqa: E402

OUT = HERE.parent / "r7_m1.json"
SPEC = CAMP / "chain" / "pipeline_site.yaml"
LINES = CAMP / "pilot2_lines.json"
PROMO = CAMP / "results" / "replan" / "promo_replay.json"
STOP1B = CAMP / "results" / "stop1b" / "stop1b_read.json"
LIVE_WATCH = EXPS / "tools" / "pipeline" / "live_watch.py"
WT = Path("/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/logs/rsl_rl")
MAIN = Path("/home/nickmagus/krabby/krabby-research/parkour/logs/rsl_rl")
RUNS = {
    "pilot1": WT / "crab_hex_omni_teacher" / "2026-10-29_03-14-29_SITE7_pilot",
    "pilot2": WT / "crab_hex_omni_teacher" / "2026-10-29_21-14-18_SITE7b_pilot2",
    # F19's own chain (2026-10-16_task4_pipeline/F19/pipeline_state.json stages.*.run_dir)
    "f19_p2a": MAIN / "crab_hex_omni_teacher" / "2026-10-21_23-06-12_seed19_X06_p2a_A15pB",
    "f19_p3a": MAIN / "crab_hex_omni_teacher" / "2026-10-22_03-27-53_seed19_X07_p3a_A15pB",
    "f19_p3b": MAIN / "crab_hex_omni_teacher" / "2026-10-22_11-14-00_seed19_X08_p3b_A15pB",
}
PRE = "Metrics/base_parkour/"
T_EPLEN = "Train/mean_episode_length"
T_CRAB = "Episode_Termination/crab_failure"
T_FLAT = PRE + "crab_failure_flat"

# site mix (omni_terrain_knobs.DEFAULT_SITE_MIX, site_raster.SITE_KINDS / SITE_KIND_POLICY order)
MIX = (("flat", 4), ("field_sparse", 2), ("field_dense", 2), ("pits", 2), ("trench", 1), ("ledge_down", 1),
       ("ledge_up", 1), ("terraces", 1), ("snags", 1), ("straddle", 1), ("chests", 1), ("walls", 1), ("rubble", 1),
       ("ramps", 1))
POLICY = {"flat": 0, "field_sparse": 0, "field_dense": 0, "pits": 2, "trench": 2, "ledge_down": 1, "ledge_up": 1,
          "terraces": 1, "snags": 1, "straddle": 1, "chests": 3, "walls": 3, "rubble": 1, "ramps": 1}
HAZ = tuple(k for k, c in POLICY.items() if c in (1, 2))
FIELDS = ("field_sparse", "field_dense")
BLOCKERS = ("chests", "walls")
N_ENVS, N_LEVELS, DT, NSTEPS = 256, 10, 0.02, 24
IT_S = DT * NSTEPS
MAX_STEPS = int(round(FR.T_EP / DT))
HI_L, L_LOW_BAND, L_MID_BAND = 6, 1.35, 4.05          # d 0.6-1 -> levels >= 6; U2 band centres d 0.15 / 0.45
RIM_OFFSET = 0.2


# ----------------------------------------------------------------------------------------------- inputs
def tf_series(run_dir: Path, tags=None, prefix=None) -> dict:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator  # noqa: PLC0415

    out = {}
    for f in sorted(Path(run_dir).glob("events.out.tfevents.*")):
        ea = EventAccumulator(str(f), size_guidance={"scalars": 0})
        ea.Reload()
        for t in ea.Tags().get("scalars", []):
            if (tags is not None and t in tags) or (prefix is not None and t.startswith(prefix)):
                ev = ea.Scalars(t)
                s, v = out.setdefault(t, ([], []))
                s += [int(e.step) for e in ev]
                v += [float(e.value) for e in ev]
    res = {}
    for t, (s, v) in out.items():
        s, v = np.asarray(s), np.asarray(v, float)
        o = np.argsort(s, kind="stable")
        res[t] = (s[o], v[o])
    return res


def load_live_watch():
    import importlib.util  # noqa: PLC0415

    spec = importlib.util.spec_from_file_location("r7_live_watch", str(LIVE_WATCH))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def spec_values() -> dict:
    import yaml  # noqa: PLC0415

    d = yaml.safe_load(SPEC.read_text())
    st = {s["id"]: s for s in d["stages"]}
    return {"spec": str(SPEC), "spec_sha256": hashlib.sha256(SPEC.read_bytes()).hexdigest(),
            "collapse": d["live"]["collapse"], "max_init": int(d["payload"]["training"]["KRABBY_MAX_INIT_TERRAIN_LEVEL"]),
            "p3a": {k: st["p3a"][k] for k in ("resume", "overlay_from", "payload_kg", "iters")},
            "p3b": {k: st["p3b"][k] for k in ("resume", "overlay_from", "payload_kg", "iters")},
            "site_geom": st["p2a"]["overlay"]["KRABBY_FLAT_TERRAIN_GEOM"],
            "site_mix_key_set": "KRABBY_SITE_MIX" in st["p2a"]["overlay"],
            "site_ladder": st["p2a"]["overlay"].get("KRABBY_SITE_LADDER"),
            "promote_rule": st["p2a"]["overlay"].get("KRABBY_SITE_PROMOTE_RULE"),
            "n_p": d.get("N_p") or d.get("n_p")}


def pilot2_window(sc: dict, lo: int, hi: int) -> dict:
    """Per kind over relative its [lo, hi): fail = failed / end counts (count = logged x 24), mean level."""
    first = min(int(s.min()) for s, _ in sc.values())
    out = {}
    for k, _n in MIX:
        def cnt(stem):
            s, v = sc[PRE + f"site_cnt_{stem}/{k}"]
            m = (s - first >= lo) & (s - first < hi)
            return float(v[m].sum()) * NSTEPS
        s, v = sc[PRE + f"site_level/{k}"]
        m = (s - first >= lo) & (s - first < hi)
        e, f = cnt("end"), cnt("failed")
        out[k] = {"ends": round(e), "failed": round(f), "F": f / e if e else float("nan"), "L": float(v[m].mean())}
    return out


def pilot1_table(sc: dict, ST: dict) -> dict:
    """Pilot-1 (old ladder, old rule): the ring ``site_fail_frac`` at the run end (the ring holds the whole run for a
    one-column kind: ~400 episodes < 1024) and the whole-run mean level, mapped to the B4 level of equal metres."""
    out = {}
    for k, _n in MIX:
        _s, v = sc[PRE + f"site_fail_frac/{k}"]
        _s2, lv = sc[PRE + f"site_level/{k}"]
        L_old = float(lv.mean())
        L_b4 = L_old
        if k in ST["PRIMARY_PARAM"]:
            x = float(ST["primary_metres"](k, L_old / 9, None))
            grid = np.linspace(0, 9, 901)
            xs = np.array([float(ST["primary_metres"](k, g / 9, "b4")) for g in grid])
            L_b4 = float(np.interp(x, xs, grid))
        out[k] = {"F": float(v[-1]), "L_old": L_old, "L": L_b4}
    return out


def tstar_high(promo: dict) -> dict:
    """T*'s d 0.6-1 site rows pooled per kind (both _omni and _omni_flat rows): failed and crossed shares."""
    acc = {}
    for key, v in promo.items():
        if not key.startswith("SITE6_tstar/"):
            continue
        for k, r in v["kinds"].items():
            f = r["facts"]
            a = acc.setdefault(k, [0, 0.0, 0.0])
            a[0] += f["n"]
            a[1] += f["failed"] * f["n"]
            a[2] += f["crossed"] * f["n"]
    out = {}
    for k, (n, fl, cr) in acc.items():
        F, X = fl / n, cr / n
        out[k] = {"n": n, "F": F, "X": X, "xc": (X / (1 - F)) if F < 1 else 0.0}
    return out


def lowband(stop1b: dict) -> dict:
    sc = stop1b["report"]["lowband"]["scenarios"]
    out = {}
    for name, v in sc.items():
        kind = name.split("_d0")[0].replace("site_", "")
        band = "low" if "_d00_03" in name else "mid"
        n = v["completion"]["n"]
        out.setdefault(kind, {})[band] = {"pilot2": v["fall_time_s"]["a_falls"] / n, "tstar": v["fall_time_s"]["b_falls"] / n,
                                          "n": n, "fall_time_s": {"pilot2": v["fall_time_s"]["a_mean"],
                                                                  "tstar": v["fall_time_s"]["b_mean"]}}
    return out


# ----------------------------------------------------------------------------------------------- the model
class World:
    """Per kind, per level: geometry, rim times on the pool, P_reach."""

    def __init__(self, STM, ST, pool):
        self.STM, self.ST = STM, ST
        self.pts, self.sp, self.tf = pool
        self.R = {}
        self.rh = {}
        self.t_rim = {}
        self.P_reach = {}
        cache = {}
        for k in HAZ:
            Rs, rhs, trs, prs = [], [], [], []
            for L in range(N_LEVELS):
                if k == "trench":
                    R = ST["TRENCH_R_M"] + 0.5 * float(ST["ladder_value"]("trench", "width_m", L / 9, "b4")) + 0.5
                else:
                    R = FR.KINDS[k][0]
                rh = float(STM.hazard_inner_radius(k, R))
                key = round(rh - RIM_OFFSET, 9)
                if key not in cache:
                    cache[key] = TN.first_reach(self.pts, rh - RIM_OFFSET, DT)
                Rs.append(R)
                rhs.append(rh)
                trs.append(cache[key])
                prs.append(float(np.mean(cache[key] <= FR.T_EP)))
            self.R[k], self.rh[k] = np.array(Rs), np.array(rhs)
            self.t_rim[k] = np.stack(trs)
            self.P_reach[k] = np.array(prs)


def interp_levels(points: list) -> np.ndarray:
    """Piecewise-linear in L through ``[(L, value), ...]``, constant outside."""
    pts = sorted(points)
    xs = np.array([p[0] for p in pts], float)
    ys = np.array([p[1] for p in pts], float)
    return np.interp(np.arange(N_LEVELS, dtype=float), xs, ys)


def build_table(name: str, low: dict, f_obs: float, hi: dict, lb: dict, world: World, who_lb: str) -> dict:
    """Per kind: ``p_c`` + ``xc`` (CROSS / VOID) or ``excess`` (LEGACY / BLOCKER: total = f + excess(L))."""
    tab = {"name": name, "f_obs": f_obs, "kinds": {}}
    for k, _n in MIX:
        lo = low[k]
        cls = POLICY[k]
        if cls in (1, 2):
            pr = float(np.interp(lo["L"], np.arange(N_LEVELS), world.P_reach[k]))
            pc_lo = float(np.clip((lo["F"] - f_obs) / ((1 - f_obs) * max(pr, 1e-9)), 0.0, 1.0))
            pts = [(lo["L"], pc_lo)]
            src = [f"low: F {lo['F']:.3f} at L {lo['L']:.2f} -> p_c {pc_lo:.3f}"]
            if k in lb:
                if who_lb == "tstar":            # T*'s own U2 rows replace the training anchor at the low end
                    pts = [(L_LOW_BAND, lb[k]["low"][who_lb])]
                    src = [f"low: U2 d0-0.3 {who_lb} F {lb[k]['low'][who_lb]:.2f} at L {L_LOW_BAND}"]
                pts.append((L_MID_BAND, lb[k]["mid"][who_lb]))
                src.append(f"mid: U2 d0.3-0.6 {who_lb} F {lb[k]['mid'][who_lb]:.2f} at L {L_MID_BAND}")
            h = hi[k]
            pts.append((HI_L, h["F"]))
            src.append(f"high: T* d0.6-1 F {h['F']:.3f} (n {h['n']}) at L >= {HI_L}")
            pc = interp_levels(pts)
            xc = interp_levels([(max(lo["L"], 0.0), 1.0), (HI_L, h["xc"])])
            tab["kinds"][k] = {"class": cls, "p_c": pc.tolist(), "xc": xc.tolist(), "P_reach": world.P_reach[k].tolist(),
                               "sources": src}
        else:
            ex = max(lo["F"] - f_obs, 0.0)
            if k in FIELDS:
                L0 = max(lo["L"], 0.5)
                exc = np.clip(ex * np.arange(N_LEVELS) / L0, 0.0, 0.9)
                src = f"field: excess {ex:.3f} at L {lo['L']:.2f}, linear through 0 at L 0"
            else:
                exc = np.full(N_LEVELS, ex)
                src = f"level-independent excess {ex:.3f} (F {lo['F']:.3f} at L {lo['L']:.2f})"
            tab["kinds"][k] = {"class": cls, "excess": exc.tolist(), "sources": [src]}
    return tab


class Sim:
    def __init__(self, world: World, table: dict, f: float, deloc: bool = False):
        self.w, self.tab, self.f, self.deloc = world, table, float(f), deloc
        self.kind_of_env = []
        cols = []
        for k, n in MIX:
            cols += [k] * n
        n_cols = len(cols)
        ty = np.floor(np.arange(N_ENVS) / (N_ENVS / n_cols)).astype(int)     # terrain_importer
        self.names = [k for k, _n in MIX]
        self.env_kind = np.array([self.names.index(cols[t]) for t in ty])
        self.cls_lut = np.array([POLICY[k] for k in self.names])
        self.pc = {k: np.asarray(v["p_c"]) for k, v in table["kinds"].items() if "p_c" in v}
        self.xc = {k: np.asarray(v["xc"]) for k, v in table["kinds"].items() if "xc" in v}
        self.F = {k: np.clip(self.f + np.asarray(v["excess"]), 0, 1) for k, v in table["kinds"].items()
                  if "excess" in v}

    def episodes(self, rng, kinds, lv, horizon):
        """One episode per env: (up, down, dur_s, failed)."""
        import torch  # noqa: PLC0415

        w = self.w
        n = len(lv)
        idx = rng.integers(0, w.pts.shape[0], n)
        u, v, qd, xr = (rng.uniform(0, 1, n) for _ in range(4))
        tf = w.tf[idx]
        failed = np.zeros(n, bool)
        t_end = horizon.copy()
        R = np.full(n, np.inf)
        rh = np.full(n, np.nan)
        xc = np.ones(n)
        for ki in np.unique(kinds):
            k = self.names[ki]
            m = kinds == ki
            L = lv[m]
            if k in self.F:
                fl = (u[m] < self.F[k][L]) & (tf[m] < horizon[m])
                failed[m] = fl
                t_end[m] = np.where(fl, tf[m], horizon[m])
                continue
            pc = self.pc[k][L]
            R[m], rh[m], xc[m] = w.R[k][L], w.rh[k][L], self.xc[k][L]
            if self.deloc:          # every fall at a uniform time: F_total = f + (1 - f) P_reach p_c
                Ft = self.f + (1 - self.f) * w.P_reach[k][L] * pc
                fl = (u[m] < Ft) & (tf[m] < horizon[m])
                failed[m] = fl
                t_end[m] = np.where(fl, tf[m], horizon[m])
                continue
            tr = w.t_rim[k][L, idx[m]]
            flat = (u[m] < self.f) & (tf[m] < horizon[m])
            rim = (u[m] >= self.f) & (v[m] < pc) & (tr < horizon[m])
            failed[m] = flat | rim
            t_end[m] = np.where(flat, tf[m], np.where(rim, tr, horizon[m]))
        t_end = np.maximum(t_end, DT)
        crossed = (TN.rmax_until(w.pts, idx, t_end) * FR.RHO >= R) & (xr < xc)
        act = TN.cmd_dist_until(w.sp, idx, t_end) >= FR.MIN_CMD
        r_end = np.hypot(*TN.pos_at(w.pts, idx, t_end).T) * FR.RHO
        cmd = np.where(act, 2.0, 0.5)
        track = np.where(qd < 0.85, 0.9, 0.5) * cmd
        cls = self.cls_lut[kinds]
        T = lambda a, dt=torch.float64: torch.as_tensor(a, dtype=dt)  # noqa: E731
        up, down = w.STM.promotion_site_rule("loc", T(track), T(cmd), T(failed, torch.bool), T(crossed, torch.bool),
                                             torch.zeros(n, dtype=torch.bool), T(cls, torch.long), T(r_end), T(rh),
                                             0.7, 0.4, FR.MIN_CMD)
        return up.numpy(), down.numpy(), t_end, failed

    def run(self, rng, reps: int, its: int, max_init: int, first_random: bool = True) -> dict:
        """``reps`` replicas of the 256-env stage process for ``its`` iterations from U{0..max_init}: the logged
        crab_failure and mean_episode_length series per replica (relative iterations 0..its-1) + level trace."""
        n = reps * N_ENVS
        kinds = np.tile(self.env_kind, reps)
        lv = rng.integers(0, max_init + 1, n)
        t = np.zeros(n)
        horizon = ((MAX_STEPS - rng.integers(0, MAX_STEPS, n)) if first_random else np.full(n, MAX_STEPS)) * DT
        ev_env, ev_t, ev_fail, ev_len, ev_lv = [], [], [], [], []
        lv_trace = np.zeros((its // 50 + 1, len(MIX)))
        mark = 0
        while True:
            a = np.flatnonzero(t < its)
            if a.size == 0:
                break
            up, dn, dur, fl = self.episodes(rng, kinds[a], lv[a], horizon[a])
            te = t[a] + dur / IT_S
            ev_env.append(a)
            ev_t.append(te)
            ev_fail.append(fl)
            ev_len.append(np.round(dur / DT))
            ev_lv.append(lv[a])
            new = lv[a] + up.astype(int) - dn.astype(int)
            new = np.where(new >= N_LEVELS, rng.integers(0, N_LEVELS, a.size), np.clip(new, 0, None))
            lv[a] = new
            t[a] = te
            horizon[a] = FR.T_EP
            while mark * 50 <= its and np.all(t >= mark * 50):        # coarse level trace (all envs past it)
                lv_trace[mark] = [lv[kinds == i].mean() for i in range(len(MIX))]
                mark += 1
        env = np.concatenate(ev_env)
        te = np.concatenate(ev_t)
        fl = np.concatenate(ev_fail).astype(float)
        ln = np.concatenate(ev_len)
        keep = te < its
        env, te, fl, ln = env[keep], te[keep], fl[keep], ln[keep]
        rep = env // N_ENVS
        k_it = np.floor(te).astype(int)
        # crab_failure: env-weighted last-episode state; the delta of each env's state at its episode ends
        o = np.lexsort((te, env))
        env_o, fl_o = env[o], fl[o]
        prev = np.concatenate([[0.0], fl_o[:-1]])
        prev[np.r_[True, env_o[1:] != env_o[:-1]]] = 0.0
        delta = np.zeros((reps, its))
        np.add.at(delta, (rep[o], k_it[o]), fl_o - prev)
        crab = np.cumsum(delta, axis=1) / N_ENVS
        # mean_episode_length: the last 100 finished episodes of the replica (rsl_rl lenbuffer)
        eplen = np.full((reps, its), np.nan)
        for r in range(reps):
            m = rep == r
            tr, lr = te[m], ln[m]
            oo = np.argsort(tr, kind="stable")
            tr, lr = tr[oo], lr[oo]
            c = np.concatenate([[0.0], np.cumsum(lr)])
            j = np.searchsorted(tr, np.arange(its) + 1.0, side="left")       # events with te < k + 1
            lo = np.maximum(j - 100, 0)
            cnt = j - lo
            with np.errstate(invalid="ignore", divide="ignore"):
                eplen[r] = np.where(cnt > 0, (c[j] - c[lo]) / np.maximum(cnt, 1), np.nan)
        return {"crab": crab, "eplen": eplen, "lv_trace": lv_trace[:mark]}


def rolling(x: np.ndarray, n: int = 200) -> np.ndarray:
    """live_watch.roll_mean at every relative iteration k (mean of points max(0, k-n+1)..k; NaN points skipped)."""
    out = np.full_like(x, np.nan)
    for r in range(x.shape[0]):
        v = x[r]
        ok = ~np.isnan(v)
        c = np.concatenate([[0.0], np.cumsum(np.where(ok, v, 0.0))])
        cn = np.concatenate([[0], np.cumsum(ok)])
        k = np.arange(len(v))
        lo = np.maximum(k - n + 1, 0)
        cnt = cn[k + 1] - cn[lo]
        out[r] = np.where(cnt > 0, (c[k + 1] - c[lo]) / np.maximum(cnt, 1), np.nan)
    return out


def q(x):
    x = np.asarray(x, float)
    return {"mean": round(float(np.nanmean(x)), 4), "p05": round(float(np.nanquantile(x, 0.05)), 4),
            "p50": round(float(np.nanquantile(x, 0.5)), 4), "p95": round(float(np.nanquantile(x, 0.95)), 4),
            "max": round(float(np.nanmax(x)), 4), "min": round(float(np.nanmin(x)), 4)}


def stage_read(res: dict, src_tail: np.ndarray, collapse: dict, margin: float) -> dict:
    """The LIVE rule's two statistics over [after, after + 200] and [after, its): rolling crab_failure (max) and the
    rolling episode-length ratio to the replica's source tail (min)."""
    after, roll = int(collapse["after"]), int(collapse["roll"])
    cr = rolling(res["crab"], roll)
    ln = rolling(res["eplen"], roll)
    ratio = ln / src_tail[:, None]
    its = cr.shape[1]
    w1 = slice(after, min(after + 200 + 1, its))
    w2 = slice(after, its)
    cf_line, ep_line = float(collapse["crab_failure_max"]), float(collapse["ep_len_frac"])
    out = {
        "crab_roll_max_300_500": q(np.nanmax(cr[:, w1], axis=1)),
        "crab_roll_at_300": q(cr[:, after]),
        "crab_roll_at_500": q(cr[:, min(after + 200, its - 1)]),
        "crab_roll_max_300_end": q(np.nanmax(cr[:, w2], axis=1)),
        "ratio_roll_min_300_500": q(np.nanmin(ratio[:, w1], axis=1)),
        "ratio_roll_at_300": q(ratio[:, after]),
        "ratio_roll_min_300_end": q(np.nanmin(ratio[:, w2], axis=1)),
        "eplen_roll_at_300": q(ln[:, after]),
        "crab_raw_its": {f"{a}-{b}": round(float(np.nanmean(res["crab"][:, a:b])), 4)
                         for a, b in ((0, 50), (50, 100), (100, 200), (200, 300), (300, 500), (500, 1000),
                                      (1000, its))},
        "eplen_raw_its": {f"{a}-{b}": round(float(np.nanmean(res["eplen"][:, a:b])), 1)
                          for a, b in ((0, 50), (50, 100), (100, 200), (200, 300), (300, 500), (500, 1000),
                                       (1000, its))},
        "tail200_crab": round(float(np.nanmean(res["crab"][:, -200:])), 4),
        "tail200_eplen": round(float(np.nanmean(res["eplen"][:, -200:])), 1),
        "live_kill_share_any_poll": round(float(np.mean((np.nanmax(cr[:, w2], axis=1) > cf_line)
                                                        | (np.nanmin(ratio[:, w2], axis=1) < ep_line))), 4),
    }
    out["margin_crab"] = round(cf_line - out["crab_roll_max_300_500"]["p95"], 4)
    out["margin_ratio"] = round(out["ratio_roll_min_300_500"]["p05"] - ep_line, 4)
    out["within_margin"] = bool(out["margin_crab"] <= margin or out["margin_ratio"] <= margin)
    # the earliest `after` that would keep EVERY later read 0.2 clear (p95 crab / p05 ratio across replicas)
    cr95 = np.nanquantile(cr, 0.95, axis=0)
    ra05 = np.nanquantile(ratio, 0.05, axis=0)

    def first_clear(bad):
        bad = bad.copy()
        bad[:100] = True                                          # not every env has finished one episode yet
        last = int(np.flatnonzero(bad).max())
        return last + 1 if last + 1 < its else None

    out["after_clear_crab"] = first_clear(cr95 >= cf_line - margin)
    out["after_clear_ratio"] = first_clear(ra05 <= ep_line + margin)
    out["after_clear_of_margin"] = first_clear((cr95 >= cf_line - margin) | (ra05 <= ep_line + margin))
    out["crab_roll_p95_by_it"] = {str(k): round(float(cr95[k]), 4) for k in range(100, its, 50)}
    out["ratio_roll_p05_by_it"] = {str(k): round(float(ra05[k]), 4) for k in range(100, its, 50)}
    out["level_trace_every_50"] = {k: [round(float(x), 2) for x in res["lv_trace"][:, i]]
                                   for i, (k, _n) in enumerate(MIX)}
    return out


# ----------------------------------------------------------------------------------------------- empirical rows
def empirical(LW, series: dict, collapse: dict) -> dict:
    """F19 p3a / p3b (M1 = 2, field geometry) and pilot-1 / pilot-2 (M1 = 2, site geometry, T* warm start) read with
    live_watch's own judge over their its 300-500 (every iteration as a poll)."""
    out = {}
    pairs = (("f19_p3a", "f19_p2a"), ("f19_p3b", "f19_p3a"), ("pilot1", "f19_p3b"), ("pilot2", "f19_p3b"))
    for run, src in pairs:
        ser = {t: list(zip(*series[run][t])) for t in (T_EPLEN, T_CRAB)}
        ser = {t: [(int(s), float(v)) for s, v in pts] for t, pts in ser.items()}
        sser = {T_EPLEN: [(int(s), float(v)) for s, v in zip(*series[src][T_EPLEN])]}
        first = LW.first_step(ser)
        tail = LW.tail_mean(sser[T_EPLEN])
        crs, rts, reads = [], [], []
        for k in range(first + int(collapse["after"]), first + int(collapse["after"]) + 201):
            r = LW.judge_collapse(LW.cut(ser, k), first, tail, collapse)
            crs.append(r["crab_failure_roll"])
            rts.append(r["ep_len_roll"] / tail)
            reads.append(r["rc"])
        s_f, v_f = series[run].get(T_FLAT, (np.array([]), np.array([])))
        out[run] = {"source": src, "source_tail_eplen": round(tail, 1),
                    "crab_roll_max_300_500": round(max(crs), 4), "crab_roll_at_300": round(crs[0], 4),
                    "ratio_roll_min_300_500": round(min(rts), 4), "ratio_roll_at_300": round(rts[0], 4),
                    "kill_polls": int(sum(1 for x in reads if x == LW.RC_KILL)),
                    "crab_failure_flat_tail200": round(float(v_f[-200:].mean()), 4) if len(v_f) else None,
                    "crab_tail200": round(float(series[run][T_CRAB][1][-200:].mean()), 4),
                    "eplen_tail200": round(float(series[run][T_EPLEN][1][-200:].mean()), 1)}
    return out


# ----------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--replicas", type=int, default=100)
    ap.add_argument("--its", type=int, default=3000)
    ap.add_argument("--src-its", type=int, default=2500)
    ap.add_argument("--seed", type=int, default=20261030)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    t0 = time.time()
    LW = load_live_watch()
    sv = spec_values()
    collapse = {**LW.DEFAULTS["collapse"], **sv["collapse"]}
    margin = 0.2
    lines = json.loads(LINES.read_text())
    nm = lines["t1"]["null_model"]

    # ---- inputs
    series = {r: tf_series(p, tags={T_EPLEN, T_CRAB, T_FLAT}) for r, p in RUNS.items()}
    p2sc = tf_series(RUNS["pilot2"], prefix=PRE + "site_")
    p1sc = tf_series(RUNS["pilot1"], prefix=PRE + "site_")
    promo = json.loads(PROMO.read_text())
    stop1b = json.loads(STOP1B.read_text())
    STM = FR.load_stm()
    FR.STM = STM
    ST = TN.product_ladder()
    pts, sp = FR.ghost_paths(np.random.default_rng(int(nm["pool_seeds"][0])), nm["yaw_model"])
    tf = TN._flat_times(nm)
    world = World(STM, ST, (pts, sp, tf))
    hi = tstar_high(promo)
    lb = lowband(stop1b)
    win = {"pilot2": (0, 2000), "pilot2_early": (0, 500), "pilot2_late": (1500, 2000)}
    lows = {name: pilot2_window(p2sc, *w) for name, w in win.items()}
    p1 = pilot1_table(p1sc, ST)
    tables = {}
    for name in win:
        tables[name] = build_table(name, lows[name], lows[name]["flat"]["F"], hi, lb, world, "pilot2")
    tables["tstar"] = build_table("tstar", p1, p1["flat"]["F"], hi, lb, world, "tstar")

    emp = empirical(LW, series, collapse)
    f19_flat = {s: emp[s]["crab_failure_flat_tail200"] for s in ("f19_p3a", "f19_p3b")}
    p2a_flat = float(series["f19_p2a"][T_FLAT][1][-200:].mean())
    d3a, d3b = f19_flat["f19_p3a"] - p2a_flat, f19_flat["f19_p3b"] - p2a_flat
    f_p3b_main = lows["pilot2"]["flat"]["F"]
    # the payload START transient: F19's crab_failure_flat over p3a / p3b its 300-500 instead of their tails
    def win_mean(run, lo, hi):
        s_, v_ = series[run][T_FLAT]
        m_ = (s_ - s_.min() >= lo) & (s_ - s_.min() < hi)
        return float(v_[m_].mean())

    d3a_s, d3b_s = win_mean("f19_p3a", 300, 500) - p2a_flat, win_mean("f19_p3b", 300, 500) - p2a_flat
    conditions = {
        "main": {"src": f_p3b_main - d3b, "p3a": f_p3b_main - (d3b - d3a), "p3b": f_p3b_main},
        "main_start": {"src": f_p3b_main - d3b, "p3a": f_p3b_main - d3b + d3a_s, "p3b": f_p3b_main - d3b + d3b_s},
        "src_0.227": {"src": 0.227, "p3a": 0.227 + d3a, "p3b": 0.227 + d3b},
        "src_0.34": {"src": 0.34, "p3a": 0.34 + d3a, "p3b": 0.34 + d3b},
    }
    conditions = {k: {s: round(max(v, 0.0), 4) for s, v in c.items()} for k, c in conditions.items()}

    rng_master = np.random.default_rng(a.seed)

    def chain(table: str, cond: str, m1: int, deloc=False, reps=a.replicas) -> dict:
        c = conditions[cond]
        tab = tables[table]
        rs = np.random.default_rng(rng_master.integers(1 << 62))
        src = Sim(world, tab, c["src"], deloc).run(rs, reps, a.src_its, 2)
        src_tail = np.nanmean(src["eplen"][:, -200:], axis=1)
        r3a = Sim(world, tab, c["p3a"], deloc).run(rs, reps, a.its, m1)
        p3a_tail = np.nanmean(r3a["eplen"][:, -200:], axis=1)
        r3b = Sim(world, tab, c["p3b"], deloc).run(rs, reps, a.its, m1)
        return {"table": table, "condition": cond, "f": c, "max_init": m1, "deloc": deloc, "replicas": reps,
                "source_site_stage": {"tail200_eplen": q(src_tail),
                                      "tail200_crab": round(float(np.nanmean(src["crab"][:, -200:])), 4)},
                "p3a": stage_read(r3a, src_tail, collapse, margin),
                "p3b": stage_read(r3b, p3a_tail, collapse, margin)}

    runs = {}

    def go(key, *args, **kw):
        t1 = time.time()
        runs[key] = chain(*args, **kw)
        r = runs[key]
        print(f"{key:40s} p3a crab max300-500 p95 {r['p3a']['crab_roll_max_300_500']['p95']:.3f} ratio min p05 "
              f"{r['p3a']['ratio_roll_min_300_500']['p05']:.3f} | p3b crab {r['p3b']['crab_roll_max_300_500']['p95']:.3f}"
              f" ratio {r['p3b']['ratio_roll_min_300_500']['p05']:.3f}  ({time.time() - t1:.0f} s)", flush=True)

    scan = list(range(2, 10))
    for table in tables:
        for m1 in scan:
            go(f"{table}/main/M1={m1}", table, "main", m1)
    for table in ("pilot2", "pilot2_late", "tstar"):
        for m1 in (scan if table == "pilot2" else (2, 5, sv["max_init"])):
            go(f"{table}/main_start/M1={m1}", table, "main_start", m1)
    for cond in ("src_0.227", "src_0.34"):
        for table in ("pilot2", "pilot2_late", "tstar"):
            for m1 in (2, 5, sv["max_init"]):
                go(f"{table}/{cond}/M1={m1}", table, cond, m1)
    for table in ("pilot2", "pilot2_late"):
        for m1 in (2, 5, sv["max_init"]):
            go(f"{table}/main/M1={m1}/deloc", table, "main", m1, deloc=True)

    # ---- calibration: a model replica of pilot-2 (U{0,1,2}, its own whole-run table at its own flat rate, 2000 its)
    cal = {}
    for table in ("pilot2", "pilot2_early"):
        rs = np.random.default_rng(rng_master.integers(1 << 62))
        res = Sim(world, tables[table], lows[table]["flat"]["F"]).run(rs, a.replicas, 2000, 2)
        cr = rolling(res["crab"])
        cal[table] = {"model_crab_raw_300_500": round(float(np.nanmean(res["crab"][:, 300:500])), 4),
                      "model_crab_roll_at_500": q(cr[:, 500]),
                      "model_eplen_raw_300_500": round(float(np.nanmean(res["eplen"][:, 300:500])), 1),
                      "model_crab_raw_1500_2000": round(float(np.nanmean(res["crab"][:, 1500:2000])), 4),
                      "model_level_trace_every_50": {k: [round(float(x), 2) for x in res["lv_trace"][:, i]]
                                                     for i, (k, _n) in enumerate(MIX)}}
    s, v = series["pilot2"][T_CRAB]
    s2, v2 = series["pilot2"][T_EPLEN]
    f0 = s.min()
    cal["observed_pilot2"] = {"crab_raw_300_500": round(float(v[(s - f0 >= 300) & (s - f0 < 500)].mean()), 4),
                              "crab_raw_1500_2000": round(float(v[(s - f0 >= 1500)].mean()), 4),
                              "eplen_raw_300_500": round(float(v2[(s2 - f0 >= 300) & (s2 - f0 < 500)].mean()), 1),
                              "level_mean_its_1500_2000": {k: round(float(p2sc[PRE + f"site_level/{k}"][1][1500:].mean()), 2)
                                                           for k, _n in MIX}}

    # ---- decision (PLAN_rev1 R7): the main case at the spec's M1, the p95 crab / p05 ratio over its 300-500
    key = f"pilot2/main/M1={sv['max_init']}"
    main_r = runs[key]
    fire_main = main_r["p3a"]["within_margin"] or main_r["p3b"]["within_margin"]
    M = sv["max_init"]
    summary = {}
    for k, r in runs.items():
        b = runs.get(k.replace(f"M1={r['max_init']}", "M1=2"))
        summary[k] = {st: {"crab_p95": r[st]["crab_roll_max_300_500"]["p95"],
                           "crab_mean": r[st]["crab_roll_max_300_500"]["mean"],
                           "ratio_p05": r[st]["ratio_roll_min_300_500"]["p05"],
                           "ratio_mean": r[st]["ratio_roll_min_300_500"]["mean"],
                           "margin_crab": r[st]["margin_crab"], "margin_ratio": r[st]["margin_ratio"],
                           "within_margin": r[st]["within_margin"],
                           "m1_increment_crab_p95": (round(r[st]["crab_roll_max_300_500"]["p95"]
                                                           - b[st]["crab_roll_max_300_500"]["p95"], 4) if b else None),
                           "after_clear_crab": r[st]["after_clear_crab"]}
                      for st in ("p3a", "p3b")}
    fire_any = {k: bool(v["p3a"]["within_margin"] or v["p3b"]["within_margin"]) for k, v in summary.items()
                if k.endswith(f"M1={M}") or k.endswith(f"M1={M}/deloc")}
    fire_at_m1_2 = {k: bool(v["p3a"]["within_margin"] or v["p3b"]["within_margin"]) for k, v in summary.items()
                    if "/M1=2" in k}
    ok_caps = [m for m in scan if not (runs[f"pilot2/main/M1={m}"]["p3a"]["within_margin"]
                                       or runs[f"pilot2/main/M1={m}"]["p3b"]["within_margin"])]
    after_needed = max(x for x in (main_r["p3a"]["after_clear_crab"], main_r["p3b"]["after_clear_crab"], 300)
                       if x is not None)
    levers = {"largest_m1_clear_main": max(ok_caps) if ok_caps else None, "caps_clear_main": ok_caps,
              "after_needed_at_spec_m1_main": int(math.ceil(after_needed / 50.0) * 50),
              "after_is_global": "live.collapse.after is ONE top-level spec value, read for every resumed driver "
                                 "stage (live_watch.check -> judge_collapse(cfg.get('collapse'))); no per-stage key"}
    out = {
        "what": "PLAN_rev1 R7 M1 re-sort estimate (CPU, before the step-8 re-lock)",
        "inputs": {"spec": sv, "collapse_rule": collapse, "margin": margin,
                   "live_watch": str(LIVE_WATCH), "pilot2_lines": str(LINES),
                   "null_model_sha256": TN.null_model_sha(nm), "promo_replay": str(PROMO), "stop1b_read": str(STOP1B),
                   "runs": {k: str(v) for k, v in RUNS.items()},
                   "pool": {"N": FR.N, "yaw_model": nm["yaw_model"], "seeds": nm["pool_seeds"], "rho": FR.RHO,
                            "rim_offset_m": RIM_OFFSET, "q": 0.85},
                   "replicas": a.replicas, "its": a.its, "src_its": a.src_its, "seed": a.seed},
        "geometry_answer": {
            "p3a_p3b_overlay_from": sv["p3a"]["overlay_from"], "site_geom": sv["site_geom"],
            "mix": "default (KRABBY_SITE_MIX unset)" if not sv["site_mix_key_set"] else "spec KRABBY_SITE_MIX",
            "ladder": sv["site_ladder"], "rule": sv["promote_rule"],
            "reads": "p3a / p3b train on the SITE geometry (the site stage's overlay + payload keys); the site fall "
                     "table applies. F19's p3a / p3b (field geometry, max_init 2) are the payload-only reference"},
        "fall_inputs": {"tstar_high_d06_1": hi, "lowband_u2": lb, "pilot2_windows": lows, "pilot1_b4_mapped": p1,
                        "f19_flat_tails": {"p2a": round(p2a_flat, 4), **f19_flat},
                        "payload_deltas": {"p3a_minus_p2a": round(d3a, 4), "p3b_minus_p2a": round(d3b, 4)},
                        "conditions": conditions},
        "tables": tables,
        "empirical_m1_2": emp,
        "calibration_pilot2_replica": cal,
        "runs": runs,
        "decision": {
            "main_case": key,
            "p3a": {k: main_r["p3a"][k] for k in ("crab_roll_max_300_500", "ratio_roll_min_300_500", "margin_crab",
                                                  "margin_ratio", "within_margin", "after_clear_of_margin")},
            "p3b": {k: main_r["p3b"][k] for k in ("crab_roll_max_300_500", "ratio_roll_min_300_500", "margin_crab",
                                                  "margin_ratio", "within_margin", "after_clear_of_margin")},
            "rule_fires_main": bool(fire_main),
            "rule_fires_by_variant": fire_any,
            "rule_fires_at_m1_2_by_variant": fire_at_m1_2,
            "levers": levers,
        },
        "summary": summary,
        "elapsed_s": round(time.time() - t0, 1),
    }
    a.out.write_text(json.dumps(out, indent=1))
    print("R7_M1", json.dumps(out["decision"]), flush=True)


if __name__ == "__main__":
    main()
