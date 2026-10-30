#!/usr/bin/env python3
"""Step 8's early site-stage read (PLAN_rev1 "Step 8 changes"; CHARTER 2026-10-30 "STOP 1b decisions", decision 4).

CPU only (numpy + torch on CPU); reads a run dir's tfevents, never launches Kit.

    early_read.py --run DIR [--read-it 3000] [--out JSON]       the read, against the FROZEN step8_early_lines.json
    early_read.py --run DIR --validation --read-it N --window A B [--legacy-levels] [--out JSON]
                                                                 a validation read (non-frozen geometry; labelled)
    early_read.py --oc [--out JSON]                              operating characteristics of the decision-4 line
    early_read.py --freeze --validation-record J --oc-record J  write step8_early_lines.json (refuses to overwrite)
    early_read.py --check-frozen                                 validate the frozen file; print its sha256

THE DECISION-4 LINE ("NS line": no skill gain). A pre-registered stop-and-ask at site-stage iteration 3000: "trench and
ledge_down metres at or below a no-skill-gain null, re-pinned on CPU for the v2 c6x walker". The null is
SELF-CALIBRATED from the site stage's own early telemetry, because the c6x walker's fall-vs-depth curve is measured
nowhere (MEMO_CRITIQUE 2.4: the R2 null was pilot-1's curve, a T* warm start under 0-180 kg payload):

* calibration window [1000, 2000) relative site its (``rule.calib_window``). Per kind: W_obs = mean of
  ``site_metres/<kind>`` over the window; the flat share f = sum ``site_cnt_failed/flat`` / sum ``site_cnt_end/flat``
  over the window (counts = logged value x ``num_steps_per_env``, readout.Telemetry);
* the null fall model is ``t1_null_replay.py``'s pinned family (P3-2) with the walker's own numbers: a
  hazard-independent fall with probability f at U(0, 40 s), the rest a localised rim fall at r_haz - 0.2 m that always
  votes down, total fail F_s(x) = clip(f + s (x - x0), f, 1) on the B4 primary metres x of the env's level. Its ONE
  free parameter, the depth slope s, is fitted so that the null chain's expected window mean metres equals W_obs
  (position matching: under B3loc the pooled fail rate at the column's equilibrium is set by the vote geometry, not
  by s, so the fail rate does not identify the curve; where the column sits does). The curve is then HELD FIXED for
  the whole replay: no skill gain;
* the replay is the pinned chain of ``t1_null_replay.py`` (product B3loc rule ``site_task_math.promotion_site_rule
  ('loc')``, product B4 ladder, fstar_rules' ghost paths, start U{0,1,2} (M1 unset in p2a), first-episode horizon
  40 s - U{0..1999} steps, 24 x 0.02 s per it) for ``read_it`` its at 12 and 13 envs per column (256 envs over the
  default mix's 20 columns; trench and ledge_down are one column each);
* statistic, per replica: D = T - W, T = the last-100 mean metres (its read_it-100 .. read_it-1, as T1), W = the
  window mean metres. The line is W_obs + p95(D) (the larger of the 12- and 13-env p95, as t1_null_replay);
* per kind: AT_OR_BELOW iff T_obs <= line, else ABOVE; UNREADABLE when the minimum-count rule fails (below);
* the line: FIRE (stop and ask) iff BOTH trench and ledge_down read AT_OR_BELOW; NOT_FIRED iff at least one reads
  ABOVE (the conjunction is then false whatever the other reads); otherwise UNREADABLE -- recorded and notified as
  such, never a silent pass or fire.

MINIMUM-COUNT RULE (per kind, over the calibration window): >= 100 episode ends, >= 30 votes (up + down), the flat
column >= 100 ends, and >= 90 % of the window's and of the read window's iterations present in ``site_metres``. A
kind that misses any is UNREADABLE (the reason is printed). A run without the count tags (pilot-1) is UNREADABLE.

THE OTHER EARLY-READ ITEMS (PLAN_rev1 Step 8 changes), reusing ``readout.py``'s functions on the telemetry truncated
to relative its < read_it: B5 (``pilot2_lines.json`` ``early_read``: mean ``crab_failure_flat`` over the last 300 its
>= 0.34 = stop and ask), the stall monitor (``stall_report``: the specified rule and the M-form co-read; firing on
trench or ledge_down = record, notify), T1 and M (``t1_read`` / ``m_read``, report), T3 (``t3_read`` with the STOP-1b
windows scaled by read_it / 2000, report), T4 (``t4_read``; below its line = record, notify), the blocker telemetry and
the hold shares (``Metrics/base_velocity/{stand,move,turn,move_turn}_frac_actual``, report).
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import copy  # noqa: E402
import datetime as _dt  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent                     # 2026-10-28_site_teacher/scripts
CAMP = HERE.parent
REPLAN_SCRIPTS = CAMP / "results" / "replan" / "scripts"
OMNI = CAMP.parents[1]                                     # crab_hex_omni_task
FROZEN = CAMP / "step8_early_lines.json"
P2L = CAMP / "pilot2_lines.json"
SCHEMA = "site_step8_early_v1"
OTK_PY = OMNI / "mdp" / "omni_terrain_knobs.py"
EPS = 1e-12
N_LEVELS = 10

AT_OR_BELOW, ABOVE, UNREADABLE = "AT_OR_BELOW", "ABOVE", "UNREADABLE"
FIRE, NOT_FIRED = "FIRE", "NOT_FIRED"
STOP_AND_ASK, RECORD_NOTIFY, REPORT, INCOMPLETE = "STOP_AND_ASK", "RECORD_NOTIFY", "REPORT", "INCOMPLETE"


def _load(path: Path, name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


RO = _load(HERE / "readout.py", "site_teacher_readout")
TN = _load(REPLAN_SCRIPTS / "t1_null_replay.py", "site_teacher_t1_null_replay")
FR = TN.FR                                                 # fstar_rules, as t1_null_replay imports it

#: the rule, pre-registered (written verbatim into step8_early_lines.json ``rule`` at --freeze; a read refuses a
#: frozen file whose rule differs from this)
DEFAULT_RULE = {
    "read_it": 3000,
    "kinds": ["trench", "ledge_down"],
    "flat_kind": "flat",
    "calib_window": [1000, 2000],
    "read_window": 100,
    "quantile": 0.95,
    "statistic": "D = T - W per replica; T = mean over relative its [read_it - 100, read_it) of the column-mean B4 "
                 "primary metres (each env's level at the end of the iteration, A2's site_metres/<kind>); W = the "
                 "same over calib_window",
    "line": "line_m[kind] = W_obs[kind] + max over envs_per_column of the quantile of the null D",
    "kind_status": "AT_OR_BELOW iff T_obs <= line_m (1e-12), else ABOVE; UNREADABLE when min_counts fail",
    "verdict": "FIRE (stop and ask) iff every kind AT_OR_BELOW; NOT_FIRED iff any kind ABOVE; else UNREADABLE (report)",
    "min_counts": {"kind_ends": 100, "kind_votes": 30, "flat_ends": 100, "tag_coverage": 0.9},
    "envs_per_column": "floor / ceil(num_envs / mix columns): spec num_envs 256 (run_phases NUM_ENVS rl; no "
                       "KRABBY_NUM_ENVS in the p2a overlay), KRABBY_SITE_MIX unset = DEFAULT_SITE_MIX (20 columns, "
                       "trench 1, ledge_down 1) -> [12, 13]",
    "num_envs_spec": 256,
    "null": {"family": "t1_null_replay.py pinned family (P3-2) with f and s from the run: F_s(x) = clip(f + s (x - "
                       "x0), f, 1), x0 = B4 level 0; flat fall U(0, 40 s); rim fall at r_haz - rim_offset_m (always a "
                       "down vote, asserted by the product rule in t1_null_replay)",
             "calibration": "s such that E_null[W] = W_obs (position matching; grid of 0 and grid_n log-spaced s up "
                            "to s_cap, isotonic, log-linear interpolation); s_cap = the slope at which F at B4 level 1 "
                            "reaches its rim-reach cap",
             "rim_offset_m": 0.2, "q": 0.85, "policy_dt_s": 0.02, "num_steps_per_env": 24, "yaw_model": "facing",
             "pool_n": 200000, "pool_seeds": [0, 1], "start_levels": [0, 1, 2], "replicas": 4000,
             "fit_envs": 13000, "grid_n": 24, "grid_lo_frac": 0.002, "chain_seed": 20261030},
}


# ============================================================================ verdict logic (pure)
def kind_status(t_obs: float | None, line_m: float | None, readable: bool) -> str:
    if not readable or t_obs is None or line_m is None or not (math.isfinite(t_obs) and math.isfinite(line_m)):
        return UNREADABLE
    return AT_OR_BELOW if t_obs <= line_m + EPS else ABOVE


def line_verdict(statuses: dict) -> str:
    """Kleene AND of "at or below the null": FIRE iff all AT_OR_BELOW; NOT_FIRED iff any ABOVE; else UNREADABLE."""
    v = list(statuses.values())
    if not v:
        return UNREADABLE
    if any(s == ABOVE for s in v):
        return NOT_FIRED
    if all(s == AT_OR_BELOW for s in v):
        return FIRE
    return UNREADABLE


def line_action(verdict: str) -> str:
    return {FIRE: STOP_AND_ASK, NOT_FIRED: "CONTINUE_RECORDED", UNREADABLE: REPORT}[verdict]


# ============================================================================ the null model
_POOL = {}


def pool(cfg_null: dict):
    """fstar_rules' ghost-path pool and the flat-fall times (t1_null_replay's own draws), cached per (n, seeds)."""
    key = (int(cfg_null["pool_n"]), tuple(cfg_null["pool_seeds"]), cfg_null["yaw_model"])
    if key not in _POOL:
        old = FR.N
        FR.N = key[0]
        try:
            pts, sp = FR.ghost_paths(np.random.default_rng(int(key[1][0])), key[2])
            tf = TN._flat_times({"pool_seeds": list(key[1])})
        finally:
            FR.N = old
        _POOL[key] = (pts, sp, tf)
    return _POOL[key]


_PRODUCT = {}


def product():
    if not _PRODUCT:
        if FR.STM is None:
            FR.STM = FR.load_stm()
        _PRODUCT["STM"] = FR.STM
        _PRODUCT["ST"] = TN.product_ladder()
    return _PRODUCT["STM"], _PRODUCT["ST"]


def nm_for(kind: str, flat: float, s: float, cfg_null: dict, x0: float) -> dict:
    """A t1_null_replay null-model dict whose linear fail curve is F = flat + s (x - x0) (x_bar = x0 + 1 m)."""
    return {"flat_share": float(flat), "q": float(cfg_null["q"]), "policy_dt_s": float(cfg_null["policy_dt_s"]),
            "x0_m": {kind: x0}, "x_bar_m": {kind: x0 + 1.0}, "pilot1_pooled_fail": {kind: float(flat) + float(s)}}


class NullColumn:
    """One kind's null column: t1_null_replay.Column's geometry, rim reach times and vote inputs, with the walker's flat
    share; the rim-fall probability per level comes from a slope (and an optional curve shift, the positive controls)."""

    def __init__(self, kind: str, flat: float, cfg_null: dict):
        STM, ST = product()
        self.kind = kind
        x0 = float(ST["primary_metres"](kind, 0.0, "b4"))
        self.base = TN.Column(kind, nm_for(kind, flat, 0.0, cfg_null, x0), pool(cfg_null), ST, STM,
                              float(cfg_null["rim_offset_m"]))
        self.flat, self.dt, self.q = self.base.flat, self.base.dt, self.base.q
        self.x = np.array([g["x_m"] for g in self.base.geo])
        self.x0 = float(self.x[0])
        self.P = np.array([g["P_reach"] for g in self.base.geo])
        self.STM = STM

    def F_levels(self, s: float, shift=0.0):
        return np.clip(self.flat + s * (self.x - self.x0 - shift), self.flat, 1.0)

    def pc_levels(self, s: float, shift=0.0) -> np.ndarray:
        F = self.F_levels(s, shift)
        return np.minimum(1.0, (F - self.flat) / ((1.0 - self.flat) * np.maximum(self.P, 1e-12)))

    def pc_env(self, s: float, lv: np.ndarray, shift: np.ndarray) -> np.ndarray:
        F = np.clip(self.flat + s * (self.x[lv] - self.x0 - shift), self.flat, 1.0)
        return np.minimum(1.0, (F - self.flat) / ((1.0 - self.flat) * np.maximum(self.P[lv], 1e-12)))

    def s_cap(self) -> float:
        """The slope at which F at B4 level 1 reaches its cap flat + (1 - flat) P_reach(1)."""
        return float((1.0 - self.flat) * self.P[1] / (self.x[1] - self.x0))

    def episodes(self, rng, lv, horizon, pc):
        """t1_null_replay.Column.episodes with a per-env rim probability ``pc`` (same draws, same order) + crossed."""
        import torch  # noqa: PLC0415

        c = self.base
        n = len(lv)
        idx = rng.integers(0, c.pts.shape[0], n)
        u, v, qd = rng.uniform(0, 1, n), rng.uniform(0, 1, n), rng.uniform(0, 1, n)
        tf = c.tf[idx]
        tr = c.t_rim[lv, idx]
        flat = (u < c.flat) & (tf < horizon)
        rim = (u >= c.flat) & (v < pc) & (tr < horizon)
        failed = flat | rim
        t_end = np.where(flat, tf, np.where(rim, tr, horizon))
        t_end = np.maximum(t_end, c.dt)
        R, rh = c.R[lv], c.rh[lv]
        crossed = TN.rmax_until(c.pts, idx, t_end) * FR.RHO >= R
        act = TN.cmd_dist_until(c.sp, idx, t_end) >= FR.MIN_CMD
        r_end = np.hypot(*TN.pos_at(c.pts, idx, t_end).T) * FR.RHO
        cmd = np.where(act, 2.0, 0.5)
        track = np.where(qd < c.q, 0.9, 0.5) * cmd
        T = lambda a, dt=torch.float64: torch.as_tensor(a, dtype=dt)  # noqa: E731
        up, down = self.STM.promotion_site_rule("loc", T(track), T(cmd), T(failed, torch.bool), T(crossed, torch.bool),
                                                torch.zeros(n, dtype=torch.bool),
                                                torch.full((n,), c.pc, dtype=torch.long), T(r_end), T(rh), 0.7,
                                                0.4, FR.MIN_CMD)
        return up.numpy(), down.numpy(), t_end, failed, rim, crossed


def fixed_curve(col: NullColumn, s: float):
    pcL = col.pc_levels(s)
    return lambda t, lv: pcL[lv]


def shifted_curve(col: NullColumn, s: float, gain):
    """The curve shifted right by ``gain(t_its)`` metres at the episode's start (a skill gain: positive controls)."""
    return lambda t, lv: col.pc_env(s, lv, np.asarray(gain(np.asarray(t, float)), float))


def run_chain(col: NullColumn, n_envs: int, seed: int, its: int, win, last: int, pc_fn, *, record_envs: int = 0,
              num_steps: int = 24):
    """The pinned level chain (t1_null_replay.chain: start U{0,1,2}, level += up - down, >= 10 -> U{0..9}, clip 0,
    first horizon 40 s - U{0..1999} steps; same draw order) for ``n_envs`` independent envs over ``its`` its.

    Per env: the window and last-``last`` sums of the per-iteration B4 primary metres (each env's level at the end of
    the iteration), and the window's episode-end counts. ``record_envs`` > 0 (synthetic telemetry): also the
    per-iteration column mean metres / level and per-iteration counts over all envs (``n_envs`` = that column)."""
    rng = np.random.default_rng(int(seed))
    dt = col.dt
    it_s = dt * num_steps
    max_steps = int(round(FR.T_EP / dt))
    n = int(n_envs)
    lv = rng.integers(0, 3, n)
    t = np.zeros(n)
    start = np.zeros(n, dtype=np.int64)
    horizon = (max_steps - rng.integers(0, max_steps, n)) * dt
    W0, W1 = int(win[0]), int(win[1])
    T0, T1 = its - int(last), its
    if not 0 <= W0 < W1 <= its:
        raise ValueError(f"window {win} outside [0, {its}]")
    m_tab = col.x
    accW, accT = np.zeros(n), np.zeros(n)
    cnt = {k: np.zeros(n) for k in ("end", "failed", "up", "down", "crossed", "rim")}
    rec = None
    if record_envs:
        rec = {"level": np.zeros((n, its), np.int16),
               **{k: np.zeros(its) for k in ("end", "failed", "up", "down", "crossed", "held")}}

    def acc(rows, lvl, j0, j1):
        x = m_tab[lvl]
        accW[rows] += x * np.clip(np.minimum(j1, W1) - np.maximum(j0, W0), 0, None)
        accT[rows] += x * np.clip(np.minimum(j1, T1) - np.maximum(j0, T0), 0, None)
        if rec is not None:
            for r, L, a0, a1 in zip(rows, lvl, j0, j1):
                rec["level"][r, a0:a1] = L

    while True:
        a = np.flatnonzero(t < its)
        if a.size == 0:
            break
        pc = pc_fn(t[a], lv[a])
        up, dn, dur, fl, rim, cr = col.episodes(rng, lv[a], horizon[a], pc)
        te = t[a] + dur / it_s
        new = lv[a] + up.astype(int) - dn.astype(int)
        loop = new >= N_LEVELS
        new = np.where(loop, rng.integers(0, N_LEVELS, a.size), np.clip(new, 0, None))
        inside = te < its
        jc = np.maximum(np.ceil(te - 1.0), 0).astype(np.int64)
        rows = a[inside]
        acc(rows, lv[rows], start[rows], jc[inside])
        start[rows] = jc[inside]
        lv[rows] = new[inside]
        w = inside & (te >= W0) & (te < W1)
        for k, arr in (("end", np.ones(a.size, bool)), ("failed", fl), ("up", up), ("down", dn), ("crossed", cr),
                       ("rim", rim)):
            cnt[k][a[w]] += arr[w]
        if rec is not None:
            ii = np.floor(te[inside]).astype(int)
            for k, arr in (("end", np.ones(a.size, bool)), ("failed", fl), ("up", up), ("down", dn),
                           ("crossed", cr), ("held", ~(up | dn))):
                np.add.at(rec[k], ii, arr[inside].astype(float))
        t[a] = te
        horizon[a] = FR.T_EP
    allr = np.arange(n)
    acc(allr, lv.copy(), start.copy(), np.full(n, its))
    out = {"W_env": accW / (W1 - W0), "T_env": accT / (T1 - T0), "counts_env": cnt}
    if rec is not None:
        out["record"] = {"metres": m_tab[rec["level"]].mean(0), "level": rec["level"].mean(0),
                         **{k: rec[k] for k in ("end", "failed", "up", "down", "crossed", "held")}}
    return out


def group(arr: np.ndarray, n_env: int) -> np.ndarray:
    """Column means of consecutive ``n_env``-env groups (the remainder dropped)."""
    k = len(arr) // n_env
    return arr[: k * n_env].reshape(k, n_env).mean(1)


def calib_grid(col: NullColumn, rule: dict, its: int, win, *, sizes=(12, 13), seed_off: int = 0, fit_envs=None,
               q95=False) -> dict:
    """E_null[W | s] on the slope grid (and, with ``q95``, the null D quantile per size: the OC study)."""
    nl = rule["null"]
    cap = col.s_cap()
    grid = [0.0] + list(np.geomspace(cap * float(nl["grid_lo_frac"]), cap, int(nl["grid_n"])))
    n = int(fit_envs or nl["fit_envs"])
    EW, qD = [], {str(z): [] for z in sizes}
    for i, s in enumerate(grid):
        r = run_chain(col, n, int(nl["chain_seed"]) + 7919 * (i + 1) + seed_off, its, win, int(rule["read_window"]),
                      fixed_curve(col, s), num_steps=int(nl["num_steps_per_env"]))
        EW.append(float(r["W_env"].mean()))
        if q95:
            for z in sizes:
                D = group(r["T_env"], z) - group(r["W_env"], z)
                qD[str(z)].append(float(np.quantile(D, float(rule["quantile"]))))
    EWm = np.minimum.accumulate(np.asarray(EW))          # isotonic: E[W] non-increasing in s
    return {"s": grid, "EW": EW, "EW_iso": EWm.tolist(), "s_cap": cap, "qD": qD if q95 else None}


def invert(grid: dict, W_obs: float) -> tuple:
    """s with E[W | s] = W_obs on the isotonic grid (log-linear between neighbours; first segment linear in s);
    ``(s, bound)``, bound "high" (W_obs above the s = 0 null) / "low" (below the s_cap null) / None."""
    s, E = np.asarray(grid["s"]), np.asarray(grid["EW_iso"])
    if W_obs >= E[0] - EPS:
        return 0.0, ("high" if W_obs > E[0] + EPS else None)
    if W_obs <= E[-1] + EPS:
        return float(s[-1]), ("low" if W_obs < E[-1] - EPS else None)
    k = int(np.flatnonzero(E >= W_obs)[-1])               # E[k] >= W_obs > E[k + 1]
    a, b = E[k], E[k + 1]
    f = 0.5 if a - b < EPS else (a - W_obs) / (a - b)
    if s[k] <= 0:
        return float(f * s[k + 1]), None
    return float(math.exp(math.log(s[k]) + f * (math.log(s[k + 1]) - math.log(s[k])))), None


def interp_on_s(grid: dict, vals, s: float) -> float:
    """``vals`` (one per grid point) at slope ``s`` (log-linear in s; the first segment linear)."""
    g, v = np.asarray(grid["s"]), np.asarray(vals, float)
    if s <= 0:
        return float(v[0])
    if s >= g[-1]:
        return float(v[-1])
    k = int(np.searchsorted(g, s) - 1)
    if g[k] <= 0:
        f = s / g[k + 1]
    else:
        f = (math.log(s) - math.log(g[k])) / (math.log(g[k + 1]) - math.log(g[k]))
    return float(v[k] + f * (v[k + 1] - v[k]))


def null_at(col: NullColumn, rule: dict, s: float, its: int, win, sizes, seed_off: int = 0) -> dict:
    """The null D distribution at slope ``s``: ``replicas`` x 13 independent envs, grouped by each size."""
    nl = rule["null"]
    n = int(nl["replicas"]) * max(sizes)
    r = run_chain(col, n, int(nl["chain_seed"]) + seed_off, its, win, int(rule["read_window"]), fixed_curve(col, s),
                  num_steps=int(nl["num_steps_per_env"]))
    out = {}
    for z in sizes:
        k = int(nl["replicas"])
        W = group(r["W_env"], z)[:k]
        T = group(r["T_env"], z)[:k]
        D = T - W
        qs = [0.05, 0.5, float(rule["quantile"]), 0.99]
        out[str(z)] = {"replicas": int(len(D)), "D_mean": float(D.mean()), "D_sd": float(D.std(ddof=1)),
                       "D_q": dict(zip(["p05", "p50", "q", "p99"], map(float, np.quantile(D, qs)))),
                       "W_mean": float(W.mean()), "T_mean": float(T.mean()),
                       "T_q": float(np.quantile(T, float(rule["quantile"])))}
    c = r["counts_env"]
    ends = c["end"].sum()
    out["window_shares_sim"] = {k: (float(c[k].sum() / ends) if ends else None) for k in ("failed", "up", "down",
                                                                                         "crossed", "rim")}
    out["window_shares_sim"]["held"] = (float((ends - c["up"].sum() - c["down"].sum()) / ends) if ends else None)
    out["ends_per_env"] = float(ends / n)
    return out


# ============================================================================ telemetry
def envs_per_column(num_envs: int, kind: str) -> list:
    otk = _load(OTK_PY, "site_teacher_omni_terrain_knobs")
    mix = otk.parse_site_mix(otk.DEFAULT_SITE_MIX)
    cols = sum(mix.values())
    if mix.get(kind) != 1:
        raise ValueError(f"{kind}: {mix.get(kind)} columns in the default mix (the rule assumes 1)")
    lo, hi = num_envs // cols, -(-num_envs // cols)
    return sorted({lo, hi})


def run_num_envs(run_dir: Path) -> int | None:
    p = Path(run_dir) / "params" / "env.yaml"
    if not p.is_file():
        return None
    m = re.search(r"^scene:\s*\n(?:[ \t].*\n)*?[ \t]+num_envs:\s*(\d+)", p.read_text(), re.M)
    return int(m.group(1)) if m else None


def load_run(run_dir: Path) -> dict:
    sc = RO.tf_scalars(run_dir, prefix="Metrics/")
    return {"sc": sc, "num_steps": RO.run_num_steps(run_dir), "num_envs": run_num_envs(run_dir), "run": str(run_dir)}


def first_step(sc: dict) -> int:
    site = [s for k, (s, _v) in sc.items() if k.startswith(RO.PRE + "site_") and len(s)]
    if not site:
        raise ValueError("no site_* tfevents series")
    return int(min(int(np.min(s)) for s in site))


def truncate(sc: dict, first: int, read_it: int) -> dict:
    """Keep relative its < read_it (the read is at site it read_it whatever the run has reached since)."""
    out = {}
    for k, (s, v) in sc.items():
        s, v = np.asarray(s), np.asarray(v, float)
        m = (s - first) < read_it
        out[k] = (s[m], v[m])
    return out


def series_rel(sc: dict, tag: str, first: int):
    s, v = sc[tag]
    s, v = np.asarray(s), np.asarray(v, float)
    o = np.argsort(s, kind="stable")
    return s[o] - first, v[o]


def window_mean(sc, tag, first, lo, hi):
    if tag not in sc:
        return None, 0.0
    s, v = series_rel(sc, tag, first)
    m = (s >= lo) & (s < hi)
    cov = float(len(np.unique(s[m]))) / float(hi - lo)
    return (float(v[m].mean()) if m.any() else None), cov


def window_count(sc, tag, first, lo, hi, num_steps):
    if tag not in sc:
        return None
    s, v = series_rel(sc, tag, first)
    m = (s >= lo) & (s < hi)
    return float(round(float(v[m].sum()) * num_steps, 6))


def calibration_inputs(sc: dict, first: int, rule: dict, kind: str, num_steps: int, read_it: int, *,
                       legacy_levels: bool = False) -> dict:
    """W_obs, T_obs, the window counts, the flat share and the minimum-count checks for one kind."""
    W0, W1 = rule["calib_window"]
    lo, hi = read_it - int(rule["read_window"]), read_it
    mc = rule["min_counts"]
    pre = RO.PRE
    rec = {"kind": kind, "why_unreadable": []}
    if legacy_levels:
        # VALIDATION ONLY (pilot-1: no site_metres / count tags): metres from site_level on the old ladder (linear
        # below the cap, so the level mean's metres = the mean of the metres), flat share from the ring tag
        tag = pre + f"site_level/{kind}"
        conv = RO.level_to_m(kind)
        if tag in sc:
            s, v = series_rel(sc, tag, first)
            sc = {**sc, pre + f"site_metres/{kind}": (s + first, np.array([conv(x) for x in v]))}
        rec["legacy"] = "metres = old-ladder metres of site_level; flat share = mean site_fail_frac/flat (ring)"
    mtag = pre + f"site_metres/{kind}"
    rec["W_obs"], cw = window_mean(sc, mtag, first, W0, W1)
    rec["T_obs"], ct = window_mean(sc, mtag, first, lo, hi)
    rec["coverage"] = {"window": cw, "read": ct}
    if rec["W_obs"] is None or cw < mc["tag_coverage"]:
        rec["why_unreadable"].append(f"site_metres/{kind}: window coverage {cw:.2f} < {mc['tag_coverage']}")
    if rec["T_obs"] is None or ct < mc["tag_coverage"]:
        rec["why_unreadable"].append(f"site_metres/{kind}: read-window coverage {ct:.2f} < {mc['tag_coverage']}")
    c = {k: window_count(sc, pre + f"site_cnt_{k}/{kind}", first, W0, W1, num_steps)
         for k in ("end", "failed", "up", "down", "held", "crossed")}
    rec["window_counts"] = c
    fk = rule["flat_kind"]
    fe = window_count(sc, pre + f"site_cnt_end/{fk}", first, W0, W1, num_steps)
    ff = window_count(sc, pre + f"site_cnt_failed/{fk}", first, W0, W1, num_steps)
    rec["flat_counts"] = {"end": fe, "failed": ff}
    if legacy_levels:
        rec["flat_share"], _ = window_mean(sc, pre + f"site_fail_frac/{fk}", first, W0, W1)
        rec["why_unreadable_strict"] = ["no site_cnt_* tags (legacy telemetry): strict read UNREADABLE"]
        if rec["flat_share"] is None:
            rec["why_unreadable"].append(f"no site_fail_frac/{fk}")
    else:
        if None in c.values():
            rec["why_unreadable"].append(f"no site_cnt_* tags for {kind}")
        else:
            if c["end"] < mc["kind_ends"]:
                rec["why_unreadable"].append(f"{kind}: {c['end']:.0f} window ends < {mc['kind_ends']}")
            if c["up"] + c["down"] < mc["kind_votes"]:
                rec["why_unreadable"].append(f"{kind}: {c['up'] + c['down']:.0f} window votes < {mc['kind_votes']}")
            rec["window_shares_obs"] = {k: (c[k] / c["end"] if c["end"] else None)
                                        for k in ("failed", "up", "down", "held", "crossed")}
        if fe is None or ff is None:
            rec["why_unreadable"].append(f"no site_cnt_end / site_cnt_failed tag for {fk}")
            rec["flat_share"] = None
        elif fe < mc["flat_ends"]:
            rec["why_unreadable"].append(f"{fk}: {fe:.0f} window ends < {mc['flat_ends']}")
            rec["flat_share"] = ff / fe if fe else None
        else:
            rec["flat_share"] = ff / fe
    rec["readable"] = not rec["why_unreadable"]
    return rec


def ns_line(sc: dict, first: int, rule: dict, num_steps: int, num_envs: int | None, *, read_it: int | None = None,
            legacy_levels: bool = False, sizes=None) -> dict:
    """The decision-4 line on (truncated) telemetry: per kind the calibration, the null at the fitted slope, the line
    and the status; the Kleene verdict and its action."""
    R = int(read_it or rule["read_it"])
    win = rule["calib_window"]
    out = {"read_it": R, "calib_window": list(win), "kinds": {}, "legacy_levels": bool(legacy_levels)}
    for ki, kind in enumerate(rule["kinds"]):
        ci = calibration_inputs(sc, first, rule, kind, num_steps, R, legacy_levels=legacy_levels)
        rec = dict(ci)
        z = sizes or envs_per_column(int(num_envs or rule["num_envs_spec"]), kind)
        rec["envs_per_column"] = list(z)
        if ci["readable"]:
            col = NullColumn(kind, float(ci["flat_share"]), rule["null"])
            grid = calib_grid(col, rule, R, win, seed_off=1000 * ki)
            s_fit, bound = invert(grid, float(ci["W_obs"]))
            nul = null_at(col, rule, s_fit, R, win, z, seed_off=1000 * ki + 17)
            qD = max(nul[str(n)]["D_q"]["q"] for n in z)
            rec.update({"s_fit": s_fit, "calibration_bound": bound, "grid": grid, "null": nul,
                        "F_levels_fit": col.F_levels(s_fit).tolist(), "x_levels": col.x.tolist(),
                        "q_D": qD, "line_m": float(ci["W_obs"]) + qD,
                        "D_obs": float(ci["T_obs"]) - float(ci["W_obs"])})
            if bound:
                rec["calibration_note"] = (f"W_obs lies {'above the s = 0' if bound == 'high' else 'below the s_cap'} "
                                           "null's window mean: the model cannot reproduce the window position; the "
                                           "line is read at the bound and flagged")
        rec["status"] = kind_status(rec.get("T_obs"), rec.get("line_m"), ci["readable"])
        out["kinds"][kind] = rec
    out["verdict"] = line_verdict({k: v["status"] for k, v in out["kinds"].items()})
    out["action"] = line_action(out["verdict"])
    return out


# ============================================================================ the other early-read items
def b5_read(sc: dict, first: int, R: int, b5: dict) -> dict:
    tag = b5["tag"]
    lo = R - int(b5["window"])
    v, cov = window_mean(sc, tag, first, lo, R)
    if v is None:
        return {"status": INCOMPLETE, "why": f"no {tag} in [{lo}, {R})", "line": b5["fall_line"]}
    fire = v >= float(b5["fall_line"]) - EPS
    return {"value": v, "line": b5["fall_line"], "op": ">=", "window": [lo, R], "coverage": cov,
            "status": "FIRE" if fire else "MET", "action": STOP_AND_ASK if fire else "CONTINUE_RECORDED"}


HOLD_TAGS = ("stand_frac_actual", "move_frac_actual", "turn_frac_actual", "move_turn_frac_actual")


def hold_shares(sc: dict, first: int, R: int) -> dict:
    out = {}
    for t in HOLD_TAGS:
        tag = "Metrics/base_velocity/" + t
        out[t] = {"last300": window_mean(sc, tag, first, R - 300, R)[0], "run": window_mean(sc, tag, first, 0, R)[0]}
    return {"status": REPORT, "shares": out}


def scaled_lines(LN: dict, R: int) -> dict:
    """pilot2_lines' blocks for an R-it read: T3's windows scaled by R / its (PLAN_rev1: "T3 (level bands, as at STOP
    1b)"); telemetry.its = R."""
    L = copy.deepcopy(LN)
    f = R / float(LN["telemetry"]["its"])
    L["t3"]["windows"] = [[int(round(a * f)), int(round(b * f))] for a, b in LN["t3"]["windows"]]
    L["telemetry"]["its"] = R
    return L


def other_items(sc_site: dict, sc_all: dict, first: int, R: int, LN: dict, num_steps: int) -> dict:
    tel = RO.Telemetry(sc_site, num_steps)
    L = scaled_lines(LN, R)
    c3 = RO.acceptance_read(Path(LN["acceptance_record"])).get("c3_t4_value") \
        if Path(LN["acceptance_record"]).is_file() else None
    res = {"b5": b5_read(sc_all, first, R, LN["early_read"]),
           "t1_stop1b_line": RO.guarded("T1", RO.t1_read, tel, L),
           "m": RO.guarded("M", RO.m_read, tel, L),
           "t3": {**RO.guarded("T3", RO.t3_read, tel, L), "windows": L["t3"]["windows"]},
           "t4": RO.guarded("T4", RO.t4_read, tel, L, c3),
           "blocker_telemetry": RO.guarded("blocker telemetry", RO.blocker_report, tel, L),
           "stall": RO.guarded("stall", RO.stall_report, sc_site, L, num_steps),
           "hold_shares": hold_shares(sc_all, first, R)}
    res["t1_stop1b_line"]["note"] = ("REPORT: STOP 1b's pilot-1-calibrated line (MEMO_CRITIQUE 2.4); the binding "
                                     "metres line at this read is the decision-4 NS line")
    fires = []
    for k in ("trench", "ledge_down"):
        r = ((res["stall"].get("kinds") or {}).get(k) or {}).get("rule") or {}
        if r.get("fires_at_rel_it") is not None:
            fires.append(k)
    res["stall_event"] = {"fires_on_primaries": fires, "action": RECORD_NOTIFY if fires else "CONTINUE_RECORDED"}
    t4s = res["t4"].get("status")
    res["t4_event"] = {"status": t4s, "action": RECORD_NOTIFY if t4s == "FAIL" else
                       ("CONTINUE_RECORDED" if t4s == "MET" else REPORT)}
    return res


def overall(ns: dict, oth: dict | None) -> dict:
    """The Step-8 event table: B5 or the NS line -> STOP_AND_ASK; stall on a primary or T4 below its line ->
    RECORD_NOTIFY; an UNREADABLE NS line -> REPORT (named); else CONTINUE_RECORDED. The stage keeps running."""
    ev = []
    if oth is not None and oth["b5"].get("status") == "FIRE":
        ev.append(("B5 fall line", STOP_AND_ASK))
    if ns["verdict"] == FIRE:
        ev.append(("decision-4 NS line", STOP_AND_ASK))
    if ns["verdict"] == UNREADABLE:
        ev.append(("decision-4 NS line UNREADABLE", REPORT))
    if oth is not None:
        if oth["stall_event"]["action"] == RECORD_NOTIFY:
            ev.append(("stall on " + ",".join(oth["stall_event"]["fires_on_primaries"]), RECORD_NOTIFY))
        if oth["t4_event"]["action"] == RECORD_NOTIFY:
            ev.append(("T4 below its line", RECORD_NOTIFY))
        if oth["b5"].get("status") == INCOMPLETE:
            ev.append(("B5 unreadable", REPORT))
    rank = [STOP_AND_ASK, REPORT, RECORD_NOTIFY]
    acts = [a for _e, a in ev]
    top = next((a for a in rank if a in acts), "CONTINUE_RECORDED")
    return {"action": top, "events": [{"item": e, "action": a} for e, a in ev],
            "stage": "keeps running (PLAN_rev1 A2-2: record and ask only; a kill loses the stage)"}


# ============================================================================ frozen file
def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def dep_files() -> dict:
    STM_PY = FR.SITE_TASK_MATH_PY
    return {"early_read.py": Path(__file__).resolve(), "readout.py": HERE / "readout.py",
            "t1_null_replay.py": REPLAN_SCRIPTS / "t1_null_replay.py", "fstar_rules.py": REPLAN_SCRIPTS / "fstar_rules.py",
            "stall_monitor.py": REPLAN_SCRIPTS / "stall_monitor.py", "site_task_math.py": STM_PY,
            "site_terrains.py": TN.SITE_TERRAINS_PY, "omni_terrain_knobs.py": OTK_PY, "pilot2_lines.json": P2L}


def load_frozen(path: Path = FROZEN) -> tuple[dict, list]:
    """(doc, problems): schema, frozen_at, the rule equal to DEFAULT_RULE, every dependency sha256 equal to today's."""
    doc = json.loads(Path(path).read_text())
    pr = []
    if doc.get("schema") != SCHEMA:
        pr.append(f"schema {doc.get('schema')!r} != {SCHEMA!r}")
    if not doc.get("frozen_at"):
        pr.append("not frozen")
    if doc.get("rule") != DEFAULT_RULE:
        pr.append("rule differs from early_read.DEFAULT_RULE")
    for name, p in dep_files().items():
        want = (doc.get("sha256") or {}).get(name)
        if want != sha256_file(p):
            pr.append(f"{name}: sha256 {sha256_file(p)[:12]} != frozen {str(want)[:12]}")
    return doc, pr


# ============================================================================ the read
def early_read(run_dir: Path, *, rule: dict, read_it: int, LN: dict, legacy_levels=False, label="READ",
               frozen_problems=None) -> dict:
    lr = load_run(Path(run_dir))
    ns_ = lr["num_steps"]
    want_ns = int(rule["null"]["num_steps_per_env"])
    if ns_ is not None and ns_ != want_ns:
        raise ValueError(f"{run_dir}: num_steps_per_env {ns_} != {want_ns}")
    num_steps = ns_ or want_ns
    sc = lr["sc"]
    first = first_step(sc)
    n_its = max(int(np.max(s)) for s, _v in sc.values() if len(s)) - first + 1
    res = {"label": label, "run": lr["run"], "first_step": first, "n_its_in_events": n_its, "read_it": read_it,
           "num_steps_per_env": num_steps, "num_envs": lr["num_envs"], "frozen_problems": frozen_problems or []}
    if lr["num_envs"] is not None and lr["num_envs"] != int(rule["num_envs_spec"]):
        res["num_envs_note"] = f"run num_envs {lr['num_envs']} != the spec's {rule['num_envs_spec']}"
    if n_its < read_it:
        res.update({"verdict": INCOMPLETE, "why": f"the run has {n_its} its < read_it {read_it}",
                    "overall": {"action": INCOMPLETE, "events": []}})
        return res
    tr = truncate(sc, first, read_it)
    site = {k: v for k, v in tr.items() if k.startswith(RO.PRE + "site_")}
    res["ns_line"] = ns_line(tr, first, rule, num_steps, lr["num_envs"], read_it=read_it, legacy_levels=legacy_levels)
    try:
        res["other"] = other_items(site, tr, first, read_it, LN, num_steps)
    except Exception as e:  # noqa: BLE001 -- recorded, never silent
        res["other"] = None
        res["other_error"] = f"{type(e).__name__}: {e}"
    res["overall"] = overall(res["ns_line"], res["other"])
    if frozen_problems:
        res["overall"]["action"] = INCOMPLETE
        res["overall"]["why"] = "the frozen lines file does not validate: " + "; ".join(frozen_problems)
    return res


def verdict_line(res: dict) -> str:
    ns = res.get("ns_line") or {}
    parts = [f"EARLY_READ[{res.get('label')}] it {res.get('read_it')}: {res.get('overall', {}).get('action')}"]
    for k, v in (ns.get("kinds") or {}).items():
        parts.append(f"{k} T {v.get('T_obs')} line {v.get('line_m')} {v.get('status')}")
    parts.append(f"NS {ns.get('verdict')}")
    if res.get("other"):
        parts.append(f"B5 {res['other']['b5'].get('status')} {res['other']['b5'].get('value')}")
    return " | ".join(str(p) for p in parts)


# ============================================================================ operating characteristics
def oc_study(rule: dict, scenarios: dict, *, n_oc: int = 2000, R: int | None = None, win=None) -> dict:
    """Per kind, at a walker whose window position W_target (with flat share f) is pilot-2's: the calibration grid with
    the null D quantile per size; then ``n_oc`` 13-env columns per control, each read through the RULE as the tool
    reads a run (s from its own W, line = W + max_size qD(s)). Controls: H0 (fixed curve); on-track (curve gains
    0.25 m linearly over the 8000-it stage); late gains (0 until the window ends, then linear to delta at R);
    an early gain that plateaus before the window (invisible by design); a transient (curve worse by 0.03 m at
    it 0, recovering linearly to 0 by it 1500, then fixed; a non-skill recovery)."""
    R = int(R or rule["read_it"])
    win = list(win or rule["calib_window"])
    out = {"read_it": R, "window": win, "n_oc": n_oc, "kinds": {}}
    for ki, (kind, sc_) in enumerate(scenarios.items()):
        col = NullColumn(kind, sc_["flat"], rule["null"])
        g = calib_grid(col, rule, R, win, seed_off=50000 + 1000 * ki, q95=True)
        s0, bound = invert(g, sc_["W_target"])
        qmax = [max(g["qD"]["12"][i], g["qD"]["13"][i]) for i in range(len(g["s"]))]
        W1 = win[1]
        controls = {
            "H0_fixed_curve": None,
            "on_track_0.25m_by_8000": lambda t: 0.25 * np.clip(t / 8000.0, 0, None),
            **{f"late_gain_{d:.2f}m_by_R": (lambda d: (lambda t: d * np.clip((t - W1) / (R - W1), 0, 1)))(d)
               for d in (0.02, 0.04, 0.06, 0.08)},
            "early_gain_0.05m_plateau_by_1000": lambda t: 0.05 * np.clip(t / 1000.0, 0, 1),
            "transient_-0.03m_recovering_by_1500": lambda t: -0.03 * np.clip(1 - t / 1500.0, 0, 1),
        }
        rec = {"flat": sc_["flat"], "W_target": sc_["W_target"], "s0": s0, "bound": bound, "s_cap": g["s_cap"],
               "grid": g, "controls": {}}
        for ci, (name, gain) in enumerate(controls.items()):
            pc = fixed_curve(col, s0) if gain is None else shifted_curve(col, s0, gain)
            r = run_chain(col, n_oc * 13, int(rule["null"]["chain_seed"]) + 90000 + 1000 * ki + ci, R, win,
                          int(rule["read_window"]), pc, num_steps=int(rule["null"]["num_steps_per_env"]))
            W, T = group(r["W_env"], 13), group(r["T_env"], 13)
            lines = np.array([w + interp_on_s(g, qmax, invert(g, float(w))[0]) for w in W])
            fire = T <= lines + EPS
            rec["controls"][name] = {"fire_rate": float(fire.mean()), "W_mean": float(W.mean()),
                                     "T_mean": float(T.mean()), "D_mean": float((T - W).mean()),
                                     "line_mean": float(lines.mean())}
            print(kind, name, json.dumps(rec["controls"][name]), flush=True)
        out["kinds"][kind] = rec
    names = list(next(iter(out["kinds"].values()))["controls"])
    out["conjunction_fire_rate"] = {n: float(np.prod([out["kinds"][k]["controls"][n]["fire_rate"]
                                                      for k in out["kinds"]])) for n in names}
    out["note"] = ("fire = the line reads AT_OR_BELOW (no skill gain). Under H0 the per-kind fire rate is ~0.95 by "
                   "construction; the line fires on BOTH kinds, so the conjunction (kinds independent) is the product. "
                   "'miss' = H0 not fired = 1 - conjunction; 'false fire' = a gaining control fired")
    return out


#: the OC walkers (window position W_target and flat share per kind). "pilot2_like" = pilot-2's own window read
#: (its 667-1333: flat 0.189, trench 0.102, ledge_down 0.078 m), rounded; "weak" / "strong" bracket it (a fresh c6x
#: walker under site DR may sit lower; one that already handles the bottom rungs higher)
OC_SCENARIOS = {
    "pilot2_like": {"trench": {"flat": 0.19, "W_target": 0.100}, "ledge_down": {"flat": 0.19, "W_target": 0.080}},
    "weak": {"trench": {"flat": 0.26, "W_target": 0.060}, "ledge_down": {"flat": 0.26, "W_target": 0.045}},
    "strong": {"trench": {"flat": 0.12, "W_target": 0.150}, "ledge_down": {"flat": 0.12, "W_target": 0.120}},
}
OC_WINDOWS = ([500, 1500], [750, 1750], [1000, 1500], [1000, 2000], [1250, 2250], [1500, 2500])
OC_SCENARIOS_SOURCE = ("pilot2_like: results/stop1b/r6/early_line_validation.json pilot2 (its 667-1333 window), "
                       "rounded; weak / strong: brackets chosen before the OC ran (not fitted)")


# ============================================================================ synthetic telemetry (tests, controls)
def synthetic_series(rule: dict, kinds: dict, *, its: int, seed: int, first: int = 14000, n_flat: int = 51,
                     flat: float = 0.17, num_steps: int = 24, cff: float = 0.17, drop: tuple = ()) -> dict:
    """A tf_scalars-shaped dict for a synthetic site stage: per kind in ``kinds`` ({kind: {"s", "n_env", "gain"}}) a
    record-mode null column (site_metres, site_level, site_cnt_*); a flat column of ``n_flat`` envs failing with
    probability ``flat`` at U(0, 40 s); a constant crab_failure_flat ``cff``. Count tags hold count / num_steps per it.
    ``drop``: tag stems to leave out (the UNREADABLE controls)."""
    rng = np.random.default_rng(seed)
    pre = RO.PRE
    steps = np.arange(its) + first
    sc = {}
    for ki, (kind, p) in enumerate(kinds.items()):
        col = NullColumn(kind, flat, rule["null"])
        pc = fixed_curve(col, p["s"]) if p.get("gain") is None else shifted_curve(col, p["s"], p["gain"])
        r = run_chain(col, int(p.get("n_env", 13)), seed + 101 * (ki + 1), its, [0, its], 1, pc, record_envs=1,
                      num_steps=num_steps)["record"]
        sc[pre + f"site_metres/{kind}"] = (steps, r["metres"])
        sc[pre + f"site_level/{kind}"] = (steps, r["level"])
        for k in ("end", "failed", "up", "down", "crossed", "held"):
            sc[pre + f"site_cnt_{k}/{kind}"] = (steps, r[k] / num_steps)
    # the flat column
    dt = float(rule["null"]["policy_dt_s"])
    it_s = dt * num_steps
    max_steps = int(round(FR.T_EP / dt))
    t = np.zeros(n_flat)
    hor = (max_steps - rng.integers(0, max_steps, n_flat)) * dt
    end, fail = np.zeros(its), np.zeros(its)
    while True:
        a = np.flatnonzero(t < its)
        if a.size == 0:
            break
        u, tf = rng.uniform(0, 1, a.size), rng.uniform(0, FR.T_EP, a.size)
        fl = (u < flat) & (tf < hor[a])
        te = t[a] + np.where(fl, tf, hor[a]) / it_s
        ins = te < its
        np.add.at(end, np.floor(te[ins]).astype(int), 1.0)
        np.add.at(fail, np.floor(te[ins]).astype(int), fl[ins].astype(float))
        t[a] = te
        hor[a] = FR.T_EP
    sc[pre + "site_cnt_end/flat"] = (steps, end / num_steps)
    sc[pre + "site_cnt_failed/flat"] = (steps, fail / num_steps)
    sc[pre + "crab_failure_flat"] = (steps, np.full(its, float(cff)))
    return {k: v for k, v in sc.items() if not any(d in k for d in drop)}


PILOT1 = Path("/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/logs/rsl_rl/"
              "crab_hex_omni_teacher/2026-10-29_03-14-29_SITE7_pilot")
PILOT2 = Path("/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/logs/rsl_rl/"
              "crab_hex_omni_teacher/2026-10-29_21-14-18_SITE7b_pilot2")
#: the synthetic controls' walker (pilot-2's own fitted slopes and flat share, rounded)
SYN = {"flat": 0.19, "s": {"trench": 3.0, "ledge_down": 3.3}}


def syn_gain(R: int, delta: float = 0.15):
    """The positive control's skill gain: the fail-vs-depth curve moves right by ``delta`` m linearly over its 0..R
    (at any fixed depth the fall rate falls with the iterations)."""
    return lambda t: delta * np.clip(np.asarray(t, float) / R, 0, 1)


SYN_CASES = ("negative_fixed_curve", "positive_gain_0.15m_by_R", "unreadable_no_count_tags",
             "positive_trench_ledge_unreadable", "few_ends_flat_column")


def synthetic_case(rule: dict, name: str, seed: int, R: int | None = None) -> dict:
    """One end-to-end control through :func:`ns_line` on synthetic telemetry (``synthetic_series``)."""
    R = int(R or rule["read_it"])
    g = syn_gain(R)
    fixed = {k: {"s": s} for k, s in SYN["s"].items()}
    gaining = {k: {"s": s, "gain": g} for k, s in SYN["s"].items()}
    kinds, drop, want, n_flat = {
        "negative_fixed_curve": (fixed, (), FIRE, 51),
        "positive_gain_0.15m_by_R": (gaining, (), NOT_FIRED, 51),
        "unreadable_no_count_tags": (fixed, ("site_cnt_",), UNREADABLE, 51),
        "positive_trench_ledge_unreadable": ({"trench": gaining["trench"], "ledge_down": fixed["ledge_down"]},
                                             ("site_cnt_end/ledge_down",), NOT_FIRED, 51),
        "few_ends_flat_column": (fixed, (), UNREADABLE, 3)}[name]
    sc = synthetic_series(rule, kinds, its=R, seed=seed, flat=SYN["flat"], drop=drop, n_flat=n_flat)
    ns = ns_line(sc, first_step(sc), rule, 24, int(rule["num_envs_spec"]), read_it=R)
    return {"want": want, "verdict": ns["verdict"], "pass": ns["verdict"] == want, "seed": seed,
            "kinds": {k: {f: v.get(f) for f in ("W_obs", "T_obs", "D_obs", "line_m", "status", "why_unreadable",
                                                 "flat_share", "s_fit", "window_shares_obs")}
                      for k, v in ns["kinds"].items()}}


def synthetic_controls(rule: dict, *, seed: int = 4242, n_rep: int = 40, R: int | None = None) -> dict:
    """End-to-end controls at the frozen geometry: NEGATIVE (fixed curve) and POSITIVE (``syn_gain``) each over
    ``n_rep`` seeds -- the fire rate through the whole read (telemetry, flat share, calibration, null, line), expected
    ~0.90 and ~0; and one seed each of the UNREADABLE cases (count tags dropped; a gaining trench ABOVE with ledge_down
    unreadable -> NOT_FIRED; a flat column with too few ends)."""
    out = {}
    for name in ("negative_fixed_curve", "positive_gain_0.15m_by_R"):
        runs = [synthetic_case(rule, name, seed + 1009 * i + (0 if name.startswith("neg") else 500000), R)
                for i in range(n_rep)]
        fr = float(np.mean([r["verdict"] == FIRE for r in runs]))
        lim = (">=", 0.75) if name.startswith("neg") else ("<=", 0.10)
        ok_ = fr >= lim[1] if lim[0] == ">=" else fr <= lim[1]
        out[name] = {"n_rep": n_rep, "fire_rate": fr, "pass_line": list(lim), "pass": bool(ok_),
                     "verdict": f"fire_rate {fr:.3f}", "want": f"fire_rate {lim[0]} {lim[1]}",
                     "per_kind_at_or_below_rate": {k: float(np.mean([r["kinds"][k]["status"] == AT_OR_BELOW
                                                                     for r in runs])) for k in SYN["s"]},
                     "verdicts": [r["verdict"] for r in runs], "first": runs[0]}
        print("SYNTHETIC", name, out[name]["verdict"], "want", out[name]["want"], flush=True)
    for i, name in enumerate(SYN_CASES[2:]):
        out[name] = synthetic_case(rule, name, seed + 31 * (i + 1), R)
        print("SYNTHETIC", name, out[name]["verdict"], "want", out[name]["want"], flush=True)
    return out


def validate(rule: dict, LN: dict) -> dict:
    """The validation record: the pilots read as if their first its were the site stage (3000 -> 2000: the read at
    their last it, the window scaled by 2/3 to [667, 1333) so the window : gap : read geometry is the frozen one), the
    window sensitivity on pilot-2, and the synthetic controls at the frozen geometry."""
    res = {"mapping": "pilot its 0..1999 = site its; read_it 3000 -> 2000; calib_window [1000, 2000) x 2/3 -> "
                      "[667, 1333); everything else frozen", "reads": {}, "synthetic": None}
    cases = {"pilot2": (PILOT2, [667, 1333], False, FIRE), "pilot1_strict": (PILOT1, [667, 1333], False, UNREADABLE),
             "pilot1_legacy_levels": (PILOT1, [667, 1333], True, FIRE),
             "pilot2_window_333_1000": (PILOT2, [333, 1000], False, None),
             "pilot2_window_1000_1667": (PILOT2, [1000, 1667], False, None)}
    for name, (run, win, legacy, want) in cases.items():
        r = copy.deepcopy(rule)
        r["calib_window"] = win
        x = early_read(run, rule=r, read_it=2000, LN=LN, legacy_levels=legacy, label=name)
        ns = x["ns_line"]
        res["reads"][name] = {"run": str(run), "window": win, "legacy_levels": legacy, "want": want,
                              "verdict": ns["verdict"], "pass": None if want is None else ns["verdict"] == want,
                              "overall": x["overall"],
                              "kinds": {k: {f: v.get(f) for f in ("W_obs", "T_obs", "D_obs", "flat_share", "s_fit",
                                                                   "calibration_bound", "q_D", "line_m", "status",
                                                                   "why_unreadable", "window_counts",
                                                                   "window_shares_obs")}
                                        | {"window_shares_sim": (v.get("null") or {}).get("window_shares_sim")}
                                        for k, v in ns["kinds"].items()},
                              "other": {k: x["other"][k] for k in ("b5", "stall_event", "t4_event", "hold_shares")}
                              if x.get("other") else x.get("other_error")}
        print(verdict_line(x), flush=True)
    res["synthetic"] = synthetic_controls(rule)
    res["summary"] = {**{n: {"verdict": v["verdict"], "want": v["want"], "pass": v["pass"]}
                         for n, v in res["reads"].items()},
                      **{f"synthetic.{n}": {"verdict": v["verdict"], "want": v["want"], "pass": v["pass"]}
                         for n, v in res["synthetic"].items()}}
    res["all_pass"] = all(v["pass"] is not False for v in res["summary"].values())
    return res


# ============================================================================ CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    m = ap.add_mutually_exclusive_group(required=True)
    m.add_argument("--run", type=Path, default=None, help="the site stage's run dir (tfevents)")
    m.add_argument("--oc", action="store_true", help="operating characteristics of the NS line")
    m.add_argument("--validate", action="store_true", help="the pilots + synthetic controls validation record")
    m.add_argument("--oc-windows", action="store_true", help="the OC at candidate calibration windows")
    m.add_argument("--freeze", action="store_true", help="write step8_early_lines.json")
    m.add_argument("--check-frozen", action="store_true")
    ap.add_argument("--read-it", type=int, default=None)
    ap.add_argument("--window", type=int, nargs=2, default=None, help="--validation only: the calibration window")
    ap.add_argument("--validation", action="store_true", help="a validation read (non-frozen geometry allowed)")
    ap.add_argument("--legacy-levels", action="store_true", help="--validation only: pilot-1's legacy telemetry")
    ap.add_argument("--label", default=None)
    ap.add_argument("--oc-n", type=int, default=2000)
    ap.add_argument("--validation-record", type=Path, default=None)
    ap.add_argument("--oc-record", type=Path, default=None)
    ap.add_argument("--oc-windows-record", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    LN = json.loads(P2L.read_text())
    if a.check_frozen:
        doc, pr = load_frozen()
        print("step8_early_lines.json sha256", sha256_file(FROZEN), "problems", pr)
        return 1 if pr else 0
    if a.freeze:
        return freeze(a, LN)
    rule = copy.deepcopy(DEFAULT_RULE)
    if a.validate:
        res = validate(rule, LN)
        print("VALIDATION all_pass", res["all_pass"], json.dumps(res["summary"]), flush=True)
    elif a.oc_windows:
        # the window choice (made before any step-8 number exists): the pilot2_like OC at candidate windows. The
        # late_gain controls are defined from each window's end, so only H0, on_track, early_gain and transient
        # compare across windows
        res = {"scenario": "pilot2_like", "n_oc": a.oc_n, "windows": {}}
        for win in OC_WINDOWS:
            r = oc_study(rule, OC_SCENARIOS["pilot2_like"], n_oc=a.oc_n, win=win)
            res["windows"][str(win)] = {"conjunction_fire_rate": r["conjunction_fire_rate"],
                                        "per_kind": {k: {c: v["fire_rate"] for c, v in x["controls"].items()}
                                                     for k, x in r["kinds"].items()}}
            print("WINDOW", win, json.dumps(r["conjunction_fire_rate"]), flush=True)
    elif a.oc:
        res = {"scenarios": {}, "scenarios_source": OC_SCENARIOS_SOURCE}
        for name, scen in OC_SCENARIOS.items():
            print("== scenario", name, flush=True)
            res["scenarios"][name] = oc_study(rule, scen, n_oc=a.oc_n, R=a.read_it)
    else:
        if a.validation:
            if a.window:
                rule["calib_window"] = list(a.window)
            R = a.read_it or rule["read_it"]
            res = early_read(a.run, rule=rule, read_it=R, LN=LN, legacy_levels=a.legacy_levels,
                             label=a.label or "VALIDATION")
            res["validation_rule_delta"] = {"calib_window": rule["calib_window"], "read_it": R}
        else:
            if a.window or a.legacy_levels:
                ap.error("--window / --legacy-levels need --validation")
            pr = ["no frozen file"] if not FROZEN.is_file() else load_frozen()[1]
            res = early_read(a.run, rule=rule, read_it=a.read_it or rule["read_it"], LN=LN, label=a.label or "READ",
                             frozen_problems=pr)
            if FROZEN.is_file():
                res["frozen_file_sha256"] = sha256_file(FROZEN)
        print(verdict_line(res), flush=True)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    return 0


def freeze(a, LN) -> int:
    if FROZEN.exists():
        print(f"{FROZEN} exists: refusing to overwrite a frozen file", file=sys.stderr)
        return 1
    if not (a.validation_record and a.oc_record):
        print("--freeze needs --validation-record and --oc-record", file=sys.stderr)
        return 1
    tools = Path(__file__).resolve().parents[2] / "tools"
    rc = _load(tools / "run_candidates.py", "site_teacher_run_candidates_ro")
    val = json.loads(a.validation_record.read_text())
    oc = json.loads(a.oc_record.read_text())
    doc = {
        "schema": SCHEMA,
        "frozen_at": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "decision": "CHARTER.md 2026-10-30 'STOP 1b decisions (user, all four recommended options)', decision 4: a "
                    "new pre-registered stop-and-ask at site-stage iteration 3000 -- trench and ledge_down metres at "
                    "or below a no-skill-gain null, re-pinned on CPU for the v2 c6x walker; frozen before step 8 "
                    "launches; the stage keeps running while the user decides (PLAN_rev1 A2-2)",
        "rule": DEFAULT_RULE,
        "actions": {"NS FIRE": "record, notify, STOP AND ASK; the stage keeps running (a kill loses it, PLAN_rev1 "
                               "A2-2)",
                    "NS NOT_FIRED": "continue, recorded",
                    "NS UNREADABLE": "record and notify as UNREADABLE (the decision-4 guard could not be read); "
                                     "neither a stop-and-ask nor a pass is recorded",
                    "B5 FIRE": "record, notify, STOP AND ASK (pilot2_lines.json early_read; PLAN_rev1 B5)",
                    "stall on trench / ledge_down, or T4 below its line": "record, notify (PLAN_rev1 Step-8 event "
                                                                          "table)"},
        "read_its": {"3000": "binding (decision 4)", "6000": "the same computation is a REPORT only (PLAN_rev1 reads "
                                                             "at 6000 too; decision 4 names 3000)"},
        "b5": {"source": "pilot2_lines.json early_read", "block": LN["early_read"]},
        "pilot2_lines_sha256": sha256_file(P2L),
        "tool": str(Path(__file__).resolve()),
        "command": "early_read.py --run <p2a site-stage run dir> --read-it 3000 --out results/step8/early_read_3000.json",
        "sha256": {k: sha256_file(p) for k, p in dep_files().items()},
        "code_sha": rc.code_sha(), "eval_sha": rc.eval_sha(),
        "validation": {"file": str(a.validation_record), "sha256": sha256_file(a.validation_record),
                       "summary": val.get("summary")},
        "oc": {"file": str(a.oc_record), "sha256": sha256_file(a.oc_record),
               "conjunction_fire_rate": {n: s["conjunction_fire_rate"] for n, s in oc["scenarios"].items()},
               "per_kind_fire_rate": {n: {k: {c: v["fire_rate"] for c, v in r["controls"].items()}
                                          for k, r in s["kinds"].items()} for n, s in oc["scenarios"].items()}},
        "oc_windows": (None if not a.oc_windows_record else
                       {"file": str(a.oc_windows_record), "sha256": sha256_file(a.oc_windows_record),
                        "conjunction_fire_rate": {w: x["conjunction_fire_rate"] for w, x in
                                                  json.loads(a.oc_windows_record.read_text())["windows"].items()}}),
        "provenance": {
            "decision": "CHARTER.md:711-713 (2026-10-30 decision 4)",
            "critique": "results/stop1b/diag/MEMO_CRITIQUE.md 2.4 (re-pin for the c6x walker), 2.7 (a null has no "
                        "skill gain by construction: the line tests the run against it, it forecasts nothing)",
            "null_family": "results/replan/scripts/t1_null_replay.py (P3-2 family; PLAN_rev1.md:61-64, 363-368)",
            "chain": "chain/pipeline_site.yaml p2a (8000 its, resume c6x, overlay B4 / loc / corridor, site DR, no "
                     "payload; MAX_INIT only in payload.training -> p2a starts U{0,1,2})",
            "window": "F19's own c6x -> p2a stage (main checkout 2026-10-21_23-06-12_seed19_X06_p2a_A15pB): "
                      "crab_failure_flat by 250-it bin 0.273 0.247 0.213 0.147 0.098 ...; the first bin within 20 % "
                      "of the its 1000-5000 median (0.11) is [1000, 1250)",
            "early_read_items": "PLAN_rev1.md:486-508 (Step 8 changes)",
        },
    }
    FROZEN.write_text(json.dumps(doc, indent=1) + "\n")
    print("FROZEN", FROZEN, "sha256", sha256_file(FROZEN))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
