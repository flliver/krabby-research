#!/usr/bin/env python3
"""Offline replay of the site reward / termination terms on saved eval rows (DESIGN §7.6; the repo's offline
reward-replay gate). CPU only, no Isaac: it reads the eval harness's ``--save-raw`` episodes and runs the SAME
arithmetic the env terms run (``mdp/site_task_math.py``, path-loaded).

    python replay_site_rewards.py                               # the T* default sets (below)
    python replay_site_rewards.py --row holes=<run dir> --row fh=<run dir>[@<layers.npz>] \\
        --degenerate holes --healthy fh --impact-ref fh [--ledge ld] --out result.json

A ROW is an eval run directory holding ``raw/episode_*.npz`` and ``metrics/episode_*.json`` (one row = one
``<scenario>/seedNNN/<stamp>``). A row's ``@layers.npz`` (``site_raster.dump_site_layers``, W4's ``site_rec``) makes
it a LAYERS row; without one it is a PROXY row.

Terms, per policy step (``dt`` from the npz)
--------------------------------------------
* contact ``c_f`` = ``foot_force_norm > 2 N`` now or at the previous saved step (the env filter reads the
  sensor's newest and oldest history slots, i.e. the previous PHYSICS step; the raw npz holds policy steps, so the
  replay's filter is the coarser "now or previous policy step");
* void ``sum_f c_f v_f``. LAYERS: ``v_f`` = the share of the 9 sole points (``sole_points``, heading from
  ``root_quat_w``) on a ``VOID_KINDS`` pixel of the dumped kind raster (``world_pixel``, nearest pixel) -- the env
  term exactly. PROXY (no raster): ``v_f = 1[terrain_z_f < -0.10]`` at the foot centre only. The depth is the
  site void ladder's floor (pits / trench 0.10 m deep at d = 0, DESIGN §3.3), which legacy field pits never reach
  (they are never void: ``field_hard``'s loaded feet read 5-12 cm, T*'s ``holes`` pits 0.20-0.38 m). DESIGN §8.5's
  field-row rule ``< -0.05`` (``--void-proxy-z -0.05``) is the holes statistic and is right on the holes row alone,
  but on ``field_hard`` it counts every legacy field pit as void. It is the interior test without the rim
  overhang, so it is a LOWER bound of the env term at rims and equal to it inside a pit;
* edge ``sum_f c_f 1[near_edge]`` on the dumped ``surface0`` (LAYERS only; ``n/a`` on a proxy row: the raw npz
  holds the surface under the foot centre, not 5 cm around it);
* blocker contact: ``n/a`` here (the raw npz holds no per-body horizontal force; gate e's recorder,
  ``site_rec.py --crash`` + ``attribution.py``, is where it is replayed);
* impact ``|root_ang_vel_b[:, :2]|`` against ``omega_lim``;
* the tracking reference (F19's two planar tracking terms, the scale every new term is read against):
  ``track_lin_vel_xy_exp`` = ``1.25 exp(-|c_xy - v_xy|^2 / 0.2^2)`` and ``penalty_tracking_error_l1`` =
  ``-2.0 |c_xy - v_xy|``, on ``cmd_applied`` and ``root_lin_vel_b``.

Sets: ``--healthy`` rows contribute their COMPLETED episodes (``termination_reason == schedule_complete``),
``--degenerate`` rows their FALLEN ones (``fall``), ``--ledge`` rows their completed ones, ``--impact-ref`` rows
their completed ones. Context sets (each row's other half) are reported too, never gated.

Pre-registered acceptance (DESIGN §7.6), printed and written to ``--out``:

* void / edge: degenerate mean >= 3 x healthy mean, on EPISODE means (never single steps); the per-step ``v_f``
  histogram is reported (rim overhang is quantised to whole 0.08 m pixels);
* void exactly 0 on every completed ``--ledge`` episode (``n/a`` without a ledge LAYERS row);
* impact: ``omega_lim = max(1.5, 1.25 x p99.9 of |omega_xy|)`` over the completed ``--impact-ref`` steps (or
  ``--omega-lim``); <= 0.01 of completed healthy episodes trigger; >= 0.5 of degenerate falls trigger >= 0.2 s
  before ``crab_failure``.

The default sets are T*'s (F19 p3b ``model_25992``) SEN0581 probe rows: the ``holes`` field row (89 / 100 falls)
as the degenerate set and ``field_hard`` es1 (88 / 100 completed) as the healthy set and the impact reference.
Both are field rows (no site layers), so they replay in PROXY mode.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
CAMP = HERE.parent
OMNI = CAMP.parents[1]                                     # .../crab_hex_omni_task
SITE_TASK_MATH_PY = OMNI / "mdp" / "site_task_math.py"
SITE_RASTER_PY = OMNI / "mdp" / "site_raster.py"
#: T*'s SEN0581 probe rows (``--save-raw``), the default replay sets.
S81_RUNS = OMNI / "experiments" / "2026-10-26_sen0581_cameras" / "probe_isaac" / "runs"
DEFAULT_ROWS = {
    "holes": S81_RUNS / "holes" / "holes__omni" / "seed001" / "2026-10-27_08-15-09",
    "field_hard": S81_RUNS / "field_hard" / "field_hard__omni" / "seed001" / "2026-10-27_08-41-37",
}
DEFAULT_HEALTHY = ("field_hard",)
DEFAULT_DEGENERATE = ("holes",)
DEFAULT_IMPACT_REF = ("field_hard",)

#: Episode outcomes (``metrics/episode_*.json`` ``termination_reason``).
COMPLETED, FALL = "schedule_complete", "fall"
#: The env terms' contact threshold (N) and the proxy void depth (m: the site void ladder's 0.10 m floor).
CONTACT_N = 2.0
VOID_PROXY_Z = -0.10
#: F19's planar tracking pair (``params/env.yaml``): weight, std / weight.
TRACK_EXP_W, TRACK_STD = 1.25, 0.2
TRACK_L1_W = -2.0
#: DESIGN §7.6 rules.
RATIO_MIN = 3.0
OMEGA_FLOOR, OMEGA_SCALE, OMEGA_Q = 1.5, 1.25, 0.999
IMPACT_HEALTHY_MAX = 0.01
IMPACT_FALL_MIN = 0.5
IMPACT_LEAD_S = 0.2
VF_BINS = (0.0, 1e-9, 0.25, 0.5, 0.75, 1.0 - 1e-9, 1.0)


def _load(path: Path, name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def site_task_math():
    return _load(SITE_TASK_MATH_PY, "site_teacher_site_task_math")


def site_raster():
    return _load(SITE_RASTER_PY, "site_teacher_site_raster")


# ------------------------------------------------------------------------------------------- loading
def yaw_from_quat(q: np.ndarray) -> np.ndarray:
    """``(T, 4)`` wxyz (IsaacLab) -> yaw (rad)."""
    w, x, y, z = (q[:, i].astype(np.float64) for i in range(4))
    return np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def episodes(row_dir: Path, limit: int | None = None) -> list[dict]:
    """``[{"name", "env_index", "reason", "npz"}]`` of a row, in episode order."""
    row_dir = Path(row_dir)
    out = []
    for p in sorted((row_dir / "raw").glob("episode_*.npz")):
        meta = json.loads((row_dir / "metrics" / f"{p.stem}.json").read_text())
        out.append({"name": p.stem, "env_index": int(meta.get("env_index", -1)),
                    "reason": str(meta.get("termination_reason")), "npz": p})
        if limit is not None and len(out) >= limit:
            break
    return out


class Raster:
    """A layers dump (``site_raster.load_layers_dump``) with nearest-pixel lookups (``world_pixel``)."""

    def __init__(self, path: Path):
        sr = site_raster()
        self.d = sr.load_layers_dump(path)
        if not self.d["site"]:
            raise ValueError(f"{path}: not a site layers dump (site=False)")
        self.frame = self.d["frame"]
        self.origins = self.d["terrain_origins"]
        self.kind = torch.as_tensor(self.d["kind"])
        self.surface0_m = torch.as_tensor(self.d["surface0"].astype(np.float32)) * float(self.frame.vs)

    def at(self, layer: torch.Tensor, x: torch.Tensor, y: torch.Tensor, off_value):
        gx, gy, on = site_raster().world_pixel(x, y, self.frame, torch.as_tensor(self.origins))
        v = layer[gx, gy]
        return torch.where(on, v, torch.full_like(v, off_value))


# ------------------------------------------------------------------------------------------- one episode
def replay_episode(npz: Path, raster: Raster | None, omega_lim: float | None = None,
                   void_proxy_z: float = VOID_PROXY_Z) -> dict:
    """Per-step term values of one saved episode (module docstring) plus its summary."""
    stm = site_task_math()
    with np.load(npz, allow_pickle=False) as z:
        ff = z["foot_force_norm"].astype(np.float32)                    # (T, 6)
        tz = z["terrain_z"].astype(np.float32)
        feet = z["foot_pos_w"][..., :2].astype(np.float32)               # (T, 6, 2)
        quat = z["root_quat_w"]
        w_xy = z["root_ang_vel_b"][:, :2].astype(np.float32)
        v_xy = z["root_lin_vel_b"][:, :2].astype(np.float32)
        c_xy = z["cmd_applied"][:, :2].astype(np.float32)
        cf = z["crab_failure"].astype(bool)
        dt = float(z["dt"])
    t_n = ff.shape[0]
    now = ff > CONTACT_N
    prev = np.concatenate((now[:1], now[:-1]), axis=0)
    contact = torch.as_tensor(now | prev)

    if raster is not None:
        feet_t = torch.as_tensor(feet)
        heading = torch.as_tensor(yaw_from_quat(quat).astype(np.float32))
        sole = stm.sole_points(feet_t, heading)                                         # (T, 6, 9, 2)
        kinds = raster.at(raster.kind, sole[..., 0], sole[..., 1], stm.KIND_GROUND)
        vf = stm.void_fraction(kinds)                                                   # (T, 6)
        ep_pts = stm.edge_points(feet_t)
        s0 = raster.at(raster.surface0_m, ep_pts[..., 0], ep_pts[..., 1], 0.0)
        edge = (contact.float() * stm.near_edge(s0).float()).sum(dim=1).numpy()
    else:
        vf = torch.as_tensor((tz < float(void_proxy_z)).astype(np.float32))
        edge = None
    void_f = contact.float() * vf
    void = void_f.sum(dim=1).numpy()
    err = np.linalg.norm(c_xy - v_xy, axis=1)
    track = TRACK_EXP_W * np.exp(-(err ** 2) / TRACK_STD ** 2)
    l1 = TRACK_L1_W * err
    omega = np.linalg.norm(w_xy, axis=1)
    fall_idx = int(np.argmax(cf)) if cf.any() else None
    loaded_vf = vf.numpy()[(now | prev)]                 # v_f on loaded feet only (the histogram's population)
    out = {
        "n_steps": t_n, "dt": dt, "fall_idx": fall_idx,
        "void": void, "edge": edge, "track": track, "l1": l1, "omega": omega, "loaded_vf": loaded_vf,
        "void_first": int(np.argmax(void > 0)) if (void > 0).any() else None,
    }
    if omega_lim is not None:
        out.update(impact_summary(omega, omega_lim, fall_idx, dt))
    return out


def impact_summary(omega: np.ndarray, omega_lim: float, fall_idx: int | None, dt: float) -> dict:
    """The impact termination's first trigger and its lead over ``crab_failure`` (seconds; None = no trigger)."""
    hit = omega > float(omega_lim)
    first = int(np.argmax(hit)) if hit.any() else None
    lead = None if (first is None or fall_idx is None) else (fall_idx - first) * dt
    return {"impact_first": first, "impact_lead_s": lead}


# ------------------------------------------------------------------------------------------- sets
def summarise(eps: list[dict], name: str) -> dict:
    """Episode-mean statistics of one set."""
    if not eps:
        return {"set": name, "n": 0}

    def ep_means(key):
        vals = [float(np.mean(e[key])) for e in eps if e[key] is not None]
        return np.asarray(vals, dtype=np.float64) if vals else None

    out = {"set": name, "n": len(eps), "n_steps": int(sum(e["n_steps"] for e in eps))}
    for key in ("void", "edge", "track", "l1"):
        m = ep_means(key)
        if m is None:
            out[key] = None
            continue
        out[key] = {"ep_mean": float(m.mean()), "ep_median": float(np.median(m)), "ep_max": float(m.max()),
                    "ep_frac_nonzero": float(np.mean(m > 0)) if key in ("void", "edge") else None}
    tr = out["track"]["ep_mean"]
    for key in ("void", "edge"):
        if out[key] is not None:
            # per unit penalty weight, the share of F19's tracking income (a weight W costs W x this)
            out[key]["per_unit_w_vs_track_income"] = out[key]["ep_mean"] / tr if tr > 0 else None
    vf = np.concatenate([e["loaded_vf"] for e in eps]) if eps else np.zeros(0)
    hist, _ = np.histogram(vf, bins=np.asarray(VF_BINS))
    out["loaded_vf_hist"] = {"bins": list(VF_BINS), "counts": [int(h) for h in hist], "n": int(vf.size)}
    firsts = [e["void_first"] * e["dt"] for e in eps if e["void_first"] is not None]
    out["void_first_s_median"] = float(np.median(firsts)) if firsts else None
    lead = [e["fall_idx"] - e["void_first"] for e in eps if e["fall_idx"] is not None and e["void_first"] is not None]
    out["void_first_to_fall_s_median"] = float(np.median(lead) * eps[0]["dt"]) if lead else None
    if "impact_first" in eps[0]:
        trig = [e["impact_first"] is not None for e in eps]
        out["impact_trigger_frac"] = float(np.mean(trig))
        falls = [e for e in eps if e["fall_idx"] is not None]
        if falls:
            ok = [e["impact_lead_s"] is not None and e["impact_lead_s"] >= IMPACT_LEAD_S - 1e-9 for e in falls]
            out["impact_lead_ok_frac_of_falls"] = float(np.mean(ok))
            leads = [e["impact_lead_s"] for e in falls if e["impact_lead_s"] is not None]
            out["impact_lead_s_median"] = float(np.median(leads)) if leads else None
    om = np.concatenate([e["omega"] for e in eps])
    out["omega_xy"] = {"p50": float(np.quantile(om, 0.5)), "p99": float(np.quantile(om, 0.99)),
                       "p999": float(np.quantile(om, 0.999)), "max": float(om.max())}
    ep_max = np.asarray([float(e["omega"].max()) for e in eps])
    out["omega_xy_ep_max"] = {"p50": float(np.quantile(ep_max, 0.5)), "p90": float(np.quantile(ep_max, 0.9)),
                              "p99": float(np.quantile(ep_max, 0.99)), "max": float(ep_max.max())}
    if any(e["fall_idx"] is not None for e in eps):
        pre = [float(e["omega"][max(0, e["fall_idx"] - 25): e["fall_idx"] + 1].max()) for e in eps
               if e["fall_idx"] is not None]
        out["omega_xy_max_last_0p5s_before_fall_median"] = float(np.median(pre))
    return out


def ratio_check(deg: dict, healthy: dict, key: str) -> dict:
    """``deg >= 3 x healthy`` on episode means; ``n/a`` when either side lacks the term."""
    if deg.get(key) is None or healthy.get(key) is None:
        return {"verdict": "n/a", "why": f"{key} not computable on these rows (no layers dump)"}
    d, h = deg[key]["ep_mean"], healthy[key]["ep_mean"]
    ratio = math.inf if h == 0.0 and d > 0.0 else (d / h if h > 0 else None)
    ok = ratio is not None and ratio >= RATIO_MIN
    return {"verdict": "PASS" if ok else "FAIL", "degenerate_ep_mean": d, "healthy_ep_mean": h,
            "ratio": None if ratio is None else (ratio if math.isfinite(ratio) else "inf"), "rule": f">= {RATIO_MIN}"}


# ------------------------------------------------------------------------------------------- main
def _parse_row(text: str) -> tuple[str, Path, Path | None]:
    name, sep, rest = text.partition("=")
    if not sep or not name:
        raise argparse.ArgumentTypeError(f"--row must be name=<run dir>[@<layers.npz>], got {text!r}")
    run, _, layers = rest.partition("@")
    return name, Path(run), (Path(layers) if layers else None)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--row", action="append", type=_parse_row, default=None,
                    help="name=<run dir>[@<layers.npz>] (repeatable; default: T*'s holes + field_hard rows)")
    ap.add_argument("--healthy", action="append", default=None)
    ap.add_argument("--degenerate", action="append", default=None)
    ap.add_argument("--ledge", action="append", default=[])
    ap.add_argument("--impact-ref", action="append", default=None)
    ap.add_argument("--omega-lim", type=float, default=None, help="override the DESIGN §7.6 rule")
    ap.add_argument("--void-proxy-z", type=float, default=VOID_PROXY_Z,
                    help="proxy rows: terrain_z below this (m) is void (module docstring)")
    ap.add_argument("--max-episodes", type=int, default=None)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)

    rows = {n: (r, l) for n, r, l in a.row} if a.row else {n: (p, None) for n, p in DEFAULT_ROWS.items()}
    healthy = a.healthy or (list(DEFAULT_HEALTHY) if not a.row else [])
    degenerate = a.degenerate or (list(DEFAULT_DEGENERATE) if not a.row else [])
    impact_ref = a.impact_ref or (list(DEFAULT_IMPACT_REF) if not a.row else healthy)
    for n in (*healthy, *degenerate, *a.ledge, *impact_ref):
        if n not in rows:
            raise SystemExit(f"unknown row {n!r}; rows: {sorted(rows)}")

    meta = {n: episodes(r, a.max_episodes) for n, (r, _l) in rows.items()}
    rasters = {n: (Raster(l) if l is not None else None) for n, (_r, l) in rows.items()}

    # omega_lim from the completed impact-reference steps (DESIGN §7.6), before any gated read
    if a.omega_lim is None:
        om = [replay_episode(e["npz"], None)["omega"] for n in impact_ref for e in meta[n] if e["reason"] == COMPLETED]
        if not om:
            raise SystemExit("no completed impact-reference episodes: pass --omega-lim")
        p999 = float(np.quantile(np.concatenate(om), OMEGA_Q))
        omega_lim = max(OMEGA_FLOOR, OMEGA_SCALE * p999)
        omega_src = {"rule": f"max({OMEGA_FLOOR}, {OMEGA_SCALE} x p99.9)", "p999": p999, "rows": impact_ref}
    else:
        omega_lim, omega_src = float(a.omega_lim), {"rule": "--omega-lim"}

    replayed = {n: [dict(replay_episode(e["npz"], rasters[n], omega_lim, a.void_proxy_z), reason=e["reason"],
                         env_index=e["env_index"]) for e in meta[n]] for n in rows}
    sets = {}
    for n, eps in replayed.items():
        sets[f"{n}:completed"] = summarise([e for e in eps if e["reason"] == COMPLETED], f"{n}:completed")
        sets[f"{n}:fallen"] = summarise([e for e in eps if e["reason"] == FALL], f"{n}:fallen")

    def pooled(names, reason):
        eps = [e for n in names for e in replayed[n] if e["reason"] == reason]
        return summarise(eps, "+".join(names) + f":{reason}")

    h = pooled(healthy, COMPLETED) if healthy else None
    d = pooled(degenerate, FALL) if degenerate else None
    acc = {}
    if h is not None and d is not None:
        acc["void_3x"] = ratio_check(d, h, "void")
        acc["edge_3x"] = ratio_check(d, h, "edge")
        acc["blocker_3x"] = {"verdict": "n/a", "why": "no per-body horizontal force in the raw npz (gate e's "
                                                         "crash recorder replays it)"}
        hi = h.get("impact_trigger_frac")
        fo = d.get("impact_lead_ok_frac_of_falls")
        acc["impact_healthy"] = {"verdict": "PASS" if hi is not None and hi <= IMPACT_HEALTHY_MAX else "FAIL",
                                 "trigger_frac": hi, "rule": f"<= {IMPACT_HEALTHY_MAX}"}
        acc["impact_falls"] = {"verdict": "PASS" if fo is not None and fo >= IMPACT_FALL_MIN else "FAIL",
                               "lead_ok_frac": fo, "rule": f">= {IMPACT_FALL_MIN} of falls trigger >= "
                                                           f"{IMPACT_LEAD_S} s before crab_failure"}
    if a.ledge:
        led = [e for n in a.ledge for e in replayed[n] if e["reason"] == COMPLETED]
        proxy = [n for n in a.ledge if rasters[n] is None]
        if proxy:
            acc["ledge_void_zero"] = {"verdict": "n/a", "why": f"ledge rows {proxy} have no layers dump"}
        else:
            nz = [e["env_index"] for e in led if float(np.max(e["void"], initial=0.0)) != 0.0]
            acc["ledge_void_zero"] = {"verdict": "PASS" if led and not nz else "FAIL", "n": len(led),
                                      "nonzero_env_index": nz}
    else:
        acc["ledge_void_zero"] = {"verdict": "n/a", "why": "no --ledge row (T* step-6 site rows not run yet)"}

    report = {
        "rows": {n: {"dir": str(r), "layers": None if l is None else str(l),
                     "mode": "layers" if l is not None else f"proxy (void = terrain_z < {a.void_proxy_z} at the foot "
                                                              "centre)"}
                 for n, (r, l) in rows.items()},
        "healthy": healthy, "degenerate": degenerate, "ledge": a.ledge,
        "omega_lim": omega_lim, "omega_lim_source": omega_src,
        "tracking_reference": {"track_lin_vel_xy_exp": {"weight": TRACK_EXP_W, "std": TRACK_STD},
                               "penalty_tracking_error_l1": {"weight": TRACK_L1_W}},
        "pooled": {"healthy": h, "degenerate": d},
        "sets": sets,
        "acceptance": acc,
    }
    text = json.dumps(report, indent=1, default=float)
    if a.out is not None:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text + "\n")
    _print(report)
    return 0


def _fmt(x, nd=4):
    return "n/a" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def _print(r: dict) -> None:
    print(f"[REPLAY] omega_lim = {r['omega_lim']:.3f} rad/s ({r['omega_lim_source']})")
    print(f"{'set':28s} {'n':>4s} {'void':>8s} {'void>0':>7s} {'edge':>8s} {'track':>7s} {'l1':>8s} "
          f"{'void/trk':>9s} {'imp_trig':>8s} {'imp_lead':>8s}")
    for name, s in r["sets"].items():
        if not s.get("n"):
            continue
        v, e = s["void"], s["edge"]
        print(f"{name:28s} {s['n']:4d} {_fmt(v['ep_mean']):>8s} {_fmt(v['ep_frac_nonzero'], 2):>7s} "
              f"{_fmt(e['ep_mean'] if e else None):>8s} {_fmt(s['track']['ep_mean'], 3):>7s} "
              f"{_fmt(s['l1']['ep_mean'], 3):>8s} {_fmt(v.get('per_unit_w_vs_track_income')):>9s} "
              f"{_fmt(s.get('impact_trigger_frac'), 2):>8s} {_fmt(s.get('impact_lead_ok_frac_of_falls'), 2):>8s}")
    for k, v in r["acceptance"].items():
        print(f"[ACCEPT] {k}: {json.dumps(v, default=float)}")


if __name__ == "__main__":
    raise SystemExit(main())
