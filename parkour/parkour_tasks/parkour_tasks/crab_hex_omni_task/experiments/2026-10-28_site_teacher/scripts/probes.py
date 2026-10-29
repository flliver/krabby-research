#!/usr/bin/env python3
"""CPU probes of a teacher on a row's observation bank (DESIGN §8.3; gate d / STOP 1; no Isaac).

    probes.py --ckpt CKPT --bank-dir STAMP/site_rec --kind KIND [--ref-bank-dir SUITE_STAMP/site_rec]
              [--ig] [--ig-steps 64] [--ig-max-states 512] --out J

Every number is taken on the EVAL forward (``teacher_load.eval_forward``: estimator-written priv_explicit at the
network offsets, ``hist_encoding=True``) -- the network the harness runs.

* SCAN SALIENCY (decisive input of gate d): ``S(x) = sum_{i in terrain_slice} sum_d |da_d / dx_i|`` per state.
  HAZARD state: some terrain-column sample point -- the scan grid (``obs_layout.scan_grid_points``, body yaw about
  the root) and, under v2, the foot patches (``patch_offsets`` about each foot, body yaw) -- lies on a cell of the
  row's hazard kind. NO-HAZARD state: every sample point is ``KIND_GROUND``. Phase bins from the foot forces
  (> 1 N = stance): tripod A {FL, MR, RL}, tripod B {FR, ML, RR}, all six, other. ``contrast = sum_b w_b
  mean_haz,b(S) / sum_b w_b mean_nohaz,b(S)``, ``w_b`` the hazard states' bin shares; a bin with no reference
  state is dropped (listed). GATE-D DEFINITION (CHARTER 2026-10-29 STOP 0, before any new-teacher number; layout-
  free, the same for every network): a HAZARD state is a MOVING-command state with a hazard cell within
  ``D_NEAR_M`` of a foot (:func:`gate_d_classes`; on ``DROP_KINDS`` the hazard cell is one more than
  ``LEDGE_DROP_M`` below the root's cell -- the drop, not the pad); the reference pool is ALWAYS the suite bank's
  (``--ref-bank-dir``, required, the teacher's own: its width is checked) moving states. Report only: the within-row
  contrast against the row's moving states with no hazard within ``D_FAR_M`` of any foot
  (``saliency_within_row_report``) and the pre-STOP-0 definition (own scan window, own no-hazard pool topped up from
  the suite below 2000 states; ``saliency_legacy_report``). A non-site reference bank (its ``layers.npz`` has
  ``site`` False) has no kind raster: every one of its states is a no-hazard state.
* IG SHARES (report-only, ``--ig``): baseline = the ``flat`` terrain block (``obs_layout.flat_reading`` from the
  bank's ``scan_z`` = scanner z and ``level_root``) with the bank's per-column means elsewhere; ``--ig-steps``
  midpoint Riemann steps; ``|IG|`` summed over the action dims; group shares over the TRUE blocks
  (``obs_layout.blocks``), per row and phase bin; completeness (``sum_i IG_d,i = a_d(x) - a_d(b)``) checked to
  1e-3 and reported.
* FLAT COUNTERFACTUAL: ``||a(x) - a(x with terrain = ablate_terrain(., "flat"))||_2`` on hazard vs no-hazard.

The bank (``site_rec.py --banks``) holds per sampled state: ``obs`` (raw, before the estimator write), ``root_pos_w``,
``root_quat_w``, ``foot_pos_w`` (FEET order), ``foot_force`` (N), ``scan_z``, ``level_root``. The row's layers dump
(``layers.npz``) gives the kind raster (``attribution.Raster``).
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent


def _load(path: Path, name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


TL = _load(HERE / "teacher_load.py", "site_teacher_teacher_load")
AT = _load(HERE / "attribution.py", "site_teacher_attribution")

STANCE_N = 1.0
#: FEET order (FL, FR, ML, MR, RL, RR): tripod A = {FL, MR, RL}, tripod B = {FR, ML, RR}.
TRIPOD_A = (0, 3, 4)
TRIPOD_B = (1, 2, 5)
BINS = ("tripod_a", "tripod_b", "all_six", "other")
REF_MIN_STATES = 2000
IG_STEPS = 64
IG_COMPLETENESS_TOL = 1e-3


# ------------------------------------------------------------------------------------------- state classes
def phase_bins(foot_force) -> np.ndarray:
    """(n,) int index into :data:`BINS` from the six foot force norms (n, 6)."""
    st = np.asarray(foot_force) > STANCE_N
    a = np.zeros(st.shape[1], bool)
    a[list(TRIPOD_A)] = True
    b = ~a
    out = np.full(st.shape[0], 3, np.int64)
    out[(st == a).all(1)] = 0
    out[(st == b).all(1)] = 1
    out[st.all(1)] = 2
    return out


def sample_points(layout_name: str, root_xy, yaw, foot_xy=None) -> np.ndarray:
    """(n, P, 2) world xy of every terrain-column sample point: the scan grid about the root (body yaw) and, under
    v2, the 6 x 25 foot-patch points about each foot."""
    ol = TL.obs_layout()
    grid = np.asarray(ol.scan_grid_points(layout_name), np.float64)          # (G, 2)
    c, s = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
    pts = [np.stack([root_xy[:, :1] + c * grid[None, :, 0] - s * grid[None, :, 1],
                     root_xy[:, 1:2] + s * grid[None, :, 0] + c * grid[None, :, 1]], -1)]
    if layout_name == "v2":
        if foot_xy is None:
            raise ValueError("v2 sample points need the foot positions")
        off = np.asarray(ol.patch_offsets(), np.float64)                     # (25, 2)
        fx, fy = foot_xy[..., 0][:, :, None], foot_xy[..., 1][:, :, None]    # (n, 6, 1)
        c3, s3 = c[:, :, None], s[:, :, None]
        px = fx + c3 * off[None, None, :, 0] - s3 * off[None, None, :, 1]
        py = fy + s3 * off[None, None, :, 0] + c3 * off[None, None, :, 1]
        pts.append(np.stack([px, py], -1).reshape(len(yaw), -1, 2))
    return np.concatenate(pts, 1)


#: gate d (CHARTER 2026-10-29 STOP 0): MOVING-command states only (|cmd_xy| > MOVING_CMD); the reference pool is
#: always the suite bank's moving states (``probe_row``). GATE_D_WINDOW is the window ``hazard_classes`` uses for
#: the network-independent window reads (tests, reports); gate d's own classes are foot-distance based
GATE_D_WINDOW = "v1"
MOVING_CMD = 0.05
#: kinds whose hazard state is "a window point on a cell more than LEDGE_DROP_M below the root's cell" (the drop the
#: attribution's ledge_down rule reads) instead of "a window point on the kind's pixels" (the pad disc itself)
DROP_KINDS = ("ledge_down",)


#: gate d's hazard state (CHARTER 2026-10-29 STOP 0, second review): a hazard cell within D_NEAR of a foot (about
#: two steps ahead at 0.25 m/s); the report-only within-row reference: no hazard cell within D_FAR of any foot
D_NEAR_M = 0.5
D_FAR_M = 1.2


def moving_mask(bank: dict) -> np.ndarray:
    return np.linalg.norm(np.asarray(bank["vel_command_b"], np.float64)[:, :2], axis=1) > MOVING_CMD


def _disc_offsets(radius: float, pitch: float) -> tuple[np.ndarray, np.ndarray]:
    """(P, 2) offsets on a ``pitch`` grid within ``radius`` (centre included) and their radii, nearest first."""
    k = int(np.ceil(radius / pitch))
    g = np.arange(-k, k + 1) * pitch
    xx, yy = np.meshgrid(g, g, indexing="ij")
    off = np.stack([xx.ravel(), yy.ravel()], 1)
    r = np.linalg.norm(off, axis=1)
    keep = r <= radius + 1e-9
    o = np.argsort(r[keep], kind="stable")
    return off[keep][o], r[keep][o]


def hazard_foot_distance(bank: dict, kind: str, R, *, radius: float = D_FAR_M, batch: int = 256) -> np.ndarray:
    """(n,) the smallest distance (m, on the raster pitch) from any foot to a HAZARD cell within ``radius``, inf when
    none: a cell of the kind's hazard pixels, or on :data:`DROP_KINDS` a cell more than ``LEDGE_DROP_M`` below the
    root's cell (the drop; the pad itself is not the hazard). Layout-free: it reads only the raster and the feet."""
    off, rad = _disc_offsets(radius, float(R.hs))
    feet = np.asarray(bank["foot_pos_w"], np.float64)[..., :2]                       # (n, 6, 2)
    root = np.asarray(bank["root_pos_w"], np.float64)[:, :2]
    hk = [R.K[n] for n in AT.HAZARD_PIXEL_KINDS[kind]]
    out = np.full(len(feet), np.inf)
    for i in range(0, len(feet), batch):
        f = feet[i:i + batch]
        px = f[:, :, None, 0] + off[None, None, :, 0]                                # (b, 6, P)
        py = f[:, :, None, 1] + off[None, None, :, 1]
        if kind in DROP_KINDS:
            lr = R.level_at(root[i:i + batch, 0], root[i:i + batch, 1])[:, None, None]
            hit = R.level_at(px, py) < lr - AT.LEDGE_DROP_M
        else:
            hit = np.isin(R.kind_at(px, py), hk)
        any_hit = hit.any(axis=(1))                                                  # (b, P): any foot
        first = np.where(any_hit.any(1), np.argmax(any_hit, axis=1), -1)
        out[i:i + batch] = np.where(first >= 0, rad[np.clip(first, 0, None)], np.inf)
    return out


def gate_d_classes(bank: dict, kind: str, R) -> tuple[np.ndarray, np.ndarray]:
    """(cls, dist): 1 = moving and a hazard cell within D_NEAR_M of a foot; 0 = moving and none within D_FAR_M
    (the report-only within-row reference); -1 otherwise."""
    d = hazard_foot_distance(bank, kind, R)
    mov = moving_mask(bank)
    cls = np.where(mov & (d <= D_NEAR_M + 1e-9), 1, np.where(mov & ~np.isfinite(d), 0, -1))
    return cls, d


def hazard_classes(bank: dict, layout_name: str, kind: str, R) -> np.ndarray:
    """(n,) int: 1 hazard, 0 no-hazard (every point KIND_GROUND), -1 neither (other features in the window).
    ``layout_name`` picks the window (gate d passes :data:`GATE_D_WINDOW` for every network)."""
    yaw = AT.quat_yaw(bank["root_quat_w"])
    root = np.asarray(bank["root_pos_w"], np.float64)[:, :2]
    pts = sample_points(layout_name, root, yaw, np.asarray(bank["foot_pos_w"], np.float64)[..., :2])
    k = R.kind_at(pts[..., 0], pts[..., 1])
    if kind in DROP_KINDS:
        lv = R.level_at(pts[..., 0], pts[..., 1])
        haz = (lv < R.level_at(root[:, 0], root[:, 1])[:, None] - AT.LEDGE_DROP_M).any(1)
    else:
        hk = [R.K[n] for n in AT.HAZARD_PIXEL_KINDS[kind]]
        haz = np.isin(k, hk).any(1)
    clean = (k == R.K.get("KIND_GROUND", 0)).all(1)
    return np.where(haz, 1, np.where(clean, 0, -1))


# ------------------------------------------------------------------------------------------- gradients
def saliency(actor, estimator, layout, x, terrain: slice, batch: int = 512) -> np.ndarray:
    """(n,) ``sum_{i in terrain} sum_d |da_d/dx_i|`` on the eval forward (one backward per action dim; states are
    independent in the network, so the batch-sum gradient is the per-state gradient)."""
    import torch  # noqa: PLC0415

    out = []
    for i in range(0, x.shape[0], batch):
        xb = x[i:i + batch].clone().requires_grad_(True)
        a = TL.eval_forward(actor, estimator, layout, xb)
        s = torch.zeros(xb.shape[0], dtype=torch.float64)
        for d in range(a.shape[1]):
            (g,) = torch.autograd.grad(a[:, d].sum(), xb, retain_graph=d < a.shape[1] - 1)
            s += g[:, terrain].abs().sum(1).double()
        out.append(s.numpy())
    return np.concatenate(out) if out else np.zeros(0)


def integrated_gradients(actor, estimator, layout, x, base, steps: int = IG_STEPS):
    """``(|IG| summed over action dims (n, W), completeness max |sum_i IG_d,i - (a_d(x) - a_d(b))|)``; midpoint
    Riemann sum over ``steps``."""
    import torch  # noqa: PLC0415

    n, W = x.shape
    grads = None
    for k in range(steps):
        al = (k + 0.5) / steps
        xb = (base + al * (x - base)).clone().requires_grad_(True)
        a = TL.eval_forward(actor, estimator, layout, xb)
        if grads is None:
            grads = torch.zeros(a.shape[1], n, W, dtype=torch.float64)
        for d in range(a.shape[1]):
            (g,) = torch.autograd.grad(a[:, d].sum(), xb, retain_graph=d < a.shape[1] - 1)
            grads[d] += g.double()
    ig = grads / steps * (x - base).double()[None]                           # (D, n, W)
    with torch.no_grad():
        fx = TL.eval_forward(actor, estimator, layout, x).double()
        fb = TL.eval_forward(actor, estimator, layout, base).double()
    comp = (ig.sum(2).T - (fx - fb)).abs().max().item()
    return ig.abs().sum(0).numpy(), comp


def flat_counterfactual(actor, estimator, layout, x, flat_value) -> np.ndarray:
    """(n,) ``||a(x) - a(x_flat)||_2`` with the terrain block replaced by ``ablate_terrain(., "flat")``."""
    import torch  # noqa: PLC0415

    ol = TL.obs_layout()
    ts = ol.terrain_slice(layout.name)
    xf = x.clone()
    xf[:, ts] = ol.ablate_terrain(x[:, ts], "flat", flat_value=flat_value.reshape(-1, 1))
    with torch.no_grad():
        return (TL.eval_forward(actor, estimator, layout, x) - TL.eval_forward(actor, estimator, layout, xf)
                ).norm(dim=1).numpy()


def contrast(S: np.ndarray, cls: np.ndarray, bins: np.ndarray, ref_S=None, ref_bins=None) -> dict:
    """The phase-matched hazard / no-hazard saliency ratio (docstring); ``ref_*`` = an extra no-hazard pool."""
    haz = cls == 1
    nh_S, nh_b = S[cls == 0], bins[cls == 0]
    if ref_S is not None:
        nh_S, nh_b = np.concatenate([nh_S, ref_S]), np.concatenate([nh_b, ref_bins])
    out = {"n_hazard": int(haz.sum()), "n_ref": int(len(nh_S)), "bins": {}, "dropped_bins": []}
    if not haz.any():
        out.update(contrast=None, why="no hazard state in the bank")
        return out
    num = den = 0.0
    for b, name in enumerate(BINS):
        hb = haz & (bins == b)
        w = hb.sum() / haz.sum()
        rb = nh_b == b
        rec = {"w": float(w), "n_hazard": int(hb.sum()), "n_ref": int(rb.sum())}
        if hb.any():
            rec["mean_hazard"] = float(S[hb].mean())
        if rb.any():
            rec["mean_ref"] = float(nh_S[rb].mean())
        out["bins"][name] = rec
        if w == 0:
            continue
        if not rb.any():
            out["dropped_bins"].append(name)
            continue
        num += w * rec["mean_hazard"]
        den += w * rec["mean_ref"]
    out["contrast"] = (num / den) if den > 0 else None
    return out


# ------------------------------------------------------------------------------------------- the bank
def load_bank(bank_dir: Path) -> dict:
    """Every ``bank_w*.npz`` of a recorder dir, concatenated (the recorder's ``meta.json`` must be complete)."""
    bank_dir = Path(bank_dir)
    meta = json.loads((bank_dir / "meta.json").read_text())
    if not meta.get("complete"):
        raise ValueError(f"{bank_dir}: recorder meta.json not complete")
    parts = []
    for f in sorted(bank_dir.glob("bank_w*.npz")):
        with np.load(f) as z:
            parts.append({k: z[k] for k in z.files})
    if not parts:
        raise ValueError(f"{bank_dir}: no bank_w*.npz (the row did not run with --banks)")
    bank = {k: np.concatenate([p[k] for p in parts], 0) for k in parts[0]}
    if "alive" in bank:                      # an env frozen out after its episode ended is not a policy state
        keep = bank["alive"].astype(bool)
        bank = {k: v[keep] for k, v in bank.items()}
    return bank


def probe_row(ckpt: Path, bank_dir: Path, kind: str, *, layers: Path | None = None, ref_bank_dir: Path | None = None,
              ig: bool = False, ig_steps: int = IG_STEPS, ig_max_states: int = 512, seed: int = 0) -> dict:
    import torch  # noqa: PLC0415

    actor, est, layout = TL.load(ckpt)
    for p in (*actor.parameters(), *est.parameters()):
        p.requires_grad_(False)
    ol = TL.obs_layout()
    bank = load_bank(bank_dir)
    R = AT.Raster.from_dump(Path(layers) if layers else Path(bank_dir) / "layers.npz")
    x = torch.as_tensor(np.asarray(bank["obs"], np.float32))
    if x.shape[1] != layout.width:
        raise ValueError(f"bank obs width {x.shape[1]} != the checkpoint's layout width {layout.width}")
    ts = ol.terrain_slice(layout.name)
    mov = moving_mask(bank)
    cls_own = hazard_classes(bank, layout.name, kind, R)                         # the network's own window (report)
    cls, dist = gate_d_classes(bank, kind, R)                                    # gate d: near a foot, moving only
    bins = phase_bins(bank["foot_force"])
    S = saliency(actor, est, layout, x, ts)
    if ref_bank_dir is None:
        raise ValueError("gate d needs --ref-bank-dir (the suite es1 bank: the common reference pool)")
    rb = load_bank(ref_bank_dir)
    if np.asarray(rb["obs"]).shape[1] != layout.width:
        raise ValueError(f"reference bank obs width {np.asarray(rb['obs']).shape[1]} != the checkpoint's "
                         f"{layout.width} (each teacher is read against ITS OWN suite es1 bank)")
    # the suite-row pool (DESIGN 8.3) is a ring / field bank: site_rec.py writes its layers.npz with site False
    # (no kind raster; Raster.from_dump refuses it), so every one of its states is a no-hazard state
    lp = Path(ref_bank_dir) / "layers.npz"
    Rr = AT.Raster.from_dump(lp) if lp.is_file() and AT.site_raster().load_layers_dump(lp)["site"] else None
    rx = torch.as_tensor(np.asarray(rb["obs"], np.float32))
    rcls = hazard_classes(rb, GATE_D_WINDOW, kind, Rr) if (Rr is not None and Rr.K) else np.zeros(len(rx), int)
    rkeep = (rcls == 0) & moving_mask(rb)
    ref_S_all = saliency(actor, est, layout, rx[(rcls == 0)], ts)               # every no-hazard suite state
    ref_mov = moving_mask(rb)[rcls == 0]
    ref_bins_all = phase_bins(rb["foot_force"])[rcls == 0]
    ref = {"used": True, "dir": str(ref_bank_dir), "n": int(rkeep.sum()), "site_raster": Rr is not None,
           "rule": "always the suite bank's moving no-hazard states (CHARTER 2026-10-29 STOP 0)"}
    # gate d: hazard pool = the row's moving states with a hazard within D_NEAR of a foot; reference = the suite's
    # moving states ONLY; the within-row far reference (no hazard within D_FAR of any foot) is REPORT ONLY
    sal = contrast(S, np.where(cls == 1, 1, -1), bins, ref_S_all[ref_mov], ref_bins_all[ref_mov])
    sal["definition"] = {"hazard": f"moving, hazard cell within {D_NEAR_M} m of a foot", "moving_cmd": MOVING_CMD,
                         "drop_kinds": list(DROP_KINDS), "reference": "suite bank moving states",
                         "within_row_far_m": D_FAR_M}
    sal_row = contrast(S, cls, bins)
    sal_row["report_only"] = True
    # the pre-STOP-0 definition (own window, every command, own no-hazard pool + suite top-up): REPORT ONLY
    legacy_ref = (cls_own == 0).sum() < REF_MIN_STATES
    sal_legacy = contrast(S, cls_own, bins, ref_S_all if legacy_ref else None, ref_bins_all if legacy_ref else None)
    out = {"ckpt": str(ckpt), "bank": str(bank_dir), "kind": kind, "layout": layout.name,
           "hist_frames": layout.hist_frames, "terrain_slice": [ts.start, ts.stop], "n_states": int(len(x)),
           "n_moving": int(mov.sum()), "n_hazard": int((cls == 1).sum()), "n_no_hazard": int((cls == 0).sum()),
           "reference_pool": ref, "saliency": sal, "saliency_within_row_report": sal_row,
           "saliency_legacy_report": sal_legacy,
           "hazard_distance_m": {"p10": float(np.quantile(dist[mov & np.isfinite(dist)], 0.1))
                                 if (mov & np.isfinite(dist)).any() else None,
                                 "n_moving_within_far": int((mov & np.isfinite(dist)).sum())},
           "saliency_means": {"hazard": float(S[cls == 1].mean()) if (cls == 1).any() else None,
                              "no_hazard": float(S[cls == 0].mean()) if (cls == 0).any() else None}}
    fv = ol.flat_reading(torch.as_tensor(np.asarray(bank["scan_z"], np.float32)),
                         torch.as_tensor(np.asarray(bank["level_root"], np.float32)), layout.name)
    cf = flat_counterfactual(actor, est, layout, x, fv)
    out["flat_counterfactual"] = {"hazard_mean": float(cf[cls == 1].mean()) if (cls == 1).any() else None,
                                  "no_hazard_mean": float(cf[cls == 0].mean()) if (cls == 0).any() else None,
                                  "hazard_median": float(np.median(cf[cls == 1])) if (cls == 1).any() else None,
                                  "no_hazard_median": float(np.median(cf[cls == 0])) if (cls == 0).any() else None}
    if ig:
        rng = np.random.default_rng(seed)
        pick = np.sort(rng.choice(len(x), size=min(ig_max_states, len(x)), replace=False))
        base = x.mean(0, keepdim=True).expand(len(pick), -1).clone()
        base[:, ts] = fv[pick].reshape(-1, 1).expand(-1, ts.stop - ts.start)
        att, comp = integrated_gradients(actor, est, layout, x[pick], base, ig_steps)
        out["ig"] = ig_shares(att, layout.name, bins[pick], cls[pick])
        out["ig"].update(steps=ig_steps, n_states=int(len(pick)), completeness_max_abs=comp,
                         completeness_ok=bool(comp <= IG_COMPLETENESS_TOL), report_only=True)
    return out


def ig_shares(att: np.ndarray, layout_name: str, bins: np.ndarray, cls: np.ndarray) -> dict:
    """Group shares of ``|IG|`` over the TRUE blocks, overall, per phase bin and per hazard class."""
    sl = TL.obs_layout().block_slices(layout_name)

    def shares(m):
        tot = att[m].sum()
        return {k: (float(att[m][:, s].sum() / tot) if tot > 0 else None) for k, s in sl.items()}
    out = {"blocks": {k: [s.start, s.stop] for k, s in sl.items()}, "all": shares(np.ones(len(att), bool)),
           "by_bin": {BINS[b]: shares(bins == b) for b in range(len(BINS)) if (bins == b).any()},
           "by_class": {n: shares(cls == c) for c, n in ((1, "hazard"), (0, "no_hazard")) if (cls == c).any()}}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--bank-dir", type=Path, required=True)
    ap.add_argument("--kind", required=True)
    ap.add_argument("--layers", type=Path, default=None)
    ap.add_argument("--ref-bank-dir", type=Path, default=None)
    ap.add_argument("--ig", action="store_true")
    ap.add_argument("--ig-steps", type=int, default=IG_STEPS)
    ap.add_argument("--ig-max-states", type=int, default=512)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    res = probe_row(a.ckpt, a.bank_dir, a.kind, layers=a.layers, ref_bank_dir=a.ref_bank_dir, ig=a.ig,
                    ig_steps=a.ig_steps, ig_max_states=a.ig_max_states)
    if a.out:
        a.out.write_text(json.dumps(res, indent=1, default=float))
    s = res["saliency"]
    print(f"PROBES kind={a.kind} layout={res['layout']} n={res['n_states']} hazard={res['n_hazard']} "
          f"ref={s['n_ref']} contrast={s.get('contrast')} dropped={s['dropped_bins']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
