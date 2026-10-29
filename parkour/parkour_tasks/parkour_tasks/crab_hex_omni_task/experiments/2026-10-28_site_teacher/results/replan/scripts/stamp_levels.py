"""Probe C (2): stamp level-0 / level-1 site tiles on CPU and measure them; propose and check a B4 bottom rung.

The terrain modules are path-loaded with the unit tests' inert package stubs (tests/unit/fixtures/
gen_omni_ring_golden.py::load_terrain_modules, the same loader tests/unit/test_site_terrain.py uses): no pxr, no Kit.
cfg = the pilot's sub-terrain cfg (params/env.yaml:570-612: hs 0.08, vs 0.005, clear_radius 1.7, ring_outer 4.8,
field_margin 0.16, vertical_edges, max_tries 64) at the decorator's reduced size 9.92 m (test_site_terrain.site_cfg).
Training maps level L to d_site = L / 9 (parkour_terrain_generator.py:88-93 with difficulty_range (0.2, 1) and
site_terrains.site_difficulty with gen_d_range (0.2, 1)).

Measured per tile: along 720 rays from the tile centre (0.5 deg, 0.01 m steps, nearest pixel -- the rays() of
test_site_terrain.py), the metres of hazard cells crossed, and per kind the slot width / depth / riser heights; pits
also the stamped count, the band cover and the nearest-neighbour clear gap.

B4: a piecewise ladder: below the knee d_k = 0.6 the value runs linearly from a B4 bottom value at d = 0 to the
CURRENT ladder value at d_k; at d >= d_k the current expression is used verbatim. PIT_COVER likewise (B4 cover at d 0
-> 0.40 at d_k). The script checks that every d >= 0.6 layout (all 11 kinds, levels 6-9 and 40 random eval-band d,
5 seeds) is BYTE-IDENTICAL to today's. Writes ../stamp_levels.json.

History: probe C (2026-10-29) applied B4 by MONKEYPATCHING an unmodified site_terrains in-process; its record is
``byte_equality_d_ge_0.6`` in the json. B4 is now PRODUCT code (``site_terrains.ladder_value(..., ladder="b4")``,
``KRABBY_SITE_LADDER=b4``, PLAN_rev1 B4), and every B4 number here goes through it. ``--eq-only`` is PLAN_rev1's C5:
the 2475 layouts through the product ladder (b4 vs blank) plus the product's level-0 values against this probe's
B4 table (:data:`B4_BOTTOM`, :data:`B4_PIT_COVER0`) and the chests floor PLAN_rev1 added (:data:`B4_CHESTS0`); it
writes ``c5_product_ladder`` into the json (the probe's record is kept) and prints one ``C5 PASS|FAIL`` line.
"""
from __future__ import annotations

import json
import math
import sys
import types
from pathlib import Path

import numpy as np

REPO = Path("/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras")
sys.path.insert(0, str(REPO / "tests" / "unit" / "fixtures"))
import gen_omni_ring_golden as golden  # noqa: E402

utils, fwd, omni = golden.load_terrain_modules()
st = golden._load_real_module("parkour_isaaclab.terrains.omni.site_terrains",
                              golden.LIB / "terrains" / "omni" / "site_terrains.py")
K = st._site_raster()
HS, VS = 0.08, 0.005
REDUCED = (9.92, 9.92)
OUT = Path(__file__).resolve().parents[1] / "stamp_levels.json"


def cfg(kind, **kw):
    c = types.SimpleNamespace(
        border_width=0.0, horizontal_scale=HS, vertical_scale=VS, platform_len=2.5, platform_height=0.0,
        slope_threshold=1.5, edge_width_thresh=0.05, use_simplified=False, size=REDUCED, apply_roughness=True,
        apply_flat=False, downsampled_scale=0.075, noise_range=(0.02, 0.02), noise_step=0.005, pad_width=0.1,
        pad_height=0.0, kind=kind, clear_radius=1.7, ring_outer_radius=4.8, field_margin=0.16, vertical_edges=True,
        site_d_range=(0.0, 1.0), gen_d_range=(0.2, 1.0), ramp_max_deg=20.0, max_tries=64)
    c.__dict__.update(kw)
    return c


def rays(lay, r_from, r_to, n=720, step=0.01):
    ang = np.arange(n) * (2 * np.pi / n)
    rr = np.arange(r_from, r_to + 1e-9, step)
    x, y = rr[None] * np.cos(ang)[:, None], rr[None] * np.sin(ang)[:, None]
    w = lay.kind.shape[0]
    i = np.clip(np.round((x + 0.5 * REDUCED[0]) / HS - 0.5).astype(int), 0, w - 1)
    j = np.clip(np.round((y + 0.5 * REDUCED[1]) / HS - 0.5).astype(int), 0, w - 1)
    return lay.kind[i, j], lay.surface0[i, j] * VS, lay.level[i, j] * VS, step


def runs(mask_row):
    m = np.concatenate([[0], mask_row.astype(np.int8), [0]])
    d = np.diff(m)
    return np.where(d == -1)[0] - np.where(d == 1)[0]


def measure(kind, d, seed=0, ladder=None):
    lay = st.site_layout(np.random.RandomState(seed), d, cfg(kind), ladder)
    rec = {"d_site": round(d, 4), "cross_r": round(lay.cross_r, 3)}
    kin, s0, lv, step = rays(lay, 0.0, 4.6)
    if kind in ("pits", "trench"):
        kid = K.KIND_PIT if kind == "pits" else K.KIND_TRENCH
        hz = kin == kid
        widths = np.concatenate([runs(r) for r in hz]) * step
        rec.update(depth_m=float(-s0[hz].min()) if hz.any() else 0.0,
                   ray_hazard_m_p10_50_90=[float(np.percentile(hz.sum(1) * step, q)) for q in (10, 50, 90)],
                   ray_run_width_m_p10_50_90=[float(np.percentile(widths, q)) for q in (10, 50, 90)] if widths.size else None,
                   rays_clear_frac=float((hz.sum(1) == 0).mean()))
        if kind == "pits":
            band = (np.hypot(*np.meshgrid((np.arange(124) + 0.5) * HS - 4.96, (np.arange(124) + 0.5) * HS - 4.96,
                                           indexing="ij")))
            bm = (band >= 2.0) & (band <= 3.6)
            pit = lay.kind == K.KIND_PIT
            rec.update(side_m=st.ladder_value("pits", "side_m", d, ladder), n_target=lay.n_placed + lay.n_skipped,
                       n_placed=lay.n_placed, band_cover=float((pit & bm).sum() / bm.sum()),
                       ray_runs_per_ray_p50=float(np.median([len(runs(r)) for r in hz])))
            # nearest-neighbour clear gap (pixel-centre distance - 1 px) between distinct pits
            from scipy import ndimage
            lab, nl = ndimage.label(pit)
            if nl > 1:
                dt_, inds = ndimage.distance_transform_edt(~pit, return_indices=True)
                gaps = []
                for L in range(1, min(nl, 60) + 1):
                    others = (lab > 0) & (lab != L)
                    dd = ndimage.distance_transform_edt(~others)
                    gaps.append(float(dd[lab == L].min() - 1) * HS)
                rec["nn_clear_gap_m_p10_50_90"] = [float(np.percentile(gaps, q)) for q in (10, 50, 90)]
        else:
            rec["width_m"] = st.ladder_value("trench", "width_m", d, ladder)
    elif kind == "straddle":
        sm = kin == K.KIND_STRADDLE
        rec.update(height_m=float(s0[sm].max()), ray_width_m_p50=float(np.median(sm.sum(1) * step)))
    elif kind == "terraces":
        lvls = np.unique(np.round(lv, 4))
        rec.update(levels_m=[float(v) for v in lvls], riser_m=st.ladder_value("terraces", "riser_m", d, ladder))
    elif kind == "ledge_down":
        rec.update(drop_m=float(lay.level[62, 62] * VS))
    elif kind in ("snags", "ledge_up", "rubble", "ramps"):
        rec.update(max_feature_m=float(np.abs(s0).max()))
    # roughness actually applied on top (generator difficulty = 0.2 + 0.8 d): +-noise_range
    hf, *_ = st.site_height_field(np.random.RandomState(seed), 0.2 + 0.8 * d, cfg(kind), 8, ladder)[:1]
    rough = hf[2:-2, 2:-2].astype(np.float64) * VS - np.pad(lay.surface0, 0)[2:-2, 2:-2] * VS
    rec["roughness_m_p1_p99"] = [float(np.percentile(rough, 1)), float(np.percentile(rough, 99))]
    return rec


# ------------------------------------------------------------------------------------------- B4 (product ladder)
#: The probe's B4 table at d = 0 (the knee d_k = 0.6 keeps every d >= 0.6 value). Pits side 0.30 is today's value
#: (the product leaves the side on today's ladder). The product's values are checked against this table (C5).
D_KNEE = 0.6
B4_BOTTOM = {
    ("pits", "side_m"): 0.30, ("pits", "depth_m"): 0.03,
    ("trench", "width_m"): 0.05, ("trench", "depth_m"): 0.03,
    ("straddle", "height_m"): 0.04,
    ("terraces", "riser_m"): 0.02,
    ("ledge_down", "height_m"): 0.02, ("ledge_up", "height_m"): 0.02,
    ("snags", "height_m"): 0.02, ("rubble", "height_max_m"): 0.02,
}
B4_PIT_COVER0 = 0.05
#: PLAN_rev1 B4's addition: the chests floor at d = 0 (linear to today's 0.96 m at the knee).
B4_CHESTS0 = 0.85
LADDER = "b4"


def level0_check():
    """The product ladder's d = 0 values (``ladder_value(..., "b4")``, ``pit_cover``) against the B4 table, and its
    knee: every named parameter equal to today's at d_k."""
    want = {**{f"{k}.{p}": v for (k, p), v in B4_BOTTOM.items()}, "chests.height_m": B4_CHESTS0,
            "pits.cover": B4_PIT_COVER0}
    got = {f"{k}.{p}": st.ladder_value(k, p, 0.0, LADDER) for (k, p) in [*B4_BOTTOM, ("chests", "height_m")]}
    got["pits.cover"] = st.pit_cover(0.0, LADDER)
    bad = sorted(k for k in want if abs(got[k] - want[k]) > 1e-12)
    knee_bad = sorted(f"{k}.{p}" for k in st.LADDERS for p in st.LADDERS[k]
                      if st.ladder_value(k, p, D_KNEE, LADDER) != st.ladder_value(k, p, D_KNEE))
    return {"knee_d": st.LADDER_KNEE_D, "values": got, "want": want, "mismatches": bad, "knee_mismatches": knee_bad,
            "ok": not bad and not knee_bad and st.LADDER_KNEE_D == D_KNEE}


def byte_equality():
    rng = np.random.default_rng(5)
    ds = [L / 9 for L in range(6, 10)] + list(rng.uniform(0.6, 1.0, 40)) + [0.6]
    n_cmp, bad = 0, []
    for kind in st.LADDERS:
        for d in ds:
            for seed in range(5):
                # the roughness draws from the GLOBAL np.random (extreme_parkour_terrians.random_uniform_terrain):
                # seed it identically for both calls
                np.random.seed(1000 + seed)
                a = st.site_height_field(np.random.RandomState(seed), 0.2 + 0.8 * d, cfg(kind), 8)
                np.random.seed(1000 + seed)
                b = st.site_height_field(np.random.RandomState(seed), 0.2 + 0.8 * d, cfg(kind), 8, LADDER)
                same = all(np.array_equal(a[i], b[i]) for i in (0, 1, 2, 3))
                same &= all(np.array_equal(a[4][k], b[4][k]) for k in ("kind", "level", "surface0", "material"))
                ta, tb = a[4]["tile"], b[4]["tile"]
                same &= all((ta[k] == tb[k]) or (math.isnan(ta[k]) and math.isnan(tb[k])) for k in ta)
                n_cmp += 1
                if not same:
                    bad.append((kind, round(d, 4), seed))
    return {"compared": n_cmp, "mismatches": bad[:20], "n_mismatch": len(bad)}


def main():
    if "--eq-only" in sys.argv:
        prev = json.loads(OUT.read_text())
        eq, lv = byte_equality(), level0_check()
        ok = eq["n_mismatch"] == 0 and eq["compared"] == 2475 and lv["ok"]
        line = (f"C5 {'PASS' if ok else 'FAIL'}: {eq['compared'] - eq['n_mismatch']} / {eq['compared']} layers equal "
                f"at d >= {D_KNEE} (product ladder {LADDER} vs blank, chests included); level-0 values "
                f"{'equal' if not lv['mismatches'] else 'DIFFER from'} the B4 table "
                f"({len(lv['want']) - len(lv['mismatches'])} / {len(lv['want'])}; knee mismatches "
                f"{len(lv['knee_mismatches'])})")
        prev["c5_product_ladder"] = {"byte_equality_d_ge_0.6": eq, "level0": lv, "line": line, "pass": ok}
        print(line)
        OUT.write_text(json.dumps(prev, indent=1))
        return 0 if ok else 1
    out = {"current": {}, "B4": {}}
    kinds = ("pits", "trench", "straddle", "terraces", "ledge_down", "ledge_up", "snags", "rubble")
    for kind in kinds:
        for L in (0, 1, 2, 3, 5, 6):
            d = L / 9
            out["current"].setdefault(kind, {})[f"L{L}"] = measure(kind, d)
            out["B4"].setdefault(kind, {})[f"L{L}"] = measure(kind, d, ladder=LADDER)
            print(kind, L, "cur", out["current"][kind][f"L{L}"], flush=True)
            print(kind, L, "B4 ", out["B4"][kind][f"L{L}"], flush=True)
    out["B4_spec"] = {"knee_d": D_KNEE, "bottom": {f"{k}.{p}": v for (k, p), v in B4_BOTTOM.items()},
                      "pit_cover_at_d0": B4_PIT_COVER0}
    out["byte_equality_d_ge_0.6"] = byte_equality()
    print(out["byte_equality_d_ge_0.6"])
    OUT.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    sys.exit(main())
