import json
from pathlib import Path
import numpy as np
D = Path(__file__).resolve().parent
z = np.load(D / "per_frame.npz")
FC, EX, FL, names, grp, cat = z["FC"], z["EX"], z["FL"], list(z["names"]), z["group"], z["cat"]
ux, uy = z["ux"], z["uy"]
TAGS = ("FL", "FR", "ML", "MR", "RL", "RR")
CATS = ("stand", "fwd", "back", "side", "diag", "turn", "move_turn")
own = ((FL & 1) & ((FL >> 2) & 1) & ((FL >> 3) & 1) & ((FL >> 4) & 1)).astype(bool)
strict = (((FL >> 1) & 1) & ((FL >> 3) & 1) & ((FL >> 4) & 1)).astype(bool)


def side_stats(ci, sel):
    side = "R" if "hwright" in names[ci] else "L"
    legs = [i for i, t in enumerate(TAGS) if t.endswith(side)]
    vis = (FC[sel][:, ci][:, legs] == 0).mean(0)                      # per same-side foot
    o = own[sel][:, ci].reshape(-1, 6, 7)[:, legs].mean((0, 2))
    s = strict[sel][:, ci].reshape(-1, 6, 7)[:, legs].mean((0, 2))
    return dict(feet={TAGS[l]: round(100 * float(v), 2) for l, v in zip(legs, vis)}, ss_visible=round(100 * float(vis.mean()), 2),
                worst_foot=round(100 * float(vis.min()), 2), all3=round(100 * float((FC[sel][:, ci][:, legs] == 0).all(1).mean()), 2),
                own_tib={TAGS[l]: round(100 * float(v), 2) for l, v in zip(legs, o)}, own_tib_mean=round(100 * float(o.mean()), 2),
                strict_tib_mean=round(100 * float(s.mean()), 2))


def end_stats(ci, sel):
    e = EX[sel][:, ci]
    face = 0 if "hwrear" in names[ci] else 1               # +x face / -x face
    return dict(ground_valid=round(100 * float(e[:, 0].mean()), 2), band_own=round(100 * float(e[:, 1 + face].mean()), 2),
                leg_valid=round(100 * float(e[:, 5].mean()), 3))


out = {}
for gname, gsel in (("walk_all", np.ones(len(grp), bool)), ("tstar", grp == "tstar")):
    for cname, csel in [("all", None)] + [(c, i) for i, c in enumerate(CATS)]:
        sel = gsel if csel is None else gsel & (cat == csel)
        if sel.sum() == 0:
            continue
        r = {"n": int(sel.sum())}
        for ci, n in enumerate(names):
            r[n] = side_stats(ci, sel) if n.startswith("S2") else end_stats(ci, sel)
        out[f"{gname}/{cname}"] = r
(D / "s2_rot_results.json").write_text(json.dumps(out, indent=1))
for k, r in out.items():
    print(f"== {k} n={r['n']}")
    for n in names:
        print("  ", n, r[n])
