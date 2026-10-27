"""Clearance of bottom-face candidates vs the knee-fold cap (MR / FR tibia tuck under the belly)."""
import numpy as np, math
import cam_geometry as g

def tibia_min(env, leg, kcap_deg):
    best = (np.inf, None)
    for yw in g.YAW_GRID:
        t, u, z = g.to_leg_plane(env, leg, yw)
        tz = np.maximum(np.abs(t) - g.HALF_T, 0.0)
        for hi, h in enumerate(g.HIP_GRID):
            for ki, k in enumerate(g.KNEE_GRID):
                if math.degrees(k) > kcap_deg + 1e-6 or not g.REACH[hi, ki] or g.penetrates_body(leg, yw, h, k):
                    continue
                a, b = g.link_local("tibia", u, z, h, k)
                d = np.sqrt(np.maximum(g.SDFS["tibia"](a, b), 0) ** 2 + tz ** 2).min()
                if d < best[0]:
                    best = (d, [round(math.degrees(v)) for v in (yw, h, k)])
    return best

for cn, (yaw, pitch, por) in {"F2_y450": (0, 60, False), "F2_y500": (0, 60, False), "F2_y550": (0, 60, False),
                               "F2_y590": (0, 60, False), "F3_y550": (-20, 60, False), "F3_y590": (-20, 60, False),
                               "F1_bot": (-20, 70, True)}.items():
    c = g.CANDS[cn]
    f, r, dn = g.cam_frame(c["base"], yaw, pitch, por)
    C, lens, env, ext = g.place_camera(np.array(c["S"], float), np.array(c["n"], float), f, r, dn, por)
    row = []
    for cap in (85, 70, 60, 50):
        for leg in ("MR", "FR"):
            d, arg = tibia_min(env, leg, cap)
            row.append(f"cap{cap} {leg} {d:.3f}@{arg}")
    print(cn, " | ".join(row), flush=True)
