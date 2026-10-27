"""CPU check: probe_lib's metric functions, fed the step-7 CPU caster's OWN per-pixel outputs and shadow rays,
reproduce the CPU per-frame metrics exactly (foot classes, visible-pixel counts, pixel shares, bands, rings, lower
tibia) -- i.e. the Isaac probe and the CPU probe share one definition.

    CUDA_VISIBLE_DEVICES="" ~/krabby/isaac_venv/bin/python -B tests/test_probe_lib.py [--frames N]
Exit 0 = every compared quantity equal (bands / rings / tibia to 1e-6, classes / counts exactly).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
HERE = Path(__file__).resolve().parent
PI = HERE.parent
CAMP = PI.parent
sys.path.insert(0, str(PI))
sys.path.insert(0, str(CAMP / "probe_cpu"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import probe_lib as PL  # noqa: E402
import caster as cs  # noqa: E402
import cameras as cpu_cams  # noqa: E402
import data as cpu_data  # noqa: E402
from usd_model import LINKS, qmat  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=6)
    a = ap.parse_args()
    fails = []
    # 0. constants / layouts vs the CPU module
    zc, dc = cs.zone_offsets()
    zp, dp = PL.zone_offsets()
    for f in PL.FACES:
        if not np.array_equal(zc[f], zp[f]):
            fails.append(f"zone {f} differs")
    if not np.array_equal(dc, dp):
        fails.append("disk differs")
    if (cpu_cams.BX, cpu_cams.BY) != (PL.BX, PL.BY):
        fails.append(f"BX/BY {cpu_cams.BX, cpu_cams.BY} vs {PL.BX, PL.BY}")
    for k, v in (("BAND", cs.BAND), ("BAND_Y_LAT", cs.BAND_Y_LAT), ("GRID", cs.GRID), ("RING_R", cs.RING_R),
                 ("TIB_DISTAL", cs.TIB_DISTAL)):
        if getattr(PL, k) != v:
            fails.append(f"{k} {getattr(PL, k)} vs {v}")
    # 1. the camera set and rigs
    cams8 = PL.load_cameras()
    rigs = PL.build_rigs(cams8)
    allc, _, _ = cpu_cams.build()
    byname = {c.name: c for c in allc}
    for c in cams8:
        cc = byname[c["cpu_name"]]
        if np.abs(np.array(c["lens"]) - cc.lens).max() > 1e-4 or abs(c["yaw_deg"] - cc.yaw) > 1e-9 or abs(c["pitch_deg"] - cc.pitch) > 1e-9:
            fails.append(f"camera {c['name']} pose differs from cameras.build()")
    print(f"step-8 cameras {len(cams8)}, rigs {len(rigs)}: {list(rigs)}")
    # 2. per-frame metric parity on real frames
    names = ["S1|hwleft|t10|p70|70x60", "S2|hwright|t20|p60|70x60", "S4|hwleft|t0|p60|70x60",
             "E1|hwrear|t0|p60|70x60", "E2|hwfront|t0|p70|70x60", "C0s|hwright|t0|p54|70x60"]
    cams = [byname[n] for n in names]
    C = len(cams)
    ca = cs.Caster(cams, {})
    man = cpu_data.sample("tstar", eps_per_label=1, eps_per_run=1, stride=40, cap=2, seed=3)[: a.frames]
    man += cpu_data.sample("s19", eps_per_label=1, eps_per_run=1, stride=60, cap=2, seed=3)[: max(1, a.frames // 2)]
    fr, jn, bn = cpu_data.load_frames(man)
    P = ca.model.fk_body(fr["joint_pos"], jn)
    vnom = cs.VARIANTS.index((0.20, 1.5, "radial"))
    mi = {n: i for i, n in enumerate(cs.M_NAMES)}
    # CPU link id -> target id
    lut = np.full(len(LINKS) + 2, -1, np.int64)
    for i, n in enumerate(LINKS):
        lut[i] = PL.TARGETS.index("body" if n == "body" else n)
    lut[cs.GROUND] = PL.GROUND_ID
    layout = PL.PointLayout()
    toe = torch.tensor(np.stack([ca.model.tibia_axis[t][0] for t in PL.CPU_TAGS]))
    u = torch.tensor(np.stack([ca.model.tibia_axis[t][1] for t in PL.CPU_TAGS]))
    half = torch.tensor(ca.pad_half)
    n_cmp = 0
    for i in range(len(man)):
        Pi = {k: (R[i:i + 1], p[i:i + 1]) for k, (R, p) in P.items()}
        zg = float(np.median(fr["terrain_z"][i]))
        M, _, _ = ca.frame(Pi, fr["root_pos"][i], fr["root_quat"][i], zg, clearance=False)
        t = ca.out_t.numpy().reshape(C, -1).astype(np.float64)
        hid = ca.out_id.numpy().reshape(C, -1)
        ids = torch.tensor(np.where(hid >= 0, lut[np.clip(hid, 0, None)], -1))
        d = torch.tensor(np.where(hid >= 0, t, np.inf))
        dirs = torch.tensor(ca.dirs_np.reshape(C, -1, 3).astype(np.float64))
        lens = torch.tensor(ca.lens_np)
        hit = ids >= 0
        valid = hit & (d >= 0.20) & (d <= 1.5)
        near = hit & (d < 0.20)
        pad_c = torch.tensor(np.stack([Pi[f"{tg}_Footpad"][1][0] for tg in PL.CPU_TAGS]))[None].expand(C, -1, -1)
        pad_R = torch.tensor(np.stack([Pi[f"{tg}_Footpad"][0][0] for tg in PL.CPU_TAGS]))[None].expand(C, -1, -1, -1)
        slab, t0 = PL.pad_slab(lens, dirs, pad_c, pad_R, half)
        pad_dist = (pad_c - lens[:, None]).norm(dim=-1)
        cls, nvis = PL.foot_classes(ids, d, valid, near, slab, t0, pad_dist, 1.5)
        px = PL.pixel_shares(ids, valid, near)
        Mv = M[:, vnom]
        cpu_cls = np.stack([Mv[:, mi[f"footcls_{tg}"]] for tg in PL.CPU_TAGS], 1).astype(int)
        cpu_pad = np.stack([Mv[:, mi[f"padpx_{tg}"]] for tg in PL.CPU_TAGS], 1).astype(int)
        mine_cls = cls.numpy().astype(int)
        mine_cls[mine_cls == 6] = 5            # the Isaac-only class collapses to not_in_view on the CPU plane
        if not np.array_equal(cpu_cls, mine_cls):
            fails.append(f"frame {i} foot classes cpu {cpu_cls.tolist()} mine {mine_cls.tolist()}")
        if not np.array_equal(cpu_pad, nvis.numpy()):
            fails.append(f"frame {i} pad px cpu {cpu_pad.tolist()} mine {nvis.numpy().tolist()}")
        for k_cpu, k_me in (("ground_valid", "ground_valid"), ("leg_valid", "leg_valid"), ("body", "body"),
                            ("none", "none"), ("leg_near", "leg_near"), ("ground_near", "ground_near")):
            dd = np.abs(Mv[:, mi[k_cpu]] - px[:, PL.PX.index(k_me)].numpy()).max()
            if dd > 1e-6:
                fails.append(f"frame {i} px {k_cpu} diff {dd}")
        # points, all in the BODY frame (the CPU frame)
        R0 = qmat(fr["root_quat"][i])
        root = torch.tensor(fr["root_pos"][i])[None]
        yaw = torch.tensor([np.arctan2(R0[1, 0], R0[0, 0])])
        padw = torch.tensor(np.stack([R0 @ Pi[f"{tg}_Footpad"][1][0] + fr["root_pos"][i] for tg in PL.CPU_TAGS]))[None]
        gxy = layout.ground_xy(root, yaw, padw[..., :2])
        gw = torch.cat([gxy, torch.full_like(gxy[..., :1], zg)], -1)[0].numpy()
        gb = (gw - fr["root_pos"][i]) @ R0
        tib_pos = torch.tensor(np.stack([Pi[f"{tg}_Tibia"][1][0] for tg in PL.CPU_TAGS]))[None]
        tib_R = torch.tensor(np.stack([Pi[f"{tg}_Tibia"][0][0] for tg in PL.CPU_TAGS]))[None]
        tb = layout.tibia_points(tib_pos, tib_R, toe, u)[0].numpy()
        pts = torch.tensor(np.concatenate([gb, tb]))[None]
        F = torch.tensor(ca.F)[None]
        Rr = torch.tensor(ca.Rr)[None]
        Dn = torch.tensor(ca.Dn)[None]
        cand_l, rad_l, pix_l = [], [], []
        for c in range(C):
            cd, rd, px_ = PL.project_points(pts, lens[c:c + 1][None], F[:, c:c + 1], Rr[:, c:c + 1], Dn[:, c:c + 1],
                                            float(ca.tanh[c]), float(ca.tanv[c]))
            cand_l.append(cd)
            rad_l.append(rd)
            pix_l.append(px_)
        cand = torch.cat(cand_l, 1)
        rad = torch.cat(rad_l, 1)
        tleg = torch.tensor(layout.tleg)
        tmax = PL.shadow_tmax(rad, tleg)
        ci, gi = np.nonzero(cand[0].numpy())
        O = ca.lens_np[ci]
        Tg = pts[0].numpy()[gi]
        slack = tmax[0].numpy()[ci, gi] - rad[0].numpy()[ci, gi]
        ht, hd = ca._shadow(O, Tg, slack)
        t_hit = torch.full(rad.shape, float("inf"), dtype=torch.float64)
        id_hit = torch.full(rad.shape, -1, dtype=torch.long)
        t_hit[0, ci, gi] = torch.tensor(np.where(hd >= 0, ht, np.inf), dtype=torch.float64)
        id_hit[0, ci, gi] = torch.tensor(np.where(hd >= 0, lut[np.clip(hd, 0, None)], -1))
        ok = PL.shadow_ok(t_hit, id_hit, rad, tleg) & cand
        for far in (1.5, 2.0, 2.5):
            vis = ok & (rad >= 0.20) & (rad <= far)
            band, ring, tib = PL.point_reduce(vis, layout)
            v = cs.VARIANTS.index((0.20, far, "radial"))
            for z, f in enumerate(PL.FACES):
                dd = np.abs(M[:, v, mi[f"band_{f}"]] - band[0, :, z].numpy()).max()
                if dd > 1e-6:
                    fails.append(f"frame {i} far {far} band {f} diff {dd}")
            for l, tg in enumerate(PL.CPU_TAGS):
                dd = np.abs(M[:, v, mi[f"ring_{tg}"]] - ring[0, :, l].numpy()).max()
                if dd > 1e-6:
                    fails.append(f"frame {i} far {far} ring {tg} diff {dd}")
                dd = np.abs(M[:, v, mi[f"tibpt_{tg}"]] - tib[0, :, l].numpy() / PL.N_TIB).max()
                if dd > 1e-6:
                    fails.append(f"frame {i} far {far} tibpt {tg} diff {dd}")
        n_cmp += 1
        print(f"frame {i} ({man[i]['group']} {man[i]['row']} step {man[i]['step']}): classes "
              f"{mine_cls.tolist()} band g15 {np.round(band[0].numpy(), 3).tolist() if False else ''}", flush=True)
    print(f"compared {n_cmp} frames x {C} cameras; fails {len(fails)}")
    for f in fails[:40]:
        print("FAIL", f)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
