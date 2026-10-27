"""CPU check of the probe's deterministic first-hit kernel (s81_probe8.Probe.cast) on warp-CPU: the 25 crab.usda link
meshes each in its OWN frame, posed by FK through (position, wxyz quaternion -> xyzw) exactly as the Isaac path
passes ``_mesh_positions_w`` / ``_mesh_orientations_w``, plus a ground quad at the plane. The pixel rays of a few
cameras must reproduce the CPU caster's merged-BVH first hits: same depth (<= 1e-4 m) and the same link on >= 99.9 %
of the hit pixels (ties on coincident faces may differ), and the same hit / miss pattern.

    CUDA_VISIBLE_DEVICES="" ~/krabby/isaac_venv/bin/python -B tests/test_kernel_cpu.py
"""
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
import warp as wp  # noqa: E402

import caster as cs  # noqa: E402
import cameras as cpu_cams  # noqa: E402
import data as cpu_data  # noqa: E402
import probe_lib as PL  # noqa: E402
import s81_probe8 as P8  # noqa: E402
from usd_model import LINKS  # noqa: E402


def mat_to_quat_wxyz(R):
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2
    y = np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2
    z = np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2
    x = np.copysign(x, R[2, 1] - R[1, 2])
    y = np.copysign(y, R[0, 2] - R[2, 0])
    z = np.copysign(z, R[1, 0] - R[0, 1])
    q = np.array([w, x, y, z])
    return q / np.linalg.norm(q)


def main():
    wp.init()
    wp.set_device("cpu")
    names = ["S1|hwleft|t10|p70|70x60", "S2|hwright|t20|p60|70x60", "E1|hwrear|t0|p60|70x60", "C0s|hwright|t0|p54|70x60"]
    allc, _, _ = cpu_cams.build()
    by = {c.name: c for c in allc}
    cams = [by[n] for n in names]
    ca = cs.Caster(cams, {})
    man = cpu_data.sample("tstar", eps_per_label=1, eps_per_run=1, stride=50, cap=1, seed=5)[:4]
    fr, jn, bn = cpu_data.load_frames(man)
    P = ca.model.fk_body(fr["joint_pos"], jn)
    # per-target warp meshes in their own frames (target order: ground, body, s81 leg order)
    meshes = []
    ground_half = 10.0
    gv = np.array([[-ground_half, -ground_half, 0], [ground_half, -ground_half, 0], [ground_half, ground_half, 0],
                   [-ground_half, ground_half, 0]], np.float32)
    gt = np.array([[0, 1, 2], [0, 2, 3]], np.int32)
    meshes.append(wp.Mesh(points=wp.array(gv, dtype=wp.vec3), indices=wp.array(gt.ravel(), dtype=wp.int32)))
    for name in PL.TARGETS[1:]:
        V, T = ca.model.geom[name]
        meshes.append(wp.Mesh(points=wp.array(V.astype(np.float32), dtype=wp.vec3),
                              indices=wp.array(T.ravel().astype(np.int32), dtype=wp.int32)))
    P8._first_hit_kernel()
    obj = type("O", (), {})()
    obj.torch, obj.wp, obj.dev = torch, wp, "cpu"
    obj.mesh_ids = wp.array(np.array([m.id for m in meshes], np.uint64), dtype=wp.uint64)
    lut = np.full(len(LINKS) + 2, -1, np.int64)
    for i, n in enumerate(LINKS):
        lut[i] = PL.TARGETS.index(n)
    lut[cs.GROUND] = 0
    tot = agree = n_tie = n_pad = n_real = 0
    worst_dd = 0.0
    hm = 0
    C = len(cams)
    for i in range(len(man)):
        Pi = {k: (R[i:i + 1], p[i:i + 1]) for k, (R, p) in P.items()}
        zg = float(np.median(fr["terrain_z"][i]))
        ca.frame(Pi, fr["root_pos"][i], fr["root_quat"][i], zg, clearance=False)
        t_cpu = ca.out_t.numpy().reshape(C, -1)
        id_cpu = ca.out_id.numpy().reshape(C, -1)
        # the CPU frame is the BODY frame; the ground plane there: gn . p = gc  (gn = R0^T z)
        from usd_model import qmat
        R0 = qmat(fr["root_quat"][i])
        gn = R0.T @ np.array([0, 0, 1.0])
        gc = zg - fr["root_pos"][i][2]
        # ground quad pose: rotate z -> gn, origin at the plane point closest to the body origin
        z = np.array([0, 0, 1.0])
        v = np.cross(z, gn)
        s, cth = np.linalg.norm(v), float(z @ gn)
        K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        Rg = np.eye(3) + K + K @ K * ((1 - cth) / (s * s)) if s > 1e-12 else np.eye(3)
        pos = [gn * gc] + [Pi[n][1][0] for n in PL.TARGETS[1:]]
        rot = [Rg] + [Pi[n][0][0] for n in PL.TARGETS[1:]]
        mpos = torch.tensor(np.stack(pos), dtype=torch.float32)[None]
        mq = torch.tensor(np.stack([mat_to_quat_wxyz(R) for R in rot]), dtype=torch.float32)[None]
        mrot = mq[..., [1, 2, 3, 0]]
        dirs = torch.tensor(ca.dirs_np, dtype=torch.float32)[None]
        starts = torch.tensor(np.repeat(ca.lens_np, cs.NPIX * cs.NPIX, 0), dtype=torch.float32)[None]
        T, ID, N = P8.Probe.cast(obj, starts, dirs, torch.full(starts.shape[:2], 3.4), mpos, mrot, len(PL.TARGETS))
        T = T[0].numpy().reshape(C, -1)
        ID = ID[0].numpy().reshape(C, -1)
        cpu_hit = (id_cpu >= 0) & (t_cpu < 3.4)
        my_hit = ID >= 0
        hm += int((cpu_hit != my_hit).sum())
        both = cpu_hit & my_hit
        tot += int(both.sum())
        agree += int((lut[np.clip(id_cpu, 0, None)][both] == ID[both]).sum())
        worst_dd = max(worst_dd, float(np.abs(T[both] - t_cpu[both]).max()))
        nrm = N[0].numpy().reshape(C, -1, 3)
        nn = np.linalg.norm(nrm[both], axis=-1)
        idc = lut[np.clip(id_cpu, 0, None)]
        dis = both & (idc != ID)
        # a disagreement is a TIE when both links belong to one leg and the depths agree (overlapping hinge meshes:
        # coincident surfaces, either answer is a correct first hit); a disagreement involving a footpad must not occur
        leg = lambda k: np.where(k >= PL.LEG_MIN_ID, (k - PL.LEG_MIN_ID) // 4, -1)  # noqa: E731
        tie = dis & (leg(idc) == leg(ID)) & (leg(ID) >= 0) & (np.abs(T - t_cpu) < 1e-5)
        pads = np.array(PL.PAD_IDS)
        pad_dis = dis & (np.isin(idc, pads) | np.isin(ID, pads))
        n_tie += int(tie.sum())
        n_pad += int(pad_dis.sum())
        n_real += int((dis & ~tie).sum())
        from collections import Counter
        print("  disagreeing pairs (cpu, mine):", Counter(zip([PL.TARGETS[k] for k in idc[dis]],
                                                         [PL.TARGETS[k] for k in ID[dis]])).most_common(6))
        print(f"frame {i}: hit px {int(both.sum())}, link agree {agree}/{tot}, same-leg ties {n_tie}, non-tie "
              f"disagreements {n_real}, footpad-involved {n_pad}, hit/miss mismatch {hm}, max |dt| {worst_dd:.2e}, "
              f"normal |n| {nn.min():.3f}-{nn.max():.3f}")
    ok = hm <= 2 and worst_dd <= 1e-4 and n_real == 0 and n_pad == 0
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
