"""CPU checks of the reconstruction probe's pure pieces (recon_lib) and its manifest / camera lists.

    CUDA_VISIBLE_DEVICES="" ~/krabby/isaac_venv/bin/python -B tests/test_recon_lib.py
Exit 0 = every check passes (prints one line per check).
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
HERE = Path(__file__).resolve().parent
PR = HERE.parent
CAMP = PR.parent
TASKS = CAMP.parents[2]
sys.path.insert(0, str(PR))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import recon_lib as RL  # noqa: E402

FAILS = []


def check(name, ok, info=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {info}")
    if not ok:
        FAILS.append(name)


def main():
    # 1. ring layout
    L = RL.RingLayout()
    check("ring K = 113 (0.05 grid in a 0.30 disk)", L.K == 113, L.K)
    check("ring max radius <= 0.30", float(np.hypot(*L.offsets.T).max()) <= 0.30 + 1e-9)
    check("ring spacing 0.05", np.allclose(np.unique(np.round(L.offsets[:, 0], 6))[:2], [-0.30, -0.25]))
    # centres: yaw 0, no command -> anchors = root + nominal; yaw 90 deg rotates them
    root = torch.tensor([[1.0, 2.0], [1.0, 2.0]], dtype=torch.float64)
    yaw = torch.tensor([0.0, math.pi / 2], dtype=torch.float64)
    pad = torch.zeros(2, 6, 2, dtype=torch.float64)
    cmd = torch.tensor([[0.0, 0.0], [0.25, 0.0]], dtype=torch.float64)
    cen = L.centres(root, yaw, pad, cmd)
    a0 = cen[0, 6:].numpy()
    check("anchors at rest = root + nominal stance", np.allclose(a0, np.array([1.0, 2.0]) + RL.NOMINAL_STANCE_B))
    nb = RL.NOMINAL_STANCE_B + np.array([RL.STEP_M, 0.0])            # moving +x in body frame
    want = np.array([1.0, 2.0]) + np.stack([-nb[:, 1], nb[:, 0]], 1)  # rotated by +90 deg
    check("anchors moving fwd at yaw 90 = root + R(90)(nominal + step x)", np.allclose(cen[1, 6:].numpy(), want))
    check("small command (< 0.03 m/s) = no step", torch.allclose(
        L.centres(root[:1], yaw[:1], pad[:1], torch.tensor([[0.02, 0.0]], dtype=torch.float64))[0, 6:], cen[0, 6:]))
    pts = L.points(cen, yaw)
    check("points shape (B, 12 K, 2)", tuple(pts.shape) == (2, 12 * L.K, 2))
    d = (pts[1].reshape(12, L.K, 2) - cen[1][:, None]).numpy()
    off_rot = np.stack([-L.offsets[:, 1], L.offsets[:, 0]], 1)
    check("ring offsets rotate with yaw", np.allclose(d, off_rot[None]))
    # median6 = np.median
    z = torch.randn(50, 6, dtype=torch.float64)
    check("median6 == np.median", np.allclose(RL.median6(z).numpy(), np.median(z.numpy(), 1)))
    z[3, 2] = float("nan")
    check("median6 NaN row -> NaN", bool(torch.isnan(RL.median6(z)[3])) and not bool(torch.isnan(RL.median6(z)[2])))
    # 2. image contract
    dn = torch.rand(4, 10, 10)
    v = torch.rand(4, 10, 10) > 0.3
    code = RL.pack_u8(dn, v)
    back = RL.unpack_u8(code)
    check("pack/unpack: valid channel exact", torch.equal(back[:, 1].bool(), v))
    check("pack/unpack: depth within 1/508 on valid, 0 on invalid",
          float((back[:, 0] - dn * v).abs().max()) <= 1 / 508 + 1e-6 and float(back[:, 0][~v].abs().max()) == 0.0)
    check("pack: valid depth 0 still valid (code 1)", int(RL.pack_u8(torch.zeros(1), torch.ones(1, dtype=torch.bool))) == 1)
    # 3. proprio
    obs = torch.arange(2 * RL.OBS_WIDTH, dtype=torch.float32).reshape(2, RL.OBS_WIDTH)
    p = RL.student_proprio(obs)
    check("proprio width 87", p.shape[1] == 87, p.shape)
    keep = [c for c in range(89) if c not in (13, 14)]
    exp = obs[:, keep].clone()
    exp[:, 11], exp[:, 12] = 1.0, 0.0
    check("proprio = obs[:, :89] minus cols 13-14, tile flags (1, 0)", torch.equal(p, exp))
    check("scan = obs[:, 89:197]", torch.equal(RL.teacher_scan(obs), obs[:, 89:197]))
    try:
        RL.student_proprio(obs[:, :1000])
        check("proprio refuses a wrong width", False)
    except ValueError:
        check("proprio refuses a wrong width", True)
    # 4. adaptive pool == F.adaptive_avg_pool2d; equal parameters at 100 and 50 px
    for hw in ((46, 46), (21, 21), (33, 47)):
        x = torch.randn(3, 5, *hw, dtype=torch.float64)
        y = RL.AdaptivePoolMM((21, 21))(x)
        check(f"AdaptivePoolMM == adaptive_avg_pool2d at {hw}",
              torch.allclose(y, F.adaptive_avg_pool2d(x, (21, 21)), atol=1e-12))
    torch.manual_seed(0)
    net = RL.ReconNet()
    o100 = net(torch.rand(2, 4, 2, 100, 100), torch.rand(2, 87))
    o50 = net(torch.rand(2, 4, 2, 50, 50), torch.rand(2, 87))
    check("one net runs both 100 and 50 px inputs (same parameters)",
          o100[0].shape == o50[0].shape == (2, 12 * 113) and o100[1].shape == (2, 108), RL.n_params(net))
    zn = RL.ReconNet(zero_depth=True)
    zn.load_state_dict(net.state_dict())
    a = zn(torch.rand(2, 4, 2, 100, 100), torch.ones(2, 87))
    b = zn(torch.rand(2, 4, 2, 100, 100), torch.ones(2, 87))
    check("zero-depth net ignores the images", torch.equal(a[0], b[0]))
    # the broadcast zero path == the plain net on explicit zero images (output AND gradient)
    pn = RL.ReconNet().double()
    zn2 = RL.ReconNet(zero_depth=True).double()
    zn2.load_state_dict(pn.state_dict())
    pr = torch.rand(3, 87, dtype=torch.float64)
    o1 = pn(torch.zeros(3, 4, 2, 50, 50, dtype=torch.float64), pr)
    o2 = zn2(torch.rand(3, 4, 2, 50, 50, dtype=torch.float64), pr)
    (o1[0].sum() + o1[1].sum()).backward()
    (o2[0].sum() + o2[1].sum()).backward()
    gd = max(float((p1.grad - p2.grad).abs().max()) for p1, p2 in zip(pn.parameters(), zn2.parameters()))
    check("zero-depth broadcast == plain net on zeros (output, gradient)",
          torch.allclose(o1[0], o2[0], atol=1e-12) and gd < 1e-9, gd)
    # 5. splits: deterministic, about 30 / 10.5 / 59.5 %
    sp = [RL.split_of("holes", e) for e in range(4000)]
    fr = {k: sp.count(k) / len(sp) for k in ("test", "val", "train")}
    check("split fractions ~ 0.30 / 0.105 / 0.595", abs(fr["test"] - 0.30) < 0.03 and abs(fr["val"] - 0.105) < 0.03, fr)
    check("split deterministic", sp[:50] == [RL.split_of("holes", e) for e in range(50)])
    # 6. the rule
    rng = np.random.default_rng(1)
    keys = [("holes", e) for e in range(30)] + [("suite", e) for e in range(60)]
    base = {k: 0.05 + 0.01 * rng.random() for k in keys}
    X = {1: {k: base[k] - 0.010 for k in keys}, 2: {k: base[k] - 0.011 for k in keys}}
    Y = {1: {k: base[k] for k in keys}, 2: {k: base[k] + 0.0005 for k in keys}}
    r = RL.compare(X, Y)
    check("rule: clear 1 cm win -> X", r["verdict"] == "X", (round(r["D"], 5), [round(v, 5) for v in r["ci95"]]))
    Y2 = {1: Y[1], 2: {k: v + 0.05 for k, v in Y[1].items()}}      # seed spread 5 cm > the 3.5 cm pooled win
    check("rule: win smaller than the seed spread -> none", RL.compare(X, Y2)["verdict"] == "none")
    check("rule: symmetric (Y vs X -> Y)", RL.compare(Y, X)["verdict"] == "Y")
    Z = {1: {k: base[k] + 0.001 * rng.standard_normal() for k in keys}, 2: {k: base[k] for k in keys}}
    check("rule: noise -> none", RL.compare(Z, Y)["verdict"] == "none")
    # row-balanced: one row of 30 episodes weighs as much as the 60-episode row
    rb = RL.balanced_mean({k: (1.0 if k[0] == "holes" else 0.0) for k in keys}, keys)
    check("row-balanced mean", abs(rb - 0.5) < 1e-12, rb)
    # 7. manifest compiles with the harness scheduler; block == env file
    sys.path.insert(0, str(TASKS / "crab_hex_forward_task" / "scripts"))
    from gait_eval import schedule as S
    sc, _ = S.load_manifest(PR / "manifests" / "scenarios_recon.yaml")
    c = S.compile_schedule(sc[0], dt=0.02, num_envs=2)
    print(f"     {sc[0].id}: episodes {sc[0].episodes}, steps {c.n_steps}, labels {c.hold_labels}")
    ho = dict(l.strip().split("=", 1) for l in open(CAMP / "probe_isaac" / "envs" / "p3b.holes.env")
              if l.strip().startswith("KRABBY_"))
    check("shake manifest env block == probe_isaac/envs/p3b.holes.env",
          all(ho.get(k) == v for k, v in sc[0].env_vars.items()))
    sc8, _ = S.load_manifest(CAMP / "probe_isaac" / "manifests" / "scenarios_s81p8.yaml")
    h8 = [s for s in sc8 if s.id == "holes__omni"][0]
    check("shake manifest env block == holes__omni's", h8.env_vars == sc[0].env_vars)
    # 8. camera lists
    spec = RL.load_camera_spec(PR / "cameras" / "shake_R_S3_E1_C0.json")
    check("shake camera list: 2 rigs, 8 distinct cameras", len(spec["rigs"]) == 2 and len(spec["cameras"]) == 8,
          {k: v for k, v in spec["rigs"].items()})
    for r, chk in spec["registry_check"].items():
        check(f"step-8 pose of {r} == registry (lens <= 1 mm, angles exact)", chk is not None and chk["ok"], chk)
    roles = [spec["cameras"][i]["role"] for i in spec["rigs"]["R_S3_E1"]]
    check("K order", tuple(roles) == RL.K_ORDER, roles)
    tmp = PR / "tests" / "_tmp_cams.json"
    tmp.write_text(json.dumps({"pose_source": "step8_set", "rigs": ["R_S3_E1", "R_S2_E1", "C0"]}))
    sp2 = RL.load_camera_spec(tmp)
    check("shared end cameras attached once (R_S3_E1 + R_S2_E1 + C0 -> 10 cameras)", len(sp2["cameras"]) == 10)
    tmp.write_text(json.dumps({"pose_source": "registry", "rigs": ["R_S3_E1"]}))
    sp3 = RL.load_camera_spec(tmp)
    same = all(np.allclose(sp3["cameras"][i]["lens"], spec["cameras"][j]["lens"])
               and sp3["cameras"][i]["yaw_deg"] == spec["cameras"][j]["yaw_deg"]
               for i, j in zip(sp3["rigs"]["R_S3_E1"], spec["rigs"]["R_S3_E1"]))
    check("registry and step8_set agree on R_S3_E1", same)
    tmp.unlink()
    trainer_fix_checks()
    print("FAILED: " + ", ".join(FAILS) if FAILS else "ALL PASS")
    return 1 if FAILS else 0


def trainer_fix_checks():
    """9. the 2026-10-27 trainer fix: input centring, the parameter-free feature LayerNorm, the loss beta, micro-batch
    gradient accumulation, the one-cycle schedule and the pre-fix flag set."""
    import s81_recon_train as T
    # input normalisation
    code = torch.tensor([[0, 1], [128, 255]], dtype=torch.uint8)                # invalid, depth 0, ~0.5, 1
    x = RL.unpack_u8(code)                                                       # (2 ch, 2, 2)
    xc = RL.normalise_images(x, "centred")
    check("centred input: invalid -> (0, -1)", float(xc[0, 0, 0]) == 0.0 and float(xc[1, 0, 0]) == -1.0)
    check("centred input: valid depth d -> 2d - 1 in [-1, 1], valid -> +1",
          torch.allclose(xc[0].flatten()[1:], 2 * x[0].flatten()[1:] - 1) and bool((xc[1].flatten()[1:] == 1).all())
          and float(xc[0, 0, 1]) == -1.0 and float(xc[0, 1, 1]) == 1.0)
    check("input norm 'none' is the identity", torch.equal(RL.normalise_images(x, "none"), x))
    # feature LayerNorm: no parameters, equal counts at 100 / 50 px, stateless (train == eval), zero path exact
    torch.manual_seed(0)
    a0, a1 = RL.ReconNet(), RL.ReconNet(feat_norm="ln")
    check("feat_norm ln adds no parameters", RL.n_params(a0) == RL.n_params(a1) == 4053528, RL.n_params(a1))
    a1.load_state_dict(a0.state_dict())
    im, pr = torch.rand(3, 4, 2, 50, 50), torch.rand(3, 87)
    y_tr = a1(im, pr)[0]
    a1.eval()
    check("feat_norm ln: train mode == eval mode", torch.equal(y_tr, a1(im, pr)[0]))
    a1.train()
    f = a1.base_backbone(im.reshape(12, 2, 50, 50))
    fn = a1._norm(f)
    ref = (f - f.mean(-1, keepdim=True)) / torch.sqrt(f.var(-1, unbiased=False, keepdim=True) + 1e-5)
    check("feat_norm ln: each camera feature -> (f - mean) / sqrt(var + 1e-5) over its 32 dims, no affine",
          float((fn - ref).abs().max()) < 1e-5 and float(fn.mean(-1).abs().max()) < 1e-5)
    pn = RL.ReconNet(feat_norm="ln").double()
    zn = RL.ReconNet(feat_norm="ln", zero_depth=True).double()
    zn.load_state_dict(pn.state_dict())
    prd = torch.rand(3, 87, dtype=torch.float64)
    o1 = pn(torch.zeros(3, 4, 2, 50, 50, dtype=torch.float64), prd)
    o2 = zn(torch.rand(3, 4, 2, 50, 50, dtype=torch.float64), prd)
    (o1[0].sum() + o1[1].sum()).backward()
    (o2[0].sum() + o2[1].sum()).backward()
    gd = max(float((p1.grad - p2.grad).abs().max()) for p1, p2 in zip(pn.parameters(), zn.parameters()))
    check("feat_norm ln: zero-depth broadcast == plain net on zeros (output, gradient)",
          torch.allclose(o1[0], o2[0], atol=1e-12) and gd < 1e-9, gd)
    try:
        RL.ReconNet(feat_norm="bn")
        check("ReconNet refuses an unknown feat_norm", False)
    except ValueError:
        check("ReconNet refuses an unknown feat_norm", True)
    # loss beta: quadratic below beta, linear above (scaled units); default 1.0 = 10 cm
    check("loss default beta = 1.0 (10 cm)", T.LOSS_BETA == 1.0)
    ring = torch.zeros(1, 12 * 113)
    ring[0, 0] = -0.34                                                          # one 34 cm pit cell
    pred = torch.zeros(1, 12 * 113)
    l_new = T.loss_fn(pred, torch.zeros(1, 108), ring, torch.zeros(1, 108), 0.0)[1]
    l_old = T.loss_fn(pred, torch.zeros(1, 108), ring, torch.zeros(1, 108), 0.0, beta=0.2)[1]
    check("loss: a 34 cm miss costs (3.4 - beta / 2) / n cells",
          abs(float(l_new) - (3.4 - 0.5) / 1356) < 1e-6 and abs(float(l_old) - (3.4 - 0.1) / 1356) < 1e-6)
    # micro-batch accumulation == one pass over the batch (no batch statistics anywhere in the net)
    torch.manual_seed(1)
    net = RL.ReconNet(feat_norm="ln").double()
    imb, prb = torch.rand(8, 4, 2, 50, 50, dtype=torch.float64), torch.rand(8, 87, dtype=torch.float64)
    rg, sc = 0.05 * torch.randn(8, 1356, dtype=torch.float64), torch.randn(8, 108, dtype=torch.float64)
    net.zero_grad()
    pr_, ps_ = net(imb, prb)
    T.loss_fn(pr_, ps_, rg, sc, 0.5)[0].backward()
    g_full = [p.grad.clone() for p in net.parameters()]
    net.zero_grad()
    for j in range(0, 8, 3):
        pr_, ps_ = net(imb[j:j + 3], prb[j:j + 3])
        (T.loss_fn(pr_, ps_, rg[j:j + 3], sc[j:j + 3], 0.5)[0] * (len(prb[j:j + 3]) / 8)).backward()
    gd = max(float((p.grad - g).abs().max()) for p, g in zip(net.parameters(), g_full))
    check("micro-batch gradient accumulation == full-batch gradient", gd < 1e-12, gd)
    # CLI: the new defaults are the fix; the documented pre-fix flag set parses
    src = (PR / "s81_recon_train.py").read_text()
    for flag, default in (("--loss-beta", "LOSS_BETA"), ("--lr-sched", '"onecycle"'), ("--min-epochs", "40"),
                          ("--max-epochs", "40"), ("--input-norm", '"centred"'), ("--feat-norm", '"ln"'),
                          ("--lr", "2e-3"), ("--micro-batch", "64")):
        check(f"trainer default {flag} = {default}", f'"{flag}", ' in src and f"default={default}" in
              src.split(f'"{flag}"', 1)[1].split("\n", 1)[0] + src.split(f'"{flag}"', 1)[1].split("\n", 2)[1])
    check("trainer has --skip-test (train / validation only)", '"--skip-test"' in src)


if __name__ == "__main__":
    sys.exit(main())
