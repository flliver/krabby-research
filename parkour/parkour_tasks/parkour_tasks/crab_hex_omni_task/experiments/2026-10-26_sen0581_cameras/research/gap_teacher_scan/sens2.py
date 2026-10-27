"""Structure of the T* scan Jacobian + structured-obstacle FD (local sensitivity only). Reuses sens.py's loader."""
import os, json
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "sens.py")).read()
exec(src.split("cells = np.array")[0])
cells = np.array([(-1.2 + 0.3 * (i % 9), -1.7 + 0.3 * (i // 9)) for i in range(108)])
out = {}
for name, path in SETS.items():
    on_flat = 1 if name.startswith("suite") else 0
    obs, acts, hz, tstd, meta = load_set(path, n_ep=40, stride=9, on_flat=on_flat)
    o = obs.clone().requires_grad_(True)
    y = teacher(o)
    J = torch.zeros(obs.shape[0], 18, 108)
    for j in range(18):
        g, = torch.autograd.grad(y[:, j].sum(), o, retain_graph=True)
        J[:, j] = g[:, H0:H0 + 108]
    u = torch.ones(108) / 108 ** 0.5
    Ju = J @ u  # (N,18)
    frac_uniform = float((Ju.pow(2).sum((1))).sum() / J.pow(2).sum())
    # SVD of stacked Jacobian (N*18 x 108): spectrum share
    S = torch.linalg.svdvals(J.reshape(-1, 108))
    share = (S ** 2 / (S ** 2).sum()).numpy()
    v1 = torch.linalg.svd(J.reshape(-1, 108), full_matrices=False).Vh[0].numpy()
    r = {"n": int(obs.shape[0]), "frac_energy_uniform_dir": frac_uniform,
         "svd_energy_share_top5": share[:5].round(4).tolist(),
         "v1_cos_with_uniform": float(abs(v1 @ u.numpy())),
         "v1_min_max": [float(v1.min()), float(v1.max())]}
    mu = y.detach()
    def fd(idx, dh):
        with torch.no_grad():
            o2 = obs.clone(); cols = [H0 + i for i in idx]
            o2[:, cols] = (o2[:, cols] + dh).clamp(-1, 1)
            return float((teacher(o2) - mu).norm(dim=1).mean())
    # structured obstacles: bars across x (one y-row of 9 cells) and along y (one x-column of 12), +9 cm and +15 cm
    rows = {f"row_y{cells[iy*9,1]:+.1f}": [iy * 9 + ix for ix in range(9)] for iy in range(12)}
    cols = {f"col_x{cells[ix,0]:+.1f}": [iy * 9 + ix for iy in range(12)] for ix in range(9)}
    r["bar09_rows"] = {k: round(fd(v, -0.09), 4) for k, v in rows.items()}
    r["bar09_cols"] = {k: round(fd(v, -0.09), 4) for k, v in cols.items()}
    # regions
    ub = [i for i in range(108) if abs(cells[i, 0]) <= 0.3556 and abs(cells[i, 1]) <= 0.6096]
    feetL = [i for i in range(108) if abs(cells[i, 0]) <= 0.31 and 0.69 <= cells[i, 1] <= 1.01]
    feetR = [i for i in range(108) if abs(cells[i, 0]) <= 0.31 and -1.11 <= cells[i, 1] <= -0.79]
    front = [i for i in range(108) if cells[i, 0] >= 0.59 and abs(cells[i, 1]) <= 0.61]
    rear = [i for i in range(108) if cells[i, 0] <= -0.59 and abs(cells[i, 1]) <= 0.61]
    outer = [i for i in range(108) if abs(cells[i, 1]) >= 1.29]
    reg = {"underbody": ub, "feet_ring_left": feetL, "feet_ring_right": feetR, "front_strip": front,
           "rear_strip": rear, "outer_y>=1.3": outer, "all": list(range(108))}
    r["region_ncells"] = {k: len(v) for k, v in reg.items()}
    for tag, dh in (("up09", -0.09), ("up15", -0.15), ("pit08", 0.08)):
        r["region_" + tag] = {k: round(fd(v, dh), 4) for k, v in reg.items()}
    # per-cell gradient share by region
    gn = J.norm(dim=1).mean(0).numpy()
    r["region_grad_share"] = {k: round(float(gn[v].sum() / gn.sum()), 4) for k, v in reg.items()}
    # natural scale: |mu_t - mu_{t-1}| is not available (states strided); report |mu - mean mu|
    r["mu_dev_from_mean_L2"] = float((mu - mu.mean(0)).norm(dim=1).mean())
    out[name] = r
    print(name, json.dumps(r)[:3000])
json.dump(out, open(os.path.join(OUT, "sens2.json"), "w"), indent=1)
