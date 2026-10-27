"""CPU-only per-scan-cell action sensitivity of the F19 teacher T* (p3b model_25992).

LOCAL SENSITIVITY ONLY: the linearisation points are eval states reconstructed from saved npz
(the recon.py method from 2026-09-30_rl_algorithm_review/artifacts/impl-audit), with the 108 height
cells filled as a FLAT patch (root z - mean terrain z under the feet - 0.3, clipped to [-1, 1]).
The true per-cell heights are not recorded, so on obstacle rows the linearisation point is the
flat approximation. Architecture copied from recon.py and loaded strict=True.

Layout (omni_student_step.py:50-57): obs_buf 0:89, heights 89:197 (9 x 12, idx = iy*9+ix,
x = -1.2+0.3 ix, y = -1.7+0.3 iy), priv_explicit 197:206 (true lin vel x2, zeros), priv_latent 206:259,
history 259:1149. Teacher act path (eval_crab_hex_gait.py:1724-1727): obs[207:216] = estimator(obs[:75]),
policy(obs, hist_encoding=True). The actor's 132-wide "scan" slice = obs[75:207].
"""
import glob, json, os, sys
import numpy as np
import torch, torch.nn as nn

torch.set_num_threads(8)
REPO = "/home/nickmagus/krabby/krabby-research/parkour"
sys.path.insert(0, REPO + "/parkour_tasks/parkour_tasks/crab_hex_forward_task/mdp")
import crab_hex_linkage as linkage  # noqa: E402

CKPT = REPO + "/parkour_tasks/parkour_tasks/crab_hex_omni_task/policy/f19_8_p3b_payload180/model_25992.pt"
LR = REPO + "/outputs/omni_plan/task4/F19/lr"
SETS = {
    "suite_L000": glob.glob(LR + "/T4F19_p3b_L000/suite__omni/seed001/*")[0],
    "field_hard": glob.glob(LR + "/T4F19_p3b/field_hard__omni/seed001/*")[0],
}
OUT = os.path.dirname(os.path.abspath(__file__))
NUM_PROP, NUM_SCAN, NUM_PE, NUM_PL, NUM_HIST = 75, 132, 9, 41, 10
P = 89
H0 = 89  # first height column


class StateHistoryEncoder(nn.Module):
    def __init__(self, input_size, tsteps, output_size, channel_size):
        super().__init__()
        self.tsteps = tsteps
        self.encoder = nn.Sequential(nn.Linear(input_size, 3 * channel_size), nn.ELU())
        self.conv_layers = nn.Sequential(
            nn.Conv1d(3 * channel_size, 2 * channel_size, 4, 2), nn.ELU(),
            nn.Conv1d(2 * channel_size, channel_size, 2, 1), nn.ELU(), nn.Flatten())
        self.linear_output = nn.Sequential(nn.Linear(channel_size * 3, output_size), nn.ELU())

    def forward(self, obs):
        nd = obs.shape[0]; T = self.tsteps
        proj = self.encoder(obs.reshape([nd * T, -1]))
        out = self.conv_layers(proj.reshape([nd, T, -1]).permute((0, 2, 1)))
        return self.linear_output(out)


def mlp(dims, out_act_last=False, tanh_last=False):
    layers = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if i < len(dims) - 2:
            layers.append(nn.ELU())
        elif tanh_last:
            layers.append(nn.Tanh())
        elif out_act_last:
            layers.append(nn.ELU())
    return nn.Sequential(*layers)


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.priv_encoder = mlp([NUM_PL, 64, 20], out_act_last=True)
        self.history_encoder = StateHistoryEncoder(NUM_PROP, NUM_HIST, 20, 10)
        self.scan_encoder = mlp([NUM_SCAN, 128, 64, 32], tanh_last=True)
        self.actor_backbone = mlp([NUM_PROP + 32 + NUM_PE + 20, 512, 256, 128, 18])

    def forward(self, obs):
        scan_latent = self.scan_encoder(obs[:, NUM_PROP:NUM_PROP + NUM_SCAN])
        pe = obs[:, NUM_PROP + NUM_SCAN:NUM_PROP + NUM_SCAN + NUM_PE]
        lat = self.history_encoder(obs[:, -NUM_HIST * NUM_PROP:].reshape(-1, NUM_HIST, NUM_PROP))
        return self.actor_backbone(torch.cat([obs[:, :NUM_PROP], scan_latent, pe, lat], dim=1))


class Wrap(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = Actor()
        self.critic = mlp([1149, 512, 256, 128, 1])
        self.std_raw = nn.Parameter(torch.ones(18))


ck = torch.load(CKPT, map_location="cpu", weights_only=False)
pol = Wrap(); pol.load_state_dict(ck["model_state_dict"], strict=True); pol.eval()
est = mlp([NUM_PROP, 128, 64, 9])
est.load_state_dict({k.replace("estimator.", ""): v for k, v in ck["estimator_state_dict"].items()}, strict=True)
est.eval()


def teacher(obs):
    o = torch.cat([obs[:, :207], est(obs[:, :75]), obs[:, 216:]], dim=1)
    return pol.actor(o)


def default_pos(n):
    if "Hip_Femur" in n: return 0.027169998105984527
    if "Femur_Tibia" in n: return 0.31020612922871676 if n[1] == "L" else -0.31020612922871676
    return 0.0


def quat_to_rp(q):
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
    return roll, pitch


def load_set(EVAL, n_ep=60, stride=7, on_flat=1):
    meta = json.load(open(os.path.join(EVAL, "run_meta.json")))
    jn = meta["joint_names"]
    if isinstance(jn, str):
        jn = eval(jn)
    bm = meta["body_masses_kg"]
    if isinstance(bm, str):
        bm = eval(bm)
    mass0 = bm[0]
    dpos = np.array([default_pos(n) for n in jn], dtype=np.float32)
    cam_ids = [i for i, n in enumerate(jn) if "CamShaft" in n]
    legs = ["FL", "FR", "ML", "MR", "RL", "RR"]
    pitch_ids = [jn.index(f"{l}_Hip_Femur_RevoluteJoint") for l in legs]
    knee_ids = [jn.index(f"{l}_Femur_Tibia_RevoluteJoint") for l in legs]

    def contact_fill(jp, tau, rod_prev):
        th = torch.tensor(jp[:, pitch_ids]); tk = torch.tensor(jp[:, knee_ids])
        ma_h = linkage.hip_moment_arm(th).clamp_min(1e-4)
        ma_k = linkage.knee_moment_arm(th, tk.abs()).clamp_min(1e-4)
        fh = torch.tensor(np.abs(tau[:, pitch_ids])) / ma_h / linkage.HIP_FORCE_N
        fk = torch.tensor(np.abs(tau[:, knee_ids])) / ma_k / linkage.KNEE_FORCE_N
        gh = (torch.tensor(np.abs(rod_prev[:, :6])) / (0.3 * linkage.HIP_SPEED_M_S)).clamp(0, 1)
        gk = (torch.tensor(np.abs(rod_prev[:, 6:])) / (0.3 * linkage.KNEE_SPEED_M_S)).clamp(0, 1)
        ch = gh * (0.1 + fh).clamp(0, 1.5); ck_ = gk * (0.1 + fk).clamp(0, 1.5)
        return (torch.maximum(ch, ck_) - 0.5).numpy()

    def build(d):
        T = d["actions"].shape[0]
        roll, pitch = quat_to_rp(d["root_quat_w"])
        cmd = d["cmd_applied"]
        jpd = d["joint_pos"] - dpos[None]
        jpd[:, cam_ids] = (jpd[:, cam_ids] + np.pi) % (2 * np.pi) - np.pi
        last_act = np.zeros_like(d["actions"]); last_act[1:] = np.clip(d["actions"][:-1], -1, 1)
        rod_prev = np.zeros_like(d["rod_speed"]); rod_prev[1:] = d["rod_speed"][:-1]
        cf = contact_fill(d["joint_pos"], d["applied_torque"], rod_prev)
        fe = np.clip(d["heading_err"], -0.6, 0.6)
        ob = np.concatenate([
            d["root_ang_vel_b"] * 0.25, roll[:, None], pitch[:, None], cmd[:, 2:3], fe[:, None], fe[:, None],
            cmd[:, 0:2], np.linalg.norm(cmd[:, 0:2], axis=1, keepdims=True),
            np.full((T, 1), 1.0 - on_flat), np.full((T, 1), float(on_flat)),
            d["root_lin_vel_b"][:, :2] * 2.0, d["clock_obs"], jpd, d["joint_vel"] * 0.05, last_act, cf],
            axis=1).astype(np.float32)
        assert ob.shape[1] == P, ob.shape
        hz = np.clip(d["root_pos_w"][:, 2] - d["terrain_z"].mean(1) - 0.3, -1, 1)
        heights = np.repeat(hz[:, None], 108, axis=1)
        pe = np.concatenate([d["root_lin_vel_b"] * 2.0, np.zeros((T, 6))], axis=1)
        pl = np.zeros((T, 53), dtype=np.float32); pl[:, 0] = mass0
        hist = np.zeros((T, 10 * P), dtype=np.float32)
        for t in range(T):
            rows = [ob[t - 10 + k] if t - 10 + k >= 0 else ob[0] for k in range(10)]
            hist[t] = np.concatenate(rows)
        full = np.concatenate([ob, heights, pe, pl, hist], axis=1).astype(np.float32)
        assert full.shape[1] == 1149
        return full, hz

    files = sorted(glob.glob(os.path.join(EVAL, "raw", "episode_*.npz")))
    rng = np.random.default_rng(0); rng.shuffle(files)
    O, A, Z, TS = [], [], [], []
    for f in files[:n_ep]:
        d = np.load(f)
        alive = ~np.cumsum(d["done"]).astype(bool)
        full, hz = build(d)
        idx = np.arange(12, len(full)); idx = idx[alive[idx]][::stride]
        if len(idx) == 0:
            continue
        O.append(full[idx]); A.append(d["actions"][idx]); Z.append(hz[idx])
        TS.append(d["terrain_z"][idx].std(1))
    return (torch.tensor(np.concatenate(O)), torch.tensor(np.concatenate(A)), np.concatenate(Z),
            np.concatenate(TS), meta)


cells = np.array([(-1.2 + 0.3 * (i % 9), -1.7 + 0.3 * (i // 9)) for i in range(108)])
res = {"cells_xy": cells.round(3).tolist()}
for name, path in SETS.items():
    on_flat = 1 if name.startswith("suite") else 0
    obs, acts, hz, tstd, meta = load_set(path, on_flat=on_flat)
    with torch.no_grad():
        mu = teacher(obs)
    err = (mu - acts)
    corr = np.mean([np.corrcoef(mu[:, j].numpy(), acts[:, j].numpy())[0, 1] for j in range(18)])
    r = {"n_states": int(obs.shape[0]), "hz_median": float(np.median(hz)),
         "recon_mae": float(err.abs().mean()), "recon_mean_corr": float(corr),
         "act_abs_mean": float(acts.abs().mean()),
         "act_step_change_proxy": None}
    # gradient d mu / d h_i (all 18 actions), L2 over actions, mean over states
    o = obs.clone().requires_grad_(True)
    J = torch.zeros(obs.shape[0], 18, 108)
    out = teacher(o)
    for j in range(18):
        g, = torch.autograd.grad(out[:, j].sum(), o, retain_graph=True)
        J[:, j, :] = g[:, H0:H0 + 108]
    gnorm = J.norm(dim=1)  # (N,108)
    r["grad_l2_mean"] = gnorm.mean(0).numpy().round(5).tolist()
    # finite differences per cell: bump (+5 cm ground -> h - 0.05), pit (+0.05), bar 10 cm (h - 0.10)
    with torch.no_grad():
        for tag, dh in (("bump05", -0.05), ("pit05", 0.05), ("bump10", -0.10)):
            vals = np.zeros(108)
            for i in range(108):
                o2 = obs.clone(); o2[:, H0 + i] = (o2[:, H0 + i] + dh).clamp(-1, 1)
                vals[i] = float((teacher(o2) - mu).norm(dim=1).mean())
            r["fd_" + tag] = vals.round(5).tolist()
        # slice-level ablations for scale
        def dmu(fn):
            o2 = obs.clone(); fn(o2)
            return float((teacher(o2) - mu).norm(dim=1).mean())
        sl = {}
        sl["all108_ground_up_5cm"] = dmu(lambda o2: o2[:, H0:H0 + 108].sub_(0.05))
        sl["all108_ground_up_10cm"] = dmu(lambda o2: o2[:, H0:H0 + 108].sub_(0.10))
        sl["all108_to_mean_over_states"] = dmu(lambda o2: o2[:, H0:H0 + 108].copy_(obs[:, H0:H0 + 108].mean(0)))
        sl["all108_zero"] = dmu(lambda o2: o2[:, H0:H0 + 108].zero_())
        sl["underbody12_ground_up_10cm"] = None
        ub = [i for i in range(108) if abs(cells[i, 0]) <= 0.3556 and abs(cells[i, 1]) <= 0.6096]
        r["underbody_cells"] = ub
        sl["underbody12_ground_up_10cm"] = dmu(lambda o2: o2[:, [H0 + i for i in ub]].sub_(0.10) if False else o2.__setitem__((slice(None), [H0 + i for i in ub]), o2[:, [H0 + i for i in ub]] - 0.10))
        sl["truevel_197_200_to_mean"] = dmu(lambda o2: o2[:, 197:200].copy_(obs[:, 197:200].mean(0)))
        sl["mass_206_plus90kg"] = dmu(lambda o2: o2[:, 206].add_(90.0))
        sl["act8_contact6_75_89_to_mean"] = dmu(lambda o2: o2[:, 75:89].copy_(obs[:, 75:89].mean(0)))
        # scan latent replaced by its mean (what a constant 'blind' latent costs)
        o3 = obs.clone(); o3[:, 207:216] = est(o3[:, :75])
        A_ = pol.actor
        sl_lat = A_.scan_encoder(o3[:, 75:207])
        hl = A_.history_encoder(o3[:, -750:].reshape(-1, 10, 75))
        m_mean = A_.actor_backbone(torch.cat([o3[:, :75], sl_lat.mean(0, keepdim=True).expand_as(sl_lat), o3[:, 207:216], hl], 1))
        sl["scan_latent_to_mean"] = float((m_mean - mu).norm(dim=1).mean())
        # natural scale: step-to-step change of the recorded action is not available per pair here;
        # use the policy sigma and |mu| scale
        from math import tanh
        r["slice_ablations_meanL2"] = sl
        # gradient of scan latent wrt slice blocks (encoder-only importance)
        W0 = A_.scan_encoder[0].weight.detach()  # (128,132); col k <-> obs 75+k
        colnorm = W0.norm(dim=0).numpy()
        r["scan_enc_L0_colnorm"] = {"act8_contact6": float(colnorm[0:14].mean()),
                                    "heights108": float(colnorm[14:122].mean()),
                                    "truevel3": float(colnorm[122:125].mean()),
                                    "zeros6": float(colnorm[125:131].mean()),
                                    "mass1": float(colnorm[131])}
    res[name] = r
    print(name, {k: v for k, v in r.items() if not isinstance(v, list)})
json.dump(res, open(os.path.join(OUT, "sens.json"), "w"), indent=1)
