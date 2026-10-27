"""PLAN step 3b (GPU, Kit): what the student's cameras deliver on the M_ZED_S2_E1 rig -- one frame per camera + dose.

Builds the student env with the launch env's camera knobs (set before Kit starts, by ``isaac_gate.sh`` + the env file),
drives the legs with a smooth sinusoid (``s81_smoke.py``'s action), and per policy step reads every depth group the
student reads. Records, per camera:

* shape / dtype / device of the observation group (ZED ``(N, 58, 87)``; SEN0581 ``(N, 2, H, W)``), and any NaN / inf;
* SEN0581 dose: the fraction of (env, step) with a delivered frame (``delivered_t_capture`` not NaN: D3 latency
  0.05-0.30 s and the ring is cleared at reset, so early steps deliver nothing), the valid-pixel fraction of delivered
  frames, ``depth_norm`` quantiles on valid pixels, delivered age quantiles;
* ZED: value quantiles;
* one saved frame per camera: the first env with a delivered frame at a step >= ``--save-after`` (``.npy`` of the raw
  observation + a ``.png`` when matplotlib is importable). No RecordVideo.

    <isaac python> s81_student_frames.py --headless --out DIR [--num-envs 16] [--steps 300] [--save-after 100]
Writes ``DIR/frames.json`` (``"complete": true`` LAST); exit 0 when written. Never writes the process env.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="s81 student PLAN step 3b: camera frames + delivered dose.")
parser.add_argument("--task", default="Isaac-Crab-Hex-Omni-Student-Play-v0")
parser.add_argument("--num-envs", type=int, default=16)
parser.add_argument("--steps", type=int, default=300)
parser.add_argument("--save-after", type=int, default=100)
parser.add_argument("--action-amp", type=float, default=0.3)
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--out", required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

R = Path(__file__).resolve().parents[7]
for p in (R / "parkour" / "parkour_tasks", R / "parkour"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import parkour_tasks  # noqa: E402,F401  (registers the gym ids)
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from parkour_tasks.crab_hex_omni_task.config.crab_hex import omni_camera_s81 as s81  # noqa: E402

OUT = Path(args.out)


def actions(u, k: int) -> torch.Tensor:
    """A smooth per-joint sinusoid (``s81_smoke.actions``): the legs move, the robot mostly stays up."""
    n, a = u.num_envs, u.action_manager.total_action_dim
    g = torch.Generator(device="cpu").manual_seed(1234)
    phi = (torch.rand(n, a, generator=g) * 2 * math.pi).to(u.device)
    f = (0.5 + torch.rand(n, a, generator=g)).to(u.device)
    return args.action_amp * torch.sin(2 * math.pi * f * k * u.step_dt + phi)


def term_of(u, group: str):
    """The (only) term instance of an observation group (private manager attrs: diagnostics only)."""
    return u.observation_manager._group_obs_term_cfgs[group][0].func


def q(x: torch.Tensor) -> dict:
    x = x.detach().float().flatten()
    if x.numel() == 0:
        return {"n": 0}
    qs = torch.quantile(x[:1_000_000].cpu(), torch.tensor([0.0, 0.05, 0.5, 0.95, 1.0]))
    return {"n": int(x.numel()), "min": float(qs[0]), "p05": float(qs[1]), "p50": float(qs[2]), "p95": float(qs[3]),
            "max": float(qs[4])}


def save_frame(name: str, img: torch.Tensor) -> str:
    arr = img.detach().float().cpu().numpy()
    np.save(OUT / f"{name}.npy", arr)
    try:
        import matplotlib  # noqa: PLC0415

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # noqa: PLC0415

        chans = arr if arr.ndim == 3 else arr[None]
        fig, axes = plt.subplots(1, len(chans), figsize=(4 * len(chans), 4), squeeze=False)
        for i, ch in enumerate(chans):
            axes[0, i].imshow(ch, cmap="viridis")
            axes[0, i].set_title(f"{name} ch{i}")
            axes[0, i].axis("off")
        fig.savefig(OUT / f"{name}.png", dpi=80, bbox_inches="tight")
        plt.close(fig)
    except Exception as e:  # noqa: BLE001 -- the .npy is the record; the png is a convenience
        return f"npy only ({e})"
    return "npy+png"


def main() -> int:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    layout = s81.student_layout(os.environ)
    out = {"tool": "s81_student_frames.py", "task": args.task, "seed": args.seed, "layout": layout,
           "krabby_env": {k: v for k, v in sorted(os.environ.items()) if k.startswith("KRABBY_")}}
    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    env_cfg.seed = args.seed
    env = gym.make(args.task, cfg=env_cfg)
    u = env.unwrapped
    obs, _ = env.reset()
    mono, s81g = list(layout["depth_groups"]), list(layout["s81_groups"])
    terms = {g: term_of(u, g) for g in s81g}
    acc = {g: {"delivered": 0, "slots": 0, "valid_px": 0.0, "px": 0, "dn": [], "age": [], "nonfinite": 0} for g in s81g}
    zacc = {g: {"vals": [], "nonfinite": 0} for g in mono}
    saved, shapes = {}, {}
    for k in range(args.steps):
        with torch.inference_mode():
            obs, _r, _te, _tr, _ex = env.step(actions(u, k))
        for g in mono:
            x = obs[g]
            shapes[g] = [list(x.shape), str(x.dtype), str(x.device)]
            zacc[g]["nonfinite"] += int((~torch.isfinite(x)).sum())
            if k % 10 == 0:
                zacc[g]["vals"].append(x[:, ::4, ::4].flatten().cpu())
            if g not in saved and k >= args.save_after:
                saved[g] = {"step": k, "env": 0, "file": save_frame(g, x[0])}
        for g in s81g:
            x, t = obs[g], terms[g]
            shapes[g] = [list(x.shape), str(x.dtype), str(x.device)]
            a = acc[g]
            a["nonfinite"] += int((~torch.isfinite(x)).sum())
            dl = torch.isfinite(t.delivered_t_capture)
            a["delivered"] += int(dl.sum())
            a["slots"] += int(dl.numel())
            if dl.any():
                v = x[dl, 1] > 0.5
                a["valid_px"] += float(v.float().sum())
                a["px"] += int(v.numel())
                if k % 10 == 0:
                    a["dn"].append(x[dl, 0][v].flatten().cpu())
                    a["age"].append(t.delivered_age[dl].flatten().cpu())
                if g not in saved and k >= args.save_after:
                    e = int(torch.nonzero(dl)[0])
                    saved[g] = {"step": k, "env": e, "file": save_frame(g, x[e]),
                                "valid_frac": float((x[e, 1] > 0.5).float().mean())}
    cams = {}
    for g in mono:
        z = zacc[g]
        cams[g] = {"shape_dtype_device": shapes.get(g), "nonfinite": z["nonfinite"],
                   "values": q(torch.cat(z["vals"])) if z["vals"] else {"n": 0}}
    for g in s81g:
        a = acc[g]
        cams[g] = {"shape_dtype_device": shapes.get(g), "nonfinite": a["nonfinite"],
                   "delivered_frac": a["delivered"] / max(a["slots"], 1),
                   "valid_px_frac_of_delivered": a["valid_px"] / max(a["px"], 1),
                   "depth_norm_valid": q(torch.cat(a["dn"])) if a["dn"] else {"n": 0},
                   "delivered_age_s": q(torch.cat(a["age"])) if a["age"] else {"n": 0}}
    want = {g: [args.num_envs, 58, 87] for g in mono}
    want.update({g: [args.num_envs] + list(layout["s81_shape"]) for g in s81g})
    out.update(cameras=cams, saved=saved, steps=args.steps, num_envs=args.num_envs)
    out["checks"] = {
        "shapes": all(shapes.get(g, [None])[0] == w for g, w in want.items()),
        "finite": all(c["nonfinite"] == 0 for c in cams.values()),
        "every_camera_saved": all(g in saved for g in mono + s81g),
        "every_s81_delivers": all(cams[g]["delivered_frac"] > 0.5 and cams[g]["valid_px_frac_of_delivered"] > 0.05
                                  for g in s81g),
    }
    out["pass"] = all(out["checks"].values())
    out["wall_s"] = time.time() - t0
    out.pop("complete", None)
    out["complete"] = True  # LAST key
    (OUT / "frames.json").write_text(json.dumps(out, indent=1, default=float))
    print(f"[s81 frames] pass={out['pass']} checks={out['checks']} wrote {OUT / 'frames.json'}", flush=True)
    env.close()
    return 0


if __name__ == "__main__":
    rc = 1
    try:
        rc = main()
    except Exception:  # noqa: BLE001 -- print before the Kit teardown can hang
        import traceback

        traceback.print_exc()
    finally:
        app.close()
    sys.exit(rc)
