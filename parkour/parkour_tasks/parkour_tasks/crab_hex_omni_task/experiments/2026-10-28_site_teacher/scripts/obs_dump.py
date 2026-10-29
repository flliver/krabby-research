"""DESIGN §10.4 (GPU, Kit): the observation-layout dump -- what the omni policy observation holds under layout v1 and
v2 on a built env. WRITTEN, NOT YET RUN (main runs it through the queue: one Isaac process at a time).

ONE LAYOUT PER PROCESS. ``--layout`` sets ``KRABBY_OMNI_OBS_LAYOUT`` BEFORE Kit starts (the knob is read at config
build; never written after Kit starts: the eval process-state rule), so a v1 / v2 pair is two runs on the same launch
env file, then ``--compare`` (pure, no Kit) on their two JSONs. Main's four runs:

    <isaac python> obs_dump.py --headless --layout v1 --tag stripped     # the stripped eval env (gate row env file)
    <isaac python> obs_dump.py --headless --layout v2 --tag stripped
    <isaac python> obs_dump.py --headless --layout v1 --tag payload       # + the payload level row's KRABBY_PAYLOAD_*
    <isaac python> obs_dump.py --headless --layout v2 --tag payload
    <python> obs_dump.py --compare <CAMP>/results/obs_dump_v1_stripped.json <CAMP>/results/obs_dump_v2_stripped.json

Builds ``--task`` (Omni-Student-Play: cameras on) with ``--num-envs`` envs and a FIXED ``env.cfg.seed``, resets,
steps zero actions until ``--steps`` (a multiple of 5, so the last step is a scan refresh) and checks, on the
reset observation and the final one (each check recorded with its numbers; ``pass`` is their conjunction):

* widths: the policy observation is ``obs_layout.total_width(layout)`` (1149 / 1924) and every block of
  ``obs_layout.blocks`` is finite;
* the agent cfg (``rsl_rl_cfg_entry_point``): v1 has no ``obs_layout`` record; v2 has ``layout_record("v2", H)`` and
  the actor / its history encoder / the estimator carry ``network_sizes("v2", H)``;
* mass column: v1 = the raw ``get_masses()[:, body_id]`` read clipped by the term's ±100 (bug b: the 158.76 kg body
  reads 100, so payload mass is invisible to v1 -- confirmed live on the first smoke, 2026-10-28); v2 =
  ``(m - 158.76) / 100`` of the same read;
* payload channel (v2): ``payload_kg / 100`` of the live payload term (0 when the payload is off);
* flat readings (final obs, alive envs, on the spawn pad): the median of the scan rays within ``--inner-m`` of the
  body centre equals ``flat_reading(z_s, level_under(x_s, y_s), layout)`` within ``--flat-tol`` on >= 95 % of envs;
  v2 also each foot patch's median (the feet stand on the pad). The v2 flat value itself (``z_s - level - 1.05``,
  ~0 at the settled stance) is reported, not asserted;
* mu_eff (v2): the six channels equal ``site_dr.effective(first footpad shape mu, average, ground mu, ground mode)``
  recomputed from ``get_material_properties()`` and the cfg's ground material (1e-6); with the shipped DR only
  (no site foot event) the six are equal per env and lie in ``[(1 + 0.6) / 2, (1 + 2.0) / 2]`` = [0.8, 1.5] when the
  ground is static 1.0 / ``average`` (the stripped-eval nominal, DESIGN §6.4);
* delay channel (v2): equals the action term's ``realised_delay_steps()``; with the site delay unarmed, 1.0 on every
  env (the phase-mode nominal, PLAN item 11);
* soil channels (v2): exact zeros; tile flags (v2): cols 11-12 = (1, 0) in the current step and all 10 history
  frames;
* mirror: ``build_mirrors(env, width)`` on the real scene (v2 dispatches before ``_resolve_layout``): both planes
  have ``obs_dim == width`` and are involutions on the real observation (exact).

``--compare`` (no Kit): the two dumps' RESET observations (saved as npz next to the JSON) agree outside the
layout-dependent blocks -- prop except cols 11-12, priv_explicit, priv_latent cols 1-52 -- to 1e-5, and the mass
columns agree after de-normalising (1e-3). A cross-process mismatch is to be read against the eval process-state
note (two bitwise-repeatable classes), not as a layout bug, before anything else.

    <isaac python> obs_dump.py --headless [--layout v1|v2] [--tag stripped] [--task Isaac-Crab-Hex-Omni-Student-Play-v0]
        [--num-envs 32] [--seed 20261028] [--steps 50] [--out <CAMP>/results/obs_dump_<layout>_<tag>.json]
Writes ``{..., "pass": bool, "complete": true}`` (complete LAST) and ``<out>.npz``; exit 0 when written.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

CAMP = Path(__file__).resolve().parents[1]
FLAT_TOL_M = 0.03          # roughness +-0.02 m and the nearest-pixel / ray quantisation
INNER_M = 0.6              # rays under the chassis (the ray caster hits the terrain mesh only)
ENV_FRAC = 0.95
EQ_TOL = 1e-5
MASS_TOL = 1e-3
MU_TOL = 1e-6


def out_write(out: dict, path: str) -> None:
    out.pop("complete", None)
    out["complete"] = True                      # LAST key
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(out, indent=1, sort_keys=False, default=float))
    print(f"[obs_dump] wrote {path}", flush=True)


def check(out: dict, name: str, ok: bool, **info) -> None:
    out["checks"][name] = {"pass": bool(ok), **info}
    print(f"[obs_dump] {'PASS' if ok else 'FAIL'} {name} {info}", flush=True)


# ================================================================================ --compare (pure, no Kit)
def compare(a_json: str, b_json: str, out_path: str | None) -> int:
    import numpy as np  # noqa: PLC0415

    a, b = (json.loads(Path(p).read_text()) for p in (a_json, b_json))
    by = {a["layout"]: (a, a_json), b["layout"]: (b, b_json)}
    if set(by) != {"v1", "v2"}:
        raise SystemExit(f"--compare needs one v1 and one v2 dump, got {sorted(by)}")
    (d1, p1), (d2, p2) = by["v1"], by["v2"]
    o1 = np.load(p1 + ".npz")["obs_reset"].astype(np.float64)
    o2 = np.load(p2 + ".npz")["obs_reset"].astype(np.float64)
    s1, s2 = d1["block_slices"], d2["block_slices"]
    out = {"tool": "obs_dump.py --compare", "v1": p1, "v2": p2, "checks": {}}
    check(out, "same_env_and_seed", d1["krabby_env_sans_layout"] == d2["krabby_env_sans_layout"]
          and d1["seed"] == d2["seed"] and d1["num_envs"] == d2["num_envs"] and d1["task"] == d2["task"])
    prop = [c for c in range(s1["prop"][0], s1["prop"][1]) if c not in d2["tile_flag_cols"]]
    err = float(np.abs(o1[:, prop] - o2[:, prop]).max())
    check(out, "prop_sans_tile_flags", err <= EQ_TOL, max_abs=err)
    pe1, pe2 = slice(*s1["priv_explicit"]), slice(*s2["priv_explicit"])
    err = float(np.abs(o1[:, pe1] - o2[:, pe2]).max())
    check(out, "priv_explicit", err <= EQ_TOL, max_abs=err)
    l1, l2 = s1["priv_latent"][0], s2["priv_latent"][0]
    err = float(np.abs(o1[:, l1 + 1:l1 + 53] - o2[:, l2 + 1:l2 + 53]).max())
    check(out, "priv_latent_sans_mass", err <= EQ_TOL, max_abs=err)
    m2 = o2[:, l2] * d2["mass_scale_kg"] + d2["mass_ref_kg"]
    # v1's mass column is the raw mass clipped by the term's ±100 (bug b); v2 carries the unclipped normalised mass,
    # so v2 de-normalised and then clipped must equal v1, and v2 de-normalised must exceed the clip (bug b live).
    err = float(np.abs(o1[:, l1] - np.clip(m2, -100.0, 100.0)).max())
    check(out, "mass_denormalised", err <= MASS_TOL, max_abs=err, v2_mass_kg=[float(m2.min()), float(m2.max())],
          v1_column=[float(o1[:, l1].min()), float(o1[:, l1].max())])
    out["pass"] = all(c["pass"] for c in out["checks"].values())
    out_write(out, out_path or str(Path(p2).with_name(Path(p2).stem.replace("_v2", "") + "_compare.json")))
    return 0


if "--compare" in sys.argv:
    _cp = argparse.ArgumentParser(description="obs_dump --compare: v1 vs v2 reset observations (no Kit).")
    _cp.add_argument("--compare", nargs=2, required=True, metavar=("DUMP_A_JSON", "DUMP_B_JSON"))
    _cp.add_argument("--out", default=None)
    _ca = _cp.parse_args()
    sys.exit(compare(*_ca.compare, _ca.out))


# ================================================================================ the Kit dump
from isaaclab.app import AppLauncher  # noqa: E402

parser = argparse.ArgumentParser(description="Site teacher DESIGN §10.4: observation layout v1 / v2 dump.")
parser.add_argument("--layout", choices=("v1", "v2"), default="v2")
parser.add_argument("--tag", default="stripped", help="names the launch env (stripped / payload ...) in the output")
parser.add_argument("--task", default="Isaac-Crab-Hex-Omni-Student-Play-v0")
parser.add_argument("--num-envs", type=int, default=32)
parser.add_argument("--seed", type=int, default=20261028)
parser.add_argument("--steps", type=int, default=50)
parser.add_argument("--flat-tol", type=float, default=FLAT_TOL_M)
parser.add_argument("--inner-m", type=float, default=INNER_M)
parser.add_argument("--out", default=None)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.steps <= 0 or args.steps % 5:
    raise SystemExit(f"--steps must be a positive multiple of 5 (the scan refresh), got {args.steps}")
OUT = args.out or str(CAMP / "results" / f"obs_dump_{args.layout}_{args.tag}.json")
# the layout before Kit starts (the knob is read at config build); everything else is the launch env's
LAUNCH_LAYOUT = os.environ.get("KRABBY_OMNI_OBS_LAYOUT")
os.environ["KRABBY_OMNI_OBS_LAYOUT"] = args.layout
if "Student" in args.task:
    args.enable_cameras = True
app = AppLauncher(args).app

R = Path(__file__).resolve().parents[7]
PT = R / "parkour" / "parkour_tasks"
for _p in (PT, R / "parkour"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import parkour_tasks  # noqa: E402,F401  (registers the gym ids)
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402
from parkour_tasks.crab_hex_omni_task.config.crab_hex import omni_knobs  # noqa: E402
from parkour_tasks.crab_hex_omni_task.mdp import crab_hex_omni_mirror, site_dr, site_raster  # noqa: E402
from parkour_tasks.crab_hex_omni_task.mdp.omni_events import payload_term  # noqa: E402

ol = omni_knobs._ol              # the path-loaded obs_layout module every consumer reads


# ================================================================================ helpers
def omni_term(u):
    """The live omni observation term instance of the policy group."""
    for tc in u.observation_manager._group_obs_term_cfgs["policy"]:     # smoke-only private
        if hasattr(tc.func, "OBSERVED_COMMAND_SLOTS") and not isinstance(tc.func, type):
            return tc.func
    raise RuntimeError("no omni observation term in the policy group")


def policy_obs(obs):
    return (obs["policy"] if isinstance(obs, dict) else obs).detach()


def frac(ok: torch.Tensor) -> float:
    return float(ok.float().mean()) if ok.numel() else 0.0


def agent_checks(out: dict, layout: str, hist: int) -> None:
    agent = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
    record = getattr(agent, "obs_layout", None)
    if layout == "v1":
        check(out, "agent_cfg_v1_has_no_record", record is None, record=record)
        return
    want = ol.network_sizes("v2", hist)
    actor = agent.policy.actor
    got = {name: {k: getattr(t, k, None) for k in want}
           for name, t in (("actor", actor), ("state_history_encoder", actor.state_history_encoder),
                           ("estimator", agent.estimator))}
    sizes_ok = all(got[n][k] == want[k] for n in got for k in want if not (n == "estimator" and k == "num_hist"))
    check(out, "agent_cfg_v2_record_and_sizes", record == ol.layout_record("v2", hist) and sizes_ok,
          record=record, sizes=got, want=want)


def flat_checks(out: dict, u, term, obs: torch.Tensor, layout: str, alive: torch.Tensor) -> None:
    sl = ol.block_slices(layout)
    pos = term.ray_sensor.data.pos_w
    level = site_raster.level_under(u, pos[:, 0], pos[:, 1]).to(pos.device)
    flat = ol.flat_reading(pos[:, 2], level, layout).to(obs.device)                    # (N,)
    level = level.to(obs.device)
    pts = torch.as_tensor(ol.scan_grid_points(layout), device=obs.device)
    inner = (pts.abs() <= args.inner_m).all(dim=-1)
    scan = obs[:, sl["scan"]][:, inner]
    med = scan.median(dim=-1).values
    err = (med - flat).abs()
    ok = err <= args.flat_tol
    check(out, "scan_inner_median_is_the_flat_reading", frac(ok[alive]) >= ENV_FRAC, frac=frac(ok[alive]),
          n_alive=int(alive.sum()), n_inner_rays=int(inner.sum()), max_err=float(err[alive].max()) if alive.any()
          else None, tol=args.flat_tol)
    out["flat_value"] = {"median": float(flat[alive].median()) if alive.any() else None,
                         "min": float(flat[alive].min()) if alive.any() else None,
                         "max": float(flat[alive].max()) if alive.any() else None,
                         "level_nonzero_envs": int((level != 0).sum())}
    if layout == "v2":
        n = ol.PATCH_N * ol.PATCH_N
        patch = obs[:, sl["foot_patches"]].reshape(obs.shape[0], len(ol.FEET), n)
        pmed = patch.median(dim=-1).values                                              # (N, 6)
        perr = (pmed - flat[:, None]).abs()
        pok = (perr <= args.flat_tol).all(dim=-1)
        check(out, "foot_patch_medians_are_the_flat_reading", frac(pok[alive]) >= ENV_FRAC, frac=frac(pok[alive]),
              max_err=float(perr[alive].max()) if alive.any() else None, tol=args.flat_tol)


def v2_channel_checks(out: dict, u, term, obs: torch.Tensor, label: str) -> None:
    sl = ol.block_slices("v2")
    n = obs.shape[0]
    res, cols = sl["reserved"].start, {}
    for name, width in ol.RESERVED_V2:
        cols[name] = slice(res, res + width)
        res += width
    # payload
    pt = payload_term(u)
    kg = torch.zeros(n, dtype=torch.float64) if pt is None else pt.payload_kg.detach().cpu().double()
    got = obs[:, cols["payload"]].reshape(n).cpu().double()
    err = float((got - kg / 100.0).abs().max())
    check(out, f"{label}_payload_channel", err <= EQ_TOL, max_abs=err, payload_on=pt is not None,
          kg=[float(kg.min()), float(kg.max())])
    # mu_eff
    asset = u.scene["robot"]
    first = [s0 for s0, _s1 in site_dr.foot_shape_ranges(asset)]
    mats = asset.root_physx_view.get_material_properties().detach().cpu()
    pm = u.cfg.scene.terrain.physics_material
    want = site_dr.effective(mats[:, first, 0].float(), site_dr.ROBOT_COMBINE_MODE, float(pm.static_friction),
                             pm.friction_combine_mode).double()
    mu = obs[:, cols["mu_eff"]].cpu().double()
    err = float((mu - want).abs().max())
    check(out, f"{label}_mu_eff_is_the_recomputed_effective_mu", err <= MU_TOL, max_abs=err,
          ground=[float(pm.static_friction), pm.friction_combine_mode], range=[float(mu.min()), float(mu.max())])
    if getattr(u, "_krabby_site_foot_material", None) is None:
        shared = bool(torch.equal(mu, mu[:, :1].expand_as(mu)))
        nominal = float(pm.static_friction) == 1.0 and pm.friction_combine_mode == "average"
        in_band = bool(((mu >= 0.8 - MU_TOL) & (mu <= 1.5 + MU_TOL)).all())
        check(out, f"{label}_mu_eff_shipped_dr_nominal", shared and (in_band or not nominal), shared=shared,
              nominal_ground=nominal, in_band=in_band)
    # delay
    act = u.action_manager.get_term("joint_pos")
    realised = act.realised_delay_steps().detach().cpu().double()
    got = obs[:, cols["delay"]].reshape(n).cpu().double()
    check(out, f"{label}_delay_is_the_realised_delay", bool(torch.equal(got, realised)),
          values=sorted(set(got.tolist())))
    if getattr(act, "_site_delay", None) is None:
        check(out, f"{label}_delay_nominal_is_1", bool((got == 1.0).all()), values=sorted(set(got.tolist())))
    # soil + tile flags
    soil = obs[:, cols["soil_sinkage"].start:cols["soil_stiffness"].stop]
    check(out, f"{label}_soil_zeros", bool((soil == 0).all()))
    h0 = sl["history"].start
    # The history buffer is all zeros right after a reset in BOTH layouts (the shipped pipeline; confirmed on the
    # first smoke, 2026-10-28), so only FILLED history frames (a non-zero prop row) must carry the pair.
    flags = [obs[:, list(ol.TILE_FLAG_COLS)]]
    for j in range(ol.OBS_HISTORY_FRAMES):
        frame = obs[:, h0 + j * ol.N_PROP:h0 + (j + 1) * ol.N_PROP]
        filled = (frame != 0).any(dim=1)
        flags.append(frame[filled][:, list(ol.TILE_FLAG_COLS)])
    pair = torch.tensor(ol.TILE_FLAG_PAIR, device=obs.device, dtype=obs.dtype)
    check(out, f"{label}_tile_flags_constant", all(bool((f == pair).all()) for f in flags))


def mass_checks(out: dict, term, obs: torch.Tensor, layout: str, label: str) -> None:
    col = ol.block_slices(layout)["priv_latent"].start
    m = term.asset.root_physx_view.get_masses()[:, term.body_id].detach().cpu().double().reshape(obs.shape[0], -1)
    m = m[:, 0]
    got = obs[:, col].cpu().double()
    # v1 keeps the shipped term's whole-group clip (bug b, bitwise by design); v2 normalises before it.
    want = m.clamp(-100.0, 100.0) if layout == "v1" else (m - ol.MASS_REF_KG) / ol.MASS_SCALE_KG
    err = float((got - want).abs().max())
    check(out, f"{label}_mass_column", err <= EQ_TOL, col=col, max_abs=err, mass_kg=[float(m.min()), float(m.max())],
          column=[float(got.min()), float(got.max())])


def mirror_checks(out: dict, u, obs: torch.Tensor, width: int) -> None:
    lr, fa = crab_hex_omni_mirror.build_mirrors(u, width)
    for name, m in (("lr", lr), ("fa", fa)):
        twice = m.mirror_obs(m.mirror_obs(obs))
        check(out, f"mirror_{name}_involution_on_real_obs", int(m.obs_dim) == width and torch.equal(twice, obs),
              obs_dim=int(m.obs_dim), cls=type(m).__name__, max_abs=float((twice - obs).abs().max()))


# ================================================================================ main
def main() -> int:
    t0 = time.time()
    layout = args.layout
    env_now = {k: v for k, v in sorted(os.environ.items()) if k.startswith("KRABBY_")}
    hist = ol.parse_hist_frames(os.environ.get(ol.OBS_HIST_FRAMES_VAR), layout=layout) or ol.OBS_HISTORY_FRAMES
    width = ol.total_width(layout)
    out = {"tool": "obs_dump.py", "layout": layout, "tag": args.tag, "task": args.task, "num_envs": args.num_envs,
           "seed": args.seed, "steps": args.steps, "hist_frames": hist, "launch_layout": LAUNCH_LAYOUT,
           "krabby_env": env_now,
           "krabby_env_sans_layout": {k: v for k, v in env_now.items() if k != ol.OBS_LAYOUT_VAR},
           "block_slices": {k: [s.start, s.stop] for k, s in ol.block_slices(layout).items()},
           "tile_flag_cols": list(ol.TILE_FLAG_COLS), "mass_ref_kg": ol.MASS_REF_KG,
           "mass_scale_kg": ol.MASS_SCALE_KG, "checks": {}}
    agent_checks(out, layout, hist)

    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    env_cfg.seed = args.seed
    pat = env_cfg.scene.height_scanner.pattern_cfg
    out["scanner"] = {"resolution": float(pat.resolution), "size": [float(v) for v in pat.size]}
    want = ol.SCAN[layout]
    check(out, "cfg_scanner_pattern", abs(float(pat.resolution) - want["resolution"]) < 1e-9
          and all(abs(float(a) - b) < 1e-9 for a, b in zip(pat.size, want["size"])), **out["scanner"])
    env = gym.make(args.task, cfg=env_cfg)
    u = env.unwrapped
    n = int(u.num_envs)
    term = omni_term(u)
    check(out, "term_layout", getattr(term, "obs_layout", "v1") == layout, term=getattr(term, "obs_layout", None))

    obs, _ = env.reset()
    o_reset = policy_obs(obs).clone()
    zero = torch.zeros(n, u.action_manager.total_action_dim, device=u.device)
    for _ in range(args.steps):
        obs, _r, _te, _tr, _info = env.step(zero)
    o_final = policy_obs(obs).clone()
    alive = (u.episode_length_buf.detach() >= args.steps).cpu()
    out["n_alive"] = int(alive.sum())
    out["common_step_counter"] = int(u.common_step_counter)

    for label, o in (("reset", o_reset), ("final", o_final)):
        check(out, f"{label}_width", int(o.shape[-1]) == width, width=int(o.shape[-1]), want=width)
        finite = {name: bool(torch.isfinite(o[:, s]).all()) for name, s in ol.block_slices(layout).items()}
        check(out, f"{label}_blocks_finite", all(finite.values()), blocks=finite)
        mass_checks(out, term, o, layout, label)
        if layout == "v2":
            v2_channel_checks(out, u, term, o, label)
    flat_checks(out, u, term, o_final.cpu(), layout, alive)
    mirror_checks(out, u, o_final, width)

    np.savez_compressed(OUT + ".npz", obs_reset=o_reset.cpu().numpy(), obs_final=o_final.cpu().numpy(),
                        alive=alive.numpy())
    out["block_stats_final"] = {name: {"min": float(o_final[:, s].min()), "max": float(o_final[:, s].max()),
                                       "mean": float(o_final[:, s].mean())}
                                for name, s in ol.block_slices(layout).items()}
    out["pass"] = all(c["pass"] for c in out["checks"].values())
    out["wall_s"] = time.time() - t0
    out_write(out, OUT)
    print(f"[obs_dump] pass={out['pass']}", flush=True)
    env.close()
    return 0


if __name__ == "__main__":
    rc = 1
    try:
        rc = main()
    except Exception:  # noqa: BLE001
        import traceback

        traceback.print_exc()
    finally:
        app.close()
    sys.exit(rc)
