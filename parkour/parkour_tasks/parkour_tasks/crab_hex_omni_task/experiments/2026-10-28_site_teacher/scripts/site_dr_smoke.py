"""DESIGN §6.6 (GPU, Kit): the site physics DR realised-value smoke -- what PhysX and the observation hold after the site
DR knobs armed it. WRITTEN, NOT YET RUN (main runs it through the queue: one Isaac process at a time).

Builds ``--task`` (Omni-Teacher) headless with the site DR knobs and the v2 layout (``--num-envs`` 256, a FIXED
``env.cfg.seed``), resets, steps ``--steps`` (2) zero-action steps, then reads back:

1. the footpad shapes' ``(static, dynamic, restitution)`` from ``root_physx_view.get_material_properties()`` (every
   shape of each footpad, through the event's own shape map ``site_dr.foot_shape_ranges``);
2. the ground material prim bound to ``/World/ground``: ``physics:staticFriction``, ``physics:dynamicFriction``,
   ``physics:restitution``, ``physxMaterial:frictionCombineMode``, ``physxMaterial:restitutionCombineMode``;
3. the robot material (``PlyWood``, the one the footpad prims are bound to) and its combine attributes (absent ->
   ``average``).

It recomputes the effective ``mu_s``, ``mu_d`` and ``e`` per (env, foot) with ``site_dr.effective`` from those USD
modes and values and asserts (each check recorded with its numbers; ``pass`` is their conjunction):

* ``mu_s`` in the ``KRABBY_SITE_FOOT_FRICTION`` range, ``mu_d / mu_s`` in ``KRABBY_SITE_FOOT_DYN_RATIO``, ``e`` in
  ``KRABBY_SITE_FOOT_RESTITUTION`` (PLAN dose: [0.25, 1.25], [0.7, 1.0], [0, 0.5]);
* the four modes as expected: ground friction ``multiply``, ground restitution ``max``, robot friction and restitution
  ``average`` (and the ground static friction 1.0, restitution 0);
* the six feet of an env share one draw (DESIGN §11.2), every shape of a foot holds it, the PhysX values equal the
  event's record (``env._krabby_site_foot_material``) exactly, and non-foot shapes were not written by it;
* the obs mu_eff channel (v2 reserved cols, ``obs_layout.RESERVED_V2`` order) equals the recomputed ``mu_s`` (1e-6);
* the obs delay channel equals the action term's per-env delay, and >= 1 env holds each value of the
  ``KRABBY_SITE_ACTION_DELAY`` range ({0, 1, 2} at the dose; asserted, not assumed -- deterministic at the fixed seed);
* the rod / cam scales lie in their ranges, and the cam actuator's ``effort_limit`` / saturation effort equal the
  captured nominals x the env's cam scale;
* the omni obs term carries ``prop_noise`` = ``KRABBY_SITE_PROP_NOISE`` (when armed).

Knobs: the launch env's ``KRABBY_*`` win; any of :data:`SMOKE_KNOBS` the launch env lacks is set to the PLAN dose
BEFORE Kit starts (never after: the eval process-state rule), and the result records which. The stage env
(``KRABBY_OMNI_PHASE`` preset, plant) comes from the launcher, as for any Omni-Teacher build.

    <isaac python> site_dr_smoke.py --headless [--task Isaac-Crab-Hex-Omni-Teacher-v0] [--num-envs 256]
        [--seed 20261028] [--steps 2] [--out <CAMP>/results/site_dr_smoke.json]
Writes ``{..., "pass": bool, "complete": true}`` (complete LAST); exit 0 when written.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from isaaclab.app import AppLauncher

CAMP = Path(__file__).resolve().parents[1]
#: The PLAN dose (DESIGN §6.1) plus the v2 layout (the mu_eff / delay channels exist only under v2).
SMOKE_KNOBS = {
    "KRABBY_OMNI_OBS_LAYOUT": "v2",
    "KRABBY_SITE_GROUND_COMBINE": "multiply",
    "KRABBY_SITE_FOOT_FRICTION": "0.25:1.25",
    "KRABBY_SITE_FOOT_DYN_RATIO": "0.7:1.0",
    "KRABBY_SITE_FOOT_RESTITUTION": "0:0.5",
    "KRABBY_SITE_ACTION_DELAY": "0:2",
    "KRABBY_SITE_PROP_NOISE": "1.0",
    "KRABBY_SITE_ROD_SCALE": "0.8:1.2",
    "KRABBY_SITE_CAM_SCALE": "0.8:1.2",
}

parser = argparse.ArgumentParser(description="Site teacher DESIGN §6.6: site physics DR realised-value smoke.")
parser.add_argument("--task", default="Isaac-Crab-Hex-Omni-Teacher-v0")
parser.add_argument("--num-envs", type=int, default=256)
parser.add_argument("--seed", type=int, default=20261028)
parser.add_argument("--steps", type=int, default=2)
parser.add_argument("--out", default=str(CAMP / "results" / "site_dr_smoke.json"))
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
# knobs before Kit starts -- the launch env wins; the defaults fill only what it lacks
DEFAULTED = {}
for _k, _v in SMOKE_KNOBS.items():
    if _k not in os.environ:
        os.environ[_k] = _v
        DEFAULTED[_k] = _v
app = AppLauncher(args).app

R = Path(__file__).resolve().parents[7]
PT = R / "parkour" / "parkour_tasks"
for _p in (PT, R / "parkour"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import parkour_tasks  # noqa: E402,F401  (registers the gym ids)
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from parkour_tasks.crab_hex_omni_task.config.crab_hex import obs_layout as ol  # noqa: E402
from parkour_tasks.crab_hex_omni_task.config.crab_hex import site_dr_knobs as sdk  # noqa: E402
from parkour_tasks.crab_hex_omni_task.mdp import site_dr  # noqa: E402

MU_TOL = 1e-6
VALUE_TOL = 1e-6          # float32 PhysX storage vs the float32 draw bounds
GROUND_PRIM = "/World/ground"
ROBOT_PRIM = "/World/envs/env_0/Robot"


# ================================================================================ helpers
def out_write(out: dict) -> None:
    out.pop("complete", None)
    out["complete"] = True                      # LAST key
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1, sort_keys=False, default=float))
    print(f"[site_dr smoke] wrote {args.out}", flush=True)


def check(out: dict, name: str, ok: bool, **info) -> None:
    out["checks"][name] = {"pass": bool(ok), **info}
    print(f"[site_dr smoke] {'PASS' if ok else 'FAIL'} {name} {info}", flush=True)


def attr(prim, name):
    a = prim.GetAttribute(name)
    if not a or not a.IsValid() or not a.HasAuthoredValue():
        return None
    v = a.Get()
    return str(v) if isinstance(v, str) else (float(v) if isinstance(v, (int, float)) else v)


def material_record(prim) -> dict:
    return {
        "path": str(prim.GetPath()),
        "static_friction": attr(prim, "physics:staticFriction"),
        "dynamic_friction": attr(prim, "physics:dynamicFriction"),
        "restitution": attr(prim, "physics:restitution"),
        "friction_combine": attr(prim, "physxMaterial:frictionCombineMode"),
        "restitution_combine": attr(prim, "physxMaterial:restitutionCombineMode"),
    }


def bound_physics_material(prim):
    """The material PhysX uses for ``prim``: the ``physics``-purpose binding, else the all-purpose one -- and only a
    material that carries ``UsdPhysics.MaterialAPI`` (a visual-only MDL binding is not a physics material, so it never
    stands in for one here)."""
    from pxr import UsdPhysics, UsdShade  # noqa: PLC0415

    api = UsdShade.MaterialBindingAPI(prim)
    for purpose in ("physics", UsdShade.Tokens.allPurpose):
        try:
            mat, _rel = api.ComputeBoundMaterial(materialPurpose=purpose)
        except Exception:  # noqa: BLE001 - older pxr signature
            mat, _rel = api.ComputeBoundMaterial(purpose)
        if mat and mat.GetPrim().IsValid() and mat.GetPrim().HasAPI(UsdPhysics.MaterialAPI):
            return mat.GetPrim()
    return None


def stage_materials(stage) -> dict:
    """(2) the ground's bound physics material(s) and (3) the footpads' bound material(s)."""
    from pxr import Usd, UsdPhysics  # noqa: PLC0415

    ground, robot = {}, {}
    root = stage.GetPrimAtPath(GROUND_PRIM)
    if root and root.IsValid():
        for prim in Usd.PrimRange(root):
            if prim.HasAPI(UsdPhysics.CollisionAPI) or prim.GetTypeName() == "Mesh":
                mat = bound_physics_material(prim)
                if mat is not None:
                    ground[str(mat.GetPath())] = material_record(mat)
        if not ground:                          # no binding found: every physics material under the ground prim
            for prim in Usd.PrimRange(root):
                if prim.HasAPI(UsdPhysics.MaterialAPI):
                    ground[str(prim.GetPath())] = material_record(prim)
    rroot = stage.GetPrimAtPath(ROBOT_PRIM)
    feet_bound = {}
    if rroot and rroot.IsValid():
        for prim in Usd.PrimRange(rroot):
            name = prim.GetName()
            if any(name == f"{leg}_Footpad" for leg in site_dr.FOOT_LEGS) or (
                    "_Footpad" in str(prim.GetPath()) and prim.HasAPI(UsdPhysics.CollisionAPI)):
                mat = bound_physics_material(prim)
                if mat is not None:
                    feet_bound[str(prim.GetPath())] = str(mat.GetPath())
                    robot[str(mat.GetPath())] = material_record(mat)
    return {"ground": ground, "robot": robot, "footpad_bindings": feet_bound}


def obs_cols() -> dict:
    res = ol.block_slices("v2")["reserved"].start
    off, cols = res, {}
    for name, width in ol.RESERVED_V2:
        cols[name] = slice(off, off + width)
        off += width
    return cols


# ================================================================================ main
def main() -> int:
    t0 = time.time()
    out = {"tool": "site_dr_smoke.py", "task": args.task, "num_envs": args.num_envs, "seed": args.seed,
           "steps": args.steps, "defaulted_knobs": DEFAULTED,
           "krabby_env": {k: v for k, v in sorted(os.environ.items()) if k.startswith("KRABBY_")}, "checks": {}}
    spec = sdk.parse_site_dr_knobs(os.environ)
    need = (sdk.SITE_GROUND_COMBINE_VAR, sdk.SITE_FOOT_FRICTION_VAR, sdk.SITE_ACTION_DELAY_VAR,
            sdk.SITE_ROD_SCALE_VAR, sdk.SITE_CAM_SCALE_VAR)
    if spec is None or any(spec[v] is None for v in need):
        raise SystemExit(f"site_dr_smoke needs {need} armed (got {spec})")
    f_lo, f_hi = spec[sdk.SITE_FOOT_FRICTION_VAR]
    r_lo, r_hi = spec[sdk.SITE_FOOT_DYN_RATIO_VAR]
    e_lo, e_hi = spec[sdk.SITE_FOOT_RESTITUTION_VAR]
    d_lo, d_hi = spec[sdk.SITE_ACTION_DELAY_VAR]
    out["ranges"] = {"mu_s": [f_lo, f_hi], "dyn_ratio": [r_lo, r_hi], "restitution": [e_lo, e_hi],
                     "delay": [d_lo, d_hi], "rod": list(spec[sdk.SITE_ROD_SCALE_VAR]),
                     "cam": list(spec[sdk.SITE_CAM_SCALE_VAR]), "prop_noise": spec[sdk.SITE_PROP_NOISE_VAR]}

    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    env_cfg.seed = args.seed
    tpm = env_cfg.scene.terrain.physics_material
    check(out, "cfg_ground_modes", (tpm.friction_combine_mode, tpm.restitution_combine_mode) == ("multiply", "max")
          and (env_cfg.sim.physics_material.friction_combine_mode,
               env_cfg.sim.physics_material.restitution_combine_mode) == ("multiply", "max"),
          terrain=[tpm.friction_combine_mode, tpm.restitution_combine_mode])
    env = gym.make(args.task, cfg=env_cfg)
    u = env.unwrapped
    n = int(u.num_envs)
    obs, _ = env.reset()
    zero = torch.zeros(n, u.action_manager.total_action_dim, device=u.device)
    for _ in range(args.steps):
        obs, _r, _te, _tr, _info = env.step(zero)
    pol = obs["policy"] if isinstance(obs, dict) else obs
    check(out, "obs_width_v2", int(pol.shape[-1]) == ol.total_width("v2"), width=int(pol.shape[-1]))

    # ---- (1) PhysX footpad materials
    asset = u.scene["robot"]
    ranges = site_dr.foot_shape_ranges(asset)
    mats = asset.root_physx_view.get_material_properties().detach().cpu().double()      # (N, S, 3)
    foot = torch.stack([mats[:, s0, :] for s0, _s1 in ranges], dim=1)                    # (N, 6, 3)
    every_shape = all(torch.equal(mats[:, k, :], mats[:, s0, :]) for s0, s1 in ranges for k in range(s0, s1))
    shared = bool(torch.equal(foot, foot[:, :1, :].expand_as(foot)))
    check(out, "foot_shapes_one_draw_per_env", every_shape and shared, every_shape=every_shape, shared=shared,
          shape_ranges=ranges, n_shapes=int(mats.shape[1]))
    rec = getattr(u, "_krabby_site_foot_material", None)
    check(out, "physx_equals_event_record", rec is not None and torch.equal(foot.float(), rec.float()),
          present=rec is not None)
    foot_cols = torch.zeros(mats.shape[1], dtype=torch.bool)
    for s0, s1 in ranges:
        foot_cols[s0:s1] = True
    nonfoot = mats[:, ~foot_cols, :]
    # the shipped event writes mu_d = mu_s and restitution 0 on every shape: the site event must not have touched
    # the non-foot shapes (asserted only when the shipped event is in the cfg; otherwise they hold the USD material)
    shipped = getattr(env_cfg.events, "physics_material", None) is not None
    nonfoot_ok = bool(torch.equal(nonfoot[..., 0], nonfoot[..., 1])) and bool((nonfoot[..., 2] == 0).all())
    check(out, "nonfoot_shapes_shipped_draw", nonfoot_ok or not shipped, shipped_event=shipped,
          n_nonfoot=int(nonfoot.shape[1]), mu_range=[float(nonfoot[..., 0].min()), float(nonfoot[..., 0].max())])

    # ---- (2) + (3) USD materials and modes
    import omni.usd  # noqa: PLC0415

    stage = omni.usd.get_context().get_stage()
    usd = stage_materials(stage)
    out["usd"] = usd
    ground = list(usd["ground"].values())
    robot = list(usd["robot"].values())
    g = ground[0] if len(ground) == 1 else None
    rb = robot[0] if len(robot) == 1 else None
    check(out, "one_ground_and_one_robot_material", g is not None and rb is not None,
          ground=[x["path"] for x in ground], robot=[x["path"] for x in robot])
    if g is None or rb is None:
        out["pass"] = False
        out["wall_s"] = time.time() - t0
        out_write(out)
        env.close()
        return 0
    g_fm = g["friction_combine"] or "average"
    g_rm = g["restitution_combine"] or "average"
    r_fm = rb["friction_combine"] or "average"
    r_rm = rb["restitution_combine"] or "average"
    check(out, "combine_modes", (g_fm, g_rm, r_fm, r_rm) == ("multiply", "max", "average", "average"),
          ground=[g_fm, g_rm], robot=[r_fm, r_rm], robot_material=rb["path"])
    g_s, g_d, g_e = (float(g[k]) if g[k] is not None else None
                     for k in ("static_friction", "dynamic_friction", "restitution"))
    check(out, "ground_values", (g_s, g_d, g_e) == (1.0, 1.0, 0.0), static=g_s, dynamic=g_d, restitution=g_e)

    # ---- effective values per (env, foot)
    mu_s = site_dr.effective(foot[..., 0], r_fm, g_s, g_fm)
    mu_d = site_dr.effective(foot[..., 1], r_fm, g_d, g_fm)
    e = site_dr.effective(foot[..., 2], r_rm, g_e, g_rm)
    ratio = mu_d / mu_s
    check(out, "mu_s_range", bool(((mu_s >= f_lo - VALUE_TOL) & (mu_s <= f_hi + VALUE_TOL)).all()),
          min=float(mu_s.min()), max=float(mu_s.max()))
    check(out, "dyn_ratio_range", bool(((ratio >= r_lo - VALUE_TOL) & (ratio <= r_hi + VALUE_TOL)).all()),
          min=float(ratio.min()), max=float(ratio.max()))
    check(out, "restitution_range", bool(((e >= e_lo - VALUE_TOL) & (e <= e_hi + VALUE_TOL)).all()),
          min=float(e.min()), max=float(e.max()))

    # ---- the observation's reserved channels
    cols = obs_cols()
    p = pol.detach().cpu().double()
    obs_mu = p[:, cols["mu_eff"]]
    err = float((obs_mu - mu_s).abs().max())
    check(out, "obs_mu_eff_equals_effective_mu_s", err <= MU_TOL, max_abs_err=err, cols=[cols["mu_eff"].start,
                                                                                         cols["mu_eff"].stop])
    term = u.action_manager.get_term("joint_pos")
    delay = getattr(term, "_site_delay", None)
    obs_delay = p[:, cols["delay"].start]
    ok_delay = delay is not None and torch.equal(obs_delay, delay.detach().cpu().double())
    held = sorted(set(delay.detach().cpu().tolist())) if delay is not None else []
    check(out, "obs_delay_equals_term_delay", ok_delay, col=cols["delay"].start)
    check(out, "every_delay_value_held", held == list(range(d_lo, d_hi + 1)), held=held,
          counts={str(v): int((delay == v).sum()) for v in range(d_lo, d_hi + 1)} if delay is not None else None)

    # ---- rod / cam scales and the cam actuator rows
    rod = getattr(term, "_rod_scale", None)
    cam = getattr(term, "_cam_scale", None)
    rlo, rhi = spec[sdk.SITE_ROD_SCALE_VAR]
    clo, chi = spec[sdk.SITE_CAM_SCALE_VAR]
    check(out, "rod_scale_range", rod is not None and bool(((rod >= rlo) & (rod <= rhi)).all()),
          min=None if rod is None else float(rod.min()), max=None if rod is None else float(rod.max()))
    check(out, "cam_scale_range", cam is not None and bool(((cam >= clo) & (cam <= chi)).all()),
          min=None if cam is None else float(cam.min()), max=None if cam is None else float(cam.max()))
    if cam is not None:
        act = term._cam_actuator_ref
        eff_ok = torch.allclose(act.effort_limit, term._cam_nom_effort * cam, rtol=0, atol=1e-6)
        sat_ok = torch.allclose(act._saturation_effort, term._cam_nom_sat * cam, rtol=0, atol=1e-6)
        check(out, "cam_actuator_rows", eff_ok and sat_ok, effort_ok=eff_ok, saturation_ok=sat_ok,
              nominal_effort=sorted(set(term._cam_nom_effort.flatten().tolist())),
              nominal_saturation=sorted(set(term._cam_nom_sat.flatten().tolist())))

    # ---- the noise param reached the observation term
    noise = spec[sdk.SITE_PROP_NOISE_VAR]
    if noise is not None:
        params = [tc.params for tc in u.observation_manager._group_obs_term_cfgs["policy"]]   # smoke-only private
        got = [pr.get("prop_noise") for pr in params if pr and "prop_noise" in pr]
        check(out, "prop_noise_param", got == [noise], got=got)

    out["foot_material_sample"] = foot[: min(4, n)].tolist()
    out["pass"] = all(c["pass"] for c in out["checks"].values())
    out["wall_s"] = time.time() - t0
    out_write(out)
    print(f"[site_dr smoke] pass={out['pass']}", flush=True)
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
