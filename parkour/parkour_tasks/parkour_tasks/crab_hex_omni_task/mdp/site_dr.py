# SPDX-License-Identifier: BSD-3-Clause
"""Site physics DR (construction-site teacher, PLAN step 5; DESIGN §6): the producers, the foot material event, the
action-term draws and the proprioceptive noise.

Everything here is DEFAULT OFF: the knobs (``config/crab_hex/site_dr_knobs.py``) arm it, and with them unset nothing
in this module is ever called by a live env (the producers :func:`foot_mu_eff` / :func:`action_delay_steps` are read
only by the v2 observation term, which is itself off by default).

What lives here:

* PhysX material combining (:data:`COMBINE_PRIORITY`, :func:`combine`, :func:`effective`). Two touching shapes use the
  HIGHER-priority combine mode of their two materials (average 0 < min 1 < multiply 2 < max 3). The robot's shapes
  keep the USD material's mode (``PlyWood`` carries no ``physxMaterial:*CombineMode`` -> average,
  :data:`ROBOT_COMBINE_MODE`); the ground's mode comes from ``env.cfg.scene.terrain.physics_material``.
* The reserved-channel producers the v2 observation term reads (DESIGN §4.6): :func:`foot_mu_eff` -- the effective
  STATIC friction per foot, (N, 6) float32, cached on the env -- and :func:`action_delay_steps` -- the action term's
  realised delay in policy steps, (N,) float32.
* :class:`site_foot_material` -- the startup event ``KRABBY_SITE_FOOT_FRICTION`` arms (DESIGN §6.2): per env ONE draw
  shared by the six footpads, ``mu_s ~ U(lo, hi)``, ``mu_d = mu_s * U(r_lo, r_hi)``, ``e ~ U(e_lo, e_hi)``, written
  onto every shape of each footpad only (its OWN per-link shape map, built in ``__init__``). It runs after the shipped
  all-shape ``physics_material`` draw (the knob appends it), so the non-foot shapes keep that draw.
* :func:`draw_site_actions` -- the per-reset draws of the action term's per-env delay, rod-speed scale and cam-effort
  scale (``crab_hex_forward_task/mdp/parkour_actions.py`` calls it only when one of the three knobs is armed).
* :data:`PROP_NOISE_SCALE` / :func:`apply_prop_noise_` -- the uniform proprioceptive noise (DESIGN §6.5), applied
  in place to the 89-wide per-step vector by the omni observation term when ``prop_noise > 0``.

RNG (DESIGN §0.3): every draw here comes from a PRIVATE ``torch.Generator`` seeded ``env.cfg.seed + salt``
(:func:`site_seed`, the ``omni_events.payload_seed`` pattern); nothing consumes the global torch stream, so arming a
site knob never moves another random stream of the env.

Importable without Isaac (``torch`` only at module scope; ``ManagerTermBase`` falls back to a stand-in exactly as in
``omni_events``), so the CPU tests path-load it. See ``tests/unit/test_site_dr.py``.
"""
from __future__ import annotations

import math

import torch

# NOTE: guarded like ``omni_events`` -- CPU suites path-load this module without Isaac (or under a stub
# ``isaaclab.managers`` that lacks the class). In a Kit process the real class is importable; IsaacLab's manager
# refuses a class term that is not a real ``ManagerTermBase`` subclass (TypeError), so the stand-in can never reach a
# live env silently.
try:
    from isaaclab.managers import ManagerTermBase
except ImportError:  # pragma: no cover - CPU stub only

    class ManagerTermBase:  # noqa: D101 - interface of isaaclab.managers.ManagerTermBase
        def __init__(self, cfg, env):
            self.cfg = cfg
            self._env = env

        @property
        def num_envs(self) -> int:
            return self._env.num_envs

        @property
        def device(self):
            return self._env.device

        def reset(self, env_ids=None) -> None:
            pass


__all__ = [
    "COMBINE_PRIORITY", "ROBOT_COMBINE_MODE", "FOOT_LEGS", "FOOT_BODY_FMT", "N_PROP",
    "SITE_FOOT_SALT", "SITE_ACT_SALT", "PROP_NOISE_SALT", "site_seed", "make_generator",
    "combine", "effective",
    "link_shape_counts", "foot_shape_ranges", "check_foot_material_params", "draw_foot_material",
    "site_foot_material", "foot_mu_eff", "action_delay_steps",
    "draw_site_actions",
    "PROP_NOISE_SCALE", "PROP_NOISE_COLS", "apply_prop_noise_",
]

# ------------------------------------------------------------------------------ constants
#: PhysX combine-mode priority: two materials in contact use the mode with the HIGHER number.
COMBINE_PRIORITY = {"average": 0, "min": 1, "multiply": 2, "max": 3}
#: The robot shapes' combine mode (friction and restitution): the USD ``PlyWood`` material sets none -> average.
#: The Kit smoke (``site_dr_smoke.py``) reads the material prim and asserts it.
ROBOT_COMBINE_MODE = "average"
#: Feet in the order every per-foot channel uses (the obs layout's ``FEET``; FL, FR, ML, MR, RL, RR).
FOOT_LEGS = ("FL", "FR", "ML", "MR", "RL", "RR")
FOOT_BODY_FMT = "{}_Footpad"
#: Width of the per-step proprioceptive vector (obs cols 0-88, both layouts).
N_PROP = 89

#: Private-generator salts: the big-endian ASCII of ``b"sitefoot"``, ``b"siteact"``, ``b"sitenoise"`` (the last one
#: is wider than 63 bits; :func:`site_seed` reduces mod 2**63). Pinned by the tests.
SITE_FOOT_SALT = 0x73697465666F6F74
SITE_ACT_SALT = 0x73697465616374
PROP_NOISE_SALT = 0x736974656E6F697365


def site_seed(env_seed, salt: int) -> int:
    """The private generator's seed for an env seed (``None`` -> as for 0): ``(env_seed + salt) mod 2**63``."""
    base = 0 if env_seed is None else int(env_seed)
    return (base + int(salt)) % (1 << 63)


def make_generator(env_seed, salt: int, device="cpu") -> torch.Generator:
    """A ``torch.Generator`` on ``device`` seeded :func:`site_seed` ``(env_seed, salt)``."""
    gen = torch.Generator(device=device)
    gen.manual_seed(site_seed(env_seed, salt))
    return gen


# ------------------------------------------------------------------------------ material combining
def _check_mode(mode) -> str:
    if mode not in COMBINE_PRIORITY:
        raise ValueError(f"unknown PhysX combine mode {mode!r} (one of {tuple(COMBINE_PRIORITY)})")
    return mode


def combine(a, b, mode) -> torch.Tensor:
    """``a`` and ``b`` (tensors or numbers, broadcast) combined under ``mode``: average / min / multiply / max."""
    _check_mode(mode)
    ta = torch.as_tensor(a)
    tb = torch.as_tensor(b, device=ta.device)
    if mode == "average":
        return (ta + tb) / 2
    if mode == "min":
        return torch.minimum(ta, tb)
    if mode == "multiply":
        return ta * tb
    return torch.maximum(ta, tb)


def effective(a, mode_a, b, mode_b) -> torch.Tensor:
    """The coefficient PhysX uses for two materials in contact: the higher-priority of the two modes applied."""
    mode = max(_check_mode(mode_a), _check_mode(mode_b), key=COMBINE_PRIORITY.__getitem__)
    return combine(a, b, mode)


# ------------------------------------------------------------------------------ foot shape map
def link_shape_counts(asset) -> list[int]:
    """Shapes per articulation link, in body order (``root_physx_view.link_paths[0]``), summed and checked against
    ``root_physx_view.max_shapes`` -- the loop of ``parkour_isaaclab/envs/mdp/events.py`` (shipped material event)."""
    view = asset.root_physx_view
    counts = [int(asset._physics_sim_view.create_rigid_body_view(path).max_shapes) for path in view.link_paths[0]]
    if sum(counts) != int(view.max_shapes):
        raise ValueError(f"site foot shape map: per-link shapes sum to {sum(counts)}, but the articulation view has "
                         f"{int(view.max_shapes)} shapes")
    return counts


def foot_shape_ranges(asset, legs=FOOT_LEGS, counts=None) -> list[tuple[int, int]]:
    """``[(start, stop), ...]`` shape-index range of each leg's footpad, in ``legs`` order.

    A foot's shapes are ``[sum of the shapes of the earlier links, + its own)`` in articulation body order; the body
    index comes from ``asset.find_bodies("<leg>_Footpad")`` (by name, never by sensor order).
    """
    counts = link_shape_counts(asset) if counts is None else list(counts)
    out = []
    for leg in legs:
        name = FOOT_BODY_FMT.format(leg)
        ids, _names = asset.find_bodies(name)
        if len(ids) != 1:
            raise ValueError(f"site foot shape map: {name!r} matched {len(ids)} bodies")
        b = int(ids[0])
        if counts[b] < 1:
            raise ValueError(f"site foot shape map: {name!r} (body {b}) has no collision shape")
        start = sum(counts[:b])
        out.append((start, start + counts[b]))
    return out


# ------------------------------------------------------------------------------ the foot material event
def check_foot_material_params(friction_range, dyn_ratio_range, restitution_range) -> None:
    """Refuse a malformed event (a hand-built cfg can bypass the knob parsers): the §6.1 bounds."""
    (f_lo, f_hi), (r_lo, r_hi), (e_lo, e_hi) = (tuple(float(x) for x in r) for r in
                                                (friction_range, dyn_ratio_range, restitution_range))
    vals = (f_lo, f_hi, r_lo, r_hi, e_lo, e_hi)
    if not all(math.isfinite(v) for v in vals):
        raise ValueError(f"site_foot_material: non-finite param in {vals}")
    if not 0.0 < f_lo <= f_hi:
        raise ValueError(f"site_foot_material: friction_range needs 0 < lo <= hi, got {tuple(friction_range)}")
    if not 0.0 < r_lo <= r_hi <= 1.0:
        raise ValueError(f"site_foot_material: dyn_ratio_range needs 0 < lo <= hi <= 1, got {tuple(dyn_ratio_range)}")
    if not 0.0 <= e_lo <= e_hi <= 1.0:
        raise ValueError(f"site_foot_material: restitution_range needs 0 <= lo <= hi <= 1, "
                         f"got {tuple(restitution_range)}")


def draw_foot_material(n: int, generator: torch.Generator, friction_range, dyn_ratio_range,
                       restitution_range) -> torch.Tensor:
    """``(n, 3)`` float32 ``(mu_s, mu_d, e)`` from ``generator`` only, one ``(n, 3)`` uniform block per call.

    ``mu_s = lo + (hi - lo) u0``; ``mu_d = mu_s * (r_lo + (r_hi - r_lo) u1)``; ``e = e_lo + (e_hi - e_lo) u2``.
    """
    u = torch.rand((int(n), 3), generator=generator, dtype=torch.float32)
    f_lo, f_hi = (float(x) for x in friction_range)
    r_lo, r_hi = (float(x) for x in dyn_ratio_range)
    e_lo, e_hi = (float(x) for x in restitution_range)
    mu_s = f_lo + (f_hi - f_lo) * u[:, 0]
    mu_d = mu_s * (r_lo + (r_hi - r_lo) * u[:, 1])
    e = e_lo + (e_hi - e_lo) * u[:, 2]
    return torch.stack((mu_s, mu_d, e), dim=-1)


class site_foot_material(ManagerTermBase):
    """Startup event: the site foot material (``KRABBY_SITE_FOOT_FRICTION`` + DYN_RATIO + RESTITUTION).

    Params (all required; ``site_dr_knobs.site_foot_event_params``): ``asset_cfg`` (the robot), ``friction_range``,
    ``dyn_ratio_range``, ``restitution_range``, ``foot_legs`` (:data:`FOOT_LEGS`).

    Per env ONE draw shared by its six feet (DESIGN §11.2), written as ``(mu_s, mu_d, e)`` on every shape of each
    footpad (the shape map is the event's own, never the shipped event's state); every other shape keeps what the
    shipped ``physics_material`` event drew. The realised values are kept as ``realised`` (N, 6, 3) float32 CPU and
    published as ``env._krabby_site_foot_material`` (the object :func:`foot_mu_eff` prefers over a PhysX read).
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        params = cfg.params
        check_foot_material_params(params["friction_range"], params["dyn_ratio_range"], params["restitution_range"])
        self.asset = env.scene[params["asset_cfg"].name]
        self.legs = tuple(params["foot_legs"])
        self.shape_ranges = foot_shape_ranges(self.asset, self.legs)
        self.env_seed = getattr(getattr(env, "cfg", None), "seed", None)
        self.seed = site_seed(self.env_seed, SITE_FOOT_SALT)
        self.generator = torch.Generator(device="cpu")
        self.generator.manual_seed(self.seed)
        self.realised = torch.zeros(int(env.num_envs), len(self.legs), 3, dtype=torch.float32)
        self.calls = 0

    def __call__(self, env, env_ids, asset_cfg, friction_range, dyn_ratio_range, restitution_range, foot_legs):
        n = int(self.realised.shape[0])
        if env_ids is None or (isinstance(env_ids, slice) and env_ids == slice(None)):
            ids = torch.arange(n, dtype=torch.long)
        else:
            ids = torch.as_tensor(env_ids).to(device="cpu", dtype=torch.long).reshape(-1)
        if ids.numel() == 0:
            return
        mat = draw_foot_material(int(ids.numel()), self.generator, friction_range, dyn_ratio_range,
                                 restitution_range)
        view = self.asset.root_physx_view
        materials = view.get_material_properties()
        values = mat.to(device=materials.device, dtype=materials.dtype)
        mids = ids.to(materials.device)
        for start, stop in self.shape_ranges:
            materials[mids, start:stop, :] = values[:, None, :]
        view.set_material_properties(materials, mids)
        self.realised[ids] = mat[:, None, :].expand(-1, len(self.legs), 3)
        self.calls += 1
        env._krabby_site_foot_material = self.realised
        # a cached mu_eff predates this write: drop it, so the next producer read recomputes
        if getattr(env, "_krabby_site_mu_eff", None) is not None:
            env._krabby_site_mu_eff = None


# ------------------------------------------------------------------------------ reserved-channel producers
def _unwrap(env):
    return getattr(env, "unwrapped", env)


def _ground_material(env):
    scene = getattr(getattr(env, "cfg", None), "scene", None)
    pm = getattr(getattr(scene, "terrain", None), "physics_material", None)
    if pm is None:
        raise RuntimeError("foot_mu_eff: env.cfg.scene.terrain.physics_material is missing (no ground material)")
    return pm


def foot_mu_eff(env, *, refresh: bool = False) -> torch.Tensor:
    """``(N, 6)`` float32 on ``env.device``: the effective STATIC friction of each foot against the ground.

    Foot mu: ``env._krabby_site_foot_material[..., 0]`` when the site foot event ran, else the first shape of each
    footpad from ``get_material_properties()`` (the shipped all-shape bucket; the shape map is cached on the env).
    Ground mu and mode from ``env.cfg.scene.terrain.physics_material``; the foot's mode is :data:`ROBOT_COMBINE_MODE`.

    The value is CACHED on the env (``_krabby_site_mu_eff``): a call returns the cache unless ``refresh`` is True or
    there is none yet. Startup materials never change, so the observation term refreshes once, on its first call after
    the first reset (the startup events run after the manager's dimension probe), and reads the cache afterwards.
    Under the stripped eval env (shipped DR only) the value is ``(1.0 + bucket) / 2``.
    """
    env = _unwrap(env)
    cached = getattr(env, "_krabby_site_mu_eff", None)
    if cached is not None and not refresh:
        return cached
    realised = getattr(env, "_krabby_site_foot_material", None)
    if realised is not None:
        mu_foot = realised[:, :, 0]
    else:
        asset = env.scene["robot"]
        first = getattr(env, "_krabby_site_foot_first_shapes", None)
        if first is None:
            first = [start for start, _stop in foot_shape_ranges(asset)]
            env._krabby_site_foot_first_shapes = first
        materials = asset.root_physx_view.get_material_properties()
        mu_foot = materials[:, first, 0]
    pm = _ground_material(env)
    mu = effective(mu_foot.to(torch.float32), ROBOT_COMBINE_MODE, float(pm.static_friction),
                   pm.friction_combine_mode)
    out = mu.to(device=env.device, dtype=torch.float32).contiguous()
    env._krabby_site_mu_eff = out
    return out


def action_delay_steps(env) -> torch.Tensor:
    """``(N,)`` float32 on ``env.device``: the ``joint_pos`` action term's realised delay in policy steps.

    Per env when ``KRABBY_SITE_ACTION_DELAY`` is armed, else the scalar delay (1.0 in every phase mode) -- see the
    term's ``realised_delay_steps``.
    """
    env = _unwrap(env)
    term = env.action_manager.get_term("joint_pos")
    fn = getattr(term, "realised_delay_steps", None)
    if fn is None:
        raise RuntimeError(f"action_delay_steps: the joint_pos action term ({type(term).__name__}) has no "
                           "realised_delay_steps() (it is not the crab-hex delayed action term)")
    return fn().to(device=env.device, dtype=torch.float32)


# ------------------------------------------------------------------------------ action-term draws
def draw_site_actions(n: int, generator: torch.Generator, delay_range, rod_range, cam_range):
    """``(delay (n,) long | None, rod (n,) float32 | None, cam (n,) float32 | None)`` for ``n`` resetting envs.

    One ``(n, 3)`` uniform block per call whatever is armed (fixed consumption, so arming one knob never shifts the
    others' draws): column 0 -> the delay ``U{lo..hi}`` (``lo + floor(u (hi - lo + 1))``), column 1 -> the rod-speed
    scale ``U(lo, hi)``, column 2 -> the cam-effort scale ``U(lo, hi)``. A range left None gives None.
    """
    u = torch.rand((int(n), 3), generator=generator, dtype=torch.float32)
    delay = rod = cam = None
    if delay_range is not None:
        lo, hi = int(delay_range[0]), int(delay_range[1])
        k = torch.floor(u[:, 0].double() * (hi - lo + 1)).to(torch.long).clamp(max=hi - lo)
        delay = lo + k
    if rod_range is not None:
        lo, hi = float(rod_range[0]), float(rod_range[1])
        rod = lo + (hi - lo) * u[:, 1]
    if cam_range is not None:
        lo, hi = float(cam_range[0]), float(cam_range[1])
        cam = lo + (hi - lo) * u[:, 2]
    return delay, rod, cam


# ------------------------------------------------------------------------------ proprioceptive noise
#: Per-column uniform noise half-width in OBS units at level 1.0 (legged_gym's table, DESIGN §6.5): cols 0-2 ang vel
#: 0.05 (0.2 rad/s x 0.25); 3-4 roll / pitch 0.05 rad; 5-12 0 (commands, facing, tile flags); 13-14 lin vel 0.2
#: (0.1 m/s x 2); 15-16 0 (clock); 17-40 joint pos 0.01 rad; 41-64 joint vel 0.075 (1.5 rad/s x 0.05); 65-82 0 (last
#: action); 83-88 contact / current proxy 0.05.
PROP_NOISE_SCALE: tuple[float, ...] = (
    (0.05,) * 3 + (0.05,) * 2 + (0.0,) * 8 + (0.2,) * 2 + (0.0,) * 2
    + (0.01,) * 24 + (0.075,) * 24 + (0.0,) * 18 + (0.05,) * 6
)
#: The columns that receive noise (scale > 0); the others are never written.
PROP_NOISE_COLS: tuple[int, ...] = tuple(i for i, s in enumerate(PROP_NOISE_SCALE) if s > 0.0)
assert len(PROP_NOISE_SCALE) == N_PROP


def apply_prop_noise_(obs_buf: torch.Tensor, level: float, generator: torch.Generator) -> None:
    """``obs_buf[:, c] += level * PROP_NOISE_SCALE[c] * U(-1, 1)`` in place, on the noised columns only.

    ``obs_buf`` is the (N, 89) per-step vector. ``level <= 0`` returns at once and draws nothing. The draw is one
    ``(N, len(PROP_NOISE_COLS))`` uniform block on the generator's own device (any device), cast to the buffer's;
    the zero-scale columns are not touched at all (bitwise).
    """
    level = float(level)
    if not math.isfinite(level) or level < 0.0:
        raise ValueError(f"apply_prop_noise_: level must be finite and >= 0, got {level!r}")
    if level == 0.0:
        return
    if obs_buf.dim() != 2 or int(obs_buf.shape[-1]) != N_PROP:
        raise ValueError(f"apply_prop_noise_: expected an (N, {N_PROP}) buffer, got {tuple(obs_buf.shape)}")
    n = int(obs_buf.shape[0])
    cols = PROP_NOISE_COLS
    u = torch.rand((n, len(cols)), generator=generator, device=generator.device, dtype=torch.float32)
    half = torch.tensor([PROP_NOISE_SCALE[c] for c in cols], dtype=torch.float32, device=generator.device)
    noise = (level * half) * (2.0 * u - 1.0)
    idx = torch.tensor(cols, dtype=torch.long, device=obs_buf.device)
    obs_buf.index_add_(1, idx, noise.to(device=obs_buf.device, dtype=obs_buf.dtype))
