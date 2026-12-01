# SPDX-License-Identifier: BSD-3-Clause
"""Leg slop and compliance (leg-slop campaign, PLAN step 2, 2026-11-30). DEFAULT OFF.

Armed only by ``crab_hex_omni_task/config/crab_hex/slop_knobs.py`` (the ``KRABBY_DR_SLOP_*`` knobs), which writes the
action-cfg attribute :data:`SLOP_DR_ATTR` (a plain dict, :data:`SPEC_KEYS`). The crab action term
(``parkour_actions.py``) builds one :class:`SlopDR` (``build_slop_dr``: None while unarmed -- no generator, no state, no
tensor op anywhere) and calls it from guarded hooks: ``reset`` (draws + soft gains), the rod re-sync, the hip / knee
slew (dead zone + breakaway), after the joint targets (physical targets, hidden offsets, pin-play dead band, the
encoder-frame angles), ``apply_actions`` (the yaw dead band), and the observation term (the rod-side joint obs).

FRAMES. The ENCODER frame is the action term's rod state (``_hip_rod_len`` / ``_knee_rod_len``: what the net commands
and the hall counts read). The PHYSICAL joint target adds the hidden effects (DESIGN 3.1)::

    theta_h_phys = hip_angle(hip_rod + dL_h) + dth_toe_h + dth_rest_h
    theta_k_phys = knee_angle(knee_rod + dL_k, theta_h_phys) + dth_toe_k + dth_rest_k       (left convention)

Every per-leg constant below is the hw1124 measured leg (``A15+B_hw1124``) at run 8's per-leg stand pose / the stand
net's neutral, from ``experiments/2026-11-30_leg_slop/results/slop_params_v0.json`` (step 1); the unit test re-reads
them from the json and recomputes the toe Jacobian inverse from ``sh_kin``.

DRAWS. At every reset of an env, ONE ``(k, N_DRAW_COLS)`` block of uniforms from a PRIVATE CPU ``torch.Generator``
(seeded from the env seed plus :data:`SLOP_DR_SEED_SALT`), the reset envs only, row i -> ``env_ids[i]``. The column
layout (:data:`DRAW_COLS`) is fixed and every column is drawn whether or not its knob is armed, so one knob's draws do
not depend on which other knobs a cell arms. No draw from the global CPU or CUDA streams.

Pure: torch / math / hashlib only (the linkage module is handed in by the action term).
"""

from __future__ import annotations

import hashlib
import math

import torch

#: The action-cfg attribute ``slop_knobs`` writes (absent = off).
SLOP_DR_ATTR = "slop_dr"
#: ``b"legslop"`` -- mixed into the generator seed; distinct from the rod-speed DR (``b"rodspd"``), stress push, stress
#: obs, payload and fault streams.
SLOP_DR_SEED_SALT = 0x6C6567736C6F70

#: The parsed-spec keys (``slop_knobs`` writes exactly these). Each range key is ``None`` (off) or ``[lo, hi]``.
RANGE_KEYS = ("kv", "ratio", "zeta", "play_mm", "yaw_counts", "home_hip_counts", "home_knee_counts", "toe_in",
              "deadzone_counts", "breakaway_s", "ramp_s")
SPEC_KEYS = RANGE_KEYS + ("rod_obs",)

LEGS = ("FL", "FR", "ML", "MR", "RL", "RR")
IN_TO_M = 0.0254
#: The leg geometry every constant below belongs to (``crab_hex_dimensions.LEG_GEOMETRY_HW_2026_11_24``);
#: ``build_slop_dr`` refuses any other (fix round m1).
HW_LEG_GEOMETRY = "hw_2026_11_24"

# ----------------------------------------------------------------------------- hw1124 constants (slop_params_v0.json)
#: ``stiffness.run8_jz_m_per_rad``: (dz_toe/dth_hip, dz_toe/dth_knee) at run 8's per-leg stand pose, m/rad.
RUN8_JZ = {
    "FL": (-0.3084662249414733, 0.2671224514073533),
    "FR": (-0.32835070990078585, 0.24723796644804072),
    "ML": (-0.4673218908134549, 0.07579572353181584),
    "MR": (-0.3632610950202126, 0.21274931847647977),
    "RL": (-0.44280638015346413, 0.1112569547625634),
    "RR": (-0.39397003936757224, 0.17872331072872508),
}
#: ``stiffness.run8_rod_arm_m_per_rad``: |dL_rod/dth| of the hip and knee rods at run 8's pose, m/rad.
RUN8_ROD_ARM = {
    "FL": (0.13326353935221694, 0.08102566856540648),
    "FR": (0.13326353935221694, 0.08178900502077625),
    "ML": (0.1435327056401725, 0.08198868575751879),
    "MR": (0.1330345636489803, 0.08311140779320299),
    "RL": (0.14094280228532002, 0.08231346597082362),
    "RR": (0.13469073127297365, 0.08340059462803115),
}
#: ``stiffness.neutral_pose_deg``: the stand net's neutral (sh_kin.stance_angles(0.9134)), left convention, deg.
NEUTRAL_POSE_DEG = (-1.6584589162956234, 11.273094558897986)
#: ``stiffness.neutral_jz_m_per_rad``: the toe's vertical levers at the neutral (pin-play band conversion).
NEUTRAL_JZ = (-0.4460797734793893, 0.13787550880813038)
#: J^-1 of the leg-plane toe Jacobian d(u, z)/d(th, tk) at the neutral (sh_kin ``toe_uz``), rows (th, tk), cols (u, z).
TOE_JINV = ((-0.29152071172820726, -1.7209004828139578),
            (-0.9431805124522636, 1.685151369189921))
#: ``hanging``: actuator torque holding a hanging leg at the neutral (hip, knee), N*m, left convention.
HANG_TAU_NM = (-17.009297534947038, 0.9653851095706144)
#: The stance-heave reference mass (DESIGN 2: omega_n = sqrt(kv / (159.3 / 6))).
HEAVE_MASS_KG = 159.3
HEAVE_LEGS = 6
#: Hall counts per mm of rod: hip ``HW_FIT_2026_11_24["hip_cpm"]``, knee ``HALL_COUNTS_PER_MM``.
HIP_COUNTS_PER_MM = 5.27336
KNEE_COUNTS_PER_MM = 5.33
#: The yaw cam: 3.0 deg per 26.5 counts.
YAW_DEG_PER_COUNT = 3.0 / 26.5

# ----------------------------------------------------------------------------- the fixed draw layout
#: name -> width; per leg = 6, per joint = 12 (hip x6 | knee x6). Order is the column order.
_DRAW_WIDTHS = (
    ("kv", 6), ("ratio", 6), ("zeta", 12), ("play_mm", 12), ("yaw_counts", 6),
    ("home_hip_mag", 6), ("home_hip_sign", 6), ("home_knee_mag", 6), ("home_knee_sign", 6),
    ("toe_in", 6), ("deadzone_counts", 12), ("breakaway_s", 12), ("ramp_s", 12), ("stop_frac", 12),
)
DRAW_COLS = {}
_c = 0
for _name, _w in _DRAW_WIDTHS:
    DRAW_COLS[_name] = (_c, _c + _w)
    _c += _w
N_DRAW_COLS = _c
del _c, _name, _w
#: log-uniform draws; every other range is uniform.
LOG_UNIFORM = ("kv", "ratio")

#: Domains (DESIGN 3.9) and typo-guard ceilings. ``(lo_min, lo_open, hi_max)``: lo >= lo_min (> when lo_open).
DOMAINS = {
    "kv": (0.0, True, 1.0e6),
    "ratio": (0.0, True, 100.0),
    "zeta": (0.0, True, 2.0),
    "play_mm": (0.0, False, 30.0),
    "yaw_counts": (0.0, False, 200.0),
    "home_hip_counts": (0.0, False, 200.0),
    "home_knee_counts": (0.0, False, 200.0),
    "toe_in": (0.0, False, 12.0),
    "deadzone_counts": (0.0, False, 200.0),
    "breakaway_s": (0.0, False, 5.0),
    "ramp_s": (0.0, True, 10.0),
}


def check_range(key: str, value) -> tuple[float, float] | None:
    """``None`` or a valid ``(lo, hi)`` for ``key`` (finite, lo <= hi, inside :data:`DOMAINS`); raises ValueError."""
    if value is None:
        return None
    try:
        lo, hi = (float(v) for v in value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{SLOP_DR_ATTR}.{key} must be None or [lo, hi], got {value!r}") from exc
    lo_min, lo_open, hi_max = DOMAINS[key]
    if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi):
        raise ValueError(f"{SLOP_DR_ATTR}.{key}: need finite lo <= hi, got {value!r}")
    if (lo <= lo_min if lo_open else lo < lo_min) or hi > hi_max:
        rel = ">" if lo_open else ">="
        raise ValueError(f"{SLOP_DR_ATTR}.{key}: need lo {rel} {lo_min:g} and hi <= {hi_max:g}, got {value!r}")
    return lo, hi


def check_spec(spec: dict) -> dict:
    """The spec, validated and normalized: every :data:`RANGE_KEYS` entry None or ``(lo, hi)`` floats, ``rod_obs``
    bool. Refuses unknown / missing keys, a dependent knob without its parent (ratio / zeta need kv; ramp needs
    deadzone or breakaway), a parent without its dependants (the knob parser fills the defaults) and a spec that arms
    nothing."""
    unknown = sorted(set(spec) - set(SPEC_KEYS))
    missing = [k for k in SPEC_KEYS if k not in spec]
    if unknown or missing:
        raise ValueError(f"{SLOP_DR_ATTR}: unknown keys {unknown}, missing keys {missing} (known: {list(SPEC_KEYS)})")
    out = {k: check_range(k, spec[k]) for k in RANGE_KEYS}
    rod_obs = spec["rod_obs"]
    if not isinstance(rod_obs, bool):
        raise ValueError(f"{SLOP_DR_ATTR}.rod_obs must be a bool, got {rod_obs!r}")
    out["rod_obs"] = rod_obs
    kv_on = out["kv"] is not None
    for dep in ("ratio", "zeta"):
        if (out[dep] is not None) != kv_on:
            raise ValueError(f"{SLOP_DR_ATTR}: {dep} goes with kv (both set or both None), got kv={spec['kv']!r} "
                             f"{dep}={spec[dep]!r}")
    gate_on = out["deadzone_counts"] is not None or out["breakaway_s"] is not None
    if (out["ramp_s"] is not None) != gate_on:
        raise ValueError(f"{SLOP_DR_ATTR}: ramp_s goes with deadzone_counts / breakaway_s, got "
                         f"ramp_s={spec['ramp_s']!r}")
    if not rod_obs and all(out[k] is None for k in RANGE_KEYS):
        raise ValueError(f"{SLOP_DR_ATTR}: the spec arms nothing")
    return out


def slop_dr_seed(env_seed) -> int:
    """The private generator's seed for an env seed (``None`` -> as for 0)."""
    base = 0 if env_seed is None else int(env_seed)
    return (base + SLOP_DR_SEED_SALT) % (1 << 63)


def joint_gains(kv, ratio, zeta_h, zeta_k, jz, arm):
    """DESIGN 2, per leg. ``kv`` / ``ratio`` / ``zeta_*`` broadcast against ``jz`` / ``arm`` = ``(jh, jk)`` /
    ``(rh, rk)``. Returns ``(k_hip, k_knee, d_hip, d_knee)`` (N*m/rad, N*m*s/rad)::

        k_rod_hip = kv (jh^2 / rh^2 + jk^2 / (ratio rk^2));  k_hip = k_rod_hip rh^2;  k_knee = ratio k_rod_hip rk^2
        omega_n = sqrt(kv / (159.3 / 6));  d_j = k_j 2 zeta_j / omega_n
    """
    jh, jk = jz
    rh, rk = arm
    k_rod_h = kv * (jh * jh / (rh * rh) + jk * jk / (ratio * rk * rk))
    k_h = k_rod_h * rh * rh
    k_k = ratio * k_rod_h * rk * rk
    omega_n = (kv / (HEAVE_MASS_KG / HEAVE_LEGS)) ** 0.5
    return k_h, k_k, k_h * 2.0 * zeta_h / omega_n, k_k * 2.0 * zeta_k / omega_n


def toe_drop_angles(dz_m):
    """DESIGN 3.3: ``(dth_h, dth_k) = J^-1 (0, -dz)`` (rad, left convention) for a toe drop ``dz`` (m, lower)."""
    return -dz_m * TOE_JINV[0][1], -dz_m * TOE_JINV[1][1]


def play_half_width(play_mm, arm_m):
    """DESIGN 3.4 (fix round M2, ROD-AXIAL like CHARTER S1-a): the joint half width (rad) of a rod-pin lash of
    ``play_mm`` (full width, mm of rod) through the rod arm ``arm_m`` = |dL/dtheta| (m/rad):
    b = 0.5 * lash_m / arm_j. The action term uses each leg's run-8 rod arm (:data:`RUN8_ROD_ARM`)."""
    return 0.5 * (play_mm / 1000.0) / arm_m


def yaw_half_width(counts):
    """DESIGN 3.5: b = 0.5 * YAW_counts * (3.0 / 26.5) deg, in rad."""
    return math.radians(1.0) * (0.5 * counts * YAW_DEG_PER_COUNT)


def dead_band(target, omega_target, live, omega_live, half_width):
    """The target-shifted dead band (DESIGN 3.4 / 3.5): inside ``|target - live| <= b`` the drive is re-anchored on
    the live state (position AND velocity: no spring torque); outside, the position target is pulled back by ``b``
    (continuous at ``|e| = b``) and the velocity target is kept."""
    e = target - live
    inside = e.abs() <= half_width
    pos = torch.where(inside, live, target - half_width * torch.sign(e))
    vel = torch.where(inside, omega_live, omega_target)
    return pos, vel


def hip_geo_bounds(lk) -> tuple[float, float]:
    """The hip rod lengths (m) the angle map is defined for (law of cosines about the pivot: |A| -+ a), not the
    stroke window. Inside it ``hip_angle_from_length`` inverts ``hip_actuator_length`` exactly."""
    a = lk.FEMUR_ATTACH_R_M
    mag_a = math.hypot(lk.HIP_ANCHOR_U_M, lk.HIP_ANCHOR_D_M)
    return abs(mag_a - a), mag_a + a


def knee_geo_bounds(lk, theta_h, mount):
    """The knee rod lengths (m) the angle map is defined for at hip angle ``theta_h`` (|W| -+ r): floats on the femur
    mount, tensors shaped like ``theta_h`` on the hip plate."""
    r = lk.KNEE_LEVER_M
    if mount == lk.KNEE_MOUNT_FEMUR:
        w = math.hypot(lk.FEMUR_LEN_M - lk.KNEE_FEMUR_ANCHOR_S_M, lk.KNEE_FEMUR_ANCHOR_N_M)
        return abs(w - r), w + r
    ku = lk.FEMUR_LEN_M * torch.cos(theta_h) - lk.KNEE_ANCHOR_U_M
    kd = lk.FEMUR_LEN_M * torch.sin(theta_h) - lk.KNEE_ANCHOR_D_M
    w = torch.sqrt(ku * ku + kd * kd)
    return (w - r).abs(), w + r


def _clamp(x, lo, hi):
    """``x`` clamped to float or tensor bounds."""
    if isinstance(lo, torch.Tensor):
        return torch.maximum(torch.minimum(x, hi), lo)
    return x.clamp(lo, hi)


def _sha16(values: torch.Tensor) -> str:
    raw = values.detach().to(device="cpu", dtype=torch.float32).reshape(-1).contiguous().view(torch.uint8)
    return hashlib.sha256(bytes(raw.tolist())).hexdigest()[:16]


def _nan0(x: torch.Tensor) -> torch.Tensor:
    return torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)


class SlopDR:
    """Per-env slop draws and state, plus the physics the action term's hooks call (see the module docstring).

    Args:
        spec: the parsed dict (:func:`check_spec`).
        num_envs, device, env_seed: as the rod-speed DR.
        legs: the leg name of each hip / knee column, in the action term's pitch-joint order.
        yaw_legs: the leg name of each Body_Hip column, in the term's cam order (None / empty: no yaw joints).
        linkage: the ``crab_hex_linkage`` module (rod <-> angle maps, rod windows).
    """

    def __init__(self, spec: dict, num_envs: int, device, env_seed=None, *, legs, yaw_legs=None, linkage=None):
        self.spec = check_spec(dict(spec))
        self.num_envs = int(num_envs)
        self.device = device
        self.lk = linkage
        legs = tuple(str(x) for x in legs)
        if sorted(legs) != sorted(LEGS):
            raise ValueError(f"{SLOP_DR_ATTR}: the action term's legs {legs} are not the six {LEGS}")
        self.legs = legs
        self.yaw_legs = tuple(str(x) for x in (yaw_legs or ()))
        if self.spec["yaw_counts"] is not None and sorted(self.yaw_legs) != sorted(LEGS):
            raise ValueError(f"{SLOP_DR_ATTR}: yaw_counts needs the six Body_Hip joints, the term has {self.yaw_legs}")
        self.yaw_perm = [legs.index(x) for x in self.yaw_legs]
        self.seed = slop_dr_seed(env_seed)
        self.gen = torch.Generator(device="cpu")
        self.gen.manual_seed(self.seed)
        self.resets = 0
        f64 = dict(dtype=torch.float64)
        self._jz = (torch.tensor([RUN8_JZ[x][0] for x in legs], **f64), torch.tensor([RUN8_JZ[x][1] for x in legs], **f64))
        self._arm = (torch.tensor([RUN8_ROD_ARM[x][0] for x in legs], **f64),
                     torch.tensor([RUN8_ROD_ARM[x][1] for x in legs], **f64))
        s = self.spec
        n = self.num_envs

        def zeros(on):
            return torch.zeros((n, 6), dtype=torch.float32, device=device) if on else None

        # the realized per-env values (left convention for the knee); None = that effect off
        self.kv = zeros(s["kv"] is not None)
        self.ratio = zeros(s["kv"] is not None)
        self.zeta = [zeros(s["kv"] is not None), zeros(s["kv"] is not None)]
        self.k = [zeros(s["kv"] is not None), zeros(s["kv"] is not None)]          # joint stiffness, N*m/rad
        self.d = [zeros(s["kv"] is not None), zeros(s["kv"] is not None)]          # joint damping, N*m*s/rad
        self.home_counts = [zeros(s["home_hip_counts"] is not None), zeros(s["home_knee_counts"] is not None)]
        self.dL = [zeros(s["home_hip_counts"] is not None), zeros(s["home_knee_counts"] is not None)]   # m
        self.toe_in = zeros(s["toe_in"] is not None)
        offs_on = s["toe_in"] is not None or s["kv"] is not None
        self.off = [zeros(offs_on), zeros(offs_on)]           # dth_toe + dth_rest, rad
        self.play_mm = [zeros(s["play_mm"] is not None), zeros(s["play_mm"] is not None)]
        self.band = [zeros(s["play_mm"] is not None), zeros(s["play_mm"] is not None)]   # rad, half width
        self.yaw_counts = zeros(s["yaw_counts"] is not None)
        self.band_yaw = zeros(s["yaw_counts"] is not None)    # rad, half width, pitch-leg order
        self.gate_on = s["deadzone_counts"] is not None or s["breakaway_s"] is not None
        g = self.gate_on
        self.dz_counts = [zeros(g), zeros(g)]
        self.dz = [zeros(g), zeros(g)]                        # dead-zone half width, m of rod
        self.delay = [zeros(g), zeros(g)]
        self.ramp = [zeros(g), zeros(g)]
        self.stop_frac = [zeros(g), zeros(g)]
        self.moving = [torch.zeros((n, 6), dtype=torch.bool, device=device) if g else None for _ in range(2)]
        self.t_wait = [zeros(g), zeros(g)]
        self.v_frac = [zeros(g), zeros(g)]
        self.move_dir = [zeros(g), zeros(g)]
        self.rod_obs = s["rod_obs"]
        #: Joint rods (env x leg x {hip, knee}) whose re-synced ENCODER rod fell outside the linkage's geometric domain
        #: and were clamped to the stroke window instead (fix round M1); cumulative, logged as SLOP/resync_out_of_domain.
        self.resync_out_of_domain = torch.zeros((), dtype=torch.long, device=device)
        # Flat per-joint ALIASES of the realized draws (``k_hip`` is ``k[0]``, ...): the same tensors, only ever written
        # in place, so ``vars(slop)`` lists every draw as an ``(N, 6)`` tensor (the Kit checks read it that way). The
        # gate's running state (moving / t_wait / v_frac / move_dir) is rebound every substep and is not aliased.
        for name in ("zeta", "k", "d", "home_counts", "dL", "off", "play_mm", "band", "dz_counts", "dz", "delay",
                     "ramp", "stop_frac"):
            pair = getattr(self, name)
            setattr(self, f"{name}_hip", pair[0])
            setattr(self, f"{name}_knee", pair[1])

    # ------------------------------------------------------------------ draws
    def _range(self, key, u):
        lo, hi = self.spec[key]
        if lo == hi:
            return torch.full_like(u, lo)
        if key in LOG_UNIFORM:
            a, b = math.log(lo), math.log(hi)
            return torch.exp(a + (b - a) * u)
        return lo + (hi - lo) * u

    def draw(self, k: int) -> dict:
        """One reset's draws for ``k`` envs (float64 CPU, ``(k, 6)`` per leg / ``(k, 12)`` per joint), as values in
        the spec's units; keys absent for off knobs. Consumes exactly ``k * N_DRAW_COLS`` uniforms."""
        u = torch.rand((k, N_DRAW_COLS), generator=self.gen, dtype=torch.float64)

        def col(name):
            a, b = DRAW_COLS[name]
            return u[:, a:b]

        s, out = self.spec, {}
        for key in ("kv", "ratio", "zeta", "play_mm", "yaw_counts", "toe_in", "deadzone_counts", "breakaway_s",
                    "ramp_s"):
            if s[key] is not None:
                out[key] = self._range(key, col(key))
        for key, mag, sign in (("home_hip_counts", "home_hip_mag", "home_hip_sign"),
                               ("home_knee_counts", "home_knee_mag", "home_knee_sign")):
            if s[key] is not None:
                sgn = torch.where(col(sign) < 0.5, 1.0, -1.0).to(torch.float64)
                out[key] = sgn * self._range(key, col(mag))
        if self.gate_on:
            out["stop_frac"] = col("stop_frac").clone()
            if "deadzone_counts" not in out:
                out["deadzone_counts"] = torch.zeros((k, 12), dtype=torch.float64)
            if "breakaway_s" not in out:
                out["breakaway_s"] = torch.zeros((k, 12), dtype=torch.float64)
        return out

    def reset(self, term, env_ids=None) -> dict:
        """Redraw the reset envs (env-id order), clear their slew state, write their joint gains (KV armed), log.

        Returns the ``SLOP/...`` log dict (also merged into ``term._env.extras["log"]`` when the env has one)."""
        if env_ids is None:
            ids = torch.arange(self.num_envs, dtype=torch.long)
        else:
            ids = torch.as_tensor(env_ids, dtype=torch.long).reshape(-1).cpu()
        k = int(ids.numel())
        dr = self.draw(k)
        dev_ids = ids.to(self.device)

        def put(dst, src):
            if dst is not None:
                dst[dev_ids] = src.to(device=self.device, dtype=dst.dtype)

        hip, knee = slice(0, 6), slice(6, 12)
        offs = [torch.zeros((k, 6), dtype=torch.float64), torch.zeros((k, 6), dtype=torch.float64)]
        if "kv" in dr:
            kv, ratio, zeta = dr["kv"], dr["ratio"], dr["zeta"]
            k_h, k_k, d_h, d_k = joint_gains(kv, ratio, zeta[:, hip], zeta[:, knee], self._jz, self._arm)
            for dst, src in ((self.kv, kv), (self.ratio, ratio), (self.zeta[0], zeta[:, hip]),
                             (self.zeta[1], zeta[:, knee]), (self.k[0], k_h), (self.k[1], k_k), (self.d[0], d_h),
                             (self.d[1], d_k)):
                put(dst, src)
            # DESIGN 3.2: the rest angle, so a hanging leg settles at the map angle
            offs[0] = offs[0] + HANG_TAU_NM[0] / k_h
            offs[1] = offs[1] + HANG_TAU_NM[1] / k_k
        if "toe_in" in dr:
            put(self.toe_in, dr["toe_in"])
            th, tk = toe_drop_angles(dr["toe_in"] * IN_TO_M)
            offs[0] = offs[0] + th
            offs[1] = offs[1] + tk
        if self.off[0] is not None:
            put(self.off[0], offs[0])
            put(self.off[1], offs[1])
        for j, (key, cpm) in enumerate((("home_hip_counts", HIP_COUNTS_PER_MM), ("home_knee_counts", KNEE_COUNTS_PER_MM))):
            if key in dr:
                put(self.home_counts[j], dr[key])
                put(self.dL[j], dr[key] / cpm / 1000.0)
        if "play_mm" in dr:
            for j, sl in enumerate((hip, knee)):
                put(self.play_mm[j], dr["play_mm"][:, sl])
                put(self.band[j], play_half_width(dr["play_mm"][:, sl], self._arm[j]))
        if "yaw_counts" in dr:
            put(self.yaw_counts, dr["yaw_counts"])
            put(self.band_yaw, yaw_half_width(dr["yaw_counts"]))
        if self.gate_on:
            for j, (sl, cpm) in enumerate(((hip, HIP_COUNTS_PER_MM), (knee, KNEE_COUNTS_PER_MM))):
                put(self.dz_counts[j], dr["deadzone_counts"][:, sl])
                put(self.dz[j], dr["deadzone_counts"][:, sl] / cpm / 1000.0)
                put(self.delay[j], dr["breakaway_s"][:, sl])
                put(self.ramp[j], dr["ramp_s"][:, sl])
                put(self.stop_frac[j], dr["stop_frac"][:, sl])
                self.moving[j][dev_ids] = False
                self.t_wait[j][dev_ids] = 0.0
                self.v_frac[j][dev_ids] = 0.0
                self.move_dir[j][dev_ids] = 0.0
        if self.kv is not None and k and term is not None:
            self.write_gains(term, dev_ids)
        if self.resets == 0:
            self._print_first(k, dr)
        self.resets += 1
        log = self.log()
        env = getattr(term, "_env", None)
        extras = getattr(env, "extras", None)
        extras_log = extras.get("log") if isinstance(extras, dict) else None
        if isinstance(extras_log, dict):
            extras_log.update(log)
        return log

    def _print_first(self, k, dr):
        flat = torch.cat([dr[key].reshape(k, -1) for key in sorted(dr)], dim=1) if dr else torch.zeros(0)
        armed = {key: list(v) for key, v in self.spec.items() if key in RANGE_KEYS and v is not None}
        print(f"[SLOP] n={k} seed={self.seed} armed={armed} rod_obs={self.rod_obs} sha16={_sha16(flat)} "
              f"module={__file__}", flush=True)

    # ------------------------------------------------------------------ gains
    @staticmethod
    def _actuator_slots(asset, joint_ids):
        """``[(actuator, [local index per joint])]`` for the actuators that own ``joint_ids`` (the implicit hip /
        knee drives); every joint must be owned by exactly one actuator."""
        out = []
        found = set()
        for act in getattr(asset, "actuators", {}).values():
            ji = act.joint_indices
            if isinstance(ji, slice):
                ji = list(range(asset.num_joints))[ji]
            lst = ji.tolist() if isinstance(ji, torch.Tensor) else list(ji)
            cols, locs = [], []
            for c, jid in enumerate(joint_ids):
                if jid in lst:
                    cols.append(c)
                    locs.append(lst.index(jid))
                    found.add(c)
            if cols:
                out.append((act, cols, locs))
        if found != set(range(len(joint_ids))):
            raise RuntimeError(f"{SLOP_DR_ATTR}: no actuator owns joints {sorted(set(range(len(joint_ids))) - found)}")
        return out

    def write_gains(self, term, dev_ids) -> None:
        """Write the reset envs' drawn hip / knee stiffness and damping into PhysX (the implicit drives) and into the
        owning actuators' gain tensors (their torque estimate, ``applied_torque``, reads those)."""
        asset = term._asset
        for j, joint_ids in enumerate((term._pitch_joint_ids, term._knee_joint_ids)):
            jids = list(joint_ids)
            kk = self.k[j][dev_ids]
            dd = self.d[j][dev_ids]
            asset.write_joint_stiffness_to_sim(kk, joint_ids=jids, env_ids=dev_ids)
            asset.write_joint_damping_to_sim(dd, joint_ids=jids, env_ids=dev_ids)
            for act, cols, locs in self._actuator_slots(asset, jids):
                rows = dev_ids[:, None]
                act.stiffness[rows, torch.as_tensor(locs, device=dev_ids.device)] = kk[:, cols].to(act.stiffness.dtype)
                act.damping[rows, torch.as_tensor(locs, device=dev_ids.device)] = dd[:, cols].to(act.damping.dtype)

    # ------------------------------------------------------------------ the rod side
    def hidden(self) -> bool:
        """True when a hidden offset (toe drop, rest angle or home offset) separates the encoder from the joint."""
        return self.off[0] is not None or self.dL[0] is not None or self.dL[1] is not None

    def encoder_rods(self, theta_h, theta_k, knee_mount, rows=None):
        """DESIGN 3.7: the ENCODER rods that read a PHYSICAL pose ``(theta_h, theta_k)`` (left convention), inverting
        3.1 (``rows`` selects the envs the offsets come from; None = all)::

            hip_rod  = hip_len(th - off_h) - dL_h
            knee_rod = knee_len(th, tk - off_k) - dL_k        (th = the physical hip: what 3.1 hands the knee)

        NOT clamped to the stroke window (fix round M1: a start just inside a window end must round-trip exactly; the
        normal slew brings an out-of-window rod back at rod speed, as today's unclamped rigid sync does). Only a rod
        outside the linkage's GEOMETRIC domain (where the angle map is undefined) falls back to the window clamp.
        Returns ``(hip_rod, knee_rod, out_hip, out_knee)``, the last two the fallback masks."""
        lk = self.lk

        def pick(t):
            return t if rows is None else t[rows]

        th_in, tk_in = theta_h, theta_k
        if self.off[0] is not None:
            th_in = theta_h - pick(self.off[0])
            tk_in = theta_k - pick(self.off[1])
        hip_rod = lk.hip_actuator_length(th_in)
        knee_rod = lk.knee_actuator_length(theta_h, tk_in, mount=knee_mount)
        if self.dL[0] is not None:
            hip_rod = hip_rod - pick(self.dL[0])
        if self.dL[1] is not None:
            knee_rod = knee_rod - pick(self.dL[1])
        h_lo, h_hi = hip_geo_bounds(lk)
        out_h = (hip_rod < h_lo) | (hip_rod > h_hi)
        hip_rod = torch.where(out_h, hip_rod.clamp(lk.HIP_LEN_MIN_M, lk.HIP_LEN_MAX_M), hip_rod)
        k_lo, k_hi = knee_geo_bounds(lk, lk.hip_angle_from_length(hip_rod), knee_mount)
        out_k = (knee_rod < k_lo) | (knee_rod > k_hi)
        knee_rod = torch.where(out_k, knee_rod.clamp(lk.KNEE_LEN_MIN_M, lk.KNEE_LEN_MAX_M), knee_rod)
        return hip_rod, knee_rod, out_h, out_k

    def resync(self, term, sync, theta_h_live, theta_k_live, knee_mount) -> None:
        """DESIGN 3.7: the encoder rods of the envs in ``sync`` from the live (PHYSICAL) joint (:meth:`encoder_rods`).
        Nothing to do when no hidden offset is armed (today's unclamped sync stands)."""
        if not self.hidden():
            return
        hip_rod, knee_rod, out_h, out_k = self.encoder_rods(theta_h_live[sync], theta_k_live[sync], knee_mount,
                                                            rows=sync)
        term._hip_rod_len[sync] = hip_rod.to(term._hip_rod_len.dtype)
        term._knee_rod_len[sync] = knee_rod.to(term._knee_rod_len.dtype)
        self.resync_out_of_domain += out_h.sum() + out_k.sum()

    def rod_gate(self, joint: str, lam_cmd, rod, dlam, max_step, dt):
        """DESIGN 3.6: dead zone + breakaway on one rod (``joint`` "hip" / "knee"); returns the rod step. Off (no
        DEADZONE, no BREAKAWAY): ``dlam`` itself, untouched.

        Per env x joint, with ``err = lam_cmd - rod`` (encoder frame, after the LPF)::

            moving and err reversed       -> stop first (moving = False, v_frac = 0, t_wait = 0)
            idle:   |err| > dz            -> t_wait += dt; t_wait >= delay -> moving, v_frac = 0
                    |err| <= dz           -> t_wait = 0                    (no motion inside the dead zone)
            moving: v_frac = min(1, v_frac + dt / ramp); step = clamp(err, +-max_step * v_frac)
                    stop when |err - step| <= stop_frac * dz
        """
        if not self.gate_on:
            return dlam
        j = 0 if joint == "hip" else 1
        dz, delay, ramp, stop_frac = self.dz[j], self.delay[j], self.ramp[j], self.stop_frac[j]
        moving, t_wait, v_frac, mdir = self.moving[j], self.t_wait[j], self.v_frac[j], self.move_dir[j]
        err = lam_cmd - rod
        sgn = torch.sign(err)
        reversed_ = moving & (sgn != mdir)
        moving = moving & ~reversed_
        v_frac = torch.where(reversed_, torch.zeros_like(v_frac), v_frac)
        t_wait = torch.where(reversed_, torch.zeros_like(t_wait), t_wait)
        idle = ~moving
        outside = err.abs() > dz
        t_wait = torch.where(idle & outside, t_wait + dt, torch.where(idle, torch.zeros_like(t_wait), t_wait))
        start = idle & outside & (t_wait >= delay)
        moving = moving | start
        v_frac = torch.where(start, torch.zeros_like(v_frac), v_frac)
        mdir = torch.where(start, sgn, mdir)
        v_frac = torch.where(moving, (v_frac + dt / ramp).clamp(max=1.0), v_frac)
        lim = max_step * v_frac
        step = torch.where(moving, torch.maximum(torch.minimum(err, lim), -lim), torch.zeros_like(err))
        stop = moving & ((err - step).abs() <= stop_frac * dz)
        moving = moving & ~stop
        v_frac = torch.where(stop, torch.zeros_like(v_frac), v_frac)
        t_wait = torch.where(stop, torch.zeros_like(t_wait), t_wait)
        self.moving[j], self.t_wait[j], self.v_frac[j], self.move_dir[j] = moving, t_wait, v_frac, mdir
        return step.to(dlam.dtype) if isinstance(dlam, torch.Tensor) else step

    def physical_targets(self, term, theta_h_enc, theta_k_enc, knee_mount):
        """DESIGN 3.1: ``(theta_h_phys, theta_k_phys)`` (left convention) from the encoder rods and the hidden
        offsets; the encoder angles themselves when none is armed. The physical rod ``rod + dL`` is clamped only to the
        linkage's geometric domain (fix round M1), never to the stroke window, so a re-synced start round-trips."""
        lk = self.lk
        th, tk = theta_h_enc, theta_k_enc
        home = self.dL[0] is not None or self.dL[1] is not None
        if self.dL[0] is not None:
            th = lk.hip_angle_from_length((term._hip_rod_len + self.dL[0]).clamp(*hip_geo_bounds(lk)))
        if self.off[0] is not None:
            th = th + self.off[0]
        if home or self.off[0] is not None:
            knee_rod = term._knee_rod_len
            if self.dL[1] is not None:
                knee_rod = _clamp(knee_rod + self.dL[1], *knee_geo_bounds(lk, th, knee_mount))
            tk = lk.knee_angle_from_length(knee_rod, th, mount=knee_mount)
        if self.off[1] is not None:
            tk = tk + self.off[1]
        return th, tk

    def after_linkage(self, term, theta_h_enc, theta_k_enc, omega_h, omega_k, theta_h_live, theta_k_live,
                      knee_mount) -> None:
        """The joint targets with slop (after ``_apply_pitch_linkage`` set today's): the physical targets (3.1), the
        pin-play dead band (3.4) on the implicit drives, written over today's targets; the velocity feed-forward stays
        the encoder rod's. Exposes ``term.hip_rod_angle`` / ``term.knee_rod_angle`` (encoder frame, joint sign
        applied, ``(N, 6)``)."""
        pos_h, pos_k = self.physical_targets(term, theta_h_enc, theta_k_enc, knee_mount)
        vel_h, vel_k = omega_h, omega_k
        if self.band[0] is not None:
            jv = term._asset.data.joint_vel
            w_h = _nan0(jv[:, term._pitch_joint_ids])
            w_k = _nan0(jv[:, term._knee_joint_ids]) * term._knee_sign
            pos_h, vel_h = dead_band(pos_h, vel_h, theta_h_live, w_h, self.band[0])
            pos_k, vel_k = dead_band(pos_k, vel_k, theta_k_live, w_k, self.band[1])
        term._asset.set_joint_position_target(pos_h, joint_ids=term._pitch_joint_ids)
        term._asset.set_joint_velocity_target(vel_h, joint_ids=term._pitch_joint_ids)
        term._asset.set_joint_position_target(pos_k * term._knee_sign, joint_ids=term._knee_joint_ids)
        term._asset.set_joint_velocity_target(vel_k * term._knee_sign, joint_ids=term._knee_joint_ids)
        term.hip_rod_angle = theta_h_enc
        term.knee_rod_angle = theta_k_enc * term._knee_sign

    def yaw_targets(self, term, theta_hip, omega_hip):
        """DESIGN 3.5: the yaw backlash, a dead band on the Body_Hip follower's targets (cam order); unchanged when
        YAW is off."""
        if self.band_yaw is None:
            return theta_hip, omega_hip
        ids = term._cam_hip_joint_ids
        live = _nan0(term._asset.data.joint_pos[:, ids])
        w_live = _nan0(term._asset.data.joint_vel[:, ids])
        return dead_band(theta_hip, omega_hip, live, w_live, self.band_yaw[:, self.yaw_perm])

    def encoder_angles_of(self, term, theta_h, theta_k):
        """The encoder-frame angles (left convention) the re-sync WILL give a live pose: the angle maps of
        :meth:`encoder_rods` (the same arithmetic as :meth:`resync`)."""
        lk = self.lk
        mount = getattr(term, "knee_mount", lk.DEFAULT_KNEE_MOUNT)
        hip_rod, knee_rod, _, _ = self.encoder_rods(theta_h, theta_k, mount)
        enc_h = lk.hip_angle_from_length(hip_rod)
        return enc_h, lk.knee_angle_from_length(knee_rod, enc_h, mount=mount)

    def rod_obs_delta(self, term, asset, joint_pos_delta):
        """DESIGN 3.8 (``rod_obs``): the hip-pitch / knee columns of ``joint_pos_delta`` = the encoder-frame angles
        minus the default joint position. While a rod re-sync is pending (or before the first substep) the
        encoder-frame angles the re-sync WILL produce from the live pose (fix round m2), so the first observation
        after a reset already reads the encoder frame. Other columns untouched. Off: ``joint_pos_delta`` itself."""
        if not self.rod_obs:
            return joint_pos_delta
        pids, kids = term._pitch_joint_ids, term._knee_joint_ids
        sign = term._knee_sign
        jp = asset.data.joint_pos
        live_h = _nan0(jp[:, pids])
        live_k = _nan0(jp[:, kids]) * sign
        pend_h, pend_k = self.encoder_angles_of(term, live_h, live_k)
        pend_k = pend_k * sign
        hip_a = getattr(term, "hip_rod_angle", None)
        knee_a = getattr(term, "knee_rod_angle", None)
        if hip_a is None or knee_a is None:
            hip_a, knee_a = pend_h, pend_k
        default = asset.data.default_joint_pos
        pending = term._rod_sync_needed.reshape(-1, 1)
        joint_pos_delta[:, pids] = torch.where(pending, pend_h, hip_a) - default[:, pids]
        joint_pos_delta[:, kids] = torch.where(pending, pend_k, knee_a) - default[:, kids]
        return joint_pos_delta

    # ------------------------------------------------------------------ provenance
    def log(self) -> dict:
        """``SLOP/...`` 0-dim tensors: each armed knob's parsed range (``_lo`` / ``_hi``) and the realized values in
        force over all N envs (``_mean`` / ``_min`` / ``_max``), plus the derived joint gains / offsets / bands."""
        out = {}

        def rng(key):
            lo, hi = self.spec[key]
            out[f"SLOP/{key}_lo"] = torch.tensor(lo, dtype=torch.float32)
            out[f"SLOP/{key}_hi"] = torch.tensor(hi, dtype=torch.float32)

        def stats(name, *tensors):
            x = torch.cat([t.reshape(-1) for t in tensors])
            out[f"SLOP/{name}_mean"] = x.mean()
            out[f"SLOP/{name}_min"] = x.min()
            out[f"SLOP/{name}_max"] = x.max()

        if self.kv is not None:
            for key in ("kv", "ratio", "zeta"):
                rng(key)
            stats("kv", self.kv)
            stats("ratio", self.ratio)
            stats("zeta", *self.zeta)
            stats("k_hip", self.k[0])
            stats("k_knee", self.k[1])
            stats("d_hip", self.d[0])
            stats("d_knee", self.d[1])
        if self.play_mm[0] is not None:
            rng("play_mm")
            stats("play_mm", *self.play_mm)
            stats("band_hip_rad", self.band[0])
            stats("band_knee_rad", self.band[1])
        if self.yaw_counts is not None:
            rng("yaw_counts")
            stats("yaw_counts", self.yaw_counts)
        for j, key in enumerate(("home_hip_counts", "home_knee_counts")):
            if self.home_counts[j] is not None:
                rng(key)
                stats(key, self.home_counts[j])
                stats(key.replace("counts", "abs_counts"), self.home_counts[j].abs())
        if self.toe_in is not None:
            rng("toe_in")
            stats("toe_in", self.toe_in)
        if self.off[0] is not None:
            stats("off_hip_rad", self.off[0])
            stats("off_knee_rad", self.off[1])
        if self.gate_on:
            for key in ("deadzone_counts", "breakaway_s", "ramp_s"):
                if self.spec[key] is not None:
                    rng(key)
            stats("deadzone_counts", *self.dz_counts)
            stats("breakaway_s", *self.delay)
            stats("ramp_s", *self.ramp)
        if self.hidden():
            out["SLOP/resync_out_of_domain"] = self.resync_out_of_domain.clone()
        out["SLOP/rod_obs"] = torch.tensor(1.0 if self.rod_obs else 0.0)
        return out


def build_slop_dr(action_cfg, term, env, linkage) -> SlopDR | None:
    """``SlopDR`` for an action cfg carrying :data:`SLOP_DR_ATTR`, else None (the unarmed path: nothing is built).

    ``term`` is the crab action term (its pitch / knee / Body_Hip joint ids and asset name the legs), ``env`` gives the
    seed (``env.cfg.seed``). Sets ``term.hip_rod_angle`` / ``term.knee_rod_angle`` to None until the first substep."""
    spec = getattr(action_cfg, SLOP_DR_ATTR, None)
    if not spec:
        return None
    geometry = getattr(linkage, "LEG_GEOMETRY", None)
    if geometry != HW_LEG_GEOMETRY:
        raise ValueError(f"{SLOP_DR_ATTR}: the slop constants (run-8 Jacobians, rod arms, toe J^-1, hanging torques) are "
                         f"the {HW_LEG_GEOMETRY!r} leg's, but this process runs leg geometry {geometry!r}: set "
                         "KRABBY_PLANT=A15+B_hw1124 or drop the KRABBY_DR_SLOP_* knobs")
    names = list(term._asset.joint_names)
    legs = [names[j].split("_")[0] for j in term._pitch_joint_ids]
    yaw_legs = [names[j].split("_")[0] for j in getattr(term, "_cam_hip_joint_ids", [])]
    slop = SlopDR(dict(spec), term.num_envs, term.device, getattr(getattr(env, "cfg", None), "seed", None),
                  legs=legs, yaw_legs=yaw_legs, linkage=linkage)
    term.hip_rod_angle = None
    term.knee_rod_angle = None
    return slop
