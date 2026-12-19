# SPDX-License-Identifier: BSD-3-Clause
"""Per-robot SLA08 hip pin draws (P6a2 PR A, 2026-12-18; P6 DESIGN decision 6, "randomized widely"). DEFAULT OFF.

Armed only by ``crab_hex_omni_task/config/crab_hex/pin_knobs.py`` (``KRABBY_DR_HIP_PINS``), which writes the action-cfg
attribute :data:`HIP_PIN_DR_ATTR` (a plain dict of half-widths, :data:`SPEC_KEYS`). The crab action term
(``parkour_actions.py``) builds one :class:`HipPinDR` (``build_hip_pin_dr``: None while unarmed -- no generator, no
state, no tensor op anywhere) and hands its :attr:`HipPinDR.pins` to the hip's PHYSICAL rod <-> angle maps.

WHAT IS DRAWN. Per env and per leg, at every reset of the env: offsets of the hip rod's body (plate) pin ``(du, dd)``
(in; femur-pivot frame, +u outboard, +d down) and of its femur pin's radius ``dr`` (in) and phase off the femur axis
``dphase`` (deg), each uniform in ``[-half, +half]`` of its knob width, added to the plant's nominal pins
(``crab_hex_linkage.nominal_hip_pins``: on ``A15+B_hw1124_sla08`` the legacy SLA08 pins, 0 / -21 in, 4.74 in, 0 deg).
One ``(k, 24)`` block of uniforms (:data:`DRAW_COLS`) from a PRIVATE CPU ``torch.Generator`` (env seed plus
:data:`HIP_PIN_DR_SEED_SALT`), row i -> ``env_ids[i]``; no draw from the global CPU or CUDA streams.

WHICH MAPS USE THE DRAW (the robot's physics, not its controller's belief):
* the rod re-sync from the live pose after a reset (``hip_actuator_length``), the joint target from the rod
  (``hip_angle_from_length``) and the velocity feedforward's lever (``hip_moment_arm``) take :attr:`pins`;
* the rod window is the actuator's 450-650 mm intersected with the rod lengths at the USD hip stops under the drawn pins
  (:attr:`window`, per env and leg), so a draw that cannot reach a window end parks at the stop the plant has;
* the POLICY's hip command (an angle) is turned into a rod-length target with the NOMINAL map, as the Orin's runtime does
  with its calibration file: a drawn robot then misses the commanded angle the way the real one would. (With the drawn map
  there too, the draw would cancel out of every commanded pose.)

The draw is refused on any leg geometry but ``hw_2026_11_24_sla08`` (the pins are the SLA08 mount's; the measured
YH8-hip leg's linkage is a fitted equivalent, not pins) and, at build, any width whose corner robots leave the hip map's
monotone branch inside the USD stops or shrink the rod window below :data:`MIN_WINDOW_M`.

Pure: torch / math / hashlib only (the linkage module is handed in by the action term).
"""

from __future__ import annotations

import hashlib
import itertools
import math

import torch

#: The action-cfg attribute ``pin_knobs`` writes (absent = off).
HIP_PIN_DR_ATTR = "hip_pin_dr"
#: ``b"hippins"`` -- mixed into the generator seed; distinct from the rod-speed (``b"rodspd"``) and slop (``b"legslop"``)
#: streams.
HIP_PIN_DR_SEED_SALT = 0x68697070696E73
#: The spec keys (half-widths): body pin u and d (in), femur pin radius (in), femur pin phase (deg).
SPEC_KEYS = ("u_in", "d_in", "r_in", "phase_deg")
#: The one leg geometry the draw applies to (``crab_hex_dimensions.LEG_GEOMETRY_HW_2026_11_24_SLA08``).
SLA08_LEG_GEOMETRY = "hw_2026_11_24_sla08"
LEGS = ("FL", "FR", "ML", "MR", "RL", "RR")
IN_TO_M = 0.0254
#: column layout of one draw block: name -> (start, stop); 6 legs each.
DRAW_COLS = {"du": (0, 6), "dd": (6, 12), "dr": (12, 18), "dphase": (18, 24)}
N_DRAW_COLS = 24
#: The shortest per-robot rod window a width may leave (m) and the smallest margin (rad) the drawn pin angle keeps
#: from the hip map's dead centres (pin angle - anchor direction in (0, pi)) at the USD stops, checked at the corners.
MIN_WINDOW_M = 0.120
MIN_BRANCH_MARGIN_RAD = math.radians(3.0)
#: The SLA08 hip mount measured on the robot (P6a2 step 5a, Nick 12-18, front-right leg, unpowered;
#: ``plans/orin-stand-net/P6-duty-retrain/mount-check/READINGS.md``), as offsets from the nominal pins in this module's
#: frame (in, deg; +u outboard, +d down): the body pin 1.06 in inboard and 0.38 in lower (20 5/8 in above the femur
#: pivot against the map's 21.0); the femur pin's radius and phase were not measured (nominal). For
#: :meth:`HipPinDR.set_offsets` (the pilot's and the check's measured-mount draw: all six legs at this leg's mount).
MEASURED_MOUNT_2026_12_18 = {"du": -1.06, "dd": 0.38, "dr": 0.0, "dphase": 0.0}


def hip_pin_dr_seed(env_seed) -> int:
    """The private generator's seed for an env seed (``None`` -> as for 0)."""
    base = 0 if env_seed is None else int(env_seed)
    return (base + HIP_PIN_DR_SEED_SALT) % (1 << 63)


def check_spec(spec: dict) -> dict:
    """``{u_in, d_in, r_in, phase_deg}`` as finite non-negative floats; refuses unknown / missing keys."""
    unknown = sorted(set(spec) - set(SPEC_KEYS))
    missing = [k for k in SPEC_KEYS if k not in spec]
    if unknown or missing:
        raise ValueError(f"{HIP_PIN_DR_ATTR}: unknown keys {unknown}, missing keys {missing} (known: {list(SPEC_KEYS)})")
    out = {}
    for k in SPEC_KEYS:
        v = spec[k]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or float(v) < 0.0:
            raise ValueError(f"{HIP_PIN_DR_ATTR}: {k} must be a finite half-width >= 0, got {v!r}")
        out[k] = float(v)
    return out


def _sha16(values: torch.Tensor) -> str:
    raw = values.detach().to(device="cpu", dtype=torch.float32).contiguous().reshape(-1).view(torch.uint8)
    return hashlib.sha256(bytes(raw.tolist())).hexdigest()[:16]


class HipPinDR:
    """The per-env, per-leg hip pins and their redraws.

    :attr:`pins` (``crab_hex_linkage.HipPins`` of ``(N, 6)`` tensors) and :attr:`window` (``(lo, hi)``, ``(N, 6)``) start
    at the nominal plant and are written in place at each :meth:`reset`; :attr:`offsets` ``(N, 24)`` holds the last draw
    in :data:`DRAW_COLS` order (in / deg), for the record and for readers that need the true robot.
    """

    def __init__(self, spec: dict, num_envs: int, device, env_seed=None, *, linkage):
        geometry = getattr(linkage, "LEG_GEOMETRY", None)
        if geometry != SLA08_LEG_GEOMETRY:
            raise ValueError(f"{HIP_PIN_DR_ATTR}: the hip pin draws are the SLA08 mount's ({SLA08_LEG_GEOMETRY!r}, plant "
                             f"A15+B_hw1124_sla08), but this process runs leg geometry {geometry!r}")
        self.spec = check_spec(spec)
        self.lk = linkage
        self.num_envs = int(num_envs)
        self.device = device
        self.seed = hip_pin_dr_seed(env_seed)
        self.gen = torch.Generator(device="cpu")
        self.gen.manual_seed(self.seed)
        self.nominal = tuple(float(x) for x in linkage.nominal_hip_pins())     # (u, d, r, phase) m / rad
        lo_deg, hi_deg = linkage.dims.HIP_SIM_LIMITS_DEG
        self.stops = (math.radians(lo_deg), math.radians(hi_deg))
        self.half = torch.tensor([self.spec["u_in"] * IN_TO_M, self.spec["d_in"] * IN_TO_M, self.spec["r_in"] * IN_TO_M,
                                  math.radians(self.spec["phase_deg"])], dtype=torch.float64)
        self._check_corners()
        shape = (self.num_envs, len(LEGS))
        u, d, r, ph = self.nominal
        f = dict(dtype=torch.float32, device=device)
        self.pins = linkage.HipPins(torch.full(shape, u, **f), torch.full(shape, d, **f), torch.full(shape, r, **f),
                                    torch.full(shape, ph, **f))
        self.window = (torch.full(shape, linkage.HIP_LEN_MIN_M, **f), torch.full(shape, linkage.HIP_LEN_MAX_M, **f))
        self._fill_window(slice(None))
        self.offsets = torch.zeros((self.num_envs, N_DRAW_COLS), **f)
        self.resets = 0

    # ------------------------------------------------------------------ geometry checks
    def _check_corners(self) -> None:
        """Refuse a width whose corner robots leave the monotone branch at a USD stop or shrink the window."""
        lk = self.lk
        u0, d0, r0, p0 = self.nominal
        worst_margin, worst_window = math.inf, math.inf
        for su, sd, sr, sp in itertools.product((-1.0, 1.0), repeat=4):
            u = u0 + su * float(self.half[0])
            d = d0 + sd * float(self.half[1])
            r = r0 + sr * float(self.half[2])
            ph = p0 + sp * float(self.half[3])
            if r <= 0.0:
                raise ValueError(f"{HIP_PIN_DR_ATTR}: r_in={self.spec['r_in']:g} drives the femur pin radius to {r:.4f} m")
            beta = math.atan2(d, u)
            for th in self.stops:
                rel = th + ph - beta
                worst_margin = min(worst_margin, rel, math.pi - rel)
            pins = lk.HipPins(*(torch.tensor(x, dtype=torch.float64) for x in (u, d, r, ph)))
            lo = max(lk.HIP_LEN_MIN_M, float(lk.hip_actuator_length(torch.tensor(self.stops[0], dtype=torch.float64), pins)))
            hi = min(lk.HIP_LEN_MAX_M, float(lk.hip_actuator_length(torch.tensor(self.stops[1], dtype=torch.float64), pins)))
            worst_window = min(worst_window, hi - lo)
        if worst_margin < MIN_BRANCH_MARGIN_RAD or worst_window < MIN_WINDOW_M:
            raise ValueError(f"{HIP_PIN_DR_ATTR}: widths {self.spec} reach a corner robot whose hip map is "
                             f"{math.degrees(worst_margin):.2f} deg from dead centre at a stop (need >= "
                             f"{math.degrees(MIN_BRANCH_MARGIN_RAD):g}) or whose rod window is {1000 * worst_window:.1f} mm "
                             f"(need >= {1000 * MIN_WINDOW_M:g})")
        self.corner_margin_deg = math.degrees(worst_margin)
        self.corner_window_m = worst_window

    def _fill_window(self, rows) -> None:
        lk = self.lk
        pins = self.rows(rows)
        like = pins.anchor_u
        lo = lk.hip_actuator_length(torch.full_like(like, self.stops[0]), pins).clamp(min=lk.HIP_LEN_MIN_M)
        hi = lk.hip_actuator_length(torch.full_like(like, self.stops[1]), pins).clamp(max=lk.HIP_LEN_MAX_M)
        self.window[0][rows] = lo
        self.window[1][rows] = hi

    # ------------------------------------------------------------------ the term's reads
    def rows(self, rows):
        """:attr:`pins` restricted to ``rows`` (an index, mask or slice of envs)."""
        return self.lk.HipPins(*(t[rows] for t in self.pins))

    # ------------------------------------------------------------------ an explicit draw
    def set_offsets(self, env_ids, du=0.0, dd=0.0, dr=0.0, dphase=0.0) -> None:
        """Set the pins of ``env_ids`` to these offsets from the nominal pins (in, in, in, deg; scalars or ``(k, 6)``),
        with their rod windows, in place of the last draw (P6a2 PR D: e.g. :data:`MEASURED_MOUNT_2026_12_18`). Not
        bounded by the knob's widths, but refused off the hip map's monotone branch at a USD stop or with a window under
        :data:`MIN_WINDOW_M`, the build's corner rules. The env's next reset draws again."""
        ids = torch.as_tensor(env_ids, dtype=torch.long).reshape(-1).to(self.pins.anchor_u.device)
        k = int(ids.numel())
        f64 = dict(dtype=torch.float64)
        vals = [torch.as_tensor(x, **f64).cpu().expand(k, len(LEGS)).clone() for x in (du, dd, dr, dphase)]
        si = [v * IN_TO_M for v in vals[:3]] + [torch.deg2rad(vals[3])]
        new = [self.nominal[i] + si[i] for i in range(4)]
        if bool((new[2] <= 0.0).any()):
            raise ValueError(f"{HIP_PIN_DR_ATTR}.set_offsets: a femur pin radius <= 0")
        beta = torch.atan2(new[1], new[0])
        margin = torch.stack([torch.minimum(th + new[3] - beta, math.pi - (th + new[3] - beta)) for th in self.stops])
        pins = self.lk.HipPins(*new)
        lo = self.lk.hip_actuator_length(torch.full_like(beta, self.stops[0]), pins).clamp(min=self.lk.HIP_LEN_MIN_M)
        hi = self.lk.hip_actuator_length(torch.full_like(beta, self.stops[1]), pins).clamp(max=self.lk.HIP_LEN_MAX_M)
        if float(margin.min()) < MIN_BRANCH_MARGIN_RAD or float((hi - lo).min()) < MIN_WINDOW_M:
            raise ValueError(f"{HIP_PIN_DR_ATTR}.set_offsets: {math.degrees(float(margin.min())):.2f} deg from dead "
                             f"centre at a stop or a {1000 * float((hi - lo).min()):.1f} mm window")
        for i in range(4):
            self.pins[i][ids] = new[i].to(self.pins[i].dtype).to(self.pins[i].device)
        self._fill_window(ids)
        rec = torch.cat(vals, dim=1)                                            # (k, 24) in / deg, DRAW_COLS order
        self.offsets[ids] = rec.to(self.offsets.dtype).to(self.offsets.device)

    # ------------------------------------------------------------------ draws
    def reset(self, env_ids=None) -> None:
        """Redraw the reset envs' pins (``None`` = every env, ascending), in the order given."""
        if env_ids is None:
            ids = torch.arange(self.num_envs, dtype=torch.long)
        else:
            ids = torch.as_tensor(env_ids, dtype=torch.long).reshape(-1).cpu()
        k = int(ids.numel())
        u01 = torch.rand((k, N_DRAW_COLS), generator=self.gen, dtype=torch.float64)
        half = torch.repeat_interleave(self.half, len(LEGS))                      # (24,) m / rad
        off = (2.0 * u01 - 1.0) * half                                          # (k, 24) m / rad
        dev_ids = ids.to(self.pins.anchor_u.device)
        nominal = self.nominal
        for i, name in enumerate(("du", "dd", "dr", "dphase")):
            a, b = DRAW_COLS[name]
            self.pins[i][dev_ids] = (nominal[i] + off[:, a:b]).to(self.pins[i].dtype).to(self.pins[i].device)
        self._fill_window(dev_ids)
        rec = off.clone()
        rec[:, :18] /= IN_TO_M                                                  # in
        rec[:, 18:] = torch.rad2deg(rec[:, 18:])                                # deg
        self.offsets[dev_ids] = rec.to(self.offsets.dtype).to(self.offsets.device)
        if self.resets == 0:
            lo, hi = self.window
            print(f"[DR] hip_pins n={k} half-widths u/d/r {self.spec['u_in']:g}/{self.spec['d_in']:g}/"
                  f"{self.spec['r_in']:g} in, phase {self.spec['phase_deg']:g} deg; seed={self.seed} "
                  f"window lo {float(lo.min()):.4f}..{float(lo.max()):.4f} hi {float(hi.min()):.4f}..{float(hi.max()):.4f} m "
                  f"(corner margin {self.corner_margin_deg:.1f} deg, corner window {1000 * self.corner_window_m:.0f} mm) "
                  f"sha16={_sha16(rec)} module={__file__}", flush=True)
        self.resets += 1


def build_hip_pin_dr(action_cfg, num_envs: int, device, env_seed=None, *, linkage) -> HipPinDR | None:
    """``HipPinDR`` for an action cfg carrying :data:`HIP_PIN_DR_ATTR`, else None (the unarmed path)."""
    spec = getattr(action_cfg, HIP_PIN_DR_ATTR, None)
    if not spec:
        return None
    return HipPinDR(dict(spec), num_envs, device, env_seed, linkage=linkage)
