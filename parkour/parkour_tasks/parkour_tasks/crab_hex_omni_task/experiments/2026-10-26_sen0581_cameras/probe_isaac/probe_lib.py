"""Step-8 Isaac candidate-camera probe -- the PURE metric definitions (torch + numpy; no Isaac / Kit / warp import).

Every definition here mirrors ``probe_cpu/caster.py`` (``Caster._metrics`` / ``_point_visibility`` /
``_ground_points`` / ``_tibia_points``) line by line, so the Isaac numbers and the step-7 CPU numbers mean the same
thing. ``tests/test_probe_lib.py`` feeds the CPU caster's own per-pixel outputs through these functions and requires
the CPU per-frame metrics back exactly (foot classes, pixel shares, bands, rings, lower tibia).

Index spaces
------------
* TARGET space (Isaac): the s81 ``FULL_TARGETS`` order -- 0 ground, 1 body, then the s81 leg order
  (FL, ML, RL, FR, MR, RR) x (Hip, Femur, Tibia, Footpad); -1 = miss. Every probe camera uses the full 26-mesh list,
  so a first-hit index is a target index.
* FOOT order of every stored per-foot / per-leg array: the CPU order ``CPU_TAGS`` = (FL, FR, ML, MR, RL, RR).

Variants (``VARIANTS``): ``g15/g20/g25`` = GEOMETRIC (near 0.20 m, far 1.5 / 2.0 / 2.5 m, radial, no noise -- the
CPU nominal setting at the three D5 far limits); ``s15/s20/s25`` = SENSOR ON (the D4 stack of
``omni_s81_math.sensor_model`` with per-episode draws, far_run 1.5 / 2.0 / 2.5). Foot classes, pixel shares and the
lower tibia are kept for ``g15`` and ``s15`` only; bands and rings for all six.

Sensor-on rule for POINT metrics (bands, rings, lower tibia): a point counts when it is geometrically visible (in the
FOV, unoccluded -- the CPU shadow-ray rule) AND the pixel it projects into is VALID in the sensor-on image of that far
limit (the drawn near gate, the far gate, noise, dropout, grazing, mixed-pixel invalidation and the UNIT=0 code
ceiling all act through that pixel). Sensor-on foot classes use the sensor-on validity mask in place of the geometric
range test, and the raw cast depth against the episode's drawn near gate for "near".
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
CAMP = HERE.parent
STEP8_SET = CAMP / "probe_cpu" / "results" / "step8_camera_set.json"
PASS2_RIGS = CAMP / "probe_cpu" / "results" / "pass2_rigs.json"

CPU_TAGS = ("FL", "FR", "ML", "MR", "RL", "RR")          # probe_cpu/usd_model.LEG_TAGS (storage order)
S81_TAGS = ("FL", "ML", "RL", "FR", "MR", "RR")          # omni_camera_s81.LEG_TAGS (target order)
LINK_KINDS = ("Hip", "Femur", "Tibia", "Footpad")
SS_TAGS = {"hwright": ("FR", "MR", "RR"), "hwleft": ("FL", "ML", "RL")}
OWN_FACE = {"hwright": "+y", "hwleft": "-y", "hwrear": "+x", "hwfront": "-x"}
FACES = ("+x", "-x", "+y", "-y")

# probe_cpu/caster.py constants (the spec metrics block)
BX, BY = 28 * 0.0254 / 2.0, 48 * 0.0254 / 2.0   # cam_geometry BX, BY bit-for-bit (0.35559999999999997, 0.6095999999999999)
BX_LEAD, BY_LEAD = 0.3556, 0.6096        # probe_cpu/aggregate.py's own literals (leading-face rule)
BAND = (0.14, 0.84, 0.6)
BAND_Y_LAT = 0.36
GRID = 0.03
RING_R = 0.30
TIB_DISTAL = 0.30
N_TIB = 7
NEAR_GEO = 0.20
FAR_GEO = 1.5
FARS = (1.5, 2.0, 2.5)
CAND_FAR = 2.5                           # max(FARS): planar candidate bound of the shadow rays
CAND_NEAR = 0.15                         # min(NEARS)
GROUND_SLACK = 2e-3                      # ground shadow ray: max_t = L - 2 mm
TIB_SLACK = 0.02                         # tibia shadow ray: max_t = L + 2 cm
TIB_TOL = 0.04                           # ... first hit = own tibia / footpad with t >= L - 4 cm
NPIX = 100

VARIANTS = ("g15", "g20", "g25", "s15", "s20", "s25")
VAR_FAR = {"g15": 1.5, "g20": 2.0, "g25": 2.5, "s15": 1.5, "s20": 2.0, "s25": 2.5}
CLS_VARIANTS = ("g15", "s15")
CLS = ("visible", "near_invalid", "beyond_far", "leg_occluded", "body_occluded", "not_in_view", "terrain_occluded")
PX = ("valid", "ground_valid", "leg_valid", "body", "none", "near_any", "leg_near", "ground_near")
SON_KEYS = ("scale_err", "bias_m", "sigma0_m", "k_per_m", "p_mix", "dropout", "near_m")


# ============================================================================================ index spaces
def target_names() -> list[str]:
    """Labels of the s81 FULL_TARGETS order (``omni_camera_s81.link_name`` of each prim expr)."""
    return ["ground", "body"] + [f"{t}_{k}" for t in S81_TAGS for k in LINK_KINDS]


TARGETS = target_names()
GROUND_ID = 0
BODY_ID = 1
LEG_MIN_ID = 2
PAD_IDS = tuple(TARGETS.index(f"{t}_Footpad") for t in CPU_TAGS)      # CPU foot order -> target index
TIB_IDS = tuple(TARGETS.index(f"{t}_Tibia") for t in CPU_TAGS)


# ============================================================================================ cameras / rigs
def cam_kind(side: str) -> str:
    return "side" if side in ("hwleft", "hwright") else "end"


def load_cameras(path=STEP8_SET, exclude=("S0",)) -> list[dict]:
    """The step-8 camera set (probe_cpu/results/step8_camera_set.json) without S0 (CPU reference only).

    Each row: ``name`` (the CPU camera name without the FOV tag), ``cpu_name`` (with ``|70x60``), ``attr`` (the scene
    attribute), mount / side / kind / role, the CPU lens point (the step-7 bracket pivot: the lens moves a few mm with
    the angle) and yaw / pitch-down."""
    js = json.loads(Path(path).read_text())
    out = []
    for c in js["cameras"]:
        if c["mount"] in exclude:
            continue
        name = c["name"]
        out.append(dict(name=name, cpu_name=name + "|70x60", attr="p8_" + name.replace("|", "_"), mount=c["mount"],
                        side=c["side"], kind=cam_kind(c["side"]), role=c["role"], lens=[float(v) for v in c["lens"]],
                        yaw_deg=float(c["yaw_deg"]), pitch_deg=float(c["pitch_deg"]), toe_deg=float(c["toe_deg"])))
    if len({c["attr"] for c in out}) != len(out):
        raise ValueError("duplicate camera attrs in the step-8 set")
    return out


def build_rigs(cams: list[dict], pass2_path=PASS2_RIGS) -> dict:
    """``rig name -> [4 camera indices]`` in the K order side_hwleft, side_hwright, end_hwfront, end_hwrear.

    * ``R_<S>_<E>`` (S1..S4 x E1, E2) at the NOMINAL angles and ``C0`` (the CPU pass-1 rigs);
    * ``R*_<S>_<E>`` at the CPU top-1 angle per mount (probe_cpu/results/pass2_rigs.json; S0 rigs dropped)."""
    idx = {c["name"]: i for i, c in enumerate(cams)}
    nom = {(c["mount"], c["side"]): c["name"] for c in cams if c["role"] in ("nominal", "control")}
    rigs = {}
    for s in ("S1", "S2", "S3", "S4"):
        for e in ("E1", "E2"):
            rigs[f"R_{s}_{e}"] = [idx[nom[(s, "hwleft")]], idx[nom[(s, "hwright")]], idx[nom[(e, "hwfront")]],
                                  idx[nom[(e, "hwrear")]]]
    c0 = {c["side"]: c["name"] for c in cams if c["mount"] == "C0"}
    rigs["C0"] = [idx[c0["hwleft"]], idx[c0["hwright"]], idx[c0["hwfront"]], idx[c0["hwrear"]]]
    p2 = json.loads(Path(pass2_path).read_text())
    for k, names in p2.items():
        if "@" in k or "_S0_" in k:
            continue
        stripped = [n.rsplit("|", 1)[0] for n in names]
        missing = [n for n in stripped if n not in idx]
        if missing:
            raise ValueError(f"pass-2 rig {k}: cameras {missing} are not in the step-8 set")
        rigs[k] = [idx[n] for n in stripped]
    return rigs


# ============================================================================================ point sets
def zone_offsets():
    """``probe_cpu/caster.zone_offsets`` verbatim: per face the (body-heading-frame) xy offsets of the travel band
    zone, and the foot-ring disk."""
    a = np.arange(BAND[0], BAND[1] + 1e-9, GRID)
    out = {}
    for f, lat in (("+x", BAND[2]), ("-x", BAND[2]), ("+y", BAND_Y_LAT), ("-y", BAND_Y_LAT)):
        b = np.arange(-lat, lat + 1e-9, GRID)
        A, B = np.meshgrid(a, b, indexing="ij")
        A, B = A.ravel(), B.ravel()
        out[f] = {"+x": np.stack([BX + A, B], 1), "-x": np.stack([-BX - A, B], 1),
                  "+y": np.stack([B, BY + A], 1), "-y": np.stack([B, -BY - A], 1)}[f]
    g = np.arange(-RING_R, RING_R + 1e-9, GRID)
    X, Y = np.meshgrid(g, g, indexing="ij")
    disk = np.stack([X.ravel(), Y.ravel()], 1)
    disk = disk[np.hypot(disk[:, 0], disk[:, 1]) <= RING_R + 1e-9]
    return out, disk


class PointLayout:
    """The per-env point set: the 4 face zones, the 6 foot rings (CPU foot order), then the 42 tibia points
    (CPU leg order x 7 samples over the distal 0.30 m). ``zone`` = 0..3 faces, 4..9 rings, -1 tibia;
    ``tleg`` = 0..5 on tibia points, -1 on ground points."""

    def __init__(self):
        zones, disk = zone_offsets()
        self.zones = [zones[f] for f in FACES]
        self.disk = disk
        self.n_face = [len(z) for z in self.zones]
        self.n_disk = len(disk)
        self.G = sum(self.n_face) + 6 * self.n_disk
        self.Q = self.G + 6 * N_TIB
        zone = np.concatenate([np.full(n, k) for k, n in enumerate(self.n_face)]
                              + [np.full(self.n_disk, 4 + l) for l in range(6)] + [np.full(6 * N_TIB, -1)])
        tleg = np.concatenate([np.full(self.G, -1), np.repeat(np.arange(6), N_TIB)])
        self.zone = zone.astype(np.int64)
        self.tleg = tleg.astype(np.int64)
        self.face_ab = np.concatenate(self.zones)                     # (sum n_face, 2)
        self.s_tib = np.linspace(0.0, TIB_DISTAL, N_TIB)

    def ground_xy(self, root_pos: torch.Tensor, yaw: torch.Tensor, pad_xy: torch.Tensor) -> torch.Tensor:
        """World xy (B, G, 2): face zones rotated by the root yaw about the root; rings = world-axis disks about each
        footpad (exactly ``Caster._ground_points``)."""
        dev, dt = root_pos.device, root_pos.dtype
        ab = torch.as_tensor(self.face_ab, device=dev, dtype=dt)
        c, s = torch.cos(yaw)[:, None], torch.sin(yaw)[:, None]
        fx = root_pos[:, None, 0] + ab[None, :, 0] * c - ab[None, :, 1] * s
        fy = root_pos[:, None, 1] + ab[None, :, 0] * s + ab[None, :, 1] * c
        disk = torch.as_tensor(self.disk, device=dev, dtype=dt)
        rx = (pad_xy[:, :, None, 0] + disk[None, None, :, 0]).reshape(len(root_pos), -1)
        ry = (pad_xy[:, :, None, 1] + disk[None, None, :, 1]).reshape(len(root_pos), -1)
        return torch.stack([torch.cat([fx, rx], 1), torch.cat([fy, ry], 1)], -1)

    def tibia_points(self, tib_pos, tib_R, toe, u) -> torch.Tensor:
        """(B, 42, 3): ``R (toe + s u) + p`` per leg (CPU order), s = linspace(0, 0.30, 7) (``Caster._tibia_points``)."""
        s = torch.as_tensor(self.s_tib, device=tib_pos.device, dtype=tib_pos.dtype)
        loc = toe[None, :, None, :] + s[None, None, :, None] * u[None, :, None, :]        # (1, 6, 7, 3)
        pts = torch.einsum("blij,blsj->blsi", tib_R, loc.expand(len(tib_pos), -1, -1, -1)) + tib_pos[:, :, None]
        return pts.reshape(len(tib_pos), 6 * N_TIB, 3)


# ============================================================================================ small math
def quat_to_mat(q: torch.Tensor) -> torch.Tensor:
    """wxyz -> rotation matrix (..., 3, 3)."""
    q = q / q.norm(dim=-1, keepdim=True)
    w, x, y, z = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1).reshape(q.shape[:-1] + (3, 3))


def yaw_of(R: torch.Tensor) -> torch.Tensor:
    """CPU ``psi = atan2(R0[1, 0], R0[0, 0])``."""
    return torch.atan2(R[..., 1, 0], R[..., 0, 0])


def camera_axes_world(quat_w_world: torch.Tensor):
    """IsaacLab 'world' camera convention (x forward, y left, z up) -> optical axis f, image right r, image down dn."""
    R = quat_to_mat(quat_w_world)
    return R[..., :, 0], -R[..., :, 1], -R[..., :, 2]


# ============================================================================================ per-pixel metrics
def pixel_shares(ids: torch.Tensor, valid: torch.Tensor, near: torch.Tensor) -> torch.Tensor:
    """(B, len(PX)) shares of all pixels (``Caster._metrics`` PX100 block + the all-class near share)."""
    P = float(ids.shape[-1])
    hit = ids >= 0
    leg = ids >= LEG_MIN_ID
    ground = ids == GROUND_ID
    body = ids == BODY_ID
    cols = [valid, ground & valid, leg & valid, body, ~hit, near, leg & near, ground & near]
    return torch.stack([c.sum(-1).float() for c in cols], -1) / P


def pad_slab(lens: torch.Tensor, dirs: torch.Tensor, pad_c: torch.Tensor, pad_R: torch.Tensor, half: torch.Tensor):
    """Ray / footpad-box slab test (``Caster`` cast kernel): returns ``(hit (B, 6, P), t0 (B, 6, P))`` with
    hit = ``ok and t1 >= t0 and t1 > 0`` (the ``t0 < tg`` ground term is applied by the caller)."""
    lo = torch.einsum("bkji,bkj->bki", pad_R, lens[:, None, :] - pad_c)                    # R^T (o - c)
    ld = torch.einsum("bkji,bpj->bkpi", pad_R, dirs)                                       # R^T d  (B, 6, P, 3)
    lo = lo[:, :, None, :]
    h = half.to(ld.dtype)
    small = ld.abs() < 1e-12
    inside = lo.abs() <= h
    safe = torch.where(small, torch.ones_like(ld), ld)
    ta = (-h - lo) / safe
    tb = (h - lo) / safe
    big = torch.full_like(ld, float("inf"))
    tmin = torch.where(small, torch.where(inside, -big, big), torch.minimum(ta, tb))
    tmax = torch.where(small, torch.where(inside, big, -big), torch.maximum(ta, tb))
    t0 = tmin.amax(-1)
    t1 = tmax.amin(-1)
    return (t1 >= t0) & (t1 > 0), t0


def foot_classes(ids, d, valid, near, slab_hit, t0, pad_dist, far):
    """Per foot (CPU order): class index into ``CLS`` (B, 6) and the visible-pixel count (B, 6).

    ``Caster._metrics`` foot block verbatim, with ``tg`` = the pixel's depth when its first hit is the ground (else
    inf); plus the Isaac-only class 6 (terrain_occluded): a not-in-view foot whose box lies behind >= 2 ground-first
    pixels (an obstacle between lens and pad; impossible on the CPU's flat plane)."""
    tg = torch.where(ids == GROUND_ID, d, torch.full_like(d, float("inf")))
    pot = slab_hit & (t0 < tg[:, None, :])
    pad_ids = torch.as_tensor(PAD_IDS, device=ids.device)
    first = ids[:, None, :] == pad_ids[None, :, None]
    n_vis = (first & valid[:, None, :]).sum(-1)
    n_first = first.sum(-1)
    n_near = (first & near[:, None, :]).sum(-1)
    n_pot = pot.sum(-1)
    occ = pot & ~first
    n_oleg = (occ & (ids >= LEG_MIN_ID)[:, None, :]).sum(-1)
    n_obody = (occ & (ids == BODY_ID)[:, None, :]).sum(-1)
    n_tocc = (slab_hit & (ids == GROUND_ID)[:, None, :] & (d[:, None, :] < t0)).sum(-1)
    cls = torch.full(n_vis.shape, 5, dtype=torch.int8, device=ids.device)
    o_ = n_pot >= 2
    cls[o_ & (n_obody > n_oleg)] = 4
    cls[o_ & (n_oleg >= n_obody) & (n_oleg > 0)] = 3
    cls[o_ & (pad_dist > far)] = 2
    cls[(n_first >= 2) & (n_near * 2 >= n_first)] = 1
    cls[(n_first >= 2) & (n_near * 2 < n_first)] = 2
    cls[n_vis >= 2] = 0
    cls[(cls == 5) & (n_tocc >= 2)] = 6
    return cls, n_vis


# ============================================================================================ points
def project_points(pts, lens, F, Rr, Dn, tanh, tanv, H=NPIX, W=NPIX):
    """``Caster._point_visibility`` geometry: in-FOV, candidate (fc <= 2.5, rad >= 0.15), radial distance and the
    pixel index the point falls in (row = image down, col = image right; row-major). Shapes (B, C, Q)."""
    rel = pts[:, None, :, :] - lens[:, :, None, :]
    fc = (rel * F[:, :, None, :]).sum(-1)
    rc = (rel * Rr[:, :, None, :]).sum(-1)
    dc = (rel * Dn[:, :, None, :]).sum(-1)
    rad = rel.norm(dim=-1)
    ok = fc > 1e-6
    fs = torch.where(ok, fc, torch.ones_like(fc))
    xu = rc / fs
    xv = dc / fs
    infov = ok & (xu.abs() <= tanh) & (xv.abs() <= tanv)
    cand = infov & (fc <= CAND_FAR) & (rad >= CAND_NEAR)
    col = torch.floor((xu / tanh + 1.0) * 0.5 * W).clamp(0, W - 1).long()
    row = torch.floor((xv / tanv + 1.0) * 0.5 * H).clamp(0, H - 1).long()
    return cand, rad, row * W + col


def shadow_tmax(rad: torch.Tensor, tleg: torch.Tensor) -> torch.Tensor:
    """Per-ray max distance of the shadow rays: ground L - 2 mm, tibia L + 2 cm (``Caster._point_visibility``)."""
    return torch.where(tleg[None, None, :] >= 0, rad + TIB_SLACK, rad - GROUND_SLACK)


def shadow_ok(t_hit, id_hit, rad, tleg):
    """Ground point: no hit before L - 2 mm. Tibia point: first hit is its own tibia or footpad, at t >= L - 4 cm
    (and within L + 2 cm, enforced by the ray's max distance)."""
    tl = tleg[None, None, :]
    own_tib = torch.as_tensor(TIB_IDS, device=id_hit.device)[tl.clamp(min=0)]
    own_pad = torch.as_tensor(PAD_IDS, device=id_hit.device)[tl.clamp(min=0)]
    tib_ok = ((id_hit == own_tib) | (id_hit == own_pad)) & (t_hit >= rad - TIB_TOL)
    return torch.where(tl >= 0, tib_ok, id_hit < 0)


def point_reduce(vis: torch.Tensor, layout: PointLayout):
    """vis (B, C, Q) -> band (B, C, 4) mean over each face zone, ring (B, C, 6) mean over each foot disk,
    tib (B, C, 6) visible tibia-point COUNT (0..7)."""
    zone = torch.as_tensor(layout.zone, device=vis.device)
    tleg = torch.as_tensor(layout.tleg, device=vis.device)
    v = vis.float()
    band = torch.stack([v[..., zone == k].mean(-1) for k in range(4)], -1)
    ring = torch.stack([v[..., zone == 4 + l].mean(-1) for l in range(6)], -1)
    tib = torch.stack([v[..., tleg == l].sum(-1) for l in range(6)], -1)
    return band, ring, tib


def lead_weights(ux, uy):
    """``probe_cpu/aggregate.lead_weights`` for arrays of unit command directions: one-hot leading face (the face the
    body-frame travel ray from the centre exits), 0.25 on each face without a translation command (surround)."""
    u = np.stack([np.asarray(ux, float), np.asarray(uy, float)], 1)
    has = np.linalg.norm(u, axis=1) > 1e-9
    with np.errstate(divide="ignore"):
        tx = BX_LEAD / np.abs(u[:, 0])
        ty = BY_LEAD / np.abs(u[:, 1])
    xface = tx <= ty
    w = np.zeros((len(u), 4))
    idx = np.where(xface, np.where(u[:, 0] >= 0, 0, 1), np.where(u[:, 1] >= 0, 2, 3))
    w[np.arange(len(u)), idx] = 1.0
    w[~has] = 0.25
    return w, has
