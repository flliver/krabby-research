"""SEN0581 campaign PLAN steps 11-12 -- the learned terrain-reconstruction probe: the PURE pieces (torch + numpy; no
Isaac / Kit / warp import), shared by the collector (``s81_recon_collect.py``, inside Kit), the trainer
(``s81_recon_train.py``) and the reader (``s81_recon_read.py``). ``tests/test_recon_lib.py`` pins them on CPU.

What lives here
---------------
1. **Camera lists** (:func:`load_camera_spec`): a JSON file names the rigs to collect (the step-10 finalists + C0).
   Pose source (``pose_source``):

   * ``"step8_set"`` (DEFAULT) -- the step-8 camera set ``probe_cpu/results/step8_camera_set.json`` through
     ``probe_isaac/probe_lib.build_rigs``: ``R_<S>_<E>`` at the nominal angles, ``C0``, and ``R*_<S>_<E>`` at the CPU
     pass-2 top-1 angles. These are exactly the cameras step 8 probed (same lens points, same angles), so a step-10
     finalist named from the step-8 tables resolves to the pose step 8 measured;
   * ``"registry"`` -- ``config/crab_hex/omni_camera_s81.rig_cameras`` (nominal ``R_<S>_<E>`` / ``C0`` only);
   * ``"explicit"`` -- ``{"rigs": {"NAME": [{"lens": [x, y, z], "yaw_deg": .., "pitch_deg": ..} x 4]}}``.

   Every rig is 4 cameras in the K order ``side_hwleft, side_hwright, end_hwfront, end_hwrear``; cameras shared by
   two rigs (same lens / yaw / pitch) are attached ONCE. For nominal ``R_<S>_<E>`` / ``C0`` names the step-8 pose is
   cross-checked against the registry (lens <= 1 mm, angles exact) and the result recorded.
2. **Ground-truth geometry** (:class:`RingLayout`): the foot-ring patches -- a 0.05 m grid inside a 0.30 m disk
   (113 points) about (a) each footpad (its realised xy) and (b) each leg's PROJECTED NEXT-FOOTHOLD ANCHOR, defined
   from FIXED body-frame anchors (checklist 11: never the realised touchdown):

       anchor_b[leg] = NOMINAL_STANCE_B[leg] + STEP_M * u_cmd_b,     u_cmd_b = unit body-frame xy command
                                                                      (0 when |v_cmd| < 0.03 m/s: stand / turn)

   ``NOMINAL_STANCE_B`` = the T* field_hard mean body-frame foot xy (10 saved episodes, 2026-10-27, rounded to
   0.01 m; front / rear x symmetrised), ``STEP_M`` = 0.15 m (about half a T* stride at 0.25 m/s; fixed, never
   fitted). Both grids are BODY-YAW aligned (gravity-aligned, rotated by the root yaw only). Heights come from a
   privileged world-down cast on the real terrain mesh and are stored RELATIVE TO ``z_ref`` = the median (mean of
   the middle two, ``np.median``) of the terrain height directly under the six footpads (the stance-height
   reference of ``probe_cpu/data.py``). So flat ground reads 0 everywhere and every non-zero cell is terrain the
   images (or proprio) must explain.
3. **The image contract** (:func:`pack_u8` / :func:`unpack_u8`): the deploy contract's two channels (``depth_norm``,
   ``valid``) packed in one byte: ``0`` = invalid, ``1 + round(254 depth_norm)`` = valid (depth step 1.35 m / 254 =
   5.3 mm at far 1.5, about the UNIT=0 code step at 0.4 m).
4. **The student proprio** (:func:`student_proprio`): the omni policy observation's per-step head ``obs[:, :89]``
   exactly as the depth student's copy sees it (``omni_student_step``: tile flags 11-12 forced to the field pair
   (1, 0) -- the true flags would leak "flat vs field" -- the facing command untouched), then the PRIVILEGED
   VELOCITY columns 13-14 (``omni_student_step.VELOCITY_COLS``) DROPPED -> 87 columns. The secondary target is the
   teacher's scan ``obs[:, 89:197]`` (108 cells, the value the teacher sees).
5. **The net** (:class:`ReconNet`): the omni student's depth backbone (``RecurrentMultiDepthBackbone``'s shared
   per-camera conv ``DepthOnlyFCBackbone58x87`` -> ``combination_mlp(32 K + num_prop -> 128 -> 32)``), trained FROM
   SCRATCH, with two changes stated here: (a) the conv takes the contract's 2 channels (depth, valid) instead of 1;
   (b) an adaptive average pool to a FIXED 21 x 21 feature grid sits before the conv's Linear, so the 100 x 100 and
   the 50 x 50 inputs run the SAME parameters (the resolution arm compares resolution only). The pool is a pair of
   fixed averaging matrices (:class:`AdaptivePoolMM`, = ``F.adaptive_avg_pool2d`` exactly) because CUDA's
   adaptive-pool backward is non-deterministic. The GRU is replaced by a per-frame MLP head (32 -> 256 -> ring +
   scan): the probe asks what one delivered frame set carries. Since the 2026-10-27 trainer fix the trainer also
   centres the input (:func:`normalise_images`) and the net LayerNorms each camera's 32-d feature without
   parameters (``feat_norm="ln"``); both are parameter-free, so the 100 / 50 px counts stay equal (4,053,528).
6. **Splits** (:func:`split_of`): by EPISODE, a pure function of ``(row, episode id)`` (sha1), so every rig, seed and
   arm uses the same held-out episodes (paired). 30 % test; of the rest 15 % validation (early stopping), 85 % train.
7. **The STOP-C rule** (:func:`compare`), see its docstring.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
CAMP = HERE.parent
TASK = CAMP.parents[1]                                   # .../crab_hex_omni_task
PROBE_ISAAC = CAMP / "probe_isaac"
STEP8_SET = CAMP / "probe_cpu" / "results" / "step8_camera_set.json"
S81_SPEC_PY = TASK / "config" / "crab_hex" / "omni_camera_s81.py"


def load_path(name: str, path: Path):
    """Import a module by path, once (cached in ``sys.modules`` under ``name``)."""
    mod = sys.modules.get(name)
    if mod is not None:
        return mod
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def probe_lib():
    return load_path("s81p8_probe_lib", PROBE_ISAAC / "probe_lib.py")


def s81_spec():
    """``omni_camera_s81`` (pure Python; path-loaded so the CPU tools never reach isaaclab)."""
    return load_path("s81recon_omni_camera_s81", S81_SPEC_PY)


def p8_data():
    return load_path("s81recon_p8_data", PROBE_ISAAC / "p8_data.py")


# ============================================================================================ constants
NPIX = 100
NPIX50 = 50
K_ORDER = ("side_hwleft", "side_hwright", "end_hwfront", "end_hwrear")
FEET = ("FL", "FR", "ML", "MR", "RL", "RR")             # probe_cpu / probe_lib CPU order (footpad storage order)
#: T* field_hard mean body-frame foot xy, CPU order (2026-10-27: 10 episodes of T4F19_sel_tstar field_hard; measured
#: -0.437/-0.439 front, -0.045/-0.003 mid, +0.394/+0.415 rear in x; |y| 0.976-1.062), rounded / symmetrised.
NOMINAL_STANCE_B = np.array([[-0.44, -0.99], [-0.44, 0.99], [-0.02, -1.05], [-0.02, 1.05], [0.40, -1.01], [0.40, 1.01]])
STEP_M = 0.15
MOVE_EPS = 0.03                                          # probe_cpu/data.categorize "moving" threshold (m/s)
RING_R = 0.30
RING_DX = 0.05
N_RINGS = 12                                             # 6 foot rings + 6 anchor rings
RING_NAMES = tuple(f"foot_{f}" for f in FEET) + tuple(f"anchor_{f}" for f in FEET)
OBS_WIDTH = 1149
PROP_WIDTH = 89
VELOCITY_COLS = (13, 15)                                 # omni_student_step.VELOCITY_COLS (half-open)
TILE_FLAG_COLS = (11, 12)
FIELD_TILE_FLAGS = (1.0, 0.0)                            # omni_student_step.FIELD_TILE_FLAGS
SCAN_COLS = (89, 197)                                    # the teacher's 108-cell scan in the 1149 layout
N_PROP = PROP_WIDTH - (VELOCITY_COLS[1] - VELOCITY_COLS[0])   # 87
N_SCAN = SCAN_COLS[1] - SCAN_COLS[0]                     # 108
FEAT_GRID = (21, 21)                                     # = the 50 x 50 input's own conv output; 100 x 100 is pooled to it
RING_SCALE = 10.0                                        # targets in decimetres inside the net
TEST_FRAC = 0.30
VAL_FRAC = 0.15


# ============================================================================================ camera lists
def _rot_key(lens, yaw, pitch):
    return (tuple(round(float(v), 6) for v in lens), round(float(yaw), 6), round(float(pitch), 6))


def load_camera_spec(path) -> dict:
    """Resolve a camera-list JSON to ``{"cameras": [...], "rigs": {name: [4 camera indices]}, "pose_source", ...}``.

    Each camera row carries ``name``, ``attr`` (the scene attribute), ``lens``, ``yaw_deg``, ``pitch_deg``,
    ``role`` (its K role in the first rig that uses it) and ``rigs`` (every rig using it)."""
    js = json.loads(Path(path).read_text())
    src = js.get("pose_source", "step8_set")
    want = js["rigs"]
    rig_rows = {}
    if src == "step8_set":
        PL = probe_lib()
        cams = PL.load_cameras(STEP8_SET)
        rigs = PL.build_rigs(cams)
        for r in want:
            if r not in rigs:
                raise ValueError(f"rig {r!r} is not in the step-8 set's rigs ({sorted(rigs)})")
            rig_rows[r] = [dict(name=cams[i]["name"], lens=list(cams[i]["lens"]), yaw_deg=cams[i]["yaw_deg"],
                                pitch_deg=cams[i]["pitch_deg"]) for i in rigs[r]]
    elif src == "registry":
        s81 = s81_spec()
        for r in want:
            specs = s81.rig_cameras(r)
            rig_rows[r] = [dict(name=f"{r}|{role}", lens=list(specs[role]["pos"]), yaw_deg=specs[role]["yaw_deg"],
                                pitch_deg=specs[role]["pitch_down_deg"]) for role in K_ORDER]
    elif src == "explicit":
        for r, rows in want.items():
            if len(rows) != 4:
                raise ValueError(f"explicit rig {r!r}: {len(rows)} cameras, expected 4 (K order {K_ORDER})")
            rig_rows[r] = [dict(name=row.get("name", f"{r}|{K_ORDER[k]}"), lens=[float(v) for v in row["lens"]],
                                yaw_deg=float(row["yaw_deg"]), pitch_deg=float(row["pitch_deg"]))
                           for k, row in enumerate(rows)]
    else:
        raise ValueError(f"unknown pose_source {src!r} (step8_set | registry | explicit)")
    cameras, index, rigs_out = [], {}, {}
    for r, rows in rig_rows.items():
        ids = []
        for k, row in enumerate(rows):
            key = _rot_key(row["lens"], row["yaw_deg"], row["pitch_deg"])
            if key not in index:
                index[key] = len(cameras)
                safe = "".join(ch if ch.isalnum() else "_" for ch in row["name"])
                cameras.append(dict(name=row["name"], attr=f"rc{len(cameras):02d}_{safe}"[:60], lens=row["lens"],
                                    yaw_deg=float(row["yaw_deg"]), pitch_deg=float(row["pitch_deg"]),
                                    role=K_ORDER[k], rigs=[]))
            cameras[index[key]]["rigs"].append(r)
            ids.append(index[key])
        rigs_out[r] = ids
    out = {"pose_source": src, "cameras": cameras, "rigs": rigs_out, "file": str(path),
           "file_sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest()}
    out["registry_check"] = registry_check(rig_rows)
    return out


def registry_check(rig_rows: dict) -> dict:
    """For nominal rig names (``R_<S>_<E>``, ``C0``): max lens distance (m) and max angle difference (deg) between
    the resolved poses and ``omni_camera_s81.rig_cameras``. Other names: ``None``."""
    s81 = s81_spec()
    res = {}
    for r, rows in rig_rows.items():
        if r not in s81.RIGS:
            res[r] = None
            continue
        specs = s81.rig_cameras(r)
        dl, da = 0.0, 0.0
        for k, role in enumerate(K_ORDER):
            dl = max(dl, float(np.linalg.norm(np.asarray(rows[k]["lens"]) - np.asarray(specs[role]["pos"]))))
            da = max(da, abs(float(rows[k]["yaw_deg"]) - specs[role]["yaw_deg"]),
                     abs(float(rows[k]["pitch_deg"]) - specs[role]["pitch_down_deg"]))
        res[r] = {"max_lens_m": dl, "max_angle_deg": da, "ok": dl <= 1e-3 and da <= 1e-6}
    return res


# ============================================================================================ ground-truth layout
class RingLayout:
    """The 12 ring patches (6 foot rings, 6 anchor rings; CPU foot order) on a 0.05 m body-yaw grid."""

    def __init__(self, radius=RING_R, dx=RING_DX, step_m=STEP_M, nominal=NOMINAL_STANCE_B):
        n = int(round(radius / dx))
        g = np.arange(-n, n + 1) * dx
        X, Y = np.meshgrid(g, g, indexing="ij")
        off = np.stack([X.ravel(), Y.ravel()], 1)
        self.offsets = off[np.hypot(off[:, 0], off[:, 1]) <= radius + 1e-9]          # (K, 2), body-yaw frame
        self.K = len(self.offsets)
        self.step_m = float(step_m)
        self.nominal = np.asarray(nominal, dtype=np.float64)

    def centres(self, root_xy: torch.Tensor, yaw: torch.Tensor, pad_xy: torch.Tensor, cmd_xy: torch.Tensor):
        """World xy (B, 12, 2): the 6 footpads (realised), then the 6 fixed anchors (nominal + STEP along u_cmd)."""
        dev, dt = root_xy.device, root_xy.dtype
        v = cmd_xy.norm(dim=-1, keepdim=True)
        u = torch.where(v >= MOVE_EPS, cmd_xy / v.clamp_min(1e-9), torch.zeros_like(cmd_xy))           # (B, 2)
        nom = torch.as_tensor(self.nominal, device=dev, dtype=dt)
        a_b = nom[None] + self.step_m * u[:, None, :]                                                    # (B, 6, 2)
        a_w = root_xy[:, None, :] + rot2(a_b, yaw)
        return torch.cat([pad_xy, a_w], 1)

    def points(self, centres: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
        """(B, 12 * K, 2) world xy of every ring point (offsets rotated by the root yaw)."""
        off = torch.as_tensor(self.offsets, device=centres.device, dtype=centres.dtype)
        o = rot2(off[None].expand(len(yaw), -1, -1), yaw)                                                # (B, K, 2)
        return (centres[:, :, None, :] + o[:, None, :, :]).reshape(len(yaw), -1, 2)


def rot2(v: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    """Rotate (B, n, 2) body-yaw-frame vectors to world by yaw (B,)."""
    c, s = torch.cos(yaw)[:, None], torch.sin(yaw)[:, None]
    return torch.stack([c * v[..., 0] - s * v[..., 1], s * v[..., 0] + c * v[..., 1]], -1)


def median6(z: torch.Tensor) -> torch.Tensor:
    """``np.median`` over the last axis of a (B, 6) tensor (mean of the middle two; NaN if any entry is NaN)."""
    s, _ = torch.sort(torch.nan_to_num(z, nan=float("inf")), dim=-1)
    m = 0.5 * (s[:, 2] + s[:, 3])
    return torch.where(torch.isnan(z).any(-1), torch.full_like(m, float("nan")), m)


# ============================================================================================ image contract
def pack_u8(depth_norm: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """(depth_norm in [0, 1], valid) -> uint8: 0 invalid, 1 + round(254 d) valid."""
    code = 1.0 + torch.round(depth_norm.clamp(0.0, 1.0) * 254.0)
    return torch.where(valid, code, torch.zeros_like(code)).to(torch.uint8)


def unpack_u8(code: torch.Tensor) -> torch.Tensor:
    """uint8 (..., H, W) -> float (..., 2, H, W): channel 0 depth_norm (0 on invalid), channel 1 valid."""
    x = code.float()
    valid = (x > 0).float()
    depth = ((x - 1.0) / 254.0).clamp_min(0.0) * valid
    return torch.stack([depth, valid], dim=-3)


#: Input normalisations of the unpacked (depth, valid) pair (``--input-norm``). ``centred`` (the 2026-10-27 trainer
#: fix): depth -> valid * (2 depth - 1) (valid depth in [-1, 1], invalid 0), valid -> 2 valid - 1 (+-1). The raw pair
#: is all-positive (valid share ~0.8, mean depth ~0.68), so the first conv's response is dominated by a per-camera
#: constant; centring removes that offset. ``none`` = the pre-fix raw pair.
INPUT_NORMS = ("centred", "none")


def normalise_images(x: torch.Tensor, mode: str = "centred") -> torch.Tensor:
    """(..., 2, H, W) unpacked (depth, valid) -> the net's input under ``mode`` (see :data:`INPUT_NORMS`)."""
    if mode == "none":
        return x
    if mode != "centred":
        raise ValueError(f"unknown input norm {mode!r} ({INPUT_NORMS})")
    d, v = x.narrow(-3, 0, 1), x.narrow(-3, 1, 1)
    return torch.cat([v * (2.0 * d - 1.0), 2.0 * v - 1.0], dim=-3)


# ============================================================================================ proprio
def student_proprio(obs: torch.Tensor) -> torch.Tensor:
    """(B, 1149) policy observation -> (B, 87): the student's per-step head with the tile flags at the field pair and
    the privileged velocity columns 13-14 removed."""
    if obs.shape[-1] != OBS_WIDTH:
        raise ValueError(f"policy observation width {obs.shape[-1]} != {OBS_WIDTH} (omni layout changed?)")
    p = obs[:, :PROP_WIDTH].clone()
    p[:, TILE_FLAG_COLS[0]] = FIELD_TILE_FLAGS[0]
    p[:, TILE_FLAG_COLS[1]] = FIELD_TILE_FLAGS[1]
    return torch.cat([p[:, :VELOCITY_COLS[0]], p[:, VELOCITY_COLS[1]:]], 1)


def teacher_scan(obs: torch.Tensor) -> torch.Tensor:
    return obs[:, SCAN_COLS[0]:SCAN_COLS[1]].clone()


# ============================================================================================ the net
def adaptive_pool_matrix(n_in: int, n_out: int) -> torch.Tensor:
    """(n_out, n_in) averaging matrix of ``F.adaptive_avg_pool1d`` (start = floor(i n_in / n_out), end = ceil(...))."""
    A = torch.zeros(n_out, n_in)
    for i in range(n_out):
        a = (i * n_in) // n_out
        b = -((-(i + 1) * n_in) // n_out)
        A[i, a:b] = 1.0 / (b - a)
    return A


class AdaptivePoolMM(nn.Module):
    """``F.adaptive_avg_pool2d(x, out_hw)`` as two fixed matmuls (deterministic forward AND backward on CUDA)."""

    def __init__(self, out_hw):
        super().__init__()
        self.out_hw = tuple(int(v) for v in out_hw)
        self._cache = {}

    def forward(self, x):
        h, w = x.shape[-2:]
        key = (h, w, x.device, x.dtype)
        if key not in self._cache:
            self._cache[key] = (adaptive_pool_matrix(h, self.out_hw[0]).to(x.device, x.dtype),
                                adaptive_pool_matrix(w, self.out_hw[1]).to(x.device, x.dtype))
        Ah, Aw = self._cache[key]
        return torch.einsum("oh,nchw,pw->ncop", Ah, x, Aw)


class Backbone(nn.Module):
    """``DepthOnlyFCBackbone58x87`` (conv5 32 -> maxpool 2 -> ELU -> conv3 64 -> ELU -> Linear 128 -> ELU -> Linear
    32 -> ELU output activation) with 2 input channels and a fixed 21 x 21 adaptive pool before the Linear."""

    def __init__(self, in_ch=2, out_dim=32, grid=FEAT_GRID):
        super().__init__()
        act = nn.ELU()
        self.image_compression = nn.Sequential(
            nn.Conv2d(in_ch, 32, kernel_size=5), nn.MaxPool2d(kernel_size=2, stride=2), act,
            nn.Conv2d(32, 64, kernel_size=3), act, AdaptivePoolMM(grid), nn.Flatten(),
            nn.Linear(64 * grid[0] * grid[1], 128), act, nn.Linear(128, out_dim))
        self.output_activation = nn.ELU()

    def forward(self, x):
        return self.output_activation(self.image_compression(x))


class ReconNet(nn.Module):
    """K images (B, K, 2, H, W) + proprio (B, P) -> (ring (B, 12 K_ring), scan (B, 108)) in the scaled target units.

    ``zero_depth``: the images are replaced by zeros (both channels) -- the zero-depth control, same parameters.

    ``feat_norm``: ``"none"`` (pre-fix) or ``"ln"`` -- a parameter-free LayerNorm (no affine) of each camera's
    32-d feature before the combination MLP. At init the per-camera features vary across samples with sd ~0.01 while
    the standardised proprio varies with sd ~1 (2026-10-27 pilot diagnosis), so the image pathway enters the MLP
    ~100x weaker than proprio; the LN puts both on the same scale. It adds no parameters and is stateless (same in
    train and eval, exact under micro-batching; the zero-depth net's constant feature is normalised the same way)."""

    FEAT_NORMS = ("none", "ln")

    def __init__(self, n_cams=4, num_prop=N_PROP, n_ring=N_RINGS * 113, n_scan=N_SCAN, latent=32, head=256,
                 zero_depth=False, feat_norm="none"):
        super().__init__()
        act = nn.ELU()
        if feat_norm not in self.FEAT_NORMS:
            raise ValueError(f"unknown feat_norm {feat_norm!r} ({self.FEAT_NORMS})")
        self.feat_norm = feat_norm
        self.n_cams, self.zero_depth = int(n_cams), bool(zero_depth)
        self.base_backbone = Backbone()
        self.combination_mlp = nn.Sequential(nn.Linear(32 * self.n_cams + num_prop, 128), act, nn.Linear(128, latent))
        self.head = nn.Sequential(nn.ELU(), nn.Linear(latent, head), nn.ELU(), nn.Linear(head, n_ring + n_scan))
        self.n_ring = int(n_ring)

    def forward(self, images, prop):
        b, k = images.shape[:2]
        if k != self.n_cams:
            raise ValueError(f"expected {self.n_cams} cameras, got {k}")
        if self.zero_depth:
            # every image is all-zero, so every camera's feature is the backbone of ONE zero image; computing it once
            # and broadcasting is the same function and (autograd sums over the expand) the same gradient
            z = self._norm(self.base_backbone(torch.zeros((1,) + tuple(images.shape[2:]), device=images.device,
                                                          dtype=images.dtype)))
            feats = z.expand(b * k, -1).reshape(b, -1)
        else:
            feats = self._norm(self.base_backbone(images.reshape(b * k, *images.shape[2:]))).reshape(b, -1)
        out = self.head(self.combination_mlp(torch.cat([feats, prop], -1)))
        return out[:, :self.n_ring], out[:, self.n_ring:]

    def _norm(self, f):
        return F.layer_norm(f, f.shape[-1:]) if self.feat_norm == "ln" else f


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


# ============================================================================================ splits
def split_of(row: str, episode: int) -> str:
    """'test' / 'val' / 'train' for one episode: a pure function of (row, episode id) -- the same for every rig."""
    h = hashlib.sha1(f"s81recon:{row}:{int(episode)}".encode()).digest()
    u = int.from_bytes(h[:8], "big") / 2.0 ** 64
    if u < TEST_FRAC:
        return "test"
    return "val" if (u - TEST_FRAC) / (1.0 - TEST_FRAC) < VAL_FRAC else "train"


# ============================================================================================ metrics + rule
def masked_abs_mean(pred, gt, axis=-1):
    """Mean |pred - gt| over the non-NaN gt entries along ``axis`` (NaN where a row has none)."""
    m = np.isfinite(gt)
    d = np.where(m, np.abs(pred - np.nan_to_num(gt)), 0.0)
    n = m.sum(axis)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, d.sum(axis) / np.maximum(n, 1), np.nan)


def per_episode(values: np.ndarray, rows: np.ndarray, eps: np.ndarray) -> dict:
    """{(row, episode): mean of the sample values} (NaN samples skipped)."""
    out = {}
    keys = np.array([f"{r}\t{int(e)}" for r, e in zip(rows, eps)])
    for k in np.unique(keys):
        v = values[keys == k]
        v = v[np.isfinite(v)]
        if len(v):
            r, e = k.split("\t")
            out[(r, int(e))] = float(v.mean())
    return out


def balanced_mean(ep_vals: dict, keys) -> float:
    """Row-balanced mean: the mean over rows of the per-row mean over ``keys``' episodes."""
    by = {}
    for k in keys:
        by.setdefault(k[0], []).append(ep_vals[k])
    return float(np.mean([np.mean(v) for v in by.values()]))


def bootstrap_ci(diff: dict, keys, n_boot=10000, seed=0, alpha=0.05):
    """Percentile CI of the row-balanced mean of ``diff`` over ``keys``, resampling episodes WITHIN each row."""
    rng = np.random.default_rng(seed)
    by = {}
    for k in keys:
        by.setdefault(k[0], []).append(diff[k])
    rows = sorted(by)
    stats = np.zeros(n_boot)
    for r in rows:
        v = np.asarray(by[r])
        idx = rng.integers(0, len(v), size=(n_boot, len(v)))
        stats += v[idx].mean(1)
    stats /= len(rows)
    return float(np.quantile(stats, alpha / 2)), float(np.quantile(stats, 1 - alpha / 2))


def compare(X: dict, Y: dict, *, rows=None, n_boot=10000, seed=0) -> dict:
    """The STOP-C rule (PLAN step 12, checklist 13), for nets X and Y given as ``{seed: {(row, episode): MAE}}``.

    * POOLING THE SEEDS: per held-out episode e, ``m_X(e)`` = the mean of X's per-episode MAE over X's seeds (same
      for Y); the paired difference is ``d(e) = m_Y(e) - m_X(e)`` (> 0: X reconstructs better).
    * STATISTIC: the ROW-BALANCED mean ``D`` of d over the common held-out episodes (each row weighs equally, so
      the flat rows' many episodes do not dilute the hazard rows); restricted to one row it is that row's mean.
    * CI: 95 % percentile bootstrap of D, resampling episodes within each row (10 000 draws, fixed seed).
    * SEED SPREAD of a net: ``spread_X = max_s A_X,s - min_s A_X,s`` where ``A_X,s`` is the same row-balanced mean
      of seed s's per-episode MAE over the same episodes (2 seeds: |A_1 - A_2|).
    * VERDICT (CONSERVATIVE -- the CI bound, not the point estimate, must clear the spread): X beats Y iff
      ``ci_lo > 0`` and ``ci_lo > max(spread_X, spread_Y)``; Y beats X iff ``ci_hi < 0`` and
      ``-ci_hi > max(spread_X, spread_Y)``; else no separation.
    """
    common = None
    for d in list(X.values()) + list(Y.values()):
        common = set(d) if common is None else common & set(d)
    keys = sorted(k for k in (common or set()) if rows is None or k[0] in rows)
    if not keys:
        return {"n_episodes": 0, "verdict": "no data"}
    mX = {k: float(np.mean([X[s][k] for s in X])) for k in keys}
    mY = {k: float(np.mean([Y[s][k] for s in Y])) for k in keys}
    diff = {k: mY[k] - mX[k] for k in keys}
    D = balanced_mean(diff, keys)
    lo, hi = bootstrap_ci(diff, keys, n_boot=n_boot, seed=seed)
    aX = {s: balanced_mean(X[s], keys) for s in X}
    aY = {s: balanced_mean(Y[s], keys) for s in Y}
    spX = max(aX.values()) - min(aX.values())
    spY = max(aY.values()) - min(aY.values())
    sp = max(spX, spY)
    if lo > 0 and lo > sp:
        verdict = "X"
    elif hi < 0 and -hi > sp:
        verdict = "Y"
    else:
        verdict = "none"
    return {"n_episodes": len(keys), "rows": sorted({k[0] for k in keys}), "D": D, "ci95": [lo, hi],
            "mae_X": balanced_mean(mX, keys), "mae_Y": balanced_mean(mY, keys), "seed_means_X": aX,
            "seed_means_Y": aY, "spread_X": spX, "spread_Y": spY, "verdict": verdict,
            "n_seeds_X": len(X), "n_seeds_Y": len(Y)}
