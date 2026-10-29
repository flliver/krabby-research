# SPDX-License-Identifier: BSD-3-Clause
"""Four-image symmetry augmentation for the omni task: L/R, fore-aft, and their product.

The omni robot travels in any world direction and faces any world heading, so BOTH body
mirror planes preserve the task -- unlike the forward task (travel along +x, only the
``y = 0`` plane) and the sideways task (travel along +y, only ``x = 0``). Applying both
gives the Klein four-group ``{I, M_y, M_x, M_x M_y}``; the fourth element is the elementwise
product of the other two and is the PROPER rotation ``R_z(pi)``.

What each image buys:

* ``M_y`` (y -> -y) swaps the tripod sets ({FL, MR, RL} <-> {FR, ML, RR}) -- it is the
  forward task's handedness constraint, the one the seed-basin search showed unconstrained
  training breaks at random.
* ``M_x`` (x -> -x) maps each tripod set onto ITSELF (FL<->RL, FR<->RR, mid legs fixed) and
  removes a permanent lead-ROW preference: pushing with the rear row vs pulling with the
  front row. For an omni gait that also ties forward travel to backward travel, which has no
  RSI seed and would otherwise be learned from scratch.
* ``M_x M_y = R_z(pi)`` ties every commanded direction to its opposite.

CONSTANTS ARE BORROWED, NOT RETYPED. The joint sign rules, leg swaps, scan axis and 3-vector
signs come from the two sibling modules (``crab_hex_mirror.py``, ``crab_hex_side_mirror.py``),
path-loaded exactly as the sideways module path-loads the forward one -- so a correction
there propagates here instead of silently diverging. Only the 17-dim proprio HEAD tables are
stated in this file, because the omni observation term redefines four of those slots.

HEAD LAYOUT (``CrabHexOmniParkourObservations``; only slots 5-10 differ from the forward
term's meanings)::

    0,1,2  wx, wy, wz          pseudo-vector  (w' = -M w)
    3,4    roll, pitch         pseudo-vector components
    5      cmd wz              yaw pseudo-scalar: flips under EITHER reflection
    6,7    facing error        yaw pseudo-scalar (x2)
    8,9    cmd vx_b, cmd vy_b  true vector     (v' = M v)
    10     ||cmd_xy||          scalar: invariant under both planes
    11,12  env_idx flags       scalars
    13,14  lin vx, lin vy      true vector
    15,16  clock sin/cos       -1 under M_y (tripod sets swap => schedule advanced by pi),
                               +1 under M_x (each set maps to itself)

THE FACING SLOTS DEPEND ON THE OBSERVATION'S ENCODING (2026-09-18, plan Part A2). The table
above is the ``raw`` encoding: slots 6/7 both carry the signed angle ``err = wrap(psi - yaw)``,
a yaw pseudo-scalar, hence -1 under BOTH reflections. Under ``facing_obs_encoding="sincos"``
the same two slots carry ``sin(err)`` and ``cos(err)``, and the derivation runs:

1. The raw literals say ``err -> -err`` under EITHER plane (-1 at slots 6 and 7 in both
   tables) -- read that off the shipped tables, do not re-derive it from a mental picture.
2. It is true because a reflection maps a world heading ``theta`` to ``-theta`` (``M_y``) or
   to ``pi - theta`` (``M_x``), and a DIFFERENCE of two headings negates either way:
   ``(pi - psi) - (pi - yaw) = -(psi - yaw)``.
3. ``sin`` is ODD: ``sin(-err) = -sin(err)``, so slot 6 keeps **-1 in both tables** -- the
   same literal as ``raw``.
4. ``cos`` is EVEN: ``cos(-err) = +cos(err)``, so slot 7 becomes **+1 in both tables**. That
   single entry is the whole difference between the two encodings.
5. ``R_z(pi) = M_x M_y`` maps ``err -> err`` (both headings rotate together), so slots 6 and 7
   are both +1 there -- and indeed the elementwise product gives ``(-1)(-1) = +1`` at slot 6
   and ``(+1)(+1) = +1`` at slot 7, the same value ``raw``'s product already had.

:func:`head_signs` returns the triple for an encoding; :func:`build_mirrors` resolves which
one this env asked for from the observation term's own params (:func:`_facing_obs_encoding`)
and REFUSES to guess -- a mirror that silently assumed ``raw`` under a ``sincos`` head would
teach the policy that its cosine channel flips sign under a reflection it does not flip
under, which is invisible in every training curve.

Numerically ``HEAD_SIGNS_LR`` coincides with the forward table and ``HEAD_SIGNS_FA`` differs
from the sideways table at slot 8 alone -- see ``tests/unit/test_crab_hex_omni_mirror.py``,
which pins both difference sets. The coincidences are NOT accidents to rely on: the forward
head's slots 5, 8 and 9 are structurally zero (``0 * delta_yaw``, ``0 * commands[:, 0:2]``),
so their signs there were free; here all three carry live numbers and the values above are
derived from the frame rules, not inherited.

THE SCANNER MUST BE CENTRED. ``M_x`` flips the ray index ``ix`` and ``M_y`` flips ``iy``;
both are symmetries of the grid only if the scanner's body-frame offset lies IN the plane.
The forward scanner sits 0.6 m ahead (``pos=(0.6, 0.0, 20.0)``), which the fore-aft plane
does not contain -- hence the omni scene's ``pos=(0.0, 0.0, 20.0)``
(:data:`REQUIRED_SCANNER_OFFSET_XY`, plan D7).

OPTIONAL HEAD EXTENSIONS (motion-quality campaign 2026-09-22, DEFAULT OFF). The observation term
may append up to two blocks after slot 16 (``crab_hex_omni_observations``): the STAND bit
(``params["stand_obs"]``, 1 dim) and the low-passed rod-length command (``params["lpf_obs"]``,
12 dims: hip x6 | knee x6 in the action term's leg order). :func:`extend_head` grows both head
tables to match: the stand bit is a scalar (+1 under both planes); each rod channel is a physical
rod LENGTH, frame-free, so it is +1 too and is only PERMUTED with the plane's leg swap (the
``head_perm`` the forward ``CrabHexMirror`` accepts). :func:`build_mirrors` reads both flags off the
observation term's own params -- the same contract as the facing encoding -- so the mirror and the
observation can never disagree on the width.

THE STAND BIT IN THE CLOCK COLUMN (omni phase-2 stage p2r, 2026-10-09; DEFAULT OFF). Under
``params["stand_bit_clock"]`` (``KRABBY_OMNI_STAND_OBS=clock``) head slot 15 -- the clock sine, whose
L/R sign is -1 -- carries the stand bit instead, a scalar: :func:`extend_head` sets slot 15 to +1 in
BOTH plane tables (the fore-aft table already has +1 there). Slot 16 keeps its signs (it reads 0).

ENTRY POINT. ``crab_hex_omni_symmetry_augmentation`` is the rsl-rl ``data_augmentation_func``
(``PPOWithExtractor``): ``f(obs, actions, env, obs_type) -> (obs_aug, act_aug)`` where each
output is ``cat([x, M_y x, M_x x, M_x M_y x])`` along the batch dim. The fork derives
``num_aug`` from ``obs.shape[0] / original_batch_size`` (4 here) and pairs obs and action
rows POSITIONALLY -- ``mse(mean_actions[B:], augmented_action_means[B:])`` -- so the two
outputs must list the images in the same order. Either input may be None; an actions-only
call requires a previous obs call on the same env (the maps are sized from the live obs dim).

A SECOND, FORE-AFT-ONLY ENTRY POINT (side-speed-bisection plan step 1a, 2026-09-28, DEFAULT
OFF). ``crab_hex_omni_symmetry_augmentation_fa`` returns ``cat([x, M_x x])`` -- rows 0 and 2
of the four-image function above, dropping the two L/R images (``M_y``, ``M_x M_y``).
Selected by ``KRABBY_OMNI_MIRROR_IMAGES=fa`` (``rsl_rl_ppo_cfg._repoint_symmetry``). WHY: the
omni sampler can be +y-only (``DIR_BAND`` pinned to lateral), but the shipped four-image
mirror's ``M_y`` and ``R_z(pi)`` images still map every +y state onto a -y-COMMAND state and
train the -y branch through the shared weights (the scoping workflow's finding: 1b, a
+y-only-sampled fork, was never actually one-direction). The fore-aft-only mirror is the
first genuinely one-direction omni run: it keeps the ``M_x`` image (which ties forward travel
to backward travel and removes the lead-row preference) and drops both images that touch the
handedness the sampler is trying not to train.

OBSERVATION LAYOUT v2 (construction-site teacher DESIGN §4.7, 2026-10-28; DEFAULT OFF). When the observation
term's params carry ``obs_layout = "v2"`` (``KRABBY_OMNI_OBS_LAYOUT=v2``), :func:`build_mirrors` returns two
:class:`OmniMirrorV2` maps over the 1924 columns of ``config/crab_hex/obs_layout.py`` instead -- dispatched BEFORE
``_fwd._resolve_layout``, which infers a history length from the v1 widths and cannot parse 1924. Every per-step,
priv_explicit and priv_latent rule is the shipped one, read off a ``_fwd.CrabHexMirror`` built with a 1-ray scan and
no history (so the head tables and the joint / action / contact rules cannot diverge); the v2-only blocks are:
the 23 x 31 scan (``build_scan_permutation``; exact, the v2 grid is symmetric about both planes), the six 5 x 5
foot patches (``M_y``: ``out[f, i, j] = in[LR(f), i, 4 - j]``; ``M_x``: ``out[f, i, j] = in[FA(f), 4 - i, j]``;
signs +1), and the reserved channels (per-foot mu_eff and both soil blocks permuted by the plane's leg swap,
payload and delay invariant). Without the param, everything above is today's code, byte for byte.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch

_TASKS_DIR = Path(__file__).resolve().parents[2]
_FWD_MODULE_NAME = "crab_hex_mirror__forward"
_FWD_MIRROR_PY = _TASKS_DIR / "crab_hex_forward_task" / "mdp" / "crab_hex_mirror.py"
_SIDE_MODULE_NAME = "crab_hex_side_mirror__foreaft"
_SIDE_MIRROR_PY = _TASKS_DIR / "crab_hex_sideways_task" / "mdp" / "crab_hex_side_mirror.py"


def _load_by_path(path: Path, name: str):
    """Load a module by file path under ``name`` (never through ``parkour_tasks.*``)."""
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:  # pragma: no cover - unreachable for a real file
        raise ImportError(f"cannot load {name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_once(path: Path, name: str):
    mod = sys.modules.get(name)
    return mod if mod is not None else _load_by_path(path, name)


#: The forward (L/R) mirror module: ``CrabHexMirror``, ``_resolve_layout``, the L/R constants.
_fwd = _load_once(_FWD_MIRROR_PY, _FWD_MODULE_NAME)
#: The sideways (fore-aft) mirror module: the ``x = 0`` plane's joint/leg/vec3 constants.
_side = _load_once(_SIDE_MIRROR_PY, _SIDE_MODULE_NAME)
#: The observation-layout module (pure; ``omni_knobs``' module name, so one object per process): the v2 column map.
_OBS_LAYOUT_NAME = "crab_hex_omni_obs_layout"
_OBS_LAYOUT_PY = _TASKS_DIR / "crab_hex_omni_task" / "config" / "crab_hex" / "obs_layout.py"
_ol = _load_once(_OBS_LAYOUT_PY, _OBS_LAYOUT_NAME)


# ------------------------------------------------------------------------- the two planes
#: ``M_y``: y -> -y. Same table as the forward task's (the omni head's live slots 5/8/9/10
#: happen to want the signs the forward head's dead slots carried); derived, not inherited.
HEAD_SIGNS_LR = [-1.0, 1.0, -1.0, -1.0, 1.0, -1.0, -1.0, -1.0, 1.0, -1.0, 1.0, 1.0, 1.0,
                 1.0, -1.0, -1.0, -1.0]

#: ``M_x``: x -> -x. The sideways table with slot 8 flipped: there it was a dead zero, here
#: it is the x component of the body-frame velocity command and must negate.
HEAD_SIGNS_FA = [1.0, -1.0, -1.0, 1.0, -1.0, -1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0,
                 -1.0, 1.0, 1.0, 1.0]

N_HEAD = len(HEAD_SIGNS_LR)

#: The composed image ``M_x M_y = R_z(pi)``: elementwise product of the two tables.
#: (Documentary -- the augmentation applies the two maps in sequence rather than this.)
#: Like the two above, this is the ``raw`` encoding's table; :func:`head_signs` returns the
#: per-encoding triple. It happens to be encoding-INDEPENDENT (slot 7 is +1 either way,
#: because the two tables' entries flip together), which is the derivation's own check.
HEAD_SIGNS_ROT_Z_PI = [a * b for a, b in zip(HEAD_SIGNS_LR, HEAD_SIGNS_FA)]

#: L/R plane constants -- the forward module's, verbatim.
LEG_SWAP_LR = _fwd._LEG_SWAP
JOINT_SIGN_RULES_LR = _fwd._JOINT_SIGN_RULES
SCAN_AXIS_LR = "y"
VEC3_SIGNS_LR = (1.0, -1.0, 1.0)

#: Fore-aft plane constants -- the sideways module's, verbatim (knee +1: the pitch axes lie
#: along the plane normal and the F/R rows carry no relative USD flip).
LEG_SWAP_FA = _side.LEG_SWAP
JOINT_SIGN_RULES_FA = _side.JOINT_SIGN_RULES
SCAN_AXIS_FA = "x"
VEC3_SIGNS_FA = _side.VEC3_SIGNS

#: Body-frame xy the height scanner's offset MUST have for both flips to be symmetries.
REQUIRED_SCANNER_OFFSET_XY = (0.0, 0.0)

#: The four images, in the order both outputs list them.
IMAGE_NAMES = ("identity", "M_y", "M_x", "M_x M_y")

#: The two facing-error head slots, and the encodings :func:`head_signs` knows.
FACING_SIN_SLOT = 6
FACING_COS_SLOT = 7
FACING_OBS_ENCODINGS = ("raw", "sincos", "none")

#: The observation term the encoding is read off, as the omni env cfg declares it.
OBS_GROUP_ATTR = "policy"
OBS_TERM_ATTR = "extreme_parkour_observations"
OBS_ENCODING_PARAM = "facing_obs_encoding"
#: The two optional head-extension params and their widths (``crab_hex_omni_observations``).
OBS_STAND_PARAM = "stand_obs"
OBS_LPF_PARAM = "lpf_obs"
#: The p2r stand bit in the hidden clock column (``crab_hex_omni_observations``), and that column.
OBS_STAND_CLOCK_PARAM = "stand_bit_clock"
STAND_BIT_CLOCK_SLOT = 15
STAND_OBS_DIM = 1
LPF_OBS_DIM = 12


def head_signs(encoding: str = "raw") -> tuple[list, list, list]:
    """``(lr, fa, rot_z_pi)`` head sign tables for a facing-error ``encoding``.

    ``"raw"`` returns copies of the module constants verbatim, and so does ``"none"`` (body-frame
    command mode, 2026-10-15: slots 6-7 are exact zeros, so any sign maps them to zero -- the
    tables are left UNCHANGED rather than re-derived for a channel that carries nothing). ``"sincos"`` returns copies
    with slot 7 (``cos(err)``, an EVEN function of a quantity both reflections negate) flipped
    to +1 in BOTH plane tables; slot 6 (``sin(err)``, odd) keeps the raw -1. The composed
    table is recomputed as the elementwise product in both cases, so it is +1 at slot 7 either
    way -- see the module docstring's five-step derivation.

    Raises:
        ValueError: for any other spelling. The mirror must never fall back to a default: the
            wrong table is a silent, plausible-looking training corruption.
    """
    # ``None`` is refused BY TYPE: since ``"none"`` became a spelling (2026-10-15), ``str(None)``
    # would otherwise lower-case into it and a missing encoding would pick a table.
    token = None if encoding is None else str(encoding).strip().lower()
    if token not in FACING_OBS_ENCODINGS:
        raise ValueError(
            f"crab_hex_omni_mirror.head_signs: unknown facing observation encoding "
            f"{encoding!r}; expected one of {FACING_OBS_ENCODINGS}."
        )
    lr = list(HEAD_SIGNS_LR)
    fa = list(HEAD_SIGNS_FA)
    if token == "sincos":
        lr[FACING_COS_SLOT] = 1.0
        fa[FACING_COS_SLOT] = 1.0
    return lr, fa, [a * b for a, b in zip(lr, fa)]


def extend_head(
    lr_signs: list,
    fa_signs: list,
    *,
    stand_obs: bool = False,
    lpf_obs: bool = False,
    rod_leg_names: list[str] | None = None,
    stand_bit_clock: bool = False,
) -> tuple[list, list, list | None, list | None]:
    """Grow the two 17-slot head tables by the optional extensions.

    Returns ``(lr_signs, fa_signs, lr_perm, fa_perm)``; the perms are ``None`` (identity) when no
    rod block is present, so a head without extensions builds exactly the shipped mirror.
    ``rod_leg_names``: the six leg-ordered names (e.g. ``"FL_Hip_Femur_RevoluteJoint"``) the rod
    block is laid out in -- the hip and knee halves share this leg order. ``stand_bit_clock`` (p2r,
    width unchanged): slot :data:`STAND_BIT_CLOCK_SLOT` carries the stand bit, a scalar, so it is +1
    in both tables.
    """
    lr = list(lr_signs)
    fa = list(fa_signs)
    if stand_bit_clock:
        lr[STAND_BIT_CLOCK_SLOT] = 1.0
        fa[STAND_BIT_CLOCK_SLOT] = 1.0
    lr_perm: list[int] | None = None
    fa_perm: list[int] | None = None
    if stand_obs:
        lr.append(1.0)
        fa.append(1.0)
    if lpf_obs:
        if rod_leg_names is None or len(rod_leg_names) * 2 != LPF_OBS_DIM:
            raise ValueError(f"lpf_obs needs the 6 leg-ordered rod names, got {rod_leg_names!r}")
        base = len(lr)
        lr_perm = list(range(base))
        fa_perm = list(range(base))
        leg_lr = _fwd.build_name_permutation(list(rod_leg_names), LEG_SWAP_LR)
        leg_fa = _fwd.build_name_permutation(list(rod_leg_names), LEG_SWAP_FA)
        n = len(rod_leg_names)
        for half in range(2):                     # hip block, then knee block
            off = base + half * n
            lr_perm.extend(off + p for p in leg_lr)
            fa_perm.extend(off + p for p in leg_fa)
        lr.extend([1.0] * LPF_OBS_DIM)
        fa.extend([1.0] * LPF_OBS_DIM)
    return lr, fa, lr_perm, fa_perm


def _obs_params(env) -> dict:
    """The omni observation term's params dict (``{}`` if the path exists but holds none)."""
    uenv = getattr(env, "unwrapped", env)
    cfg = getattr(uenv, "cfg", None)
    group = getattr(getattr(cfg, "observations", None), OBS_GROUP_ATTR, None)
    term = getattr(group, OBS_TERM_ATTR, None)
    params = getattr(term, "params", None)
    return params if isinstance(params, dict) else {}


def _rod_leg_names(env) -> list[str]:
    """The pitch joint names in the order the action term lays out its rod state."""
    uenv = getattr(env, "unwrapped", env)
    term = uenv.action_manager.get_term("joint_pos")
    names = list(uenv.scene["robot"].joint_names)
    return [names[i] for i in term._pitch_joint_ids]


def _facing_obs_encoding(env) -> str:
    """The facing encoding this env's OBSERVATION TERM declares, or a named ``ValueError``.

    ``env.cfg.observations.policy.extreme_parkour_observations.params["facing_obs_encoding"]``,
    defaulting to ``"raw"`` only when the params dict is genuinely reachable and simply does
    not carry the key (an older cfg, or a hand-built term) -- never when the path itself
    cannot be walked. A mirror built against the wrong encoding flips the sign of a channel
    that does not flip, which no training curve shows; so an unresolvable cfg is a refusal,
    not a default.
    """
    uenv = getattr(env, "unwrapped", env)
    cfg = getattr(uenv, "cfg", None)
    group = getattr(getattr(cfg, "observations", None), OBS_GROUP_ATTR, None)
    term = getattr(group, OBS_TERM_ATTR, None)
    params = getattr(term, "params", None)
    if not isinstance(params, dict):
        raise ValueError(
            "crab_hex_omni_mirror: cannot resolve "
            f"env.cfg.observations.{OBS_GROUP_ATTR}.{OBS_TERM_ATTR}.params on "
            f"{type(uenv).__name__}, so the facing-error encoding the head was built with is "
            "unknown and the mirror sign tables cannot be chosen. (Refusing rather than "
            f"assuming {FACING_OBS_ENCODINGS[0]!r}: under 'sincos' slot "
            f"{FACING_COS_SLOT} does NOT flip under either reflection, and a mirror that got "
            "that wrong would train a symmetry the observation does not have.)"
        )
    return str(params.get(OBS_ENCODING_PARAM, FACING_OBS_ENCODINGS[0])).strip().lower()


def build_mirrors(env, obs_dim: int) -> tuple[object, object]:
    """``(lr, fa)`` -- the two ``CrabHexMirror`` maps for this env's resolved layout.

    One ``_resolve_layout`` call feeds both: the name lists, scan grid and history length
    are properties of the observation, not of the mirror plane. The head sign tables come from
    :func:`head_signs` at the encoding :func:`_facing_obs_encoding` reads off the env's own
    observation term -- the mirror and the observation are two halves of one contract.
    """
    lr_signs, fa_signs, _ = head_signs(_facing_obs_encoding(env))
    params = _obs_params(env)
    stand_obs = bool(params.get(OBS_STAND_PARAM, False))
    lpf_obs = bool(params.get(OBS_LPF_PARAM, False))
    lr_signs, fa_signs, lr_perm, fa_perm = extend_head(
        lr_signs, fa_signs, stand_obs=stand_obs, lpf_obs=lpf_obs,
        rod_leg_names=_rod_leg_names(env) if lpf_obs else None,
        stand_bit_clock=bool(params.get(OBS_STAND_CLOCK_PARAM, False)),
    )
    # NOTE(site teacher DESIGN §4.7 B4, 2026-10-28): layout v2 dispatches HERE, before _resolve_layout (which
    # cannot parse the 1924 width); absent / v1 is today's path below, byte for byte.
    if str(params.get(OBS_LAYOUT_PARAM, "v1")).strip().lower() == "v2":
        if lr_perm is not None or fa_perm is not None or len(lr_signs) != N_HEAD:
            raise ValueError("crab_hex_omni_mirror: observation layout v2 refuses the head extensions "
                             "(stand_obs / lpf_obs; DESIGN §4.2)")
        return build_v2_mirrors(_v2_names(env), lr_signs, fa_signs)
    layout = _fwd._resolve_layout(env, obs_dim, n_head=len(lr_signs))
    lr = _fwd.CrabHexMirror(
        **layout,
        head_perm=lr_perm,
        head_signs=lr_signs,
        joint_sign_rules=JOINT_SIGN_RULES_LR,
        leg_swap=LEG_SWAP_LR,
        scan_axis=SCAN_AXIS_LR,
        vec3_signs=VEC3_SIGNS_LR,
    )
    fa = _fwd.CrabHexMirror(
        **layout,
        head_perm=fa_perm,
        head_signs=fa_signs,
        joint_sign_rules=JOINT_SIGN_RULES_FA,
        leg_swap=LEG_SWAP_FA,
        scan_axis=SCAN_AXIS_FA,
        vec3_signs=VEC3_SIGNS_FA,
    )
    return lr, fa


# ------------------------------------------------------------------------ observation layout v2 (2026-10-28)
#: The observation-term param that selects the layout (``obs_layout.OBS_LAYOUT_PARAM``).
OBS_LAYOUT_PARAM = "obs_layout"
#: The per-foot reserved blocks (FEET order, permuted by the plane's leg swap); payload and delay are invariant.
V2_PER_FOOT_RESERVED = ("mu_eff", "soil_sinkage", "soil_stiffness")


class OmniMirrorV2:
    """One plane's mirror over the v2 observation: ``out = x[..., perm] * sign`` (DESIGN §4.7).

    Duck-types ``_fwd.CrabHexMirror`` in full: ``obs_dim``, ``n_prop``, ``obs_perm``, ``obs_sign``, ``act_perm``,
    ``act_sign`` (device tensors) and ``mirror_obs`` / ``mirror_actions`` -- what the symmetry augmentation and the
    harness's ``--canon`` path read.
    """

    def __init__(self, perm, sign, act_perm, act_sign, obs_dim: int = 1924, *, n_prop: int = 89,
                 device: torch.device | str = "cpu"):
        if len(perm) != obs_dim or len(sign) != obs_dim:
            raise ValueError(f"OmniMirrorV2: perm / sign length {len(perm)} / {len(sign)} != obs_dim {obs_dim}")
        if sorted(perm) != list(range(obs_dim)):
            raise ValueError("OmniMirrorV2: perm is not a permutation of the observation columns")
        self.n_prop = int(n_prop)
        self.obs_dim = int(obs_dim)
        self.obs_perm = torch.tensor(list(perm), dtype=torch.long, device=device)
        self.obs_sign = torch.tensor(list(sign), dtype=torch.float32, device=device)
        self.act_perm = torch.as_tensor(act_perm, dtype=torch.long, device=device).clone()
        self.act_sign = torch.as_tensor(act_sign, dtype=torch.float32, device=device).clone()

    def mirror_obs(self, obs: torch.Tensor) -> torch.Tensor:
        if obs.shape[-1] != self.obs_dim:
            raise ValueError(f"obs dim {obs.shape[-1]} != expected {self.obs_dim}")
        return obs[..., self.obs_perm] * self.obs_sign

    def mirror_actions(self, actions: torch.Tensor) -> torch.Tensor:
        return actions[..., self.act_perm] * self.act_sign


def _v2_names(env) -> dict:
    """The name kwargs ``_resolve_layout`` would build (same expressions), without its v1 width inference.

    Also checks the live scanner carries the v2 grid (``obs_layout.SCAN["v2"]``): the scan permutation below is
    built for 23 x 31 ``xy`` rays, and a v1 scanner under a v2 param would mirror the wrong grid silently.
    """
    uenv = getattr(env, "unwrapped", env)
    robot = uenv.scene["robot"]
    action_term = uenv.action_manager.get_term("joint_pos")
    action_names = list(getattr(action_term, "_joint_names", None) or action_term.joint_names)
    sensor = uenv.scene.sensors["contact_forces"]
    pat = uenv.scene.sensors["height_scanner"].cfg.pattern_cfg
    want = _ol.SCAN["v2"]
    if (abs(float(pat.resolution) - want["resolution"]) > 1e-9
            or any(abs(float(a) - b) > 1e-9 for a, b in zip(pat.size, want["size"]))
            or getattr(pat, "ordering", "xy") != "xy"):
        raise ValueError(f"crab_hex_omni_mirror: obs_layout v2 needs the v2 scan grid {want}, the scanner has "
                         f"resolution {pat.resolution}, size {list(pat.size)}, ordering {getattr(pat, 'ordering', 'xy')}")
    return dict(
        joint_names=list(robot.joint_names),
        action_joint_names=action_names,
        contact_body_names=[n for n in sensor.body_names if n.endswith("_Footpad")],
        device=uenv.device,
    )


def _v2_plane(names: dict, head: list, *, joint_sign_rules, leg_swap, scan_axis: str, vec3_signs) -> OmniMirrorV2:
    """One plane's :class:`OmniMirrorV2` from the shipped per-step / priv rules plus the v2-only blocks."""
    # The shipped maps: a CrabHexMirror over prop | 1 scan ray | priv (9 + 53) with no history (obs_dim 152):
    # obs_perm[:89] is the step map and obs_perm[90:152] - 90 the 62-column priv map in local indices.
    base = _fwd.CrabHexMirror(
        **{k: v for k, v in names.items() if k != "device"},
        scan_nx=1, scan_ny=1, scan_ordering="xy", history_length=0, device="cpu",
        head_signs=list(head), joint_sign_rules=joint_sign_rules, leg_swap=leg_swap, scan_axis=scan_axis,
        vec3_signs=vec3_signs,
    )
    n_prop = _ol.N_PROP
    sl = _ol.block_slices("v2")
    n_priv = (sl["priv_explicit"].stop - sl["priv_explicit"].start) + (sl["priv_latent"].stop - sl["priv_latent"].start)
    if base.n_prop != n_prop or base.obs_dim != n_prop + 1 + n_priv:
        raise ValueError(f"crab_hex_omni_mirror v2: the shipped step map is {base.n_prop} wide (obs_dim "
                         f"{base.obs_dim}); layout v2 needs {n_prop} (obs_dim {n_prop + 1 + n_priv})")
    bp, bs = base.obs_perm.tolist(), base.obs_sign.tolist()
    step_perm, step_sign = bp[:n_prop], bs[:n_prop]
    priv_perm = [p - (n_prop + 1) for p in bp[n_prop + 1:]]
    priv_sign = bs[n_prop + 1:]

    width = _ol.total_width("v2")
    perm, sign = list(range(width)), [1.0] * width

    def put(dst0: int, src0: int, local_perm, local_sign=None) -> None:
        for k, p in enumerate(local_perm):
            perm[dst0 + k] = src0 + p
            sign[dst0 + k] = 1.0 if local_sign is None else float(local_sign[k])

    put(0, 0, step_perm, step_sign)
    grid = _ol.SCAN["v2"]
    s0 = sl["scan"].start
    put(s0, s0, _fwd.build_scan_permutation(grid["nx"], grid["ny"], "xy", scan_axis))
    feet = list(_ol.FEET)
    foot_perm = [feet.index(leg_swap[f]) for f in feet]
    n = _ol.PATCH_N
    patch = []
    for f in range(len(feet)):
        for i in range(n):
            for j in range(n):
                si, sj = (i, n - 1 - j) if scan_axis == "y" else (n - 1 - i, j)
                patch.append(foot_perm[f] * n * n + si * n + sj)
    put(sl["foot_patches"].start, sl["foot_patches"].start, patch)
    put(sl["priv_explicit"].start, sl["priv_explicit"].start, priv_perm, priv_sign)
    r = sl["reserved"].start
    for name, w in _ol.RESERVED_V2:
        if name in V2_PER_FOOT_RESERVED:
            assert w == len(feet), (name, w)
            put(r, r, foot_perm)
        else:
            put(r, r, list(range(w)))
        r += w
    assert r == sl["reserved"].stop
    h0 = sl["history"].start
    for t in range(_ol.OBS_HISTORY_FRAMES):
        put(h0 + t * n_prop, h0 + t * n_prop, step_perm, step_sign)
    return OmniMirrorV2(perm, sign, base.act_perm.tolist(), base.act_sign.tolist(), obs_dim=width, n_prop=n_prop,
                        device=names.get("device", "cpu"))


def build_v2_mirrors(names: dict, lr_signs: list, fa_signs: list) -> tuple[OmniMirrorV2, OmniMirrorV2]:
    """``(lr, fa)`` over observation layout v2 from resolved ``names`` (``joint_names``, ``action_joint_names``,
    ``contact_body_names``, ``device``) and the two 17-slot head tables (:func:`head_signs`)."""
    lr = _v2_plane(names, lr_signs, joint_sign_rules=JOINT_SIGN_RULES_LR, leg_swap=LEG_SWAP_LR,
                   scan_axis=SCAN_AXIS_LR, vec3_signs=VEC3_SIGNS_LR)
    fa = _v2_plane(names, fa_signs, joint_sign_rules=JOINT_SIGN_RULES_FA, leg_swap=LEG_SWAP_FA,
                   scan_axis=SCAN_AXIS_FA, vec3_signs=VEC3_SIGNS_FA)
    return lr, fa


#: Own cache (each sibling module keeps its own): one pair of mirrors per env instance.
_CACHE: dict[int, tuple] = {}


def _get_mirrors(env, obs_dim: int) -> tuple:
    key = id(env)
    if key not in _CACHE:
        _CACHE[key] = build_mirrors(env, obs_dim)
    return _CACHE[key]


def four_images_obs(obs: torch.Tensor, lr, fa) -> torch.Tensor:
    """``cat([x, M_y x, M_x x, M_x M_y x])`` along the batch dim."""
    m_y = lr.mirror_obs(obs)
    m_x = fa.mirror_obs(obs)
    m_xy = fa.mirror_obs(m_y)
    return torch.cat([obs, m_y, m_x, m_xy], dim=0)


def four_images_actions(actions: torch.Tensor, lr, fa) -> torch.Tensor:
    """``cat([a, M_y a, M_x a, M_x M_y a])`` -- the SAME image order as the obs."""
    m_y = lr.mirror_actions(actions)
    m_x = fa.mirror_actions(actions)
    m_xy = fa.mirror_actions(m_y)
    return torch.cat([actions, m_y, m_x, m_xy], dim=0)


def crab_hex_omni_symmetry_augmentation(obs=None, actions=None, env=None, obs_type="policy"):
    """rsl-rl symmetry entry point: four images of obs and/or actions, same order."""
    if obs is None and id(env) not in _CACHE:
        raise RuntimeError(
            "the symmetry augmentation entry point must see an obs batch before an "
            "actions-only call (the mirrors are sized from the live obs dim)"
        )
    lr, fa = _get_mirrors(env, obs.shape[-1] if obs is not None else 0)
    obs_out = None
    act_out = None
    if obs is not None:
        if obs.shape[-1] != lr.obs_dim:
            raise ValueError(
                f"symmetry augmentation: {obs_type} obs dim {obs.shape[-1]} != policy dim "
                f"{lr.obs_dim}; extend the map before using a distinct critic space"
            )
        obs_out = four_images_obs(obs, lr, fa)
    if actions is not None:
        act_out = four_images_actions(actions, lr, fa)
    return obs_out, act_out


def two_images_obs(obs: torch.Tensor, fa) -> torch.Tensor:
    """``cat([x, M_x x])`` along the batch dim -- rows 0 and 2 of :func:`four_images_obs`."""
    m_x = fa.mirror_obs(obs)
    return torch.cat([obs, m_x], dim=0)


def two_images_actions(actions: torch.Tensor, fa) -> torch.Tensor:
    """``cat([a, M_x a])`` -- the SAME image order as :func:`two_images_obs`."""
    m_x = fa.mirror_actions(actions)
    return torch.cat([actions, m_x], dim=0)


def crab_hex_omni_symmetry_augmentation_fa(obs=None, actions=None, env=None, obs_type="policy"):
    """rsl-rl symmetry entry point, fore-aft-only: ``cat([x, M_x x])`` of obs and/or actions.

    ``KRABBY_OMNI_MIRROR_IMAGES=fa`` selects this (``rsl_rl_ppo_cfg._repoint_symmetry``) in
    place of :func:`crab_hex_omni_symmetry_augmentation`. Reuses the SAME ``build_mirrors`` /
    ``_get_mirrors`` cache -- both the ``lr`` and ``fa`` maps are built exactly as they are for
    the four-image entry point, and this one simply drops ``lr`` on the floor -- so a run that
    switches between the two entry points mid-campaign never sees a different head-sign
    derivation, only a different image count. See the module docstring's "SECOND, FORE-AFT-ONLY
    ENTRY POINT" note for why this exists.
    """
    if obs is None and id(env) not in _CACHE:
        raise RuntimeError(
            "the symmetry augmentation entry point must see an obs batch before an "
            "actions-only call (the mirrors are sized from the live obs dim)"
        )
    _lr, fa = _get_mirrors(env, obs.shape[-1] if obs is not None else 0)
    obs_out = None
    act_out = None
    if obs is not None:
        if obs.shape[-1] != fa.obs_dim:
            raise ValueError(
                f"symmetry augmentation: {obs_type} obs dim {obs.shape[-1]} != policy dim "
                f"{fa.obs_dim}; extend the map before using a distinct critic space"
            )
        obs_out = two_images_obs(obs, fa)
    if actions is not None:
        act_out = two_images_actions(actions, fa)
    return obs_out, act_out
