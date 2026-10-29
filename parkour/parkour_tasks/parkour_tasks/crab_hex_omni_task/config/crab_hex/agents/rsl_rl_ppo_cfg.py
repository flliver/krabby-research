# SPDX-License-Identifier: BSD-3-Clause
"""RSL-RL runner cfgs for the omnidirectional task.

Two deltas against the forward runners, and nothing else (same optimizer, same networks, same
schedules -- the campaign changes the command space, not the policy):

1. ``experiment_name`` -> ``crab_hex_omni_{flat_walk,teacher}``, so the omni runs land in
   their own ``parkour/logs/rsl_rl/`` trees and never resume a forward or sideways head by
   accident.
2. the mirror-symmetry loss is re-pointed at the **four-image** omni mirror (L/R x fore-aft =
   R_z(pi)). The forward flat-walk runner arms symmetry unconditionally
   (``_apply_flat_walk_symmetry``, coef ``KRABBY_SYM_LOSS_COEF``, default 0.5) and the forward
   teacher runner arms it under the phase modes 2a/2b/2c -- always true under an omni preset.
   Both runners below let the forward chain build the cfg and then swap only
   ``data_augmentation_func``, so a ``KRABBY_SYM_LOSS_COEF=0`` ablation (symmetry_cfg left
   None) still behaves exactly as it does forward.

The omni plans were teacher-only. The Task 4 pipeline (step 4 / M1b, 2026-10-16) adds the depth-student
runner at the end of this module (:class:`CrabHexOmniStudentPPORunnerCfg`); the two runners above are
unchanged.

A THIRD, DEFAULT-OFF delta (motion-quality plan step 2, 2026-09-22): the three runner-side
exploration knobs -- ``KRABBY_ACTION_STD_MAX`` (``policy.action_std_max``),
``KRABBY_ACTION_STD_RESET`` (``policy.action_std_reset``) and ``KRABBY_ENTROPY_COEF``
(``algorithm.entropy_coef``) -- via ``motion_knobs.apply_exploration_knobs``. Unset, each writes
nothing, so the runner cfg (and ``params/agent.yaml``) is unchanged; set, the effective value is
on the cfg ``train.py`` dumps, which is where the campaign ladder's agent-side audit reads it.

A FOURTH, DEFAULT-OFF delta (side-speed-bisection plan step 1a, 2026-09-28):
``KRABBY_OMNI_MIRROR_IMAGES=fa`` re-points an already-armed symmetry loss's
``data_augmentation_func`` at the fore-aft-only, two-image mirror
(``crab_hex_omni_mirror.crab_hex_omni_symmetry_augmentation_fa``) instead of the shipped
four-image one. Unset, ``_repoint_symmetry`` writes the same ``OMNI_MIRROR`` path it always
has, so every existing run is byte-identical.

A FIFTH, DEFAULT-OFF delta (PPO-construction plan step 2, 2026-10-01): the PPO-construction knobs --
``KRABBY_ACTION_BOUND_LOSS`` / ``_BOUND_RAMP`` / ``_BOUND``, ``KRABBY_STD_PARAM``,
``KRABBY_INIT_STD``, ``KRABBY_PPO_SCHEDULE`` / ``_LR`` / ``_DESIRED_KL`` / ``_KL_STOP`` /
``_HIST_LR`` / ``_HAND_DIAG`` -- through the SAME ``apply_exploration_knobs`` call below (so both
runners apply them). Unset, each writes nothing; set, each prints ``[KNOB] <NAME>=<value> consumed``
and lands on the dumped cfg, and the runner refuses any algorithm / policy key its classes do not
accept, so none can be dropped silently.

Neither forward RL runner's ``__post_init__`` calls its own ``super()``:
``super().__post_init__()`` from the classes below therefore lands on the forward body and
runs exactly it, once.

A SIXTH, DEFAULT-OFF delta (construction-site teacher DESIGN §4.4, 2026-10-28): ``KRABBY_OMNI_OBS_LAYOUT=v2`` (and
``KRABBY_OMNI_HIST_FRAMES=3``, v2 only) -> :func:`_apply_obs_layout`, called LAST in all three runners (the student
runner included, so a v2 teacher builds on Student-Play under ``--policy-role teacher``). Unset / ``v1``, it writes
nothing; v2 writes ``obs_layout.network_sizes("v2", H)`` into ``policy.actor``, its ``state_history_encoder`` and
``estimator``, and the instance attribute ``obs_layout`` (the layout record, in ``agent.yaml`` for v2 only), which
``OnPolicyRunnerWithExtractor`` checks against the observation width and saves into / checks against checkpoints.

A SEVENTH, DEFAULT-OFF delta (site teacher PLAN_rev1 rec 7, 2026-10-29): ``KRABBY_SITE_CRITIC_OBS=1`` ->
:func:`_apply_critic_obs` in all three runners, before ``_apply_obs_layout``. The student runner needs it for the
same reason it needs the layout: a critic-armed teacher evaluated on Student-Play (``--policy-role teacher``, every
paired gate row) is loaded through it, and ``runner.load`` refuses a checkpoint whose critic record the cfg lacks. Unset / ``0``, it writes nothing; armed, it writes the instance attribute ``critic_obs``
(``site_task_knobs.critic_obs_record()``, in ``agent.yaml`` only when armed), which ``OnPolicyRunnerWithExtractor``
checks against the env's ``critic`` group (critic width = policy width + 4) and saves into / checks against
checkpoints. The runner itself needs no switch: it sizes the critic from the env's ``critic`` group whenever one
exists. ``obs_groups`` is NOT written (the runner never reads it).

NOTE (plan caveat 13): with ``use_mirror_loss=True`` the fork runs ``act_inference`` on the
augmented batch -- four images here against the forward two -- so the symmetry-loss forward
pass per PPO update roughly doubles. Expect omni windows to be somewhat slower than the
forward ones at the same iteration count.
"""

import os

from isaaclab.utils import configclass

from parkour_tasks.crab_hex_forward_task.config.crab_hex.agents.crab_hex_rl_cfg import (
    CrabHexParkourRslRlDepthEncoderCfg,
)
from parkour_tasks.crab_hex_forward_task.config.crab_hex.agents.rsl_rl_ppo_cfg import (
    CrabHexFlatWalkPPORunnerCfg,
    CrabHexStudentPPORunnerCfg,
    CrabHexTeacherPPORunnerCfg,
)
from parkour_tasks.crab_hex_omni_task.config.crab_hex import omni_camera_s81 as _camera_s81
from parkour_tasks.crab_hex_omni_task.config.crab_hex import omni_knobs as _knobs
from parkour_tasks.crab_hex_omni_task.config.crab_hex import omni_student_spec as _student_spec

#: ``mdp/crab_hex_omni_mirror.py``: the composed L/R x fore-aft four-image augmentation.
OMNI_MIRROR = (
    "parkour_tasks.crab_hex_omni_task.mdp.crab_hex_omni_mirror:"
    "crab_hex_omni_symmetry_augmentation"
)
#: The fore-aft-only, two-image augmentation (``KRABBY_OMNI_MIRROR_IMAGES=fa``; side-speed-
#: bisection plan step 1a, default OFF).
FA_MIRROR = (
    "parkour_tasks.crab_hex_omni_task.mdp.crab_hex_omni_mirror:"
    "crab_hex_omni_symmetry_augmentation_fa"
)


def _apply_exploration_knobs(cfg) -> None:
    """The runner-side motion-quality and PPO-construction knobs (no-op while all are unset)."""
    from parkour_tasks.crab_hex_omni_task.config.crab_hex.motion_knobs import (  # noqa: PLC0415
        apply_exploration_knobs,
    )

    apply_exploration_knobs(cfg)


def _repoint_symmetry(cfg) -> None:
    """Point an already-armed symmetry loss at the omni mirror (no-op when it is off).

    ``KRABBY_OMNI_MIRROR_IMAGES=fa`` (side-speed-bisection plan step 1a, default OFF) swaps the
    four-image mirror for the two-image fore-aft-only one instead. Unset or blank, this reads
    nothing and the repoint below is exactly what it always was -- byte-identical to before the
    knob existed.
    """
    sym = cfg.algorithm.symmetry_cfg
    if sym is None:
        return
    raw_mode = os.environ.get(_knobs.MIRROR_IMAGES_VAR)
    mode = _knobs.parse_mirror_images(raw_mode) if raw_mode and str(raw_mode).strip() else None
    sym.data_augmentation_func = FA_MIRROR if mode == "fa" else OMNI_MIRROR


#: The network-size keys :func:`_apply_obs_layout` writes (``obs_layout.network_sizes``).
OBS_LAYOUT_SIZE_KEYS = ("num_prop", "num_scan", "num_priv_explicit", "num_priv_latent")


def _apply_obs_layout(cfg, environ) -> None:
    """Observation layout v2's network slices onto an omni runner cfg (no-op for v1; DESIGN §4.4).

    ``num_prop`` / ``num_scan`` / ``num_priv_explicit`` / ``num_priv_latent`` go into ``policy.actor``, its
    ``state_history_encoder`` and ``estimator`` (the estimator's input and write slice ALWAYS come from these
    network sizes, never from the true layout: B2); ``num_hist`` into the actor and its encoder; the layout record
    into ``cfg.obs_layout`` (an instance attribute, so a v1 cfg and its ``agent.yaml`` are unchanged).
    ``KRABBY_OMNI_HIST_FRAMES=3`` under v1 raises.
    """
    ol = _knobs._ol
    layout = ol.parse_layout(environ.get(ol.OBS_LAYOUT_VAR))
    hist = ol.parse_hist_frames(environ.get(ol.OBS_HIST_FRAMES_VAR), layout=layout or ol.LAYOUTS[0])
    if layout is None:
        return
    frames = ol.OBS_HISTORY_FRAMES if hist is None else hist
    sizes = ol.network_sizes(layout, frames)
    actor = cfg.policy.actor
    for target in (actor, actor.state_history_encoder, cfg.estimator):
        for key in OBS_LAYOUT_SIZE_KEYS:
            setattr(target, key, sizes[key])
    actor.num_hist = sizes["num_hist"]
    actor.state_history_encoder.num_hist = sizes["num_hist"]
    cfg.obs_layout = ol.layout_record(layout, frames)
    print(f"[KNOB] {ol.OBS_LAYOUT_VAR}={str(environ.get(ol.OBS_LAYOUT_VAR)).strip()} consumed", flush=True)
    if hist is not None:
        print(f"[KNOB] {ol.OBS_HIST_FRAMES_VAR}={str(environ.get(ol.OBS_HIST_FRAMES_VAR)).strip()} consumed",
              flush=True)


def _apply_critic_obs(cfg, environ) -> None:
    """The critic-only observation group's record onto an omni RL runner cfg (no-op while the knob is off).

    ``KRABBY_SITE_CRITIC_OBS=1`` writes ``cfg.critic_obs = site_task_knobs.critic_obs_record()`` (an instance
    attribute, so a knob-off cfg and its ``agent.yaml`` are unchanged); the env side (the group itself) is
    ``site_task_knobs.apply_site_critic_obs``, from the env cfgs.
    """
    stk = _knobs._stk
    if not stk.parse_site_critic_obs(environ.get(stk.SITE_CRITIC_OBS_VAR)):
        return
    cfg.critic_obs = stk.critic_obs_record()
    print(f"[KNOB] {stk.SITE_CRITIC_OBS_VAR}={str(environ.get(stk.SITE_CRITIC_OBS_VAR)).strip()} consumed (runner "
          f"record: critic = policy + {stk.CRITIC_EXTRA_DIM})", flush=True)


@configclass
class CrabHexOmniFlatWalkPPORunnerCfg(CrabHexFlatWalkPPORunnerCfg):
    """Phase-1 stages 1a / 1b / 1c (``Isaac-Crab-Hex-Omni-Walk-v0``)."""

    experiment_name = "crab_hex_omni_flat_walk"

    def __post_init__(self):
        super().__post_init__()
        _repoint_symmetry(self)
        _apply_exploration_knobs(self)
        _apply_critic_obs(self, os.environ)
        _apply_obs_layout(self, os.environ)


@configclass
class CrabHexOmniTeacherPPORunnerCfg(CrabHexTeacherPPORunnerCfg):
    """Phases 2a / 2b / 2c (+ ``2c_clockheld``) (``Isaac-Crab-Hex-Omni-Teacher-v0``)."""

    experiment_name = "crab_hex_omni_teacher"

    def __post_init__(self):
        super().__post_init__()
        _repoint_symmetry(self)
        _apply_exploration_knobs(self)
        _apply_critic_obs(self, os.environ)
        _apply_obs_layout(self, os.environ)


# ---------------------------------------------------------------------------- omni depth student
@configclass
class CrabHexOmniRslRlDepthEncoderCfg(CrabHexParkourRslRlDepthEncoderCfg):
    """The K-image depth encoder of the omni student (Task 4 M1b, DESIGN B4 / D4). A subclass, so the forward
    ``CrabHexParkourRslRlDepthEncoderCfg`` -- and ``FWD/policy/mdp_pins.yaml`` -- do not move.

    ``RecurrentMultiDepthBackbone`` (``scripts/rsl_rl/modules/feature_extractors/depth_backbone.py``): the four
    camera images through ONE shared conv -> ``combination_mlp(32 K + num_prop)`` -> GRU(512) -> a 32-d latent
    (no yaw head). ``num_prop`` 89 = the whole per-step proprio head (D4: restores the last-action tail and the
    current-sense proxy, columns 75-88, which the teacher saw through its scan slice). ``omni_student`` is the
    routing flag every entry point reads (``omni_student_step.is_omni_student``); it lands in
    ``params/agent.yaml``. ``grad_checkpoint`` recomputes the shared conv in the backward pass: at 192 envs x
    K = 4 x 24 encodes per 120-step rollout the stored conv activations alone are ~23 GB (vs ~6 GB at the
    forward K = 1) -- more than the 16 GB card; the recompute is mathematically the same gradient.

    The camera layout (``camera_rig`` ... ``camera_knobs``; experiments/2026-10-27_s81_student/DESIGN.md step 2):
    ``omni_camera_s81.student_layout`` of the launch env, written by :func:`_apply_camera_layout` from the runner's
    ``__post_init__``. The defaults below ARE the v0 layout (the values every v0 run writes); a mixed rig
    (``M_ZED_S2_E1``) also selects ``RecurrentMixedDepthBackbone`` (ZED conv + one shared SEN0581 conv, the same
    K = 4 tail). The layout lands in ``params/agent.yaml``, a non-v0 student checkpoint carries it, and
    ``OnPolicyRunnerWithExtractor.load`` refuses a checkpoint trained on another layout.
    """

    encoder_class_name: str = "RecurrentMultiDepthBackbone"
    num_prop: int = 89
    num_cameras: int = len(_student_spec.CAMERA_NAMES)
    depth_shape: tuple[int, int] = (_student_spec.IMAGE_ROWS, _student_spec.IMAGE_COLS)
    latent_dim: int = 32
    grad_checkpoint: bool = True
    omni_student: bool = True
    #: DEFAULT OFF diagnostic: all-zero images into the same step (the step-8 depth vs zeroed-depth pilot).
    #: No KRABBY knob sets it; a pilot passes the Hydra override ``agent.depth_encoder.zero_depth=true``.
    zero_depth: bool = False
    #: ``KRABBY_OMNI_CAMERA_RIG`` (parsed).
    camera_rig: str = _camera_s81.V0_RIG
    #: The 1-channel 58 x 87 image groups, in encoder order (v0: the four; a mixed rig: the ZED ``depth_front``).
    depth_groups: tuple[str, ...] = _student_spec.DEPTH_GROUPS
    #: The SEN0581 ``(2, H, W)`` image groups of a mixed rig, in encoder order (v0: none).
    s81_groups: tuple[str, ...] = ()
    #: ``(2, H, W)`` of every s81 group (100 / BINN; v0: None).
    s81_shape: tuple[int, int, int] | None = None
    #: Every camera knob, parsed (``omni_camera_s81.parse_camera_knobs``; v0: the defaults).
    camera_knobs: dict = _camera_s81.parse_camera_knobs({})


def _apply_camera_layout(depth_encoder, environ) -> None:
    """The student encoder's camera layout from ``environ``'s camera knobs (v0: rewrites the defaults unchanged).

    A four-SEN0581 probe rig (``R_*`` / ``C0``) has no student layout (``student_layout`` raises): only
    ``camera_rig`` / ``camera_knobs`` are recorded and the v0 groups stay. The student task still runs under one
    for teacher-role eval rows (the 2026-10-26 campaign's T* rows); a student checkpoint then fails the runner's
    layout check on ``rig``.
    """
    knobs = _camera_s81.parse_camera_knobs(environ)
    if knobs["rig"] in _camera_s81.RIGS:
        depth_encoder.camera_rig, depth_encoder.camera_knobs = knobs["rig"], knobs
        return
    layout = _camera_s81.student_layout(environ)
    depth_encoder.camera_rig = layout["rig"]
    depth_encoder.depth_groups = tuple(layout["depth_groups"])
    depth_encoder.s81_groups = tuple(layout["s81_groups"])
    depth_encoder.s81_shape = None if layout["s81_shape"] is None else tuple(layout["s81_shape"])
    depth_encoder.camera_knobs = dict(layout["camera_knobs"])
    if layout["s81_groups"]:
        depth_encoder.encoder_class_name = "RecurrentMixedDepthBackbone"
        depth_encoder.num_cameras = len(layout["depth_groups"]) + len(layout["s81_groups"])


@configclass
class CrabHexOmniStudentPPORunnerCfg(CrabHexStudentPPORunnerCfg):
    """Omni depth-student distillation runner (``Isaac-Crab-Hex-Omni-Student*``; Task 4 M1b, DESIGN B3).

    The forward student runner (``clip_actions`` 1.0 inherited -- load-bearing: the omni teacher's raw action
    clip is wider than its trained authority, exactly the forward phase-3 root cause), with:

    * ``experiment_name`` -> ``crab_hex_omni_student``;
    * the omni K = 4 depth encoder (:class:`CrabHexOmniRslRlDepthEncoderCfg`);
    * ONLY ``KRABBY_STD_PARAM`` / ``KRABBY_INIT_STD`` applied (``soft`` is needed to load the teacher's
      ``std_raw``); every other runner knob is REFUSED (``omni_student_spec.apply_student_runner_knobs``);
    * the encoder's camera layout from the camera knobs (:func:`_apply_camera_layout`; DEFAULT v0).
    """

    experiment_name = "crab_hex_omni_student"
    depth_encoder = CrabHexOmniRslRlDepthEncoderCfg(
        hidden_dims=512,
        learning_rate=1e-3,
        num_steps_per_env=24 * 5,
    )

    def __post_init__(self):
        # (the forward student runner has no __post_init__ of its own; configclass adds its own after this)
        _student_spec.apply_student_runner_knobs(self)
        _apply_camera_layout(self.depth_encoder, os.environ)
        # NOTE(site teacher DESIGN §4.4): a v2 teacher on Student-Play (--policy-role teacher); the omni student
        # itself refuses a v2 runner (omni_student_step.OmniStudentStep.from_runner). The critic record follows the
        # same route: a critic-armed teacher checkpoint loads here only if this cfg carries its record.
        _apply_critic_obs(self, os.environ)
        _apply_obs_layout(self, os.environ)
