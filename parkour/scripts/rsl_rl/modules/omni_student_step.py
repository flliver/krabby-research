"""The ONE omni depth-student step (Task 4 pipeline, step 4 / M1b, DESIGN B4). DEFAULT OFF.

Every entry point that runs the omni depth student calls this module and nothing else: the trainer
(``OnPolicyRunnerWithExtractor._learn_vision_omni``), ``play.py``, ``play_stream_video.py`` and the eval
harness (``eval_crab_hex_gait.py``'s student branch, wired at pipeline step 5), plus the deploy exporter
(``omni_student_export``), which wraps the same :class:`OmniStudentObsPrep` and
``RecurrentMultiDepthBackbone.step``. None of the forward student paths reaches it: each caller routes here
only when :func:`is_omni_student` is true of the run's agent cfg (``depth_encoder.omni_student``, written
only by the omni student runner cfg and dumped into ``params/agent.yaml``).

What one step does (``OmniStudentStep.act``), on the env's 1149-wide policy observation:

1. **The student's copy** (:class:`OmniStudentObsPrep`, out of place -- the caller's ``obs`` is never written):
   * columns 11-12 (``env_idx`` / ``invert_env_idx``: "not flat" / "flat" tile flags, which the deployed
     robot cannot know) read the constant **field pair (1, 0)** -- in the current step AND in the ten real
     history frames (``259 + 89 j + {11, 12}``; DESIGN D3);
   * columns 207-215 (the actor's ``priv_explicit`` slice, ``num_prop + num_scan`` = 75 + 132) receive the
     frozen estimator's output, computed from the student copy's ``[:, :75]`` (the same write every teacher
     act path does). NOTE: with the actor's 75-wide slicing of the 1149 layout these nine columns hold, in
     the live observation, ``priv_latent[1:10]`` (CoM xyz, friction, five stiffness ratios) -- that is what
     the estimator was trained to predict; the body velocity x 2 sits at columns 197-199, inside the scan
     slice the depth latent replaces;
   * columns 6-7 (the facing command) and 13-14 (the true body velocity x 2, privileged by D2) are
     untouched, and so is everything else.
2. **Encode every** :data:`DEPTH_PERIOD` **env steps** (``common_step_counter % 5 == 0``, the image term's own
   refresh): the ``(N, K=4, 58, 87)`` images of the :data:`DEPTH_GROUPS` (camera order front, left, right,
   rear) and the student copy's ``[:, :89]`` (``num_prop`` 89, D4) -> ``RecurrentMultiDepthBackbone`` -> a
   32-d latent, held between encodes.
3. **Act**: ``depth_actor(student copy, hist_encoding=True, scandots_latent=latent)``.

``zero_depth`` (``depth_encoder.zero_depth``, default False; set only by a Hydra override such as
``agent.depth_encoder.zero_depth=true``) feeds all-zero images instead -- the step-8 "depth vs zeroed-depth"
pilot on this same code path. It is recorded in ``params/agent.yaml``.

**The camera layout** (experiments/2026-10-27_s81_student/DESIGN.md step 2; DEFAULT v0). The agent cfg carries
``omni_camera_s81.student_layout`` as ``depth_encoder.{camera_rig, depth_groups, s81_groups, s81_shape,
camera_knobs}`` (:func:`camera_layout` reads it back; absent keys = the v0 layout). v0: ``s81_groups`` is empty
and everything above is the code path as it was. A mixed rig (``M_ZED_S2_E1``): ``depth_groups`` = the ZED
``depth_front`` alone, ``s81_groups`` = the three SEN0581 ``(2, H, W)`` groups, and the step feeds
``RecurrentMixedDepthBackbone`` the tuple ``(mono (N, 1, 58, 87), s81 (N, 3, 2, H, W))``; ``zero_depth`` zeroes
both. A non-v0 student checkpoint carries its layout (:data:`LAYOUT_KEY`), and the runner's ``load`` refuses a
cfg whose layout differs (:func:`check_checkpoint_layout`): the same tensor shapes under another group order or
sensor model would otherwise load silently.

``reset(dones)`` zeroes the GRU state of the done rows (and, with no argument, of every row and the held
latent). The held latent of a done row stays the old episode's until the next encode (<= 4 steps), exactly
as the image term's reset refill is up to one refresh stale (DESIGN B3: recorded, not fixed).

The teacher label (trainer only): ``teacher.act_inference`` on the TRUE observation (true tile flags) with
its own estimator write -- the observation the teacher acts on in every eval of record.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping

import torch
import torch.nn as nn

# ------------------------------------------------------------------------------------------ the layout
#: The omni policy observation width (``crab_hex_omni_observations``; 89 + 108 + 9 + 53 + 10 x 89).
OBS_WIDTH = 1149
#: The real per-step proprio head (``obs_buf``) -- also the depth encoder's ``num_prop`` (D4).
OBS_BUF_WIDTH = 89
DEPTH_NUM_PROP = 89
#: The first real history frame: obs_buf 89 + heights 108 + priv_explicit 9 + priv_latent 53.
HISTORY_OFFSET = 259
HISTORY_FRAMES = 10
#: Never written by the student step (half-open column ranges).
FACING_COLS = (6, 8)          # the facing command (both channels)
VELOCITY_COLS = (13, 15)      # true planar body velocity x 2 -- privileged, kept (D2)
#: The tile-flag pair: col 11 = ``~on_flat`` ("env_idx"), col 12 = ``on_flat`` ("invert_env_idx").
TILE_FLAG_COLS = (11, 12)
#: A field tile's flags (``omni_field``: field sub-terrains are not named ``parkour_flat``) -- the constant
#: pair the student reads everywhere (training, eval, deploy; D3).
FIELD_TILE_FLAGS = (1.0, 0.0)
#: Encode cadence = the image term's refresh (``crab_hex_omni_observations.DEPTH_TERM_PERIOD``).
DEPTH_PERIOD = 5
#: The K image groups, in the encoder's camera order (``omni_student_spec.DEPTH_GROUPS``).
DEPTH_GROUPS = ("depth_front", "depth_left", "depth_right", "depth_rear")
#: The agent-cfg routing flag (``depth_encoder.omni_student``).
OMNI_STUDENT_FLAG = "omni_student"
#: The default camera rig (``omni_camera_s81.V0_RIG``) and its knobs (``omni_camera_s81.parse_camera_knobs`` of an
#: empty environ; a unit test pins both against the spec module).
V0_RIG = "v0"
V0_CAMERA_KNOBS = {"rig": V0_RIG, "far_run": 1.5, "binn": 1, "targets": "full", "sensor": True, "timing": True,
                   "grazing": True, "fov": "nominal", "extrinsics": True}
#: The checkpoint key of a non-v0 student's camera layout (``OnPolicyRunnerWithExtractor.save``).
LAYOUT_KEY = "omni_camera_layout"


def tile_flag_columns(width: int = OBS_WIDTH) -> tuple[int, ...]:
    """The tile-flag columns of a ``width``-wide observation: current step, plus the 10 history frames
    when the observation is full width."""
    starts = [0]
    if width >= HISTORY_OFFSET + HISTORY_FRAMES * OBS_BUF_WIDTH:
        starts += [HISTORY_OFFSET + OBS_BUF_WIDTH * j for j in range(HISTORY_FRAMES)]
    return tuple(s + c for s in starts for c in TILE_FLAG_COLS)


def is_omni_student(train_cfg) -> bool:
    """True iff the agent cfg (train dict, dumped ``agent.yaml`` dict, or cfg object) marks the omni student."""
    if train_cfg is None:
        return False
    de = train_cfg.get("depth_encoder") if isinstance(train_cfg, Mapping) else getattr(train_cfg, "depth_encoder", None)
    if de is None:
        return False
    flag = de.get(OMNI_STUDENT_FLAG, False) if isinstance(de, Mapping) else getattr(de, OMNI_STUDENT_FLAG, False)
    return bool(flag)


def stack_depth_images(observations: Mapping, groups=DEPTH_GROUPS, device=None) -> torch.Tensor:
    """``{group: (N, H, W)}`` -> ``(N, K, H, W)`` in ``groups`` order (a missing group raises)."""
    missing = [g for g in groups if g not in observations]
    if missing:
        raise KeyError(f"omni student: observation groups {missing} missing (have {sorted(observations)})")
    images = torch.stack([observations[g] for g in groups], dim=1)
    return images if device is None else images.to(device)


def zeros_like_depth(depth):
    """All-zero images of ``depth``'s shape: a ``(N, K, H, W)`` tensor, or each tensor of a mixed-layout tuple."""
    if isinstance(depth, (tuple, list)):
        return tuple(torch.zeros_like(d) for d in depth)
    return torch.zeros_like(depth)


# ------------------------------------------------------------------------------------- the camera layout
def v0_layout() -> dict:
    """``omni_camera_s81.student_layout`` under v0: the layout of every checkpoint without :data:`LAYOUT_KEY`."""
    return {"rig": V0_RIG, "depth_groups": list(DEPTH_GROUPS), "s81_groups": [], "s81_shape": None,
            "camera_knobs": dict(V0_CAMERA_KNOBS)}


def normalise_layout(layout: Mapping) -> dict:
    """A layout as plain lists / ints / a dict, so a cfg object's tuples and a yaml's lists compare equal."""
    shape = layout.get("s81_shape")
    return {"rig": str(layout["rig"]), "depth_groups": [str(g) for g in layout["depth_groups"]],
            "s81_groups": [str(g) for g in layout.get("s81_groups") or ()],
            "s81_shape": [int(v) for v in shape] if shape else None,
            "camera_knobs": dict(layout.get("camera_knobs") or {})}


def camera_layout(depth_encoder_cfg) -> dict:
    """The camera layout an omni-student ``depth_encoder`` cfg (dict or cfg object) selects; absent keys = v0."""
    de = depth_encoder_cfg
    v0 = v0_layout()

    def get(key, default):
        return de.get(key, default) if isinstance(de, Mapping) else getattr(de, key, default)

    return normalise_layout({"rig": get("camera_rig", v0["rig"]),
                             "depth_groups": get("depth_groups", v0["depth_groups"]),
                             "s81_groups": get("s81_groups", v0["s81_groups"]),
                             "s81_shape": get("s81_shape", v0["s81_shape"]),
                             "camera_knobs": get("camera_knobs", v0["camera_knobs"])})


def layout_differences(saved: Mapping, current: Mapping) -> list[str]:
    """``"<field>: checkpoint <a> != cfg <b>"`` for every differing field (rig, groups, shape, each camera knob)."""
    a, b = normalise_layout(saved), normalise_layout(current)
    out = [f"{k}: checkpoint {a[k]!r} != cfg {b[k]!r}" for k in ("rig", "depth_groups", "s81_groups", "s81_shape")
           if a[k] != b[k]]
    ka, kb = a["camera_knobs"], b["camera_knobs"]
    for k in list(ka) + [k for k in kb if k not in ka]:
        va, vb = ka.get(k, "<absent>"), kb.get(k, "<absent>")
        if va != vb:
            out.append(f"camera_knobs.{k}: checkpoint {va!r} != cfg {vb!r}")
    return out


def check_checkpoint_layout(checkpoint: Mapping, train_cfg, source: str = "the checkpoint") -> dict | None:
    """Raise unless a student ``checkpoint``'s camera layout equals the omni-student ``train_cfg``'s.

    The checkpoint's layout is its :data:`LAYOUT_KEY`, else the v0 layout (every checkpoint saved before the mixed
    rigs, and every v0 one since). A checkpoint without ``depth_encoder_state_dict`` (the teacher a distillation
    starts from, or a teacher-role eval row) has no layout: nothing to check, returns None. Otherwise returns the
    (equal) layout.
    """
    if "depth_encoder_state_dict" not in checkpoint:
        return None
    saved = checkpoint.get(LAYOUT_KEY)
    saved = v0_layout() if saved is None else normalise_layout(saved)
    de = train_cfg.get("depth_encoder") if isinstance(train_cfg, Mapping) else getattr(train_cfg, "depth_encoder")
    diffs = layout_differences(saved, camera_layout(de))
    if diffs:
        raise ValueError(f"omni student: {source} was trained on another camera layout than this runner cfg selects "
                         "(KRABBY_OMNI_CAMERA_RIG / KRABBY_OMNI_S81_* in the launch env): " + "; ".join(diffs))
    return saved


# ---------------------------------------------------------------------------- the student's observation
class OmniStudentObsPrep(nn.Module):
    """``obs`` -> the student's copy: the constant field pair on every tile-flag column, then the estimator write.

    Out of place (``torch.where`` / ``torch.cat``): the input is never modified, columns outside the two
    writes are bit-for-bit the input's. A module (buffers + the frozen estimator) so the deploy export wraps
    this very code (``omni_student_export``).
    """

    def __init__(self, estimator: nn.Module, *, num_prop: int, num_scan: int, num_priv_explicit: int,
                 width: int = OBS_WIDTH, field_flags=FIELD_TILE_FLAGS):
        super().__init__()
        self.estimator = estimator
        self.num_prop = int(num_prop)
        self.est_start = int(num_prop) + int(num_scan)
        self.est_stop = self.est_start + int(num_priv_explicit)
        self.width = int(width)
        if not (OBS_BUF_WIDTH <= self.est_start < self.est_stop <= HISTORY_OFFSET):
            raise ValueError(f"estimator columns [{self.est_start}, {self.est_stop}) leave the head/priv region")
        mask = torch.zeros(1, self.width, dtype=torch.bool)
        fill = torch.zeros(1, self.width)
        cols = tile_flag_columns(self.width)
        for i, col in enumerate(cols):  # (11, 12) pairs: current step, then each history frame
            mask[0, col] = True
            fill[0, col] = float(field_flags[i % len(TILE_FLAG_COLS)])
        self.register_buffer("flag_mask", mask, persistent=False)
        self.register_buffer("flag_fill", fill, persistent=False)

    def tile_flags(self, x: torch.Tensor) -> torch.Tensor:
        """The field pair on the tile-flag columns of ``x`` (any width up to :data:`OBS_WIDTH`)."""
        w = x.shape[1]
        return torch.where(self.flag_mask[:, :w], self.flag_fill[:, :w].to(x.dtype), x)

    def estimator_write(self, x: torch.Tensor) -> torch.Tensor:
        """``x`` with columns ``[num_prop + num_scan, + num_priv_explicit)`` = the frozen estimator of ``x[:, :num_prop]``."""
        with torch.no_grad():
            est = self.estimator(x[:, : self.num_prop])
        return torch.cat([x[:, : self.est_start], est.to(x.dtype), x[:, self.est_stop:]], dim=1)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        if obs.shape[1] != self.width:
            raise ValueError(f"omni student: policy observation is {obs.shape[1]} wide, expected {self.width}")
        return self.estimator_write(self.tile_flags(obs))


# --------------------------------------------------------------------------------------- the one step
class OmniStudentStep:
    """The omni depth student's per-env-step computation -- see the module docstring for the contract.

    Build it with :meth:`from_runner` (every entry point does). ``act`` works with or without autograd: the
    trainer calls it with gradients on (the latent and actions carry the graph to ``update_depth_actor``),
    play / harness under ``torch.inference_mode()``.

    ``groups`` are the 1-channel ``(N, H, W)`` image groups; ``s81_groups`` (default none: the v0 layout) the
    SEN0581 ``(N, *s81_shape)`` ones of a mixed rig, whose encoder takes the tuple ``(mono, s81)``.
    """

    def __init__(self, depth_encoder: nn.Module, depth_actor: nn.Module, estimator: nn.Module, *,
                 num_prop: int, num_scan: int, num_priv_explicit: int, depth_num_prop: int = DEPTH_NUM_PROP,
                 teacher: nn.Module | None = None, groups=DEPTH_GROUPS, s81_groups=(), s81_shape=None,
                 period: int = DEPTH_PERIOD, device=None, zero_depth: bool = False):
        self.depth_encoder = depth_encoder
        self.depth_actor = depth_actor
        self.teacher = teacher
        self.groups = tuple(groups)
        self.s81_groups = tuple(s81_groups)
        self.s81_shape = tuple(int(v) for v in s81_shape) if self.s81_groups and s81_shape else None
        self.period = int(period)
        self.depth_num_prop = int(depth_num_prop)
        self.zero_depth = bool(zero_depth)
        k = len(self.groups) + len(self.s81_groups)
        enc_prop = getattr(depth_encoder, "num_prop", self.depth_num_prop)
        enc_k = getattr(depth_encoder, "num_cameras", k)
        if int(enc_prop) != self.depth_num_prop or int(enc_k) != k:
            raise ValueError(f"omni student: encoder takes num_prop={enc_prop}, K={enc_k}; the step feeds "
                             f"num_prop={self.depth_num_prop}, K={k} ({self.groups + self.s81_groups})")
        if self.s81_groups and self.s81_shape is None:
            raise ValueError(f"omni student: s81 groups {self.s81_groups} need s81_shape (c, rows, cols)")
        enc_s81 = (int(getattr(depth_encoder, "num_s81", 0)), getattr(depth_encoder, "s81_shape", None) or None)
        if enc_s81 != (len(self.s81_groups), self.s81_shape):
            raise ValueError(f"omni student: encoder takes {enc_s81[0]} s81 images of shape {enc_s81[1]}; the step "
                             f"feeds {len(self.s81_groups)} ({self.s81_groups}) of shape {self.s81_shape}")
        self.prep = OmniStudentObsPrep(estimator, num_prop=num_prop, num_scan=num_scan,
                                       num_priv_explicit=num_priv_explicit)
        if device is not None:
            self.prep.to(device)
        self.depth_latent: torch.Tensor | None = None

    @classmethod
    def from_runner(cls, runner, device=None) -> "OmniStudentStep":
        """The step of a built ``OnPolicyRunnerWithExtractor`` (omni student cfg; networks as loaded)."""
        cfg = runner.cfg
        if not is_omni_student(cfg):
            raise ValueError("OmniStudentStep.from_runner: the runner cfg does not mark the omni student "
                             f"(depth_encoder.{OMNI_STUDENT_FLAG})")
        if cfg.get("empirical_normalization"):
            raise ValueError("OmniStudentStep: empirical_normalization is not supported (the omni student "
                             "runner never sets it)")
        if cfg.get("obs_layout") is not None:
            # NOTE(site teacher DESIGN §4.4, 2026-10-28): every column offset this step uses is layout v1's (1149)
            raise ValueError("OmniStudentStep: the omni student is v1-only until P4; this runner cfg carries the "
                             f"observation layout {cfg['obs_layout'].get('layout')!r} (KRABBY_OMNI_OBS_LAYOUT)")
        est, de = cfg["estimator"], cfg["depth_encoder"]
        alg = runner.alg
        layout = camera_layout(de)  # (absent keys: the v0 layout)
        # Which checkout's code runs (the venv's editable installs point at the main checkout; a launch from a
        # worktree must put that worktree first on PYTHONPATH -- s81 student PLAN §3): the queue greps this line.
        # parkour_isaaclab is a namespace package (no __init__.py, no __file__; its __path__ spans every checkout on
        # sys.path): name the file of a loaded submodule instead.
        pk = next((m for n, m in sorted(sys.modules.items())
                   if n.startswith("parkour_isaaclab.") and getattr(m, "__file__", None)), None)
        print(f"[OMNI_STUDENT] step_module={os.path.abspath(__file__)} "
              f"parkour_isaaclab={os.path.abspath(pk.__file__) if pk is not None else None} "
              f"rig={layout['rig']}", flush=True)
        return cls(alg.depth_encoder, alg.depth_actor, alg.estimator,
                   num_prop=int(est["num_prop"]), num_scan=int(est["num_scan"]),
                   num_priv_explicit=int(est["num_priv_explicit"]), depth_num_prop=int(de["num_prop"]),
                   teacher=alg.policy, groups=layout["depth_groups"], s81_groups=layout["s81_groups"],
                   s81_shape=layout["s81_shape"], device=runner.device if device is None else device,
                   zero_depth=bool(de.get("zero_depth", False)))

    # ----------------------------------------------------------------------------------- the pieces
    def depth_images(self, observations: Mapping, device=None):
        """The encoder's image input: ``(N, K, H, W)`` (v0), or ``(mono (N, K_a, H, W), s81 (N, K_b, c, r, w))``."""
        images = stack_depth_images(observations, self.groups, device)
        if not self.s81_groups:
            return torch.zeros_like(images) if self.zero_depth else images
        s81 = stack_depth_images(observations, self.s81_groups, device)
        if tuple(s81.shape[2:]) != self.s81_shape:
            raise ValueError(f"omni student: s81 groups {self.s81_groups} stack to {tuple(s81.shape)}, expected "
                             f"(N, {len(self.s81_groups)}, {', '.join(map(str, self.s81_shape))})")
        depth = (images, s81)
        return zeros_like_depth(depth) if self.zero_depth else depth

    def student_obs(self, obs: torch.Tensor) -> torch.Tensor:
        return self.prep(obs)

    def encode(self, obs_student: torch.Tensor, depth_images, step_counter: int) -> torch.Tensor:
        """Refresh the held latent on the encode cadence (or when none is held); return it."""
        if self.depth_latent is None or int(step_counter) % self.period == 0:
            self.depth_latent = self.depth_encoder(depth_images, obs_student[:, : self.depth_num_prop])
        return self.depth_latent

    # ------------------------------------------------------------------------------------ the API
    def act(self, obs: torch.Tensor, depth, step_counter: int) -> torch.Tensor:
        """Student actions for the env's policy ``obs``; ``depth`` = the obs-group dict, or :meth:`depth_images`'
        form (``(N, K, H, W)``; a mixed layout's ``(mono, s81)`` tuple)."""
        if isinstance(depth, Mapping):
            depth = self.depth_images(depth, device=obs.device)
        elif self.zero_depth:
            depth = zeros_like_depth(depth)
        obs_student = self.student_obs(obs)
        latent = self.encode(obs_student, depth, step_counter)
        return self.depth_actor(obs_student, hist_encoding=True, scandots_latent=latent)

    def teacher_actions(self, obs: torch.Tensor) -> torch.Tensor:
        """The distillation label: the teacher on the TRUE observation with its own estimator write."""
        if self.teacher is None:
            raise ValueError("OmniStudentStep.teacher_actions: built without a teacher policy")
        with torch.no_grad():
            return self.teacher.act_inference(self.prep.estimator_write(obs), hist_encoding=True)

    def reset(self, dones=None) -> None:
        """GRU reset on the done rows; no argument = every row, and the held latent is dropped."""
        self.depth_encoder.reset(dones)
        if dones is None:
            self.depth_latent = None

    def detach(self) -> None:
        """Cut the graph at an update boundary (GRU state and held latent)."""
        self.depth_encoder.detach_hidden_states()
        if self.depth_latent is not None:
            self.depth_latent = self.depth_latent.detach()
