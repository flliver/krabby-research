
from __future__ import annotations

import inspect
import logging
from dataclasses import MISSING
import os
import statistics
import time
from collections import deque

import torch

import rsl_rl
from rsl_rl.env import VecEnv
from rsl_rl.modules import (
    EmpiricalNormalization,
)
from tensordict import TensorDict
from .actor_critic_with_encoder import ActorCriticRMA
from rsl_rl.runners.on_policy_runner import OnPolicyRunner
from .feature_extractors import DefaultEstimator
from parkour_isaaclab.utils.nonfinite_logging import warn_if_nonfinite

from .ppo_with_extractor import PPOWithExtractor, updates_through_iteration
from .distillation_with_extractor import DistillationWithExtractor 
from .omni_student_step import (
    LAYOUT_KEY as OMNI_LAYOUT_KEY,
    V0_RIG as OMNI_V0_RIG,
    OmniStudentStep,
    camera_layout,
    check_checkpoint_layout,
    is_omni_student,
)
from copy import copy 
import warnings

try:
    from rsl_rl.utils import store_code_state
except ImportError:
    _STORE_CODE_STATE_WARNED = False
    _LOGGER = logging.getLogger(__name__)

    def store_code_state(*args, **kwargs):
        global _STORE_CODE_STATE_WARNED
        if not _STORE_CODE_STATE_WARNED:
            _LOGGER.warning(
                "rsl_rl.utils.store_code_state is unavailable in this runtime. "
                "Skipping code-state snapshot logging."
            )
            _STORE_CODE_STATE_WARNED = True
        return []


#: Algorithm-cfg keys the isaaclab_rl ``RslRlPpoAlgorithmCfg`` carries that ``PPOWithExtractor`` has
#: no parameter for: dropped with the "Ignoring unsupported PPO config keys" warning. Every other key
#: the constructor does not accept raises.
ALG_CFG_IGNORED_KEYS = ("share_cnn_encoders",)
#: The algorithm-cfg keys the distillation runner passes to ``DistillationWithExtractor``.
DISTILLATION_ALG_CFG_KEYS = ("learning_rate", "max_grad_norm")

#: NOTE(site teacher DESIGN §4.4, 2026-10-28): the checkpoint key of the omni observation-layout record. Written for
#: layout v2 only (``train_cfg["obs_layout"]``, from the omni runner cfgs' ``_apply_obs_layout``); a checkpoint or
#: cfg without one is layout v1 (T*), so every v1 checkpoint and cfg is unchanged.
OBS_LAYOUT_CKPT_KEY = "omni_obs_layout"
#: The record a checkpoint / cfg WITHOUT one stands for.
OBS_LAYOUT_V1_RECORD = {"layout": "v1"}
#: The history frames the observation carries in every layout (only the encoder input may be shorter).
OBS_HISTORY_FRAMES = 10


def obs_layout_record(train_cfg) -> dict | None:
    """The cfg's observation-layout record (``train_cfg["obs_layout"]``), or None (layout v1)."""
    record = train_cfg.get("obs_layout") if hasattr(train_cfg, "get") else None
    return dict(record) if isinstance(record, dict) else None


def check_obs_layout_width(record: dict | None, num_obs: int, policy_cfg: dict) -> None:
    """A v2 record must match the live observation width, and the actor's network slices must tile it."""
    if record is None:
        return
    actor_cfg = policy_cfg["actor"]
    width = int(record["width"])
    if int(num_obs) != width:
        raise ValueError(f"observation layout {record.get('layout')}: the env's policy observation is {num_obs} "
                         f"wide, the agent cfg's layout record declares {width}")
    tiled = (int(actor_cfg["num_prop"]) + int(actor_cfg["num_scan"]) + int(actor_cfg["num_priv_explicit"])
             + int(actor_cfg["num_priv_latent"]) + OBS_HISTORY_FRAMES * int(actor_cfg["num_prop"]))
    if tiled != width:
        raise ValueError(f"observation layout {record.get('layout')}: the actor's network slices tile {tiled} "
                         f"columns, the layout record declares {width}")


def check_checkpoint_obs_layout(checkpoint, train_cfg, source: str = "the checkpoint") -> None:
    """The checkpoint's layout record (absent = v1) must equal the cfg's (absent = v1); raise naming the fields."""
    saved = checkpoint.get(OBS_LAYOUT_CKPT_KEY) if hasattr(checkpoint, "get") else None
    saved = dict(OBS_LAYOUT_V1_RECORD) if saved is None else dict(saved)
    current = obs_layout_record(train_cfg)
    current = dict(OBS_LAYOUT_V1_RECORD) if current is None else current
    differ = sorted(k for k in set(saved) | set(current) if saved.get(k) != current.get(k))
    if differ:
        raise ValueError(f"{source} was trained on observation layout {saved.get('layout')!r}, this cfg builds "
                         f"{current.get('layout')!r}; differing fields {differ}: "
                         + "; ".join(f"{k}: {saved.get(k)!r} != {current.get(k)!r}" for k in differ))


#: NOTE(site teacher PLAN_rev1 rec 7, 2026-10-29): the checkpoint key of the critic-only observation group's record
#: (``train_cfg["critic_obs"]``, from the omni runner cfgs' ``_apply_critic_obs`` under ``KRABBY_SITE_CRITIC_OBS=1``).
#: Written only with the record; a checkpoint or cfg without one has no such group (the critic reads the policy
#: observation, or whatever ``critic`` group another task's env declares), so every existing checkpoint is unchanged.
CRITIC_OBS_CKPT_KEY = "omni_critic_obs"


def _plain_record(record) -> dict:
    """A record as plain data (sequences -> lists), so a tuple / list round trip through a cfg dump compares equal."""
    return {k: (list(v) if isinstance(v, (list, tuple)) else v) for k, v in dict(record).items()}


def critic_obs_record(train_cfg) -> dict | None:
    """The cfg's critic-group record (``train_cfg["critic_obs"]``), or None (no critic-only group)."""
    record = train_cfg.get("critic_obs") if hasattr(train_cfg, "get") else None
    return _plain_record(record) if isinstance(record, dict) else None


def check_critic_obs_width(record: dict | None, num_obs: int, num_critic_obs: int | None) -> None:
    """A critic-group record needs the env's ``critic`` group (``num_critic_obs``, None = absent) to be exactly the
    policy observation + ``extra_dim`` columns. No record: nothing is checked."""
    if record is None:
        return
    want = int(num_obs) + int(record["extra_dim"])
    if num_critic_obs is None:
        raise ValueError(f"the agent cfg records a critic observation group ({record.get('group')!r}, policy + "
                         f"{record['extra_dim']}) but the env has none: the env and runner cfgs disagree on "
                         "KRABBY_SITE_CRITIC_OBS")
    if int(num_critic_obs) != want:
        raise ValueError(f"the env's critic observation is {num_critic_obs} wide; the agent cfg's critic record "
                         f"declares policy {num_obs} + {record['extra_dim']} = {want}")


def check_checkpoint_critic_obs(checkpoint, train_cfg, source: str = "the checkpoint") -> None:
    """The checkpoint's critic-group record (absent = none) must equal the cfg's (absent = none): the critic load is
    strict, so a mismatch is refused here with the knob's name instead of a tensor-shape error."""
    saved = checkpoint.get(CRITIC_OBS_CKPT_KEY) if hasattr(checkpoint, "get") else None
    saved = None if saved is None else _plain_record(saved)
    current = critic_obs_record(train_cfg)
    if saved != current:
        raise ValueError(f"{source} was trained with critic observation group {saved!r}, this cfg builds "
                         f"{current!r}: an eval / resume must carry the training run's KRABBY_SITE_CRITIC_OBS")


def filter_ppo_alg_cfg(alg_class, alg_cfg: dict) -> dict:
    """The algorithm-cfg keys ``alg_class.__init__`` accepts; raise on any other unknown key.

    Newer IsaacLab/RSL-RL configs inject algorithm keys this project-local class has no use for;
    those are allow-listed (:data:`ALG_CFG_IGNORED_KEYS`) and dropped with the "Ignoring unsupported
    PPO config keys" warning, exactly as before. ANY OTHER unknown key is a typo or a knob this
    checkout's PPO does not implement (a worktree knob reaching the main checkout's PPO, say) and
    RAISES (PPO-construction plan fix 5b): a silently dropped knob trains the wrong recipe behind a
    clean log.
    """
    init_params = inspect.signature(alg_class.__init__).parameters
    unknown_keys = sorted(set(alg_cfg) - set(init_params) - set(ALG_CFG_IGNORED_KEYS))
    if unknown_keys:
        raise ValueError(
            f"Unknown algorithm config keys for {alg_class.__name__}: {', '.join(unknown_keys)} "
            f"(allow-listed and ignored: {', '.join(ALG_CFG_IGNORED_KEYS)})"
        )
    filtered_alg_cfg = {k: v for k, v in alg_cfg.items() if k in init_params}
    dropped_keys = sorted(set(alg_cfg.keys()) - set(filtered_alg_cfg.keys()))
    if dropped_keys:
        logging.getLogger(__name__).warning(
            "Ignoring unsupported PPO config keys for %s: %s",
            alg_class.__name__,
            ", ".join(dropped_keys),
        )
    return filtered_alg_cfg


def warn_unused_distillation_alg_cfg(alg_class, alg_cfg: dict) -> list[str]:
    """The distillation algorithm takes only ``learning_rate`` / ``max_grad_norm`` from the shared
    algorithm cfg; the rest is (and stays) unused -- now said out loud rather than dropped silently."""
    unused_keys = sorted(set(alg_cfg) - set(DISTILLATION_ALG_CFG_KEYS))
    if unused_keys:
        logging.getLogger(__name__).warning(
            "Ignoring algorithm config keys %s does not use: %s",
            alg_class.__name__,
            ", ".join(unused_keys),
        )
    return unused_keys


class OnPolicyRunnerWithExtractor(OnPolicyRunner):
    def _resolve_policy_class(self, class_name: str):
        return eval(class_name)

    def __init__(self, env: VecEnv, train_cfg: dict, log_dir: str | None = None, device="cpu"):
        self.cfg = train_cfg
        self.alg_cfg = train_cfg["algorithm"]
        self.estimator_cfg = train_cfg["estimator"]
        self.depth_encoder_cfg = train_cfg["depth_encoder"]
        self.policy_cfg = train_cfg["policy"]
        self.device = device
        self.env = env
        self.mean_hist_latent_loss = 0.
        self._configure_multi_gpu()
        # Match stock OnPolicyRunner: distributed config lives on ``cfg["multi_gpu"]``.
        self.multi_gpu_cfg = self.cfg.get("multi_gpu")

        if self.alg_cfg["class_name"] == "PPOWithExtractor":
            self.training_type = "rl"
        elif self.alg_cfg["class_name"] == "DistillationWithExtractor":
            self.training_type = "distillation"
        else:
            raise ValueError(f"Training type not found for algorithm {self.alg_cfg['class_name']}.")

        obs, extras = self.env.get_observations()
        num_obs = obs.shape[1]
        # NOTE(site teacher DESIGN §4.4): a layout-v2 cfg must match the live width (v1: no record, no check)
        check_obs_layout_width(obs_layout_record(train_cfg), num_obs, self.policy_cfg)
        
        if self.training_type == "rl":
            if "critic" in extras["observations"]:
                self.privileged_obs_type = "critic"  # actor-critic reinforcement learnig, e.g., PPO
            else:
                self.privileged_obs_type = None
        if self.training_type == "distillation":
            if "teacher" in extras["observations"]:
                self.privileged_obs_type = "teacher"  # policy distillation
            else:
                self.privileged_obs_type = None

        if self.privileged_obs_type is not None:
            num_privileged_obs = extras["observations"][self.privileged_obs_type].shape[1]
        else:
            num_privileged_obs = num_obs
        # NOTE(site teacher CHARTER 2026-10-29, the Student-Play load fix): the policy's critic input width. It is
        # num_privileged_obs everywhere EXCEPT a distillation runner whose cfg carries a critic record on an env with
        # a ``critic`` group (a critic-armed teacher on Student-Play, ``--policy-role teacher``): there the critic is
        # sized from that group, so the strict load of the teacher's critic (policy + extra_dim wide) succeeds.
        # num_privileged_obs itself is NOT changed: in a distillation runner it sizes only the privileged-obs
        # normalizer (empirical_normalization is off in every omni cfg; the distillation loops never apply it) and
        # init_storage, which the distillation branch never reaches (depth_encoder_cfg is set, and
        # DistillationWithExtractor has no storage) -- so passing the width to the policy constructor alone keeps
        # every other consumer byte-for-byte. The RL branch and a distillation cfg without a record are unchanged.
        num_policy_critic_obs = num_privileged_obs
        critic_record = critic_obs_record(train_cfg)
        if self.training_type == "distillation" and critic_record is not None and "critic" in extras["observations"]:
            num_policy_critic_obs = extras["observations"]["critic"].shape[1]
            check_critic_obs_width(critic_record, num_obs, num_policy_critic_obs)
        else:
            # NOTE(site teacher PLAN_rev1 rec 7): a critic-group record must match the env's critic group (no record:
            # no-op)
            check_critic_obs_width(critic_record, num_obs,
                                   num_privileged_obs if self.privileged_obs_type == "critic" else None)
        estimator_class = eval(self.estimator_cfg.pop("class_name"))
        estimator: DefaultEstimator = estimator_class(**self.estimator_cfg).to(self.device)
        policy_class = self._resolve_policy_class(self.policy_cfg.pop("class_name"))
        policy: ActorCriticRMA = policy_class(
                                             num_policy_critic_obs, self.env.num_actions, **self.policy_cfg
                                            ).to(self.device)

        if "rnd_cfg" in self.alg_cfg and self.alg_cfg["rnd_cfg"] is not None:
            # check if rnd gated state is present
            rnd_state = extras["observations"].get("rnd_state")
            if rnd_state is None:
                raise ValueError("Observations for the key 'rnd_state' not found in infos['observations'].")
            # get dimension of rnd gated state
            num_rnd_state = rnd_state.shape[1]
            # add rnd gated state to config
            self.alg_cfg["rnd_cfg"]["num_states"] = num_rnd_state
            # scale down the rnd weight with timestep (similar to how rewards are scaled down in legged_gym envs)
            self.alg_cfg["rnd_cfg"]["weight"] *= env.unwrapped.step_dt

        # if using symmetry then pass the environment config object
        if "symmetry_cfg" in self.alg_cfg and self.alg_cfg["symmetry_cfg"] is not None:
            # this is used by the symmetry function for handling different observation terms
            self.alg_cfg["symmetry_cfg"]["_env"] = env

        # initialize algorithm

        self.learn = self.learn_rl if self.depth_encoder_cfg is None else self.learn_vision
        if self.depth_encoder_cfg is not None:
            alg_class = eval(self.alg_cfg.pop("class_name"))
            warn_unused_distillation_alg_cfg(alg_class, self.alg_cfg)
            self.alg: DistillationWithExtractor = alg_class(
                                                    policy = policy, 
                                                    estimator= estimator, 
                                                    estimator_paras= self.estimator_cfg,
                                                    depth_encoder_cfg = self.depth_encoder_cfg,
                                                    learning_rate = self.alg_cfg['learning_rate'],
                                                    policy_cfg = self.policy_cfg, 
                                                    max_grad_norm = self.alg_cfg['max_grad_norm'],
                                                    device=self.device, 
                                                    multi_gpu_cfg=self.multi_gpu_cfg
                                                    )
        else:
            self.dagger_update_freq = self.alg_cfg.pop("dagger_update_freq")
            alg_class = eval(self.alg_cfg.pop("class_name"))
            filtered_alg_cfg = filter_ppo_alg_cfg(alg_class, self.alg_cfg)
            self.alg: PPOWithExtractor = alg_class(
                                                    policy, 
                                                    estimator, 
                                                    self.estimator_cfg,
                                                    **filtered_alg_cfg, 
                                                    device=self.device, 
                                                    multi_gpu_cfg=self.multi_gpu_cfg
                                                    )

        n_steps = self.cfg["num_steps_per_env"]
        if not isinstance(n_steps, int):
            raise TypeError(
                f"Expected num_steps_per_env to be int, got {type(n_steps).__name__}: {n_steps!r}. "
                "Use agent_cfg_to_train_dict(agent_cfg) when constructing the runner."
            )
        self.num_steps_per_env = n_steps
        save_interval = self.cfg["save_interval"]
        if save_interval is MISSING or not isinstance(save_interval, int):
            raise TypeError(
                f"Expected save_interval to be int, got {type(save_interval).__name__}: {save_interval!r}. "
                "Set save_interval on the agent config or use agent_cfg_to_train_dict(agent_cfg)."
            )
        self.save_interval = save_interval
        empirical_normalization = self.cfg["empirical_normalization"]
        if empirical_normalization is MISSING:
            empirical_normalization = False
        self.empirical_normalization = bool(empirical_normalization)

        if self.empirical_normalization:
            self.obs_normalizer = EmpiricalNormalization(shape=[num_obs], until=1.0e8).to(self.device)
            self.privileged_obs_normalizer = EmpiricalNormalization(shape=[num_privileged_obs], until=1.0e8).to(
                self.device
            )
        else:
            self.obs_normalizer = torch.nn.Identity().to(self.device)  # no normalization
            self.privileged_obs_normalizer = torch.nn.Identity().to(self.device)  # no normalization
        if self.depth_encoder_cfg is None:

            self.alg.init_storage(
                self.training_type,
                self.env.num_envs,
                self.num_steps_per_env,
                [num_obs],
                [num_privileged_obs],
                [self.env.num_actions],
            )

        self.disable_logs = self.is_distributed and self.gpu_global_rank != 0
        # Logging
        self.log_dir = log_dir
        self.writer = None
        self.tot_timesteps = 0
        self.tot_time = 0
        self.current_learning_iteration = 0
        self.git_status_repos = [rsl_rl.__file__]

    def add_git_repo_to_log(self, repo_file_path: str) -> None:
        """Register a repo path for ``store_code_state`` (stock runner uses ``Logger``; we only track ``git_status_repos``)."""
        self.git_status_repos.append(repo_file_path)

    def train_mode(self) -> None:
        if hasattr(self.alg, "train_mode"):
            self.alg.train_mode()

    def eval_mode(self) -> None:
        if hasattr(self.alg, "eval_mode"):
            self.alg.eval_mode()

    def learn_rl(self, num_learning_iterations: int, init_at_random_ep_len: bool = False):  # noqa: C901
        # initialize writer
        self.alg: PPOWithExtractor
        if self.log_dir is not None and self.writer is None and not self.disable_logs:
            # Launch either Tensorboard or Neptune & Tensorboard summary writer(s), default: Tensorboard.
            self.logger_type = self.cfg.get("logger", "tensorboard")
            self.logger_type = self.logger_type.lower()

            if self.logger_type == "neptune":
                from rsl_rl.utils.neptune_utils import NeptuneSummaryWriter

                self.writer = NeptuneSummaryWriter(log_dir=self.log_dir, flush_secs=10, cfg=self.cfg)
                self.writer.log_config(self.env.cfg, self.cfg, self.alg_cfg, self.policy_cfg)
            elif self.logger_type == "wandb":
                from rsl_rl.utils.wandb_utils import WandbSummaryWriter

                self.writer = WandbSummaryWriter(log_dir=self.log_dir, flush_secs=10, cfg=self.cfg)
                self.writer.log_config(self.env.cfg, self.cfg, self.alg_cfg, self.policy_cfg)
            elif self.logger_type == "tensorboard":
                from torch.utils.tensorboard import SummaryWriter

                self.writer = SummaryWriter(log_dir=self.log_dir, flush_secs=10)
            else:
                raise ValueError("Logger type not found. Please choose 'neptune', 'wandb' or 'tensorboard'.")

        # randomize initial episode lengths (for exploration)
        if init_at_random_ep_len:
            self.env.episode_length_buf = torch.randint_like(
                self.env.episode_length_buf, high=int(self.env.max_episode_length)
            )

        # start learning
        obs, extras = self.env.get_observations()
        privileged_obs = extras["observations"].get(self.privileged_obs_type, obs)
        obs, privileged_obs = obs.to(self.device), privileged_obs.to(self.device)
        self.train_mode()  # switch to train mode (for dropout for example)

        # Book keeping
        ep_infos = []
        rewbuffer = deque(maxlen=100)
        lenbuffer = deque(maxlen=100)
        cur_reward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
        cur_episode_length = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)

        # create buffers for logging extrinsic and intrinsic rewards
        if self.alg.rnd:
            erewbuffer = deque(maxlen=100)
            irewbuffer = deque(maxlen=100)
            cur_ereward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
            cur_ireward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)

        # Ensure all parameters are in-synced
        if self.is_distributed:
            print(f"Synchronizing parameters for rank {self.gpu_global_rank}...")
            self.alg.broadcast_parameters()
            # TODO: Do we need to synchronize empirical normalizers?
            #   Right now: No, because they all should converge to the same values "asymptotically".

        # Start training
        start_iter = self.current_learning_iteration
        tot_iter = start_iter + num_learning_iterations
        for it in range(start_iter, tot_iter):
            start = time.time()
            hist_encoding = it % self.dagger_update_freq == 0

            # Rollout
            with torch.inference_mode():
                for _ in range(self.num_steps_per_env):
                    # Sample actions
                    actions = self.alg.act(obs, privileged_obs, hist_encoding)
                    # Step the environment
                    obs, rewards, dones, infos = self.env.step(actions.to(self.env.device))
                    # Move to device
                    obs, rewards, dones = (obs.to(self.device), rewards.to(self.device), dones.to(self.device))
                    # perform normalization
                    obs = self.obs_normalizer(obs)
                    if self.privileged_obs_type is not None:
                        privileged_obs = self.privileged_obs_normalizer(
                            infos["observations"][self.privileged_obs_type].to(self.device)
                        )
                    else:
                        privileged_obs = obs

                    # process the step (post-step observations; RND / symmetry expect TensorDict)
                    obs_td = TensorDict(
                        {"policy": obs, "critic": privileged_obs},
                        batch_size=[obs.shape[0]],
                        device=self.device,
                    )
                    self.alg.process_env_step(obs_td, rewards, dones, infos)

                    # Extract intrinsic rewards (only for logging)
                    intrinsic_rewards = self.alg.intrinsic_rewards if self.alg.rnd else None

                    # book keeping
                    if self.log_dir is not None:
                        if "episode" in infos:
                            ep_infos.append(infos["episode"])
                        elif "log" in infos:
                            ep_infos.append(infos["log"])
                        # Flatten (N,1) tensors for per-env sums; nan_to_num avoids poisoned episode totals.
                        rew_f = rewards.squeeze(-1) if rewards.dim() > 1 else rewards
                        warn_if_nonfinite("runner.reward_step", rew_f)
                        rew_f = torch.nan_to_num(rew_f, nan=0.0, posinf=0.0, neginf=0.0)
                        if self.alg.rnd:
                            ir = intrinsic_rewards.squeeze(-1) if intrinsic_rewards.dim() > 1 else intrinsic_rewards  # type: ignore[union-attr]
                            warn_if_nonfinite("runner.intrinsic_reward_step", ir)
                            ir = torch.nan_to_num(ir, nan=0.0, posinf=0.0, neginf=0.0)
                            cur_ereward_sum += rew_f
                            cur_ireward_sum += ir
                            cur_reward_sum += rew_f + ir
                        else:
                            cur_reward_sum += rew_f
                        cur_episode_length += 1
                        don_f = dones.squeeze(-1) if dones.dim() > 1 else dones
                        idx = (don_f > 0).nonzero(as_tuple=False).view(-1)
                        if idx.numel() > 0:
                            rewbuffer.extend(cur_reward_sum[idx].detach().cpu().numpy().tolist())
                            lenbuffer.extend(cur_episode_length[idx].detach().cpu().numpy().tolist())
                            cur_reward_sum[idx] = 0
                            cur_episode_length[idx] = 0
                            if self.alg.rnd:
                                erewbuffer.extend(cur_ereward_sum[idx].detach().cpu().numpy().tolist())
                                irewbuffer.extend(cur_ireward_sum[idx].detach().cpu().numpy().tolist())
                                cur_ereward_sum[idx] = 0
                                cur_ireward_sum[idx] = 0

                stop = time.time()
                collection_time = stop - start
                start = stop
                # compute returns
                if self.training_type == "rl":
                    self.alg.compute_returns(privileged_obs)

            # update policy
            self.alg.iteration = it          # the per-hand diagnostic's cadence (read-only; no numerics)
            loss_dict = self.alg.update()
            if hist_encoding:
                print("Updating dagger...")
                self.mean_hist_latent_loss = self.alg.update_dagger()
            loss_dict['hist_latent'] = self.mean_hist_latent_loss

            stop = time.time()
            learn_time = stop - start
            self.current_learning_iteration = it
            # log info
            if self.log_dir is not None and not self.disable_logs:
                # Log information
                self.log(locals())
                # Save model
                if it % self.save_interval == 0:
                    self.save(os.path.join(self.log_dir, f"model_{it}.pt"))

            # Clear episode infos
            ep_infos.clear()
            # Save code state
            if it == start_iter and not self.disable_logs:
                # obtain all the diff files
                git_file_paths = store_code_state(self.log_dir, self.git_status_repos)
                # if possible store them to wandb
                if self.logger_type in ["wandb", "neptune"] and git_file_paths:
                    for path in git_file_paths:
                        self.writer.save_file(path)

        # Save the final model after training
        if self.log_dir is not None and not self.disable_logs:
            self.save(os.path.join(self.log_dir, f"model_{self.current_learning_iteration}.pt"))

    def learn_vision(self, num_learning_iterations, init_at_random_ep_len=False):
        if is_omni_student(self.cfg):
            # Task 4 M1b: the omni depth student runs the shared step (omni_student_step); the forward
            # student below is reached only without the flag, and is unchanged.
            return self._learn_vision_omni(num_learning_iterations, init_at_random_ep_len)
        if not isinstance(self.alg, DistillationWithExtractor):
            raise TypeError('A algorithm must be DistillationWithExtractor, not a ', self.alg)
        else:
            self.alg: DistillationWithExtractor
        if self.log_dir is not None and self.writer is None and not self.disable_logs:
            # Launch either Tensorboard or Neptune & Tensorboard summary writer(s), default: Tensorboard.
            self.logger_type = self.cfg.get("logger", "tensorboard")
            self.logger_type = self.logger_type.lower()

            if self.logger_type == "neptune":
                from rsl_rl.utils.neptune_utils import NeptuneSummaryWriter

                self.writer = NeptuneSummaryWriter(log_dir=self.log_dir, flush_secs=10, cfg=self.cfg)
                self.writer.log_config(self.env.cfg, self.cfg, self.alg_cfg, self.policy_cfg)
            elif self.logger_type == "wandb":
                from rsl_rl.utils.wandb_utils import WandbSummaryWriter

                self.writer = WandbSummaryWriter(log_dir=self.log_dir, flush_secs=10, cfg=self.cfg)
                self.writer.log_config(self.env.cfg, self.cfg, self.alg_cfg, self.policy_cfg)
            elif self.logger_type == "tensorboard":
                from torch.utils.tensorboard import SummaryWriter

                self.writer = SummaryWriter(log_dir=self.log_dir, flush_secs=10)
            else:
                raise ValueError("Logger type not found. Please choose 'neptune', 'wandb' or 'tensorboard'.")

        obs, extras = self.env.get_observations()
        additional_obs = {}
        additional_obs["delta_yaw_ok"] = extras['observations']['delta_yaw_ok'].to(self.device)
        delta_yaw_ok_mask = additional_obs["delta_yaw_ok"].reshape(self.env.num_envs).bool()
        additional_obs["depth_camera"] = extras["observations"]['depth_camera'].to(self.device)
        obs = obs.to(self.device)

        self.alg.depth_encoder.train()
        self.alg.depth_actor.train()

        self.start_learning_iteration = copy(self.current_learning_iteration)

        ep_infos = []
        lenbuffer = deque(maxlen=100)
        cur_episode_length = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)

        if self.is_distributed:
            print(f"Synchronizing parameters for rank {self.gpu_global_rank}...")
            self.alg.broadcast_parameters()

        start_iter = self.current_learning_iteration
        tot_iter = self.current_learning_iteration + num_learning_iterations
        num_pretrain_iter = 0
        for it in range(start_iter, tot_iter):
            start = time.time()
            actions_buffer = []
            delta_yaw_ok_buffer = []
            yaws_buffer = []
            for _ in range(self.depth_encoder_cfg['num_steps_per_env']):
                if self.env.unwrapped.common_step_counter %5 == 0:
                    obs_prop_depth = obs[:, :self.depth_encoder_cfg['num_prop']].clone()
                    obs_prop_depth[:, 6:8] = 0
                    depth_latent_and_yaw = self.alg.depth_encoder(additional_obs["depth_camera"].clone(), obs_prop_depth)  # clone is crucial to avoid in-place operation
                    depth_latent = depth_latent_and_yaw[:, :-2]
                    yaw = 1.5*depth_latent_and_yaw[:, -2:]
                    yaws_buffer.append(obs[:,6:8].detach() - yaw)
                with torch.no_grad():
                    actions_teacher = self.alg.policy.act_inference(obs, hist_encoding=True, scandots_latent=None)
                    delta_yaw_ok_buffer.append(delta_yaw_ok_mask.sum().item() / delta_yaw_ok_mask.numel())
                obs[delta_yaw_ok_mask, 6:8] = yaw.detach()[delta_yaw_ok_mask]
                actions_student = self.alg.depth_actor(obs, hist_encoding=True, scandots_latent=depth_latent)
                actions_buffer.append(actions_teacher.detach() - actions_student)
                
                if it < num_pretrain_iter:
                    # Step the environment
                    obs, _, dones, infos = self.env.step(actions_teacher.detach().to(self.env.device))
                    # Move to device
                    obs, dones = (obs.to(self.device), dones.to(self.device))
                else:
                    # Step the environment
                    obs, _, dones, infos = self.env.step(actions_student.detach().to(self.env.device))
                    # Move to device
                    obs, dones = (obs.to(self.device), dones.to(self.device))
                additional_obs['delta_yaw_ok'] = infos["observations"]['delta_yaw_ok']
                delta_yaw_ok_mask = additional_obs["delta_yaw_ok"].reshape(self.env.num_envs).bool()
                additional_obs['depth_camera'] = infos["observations"]['depth_camera']
                # perform normalization
                obs = self.obs_normalizer(obs)
                if self.log_dir is not None:
                    if "episode" in infos:
                        ep_infos.append(infos["episode"])
                    elif "log" in infos:
                        ep_infos.append(infos["log"])
                    # Update episode length
                    cur_episode_length += 1
                    # Clear data for completed episodes
                    # -- common
                    new_ids = (dones > 0).nonzero(as_tuple=False)
                    lenbuffer.extend(cur_episode_length[new_ids][:, 0].cpu().numpy().tolist())
                    cur_episode_length[new_ids] = 0

            stop = time.time()
            collection_time = stop - start
            start = stop
            delta_yaw_ok_percentage = sum(delta_yaw_ok_buffer) / len(delta_yaw_ok_buffer)
            actions_buffer = torch.cat(actions_buffer, dim=0)
            yaws_buffer = torch.cat(yaws_buffer, dim=0)
            loss_dict = self.alg.update_depth_actor(actions_buffer, yaws_buffer)

            stop = time.time()
            learn_time = stop - start
            self.alg.depth_encoder.detach_hidden_states()

            self.current_learning_iteration = it
            # log info
            if self.log_dir is not None and not self.disable_logs:
                # Log information
                self.log_vision(locals())
                if (it-self.start_learning_iteration < 2500 and it % self.save_interval == 0) or \
                (it-self.start_learning_iteration < 5000 and it % (2*self.save_interval) == 0) or \
                (it-self.start_learning_iteration >= 5000 and it % (5*self.save_interval) == 0):
                        self.save(os.path.join(self.log_dir, f"model_{it}.pt"))
            # Clear episode infos
            ep_infos.clear()
            # Save code state
            if it == start_iter and not self.disable_logs:
                # obtain all the diff files
                git_file_paths = store_code_state(self.log_dir, self.git_status_repos)
                # if possible store them to wandb
                if self.logger_type in ["wandb", "neptune"] and git_file_paths:
                    for path in git_file_paths:
                        self.writer.save_file(path)

        # Save the final model after training
        if self.log_dir is not None and not self.disable_logs:
            self.save(os.path.join(self.log_dir, f"model_{self.current_learning_iteration}.pt"))

    def _init_vision_writer(self) -> None:
        """The summary-writer setup of ``learn_vision`` (a copy, so the forward method stays untouched)."""
        if self.log_dir is not None and self.writer is None and not self.disable_logs:
            self.logger_type = self.cfg.get("logger", "tensorboard")
            self.logger_type = self.logger_type.lower()
            if self.logger_type == "neptune":
                from rsl_rl.utils.neptune_utils import NeptuneSummaryWriter

                self.writer = NeptuneSummaryWriter(log_dir=self.log_dir, flush_secs=10, cfg=self.cfg)
                self.writer.log_config(self.env.cfg, self.cfg, self.alg_cfg, self.policy_cfg)
            elif self.logger_type == "wandb":
                from rsl_rl.utils.wandb_utils import WandbSummaryWriter

                self.writer = WandbSummaryWriter(log_dir=self.log_dir, flush_secs=10, cfg=self.cfg)
                self.writer.log_config(self.env.cfg, self.cfg, self.alg_cfg, self.policy_cfg)
            elif self.logger_type == "tensorboard":
                from torch.utils.tensorboard import SummaryWriter

                self.writer = SummaryWriter(log_dir=self.log_dir, flush_secs=10)
            else:
                raise ValueError("Logger type not found. Please choose 'neptune', 'wandb' or 'tensorboard'.")

    def _learn_vision_omni(self, num_learning_iterations, init_at_random_ep_len=False):
        """The omni depth student's distillation loop (Task 4 pipeline step 4 / M1b, DESIGN B4).

        ``learn_vision``'s structure -- 120-step DAgger rollouts on the student's own actions, one
        ``update_depth_actor`` per iteration, the same logging / checkpoint schedule -- with every student
        computation delegated to :class:`~.omni_student_step.OmniStudentStep` (the step play.py,
        play_stream_video.py and the eval harness run). Differences from the forward loop, all by design:
        no ``delta_yaw_ok`` group and no write into obs cols 6-7 (the facing command is a command); the
        teacher label is ``act_inference`` on the true obs with its own estimator write; the student copy
        carries the constant field pair in cols 11-12 (+ history) and the estimator in 207-215; the GRU is
        reset on done rows; the yaw loss has zero weight (``yaws_buffer=None``).
        """
        if not isinstance(self.alg, DistillationWithExtractor):
            raise TypeError("the omni student needs DistillationWithExtractor, not ", self.alg)
        self._init_vision_writer()
        step = OmniStudentStep.from_runner(self)
        #: exposed for tools / tests: the one step object this loop runs
        self.omni_student_step = step

        obs, extras = self.env.get_observations()
        obs = obs.to(self.device)
        depth = step.depth_images(extras["observations"], device=self.device)

        self.alg.depth_encoder.train()
        self.alg.depth_actor.train()
        step.reset()

        self.start_learning_iteration = copy(self.current_learning_iteration)

        ep_infos = []
        lenbuffer = deque(maxlen=100)
        cur_episode_length = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)

        if self.is_distributed:
            print(f"Synchronizing parameters for rank {self.gpu_global_rank}...")
            self.alg.broadcast_parameters()

        start_iter = self.current_learning_iteration
        tot_iter = self.current_learning_iteration + num_learning_iterations
        for it in range(start_iter, tot_iter):
            start = time.time()
            actions_buffer = []
            for _ in range(self.depth_encoder_cfg['num_steps_per_env']):
                actions_teacher = step.teacher_actions(obs)
                actions_student = step.act(obs, depth, self.env.unwrapped.common_step_counter)
                actions_buffer.append(actions_teacher.detach() - actions_student)
                obs, _, dones, infos = self.env.step(actions_student.detach().to(self.env.device))
                obs, dones = (obs.to(self.device), dones.to(self.device))
                step.reset(dones)
                depth = step.depth_images(infos["observations"], device=self.device)
                obs = self.obs_normalizer(obs)
                if self.log_dir is not None:
                    if "episode" in infos:
                        ep_infos.append(infos["episode"])
                    elif "log" in infos:
                        ep_infos.append(infos["log"])
                    cur_episode_length += 1
                    new_ids = (dones > 0).nonzero(as_tuple=False)
                    lenbuffer.extend(cur_episode_length[new_ids][:, 0].cpu().numpy().tolist())
                    cur_episode_length[new_ids] = 0

            stop = time.time()
            collection_time = stop - start
            start = stop
            delta_yaw_ok_percentage = None  # no delta_yaw_ok group (log_vision skips it)
            actions_buffer = torch.cat(actions_buffer, dim=0)
            loss_dict = self.alg.update_depth_actor(actions_buffer, None)

            stop = time.time()
            learn_time = stop - start
            step.detach()

            self.current_learning_iteration = it
            if self.log_dir is not None and not self.disable_logs:
                self.log_vision(locals())
                if (it-self.start_learning_iteration < 2500 and it % self.save_interval == 0) or \
                (it-self.start_learning_iteration < 5000 and it % (2*self.save_interval) == 0) or \
                (it-self.start_learning_iteration >= 5000 and it % (5*self.save_interval) == 0):
                        self.save(os.path.join(self.log_dir, f"model_{it}.pt"))
            ep_infos.clear()
            if it == start_iter and not self.disable_logs:
                git_file_paths = store_code_state(self.log_dir, self.git_status_repos)
                if self.logger_type in ["wandb", "neptune"] and git_file_paths:
                    for path in git_file_paths:
                        self.writer.save_file(path)

        if self.log_dir is not None and not self.disable_logs:
            self.save(os.path.join(self.log_dir, f"model_{self.current_learning_iteration}.pt"))

    def log(self, locs, width=80, pad=35):
        """Tensorboard / terminal logging for teacher RL (``learn_rl``)."""
        collection_size = self.num_steps_per_env * self.env.num_envs * self.gpu_world_size
        self.tot_timesteps += collection_size
        self.tot_time += locs["collection_time"] + locs["learn_time"]
        iteration_time = locs["collection_time"] + locs["learn_time"]

        ep_string = ""
        if locs.get("ep_infos"):
            for key in locs["ep_infos"][0]:
                infotensor = torch.tensor([], device=self.device)
                for ep_info in locs["ep_infos"]:
                    if key not in ep_info:
                        continue
                    if not isinstance(ep_info[key], torch.Tensor):
                        ep_info[key] = torch.Tensor([ep_info[key]])
                    if len(ep_info[key].shape) == 0:
                        ep_info[key] = ep_info[key].unsqueeze(0)
                    infotensor = torch.cat((infotensor, ep_info[key].to(self.device)))
                value = torch.nanmean(infotensor) if infotensor.numel() > 0 else torch.tensor(float("nan"))
                if "/" in key:
                    self.writer.add_scalar(key, value, locs["it"])
                    ep_string += f"""{f'{key}:':>{pad}} {value:.4f}\n"""
                else:
                    self.writer.add_scalar("Episode/" + key, value, locs["it"])
                    ep_string += f"""{f'Mean episode {key}:':>{pad}} {value:.4f}\n"""

        denom = max(locs["collection_time"] + locs["learn_time"], 1e-8)
        fps = int(collection_size / denom)

        for key, value in locs["loss_dict"].items():
            self.writer.add_scalar(f"Loss/{key}", value, locs["it"])
        self.writer.add_scalar("Loss/learning_rate", self.alg.learning_rate, locs["it"])
        # PPO-construction telemetry (always on, RNG-free; ``PPOWithExtractor.update``).
        telemetry = dict(getattr(self.alg, "telemetry", None) or {})
        for key, value in telemetry.items():
            self.writer.add_scalar(f"PPO/{key}", value, locs["it"])
        policy = self.alg.policy
        if getattr(policy, "noise_std_type", None) == "soft":
            # the soft-std parameter is unconstrained: log the sigma the distribution actually uses
            action_std = torch.mean(policy.effective_std()).item()
        elif hasattr(policy, "std"):
            action_std = torch.mean(policy.std).item()
        elif hasattr(policy, "log_std"):
            action_std = torch.mean(torch.exp(policy.log_std)).item()
        else:
            action_std = 0.0
        self.writer.add_scalar("Policy/mean_noise_std", action_std, locs["it"])

        self.writer.add_scalar("Perf/total_fps", fps, locs["it"])
        self.writer.add_scalar("Perf/collection time", locs["collection_time"], locs["it"])
        self.writer.add_scalar("Perf/learning_time", locs["learn_time"], locs["it"])

        if len(locs.get("rewbuffer", [])) > 0:
            self.writer.add_scalar("Train/mean_reward", statistics.mean(locs["rewbuffer"]), locs["it"])
        if len(locs.get("lenbuffer", [])) > 0:
            self.writer.add_scalar("Train/mean_episode_length", statistics.mean(locs["lenbuffer"]), locs["it"])
            if self.logger_type != "wandb":
                self.writer.add_scalar(
                    "Train/mean_episode_length/time",
                    statistics.mean(locs["lenbuffer"]),
                    self.tot_time,
                )

        title = f" \033[1m Learning iteration {locs['it']}/{locs['tot_iter']} \033[0m "
        log_string = (
            f"""{'#' * width}\n"""
            f"""{title.center(width, ' ')}\n\n"""
            f"""{'Computation:':>{pad}} {fps:.0f} steps/s (collection: {locs[
                'collection_time']:.3f}s, learning {locs['learn_time']:.3f}s)\n"""
        )
        if len(locs.get("rewbuffer", [])) > 0:
            log_string += f"""{'Mean reward:':>{pad}} {statistics.mean(locs['rewbuffer']):.4f}\n"""
        for key, value in locs["loss_dict"].items():
            log_string += f"""{f'Mean {key}:':>{pad}} {value:.4f}\n"""
        for key, value in telemetry.items():
            log_string += f"""{f'PPO/{key}:':>{pad}} {value:.6g}\n"""
        if len(locs.get("lenbuffer", [])) > 0:
            log_string += f"""{'Mean episode length:':>{pad}} {statistics.mean(locs['lenbuffer']):.2f}\n"""
        log_string += ep_string
        num_learning_iterations = locs.get("num_learning_iterations", locs["tot_iter"] - locs["start_iter"])
        eta_factor = self.tot_time / (locs["it"] - locs["start_iter"] + 1) * (
            locs["start_iter"] + num_learning_iterations - locs["it"]
        )
        log_string += (
            f"""{'-' * width}\n"""
            f"""{'Total timesteps:':>{pad}} {self.tot_timesteps}\n"""
            f"""{'Iteration time:':>{pad}} {iteration_time:.2f}s\n"""
            f"""{'Time elapsed:':>{pad}} {time.strftime("%H:%M:%S", time.gmtime(self.tot_time))}\n"""
            f"""{'ETA:':>{pad}} {time.strftime("%H:%M:%S", time.gmtime(eta_factor))}\n"""
        )
        print(log_string)

    def log_vision(self, locs, width=80, pad=35):
        
        collection_size = self.num_steps_per_env * self.env.num_envs * self.gpu_world_size
        # Update total time-steps and time
        self.tot_timesteps += collection_size
        self.tot_time += locs["collection_time"] + locs["learn_time"]
        iteration_time = locs["collection_time"] + locs["learn_time"]

        ep_string = ""
        if locs["ep_infos"]:
            for key in locs["ep_infos"][0]:
                infotensor = torch.tensor([], device=self.device)
                for ep_info in locs["ep_infos"]:
                    # handle scalar and zero dimensional tensor infos
                    if key not in ep_info:
                        continue
                    if not isinstance(ep_info[key], torch.Tensor):
                        ep_info[key] = torch.Tensor([ep_info[key]])
                    if len(ep_info[key].shape) == 0:
                        ep_info[key] = ep_info[key].unsqueeze(0)
                    infotensor = torch.cat((infotensor, ep_info[key].to(self.device)))
                value = torch.nanmean(infotensor) if infotensor.numel() > 0 else torch.tensor(float("nan"))
                # log to logger and terminal
                if "/" in key:
                    self.writer.add_scalar(key, value, locs["it"])
                    ep_string += f"""{f'{key}:':>{pad}} {value:.4f}\n"""
                else:
                    self.writer.add_scalar("Episode/" + key, value, locs["it"])
                    ep_string += f"""{f'Mean episode {key}:':>{pad}} {value:.4f}\n"""
        
        fps = int(collection_size / (locs["collection_time"] + locs["learn_time"]))

        # -- Losses
        for key, value in locs["loss_dict"].items():
            self.writer.add_scalar(f"Loss_depth/{key}", value, locs["it"])
        self.writer.add_scalar("Loss/learning_rate", self.alg.learning_rate, locs["it"])
        if locs.get('delta_yaw_ok_percentage') is not None:  # (None: the omni student, no delta_yaw_ok group)
            self.writer.add_scalar('Loss_depth/delta_yaw_ok_percent', locs['delta_yaw_ok_percentage'], locs["it"]) 


        self.writer.add_scalar("Perf/total_fps", fps, locs["it"])
        self.writer.add_scalar("Perf/collection time", locs["collection_time"], locs["it"])
        self.writer.add_scalar("Perf/learning_time", locs["learn_time"], locs["it"])

        if len(locs.get("lenbuffer", [])) > 0:
            self.writer.add_scalar("Train/mean_episode_length", statistics.mean(locs["lenbuffer"]), locs["it"])
            if self.logger_type != "wandb":  # wandb does not support non-integer x-axis logging
                self.writer.add_scalar(
                    "Train/mean_episode_length/time",
                    statistics.mean(locs["lenbuffer"]),
                    self.tot_time,
                )
        str = f" \033[1m Learning iteration {locs['it']}/{locs['tot_iter']} \033[0m "

        if len(locs.get("lenbuffer", [])) > 0:
            log_string = (
                f"""{'#' * width}\n"""
                f"""{str.center(width, ' ')}\n\n"""
                f"""{'Computation:':>{pad}} {fps:.0f} steps/s (collection: {locs[
                    'collection_time']:.3f}s, learning {locs['learn_time']:.3f}s)\n"""
            )
            # -- Losses
            for key, value in locs["loss_dict"].items():
                log_string += f"""{f'Mean {key} loss:':>{pad}} {value:.4f}\n"""
            # -- episode info
            log_string += f"""{'Mean episode length:':>{pad}} {statistics.mean(locs['lenbuffer']):.2f}\n"""
        else:
            log_string = (
                f"""{'#' * width}\n"""
                f"""{str.center(width, ' ')}\n\n"""
                f"""{'Computation:':>{pad}} {fps:.0f} steps/s (collection: {locs[
                    'collection_time']:.3f}s, learning {locs['learn_time']:.3f}s)\n"""
                + (f"""{'Delta yaw ok percentage:':>{pad}} {locs['delta_yaw_ok_percentage']:.4f}\n"""
                   if locs.get('delta_yaw_ok_percentage') is not None else "")

            )
            for key, value in locs["loss_dict"].items():
                log_string += f"""{f'{key}:':>{pad}} {value:.4f}\n"""
        log_string += ep_string
        log_string += (
            f"""{'-' * width}\n"""
            f"""{'Total timesteps:':>{pad}} {self.tot_timesteps}\n"""
            f"""{'Iteration time:':>{pad}} {iteration_time:.2f}s\n"""
            f"""{'Time elapsed:':>{pad}} {time.strftime("%H:%M:%S", time.gmtime(self.tot_time))}\n"""
            f"""{'ETA:':>{pad}} {time.strftime("%H:%M:%S", time.gmtime(self.tot_time / (locs['it'] - locs['start_iter'] + 1) * (
                               locs['start_iter'] + locs['num_learning_iterations'] - locs['it'])))}\n"""
        )
        print(log_string)

    def save(self, path: str, infos=None):
        # -- Save model
        saved_dict = {
            "model_state_dict": self.alg.policy.state_dict(),
            'estimator_state_dict': self.alg.estimator.state_dict(),
            "optimizer_state_dict": self.alg.optimizer.state_dict(),
            "iter": self.current_learning_iteration,
            "alg_state": self.alg.resume_state(),
            "infos": infos,
        }
        # -- Save RND model if used
        if self.alg.rnd:
            saved_dict["rnd_state_dict"] = self.alg.rnd.state_dict()
            saved_dict["rnd_optimizer_state_dict"] = self.alg.rnd_optimizer.state_dict()
        # -- Save observation normalizer if used
        if self.empirical_normalization:
            saved_dict["obs_norm_state_dict"] = self.obs_normalizer.state_dict()
            saved_dict["privileged_obs_norm_state_dict"] = self.privileged_obs_normalizer.state_dict()
        if self.depth_encoder_cfg is not None :
            saved_dict['depth_encoder_state_dict'] = self.alg.depth_encoder.state_dict()
            saved_dict['depth_actor_state_dict'] = self.alg.depth_actor.state_dict()
        # -- the omni student's camera layout, for a non-v0 rig only (v0 checkpoints are unchanged; load() reads
        #    a checkpoint without it as the v0 layout -- omni_student_step.check_checkpoint_layout)
        if is_omni_student(self.cfg):
            layout = camera_layout(self.cfg["depth_encoder"])
            if layout["rig"] != OMNI_V0_RIG:
                saved_dict[OMNI_LAYOUT_KEY] = layout
        # -- the omni observation-layout record, for layout v2 only (v1 checkpoints are unchanged)
        obs_record = obs_layout_record(self.cfg)
        if obs_record is not None:
            saved_dict[OBS_LAYOUT_CKPT_KEY] = obs_record
        # -- the critic-only observation group's record, only with one (every other checkpoint is unchanged)
        critic_record = critic_obs_record(self.cfg)
        if critic_record is not None:
            saved_dict[CRITIC_OBS_CKPT_KEY] = critic_record
        # save model
        torch.save(saved_dict, path)

        # upload model to external logging service
        if self.logger_type in ["neptune", "wandb"] and not self.disable_logs:
            self.writer.save_model(path, self.current_learning_iteration)

    def load(self, path: str, load_optimizer: bool = True):
        loaded_dict = torch.load(path, weights_only=False)
        # the checkpoint's observation layout (absent = v1) must be this cfg's (absent = v1), before any shape error
        check_checkpoint_obs_layout(loaded_dict, self.cfg, source=str(path))
        # ... and its critic-group record (absent = none) this cfg's (absent = none), before the strict critic load
        check_checkpoint_critic_obs(loaded_dict, self.cfg, source=str(path))
        if is_omni_student(self.cfg):
            # a student checkpoint must have been trained on this cfg's camera layout (rig, groups, shape and every
            # camera knob); a teacher checkpoint (no depth encoder) is not checked
            check_checkpoint_layout(loaded_dict, self.cfg, source=str(path))
        resumed_training = self.alg.policy.load_state_dict(loaded_dict["model_state_dict"])
        self.alg.estimator.load_state_dict(loaded_dict['estimator_state_dict'])
        if self.alg.rnd:
            self.alg.rnd.load_state_dict(loaded_dict["rnd_state_dict"])
        if self.empirical_normalization:
            if resumed_training:
                self.obs_normalizer.load_state_dict(loaded_dict["obs_norm_state_dict"])
                self.privileged_obs_normalizer.load_state_dict(loaded_dict["privileged_obs_norm_state_dict"])
            else:
                self.privileged_obs_normalizer.load_state_dict(loaded_dict["obs_norm_state_dict"])
        if self.depth_encoder_cfg is not None:
            if 'depth_encoder_state_dict' not in loaded_dict:
                warnings.warn("'depth_encoder_state_dict' key does not exist, not loading depth encoder...")
            else:
                print("Saved depth encoder detected, loading...")
                self.alg.depth_encoder.load_state_dict(loaded_dict['depth_encoder_state_dict'])
            if 'depth_actor_state_dict' in loaded_dict:
                print("Saved depth actor detected, loading...")
                self.alg.depth_actor.load_state_dict(loaded_dict['depth_actor_state_dict'])
            else:
                print("No saved depth actor, Copying actor critic actor to depth actor...")
                self.alg.depth_actor.load_state_dict(self.alg.policy.actor.state_dict())

        if load_optimizer and resumed_training:
            # -- algorithm optimizer
            self.alg.optimizer.load_state_dict(loaded_dict["optimizer_state_dict"])
            # -- RND optimizer if used
            if self.alg.rnd:
                self.alg.rnd_optimizer.load_state_dict(loaded_dict["rnd_optimizer_state_dict"])
            # -- algorithm training state (priv_reg schedule counter, adaptive LR, estimator /
            #    history-encoder / depth optimizers); without it every resume restarts them
            if self.cfg.get("resume_alg_state", True):
                self._load_alg_state(loaded_dict)
            # -- the schedule's LR into the freshly loaded optimizer(s): a fixed / epoch_kl run
            #    resuming from ANY checkpoint (an adaptive head's floor LR included) trains at its
            #    own LR, not the saved one (no-op for the adaptive schedule; PPO-construction fix 5a)
            if isinstance(self.alg, PPOWithExtractor):
                self.alg.apply_configured_learning_rates()
        # -- load current learning iteration
        if resumed_training:
            self.current_learning_iteration = loaded_dict["iter"]
        return loaded_dict["infos"]

    def _load_alg_state(self, loaded_dict: dict) -> None:
        state = loaded_dict.get("alg_state")
        if isinstance(self.alg, PPOWithExtractor) and (state is None or "counter" not in state):
            # Checkpoint saved before ``alg_state`` existed (or by the distillation runner): rebuild
            # the counter an uninterrupted run would have reached, and take the adaptive LR from the
            # policy optimizer, whose param groups carry it at save time.
            state = {
                "counter": updates_through_iteration(loaded_dict["iter"], self.dagger_update_freq),
                "learning_rate": self.alg.optimizer.param_groups[0]["lr"],
            }
        if state is None:
            return
        self.alg.load_resume_state(state)
        if isinstance(self.alg, PPOWithExtractor):
            print(
                f"[INFO]: Restored algorithm state: counter {self.alg.counter}, "
                f"learning_rate {self.alg.learning_rate:.3g}"
            )

    def get_estimator_inference_policy(self, device=None):
        self.alg: PPOWithExtractor
        self.alg.estimator.eval() # switch to evaluation mode (dropout for example)
        if device is not None:
            self.alg.estimator.to(device)
        return self.alg.estimator
    
    def get_depth_encoder_inference_policy(self, device=None):
        self.alg.depth_encoder.eval()
        if device is not None:
            self.alg.depth_encoder.to(device)
        return self.alg.depth_encoder

    def get_inference_policy(self, device=None):
        self.eval_mode()  # switch to evaluation mode (dropout for example)
        if device is not None:
            self.alg.policy.to(device)
        policy = self.alg.policy.act_inference
        if self.cfg["empirical_normalization"]:
            if device is not None:
                self.obs_normalizer.to(device)
            policy = lambda x: self.alg.policy.act_inference(self.obs_normalizer(x))  # noqa: E731
        return policy

    def get_inference_depth_policy(self, device=None):
        self.eval_mode()  # switch to evaluation mode (dropout for example)
        if device is not None:
            self.alg.depth_actor.to(device)
        policy = self.alg.depth_actor
        if self.cfg["empirical_normalization"]:
            if device is not None:
                self.obs_normalizer.to(device)
            policy = lambda x: self.alg.depth_actor(self.obs_normalizer(x))  # noqa: E731
        return policy
