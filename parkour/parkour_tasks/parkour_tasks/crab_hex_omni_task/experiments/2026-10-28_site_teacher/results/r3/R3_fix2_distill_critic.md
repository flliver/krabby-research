# R3 fix 2: the distillation runner sizes a critic-armed teacher's critic (Student-Play load fix)

Context: CHARTER 2026-10-29 "PF2 PASS; the Student-Play load check FAILS; decision: product fix before R4", sequence
step 1 (fix + CPU tests) and step 2 (C1 re-run, C2-C7 import check). CPU only (`CUDA_VISIBLE_DEVICES=`), no Kit, no
GPU, no git writes. Tree: worktree sen0581-cameras, HEAD `1bdd3c6e` + this uncommitted change. Only
`parkour/scripts/rsl_rl/modules/on_policy_runner_with_extractor.py` (product) and `tests/unit/test_site_critic_obs.py`
(tests) were edited.

**Verdict: fix in place, the new tests PASS (including PF2's real p3a head `model_196.pt` and the real T*), C1 PASS.
The only failures are the 10 known environmental ones and the 43 known collection errors. C2-C7 do not import the
runner.** Next (CHARTER step 3, not done here): commit (code_sha moves), re-lock both specs, offline_checks, then the GPU
Student-Play check row and R4.

## 1. Defect (reproduced on CPU)

On `Isaac-Crab-Hex-Omni-Student-Play-v0 --policy-role teacher`, the eval builds the runner from the STUDENT cfg
(`DistillationWithExtractor`, so training_type "distillation"). That branch only takes a `teacher` group, so with
`KRABBY_SITE_CRITIC_OBS=1` it calls `check_critic_obs_width(record, 1924, None)` and raises "... but the env has none".
Without that check, the critic would be built at 1924 and the strict load of `critic.0.weight` (512 x 1928) would
fail. `test_pre_fix_module_reproduces_the_pf2_failure` loads the `1bdd3c6e` modules from git and reproduces the
exact PF2 ValueError.

## 2. Diff (product)

```diff
@@ -233,14 +233,30 @@ class OnPolicyRunnerWithExtractor(OnPolicyRunner):
             num_privileged_obs = extras["observations"][self.privileged_obs_type].shape[1]
         else:
             num_privileged_obs = num_obs
-        # NOTE(site teacher PLAN_rev1 rec 7): a critic-group record must match the env's critic group (no record: no-op)
-        check_critic_obs_width(critic_obs_record(train_cfg), num_obs,
-                               num_privileged_obs if self.privileged_obs_type == "critic" else None)
+        # NOTE(site teacher CHARTER 2026-10-29, the Student-Play load fix): the policy's critic input width. It is
+        # num_privileged_obs everywhere EXCEPT a distillation runner whose cfg carries a critic record on an env with
+        # a ``critic`` group (a critic-armed teacher on Student-Play, ``--policy-role teacher``): there the critic is
+        # sized from that group, so the strict load of the teacher's critic (policy + extra_dim wide) succeeds.
+        # num_privileged_obs itself is NOT changed: in a distillation runner it sizes only the privileged-obs
+        # normalizer (empirical_normalization is off in every omni cfg; the distillation loops never apply it) and
+        # init_storage, which the distillation branch never reaches (depth_encoder_cfg is set, and
+        # DistillationWithExtractor has no storage) -- so passing the width to the policy constructor alone keeps
+        # every other consumer byte-for-byte. The RL branch and a distillation cfg without a record are unchanged.
+        num_policy_critic_obs = num_privileged_obs
+        critic_record = critic_obs_record(train_cfg)
+        if self.training_type == "distillation" and critic_record is not None and "critic" in extras["observations"]:
+            num_policy_critic_obs = extras["observations"]["critic"].shape[1]
+            check_critic_obs_width(critic_record, num_obs, num_policy_critic_obs)
+        else:
+            # NOTE(site teacher PLAN_rev1 rec 7): a critic-group record must match the env's critic group (no record:
+            # no-op)
+            check_critic_obs_width(critic_record, num_obs,
+                                   num_privileged_obs if self.privileged_obs_type == "critic" else None)
         estimator_class = eval(self.estimator_cfg.pop("class_name"))
         estimator: DefaultEstimator = estimator_class(**self.estimator_cfg).to(self.device)
         policy_class = self._resolve_policy_class(self.policy_cfg.pop("class_name"))
         policy: ActorCriticRMA = policy_class(
-                                             num_privileged_obs, self.env.num_actions, **self.policy_cfg
+                                             num_policy_critic_obs, self.env.num_actions, **self.policy_cfg
                                             ).to(self.device)
```

What stays as it was:
- The `else` branch is the old call with the same arguments: the RL branch, a distillation cfg without a record, and
  distillation with a record but no `critic` group, which still raises the same ValueError.
- `privileged_obs_type` and `num_privileged_obs` are unchanged.
- `check_checkpoint_critic_obs` in `runner.load` is untouched.
- The actor is sized from `policy_cfg["actor"]`, never from the first constructor argument, so only `critic.0.weight`
  changes width.

## 3. Storage / normaliser reasoning: the critic width goes to the policy constructor only

`num_privileged_obs` has three consumers after construction:

1. **`alg.init_storage(..., [num_privileged_obs], ...)`.** It runs only when `depth_encoder_cfg is None`. A
   distillation cfg always sets `depth_encoder` (the omni and forward student runner cfgs). `DistillationWithExtractor`
   (distillation_with_extractor.py) has no `init_storage` and no storage at all; the distillation loop is
   `learn_vision` / `_learn_vision_omni` and keeps its own action buffers. So distillation never sizes storage, and
   only the RL branch does, where nothing changed.
2. **`privileged_obs_normalizer`.** It is EmpiricalNormalization over `num_privileged_obs` only when
   `empirical_normalization` is on, which it is not in any omni runner cfg: the agent.yaml dumps of PF2 p3a and the
   S81ST student both say false. Otherwise it is Identity. The distillation loops never apply it, and
   `OmniStudentStep.from_runner` refuses empirical normalisation. If someone armed it on a critic-armed teacher, the
   load of the checkpoint's 1928-wide `privileged_obs_norm_state_dict` would fail loudly on shape, not silently.
   Leaving it unchanged keeps the distillation runner byte-for-byte for every cfg.
3. **`learn_rl`'s rollouts.** They are RL-only.

The policy's critic is the only consumer whose shape has to match the checkpoint, because `load_state_dict` is
strict. So only the constructor argument changes. `test_distillation_runner_sizes_the_critic_from_the_critic_group`
asserts that the normaliser is still Identity. `test_unchanged_paths_are_bitwise_the_pre_fix_runner[rl-*]` asserts
that the RL storage shapes (observations policy/critic, actions, values) equal the pre-fix module's.

The critic width does not affect eval actions: the teacher role calls `get_inference_policy`, which is `act_inference`
(actor only).

## 4. Tests added (tests/unit/test_site_critic_obs.py, 14 new; file 25 -> 39, all PASS)

The tests build the REAL runner constructor and `load()` on a stand-in env (`_GroupsEnv`: policy group, plus
`critic` = policy + extra). The train dicts mirror the omni student and teacher `agent.yaml` dumps (`_train_dict`):
- student: `DistillationWithExtractor` + the K = 4 v0 `RecurrentMultiDepthBackbone`, `omni_student`;
- teacher: `PPOWithExtractor`.

Both use `CrabHexActorCriticRMA` soft-std with 512/256/128 heads, v2 sizes and record from `obs_layout`, and the
critic record from the runner cfgs' own `_apply_critic_obs` armed with `KRABBY_SITE_CRITIC_OBS=1`. The runner class is
an `OnPolicyRunnerCrabHex` equivalent; `test_crab_runner_only_resolves_the_policy_class` checks that the real class
body is the resolver only. isaaclab is not importable on CPU (no `pxr`), so the configclass itself is not instantiated.

| requirement | test | result |
|---|---|---|
| (1) distillation runner from the student cfg + record + critic group sizes the critic 1928, actor untouched | `test_distillation_runner_sizes_the_critic_from_the_critic_group` | PASS |
| (1) strict load of a synthetic critic-armed teacher (RL-runner save), every tensor equal, actor forward == RL-runner-loaded, depth actor = loaded actor | `test_distillation_runner_strictly_loads_a_critic_armed_teacher` | PASS |
| (1) the REAL PF2 p3a head `model_196.pt` (CPU copy): strict load through the eval's `runner.load(path)` (load_optimizer=True), policy + estimator tensors == checkpoint, actor forward == RL-runner-loaded | `test_distillation_runner_strictly_loads_the_real_pf2_p3a_head` (skips if the untracked run dir is absent; ran here) | PASS |
| the defect, pre-fix | `test_pre_fix_module_reproduces_the_pf2_failure` (`1bdd3c6e` modules via `git show`) | PASS (raises "but the env has none") |
| (2) no record, no critic group: critic = 1149; synthetic T*-like + REAL T* `model_25992.pt` load, actor == RL runner's | `test_distillation_without_the_record_loads_tstar_as_before` | PASS |
| (2) no record but a critic group in the env: still ignored (critic = policy 1924) | `test_distillation_with_a_critic_group_but_no_record_is_unchanged` | PASS |
| (3) record, env without `critic`: the existing ValueError; wrong-width group: the width error | `test_record_without_a_critic_group_still_raises` | PASS |
| (2)+(4) seeded construction bitwise the pre-fix module's (policy, estimator, depth actor, depth encoder), same privileged_obs_type / normaliser type, RL storage shapes | `test_unchanged_paths_are_bitwise_the_pre_fix_runner[student-v1, student-v2, student-v2-group-no-record, rl-v1, rl-v2-armed, rl-v2-group-no-record]` | 6 PASS |
| runner class route | `test_crab_runner_only_resolves_the_policy_class` | PASS |
| (4) existing tests | the 25 pre-existing tests in the file | PASS |

`runner.load` uses `torch.load` without `map_location`, so the tests load from a CPU copy (`_cpu_copy`, in tmp_path).
The source checkpoints are only read.

## 5. C1 re-run (CPU; `PYTHONPATH=<wt>/parkour/parkour_tasks:<wt>/parkour`, `isaac_venv` python -B -m pytest -q -p no:cacheprovider)

| suite | result |
|---|---|
| `tests/unit/test_site_*.py` (cwd tests/unit) | **679 passed, 1 skipped** (was 665 + 14 new) |
| `test_task4_*.py` (6 files) | **283 passed, 18 skipped** |
| `test_task4_pipeline.py` alone | **87 passed, 9 skipped** |
| campaign tools: omni candidates, omni gate, omni phases, omni resolution, policy_of_record_omni, sn_dagger, sn_dagger_loop, omni_phase2_tooling | **943 passed, 29 skipped** |
| whole `tests/unit --continue-on-collection-errors -rfE` (511 s) | **6220 passed, 211 skipped, 10 failed, 43 errors** |

Whole-directory failures, all known and pre-existing:
- 7 `firmware/test_mcu_port.py::TestDefaultPort::*` (no `serial`);
- 3 dose-smoke `test_crab_hex_omni_{formation,stroke_cat,stroke_cat_t3}_dose_smoke.py::test_stage_checkpoint_matches_the_manifest_and_the_file_on_disk`
  (model_2999.pt not in this worktree's logs);
- 43 collection errors in hal/, firmware/, controller/, teleop/, data_collection/ and test_zero_copy /
  test_observation_types / test_compute_parkour_{policy,model_definition} (zmq / serial / aiortc).

Nothing else failed. **C1 PASS.** Log:
`/tmp/claude-1000/-home-nickmagus-krabby-krabby-research/f57d7025-4aef-4989-b72c-be2878927e96/scratchpad/c1_whole.log`.

## 6. C2-C7 import check (57 files: `scripts/*.py`, `results/replan/scripts/*.py`, `chain/*.py`)

`grep -ln "on_policy_runner_with_extractor|OnPolicyRunnerWithExtractor|OnPolicyRunnerCrabHex|runner_factory|crab_on_policy_runner|make_on_policy_runner"`:

- `results/replan/scripts/stand_audit.py`: string literals only, in a report dict at lines 77 and 81 that cite stale
  line numbers. No import.
- `scripts/teacher_load.py` (used by `scripts/probes.py`): `modules()` imports the crab actor-critic and the estimator,
  and builds no runner. It loads the `modules` package through its `__init__.py`, and that `__init__` runs
  `from .on_policy_runner_with_extractor import *`. So the runner MODULE is executed at import time, but only for its
  top-level definitions; neither script constructs a runner. The change sits inside `OnPolicyRunnerWithExtractor.__init__`,
  so it cannot change what these scripts compute. It does move code_sha, which the CHARTER's step 3 re-lock handles.
- No other file matches.

So C2-C7 need no re-run for this change.
