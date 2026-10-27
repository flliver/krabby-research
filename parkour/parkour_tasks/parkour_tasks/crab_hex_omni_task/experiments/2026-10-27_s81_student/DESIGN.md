# Design: rig `M_ZED_S2_E1` and the two-branch depth student (PLAN steps 1–2)

The interface both steps build against. Paths: OMNI = `parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task`,
MOD = `parkour/scripts/rsl_rl/modules`. Everything is default off: with `KRABBY_OMNI_CAMERA_RIG` unset / `v0`, every
v0 process (train, play, eval, export) behaves bitwise as before.

## Names and frames

Camera names follow v0's convention, which is the **sim body frame with the ZED end (+x) as front**: v0 `left` is +y,
`right` is −y, `rear` is −x (`omni_student_spec._CAMERAS`). The campaign's hardware labels are the opposite (`hwright`
= +y, `hwfront` = −x; `crab.usda` is rotated 180°). Each new role records both.

| K | role | scene attr | obs group | sim side | hw label (targets) | lens (m) | yaw | pitch | source |
|---|---|---|---|---|---|---|---|---|---|
| 0 | front (ZED 2i) | `depth_camera_front` | `depth_front` | +x | — | v0 exactly | 0 | 55 | v0, untouched |
| 1 | `s81_left` | `depth_camera_s81_left` | `depth_s81_left` | +y | `hwright` | (−0.146, +0.55, −0.184) | +70 | 60 | S2 `hwleft` rotated 180° about z |
| 2 | `s81_right` | `depth_camera_s81_right` | `depth_s81_right` | −y | `hwleft` | (−0.146, −0.55, −0.184) | −70 | 60 | S2 `hwright` rotated 180° about z |
| 3 | `s81_rear` | `depth_camera_s81_rear` | `depth_s81_rear` | −x | `hwfront` | (−0.381, 0, −0.133) | 180 | 60 | `end_pose("E1", "hwfront")` |

Rotation 180° about z: `(x, y, z) -> (-x, -y, z)`, `yaw -> wrap(yaw + 180)` into (−180, 180]. The rotated S2 poses must
equal `probes/cams.json` (`S2rot|hwright` = K1, `S2rot|hwleft` = K2) exactly. Toe 20 / pitch 60 = S2 nominal.

## Step 1 — rig (OMNI `config/crab_hex/omni_camera_s81.py`, `omni_s81_rig.py`, `omni_student_spec.py`)

- `omni_camera_s81`: `MIXED_RIGS = ("M_ZED_S2_E1",)`, added to `RIG_CHOICES` (`parse_camera_rig` accepts it; every
  `KRABBY_OMNI_S81_*` knob is valid under it). A pure `rotated_side_pose(candidate, sim_side)` and
  `mixed_rig_cameras(rig, *, fov, targets) -> {role: spec}` in K order (roles 1–3; the spec dict has the same keys as
  `rig_cameras` entries: camera_spec fields + `role`, `hw`, `candidate`, `attr`, `group`, `toe_deg`, `targets`).
  `targets_for(hw, mode)` with the hw label in the table.
- Pure layout function, the one source the student side reads:
  `student_layout(environ) -> dict` =
  `{"rig", "depth_groups", "s81_groups", "s81_shape", "camera_knobs"}`:
  - v0: `rig "v0"`, `depth_groups` = the four v0 groups, `s81_groups` = `[]`, `s81_shape` = `None`,
    `camera_knobs` = `parse_camera_knobs(environ)`;
  - `M_ZED_S2_E1`: `depth_groups` = `["depth_front"]`, `s81_groups` = the three in K order,
    `s81_shape` = `[2, 100 // binn, 100 // binn]`, `camera_knobs` = all nine parsed values;
  - an `R_*` / `C0` rig: raise (no student layout for the four-SEN0581 probe rigs).
  Lists and plain types only (it is dumped into `params/agent.yaml` and the checkpoint).
- `cameras_s81.yaml` (campaign dir) gets the mixed rig too, and `SPEC_VERSION` moves to `s81-v2` in both; the
  existing yaml-vs-module pin test covers it.
- `omni_student_spec.check_scene_cameras(scene, names=CAMERA_NAMES)`: default unchanged; `names=("front",)` checks the
  ZED alone.
- `omni_s81_rig.apply_s81_rig(cfg, environ)` for a mixed rig:
  - keep `scene.depth_camera_front` and `observations.depth_front` as built; set the front camera's `update_period`
    to the policy step exactly as the v0 path does (`_apply_student_sensors`), with the same 0.02 s check;
  - set `depth_camera_left/right/rear` and `depth_left/right/rear` to None;
  - add the three phased s81 cameras + `S81DepthGroupCfg` groups (same builder, term and knobs as the `R_*` rigs;
    `rng_salt` = the attr);
  - extrinsic event on the three s81 attrs only (never the ZED); no other event may name any camera (front included);
  - tripwire: v0 front via `check_scene_cameras(scene, names=("front",))`, v0 left / right / rear gone, the three
    s81 cameras as `mixed_rig_cameras` (pose, axes, grid, apertures, cast, clipping, targets, data types, timing);
  - the `[S81]` / `[KNOB] ... consumed` print lines as for `R_*`.
- `refuse_rig_off_student` unchanged (it already keys on `depth_camera_front`).
- CPU tests (`tests/unit/test_s81_cameras.py`): poses vs `cams.json` literals; axes; the v0 front spec untouched;
  knob parsing; `student_layout` for v0 / mixed / BINN 2 / refused rigs; the mixed builder against the existing
  IsaacLab stand-ins (the v0 front object kept identical, the three removed, events, tripwire raises on a drifted
  pose); the v0 path still never imports the Isaac-side module.

## Step 2 — student (MOD and OMNI `config/crab_hex/agents/rsl_rl_ppo_cfg.py`)

- **Agent cfg** `CrabHexOmniRslRlDepthEncoderCfg`: new fields `camera_rig` ("v0"), `depth_groups` (the v0 four),
  `s81_groups` (()), `s81_shape` (None / ()), `camera_knobs` (dict, parsed defaults). `CrabHexOmniStudentPPORunnerCfg.
  __post_init__` fills them from `omni_camera_s81.student_layout(os.environ)` (path-loaded like `omni_student_spec`);
  for a mixed rig it also sets `encoder_class_name = "RecurrentMixedDepthBackbone"` and `num_cameras` = 1 + 3. v0
  values = today's (the new keys appear in `agent.yaml`; nothing reads them on the v0 path).
- **Encoder** `RecurrentMixedDepthBackbone(base_backbone, depth_cfg)` in `feature_extractors/depth_backbone.py`,
  exported like the others; `RecurrentMultiDepthBackbone` is NOT edited.
  - `base_backbone` (the 1-channel 58 × 87 conv `DistillationWithExtractor` already builds) encodes the
    `depth_groups` images (K_a = 1); `s81_backbone = S81DepthStem(c, r, w, out=32)` encodes the `s81_groups` (K_b = 3,
    one shared stem): `Conv2d(c, 32, 5) → MaxPool2d(2) → ELU → Conv2d(32, 64, 3) → MaxPool2d(2) → ELU → Flatten →
    Linear(flat, 128) → ELU → Linear(128, 32) → ELU`, `flat` from a no-grad dummy pass at init (64 × 23 × 23 at 100 ×
    100; 64 × 10 × 10 at 50 × 50).
  - input `depth = (mono (N, K_a, 58, 87), s81 (N, K_b, c, r, w))`; features = cat(mono feats, s81 feats) in group
    order → `combination_mlp(32 K + num_prop → 128 → 32)` → GRU(32 → 512) → `output_mlp(512 → 32, tanh)`, the v0 tail.
  - `step`, `forward`, `reset`, `detach_hidden_states`, `grad_checkpoint` (both stems) as the v0 class.
- **Step** `omni_student_step.OmniStudentStep`: `groups` (mono) and new `s81_groups` (default `()`); `from_runner`
  reads both from `runner.cfg["depth_encoder"]` (defaults = v0). With `s81_groups` empty everything is today's code
  path. Mixed: `depth_images()` returns the tuple (stack the s81 groups to `(N, K_b, c, r, w)`, checked against
  `s81_shape`); `zero_depth` zeros both; `act()` accepts a Mapping, a v0 tensor or the tuple; the K check covers
  K_a + K_b.
- **Layout / knob assert** (`on_policy_runner_with_extractor.py`): `save()` adds `omni_camera_layout` (the cfg's
  `student_layout` dict) to the checkpoint for a non-v0 layout only (v0 checkpoints unchanged). `load()` on an omni
  student cfg: the saved layout (or the implied v0 layout when the key is absent and the checkpoint has
  `depth_encoder_state_dict`; skip for a teacher checkpoint without it) must equal the cfg's layout — rig, groups,
  shape and all nine knobs — else raise naming the differing fields. This is what makes a same-shape sensor-model
  mismatch between training and eval loud; the eval harness is not edited.
- **Export** `omni_student_export.py`: layout-driven. v0 output (files and `omni_student_io.json`) byte-identical to
  today. Mixed: the encoder graph takes `(depth_image (1, K_a, 58, 87), depth_s81 (1, K_b, c, r, w), proprioception,
  h_in)`; io json adds `s81_camera_groups`, `depth_s81`, `s81_normalisation` (channel 0 = `clip((d − 0.15) /
  (far_run − 0.15), 0, 1)` on valid pixels else 0; channel 1 = valid), `camera_rig`, `camera_knobs`; `camera_groups`
  = the mono groups. `zero_depth` recorded as today.
- **Call sites**: trainer `_learn_vision_omni`, `play.py`, `play_stream_video.py` and the harness already go through
  `OmniStudentStep` (Mapping or `depth_images()` output), so they need no change beyond what the step accepts; verify.
- CPU tests (`tests/unit/test_task4_student.py`): mixed encoder shapes and gradients into both stems; zero_depth on
  both inputs; `step()` = `forward()`; the v0 encoder's `state_dict` keys / shapes and a seeded forward unchanged (pin
  the value from the unedited code first); `OmniStudentStep` mixed end to end with stand-in nets; the save / load
  layout assert (knob mismatch raises, v0 checkpoint under v0 loads, v0 checkpoint under the mixed rig raises,
  teacher checkpoint skips); export round trip for the mixed layout (TorchScript vs eager, ONNX written and checked
  with `onnx.checker`, as the existing export tests do) and v0 io json unchanged.
