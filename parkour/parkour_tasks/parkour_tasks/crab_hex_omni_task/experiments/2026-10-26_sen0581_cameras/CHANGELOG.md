# SEN0581 camera campaign — changelog

Code and config changes made by this campaign (2026-10-26 / 27). All default OFF: with `KRABBY_OMNI_CAMERA_RIG`
unset or `v0`, the omni student path is unchanged (step 5: the campaign code reproduces a clean origin/main replay
of an F19 student eval row bitwise).

## Added
- `config/crab_hex/omni_camera_s81.py` — pure-Python SEN0581 registry: sensor constants (mirrors `cameras_s81.yaml`),
  candidate mounts S0–S4 / E1–E2 / C0, the 8 `R_<S>_<E>` rigs, ray-target lists, knob parsers, the s81 tripwire,
  `refuse_rig_off_student`.
- `config/crab_hex/omni_s81_rig.py` — builds an s81 rig into the student scene / observation / event cfgs
  (`apply_s81_rig`), and probe cameras (`add_probe_cameras`, `probe_camera`).
- `mdp/omni_s81_camera.py` — `PhasedMultiMeshRayCasterCamera`: per-(env, camera) capture clock U(10, 19) Hz with a
  random phase, frame drops, capture bookkeeping, incidence cosine.
- `mdp/omni_s81_math.py` — the D4 corruption stack (mixed pixels, scale / bias, σ0 + k·d² noise, grazing and random
  dropout, near / far gates, UNIT=0 quantisation), masked 2×2 binning, normalisation, the latency frame ring.
- `mdp/omni_s81_depth.py` — the `s81_depth_image` observation term (2 channels: normalised depth + valid mask,
  per-episode draws, latency delivery) and the `s81_extrinsic_jitter` reset event (±5 mm / ±2°).
- Knobs: `KRABBY_OMNI_CAMERA_RIG` (`v0` | `R_S1_E1`…`R_S4_E2` | `C0`) and `KRABBY_OMNI_S81_{FAR_RUN, BINN, TARGETS,
  SENSOR, TIMING, GRAZING, FOV, EXTRINSICS}` (refused under v0).
- Tests: `tests/unit/test_s81_cameras.py` (spec parity, poses, tripwire, sensor model, timing ring, term, event,
  knobs).

## Changed
- `config/crab_hex/crab_hex_omni_env_cfg.py` — `_apply_student_sensors` branches to `apply_s81_rig` when an s81 rig
  is selected (v0 path unchanged).
- `config/crab_hex/omni_knobs.py` — re-exports the camera knobs (driver whitelist); `apply_omni_knobs` refuses an s81
  rig on a task without student cameras.

## Notes
- An s81 rig renames the depth observation groups (`depth_side_hwleft` … `depth_end_hwrear`, 2 × 100 × 100), so the
  v0 student runner refuses it loudly; training a student on an s81 rig is a follow-up.
- Each s81 camera's `RayCaster.reset` draws drift from the global RNG like any RayCaster camera; s81's own draws use
  private generators seeded once per process.
