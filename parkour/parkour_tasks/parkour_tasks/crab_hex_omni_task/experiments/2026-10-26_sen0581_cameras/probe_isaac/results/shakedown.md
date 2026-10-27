# Step 8 shakedown (2026-10-27, RTX 5080)

All runs went through `scripts/isaac_gate.sh` via `run_rows.sh --shake`, with the T* checkpoint (F19 p3b model_25992),
p3b.env as the exact launch env, and seed 1. Total GPU wall was about 6.6 min: 65 + 34 + 215 + 70 s, plus an 11-s
refused first stand attempt (`--episode-length-s 4` is shorter than the schedule).

| run | what | result |
|---|---|---|
| shake_on | `s81shake__omni` (flat, stand/fwd/lat_l/back, 475 steps), 16 envs, 40 probe cameras, cadence 5, timing sweep 4/8/16 envs, IsaacLab race check on the first 3 samples | rc 0; 824 samples; alignment probe vs raw npz 0 mismatches; self-check: pixel reprojection 1.0, lens vs root pose 7.6e-6 m |
| shake_off | the same row, `--cameras none` | rc 0 |
| rollout neutrality | `compare_rollouts.py` shake_on vs shake_off | **bitwise equal**: 16/16 episodes, every raw array, n_steps and termination reasons (`rollout_neutrality_shake.json`) |
| shake_stand | `hraise__omni` through the stand-height launcher (stand_net SH_T4F19, manifest command, restore armed, mask 1, deadband 0.25, `SN_WALKER_SPEC` = T*), 2 envs, cadence 25 | rc 0; `[SH] ... events engaged 4 / completed 4`; 378 samples, alignment 0 mismatches |
| shake_cost | `s81shake__omni`, 48 envs, timing sweep 12/24/48 | rc 0; 2472 samples; peak torch allocation 4.37 GB |
| cross-check | CPU probe on the Isaac frames, g15 vs CPU nominal | shake_on: 40/40 cameras pass (gate applies; every diff 0.0-0.1 pt); shake_cost: pass; shake_stand: pass (information only) |

## First-hit ids: IsaacLab kernel vs the deterministic cast

Over 3 samples x 40 cameras on shake_on, 23,598 of 19.07 M hit pixels (0.12 %) carry a different mesh id. The depth
difference is 0.0 everywhere.

- Every mismatch is a TIE: IsaacLab's mesh is also hit at the minimum distance (coincident Hip/Femur/Tibia hinge
  surfaces).
- 0 are races, where IsaacLab's mesh lies farther along the ray.
- 0 involve a footpad.

The warp-CPU test (`tests/test_kernel_cpu.py`) shows the same thing against the CPU caster's merged BVH. Its
disagreements are same-leg hinge ties only (1.2 % of hit pixels on those cameras), with no footpad involved.

So the smoke's check-c class-agreement shortfall (95.6-98.5 % on the x = 0.146 / C0 side cameras) is consistent with
hinge ties, not a sensor defect. The probe uses its own deterministic in-thread first-hit kernel anyway (see
`s81_probe8.py`).

## Cost model (per sampled step, CUDA-synced, excluding race-check samples)

| envs in the batch | 12 | 24 | 48 |
|---|---|---|---|
| ms | 156 | 204 | 312 |

The linear fit is 102 ms fixed plus 4.36 ms per env. The fixed part is the Python loop over 40 cameras: 3 D4 calls,
foot classes and pixel shares per camera. The per-chunk cost at the 50-env chunk is therefore about 320 ms.

## Projection for the full rows (defaults in run_rows.sh; cadence 5, skip 30, 50-env chunks)

| row | envs x steps | sampled envs (stride) | sampled steps | camera cost | harness base* | total |
|---|---|---|---|---|---|---|
| suite (1000 episodes, 10 waves) | 100 x 7750 | 50 (2) | 1490 | 477 s | ~7.8 min | ~15.7 min |
| field_hard | 100 x 3675 | 100 (1) | 729 | 467 s | ~4.2 min | ~12.0 min |
| holes | 100 x <=3675 | 100 (1) | <=729 | <=467 s | ~4.2 min | <=12.0 min |
| hwalkstop (stand net) | 100 x 7475 | 50 (2) | 1489 | 476 s | ~7.4 min | ~15.3 min |
| hraise (stand net) | 100 x 4775 | 50 (2) | 949 | 304 s | ~5.1 min | ~10.2 min |
| **all five** | | | 5386 | ~36.5 min | ~29 min | **~65 min (~1.1 GPU-h)** |

\* The base is the camera-free gate-row wall on record (T4F19_sel_tstar / SH_T4F19 stamps), plus about 0.6 min of Kit
start and about 15 s of probe-camera mesh loading per row.

Camera cost is an upper bound: fallen envs stop being sampled.

Stride 1 everywhere would add about 25 min, to about 1.5 GPU-h. All cameras stay in one process per row: paired, same
trajectories.

Disk: about 2.1 KB per sample (npz compressed), so about 0.6 GB of probe data plus about 2.5 GB of stamps.
