# 2026-12-18_p6a2_duty_plant: experiment record

P6a2 PR A (branch `p6a2-sla08-hip`, cut from main @ `fde7341b`). No training: plant, kinematics and checks only.

- **Question:** the robot's hips are SLA08s on the old mounts (Nick, 12-17), not the YH8 that `A15+B_hw1124` models.
  Their label reads `SLA08-24-100-200-450`: 200 N, 100 mm/s, 450-650 mm (Nick, 12-18; there is no 2000 N variant).
  - What does the sim plant with those hips on the measured leg look like?
  - What posture map q(h) and hip lever does it give P4?
  - Where do the stance rod forces pass the ratings?
  - Can per-robot pin draws ride on it, default-off?
- **What was built:**
  - leg geometry `hw_2026_11_24_sla08`: the measured leg with the labelled SLA08 (`HIP_ACTUATOR_SLA08_24_100_200`) on
    its legacy pins. The hip switch is split from the knee switch in `crab_hex_linkage.py`, mirrored in `sh_kin.py` and
    `realized_plant.py`. The legacy `HIP_ACTUATOR_SLA08` (2000 N / 28 mm/s, a nonexistent variant) is left unchanged
    for a follow-up;
  - plant `A15+B_hw1124_sla08`, the generated USD variant, its spawn height (0.964 m) and settled height (0.9396 m);
  - per-robot hip pin draws, `KRABBY_DR_HIP_PINS` (default off; `mdp/hip_pin_dr.py`, `config/crab_hex/pin_knobs.py`).
- **What ran:**
  - `scripts/q_sla08.py` → `results/q_sla08_nominal.json` (numpy, nominal pins; the legacy-leg comparison in a clean
    child process);
  - `2026-11-24_stand_retrain/scripts/settle_isaac.py` on both measured-leg plants → `results/settle_*.json`;
  - a same-seed rollout and a smoke, by scratch harnesses not committed (results below).
- **Outcome** (REPORT.md):
  - feasible h = 0.500-1.345 m;
  - with zero toe shear, the static stance hip rod is 3.7-6.2× the 200 N rating at every h. No stance fits under 200 N
    at 159.3 kg or at 128 kg; only a robot under 62 kg could. Toe shear moves this strongly: inboard shear of ~0.3 × the
    foot load brings the settled stance under 200 N;
  - the robot rose from its belly on these hips. If the toe shear during the rise was zero or outboard, their motors
    drove at least 731 N (static, six feet, 159.3 kg; 544 N per 100 kg − 136 N), or 980 N if the rise followed q(h)
    from 0.50 m;
  - the hip lever is 27.2 mm at 650 mm, outside the band;
  - the YH8 knee passes 500 N at 0.770-1.035 m;
  - the 11-16 static estimate is reproduced once the legacy knee's coupling is dropped;
  - Isaac's settle reads the hip at 2.3× the zero-shear model. Its torques imply an outboard toe shear of 0.47-0.56 ×
    the foot load, which reproduces both its hip and its opposite-signed knee readings.

## Checks

- **Unit tests:** `tests/unit/test_p6a2_sla08_hip.py`. The existing suites named in the plan stay green. The full
  suite's result is in the PR.
- **Same seed** (`results/same_seed.json`): H19 TDR `model_31990.pt` (sha256 `a3b201c1…`),
  `Isaac-Crab-Hex-Omni-Walk-Play-v0`, `student_play_hw1124.env` (`A15+B_hw1124`), seed 4242, 64 envs × 300 steps, mean
  action, no new knob.
  - origin/main (`fde7341b`, a `git archive` export) was run twice. This branch was run twice on a draft with the
    2000 N hip, and once on the final code.
  - All 15 arrays (obs, actions, dones, root and joint states, initial states) are bit-identical across all five; the
    combined sha256 starts `2f4417f7`. These are also P6a1's recorded hashes.
- **Smoke** (`results/smoke_pins_off.json`, `results/smoke_pins_on.json`, final code): plant `A15+B_hw1124_sla08`, the
  H19 play env with the plant swapped, zero action (the default pose under position control), 64 envs × 300 steps.

| | NaN steps | dones | hip q (°) | hips outside USD limits | root z first → last mean (m) | last root z per env (m) |
|---|---|---|---|---|---|---|
| pins off | 0 | 0 | −0.2 … +1.7 | 0 | 0.962 → 0.945 | 0.934 … 0.954 |
| `KRABBY_DR_HIP_PINS=1` | 0 | 9 | −22.9 … +27.2 | 0 | 0.962 → 0.969 | 0.867 … 1.034 |

With pins on:
- every rod stayed inside its drawn window (lo 450.0-502.8 mm, hi 601.6-650.0 mm per env);
- the offsets reached 0.995 / 1.491 / 0.494 in and 4.97° of the 1 / 1.5 / 0.5 in and 5° half-widths.

A draft run with the 2000 N / 28 mm/s hip had 6 dones. The labelled hip's 100 mm/s slew differs.

The independent review (12-18) probed the same smoke on this branch's code, recording every reset. I re-counted its
raw events (`probe.json` in the review scratchpad):
- 64 envs, the smoke's seed: 9 dones in 8 envs, all `crab_failure` by tilt (28.7-29.3° at the reset), with every hip
  rod inside its drawn window.
- 256 envs: 35 envs tip (47 resets, tilt 28.7-29.6°). Of the 221 survivors, 144 end more than 4° and 6 more than 15° off
  level.
- Narrow widths, 0.25 / 0.25 / 0.1 in and 1°, 64 envs: none tip, and 1 survivor ends more than 4° off level.

**What the default pin widths cost** (CPU, 4096 draws). The nominal command for a mid-stroke rod lands the drawn hip
p50 9.2°, p95 19.9° and max 29.2° off, and a robot's six hips spread p50 28.5°.
- The body pin's d (±1.5 in) dominates: p95 17.6° alone.
- The others alone: u 2.7°, r 1.5°, phase 4.8°.

Most of d is a constant angle offset that a hip calibration at a known pose would remove. **Whether the draw models
the robot before or after that calibration is for P6b**, which sets the bands.
