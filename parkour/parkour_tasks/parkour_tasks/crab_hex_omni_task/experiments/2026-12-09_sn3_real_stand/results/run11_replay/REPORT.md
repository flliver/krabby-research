# sn3r1: run-11 open-loop replay and the joint refit (step 1 only)

**Request:** REQ sn3r1, step 1 of the host's run-11 plan. Nick OK'd it 12-11 16:50.
**Branch:** `robot-stand-network-retrain-real-r11` (from 4ed68eea, local, not pushed).
**Scripts:** `scripts/sn3_r11_{inputs,replay,read,fit}.py`, `scripts/sn3_r11_fit_round.sh`, and the `sn3_replay.py` combo keys.
Every number below comes from a json in this folder.

## Bottom line

- **Not reproduced.** The open-loop replay of run 11 in the L1 plant does not reproduce the nose-down. The servo arm
  (S, 16 draws) reaches **+2.58° (median; range 2.10..2.78)** at 12.91 s, against the gyro's **+4.54°**.
- **The miss opens after about 7 s.** The sim tracks the robot until roughly 7 s (S +2.74 vs +2.79) and then
  plateaus. By 8 s it is 0.4-0.6° short (robot +3.27, S +2.71, K +2.84), and the robot adds another +1.24° after 9 s
  (+3.30 at 9 s, +4.54 at 12.91 s).
- **The actuator model is not the cause.** In arm K the joints follow the robot's own logged positions, so the
  actuator model is bypassed entirely. K still ends at **+2.72°**: S and K differ by only 0.14°.
- **The fit did not converge.** The free parameters were FL floor, FL homes, table rise and IMU zero. The run was
  2 Gauss-Newton rounds (the cap) plus one noise-paired re-run of round 1.
  - At every θ̂ the linear prediction missed the verified cost by 57-91 %.
  - The fitted θ̂ points verify at 92.7-106.7 against nominal's 105.2.
  - Single one-step moves did as well or better: ML floor +0.5 scored 90.6, the lowest verified total, and FL
    clearance 0.75 scored 94.3.
- **No tested point reproduces run 11's end pitch** (+4.54°; the rule's lower edge is +3.4).
  - **One-at-a-time from nominal:** only FL clearance 3.0 in passes +2.9° (+3.55°), and it costs 12-07 13× its
    χ² (8.4 → 109) and 8b 3.2-3.6×.
  - **Verified combined points:** they reach +3.05..+3.50, and three of them touch +3.4 on K.
  - **Shortfall:** about 1.0-1.5° remains at θ̂, against 1.8° at nominal.
- **The combinations that help run 11 most cost 12-07 most.** At the fitted θ̂ points (FL about 1.4 in with IMU zero
  about +1°), 12-07 rises from 8.4 to 51-62.
- **What the evidence points to:** something outside joint kinematics plus rigid floors, acting mostly after about
  7 s. Candidates (none tested): compliance or creep, foot slip, or a support this model does not capture. At least
  1° of the nose-down is not in this parameter family.

## (a) Pitch and roll against the gyro

**Gyro:**
- Δpitch and Δroll are integrated from the FRONT IMU's gy and gx, with the bias taken from the still N0 window.
- The gyro end value matches the change in the runner's 1-s medians: +4.54° vs +4.53°. **The nose-down is real body
  motion, not IMU drift.**
- The extraction gate passed: +4.4 ± 0.3° at 12.9 s, level crossing 7.26 s (within 7.5 ± 0.5), current-sense shares
  within ±0.02.

**Δpitch_fw, degrees:**

| t (s) | 3 | 5 | 6 | 7 | 7.5 | 9 | 11 | 12.91 |
|---|---|---|---|---|---|---|---|---|
| robot (gyro) | +0.38 | +1.28 | +2.18 | +2.79 | +3.06 | +3.30 | +4.01 | **+4.54** |
| S median (16) | +0.34 | +1.49 | +2.30 | +2.74 | +2.77 | +2.69 | +2.74 | **+2.58** |
| K (2) | +0.39 | +1.75 | +2.68 | +2.31 | +2.90 | +2.75 | +2.71 | **+2.72** |

**Δroll_fw at 12.91 s:**
- robot −0.25°;
- S +0.72°;
- K +0.65°.

The sim tips about 1° the other way: the robot's left side goes lower.

**Level crossing** (pitch_fw reaches 0 from the −2.87° start):
- robot 7.26 s;
- K 7.46 s;
- S: 2 of 16 draws cross (6.76 s and 6.90 s); the median never crosses.

**Pre-declared rule** (on S's median; reproduced needs all three):
- Δpitch at 12.91 s within +3.4..+5.4°;
- level crossing within 7.5 ± 2 s;
- |Δroll + 0.23| ≤ 1°.

S fails the first two (2.58°; no median crossing) and passes the third (|0.72 + 0.23| = 0.95). **Not reproduced.**

## (b) Per-leg load and current sense

**Legs FL FR ML MR RL RR.** "Active" means obs E[83+leg] > −0.5 on drive ticks, the same definition as RUN11-REPORT.

| | FL | FR | ML | MR | RL | RR |
|---|---|---|---|---|---|---|
| robot cs share | **0.000** | 0.265 | 0.161 | 0.163 | 0.164 | 0.194 |
| K cs share (logged PWM/EN) | 0.042 | 0.193 | 0.164 | 0.201 | 0.205 | 0.209 |
| S cs share | 0.255 | 0.163 | 0.233 | 0.201 | 0.411 | 0.464 |
| K load fraction, mean 3 s-end | 1.04 | 1.20 | 0.97 | 0.61 | 0.80 | 1.30 |
| S load fraction, mean 3 s-end | 1.04 | 1.22 | 0.95 | 0.58 | 0.82 | 1.30 |
| K touchdown (s) | 0.58 | 0.50 | 0.80 | 0.78 | 0.46 | 0.60 |
| S touchdown, median (s) | 0.66 | 0.94 | 0.84 | 1.16 | 0.49 | 0.62 |

**FL "never active" does not mean FL is unloaded.**
- K FL carries a full share (load fraction 1.04).
- Yet its current sense reads inactive on every one of the robot's own FL drive pulses (share 0.000 on pulses,
  0.042 overall).
- The current-sense model's FL pulses are short and low-PWM, so the gate never opens.
- The FL "inactive on pulses" fit row was 0 at every design, so it carried no information about FL load.

**K is within about 0.04 of the robot's shares for ML, MR, RL and RR.** It under-reads FR (0.19 vs 0.26). S, on its own goal-driven PWM, over-reads RL and RR about 2.5× (0.41 and 0.46).

**Belly gaps at the end** (corners FL FR RL RR, inches): K 1.45, 0.91, 2.78, 2.23. The front is lowest, consistent
with the nose-down so far.

## (c) FR hip slowdown, 99 → 9 c/s at PWM 150

**Robot FRHL per-drive speeds:**
- 90.5, 22.4, 20.5, 22.1, 20.5, 15.6, **8.1 c/s**;
- mean |PWM| 124 → 96-105 → 123 → 137.

These segments run from drive start to drive end, start delay included. RUN11-REPORT's 99/45/38/34/19/9 are motion
speeds over a different window: same trend, different definition.

**Sim FR hip force over rated, on the same drives:**
- **K: 0.40, 1.73, 1.90, 1.84, 1.75, 2.08, 2.12.** K's speeds equal the robot's by construction.
- **S: 1.75-2.17** across the recorded draws, at a constant 14-19 c/s once loaded. Its goals are the robot's, but
  its speed model has no force stall.
- K's speeds track the robot's within a few c/s; its second drive is the exception, 28.6 c/s against 22.4.

**At the end, S hips are at F/rated:**
- FL 1.84, FR 2.18, ML 2.05, MR 1.13, RL 1.55;
- RR −2.04, i.e. pulling.

**So the sim FR hip sits at about 2× rated** for the whole stretch where the robot's FRHL slows from 22 to 8 c/s. A
real 500 N hip asked for about 2× rated would stall. That is consistent with the robot's slowdown, and **L1's
LeadServo does not model it.**

**What the stall does not explain:** the attitude. K reproduces the robot's FR stall exactly, by construction, and
still misses the nose-down. S-vs-K end positions differ by under 10 counts on every joint except MRHL (S −27 counts).

## (2) The joint refit

**Datasets:**
- 12-07 RUN-SU through the servo replay: `sn3_floor_fit`'s 14 rows; 4 reps with common random numbers from round 2.
- 8b runs 2-3 through K: 4 typed top gaps each, plus the end tilt change from the still 1-s medians.
- Run 11 through K: gyro Δpitch and Δroll at 3, 6, 9 and 12.91 s, plus FL current sense on its pulses.

**Free parameters (θ):**
- FL clearance (scanned 0..3 in across the 23.0-in clamp);
- FL home_h and home_k;
- table rise A, with a prior of 0.5 ± 0.15 in;
- IMU zero roll and pitch, with a prior of 0 ± 1°.

**Verified χ²** (35 data rows; the 3 prior rows are not included):

| point | total | 12-07 | 8b r2 | 8b r3 | run 11 | run 11 Δpitch @12.91 |
|---|---|---|---|---|---|---|
| nominal (L1, θ0) | 105.2 | **8.4** | 32.9 | 28.3 | 35.6 | +2.73 |
| round 1 θ̂ (FL 1.55, h +10, k −1.9, A 0, IMU +0.72/+1.55) | 106.7 (pred 67.9) | 54.3 | 20.1 | 19.1 | 13.2 | +3.44 |
| round 1 again, CRN (FL 1.43, h −10, k −14.5, A 0, IMU +0.95/+1.26) | 103.0 (pred 63.8) | 50.6 | 20.0 | 20.4 | 12.1 | +3.49 |
| GN round 2, recentred (FL 1.43, h +9.2, k −12.9, A 0, IMU +1.39/+0.75) | 97.3 (pred 51.0) | 56.9 | 13.1 | 9.3 | 18.1 | +3.05 |
| same, FL homes at 0 | **92.7** | 61.7 | 7.6 | 7.6 | 15.8 | +3.21 |

**Fit quality:**
- Every linearisation over-promised by 57-91 %. With the 12-07 rows at their 12-07 weights, the parameters that
  improve 8b and run 11 (FL clearance about 1.4 in, IMU zero about +1° in roll and pitch) raise 12-07 from 8.4 to
  51-62.
- At the cap, the best fitted point (92.7) is 12 % below nominal, and it gets there by giving up the 12-07 fit.
- Single one-step moves from nominal did as well or better without that cost:
  - ML floor +0.5: total 90.6, with every dataset better (12-07 4.3, 8b 31.4 and 23.7, run 11 31.2);
  - FL clearance 0.75: total 94.3, 12-07 13.3;
  - FL clearance 1.25: total 93.2, 12-07 24.2.

  So the 12-07 damage comes from the fitted combinations, not from the direction of the move.
- I am not proposing it as a plant: θ̂ is not identified. The FL homes swing from −10 to +9 between rounds, and
  their σ in rounds 1 and 2 (22-36 counts) exceeds their bounds.

**Which dataset pins what** (Fisher shares, recentred round):

| parameter | main dataset | share |
|---|---|---|
| FL home_h | 12-07 | 0.92 |
| FL home_k | 8b r2 | 0.43 |
| | run 11 | 0.30 |
| | 12-07 | 0.26 |
| IMU zero pitch | 8b r3 | 0.55 |
| IMU zero roll | spread; 12-07 | 0.38 |
| FL clearance | 12-07 | 0.48 |
| | 8b r2 | 0.25 |
| | run 11 | 0.15 |

Notes:
- In the recentred round, run 11 has little leverage on any single parameter. In rounds 1 and 2 it carried 0.68
  and 0.77 of IMU zero roll.
- **Table rise A goes to its bound 0 in every round, and each dataset worsens with A > 0** (one-at-a-time: A 0.5 →
  total 171, A 1.0 → 385).
- As modelled, the data reject A > 0 (σ_A 0.08-0.11).
- I don't read this as evidence against Nick's 0.5-in sink, because of a likely confound (untested): a uniform rise
  is close to a uniform shift of all six floors, and the 12-07 floor fit, with only FL free here, would have absorbed
  whatever the table did that day.
- No design shifted all the floors together with A.

**One-at-a-time sensitivities** (`sens_r2_one_at_a_time.json`; K, nominal centre). Run 11's end pitch, +2.73 at
nominal, moves to:

| change | end pitch |
|---|---|
| FL clearance 0.75 / 1.25 / 2.0 / **3.0** | 2.82 / 2.87 / 2.89 / **3.55** |
| FL home_h ±5, home_k ±10 | ≤ 0.07 change |
| A 0.5 / 1.0 | 2.73 / 2.79 |
| IMU zero ±0.75 in roll or pitch | 2.11-2.55 (lower) |
| other legs' floors (±0.5; RR +1.0 / +1.5 past its clamp) | 2.07-2.79; RR +1.5 1.44 |

Nothing in the family supplies the +1.2° the robot adds after 9 s.

**Should another leg be freed?** Not the legs the score test flagged. ML is open.
- **Flagged legs, none verified:**
  - The linear score test flagged FR and MR (rounds 1 and 2) and RL (the recentred round).
  - At round 2's θ̂ (verified 103.0): FR alone 176.4, MR alone 153.1, FR+MR 258.2.
  - At the recentred θ̂ (97.3): RL alone 97.8.
- **ML (not flagged; untested at θ̂):**
  - The score test gave ML Δχ² 0.1-0.4, but that test is linear and the linearisation was off by 57-91 %.
  - As a one-step move from nominal, ML clearance +0.5 (to 3.0 in) is the best verified point: total 90.6 vs 105.2,
    with all four datasets better.
  - It leaves run 11's end pitch unchanged (+2.77), so it would not close run 11.
  - It was never verified at θ̂; that is a candidate follow-up, not done here.

## Implications for steps 2-4 (no work done on them)

1. **A force-limited actuator is needed for FR's joint trajectory, but will not by itself make the sim reproduce run
   11's attitude.**
   - The sim's FR hip sits at about 2× rated through the slowdown.
   - K, which has the stall built in through the robot's own positions, still ends 1.8° short at nominal (1.0-1.5° at the fitted points).
2. **IMU sway is not supported as the cause:** the gyro and the 1-s medians agree (+4.54 vs +4.53).
   - In sim, the IMU zero only moves the start tilt.
   - Alone, a ±0.75° step lowers run 11's end pitch.
   - In combination with FL about 1.4 in, it helps (+3.45 at round 2's θ̂ with homes at 0).
3. **The missing nose-down (at least 1°) is in the body's support, not the joint positions.** Candidates, none
   tested here:
   - leg or frame compliance and creep under load (L1 models 7 counts of play, no flex);
   - feet sliding on the pads;
   - floors or homes that differ from L1 in a way this family can't express.

   In K the feet carry about 99 % of the weight from 3 s on, and every belly corner ends 0.9-2.8 in clear. So a
   table that tilts under the belly can explain it only if the real belly was still resting after 9 s.
   A front-vs-rear belly-gap reading at the end of a stand would tell these apart. That is the laptop's call with
   Nick.
4. **Current sense cannot certify FL's load.** "FL never active" is reproduced with FL fully loaded in sim (K), so
   the current sense gives no evidence that FL is unloaded.
   - Run 11's attitude rows do lean towards FL reaching its floor late: its χ² falls monotonically with FL clearance,
     from 35.6 at 0.235 to 11.0 at 3.0.
   - Only FL 3.0 gets near the robot's roll sign (−0.06 vs −0.25).
   - A run-11-specific FL clearance, not shared with 12-07 and 8b, was never tested.
5. **No plant change is recommended from this fit.** The fit's θ̂ is not identified, and it trades the 12-07 fit
   for 8b and run 11 without closing run 11.
   - ML floor +0.5 is the one cheap candidate. It is unverified at θ̂ and doesn't affect run 11.

## Method notes and caveats

- **Mixed basis.** 12-07 is replayed through the servo (as in `sn3_floor_fit`); run 11 and 8b go through K, so FR's
  stall cannot leak into FL's floor.
- **Start state.**
  - Each replay starts at the robot's own start counts, on the 23.0-in table.
  - The table is tilted so the settled sim reads exactly the robot's 1-s IMU: run 11 −0.39/−2.87, 8b r2 +0.26/−2.62,
    8b r3 −0.12/−2.62.
  - The script raises an error if the start attitude is off by more than 1°.
- **Rounds.**
  - Round 1 used one 12-07 replay per design.
  - The noise-paired re-run (`--crn`: every design's rep r shares rep r's servo draws; 4 reps) measured the 12-07
    rep spread at σ ≤ 0.14 per row (read from the run outputs; no json here). Noise was not the cause of the miss.
  - The recentred round is the plan's second Gauss-Newton round; the cap stops it there.
- **K's current sense** runs on the robot's logged PWM and EN. K's hip-force reading is 0 on undriven joints
  (direction 0).
- **8b in S** (4 draws, nominal; run outputs, no json here) over-pitches: −1.7..−2.5° against the robot's
  −0.95/−0.99. 8b top gaps: sim RR is
  about 1 in low, FL about 0.6 in high.

## Files

| file | what |
|---|---|
| robot_run11.json, robot_8b_210915.json, robot_8b_212118.json | extracted robot observables (gate passed for run 11) |
| replay_run11_v1_record.json, read_run11_v1.json | the replay (S×16, K×2) and its read against the robot |
| fit_r1.json, verify_r1_check.json | round 1 fit and verification |
| fit_r2_crn.json, verify_r2_check.json, verify_r2_variants.json | round 1 again with CRN; θ̂, FR / MR / FR+MR freed |
| fit_g2_recentred.json, fit_g2_designs.json, verify_g2_check.json, verify_g2_variants.json | GN round 2 (recentred); θ̂, RL freed, homes at 0 |
| sens_r2_one_at_a_time.json | per-design χ² per dataset and run 11's end pitch and roll (CRN round, nominal centre) |
