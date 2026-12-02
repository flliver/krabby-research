# Leg slop and compliance in the stand-net sim: plan (rev 2)

**Closed 2026-12-02: steps 1-5 done; D3 = A (Nick: "A: no training"), so step 7 does not run. The report is
`D3_BRIEF.md` plus the CHARTER.**

**Status: AUDITED (2 passes) 2026-11-30; rev 2 applies Nick's Q1 answer ("Yes, like the runner", D4). Plan only.** No
training, no long run and no commit without Nick's OK.

Rev 1 applies two things:
- **Nick's direction** (relayed by the laptop): "build the slop in based on the logs and make it variable since it is
  unlikely to stay consistent across even different runs of the same robot. dont rely on precisely measures
  parameters from this robot". So there are no robot measurements, no point fits and no geometry refit, and every
  parameter is drawn wide, per leg, per episode.
- **The audit's pass-1 blocking fixes** (trail at the end).

**Inputs:**
- The laptop's 11-30 measurement list.
- Runs 2-8: `feat/hall-calibration-end-detection` @ 9922c9e3, `firmware/fixround-inputs/2026-11-30/runs/`; run 8 is
  `standdrive-20261130-143045.*`.
- A read-only survey of the sim code. File:line references are on `robot-stand-network-retrain`.

**Goal:** a stand net that stands and holds height on the real legs. The sim shows it the slop the robot has, in the
form the robot's sensors report it, and wide enough to cover run-to-run change.

## 0. What the sim does today, and what the robot shows

- **Hip and knee are near-rigid.** They are implicit PD joints at 16000 / 6000 N·m/rad (damping 600 / 200,
  `friction=0`; `crab_hex_scene_cfg.py:146-153`). The PD target is the angle of a slew-limited rod with no lost motion
  (`parkour_actions.py:376-469`). The sim's own sag at the hw1124 stand pose is about 1-6 mm (settled root 0.90953 m
  against a kinematic 0.9107-0.9154 m).
- **Yaw** is a velocity-driven cam with a passive Body_Hip follower held by an explicit PD (kp 2000, kd 40;
  `parkour_actions.py:479-516`). There is no backlash, dead zone, breakaway, home-offset noise or per-leg variation
  anywhere. `reset_joints_by_scale` (base config) is not a persistent offset, because the rod re-syncs after reset
  (`parkour_actions.py:390-399`).
- **Robot, run 8.** Across the whole table lowering and load transfer (step 6, 313 s) and the hold (step 7, 66 s),
  every hip and knee count was constant: 0 changes of even 1 count in 5636 rows (1 count = 0.188 mm of rod, about
  1 mm at the toe). Meanwhile the toes sank 38-76 mm (contacts at 25.5 / 24.5 / 24.0×4 in, belly free at 22.5 in;
  operator readings at 0.5-in granularity). That is 8-15× the sim's sag. **The flex is downstream of the encoders.**
  It may be screw or gear lash, rods, clevises, pins, or body mounts; the counts don't say which.
- **So the net must read the rod-side angle.** It reads joint angles (obs cols 17-40, `observations.py:285-308`). On
  the robot those come from counts that don't see the flex; in sim today they would include it.

## 1. What to model, and how it is realized

Every effect is drawn per episode, per leg (or per joint), wide (§3). "Hidden" means the effect changes the physics
but not what the net observes, as on the robot.

| # | Effect (log source) | Realization |
|---|---|---|
| 1 | **Structural compliance** (run 8: 38-76 mm toe sag at full load, counts fixed) | **Series spring = the existing implicit PD at a soft stiffness.** The PD target is the rod-side angle (already set from the rod, `parkour_actions.py:415-418, 450-453`), and the stiffness is the drawn compliance. The obs reports the rod-side angle, not the joint. The spring's rest angle is set so that the **hanging** leg reproduces the measured angle map (the refit maps were fitted to hanging legs, `refit_leg_v4.json _src_far1`: "~2 deg of compliance" under own weight), so hanging sag is not counted twice. Hip and knee stiffness are drawn separately (their split is unidentified from one pose), and so is damping (no source) |
| 2 | **Encoder / home offset** (knee curl-end ±15 counts boot to boot, push-dependent to ~20; bolts shift travel 11-30 counts) | **Hidden offset per joint:** true rod = commanded + δ; the obs works in the commanded frame. A stored per-env offset survives the rod re-sync (`parkour_actions.py:390-399`) |
| 3 | **Toe-height error** (real toes hang 2-3 in lower than the map at the same counts; legs differ by up to ~3 in; fitted per-leg offsets −1.54 .. −5.12 in incl. floor/tilt) | **Hidden per-leg geometry offset:** the same mechanism as #2 but drawn as a toe-height drop, turned into a hip + knee angle pair by IK at the stand pose. PhysX can't change link length per episode. No refit (D1 settled by Nick) |
| 4 | **Yaw cam backlash** (~25-28 counts ≈ 3°, fore-aft sway) | **A dead band on the Body_Hip PD error** (zero torque inside the band; that PD is explicit already), so the hip swings freely across the band under load. The yaw obs is unchanged: on the robot the net's cam and hip-yaw inputs are fed as 0 (robot test PLAN.md:76) |
| 5 | **Actuator dead zone and slow loaded breakaway** (run 8 cycles: stop errors −15 .. +12 counts, coast 0-9; firmware drive-off band "within 20 edges"; first 2 counts of motion 0.05-0.84 s after drive-on, detector-dependent) | **In the rod slew:** no motion while \|command − rod\| is under the band half-width; once moving, settle anywhere in the band; a start delay plus an acceleration ramp |
| 6 | **Pin play** (part of the 3 in from first contact) | A dead band inside #1's spring needs an explicit actuator. The code records that explicit hip/knee drives tip over at dt = 0.005 s (k ≈ 2000 explicit-stable; `crab_hex_scene_cfg.py:111-115`). Rule: implement it as an explicit dead band only if step 1's check shows the drawn stiffness range is explicit-stable; otherwise fold play into #1's wide stiffness range and say so |
| 7 | **Mass** (run 8 unrecorded: 128 kg without batteries, up to 159.3 kg with) | The existing body-mass DR, drawn over 128-159 kg |

Not modelled: no hard stops / moving travel ends (stand poses are mid-range; covered by #2); bolt sensitivity (#2,
#3). Non-backdrive already holds (the rod side is stiff). Force limits still wait for MEAS f1.

## 2. Centres from the logs (no robot measurements)

There are no MEAS requests (Nick's direction). The centres come from runs 2-8 only, in step 1 (CPU):
- **#1 stiffness.** Run 8's step-6 readings give a common-k secant of 4.5-5.6 kN/m per leg vertical (Σδ = 11 in,
  m·g over 128-159 kg; the arithmetic is a common-k estimate, so loads differ by leg). Equal loads would instead mean
  3.0-6.8 kN/m per leg. Both fall inside §3's range. The reading error is ±0.25 in per entry, and only two load
  points exist, so linearity is unknown.
- **#2** from the home lines of runs 2-8 and run 8's cycle-to-cycle offset flags (6-12 counts).
- **#3** from the laptop's per-leg offset fit over runs 3-8.
- **#5** from run 8's CSV: stop errors, PWM ramps, time to first motion.

## 3. Ranges (wide; drawn per episode)

| Knob (new, `KRABBY_DR_SLOP_*`, default off) | Per | Range |
|---|---|---|
| Vertical-equivalent leg stiffness → hip and knee joint stiffness | leg | 2.5-10 kN/m (0.5-2× the 5 kN/m centre); hip share of the compliance 0.2-0.8 |
| Damping | joint | ζ 0.1-1.0 of critical at the drawn stiffness |
| Pin play (#6, if explicit-stable) | joint | 0-1 in at the toe, equivalent |
| Yaw backlash | leg | 15-40 counts-equivalent (~1.7-4.6°) |
| Encoder / home offset (#2) | joint | knee ±20 counts, hip ±15 counts |
| Toe-height drop (#3) | leg | 0 to 5.5 in lower |
| Dead zone half-width | joint | 5-20 counts |
| Breakaway delay / ramp to rated speed | joint | 0-0.8 s / 0.2-1.0 s |
| Body mass | episode | 128-159 kg |

The existing rod-speed DR (0.6:1.35) stays. If step 1 finds the low-stiffness end unstable in stance (§4 step 1),
that end is raised to the stable limit and the report says so.

**What changes for the stand nets.**
- The DAgger trainer refuses any KRABBY_* set that is not exactly its expected set (`sn_dagger_spec.py:296-340`),
  so the slop knobs join that set.
- The table test replaces KRABBY_* with the eval stamp's env (`sh_table_test.py:447-453`), so slop cells need their
  own stamps, and step 4's smoke checks that no cell runs rigid silently.
- **On the robot the net may not see the sag at all.** Its joint obs are rod-side and don't move under sag. Residuals
  under 0.25 are zeroed. R_h's HOLD label is q(h), from hip columns that don't move. So retraining under slop may
  change nothing, and the posture map q(h) may be the fix instead. Step 5 measures this before any training is
  proposed.
- **Runner-faithful inputs (D4, Nick: "Yes, like the runner").** In sim the sag and sway would otherwise reach the
  net through columns the robot runner synthesises. So slop cells, their rigid control and any step-7 training build
  those columns exactly as the runner's `ObsBuilder` does (`snr/obs.py` + `config/runner_settings.json` on
  `stand-net-robot-runner` @ f8699f9f):
  - heights = the limiter's commanded h − 0.3, all 108 equal, refreshed every 5 steps;
  - body velocity 0 (frame and priv_explicit);
  - the IMU per `imu_mode`, today `zeros` (gyro, roll, pitch 0);
  - joint velocity per `joint_vel`, today `zero`;
  - cams and hip-yaws 0;
  - priv_latent at the runner's pins: mass 88.5 kg, CoM 0, friction 1, the constant stiffness/damping tail. Without
    this, the drawn mass and stiffness would leak into those columns;
  - commands 0, tile flags (0, 1), last-action cams "net".
  
  The hip/knee angles (rod-side, #1) and the last action stay as the sim computes them. The overwrite goes in the
  obs term, before the frame enters the history. When the runner's settings change (e.g. its IMU goes live), the
  construction is re-pinned and the affected cells re-run.
- **Expect the net to see almost none of the sag.** With today's settings, only the hip/knee angles and the last
  action reach it, and neither moves under sag. Step 5 measures this before D3.

## 4. Steps (routing per plan-model-routing)

1. **Centres from the logs** → `slop_params_v0.json` (CPU, minutes). Plus:
   - (a) the hip and knee joint stiffness that 2.5-10 kN/m implies at the stand pose, against the explicit-stable
     k ≈ 2000 (decides #6's rule);
   - (b) stance pitch stability, Σk·x_toe² against m·g·h_CoM, at the centre and the low end (decides §3's floor);
   - (c) the height error at the net's neutral (hip 534.5 / knee ≈ 79°) and across the K1 heights, from the sag and
     the toe drop together. They have opposite signs: run 8 stood within about ±1 in of the map. A posture-map
     correction is sized later from step 5's centre cell (settled h_meas − h_cmd with every effect on), never from
     the sag alone.
   **[main · opus·medium]**
2. **Build the model**, every knob default-off, with a bitwise-neutrality test (configs, actions and obs identical with
   the knobs unset), and the D4 construction as its own knob with a CPU parity test against the runner's `ObsBuilder`
   (fixture rows from f8699f9f, column for column); files in §5. **[subagent opus·high build; sonnet·high unit tests; ✓ fable·high review of the
   physics: series spring with rod-side target and obs, rest angle, hidden offsets, yaw dead band, dead zone]**
3. **Implementation check in Kit** (~0.3 GPU-h): a simulated table lowered under the robot at run 8's counts with a
   stated mass, stiffness and offsets reproduces the per-leg δ that those values predict (units and mechanism, not a
   fit). The centre, low and high draws bracket run 8's 1.5-3 in sag. The low-stiffness end stands without tipping.
   A yaw push moves Body_Hip freely across exactly the drawn band. **[main · opus·medium]**
4. **Kit smoke of every knob** (minutes): through the step-5 launchers (rows, table test, DAgger env), every knob at
   centre and both extremes.
   - Assert the realized per-env draws from the log keys, and read the dose back from the sim: joint stiffness and
     damping, total mass, and the obs hip/knee column = rod-side angle minus offset (not the joint under load).
   - With D4 on: every synthesised column, in the frame and in every history frame, holds the runner's value, and the
     hip/knee and last-action columns match the same step with D4 off.
   - Readers refuse any slop cell without these checks.
   - Replay one rigid H19 row bitwise against its bake record (same-seed runs replay bit-identically).
   **[main · opus·medium]**
5. **Zero-shot stress sweep** (eval only, ~3 GPU-h): the H19 SH and R_h on the SH gate rows and the table test.
   - **Cells, all with D4 on:** 2 policies × each knob's two extremes + centre + rigid + one full-range cell (every
     knob drawn over its whole range: the training distribution), plus one centre cell with the IMU live (the robot
     test's open IMU choice). Rigid with D4 against the bake record (D4 off) shows what the synthesised inputs alone
     change. Check the count fits the budget.
   - **Per-leg and per-joint knobs are drawn per leg in every cell.** An extreme cell draws over that end of the
     range; it does not set every leg equal. Uneven loading is run 8's main feature.
   - **Then a CPU read:** the fraction of rows where R_h's label or SH's post-deadband residual differs between
     rigid and centre slop, and which input columns differ (with D4 on, only robot-real ones can).
   **[main · opus·medium]**
6. **Decide (Nick, D3):** a posture-map sag correction (CPU), training, or both. Before any training: what must a
   trained net beat on slop rows, against the step-5 H19 SH on the same rows and stamps, and with what margin on rigid
   rows (from the H19 thresholds). **[you]**
7. **If training is chosen: fine-tune SH under slop DR with D4 on** and gate it by step 6's rule (~4-6 GPU-h + ~2 GPU-h rows;
   needs Nick's OK). **[main · opus·medium per read]**
8. **Report.** **[main · opus·high; ✓ fable·high number check]**

## 5. Files that change, and cost

- `crab_hex_forward_task/mdp/parkour_actions.py`: the rod-side target and obs angle, the stored per-env offsets (#2,
  #3), the Body_Hip dead band (#4), the dead zone and breakaway in the rod slew (#5).
- `crab_hex_forward_task/config/crab_hex/crab_hex_scene_cfg.py`: per-env hip/knee stiffness and damping when slop is
  on (a startup / reset event writing the implicit gains; the base config's commented `randomize_actuator_gains` is
  the precedent); unchanged otherwise. Explicit hip/knee only under #6's rule.
- New `crab_hex_forward_task/mdp/slop_dr.py`: per-env, per-leg draws at reset, with a private generator and log keys
  (the `rod_speed_dr.py` pattern).
- `crab_hex_forward_task/mdp/observations.py:285-308` (hooks at :273-284): the joint obs = rod-side angle in the
  commanded frame, when on; the D4 overwrite, before the history push.
- New `runner_obs.py` beside `slop_dr.py`: the runner's pins and settings at f8699f9f (the runner is not on this
  branch), with the parity fixture.
- `crab_hex_omni_task/config/crab_hex/dr_knobs.py` and `omni_knobs.py`: the knob parser, a typo guard for the new
  prefix, and the whitelist.
- Stand pipeline: `sn_dagger_spec.py` (expected env), `sh_dagger_spec.py` (`cfg_reasons`), `sh_starts.py:471-475`
  (start poses carry the offsets), the eval env builders (`hw_envs.py`), `tools/realized_plant.py` (provenance).
- Tests: neutrality (the `test_dr_stress_knobs.py` / `test_rod_speed_dr.py` / `test_hw1124_integration.py` patterns)
  and units for the spring target, offsets, dead bands and dead zone.
- **Pins.** Step 2 onward moves code_sha. It lands on a side branch after the H19 bake; merging needs a Task 4 relock.

**Cost:**
- Build: ~1-1.5 days of agent time.
- CPU: ~1 h.
- GPU: ~0.3 h check + minutes of smoke + ~3 h sweep; ~6-8 h only if step 7 runs.
- Robot time: none.

## 6. Decisions

- **D1, toe geometry: settled by Nick.** No refit; the error is randomized (#3).
- **D2, how the spring is built.**
  - Recommendation: the existing implicit PD at the drawn soft stiffness, with its target and the obs both on the rod
    side. This is the series spring, and it is stable at the sim's dt.
  - An explicit actuator is needed only for pin play (#6), under step 1's rule.
  - The earlier "explicit vs lowered gains" choice was a false either/or (audit B1).
  - The laptop proceeded on the old recommendation; this one replaces it unless you object.
- **D3** (step 6): posture-map correction vs training, and the bar a trained net must clear. **Settled by Nick
  2026-12-02: A, no training and no posture-map shift.**
- **D4, the synthesised inputs: settled by Nick** ("Yes, like the runner", 2026-11-30). §3 lists the construction.
  The runner's settings feed joint velocity as zero, not from the rod side as rev 1 said, and the IMU as zeros.
- **Q2, audit pass 2.** Does a posture-map shift that absorbs the toe-drop mean count as the geometry refit D1 rules
  out? Default unless Nick says otherwise: a calibration, not a refit. Moot after D3 = A (only B needed it).

## Audit trail (cap 2, reached)

**Pass 1 (opus·xhigh, on the first draft): 7 blocking** → fixed in rev 1, together with Nick's direction (no MEAS;
wide per-leg randomization from the logs; no refit; mass 128-159 kg).
- **B1:** D2 was not an either/or, and explicit drives have a recorded stability limit → D2 restated; step 1 checks
  stiffness against the limit and stance stability.
- **B2:** the validation gate passed by construction and sat inside reading error → it is now an implementation
  check.
- **B3:** the net may not see the sag → step 5's CPU read and D3.
- **B4:** the hip/knee split and damping are unidentifiable → both randomized.
- **B5:** hanging sag was double-counted → the spring's rest angle reproduces the hanging map.
- **B6:** the yaw construct was wrong → a dead band on the Body_Hip PD error.
- **B7:** there was no smoke before the sweep → step 4.

**Pass 2 (opus·xhigh, fresh, on rev 1): 3 blocking** → fixed by restatement; one mechanism is put to Nick.
- **B1:** the sag and sway reach the net in sim through columns the robot runner fakes (height scan, body velocity,
  joint velocity, yaw) → §3 restated; step 5 reports them separately; no step-7 gate credits them. Q1 (runner-faithful
  columns) goes to Nick.
- **B2:** the extreme cells would have been leg-symmetric → per-leg draws in every cell, plus a full-range cell.
- **B3:** a sag-only posture-map correction ignores the toe drop, which has the opposite sign → it is sized from step
  5's centre cell with every effect on. Q2 (does that count as a refit?) goes to Nick.
- **Also:** step 4's smoke now reads the realized dose back from the sim, and two range numbers were corrected
  (2.5-10 kN/m; 4.5-5.6 kN/m for 128-159 kg).
- **The pass-2 fixes were not re-audited** (the cap).

**Rev 2 (Nick's Q1 answer, not audited):** D4 replaces Q1. Reading the runner's code corrected rev 1's description:
joint velocity is fed as zero and the IMU as zeros, and priv_latent's mass and stiffness columns are pinned too.
Step 5 adds a centre cell with the IMU live.

**Gate check.**
- The old validation gate (passed by construction, inside the noise) is now an implementation check.
- Step 7's gate is set at D3 from step 5's numbers, before any training, and never credits sim-only columns.
- No other decisive gates.

**Premise.** Flex is downstream of the encoders (checked on run 8: 0 count changes in 5636 rows across the load
transfer).

**Left for implementation (not edited in):**
- Mass: KRABBY_DR_MASS adds kg on the 88.5-kg body link at startup, so 128-159 kg total means −31.3:0, drawn per env,
  not per episode.
- Yaw backlash: state whether 15-40 counts is full width or half width.
- Damping: state the reference inertia (leg vs stance share).
- Step 3: fix a δ tolerance before running.
- Force limits: no owner now that MEAS is gone (Nick's call).
- priv_latent: carries stiffness and mass ratios. D4 pins it for the stand net; a critic or teacher stage run under
  slop would still read the true values.
- Rate: the runner commands at 10 Hz (`net_hz`); this plan doesn't change the sim's rate.
- Step 1(b): use the hw1124 geometry (±11.5 in axes, 15° splay); if the stable floor is above run 8's secant, stop
  and ask rather than auto-raising it.
- Run 8's "skipped" rows are standdrive's coast skip, not the firmware band.
- Check that step 5's cell count fits the budget.
- Line refs: crab_hex_dimensions.py:173; stress_knobs.py under crab_hex_omni_task/config/crab_hex/.

**Size:** rev 2 is 8 steps / about 2,770 words (rev 1: 2,560; the reviewed first draft: 9 / 2,316, so +20 %, under
the one-third watch line); every addition traces to D4; no scope findings.

**Routing:**
- 2 × opus·xhigh auditors;
- haiku·medium evidence inventory;
- sonnet·high premise probes;
- the main session classified and applied.
