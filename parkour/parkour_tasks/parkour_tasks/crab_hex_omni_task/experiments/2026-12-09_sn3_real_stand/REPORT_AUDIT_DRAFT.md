## AUDIT-TRAIL items 7, 12, 19-23 (bundle `context/spec/AUDIT-TRAIL.md`, "left for implementation")

* **7, the +-1.5-deg tilt-change band's reference.** The robot's own value: the band is |sim change - robot change|
  <= 1.5 deg per axis, with the robot's change over the lift (table -> after up 6) = roll +1.32 / pitch +0.28 deg
  (firmware frame; MEM-SU:100, re-computed from belly_gaps.csv's IMU columns: +1.33 / +0.25). Not absolute.
  `scripts/sn3_replay_read.py:91, :118`; STEP4_REPLAY.md section 2 (sim +0.53 / +0.23 and +0.51 / -0.21: pass).
* **12, the stale 23.5-in figures.** Everything in sn3 uses 23.0 in: h_start = 23.0 x 0.0254 + 0.15875 = 0.743 m, and
  the nominal 3-in rise ends at 0.819 m (SIM-MATCH row 19's corrected figures). The scan input (E 89-196 =
  clip(h_lim - 0.3)) runs 0.443 -> 0.519 on the nominal run; over the fine-tune's range (tables 22.5-24.0 in, rises
  2-4 in) 0.430 -> 0.570. E 15 = (h_lim - 0.9134) / 0.4 runs -0.426 -> -0.236 on the nominal run.
* **19, the shared current-sense function on the laptop.** Exported with the step-5 export: `exports/step5/sn3_cs.py`
  (the same file as `exports/step4/sn3_cs.py`, sha in `sn3_export.json`), with the fitted law's constants (alpha per
  class, G, K, the seeds rule) in `sn3_export.json -> current_sense`, and step 4's stream bands in
  `exports/step4/res0_bands.json`. The goldens drive it from fw3 lines (`golden/seq_XX.json`), so the laptop can check
  its copy tick by tick before step 9.
* **20, a joint still paused at T_end.** Counted as NOT cleared, and booked apart: the eval records it per joint
  (`eval.json -> paused_at_T_end`; `gates.json -> G5_runlike.joints_paused_at_T_end_*`, student and control). It is not
  a plant-driven stop: that needs 10 s of pause (the wrapper's stop flag), and step N ends 5 s after the limiter reaches
  the command. Step 5's gate G5 compares plant stops and reports paused-at-T_end beside them; 8b should book it the same
  way (not cleared, not a stop).
* **21, the "modelled drive PWM" for L1.** fw3's error is to its T target, which the runner's lead servo sets to
  out + dir x L and re-sends while the joint runs, so fw3 drives at about L. The sim (sn3_wrapper, SIM-MATCH row 20,
  Nick's 0.234-s clock): 0 before the T write; after a latency of 0.114 s, fw3's ramp of 5 per 10 ms up to L (|PWM|
  crosses 60 at 0.234 s); L while driven, where the robot reads L less the travel since the last T line; 0 from the
  stop. Robot gate-1 mean |pwm_fw| per move (fw3 runs, results/step4_fix_r1/pwm_robot_gate1.json): L 150 median
  147.8 (n 9 moves), L 110 103.7 (n 335). So held-L is close; the IS generator and the function share P and the
  level law, so u and c barely move. (An earlier draft compared PWM with |goal - out|; that was wrong and is dropped.)
* **22, the PWM-150 air half passes by construction.** Agreed: the IN seeds come from the same strokes, so the air half
  at 150 is not an independent test. The loaded law at 150 rests on RRHL's 2 loaded moves (sim lift band
  0.46-1.45, nominal 0.87-1.01; RES0.md v4) and 8b's first jump. Step 5 adds no robot evidence here.
* **23, the out-direction air speed at 150.** Still ASSUMED: the sim draws 0.75-0.90 x rated for hips (rated 26.6 mm/s x
  5.273 = 140.3 counts/s), 0.60-0.75 for knees (sn3_wrapper AIR_FRAC_L150). The rated figures come from the hw1124 plant
  facts; no datasheet was checked (no network fetches from the desktop). The in-direction hips' measured 0.89 x rated
  sits at the top of the drawn hip range.
