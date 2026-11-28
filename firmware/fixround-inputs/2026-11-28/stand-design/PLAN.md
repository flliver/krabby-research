# Krabby first stand: reconciled design and staged test plan

Design only. No serial or COM port was opened, and REPO and STAND were not modified. My scratch scripts are in `SCRATCH/stand-design/plan/`: `pad_counts.py`, `hedge_line.py`, `line155.py` and `line155_b.py`. They re-run analysis A's `stand_core.py` model.

**Tags:**
- [m] measured: STAND-CONTEXT or the owner's hardware notes.
- [code] read from firmware source at 0b2ccfe4, as cited by the control analysis.
- [mod] modelled: leg_model_v3, A's or B's model, or my re-runs.
- [d] arithmetic on measured values.
- [a] assumed, needs checking.

## Bottom line

1. **This test does not lift the robot.** Both geometry analyses agree that any belly lift (D > 0) means f = 1, which puts about 480-510 N on the hip and knee rods. That is at the 500 N rating with ideal vertical feet, and about 1450 N with toe friction [mod].
   - The first stand keeps D = 0: the belly stays on the table, and the legs take up to about **23% of the weight**.
   - **Hard limits per foot:** 8.0 lb is the top of the final load band, and 9.5 lb triggers an abort.
   - Even under worst-case toe friction (mu 0.6) this keeps every rod at or below about 400 N [mod]. The table is always the main support, so a fall is not physically possible.
2. **Stand line: hold the toe at model u = 15.5 in outboard of the femur pivot.** A and B both chose model u ≈ 12.5-13.
   - I moved the line 3 in outboard. The measured real toe sits about 3 in inboard of the model [m, one pose], so this line lands the real toe between 12.5 and 15.5 in out, whichever interpretation of that offset is true.
   - At this line the worst-friction f for 400 N is at least 0.27 in both cases. The A/B line would give 0.25 if the offset is real [mod; `hedge_line.py`].
3. **Moves are coordinated hip and knee steps along that line**, about +11 hip and +10 knee counts per 0.5 in of descent [mod].
   - The control analysis proposed hip-only loading. Both geometry analyses rule it out: a hip-only press slides the toe about 0.7 in inboard per 10 counts and turns friction into the dominant load.
4. **Load is measured, not inferred.** There is no current-to-force calibration, and the T law cannot regulate force. So each foot stands on a shipping or postal scale.
   - Touch means the scale reads at least 0.5 lb, or a paper slip under the toe is pinned.
   - Load stages are per-foot bands read from the scales.
5. **One leg moves at a time.** The host streams a leashed T (control section 5). The owner clicks every step. J is never used, except the dead-man hip-retract fallback.
6. **Blocking preconditions:**
   - The owner confirms that the FL hip-mount flex was addressed [m: "no force test on that leg until it's addressed"].
   - The owner approves this test's stand envelope. The GUI's standing rule is hip ≤ 560 on a solid stand until the owner decides.
   - Six scales are available.

---

## Part 1. Reconciling A and B

### 1.1 Where A and B agree (no action needed)

| Item | A | B | Verdict |
|---|---|---|---|
| Model refit | L_toe 31.79 in, pivot (2.92, 2.59) | same refit; chi2 8.6 / 28 | Same model [mod] |
| Model-to-robot offset at hip 866 / knee 264 | 2.8-4.2 in inboard, 0.7-1.2 in low | 2.9 in inboard, 1.1 in low | Agree; interpretation differs (D7) |
| Optimum pose at D = 0 | u 12.5, hip 731, knee 433 | toe r 12.7-13.0, hip 726-728, knee 431-433 | Within 5 hip and 2 knee counts. A uses the 1.0-in toe cap, B the lowest point of the tibia outline; A checked that these agree within 0.03 in |
| Rod force at f = 1, vertical feet | 480 / 504 N | 487-496 / 480-493 N | Agree [mod] |
| Largest f, vertical (400 / 500 N) | 0.79 / 0.99 | 0.81 / 1.01 | Agree |
| Largest f, mu 0.6 (400 / 500 N) | 0.27 / 0.34 | 0.28 / 0.35 | Agree |
| Hip lever, stand range | virtual work 3.73 ≈ 4.75-in triangle 3.85 | virtual work 3.76 ≈ triangle 3.87 | Agree. The 6.1-in lever overstates by about 25% here. Use virtual work |
| Knee lever | virtual work 2.74, link 3.20 | same | Agree. Virtual work is conservative and is used |
| Rod sense | hip in compression, knee in tension; back-driving lowers the body | same | Agree. **Back-driving unloads the feet**, which is the fail-safe direction |
| Friction structure | toe pushed outboard loads the hip, inboard loads the knee | hip-only press loads the hip, knee-only press loads the knee | The same physics |
| Final approach | path X rejected: toe arrives almost horizontal | single-joint approach rejected: 18° grazing angle | Agree: coordinated descent at about 21-22 hip and 19 knee counts per inch |
| Table clearance | ≥ 13 in at touch (model / C) | ≥ 15 in | Not binding |
| Yaw | no effect on in-plane statics; changes where the toe lands | same | Agree |
| Desktop conclusion | hips at the rating for any six-foot stand at table height | same | Agree |

### 1.2 Disagreements and how each is resolved

**D1. Approach path.**
- A recommends path C: knee 25 → 160 at hip 8, then hip to hover at knee 160, then knee to hover.
- B goes knee first to 363 at hip 0, then hip, which is like A's path A.
- **Resolved: path C.**
  - Knee about 160-164 is the measured FL configuration that cleared the belly over the full hip sweep [m, owner-watched].
  - Path C swings the toe at most 31 in out from the wall, against 36.7 in for path A [mod].
  - B's knee-first move has a body gap as small as 1.9 in at yaw 40. Path C keeps the femur at 2.5 in, the tibia at 7.7 in or more, and the table at 9.5 in or more (C4 worst) for pad heights 0-4 in [mod, `line155.py`].

**D2. Hover height.**
- A hovers 3 in above touch and B 4 in. The task asks for 1-2 in.
- **Resolved:**
  - A **pre-hover** at model +4 in above the pad top, where the owner places and levels the pad.
  - Then a coordinated descent to model +2.0 in. Since the real toe is 0-1 in lower than the model [m], that leaves a real gap of 1.0-2.0 in.
  - The owner measures that gap. It calibrates each leg's touch prediction (Stage 0).

**D3. Leg self-weight.**
- B adds it: an assumed 11-15 lb of moving leg relieves the hip rod by 190-260 N, so the hip net force crosses zero near f 0.37-0.52 and about 17 counts of hip play are taken up there.
- A ignores it, which is conservative.
- **Resolved:**
  - Limits use the no-relief numbers.
  - Expectation from B, marked [mod/a]: in this test (f ≤ 0.25) the hip rod stays loaded in its hanging sense. The hip should show little change and no backlash jump, and **the knee is the binding actuator**.
  - A hip backlash jump of about 17 counts at f < 0.3 would contradict the model. Record it.

**D4. Desktop "body height".**
- A reads it as a root/centre height about 0.17 m above the pivot (RMS error 14-25%).
- B reads it as pivot height with the tibia vertical (3 of 4 rows within 2%; misses at 1.35 m).
- **Unresolved.** B's fit is better but cannot explain 1.35 m. It does not affect this plan: both A and B computed their own forces, and those agree.

**D5. Lower support benefit.**
- At an 18 in support A gets 410 N and B 320 N, because of the hip arm below 500 counts (6.7 vs 4.7 in).
- **Unresolved.** The conservative value is A's. Not used here.

**D6. Geometry ensemble.**
- B's ensemble gives f400 of 0.63-0.70 for vertical feet; A gave scenario C only.
- **Resolved:** not binding at f ≤ 0.25. Friction binds first.

**D7. The 3 in model-to-robot offset.**
- A treats it as leg error, and its scenario C shifts the counts.
- B thinks an off-centre robot is more likely, which would be a table shift that leaves the counts unchanged.
- **Unresolved by evidence.** I re-ran the model to hedge it:

| Model line | Real toe u if the offset is absent / 3 in / 4 in | Vertical f400 | mu 0.6 f400 |
|---|---|---|---|
| u = 12.5 (A, B) | 12.5 / 9.5 / 8.5 | 0.79 / 0.61 / 0.57 | 0.27 / 0.25 / 0.25 |
| u = 14.0 | 14.0 / 11.0 / 10.0 | 0.75 / 0.69 / 0.64 | 0.29 / 0.26 / 0.26 |
| **u = 15.5 (chosen)** | 15.5 / 12.5 / 11.5 | **0.69 / 0.79 / 0.72** | **0.29 / 0.27 / 0.27** |

- With pads 2-4 in high the u = 15.5 line gives 0.25-0.29 [mod, `line155_b.py`].
- Counts on this line are about 18-40 hip counts below the u = 12.5 line at the same height.
- Stage 0 measures the real vertical offset of each leg. The fore-aft and outboard toe position is measured by plumb bob when the pad is placed.

**D8. Touch count spread.**
- A: 731 (model) to 691 (scenario C).
- B: ensemble hip 700-761, knee 412-460.
- **Resolved:** a touch window on the chosen line from row g + 2.0 to g − 1.0 (defined in 2.4). The expected touch is g + 1.0 if the offset is real and g + 0.0 if not, refined per leg by the Stage 0 gap.

**D9. Yaw axis location.**
- A rotates the leg plane about the pivot. B rotates it about the wall hinge, per the CAD notes, which is why B gets a larger fore-aft shift (±4.1 in at 15°, against A's ±3.2).
- **Unresolved, not measured.** It does not matter here, because each pad is placed under the hovering toe by plumb bob. For the leg-to-leg check, use B's larger shift.

**D10. Adjacent-leg convergence.**
- A: 13-15° at 11.5 in axis spacing, or 8.5-10° at 8.5 in.
- B: 11-18°.
- The axis spacing is assumed [a].
- **Resolved conservatively: no adjacent pair may converge by more than 8°.**

### 1.3 Control analysis vs geometry

| # | Control proposed | Geometry says | Resolution |
|---|---|---|---|
| C1 | CONTACT and LOAD by hip extension only, knees held | A hip-only press moves the toe 0.73 in inboard and only 0.25 in down per 10 counts (B), so friction would load the rods up to 10× | **Coordinated hip + knee steps** along the line, at a knee/hip ratio of 0.87 [mod] |
| C2 | Stop when the belly lift is ≥ 0.5 in | D > 0 means f = 1, which is 100% of rating with vertical feet | **No lift.** A belly-contact paper check every round; an abort if the belly lifts |
| C3 | Lift scale 0.02-0.04 in per hip count | 1/21.8 = 0.046 in per hip count with coordinated motion | Use the geometry figure |
| C4 | All six hips in lockstep | With the belly on the table the legs are nearly decoupled | **One leg at a time**: easier to watch, and HOLD reaches less moving hardware |
| C5 | Contact = progress rate drop, IS rise, or residual > 40 | An unloaded touch barely changes current. IS is uncalibrated [m] | The **scale or paper slip is primary**; driver signals are secondary |
| C6 | ERR STALL clears the home under load (:481-482) [code] | Back-drive unloads the foot within the press depth | Cap the press at 1.5 in (≤ 33 hip / 29 knee counts) past touch. Sag can then build at most about 33 counts of error (PWM ≤ 33, below the 60 ERR STALL band), so a sag ends in a 3 s quiet stop with the home kept [code + mod]. ERR STALL is then possible only while the host is actively leading a joint, and the 0.4 s no-progress pre-empt covers that case |
| C7 | L_max 120, quick tests (a)-(d) | — | Adopted: Stage −1 runs (a)-(c), and Stage 2a runs (d) |

---

## Part 2. Staged test plan

The laptop session runs `stand_driver.py` (Part 3). The owner stands at the robot with the main-power cutoff in hand and the laptop within reach.

**Roles:**
- **The owner:** clicks NEXT STEP, can press HOLD (Space) at any time, reads the scales, measures gaps and watches the hardware.
- **The laptop session:** starts the driver, reads the logs, keeps this checklist and calls go or no-go. It never sends motion on its own.

**Estimated time:** about 3 h. Setup takes 60-90 min.

### 2.1 Equipment

- **Six shipping/postal scales:** capacity ≥ 50 lb, resolution ≤ 0.2 lb, platform ≥ 8 × 8 in, auto-off disabled or a known timer [a].
  - Six are required for Stage 2 onward. With fewer, stop after Stage 2a.
- **Six pad stacks:** levelling shims (driveway) → scale → 8 × 8 in plywood top with a crosshair.
  - Keep each stack ≤ 3 in tall: lower pads are slightly better [mod].
  - Optionally, a removable ¾-in spacer between the scale and the plywood top. It lets the owner unload a foot by hand after a power loss (see 2.10).
- A plumb bob, a tape measure, a 2-ft level, a straightedge, a small square for the yaw angles, and paper slips.
- A main-power cutoff (inline switch or E-stop) on the main DC lead, reachable from the robot's end without reaching between legs.
- A laptop on its own small table 3-6 ft from the robot's end, running on battery. Tape the USB cable to the table leg with a strain-relief loop.

### 2.2 Preconditions (every one is a go/no-go)

**Site and table**
1. Choose the flattest dry patch of driveway: in daylight, no rain forecast, and nobody else (children, pets) within 6 ft.
2. Stand the table on its own feet, with no wheels or locked casters only.
3. Level the table top both ways to within 0.5° using shims under its feet [a]. A 2% driveway slope is about 1.15°, so expect shims.
4. Push each corner. It must not rock. Put chocks or a rubber mat under the feet.
5. Clear the zone: 40 in outboard of each side wall along the whole robot, and 2 ft at each end. The modelled toe swing reaches 31 in out of the wall [mod].

**Robot**
6. Centre the robot on its belly: 13.75 in of overhang each side, checked front and rear [m]. The robot must not tilt or rock on the table.
7. Paper slips: put one under the belly edge on each side, front and rear (four in all). They are the belly-contact check.
8. **Structure:**
   - The owner confirms the FL hip actuator mount was fixed (flex note [m]).
   - Inspect all six hip mounts, the knee actuators and all yaw mounts (FL flexed at PWM 128 and was fixed [m]).
   - Any visibly loose or flexing mount means no-go.

**Yaw**
9. Measure each leg's plan angle with the square, as on FL: + means knee end forward. Record it.
   - No adjacent pair (FL-ML, ML-RL, FR-MR, MR-RR) may converge by more than 8° (D10).
   - Yaws are never moved in this test. If the angles are wrong, fix them first in a separate supervised yaw_manual session.

**Power and tether**
10. Battery or supply charged. Main power on only after the laptop and driver are ready.
11. Outdoors: any mains device goes through a GFCI. No cable runs under a leg's swing zone.
12. The main cutoff is in the owner's hand or within 1 step.

**Owner envelope approval**
13. The owner approves this test's envelope:
    - hip up to row g − 2.0 of the line (2.4), about 755 counts at pad 0 and 713 at pad 2;
    - knee up to about 495 counts;
    - hip at knee 160 up to the pre-hover hip, 539-620 depending on pad height.
    The GUI's standing rule (hip ≤ 560 on a solid stand) is superseded for this test only.

**Power-up and homing (Curl only)**
14. Legs hang free and no pads are placed yet.
    - Start the driver. It opens the port **once**. FRONT resets [m], which is expected.
    - Turn main power on.
    - Run HOME: the existing Curl-only pass.
      - Hips must already be inside 0-560 and knees at their curl ends, which they are after a power-off rest.
      - Watch each HOME line follow a limit-switch end.
      - Knees spring out about 20 counts after the nudge; that is expected [m].
15. PRECHECK (driver, section 3.3) passes. It records:
    - IMU baseline roll and pitch. Expect within ±1° of level after step 3 [a].
    - Yaw raw counts.
    - IS baselines.
    - Pack V and I.

**Stage −1: bench checks (legs hanging, about 15 min; control quick tests a-c)**
16. (a) FLHL and FLKL single-joint leashed moves of 30, 60, 100 and 150 counts, inside P1-P2 space (hip ≤ 400 at knee 25-160). Record the final residual, PWM at stop, coast and any quiet stop. Set coast_est and the lead L from these.
17. (b) The leash 0.4 s pre-empt on FLHL. Command a step against nothing. Check that no ERR STALL occurs in 3 trials.
18. (c) H latency. HOLD from a moving FLKL. A PWM-0 frame from all three boards must arrive within 0.7 s, in 3 of 3 trials.
19. The owner practises HOLD (Space) and the main cutoff once.

**Go to Stage 0 only if 1-19 all pass.**

### 2.3 Pad height, per-leg reference g, and the line

- **Pad height.** p is the height of the pad top above the driveway under the table.
- **Pivot-to-pad measurement.** P2P_i is measured per leg by tape, plumb, from the hip pivot bolt centre down to the pad top. On level ground with no pad it is 36.5 in [m].
- **Line row.** Each leg uses its own ground row g_i = 36.6 − P2P_i (in), rounded to 0.25. The 36.6 is the model's pivot height above the plane z = −34 [mod].
- **Pad levelling.** Shim every pad until all six P2P_i agree within ±0.25 in. That cancels the driveway slope; 2% is ±0.8 in across the 79 in toe span [mod A].

**Line table** (model, yaw-independent; FL geometry used for all legs). The row is the toe's lowest point above the plane 36.6 in below the pivot. Knee T = 1 − k/S, using that knee's own S from SWEEP (about 785).

| Row (in) | Hip | Knee | | Row (in) | Hip | Knee |
|---|---|---|---|---|---|---|
| +7.0 | 539 | 338 | | +2.0 | 668 | 418 |
| +6.0 | 567 | 353 | | +1.5 | 679 | 427 |
| +5.0 | 594 | 368 | | +1.0 | 691 | 436 |
| +4.5 | 607 | 376 | | +0.5 | 702 | 445 |
| +4.0 | 620 | 385 | | 0.0 | 713 | 455 |
| +3.5 | 632 | 393 | | −0.5 | 724 | 464 |
| +3.0 | 644 | 401 | | −1.0 | 734 | 474 |
| +2.5 | 656 | 410 | | −1.5 | 745 | 484 |
| | | | | −2.0 | 755 | 495 |

- **Rate at touch:** 21.8 hip and 19.0 knee counts per inch, a knee/hip ratio of 0.87.
- **A 0.5-in step** is about +11 hip and +10 knee counts. That is close to the smallest step the leash can make, given 8-13 counts of coast [m].

**Key targets by pad height** (rows relative to g):

| Point | Row | p = 0 (g = 0) | p = 2 (g = 2) | p = 3 (g = 3) |
|---|---|---|---|---|
| Pre-hover (pad placement) | g + 4.0 | 620 / 385 | 567 / 353 | 539 / 338 |
| Hover (Stage 0 end; real gap 1-2 in) | g + 2.0 | 668 / 418 | 620 / 385 | 594 / 368 |
| Expected touch if the offset is real | g + 1.0 | 691 / 436 | 644 / 401 | 620 / 385 |
| Expected touch, model | g + 0.0 | 713 / 455 | 668 / 418 | 644 / 401 |
| Touch window ends (no touch means stop) | g − 1.0 | 734 / 474 | 691 / 436 | 668 / 418 |
| Absolute envelope cap | g − 2.0 | 755 / 495 | 713 / 455 | 691 / 436 |

For pad heights in between, read the line table at the row for the leg's own g. Cells are hip / knee counts [mod].

**Each leg's yaw dependence** [mod; x is outboard of the wall; fore-aft is from the pivot, and up to 1.9 in more if the yaw axis is the wall hinge (D9)]:

| Yaw | Toe x (real u 12.5-15.5) | From table face | Fore-aft shift |
|---|---|---|---|
| −10.6° (FL back extreme) | 15.2-18.2 in | 29-32 in | 2.3-2.9 in back |
| 0° | 15.4-18.4 in | 29-32 in | 0 |
| +13.2° (FL as stored [m]) | 15.1-18.0 in | 29-32 in | 2.9-3.5 in forward |
| +40° | 12.5-14.8 in | 26-28.5 in | 8.0-10.0 in forward |

- Counts and forces do not depend on yaw. Only the pad location and the neighbour gap do.
- The body gap shrinks from 4.2 to 3.6 in at 40°, and table margins stay at 13.6 in or more [mod].

### 2.4 Stage 0: hover

Order: **FL, FR, ML, MR, RL, RR**, one leg at a time and one joint at a time. All moves are leashed T at lead L 100-130, which is the unloaded break-free PWM [m]. The p_nom used before pads are placed is the owner's measured stack height.

| Step | Move | Target counts | Clearance at worst yaw, pads 0-4 [mod] |
|---|---|---|---|
| S0.1 | Knee only, hip at home (about 0; T cannot go below 8) | knee 25 → 160 | table ≥ 14.5 in (C4); femur-body ≥ 2.5; tibia-body ≥ 7.7; ground ≥ 14.8 |
| S0.2 | Hip only, knee at 160 | hip → pre-hover hip (539-620) | table ≥ 9.5 (C4); body ≥ 2.5; ground ≥ 9.2 (C) |
| S0.3 | Knee only, hip held | knee 160 → pre-hover knee (338-385) | ground ≥ 3.0 (C); a +40-count knee overshoot still leaves ≥ 0.8 |
| S0.4 | The owner centres the pad under the toe by plumb bob, shims it level, measures P2P_i and enters it. The driver computes g_i | — | — |
| S0.5 | Coordinated descent in 1.0-in steps (about +24 hip / +17 knee) from row g_i + 4.0 to g_i + 2.0 | hover counts (2.3) | table ≥ 12.6; body ≥ 3.5 |
| S0.6 | The owner measures the gap G_i from the pad top to the toe's lowest point | — | — |

- **Go/no-go for each leg:**
  - G_i is 1.0-2.0 in. If not, the driver steps 0.5 in up or down along the line, at most 2 steps. Outside 0.5-3.0 in at hover means a geometry mismatch: stop and re-measure P2P_i.
  - The toe is over the pad crosshair within ±1.5 in.
  - The model FK toe u is within ±0.75 in of the line.
  - No ERR line. Uncommanded joints drifted ≤ 8 counts. Yaw changed ≤ 20 counts.
  - IS while moving is 10-17 [m]; at rest it is 6-11 [m].
- **Per-leg offset estimate:** dz_i = 2.0 − G_i, which is how much lower the real toe sits than the model; expect 0-1 in [m].
- **The owner watches:**
  - the femur hub and tibia passing the body during S0.1-S0.2 (minimum 2.5 in);
  - the toe swing at S0.2, up to about 31 in out;
  - from the second leg of each side onward, the gap between neighbouring knees and tibias. Press HOLD if it is under 3 in [a].

### 2.5 Stage 1: touch (no load)

The same order, one leg at a time. Every leg stays at touch when it is done.

- **Predicted touch row:** g_i + dz_i, which is the hover row minus the measured gap.
- **Approach:**
  - 0.5-in coordinated steps (about +11 / +10 counts), at lead L ≤ 90 near touch.
  - Before each step the owner checks the scale and slides a paper slip under the toe.
  - From the predicted row + 0.5 in onward, the owner checks after every step.
- **How touch is detected** (primary, owner):
  - the scale reads at least 0.5 lb above its tare (tared with its plywood top), **or**
  - the paper slip is pinned.
- **Secondary (driver):** the step stops short (residual ≥ 20 at PWM ≥ 60), or progress falls below 30% of the free rate, or IS rises above baseline + 5 (control section 5). A secondary flag alone halts the leg and asks the owner to check the scale and paper.
- **Expected counts:** the predicted row ± 0.5 in. Typically 691-713 hip and 436-455 knee at pad 0; 644-668 and 401-418 at pad 2 [mod].
- **Go/no-go for each leg:**
  - Touch is found between rows g_i + 2.0 and g_i − 1.0.
  - The scale reads 0.5-3.0 lb at the touch step. Above 3.0 lb, the driver backs one step up and records an over-press.
  - The pad did not move.
  - The toe u is within ±0.75 in of the line.
  - The toe sits on the plywood top, not on its edge.
  - Paper slips under the belly are still pinned. IMU roll and pitch have changed less than 0.5° [a].
  - The driver stores touch_h_i and touch_k_i.
- **If no touch by g_i − 1.0:** stop that leg and step it back to hover. Likely causes: a wrong P2P_i, a pad lower than measured, or a leg unlike FL. Re-measure before retrying.

### 2.6 Stage 2a: single-leg characterisation (FL only)

This stage measures what the load stages need: pounds per step, the self-lock behaviour (control quick test d) and mount flex.

1. FL alone, from touch, 0.5-in coordinated steps.
   - Lead L starts at 70. It rises by 10 on a saturated step (no progress for 0.4 s), up to an L_max of 120.
   - After each step the owner reads the FL scale.
2. Stop at 3.0-4.0 lb. Then **observe for 30 s at PWM 0**.
   - Self-locking: the sag is ≤ 5 counts and the scale drops ≤ 0.5 lb.
   - A sag of 6-25 counts or a slow scale decay means a partial back-drive. Record it.
3. Continue to 6.0-7.0 lb and observe 30 s. Then 7.0-8.0 lb and observe 30 s. While loaded, the owner watches the FL hip mount bolts and the knee actuator.
4. Unload in 0.5-in reverse steps (hip −11, knee −10) to below 0.5 lb, then stay at touch.

**Expected** [a: compliance unknown]:
- 2-8 lb per 0.5-in step;
- 1-3 steps to reach 8 lb;
- press depth 0.5-1.5 in past touch, which is +11 to +33 hip and +10 to +29 knee counts.

The table below is per foot [mod, conservative levers, u 11.5-15.5, pads 0-4 in; vertical / worst friction mu 0.6 / IS assumed]:

| Foot load | Knee rod, vertical | Max rod, mu 0.6 | IS while stepping |
|---|---|---|---|
| 3.5 lb (15.6 N) | 38-67 N | 147-172 N | 10-20 |
| 6.5 lb (28.9 N) | 71-124 N | 274-319 N | 10-22 |
| 8.0 lb (35.6 N) | 87-153 N | 337-392 N | 10-25 |

- The hip rod's net load changes little (self-weight relief, D3).
- IS at rest returns to 6-11 [m].

**Go/no-go before the six-leg stages:**
- The 8-lb level was reached within 1.5 in of press.
- Sag ≤ 5 counts in every 30-s observation. If sag is above 10, actuators back-drive and T cannot hold (control section 6.2). End the load stages and report.
- No ERR line. IS ≤ 30 throughout. No visible mount flex.
- Unloading returned the scale to 0 ± 0.5 lb.
- Record the FL pounds per step. It is the count prediction for the other legs.

### 2.7 Stages 2-4: six-leg load rounds

**Each round:**
- Legs step in the order FL, FR, ML, MR, RL, RR, one leg at a time.
- Each leg takes 0.5-in coordinated steps until its scale is inside the round's band.
- The leash rules are as in 2a (L 70 → 120, pre-empt 0.4 s).
- After each step, the driver recomputes the model toe u from the counts and chooses the next step's hip/knee split so that |u − u_touch| stays ≤ 0.5 in.

**At the end of each round:**
- 30 s observation;
- the owner reads all six scales and enters them;
- check the belly paper slips, IMU, pack V and I, and yaw counts.

| Stage | f target | Each foot (band) | Total (f) | Expected press past touch, per leg [a] | Expected counts past touch |
|---|---|---|---|---|---|
| 2 | 0.10 | 2.5-4.0 lb | 15-24 lb (0.08-0.12) | 0.25-0.75 in, 1-2 steps | hip +6 to +17, knee +5 to +15 |
| 3 | 0.20 | 5.5-7.0 lb | 33-42 lb (0.17-0.22) | 0.5-1.25 in | hip +11 to +28, knee +10 to +24 |
| 4 (max) | about 0.23 | 7.0-8.0 lb | 42-48 lb (0.22-0.25) | 0.6-1.5 in | hip +13 to +33, knee +11 to +29 |

- Absolute counts are touch_h_i and touch_k_i plus these.
- Replace the press-depth estimates with FL's measured pounds per step from 2a.
- **Rod forces at the Stage 4 maximum** [mod]: knee ≤ 153 N with vertical feet, and ≤ 392 N at mu 0.6.

**Per-step checks (go, or this leg stops):**
- The foot is ≤ its band top. Above it, step this leg back once.
- Press past touch is ≤ 1.5 in (+33 hip / +29 knee), and the counts are ≤ the envelope cap (row g − 2.0). If the press cap is reached below the band, the leg is done for this round. Stage N+1 for all legs is then no-go: something is more compliant than expected, so check the mounts.
- Toe u drift ≤ 0.5 in, and the toe has not visibly slid on the plywood.
- No ERR STALL, ERR HOME or SYNC line. SENS is E on all 12 hips and knees.
- IS ≤ baseline + 12 is normal; above that is a warning, and IS > 30 is an abort [a].
- PWM ≥ 100 for ≤ 3 s in total per step.
- Uncommanded joints drift ≤ 8 counts. Yaws drift ≤ 20.

**Per-round checks:**
- Every belly paper slip is still pinned. A loose slip means the belly lifted: abort.
- IMU roll and pitch are within ±0.5° of baseline [a]; abort beyond 2.0°.
- Sag at PWM 0 over 30 s is ≤ 5 counts on every joint.
- The sum of the six scales is in the round's total band.

**Abort thresholds at any time:**
- any foot ≥ 9.5 lb, which is about 465 N on a rod at mu 0.6 [mod];
- sag > 25 counts on a hip or > 30 on a knee;
- pack current > 15 A [a].

**Recommended maximum: Stage 4** (each foot ≤ 8.0 lb, f ≤ about 0.25). Do not go further in this test.
- Going further needs: data from this run, low-friction pads (mu about 0.1-0.2 would allow f about 0.5 [mod A]), and the firmware items in 3.6.

**The owner watches every step:**
- the moving foot on its plywood (skating or rolling);
- the hip mount bolts and knee actuator of the moving leg;
- the leg swinging fore-aft, which means the yaw is back-driving;
- the table feet (walking or rocking);
- the belly paper slips;
- sounds such as clicking, grinding or a motor straining with no motion;
- hot-motor smell;
- the scale display: if a scale turns off while loaded, its later readings are invalid.

### 2.8 Unload and return

1. **Unload in reverse rounds** (RR → FL), one 0.5-in reverse step per leg per pass (hip −11, knee −10).
   - Stage 4 → 3 → 2 bands, then every foot below 0.5 lb.
   - Unload the most-loaded foot first if any foot is above its band.
2. **Lift each leg** along the line to hover (row g_i + 2.0), then pre-hover (g_i + 4.0), in 1-in steps.
3. **Retract one leg at a time:**
   - knee to 160 at the pre-hover hip (S0.3 reversed);
   - hip to home at knee 160 (S0.2 reversed);
   - knee to 25 (S0.1 reversed).
   The margins are the same as on the way out.
4. **Park:** Curl only, or power off at hip about 0 and knee 25. Remove the pads after all legs are retracted.
5. **Post-checks:**
   - inspect all mounts;
   - compare the hip home with the curl switch (within 10 counts);
   - save the log and the summary JSON.

### 2.9 Abort procedures

**HOLD ALL** (Space, Esc, the red button, the STOP file, or closing the window):
- It sends `\nH\n` three times. All motors turn off and all targets are cleared [code].
- **This is not a position hold.** If the actuators self-lock, the legs stay where they are. If not, the robot settles onto the table, which is safe: the feet unload.
- The driver must confirm a PWM-0 frame from all three boards within 0.7 s. If it cannot, it shows **CUT MAIN POWER**, and the owner cuts it.
- Then: hands off, nobody between legs, wait 10 s, read the scales and the driver status.

**HOLD with feet loaded:**
1. If every joint still has SENS E and a finite position:
   - pick LOWER;
   - unload with leashed T reverse steps, one leg at a time, most-loaded foot first;
   - then follow 2.8.
2. If a hip's home is lost (ERR STALL or ERR HOME; T refused):
   - **unload that leg by hip retraction alone**, with J pulses (hip curl, PWM ≤ 80, ≤ 0.3 s, dead-man held). Hip retract lifts the toe up and outboard, and is clear everywhere [mod B].
   - Then the other legs by T.
3. If a knee's home is lost:
   - its hip retracts by T or by J pulses. The knee is never jogged.
4. After any home loss:
   - once all feet are clear of the pads, retract and run Curl only again, legs hanging;
   - then stop for the day and review.

**Main power loss:**
- The motors stop. The boards keep running from the FRONT USB 5 V [m], so the homes may survive.
- Feet loaded ≤ 8 lb with the table carrying ≥ 75% is stable [mod]. Nothing is urgent. Do not touch for 10 s.
- **On restore:**
  - The driver checks for "Krabby Ready", "--- SYNC ---" or ROLE lines and for SENS/pos consistency.
  - If nothing reset and the homes hold, unload with T (2.8).
  - If any board reset, treat its joints as home-lost (above).
- **If power cannot be restored:** the owner slides out the removable spacer under each loaded foot, most-loaded first. That is ≤ 9.5 lb × mu, so ≤ 6 lb of pull [mod]. The feet then hang free, and normal Curl homing is possible after power-up.

**Host crash, USB pulled, or driver frozen:**
- The leashed design means a motor ends at or short of a safe goal and stops within about 1-4 s [code + mod].
- If any motor is still running after 2 s, **cut main power**.
- **Do not reopen the port** from a new process while loaded: it resets FRONT [m].
- Recover as for a power loss.

**One leg slipping** (the toe skates off its line, the scale drops suddenly, the pad shifts, or the leg swings fore-aft):
1. HOLD.
2. The owner checks that the slipped leg is clear of the table, its neighbours and the pad edge.
3. Unload that leg first: reverse T steps if its toe is still on the plywood, otherwise hip-only retract.
4. Then unload the rest, and return.
5. End the test and review the yaw counts and toe-u log. Do not reload that day.

**Table moving** (sliding, rocking, or a foot lifting):
1. HOLD immediately.
2. The owner steadies the table from its end only, never between legs.
3. Unload all legs in reverse rounds, then retract.
4. Re-level and chock before any retry, and repeat Stage 1 (all touch counts are invalid).

**Belly lift seen** (a paper slip comes free, or the IMU changes by more than 2°):
- HOLD.
- Unload the two most-loaded legs first.
- End the test. The f model or the scale readings are wrong.

**Follower telemetry stale for more than 0.6 s:**
- The driver shows "H CANNOT REACH <board>: CUT POWER" [code: there is no watchdog]. Cut main power.

---

## Part 3. Driver specification: `stand_driver.py`

This builds on control section 5, with the geometry changes from 1.3. It is written in the yaw_manual style.

### 3.1 Must do
1. **Port handling** (control section 5):
   - Open the port once: 250000 baud, timeout 0.01, dtr = False, rts = False.
   - Own the port from HOME to exit, and never reopen it.
   - Treat the FRONT reset at open as expected, then run HOME (Curl only) and PRECHECK.
2. **Threads:**
   - A 5 ms supervisor thread does all serial I/O under an RLock.
   - The Tk UI calls engine methods only.
   - Logging goes through a queue.
   - The UI heartbeat halts a step if the UI is stale for more than 1 s.
3. **Leashed T only** (control section 5):
   - Every 100 ms: x_cmd = x + sign·min(L, |x_goal − x|), all active joints in one line, 6-decimal fractions, ≤ 150 B.
   - Fractions:
     - hip f = (x − minStop + 0.5)/(maxStop − minStop);
     - knee f = 1 − (k − 0.5)/S_i, with S_i from that knee's SWEEP travel line.
   - S_i is verified by slope to within 1.5%.
   - Stop a joint with T at its current x when:
     - it has moved Δ − coast_est (coast_est from Stage −1); or
     - there has been no progress of ≥ 3 counts for 0.4 s; or
     - 4 s have passed.
4. **Geometry layer (new):**
   - Embed the u = 15.5 line table (2.3) and FK from leg_model_v3 with the A fit. One set of FL parameters is used for all legs.
   - Per leg it keeps: g_i (from P2P_i), dz_i (from G_i), touch_h_i and touch_k_i, and the touch u.
   - A coordinated step names both joints of one leg, with Δhip and Δknee from the line at the current row; the knee/hip ratio is about 0.87 near touch.
   - After each step it recomputes the toe u and corrects the next split so that |u − u_line| ≤ 0.5 in when loaded and ≤ 0.75 in in the air.
5. **The phase machine** of Part 2:
   - PRECHECK → HOME → BENCH (−1) → HOVER (S0.1-S0.6) → TOUCH → CHAR (2a, FL) → LOAD2 → LOAD3 → LOAD4 → UNLOAD → RETURN → DONE.
   - Each NEXT STEP click (1 s debounce, never bound to Enter) runs exactly one step of one leg. The step is previewed first, with its counts, fractions and expected scale band.
6. **Operator entries:**
   - P2P_i (S0.4), G_i (S0.6), touch confirmation (scale and paper), the scale reading after every loaded step, all six scales and the belly-slip state at each round end;
   - check boxes for preconditions 1-13.
   - The driver keeps the per-foot and total-f bookkeeping and shows the band status.
7. **Verification after each step** (control section 5):
   - moved joints end within [start, x_cmd_final + 15];
   - uncommanded joints drift ≤ 8;
   - yaws drift ≤ 20 at PWM 0;
   - a stop with residual ≥ 20 is reported with its PWM;
   - all joints show PWM 0 and EN 0 for 2 frames before the next click.
8. **Aborts to HOLD:**
   - everything in control section 5's abort list;
   - plus: a foot ≥ 9.5 lb; belly slip loose; IMU change > 2.0°; toe u drift > 1.0 in when loaded; press past touch > 1.5 in; touch not found by g_i − 1.0 (that leg only, a soft stop).
9. **HOLD:** as in control section 5. It sends `\nH\n` three times at 50 ms spacing and verifies a PWM-0 frame from all three boards within 0.7 s; otherwise it shows CUT MAIN POWER. It keeps monitoring for SETTLING ONTO TABLE. It never re-arms by itself, and from STOPPED only LOWER/UNLOAD is offered.
10. **The J fallback** (LOWER only): hip retract on a home-lost hip, PWM ≤ 80, ≤ 0.3 s pulses with a dead-man, an automatic `J<n> 0` three times, and PWM 0 verified within 0.7 s.
11. **Logging:**
    - every TX and RX line with a monotonic timestamp;
    - a JSONL event per step: counts, fractions, row, model u, residuals, PWM and IS traces, scale entries, IMU, BATT, clicks and abort reasons;
    - a summary JSON at exit, including touch_h_i, touch_k_i, dz_i, pounds per step and sag.
12. **Modes:**
    - `--dry-run` prints every step's counts for the entered g_i;
    - `--selftest` uses the FakeLink, an exact port of the firmware update() (control section 5), and replays HOLD, ERR STALL, sag, stale-follower, port-reset and press-cap cases.

### 3.2 Must refuse
1. **Any J, B, C (other than the HOME Curl-only pass), V, or yaw-named (xxHY) command after PRECHECK.** The only exception is the dead-man hip-retract J fallback in LOWER.
   - Reasons: J has no guard or timeout [code]; V blocks the leader for up to 300 ms per follower; T aborts calibration.
2. **Any target outside the per-leg envelope:**
   - hip < 8 or knee < 25 (T clamps [code]);
   - the path rules: during S0.1 the hip stays at home; during S0.2 the knee is within 160 ± 15 and the hip ≤ the pre-hover hip; during S0.3 the knee ≤ the pre-hover knee;
   - anything past the envelope cap (row g_i − 2.0);
   - once touched, anything past touch + 33 hip or + 29 knee.
3. **Any single-joint move once a leg is below its pre-hover row,** except a hip-only retract during an abort. That forbids hip-only presses, knee-seeking touch and path X.
4. **Moving two legs at once**, or starting a step before the previous one is verified.
5. **Any load step if:**
   - no scale reading was entered for that foot after its last step; or
   - that foot is at or above its band top; or
   - the total for the stage is already met.
6. **Advancing a stage** before the previous stage's go/no-go record is complete. Specifically:
   - LOAD2 without a passing CHAR (2a);
   - LOAD3 or LOAD4 after any press-cap hit;
   - any stage beyond LOAD4. There is no L > 120, no PWM 150 leash, and no belly lift.
7. **HOME while any foot is loaded:** the owner must confirm all scales are below 0.5 lb and the legs hang free.
8. **Running with an unmet precondition:**
   - firmware not hallcal-1125/6cb51640 on all three boards;
   - telemetry below 15 Hz from any board;
   - any SENS not E;
   - no S_i;
   - the FL mount or envelope boxes unticked;
   - fewer than six scales for LOAD stages.
9. **Re-sending a same-direction T to a latched joint** (control section 1 latch). Release it only by a reverse step or HOLD.
10. **Opening a second port, or reconnecting after the link dies.** Instead show "do not reopen while loaded; cut main power if motors run".

### 3.3 PRECHECK (control section 5, extended)
- Version check on all three boards.
- ≥ 15 Hz for 3 s from FRONT, LEFT and RIGHT.
- All 12 hips and knees SENS E with a finite pos.
- No ERR line in 10 s. All PWM 0.
- BATT and IMU valid. IMU roll and pitch within ±1° [a].
- Record the yaw raw counts and IS baselines.
- S_i present. No STOP file.

### 3.4 Known limits the driver cannot fix (from control section 6)
- The T law is P-only at Kp 1, with no hold mode. A loaded hold depends on self-locking.
- H is "motors off", not a hold.
- There is no firmware watchdog, and a broken follower link cannot be stopped by H.
- ERR STALL clears the home [code]. That is why the press is capped at 1.5 in (C6).

### 3.5 Firmware items before any test beyond Stage 4 (control section 6; not needed for this test)
- A host heartbeat watchdog on the leader and the followers.
- A hold band that is not a stall, plus a break-free PWM floor.
- ERR STALL with less than 3 edges moved keeps the home.
- WARN TSTOP for quiet stops.
- Strict parsing with acks.
- A current cut.
- Disable FRONT's auto-reset.
- A follower can rejoin after a reset.

---

## Uncertainties that most affect this plan
1. **Toe friction and toe-u drift** [mod/a]. These set the 8.0 lb per-foot limit. Real mu between the toe and plywood is unknown; 0.6 is used as the worst case.
2. **Compliance** (pounds per step) [a]. Stage 2a measures it. The press cap stops the test if compliance is much larger than expected.
3. **Self-locking** [a]. Stage 2a measures it. A non-locking actuator leaks load to the table, which is safe but ends the load stages.
4. **Knee rating** of 500 N [a]. The force available at PWM ≤ 120 is unknown. A saturated leash simply stops, which is safe.
5. **Other five legs** are assumed identical to FL [a]. Stage 0's G_i and Stage 1's touch counts check each leg.
6. **Robot weight** of 194 lb [a: the desktop plant mass]. The scale total gives a direct check only at f; it does not give the weight.
