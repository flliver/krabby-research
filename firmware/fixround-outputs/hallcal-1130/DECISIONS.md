# hallcal-1130 (fw3): owner decisions, the stage table and open items

Branch `feat/hall-calibration-end-detection-fw3`, based on `9922c9e3`. The inputs are `firmware/fixround-inputs/2026-11-28/BRIEF.md` with its amendments in `firmware/fixround-inputs/2026-11-30/README.md`, plus items 8-12 of the fw3 job.

Rules followed throughout:
- Every owner decision ships its **safer option as the default**.
- A looser alternative can only be selected **at compile time** (a `-D` define, or a constant edited in source). No runtime command makes anything looser. Runtime commands can only stop, refuse or narrow (C's leg list).
- No safety setting is stored in EEPROM. EEPROM holds calibration data only (limits and kinds, and with them each knee's saved stroke S, which item 3a reads as its nominal).
- A refusal always prints a line, and nothing clamps silently: `WARN T clamped <names> (to its limits)`. Each joint is reported at most once per reason per second; a joint not yet reported prints at once.

`MANIFEST.md` lists each hex's decision constants.

## 1. Owner decisions

### D1. Host-silence watchdog timeout (item 2)

| | Value | Select with |
|---|---|---|
| **Default** | **750 ms** | `KRABBY_HOST_WATCHDOG_TIMEOUT_MS` (`src/actuator/host_watchdog.h`) |
| Alternative | 1000 ms | `-DKRABBY_HOST_WATCHDOG_TIMEOUT_MS=1000` |
| Off (not recommended) | no watchdog | `-DKRABBY_HOST_WATCHDOG_ENABLED=0` (WDOG line reads `off`) |

**What the boards see.** Gap statistics on the laptop (2026-11-30 README, runs 2-4 and 8, so N = 4 runs for the max):
- median 0.156 s, p95 about 0.33 s, max 0.344-0.36 s;
- once 0.41 s (11-29).

Four runs bound the typical maximum, not the tail. The single 0.41 s event shows the tail goes past it.

**The T stream's own gaps are longer (host review round 2, DP-2).** A batch sometimes carries no T, so two batch gaps add up: the laptop's logged gaps between T lines with a target held reach **0.641 s** (runs 114016 and 140421). The margins below use that figure for a host without a keep-alive. **A T stream alone is not a safe feed**: every host must run the own-thread `C KA` whenever a joint is live, not only during C.

**Margin with the keep-alive** (`C KA` every 0.1 s from its own thread; SDK `start_keepalive`):

| Board | Longest silence it can see | Margin to 750 ms | Margin to 1000 ms |
|---|---|---|---|
| FRONT | 0.1 s period + 1 FRONT loop pass (≤ about 60 ms) = 0.16 s | 0.59 s | 0.84 s |
| LEFT / RIGHT | 0.16 s + the relay (≤ 1 FRONT pass, about 60 ms) + 1 follower pass (about 12 ms) + link (about 1 ms) = 0.23 s | 0.52 s | 0.77 s |

**Margin without the keep-alive** (a host streaming T at 10 Hz but batching like the laptop; worst logged T gap 0.641 s):

| Board | Longest silence | Margin to 750 ms | Margin to 1000 ms |
|---|---|---|---|
| FRONT | 0.641 + 0.06 = 0.70 s | 0.05 s | 0.30 s |
| LEFT / RIGHT | 0.70 + 0.06 + 0.012 = 0.77 s | **none (it trips)** | 0.23 s |

Two logged worst batch gaps in a row (0.36 + 0.36, or 0.41 + 0.33) would pass 0.75 s even on FRONT.

**V during motion can trip a follower.** FRONT answers V by blocking up to 2 × 300 ms in readVerLine and relays nothing meanwhile. A follower with a live joint then sees up to 0.6 s plus the host gap before it: 0.6 + 0.16 = 0.76 s with the keep-alive. So **no V while any joint is live or a calibration runs**. SETUP rule 8 and the SDK's comments say so. The menu refuses V during a run or while a jog key is held; it does not know about live T targets, so after Neutral the rule is the operator's. V does not feed the watchdog, so FRONT with a live joint can trip too if a V is the only line it gets for 750 ms. A follower that answers V at once (the normal case) costs FRONT only milliseconds.

**Stop latency**, from the host's last line to motors off: **about 0.9-1.0 s typical. It is not a bound**: FRONT's loop pass is the unbounded term.
- FRONT: 750 + one loop pass (about 60 ms typical) + a pending partial line's 100 ms Stream timeout = about 0.91 s (1.16 s at 1000 ms).
- Follower: 750 + 12 + 100 = 0.862 s after the last relayed line, plus FRONT's relay pass (about 60 ms) = **about 0.92 s** after the host's (1.17 s at 1000 ms).
- Measured:
  - the three-board sim gives 750 ms at 10 ms loops (`test_follower_watchdog_keepalive_relay_and_trip`);
  - the host's own byte-timed harness with a 60 ms FRONT pass gave at most 0.835 s on FRONT and 0.81 s on LEFT;
  - a host dying mid-T stops all three boards in 0.12 s (the cut-short refusal).

**A hung host.** `KrabbyMCUSDK.start_keepalive()` is gated on the host loop's heartbeat by default (`heartbeat_max_age_s` 0.5 s; `None`, a free-running thread, is the looser opt-out). The GUI and the menu beat it from their loops. The boards stop **about 1.25-1.45 s** after the host loop hangs: 0.5 + 0.1 + 0.75 s, plus loop and relay passes, which is later than ERR STALL's 1.0 s. A free-running keep-alive thread would otherwise keep a held jog alive indefinitely.

**Safety analysis.**
- With the keep-alive, 750 ms leaves 0.5-0.6 s of margin and stops a dead host's motors in about 1 s. That is close to the firmware's own ERR STALL (about 1.0 s) and well inside the PLAN's "if any motor is still running after 2 s, cut main power".
- Without the keep-alive, neither timeout is safe for the laptop's logged T gaps: 750 ms trips a follower, and 1000 ms leaves 0.23 s at a cost of 0.25 s of stop latency.
- Recommendation: 750 ms, with every host running the keep-alive whenever a joint is live.

### D2. Watchdog during calibration (item 2)

| | Value | Select with |
|---|---|---|
| **Default** | **covered** (`cal=on`): a running pass arms the board | `KRABBY_HOST_WATCHDOG_COVERS_CALIBRATION` |
| Alternative | exempt (`cal=exempt`): a pass runs on without a host | `-DKRABBY_HOST_WATCHDOG_COVERS_CALIBRATION=0` |

- **Covered:** a host that dies, or a USB cable pulled during C, stops the run 0.75 s later (`CAL <ROLE> ABORTED W`, leader `CAL ROBOT FAIL <ROLE>: ABORTED W`). Homes are kept, and HOST-1 marks any hip left out past 560. The cost is that every host running C must send `C KA`. Old tools and the stand-net runner do not yet (section 4), and their C runs abort about 0.75 s in.
- **Exempt:** the run continues unattended until its own timeouts. That is up to 120 s per move, and the leader's 135 s follower-silence limit, with the hip possibly at 840 when the host is gone.
- Covered is the safer default.

### D3. Latch until H, and the robot stops as one (item 2; review round 1, F-1)

After a trip, T, nonzero jogs and C runs are refused until an H reaches that board. Each refusal prints a line (at most one per second per kind). `C KA` and `C WDOG` are accepted and print nothing extra. **A latched FRONT refuses only nonzero jogs: `J<joint> 0` and B pairs with 0 pass** (and are forwarded as they are), so a stop always gets through (`test_a_zero_jog_clears_that_joints_target`).

The latch is robot-wide, held on FRONT:
- FRONT's own trip sends both followers an H line.
- A follower's trip (its `ERR WDOG <ROLE> ...` line, relayed through FRONT) makes FRONT stop its own joints, latch, send both followers H and print `ERR WDOG FRONT stopped: follower watchdog, motors off, homes kept; send H to re-arm`.
- A latched FRONT refuses a T, J or B line whole, for every joint in it, and writes a bare `H` to both follower links ahead of the line the frozen sketch forwards. LEFT and RIGHT read that line as the rest of an H line and hold. Without this, a latched FRONT refused its own joints while the sketch's forward drove the other four legs (review F-1, reproduced in the three-board sim).
- The host's H re-arms FRONT, and FRONT forwards it to both followers.

- The H can be the host's H, the leader's forwarded H, the robot run's start H, or a leader's boot H.
- No alternative was implemented (for example, auto re-arm on the next T would be looser).
- The latch keeps a host that lost its link from resuming motion on stale state without a deliberate stop.

### D4. X1, the hip T envelope (HOST-1 / F7 / the 2026-11-30 README §2)

| | Value | Select with |
|---|---|---|
| **Default** | **760 edges** from the hip's curl switch (T fraction > about 0.711): refused with `ERR T refused <names> (hip limit 760)`, that hip's target stopped | `KRABBY_STAND_HIP_T_MAX_EDGES` (`src/actuator/actuator_constants.h`) |
| Alternative | 1059 (hallcal-1125: no envelope; the hip's extend inset) | `-DKRABBY_STAND_HIP_T_MAX_EDGES=1059` |

- 560 was never used as X1, because pose A (hip 591 with knee T live) must pass.
- 760 is the PLAN's absolute envelope cap (row g − 2.0, 755 at pad 0) plus 5 counts.
- Beyond 760, T is never needed for the stand. Only C's own sweep (by count, not by T) goes to 840.
- A static_assert keeps X1 ≥ 755.
- The runner's own envelopes top out at 594, so it never meets X1 unless a bug sends past it.

**HOST-1 interlock** (the fw2 review's critical finding; no compile-time alternative). The trigger:
- a calibration pass fails or is aborted (H, J, B, T, or the watchdog);
- with a hip known to be past 560.

That leg is marked "hip left out" until the hip reads 560 or less again (jogged or T'd home, or homed by a later C). While it is marked:
- T to its knee is refused: `ERR T refused <KNEE> (hip <HIP> left out at <x>: jog it home)`.
- An uncurl jog of the knee is refused: `ERR J refused <KNEE> ...`.
- The knee is stopped either way.

What it does not touch:
- Hip T, hip jogs, knee curl jogs and a jog of 0 are allowed. Hip moves are the recovery.
- A plain H outside calibration marks nothing, so pose A stays drivable after the host's per-step H.
- A C refused by HipOut (nothing moved) marks nothing new, and a run marks only the legs it was selected to run (review F-7).
- C's own HipOut rule (no knee move while its hip is past 560) is unchanged.

Its limits (host review S-11), which the operator rule covers:
- A knee **curl** jog is still accepted, and with the knee curled the tibia meets the body at about hip 941-1003.
- The mark lives in RAM, so a FRONT reset (a port reopen) clears it. T is then refused for lack of a position, but jogs are free.
- **Rule:** after a failed or aborted sweep, bring the hip home first and do not jog that knee at all until it is.

C while standing (host review S-6): HipOut refuses only while a hip is known past 560. At the 11-30 stand pose (hips 434) or at 535, a stray C curls a loaded knee, as on hallcal-1125. **Host rule: never send C unless the robot is on the table**; the stand tool and the GUI should refuse Calibrate while any leg is loaded.

The GUI and the menu add the host-side half: Neutral is refused after a failed or aborted run, or after Hold All, until every hip is home.

### D5. Per-leg knee travel (item 3: 3a / 3b)

| | Quiet band | Select with |
|---|---|---|
| **Default 3a** | each knee's own nominal ± 12: its saved stroke from the last completed SWEEP (if inside 745-825), else its leg's measured travel (FL 777, FR 790, RL 797, ML 792, RR 812, MR 807), else 785 | `KRABBY_KNEE_TRAVEL_PER_LEG 1` |
| Alternative 3b | one wide band, 765-815, for every leg | `-DKRABBY_KNEE_TRAVEL_PER_LEG=0` |

- FL's absolute FAIL limits (745-825) stay in both.
- The KNEE line now ends `(nominal <N>)`, where it used to say `(FL 785)`.
- The 11-30 strokes measured by C put RR (812) and MR (807) in hallcal-1125's WARN band; under 3a they are quiet.
- The nominal follows the last saved stroke, so a knee drifting by 12 or less per SWEEP is only caught at the absolute 745-825 (review F-8). Pinning the nominal to the per-leg table instead is a stricter compile-time option to consider once the six strokes are settled.

**Safety.**
- 3a catches a knee whose travel changed by more than 12 from its own history. That is an obstacle, a bind or a slipped home.
- 3b passes any knee within 765-815, so a 25-count change on RR (812 → 787) would go unnoticed.
- 3a is the safer default.
- A real change of more than 12 (MR went 834 → 807 on 11-28) fails every SWEEP until the nominal changes. Nothing is saved on a FAIL, so the nominal stays the old stroke. The recovery must be decided beforehand: wipe the EEPROM record (the nominal falls back to the per-leg table), or keep a WARN-only hex at hand. C SEEK is not affected (host review S-10).

**Park window (BRIEF §1.3, host review A3).**
- The geometry review cleared the knee's park for the hip sweep at **224-304 edges out of its home** (home frame).
- The park is aimed from the knee's own switch: it stops 8 short of 521 and settles at about 513-521, so its home-frame park is about S − 521 .. S − 513:

| Travel S | Home-frame park (513-521 in) | In 224-304? |
|---|---|---|
| 765 (3a's FL low, 3b's low) | 244-252 | yes |
| 785 | 264-272 | yes |
| 812 (RR's nominal) | 291-299 | yes |
| 815 (3b's top) | 294-302 | yes |
| 824 (3a's top for RR) | 303-311 before this round | **no** |
| 825 (FL's absolute top) | 304-312 before this round | **no** |

- **Done this round:** a knee of travel S parks at max(521, S − 304 + 8) from its switch (`CAL_KNEE_PARK_HOME_FRAME_MAX_EDGES` = 304, `legCalibrationParkFromSwitchFor`). Its stop is at least S − 304 in and its home-frame park at most 304 out, for any S up to 825, still inside the 505-541 band. Knees up to 817 are unchanged (521).
- **The lower end:** with the F2 FAIL default only S inside its quiet band (nominal ± 12) parks. With the per-leg table's nominals that is ≥ 765 (≥ 244 out), but under 3a the nominal is the saved stroke, which may be as low as 745, so a knee saved at 745-757 can park S − 521 .. S − 513 = about 224-244 out, at the window's bottom edge (round-2 review F11). The WARN-only alternative lets any S down to 745 park, with the same 224 floor. Nothing in the firmware caps the lower end; it is inside the cleared window down to S = 745.

### D6. Travel outside the quiet band (F2)

| | Behaviour | Select with |
|---|---|---|
| **Default** | **FAIL at the knee's uncurl switch**, before its park and before the hip sweep: `CAL <ROLE> FAIL <j> travel <S> edges, outside <lo>-<hi>: stopped before the park, inspect` (hip at its curl switch, knee at its uncurl switch, nothing saved) | `KRABBY_KNEE_TRAVEL_WARN_FAILS 1` |
| Alternative | hallcal-1125's WARN, then the park and the sweep about 4 s later | `-DKRABBY_KNEE_TRAVEL_WARN_FAILS=0` |

The WARN left the operator a 4-4.7 s race to press Hold All, and SETUP and the DONE caveat disagreed about it. The FAIL removes the race.

### D7. FL's final knee curl tolerance (item 6)

The data (final knee curl ends, SWEEP, edges short of home, by=stop):

| Leg | Runs | Short of home |
|---|---|---|
| FL | 10 | 11-30, plus one 50 (11-25 session 2: the stale kept home that FAILed run 3) |
| RR | 5 | 0-21 |
| FR, RL, ML | 15+ | FR up to 6, ML up to 7, RL up to 3 |
| MR | | up to 18 on the loose-pivot run, otherwise 0-3 |

(Ranges as the host parsed the committed 11-25, 11-28 and 11-30 logs; the first DECISIONS draft gave FL 13-30, RR 2-21 and "others 0-4" from the 11-25 sessions only.)

The limit is `CAL_HALL_CURL_END_TOLERANCE_EDGES` = **40**, not 30 as the brief assumed.

| | Value | Select with |
|---|---|---|
| **Default** | **40** (unchanged): FL's worst valid end (30) has 10 of margin, RR's (21) has 19, MR's loose-pivot 18 has 22 | `KRABBY_KNEE_FINAL_CURL_TOLERANCE_EDGES` |
| Alternative A | 50: would have passed the 11-25 stale-home run, which was a real fault | `-DKRABBY_KNEE_FINAL_CURL_TOLERANCE_EDGES=50` |
| Alternative B | change the Stop end rule for knee curls | rejected: it turns the knees' clean by=stop ends into Stuck |

- Keep 40. A loosened limit would hide exactly the fault it caught.
- FL's 11-30 pattern (higher at PWM 128) points to a mechanical drag near FL's curl end since its mount change. That is for inspection, not firmware.

### D8. T ramp law and ERR STALL timing (item 8)

| | Law | Select with |
|---|---|---|
| **Default** | ramp paced by time: 5 PWM per 10 ms (0 → 150 in 0.3 s) at any loop rate. One pass catches up at most 6 steps (`ACTUATOR_RAMP_MAX_CATCHUP_STEPS`). A new target after idle restarts its ramp clock. The stall guard's clock runs only while PWM ≥ the drive floor (20), so a stuck joint trips ERR STALL **1.00-1.05 s after T at any loop rate** (1.03 / 1.05 / 1.00 s at 10 / 30 / 50 ms loops; the host measured 1.00-1.06 s) | constants in `actuator_constants.h` |
| Alternative | hallcal-1125's per-pass ramp (+5 per loop pass when ≥ 10 ms elapsed) | the base header (no flag) |

Before and after on the same plant (`firmware/fixround-outputs/hallcal-1130/tlaw_results.txt`):

| Case | hallcal-1125 | fw3 |
|---|---|---|
| Stuck joint, PWM at 0.1 / 0.3 / 0.6 / 1.0 s, 10 ms loop | 50 / 150 / 150 / 150 | 50 / 150 / 150 / 150 |
| Stuck joint, PWM at 0.1 / 0.3 / 0.6 / 1.0 s, 50 ms loop (FRONT loaded) | 10 / 30 / 60 / 100 | 50 / 150 / 150 / (tripped) |
| Stuck joint, ERR STALL trip time, 10 / 30 / 50 ms loop | 1.03 / 1.11 / 1.15 s | 1.03 / 1.05 / 1.00 s |
| Loaded joint needing PWM 110 (lead 150), 50 ms loop | PWM 110 at 1.10 s, moves | PWM 110 at 0.25 s, moves |
| Loaded joint needing PWM 130, 50 ms loop | **never reaches 130: false ERR STALL, home cleared** | PWM 130 at 0.30 s, moves |

**Safety.**
- A reversal into a small correction goes through a stop: the pass that sees the error change side cuts the drive and the next starts the other way at PWM 30 (review F-8; it used to jump from +150 to -30 in one pass after a long loop).
- At FRONT's loaded loop rate the old ramp reached full PWM only after the guard had already decided. Run 7's three trips were the host's 0.5 s check firing on joints still ramping.
- The new ramp gives a stuck joint full PWM for at most about 0.7 s before ERR STALL, the same as the 10 ms followers always had.
- The catch-up cap stops a pass after a long block (a 0.5 s V, an I2C recovery) from jumping more than 30 PWM.

### D9. Small-move retune (item 9)

| Constant | Default | Meaning |
|---|---|---|
| `ACTUATOR_ENC_KP` | 1.0 | unchanged: PWM = error for errors ≥ 60 (the hosts' leads 70-130 still drive at PWM L) |
| `ACTUATOR_ENC_SMALL_ERROR_EDGES` | 60 | errors below this get the bounded correction |
| `ACTUATOR_ENC_SMALL_START_PWM` / `_MAX_PWM` | 30 / 59 | a correction starts at 30 and ramps (time-paced) to at most 59, under the 60 ERR STALL band |
| `ACTUATOR_ENC_ERR_DEADBAND_EDGES` | 8 (was 12) | the hold band: a settled joint corrects again only at 8 or more |
| `ACTUATOR_ENC_STOP_EDGES` | 4 | the drive is cut at once (no ramp down) under 4 |
| `ACTUATOR_ENC_MAX_REVERSALS` | 1 | after one reversal for the same target it holds instead of chasing a coast |
| `ACTUATOR_ENC_REST_MS` | 500 | once settled and still this long, a push of 4 or more off its rest position (a sag, a bump; never its own coast, which comes while it moves) gives the reversal budget back, so there is no one-sided dead zone under load (review F-4) |
| `ACTUATOR_ENC_MAX_REST_RESTORES` | 3 | at most this many such restores per target, so a plant that springs back after every stop cannot hunt (review N-3: 33 starts in 40 s uncapped, at most 8 now) |
| `ACTUATOR_ENC_MAX_CORRECTIONS` | 3 | at most this many small-correction starts per target (a rest restore gives them back), then the joint holds, drive off and target kept, until the target moves by 8 or more. A joint that relaxes 5-8 edges back toward its load after each stop no longer buzzes at about 2.4 Hz (host review round 2, A2: 48 starts in 20 s uncapped; `test_a_relaxing_joint_stops_restarting`) |
| `ACTUATOR_ENC_CORRECTION_REFILL_MS` | 2000 | once those starts are spent, one more is allowed 2 s after the last. A long hold under occasional sag is corrected after every sag (round-2 review F2: before the refill, sags 6-10 of a held target were left at 11-51 edges; `test_a_long_hold_is_corrected_after_every_sag`). **A joint that springs back after each stop keeps a permanent 0.5 Hz tick: 12 starts in 20 s (3, then one per 2 s), PWM 59 or less, energised about 11-20 % of the time, no line. That tick is expected.** After the budget is spent, a held target with an error of 8-59 sits at PWM 0 for up to 2 s; a target move of 8 or more re-arms the full budget at once (`test_a_target_move_resets_the_correction_budget`). A creep of 20 edges/s under partial load leaves up to about 30 edges between refills: **owner decision before partial-load holds** (§5) |
| `ACTUATOR_ENC_DRIVE_FLOOR_PWM` | 20 | unchanged |

The alternative is hallcal-1125's law (PWM = error, deadband 12, floor 20). Its dead zone was the joint's own breakaway, not a fixed 20: PWM = error is below the breakaway PWM for any error under it, so in the harness errors up to 39, 49 and 58 stayed uncorrected at breakaways of 40, 50 and 59.

Before and after (plant: breakaway 40-59, coast min(17, 0.155·v) as measured, or a fixed 9 or 17):

| Case | hallcal-1125 | fw3 |
|---|---|---|
| Errors 8-59 in the air, final \|error\| (worst of 104 per breakaway) | 39 / 49 / 58 (none corrected) | 3.8 / 2.1 / 0.6, all within the hold band |
| No limit cycle, errors 8-300, 10 s, coast as measured | final error up to 30 | final error ≤ 2.9, 1 start, no reversal, quiet after 5 s |
| Same, fixed 17 coast (the runs' worst) | up to 30 | final error up to **13.9** (it holds rather than chase its own coast), ≤ 2 starts, ≤ 1 reversal, quiet |
| C6 sag 9 / 12 / 20 / 33 on a loaded held joint (needs PWM 100) | 9 and 12: target live, drive under the floor forever; 20 and 33: quiet stop | all: correction ≤ PWM 59, then the **quiet stop at 3.0 s**, home kept, no ERR STALL (since round 3, one `WARN T quiet stop` line) |

**Item 9 is done in the air only** (host review A1). Under load, an error under 60 on a joint that needs PWM 60 or more to break away (run 7: 60-100) is still not corrected. It is driven at PWM 59 for 3 s, then the quiet stop clears its target with no ERR line (since round 3 it prints one `WARN T quiet stop <JOINT> err <n> tgt <t>` line), as run 8's 7-12-count stand-zero offsets show. For step 3, either the host keeps a lead of 60 or more on loaded joints, or the owner decides on a loaded-correction law above PWM 60. That law would need its own longer, home-keeping stall window, which changes the ERR STALL contract.

**Safety.**
- A correction can never enter the ERR STALL band, so it never clears a home.
- A loaded joint that will not move at 59 ends in the quiet stop (no ERR line, target cleared, home kept; since round 3 one `WARN T quiet stop` line names the joint, the error left and the target). A host that holds a pose should watch for that line and for telemetry PWM and position, not assume a live target.
- A T at the current position now stops a joint at once. Hosts should re-measure coast estimates (smaller now), and loaded lowering moves especially: the last 60 edges run at a flat PWM 59 to within 4.

### D10. Relay overflow during C (item 10)

The mechanism is confirmed from the traces:
- A follower's END + MOVE + telemetry burst (about 280-350 B) exceeds FRONT's 256-B receive ring while FRONT's loop is slow. INA228/IMU I2C recovery on a failing bus inflates it.
- The ring drops the tail, including its `\n`.
- The next telemetry line fuses onto it, goes past 337 B, and FRONT discards it with `ERR FWD <ROLE>: line overflow (>337 B), discarded`.
- The CAL lines themselves survive.

src changes (line formats unchanged):
- A follower prints CAL and SENS lines only 15-35 ms after its own telemetry line, or once its telemetry has been quiet for more than 120 ms. They never share a burst with it.
- A settle completion waits for that window.
- A follower repeats its pass result line once about 1 s later (enabled for LEFT and RIGHT in `ActuatorManager`; review F-2 found it switched off on the robot in round 1). The leader ignores the repeat. Any H reaching the follower drops a pending repeat; the leader sends H at every run's start, so a stale result cannot pass for a new run's (review N-2).
- `ERR FWD ... overflow` during C is documented as a relay loss. Host policy: log it and carry on. The leader's 135 s silence limit still fails a lost run.

**Lines that can still be lost** (both copies, or the only one):
- A follower's result line, when both its first copy and its repeat 1 s later overflow FRONT's ring (FRONT blocked for more than about 40 ms at both moments), or when an H reaches the follower within that second (the repeat is dropped on purpose; review N-2). The run then fails on the leader's 135 s follower-silence limit.
- A follower's progress lines (`PASS`, `MOVE`, `END`, `KNEE`, `PARK`, `JOINT`, `SENS`), which are never repeated. The run is unaffected (the leader advances on result lines only), but the host's log has gaps.
- The leader's own lines are never relayed, so never lost this way.
- Any follower line while FRONT resets.

**Lines that can still be lost: the round 6 list (HOST_REVIEW_5.md item 14; the laptop's LL-5 and the host cross-check's F1, N-2, N-3).**
- **Single-shot follower lines.** `HOME`, both `WARN` home-moved lines, `WARN <j> stroke`, `nudged out`, `left out`, the `KNEE` travel line and `JOINT` are printed once and never repeated (`HOME` at `leg_calibration.h:2239`); only `PASS_DONE`, `FAIL` and `ABORTED` repeat, once, at least `CAL_RESULT_REPEAT_MS` (1000 ms) later. Also lost for good when their one copy is lost: `SENSOR`, `END`, `MOVE`, the `PASS` start line, `CAL <ROLE> BUSY|ERROR`, the `C WDOG` reply, the `ERR WDOG` trip line, `ERR STALL` / `ERR HOME` and `WARN T quiet stop`. A host must not treat any of them as its only evidence: a lost home is derived from telemetry (SETUP.md, "Which follower lines are single-shot"), and a `HOME` line can legitimately be absent.
- **Printed at once, outside the status window (LL-5).** The `C WDOG` reply, the follower trip line, `SENSOR`, `PASS` with its first `MOVE`, and the abort lines. The window is what keeps a follower's CAL line off its telemetry burst, so these stay exposed to the relay overflow above. The host cross-check could not check this claim (F3: uncheckable).
- **The laptop's model rates, quoted as its own and not re-fitted on the host:** `HOME` lost about 0.22 per full `C`; the `WDOG` reply 3 % (74 B) to 5 % (90 B) with the IMU; the quiet-stop line about 6 % with the IMU.
- **Open decisions.** LL-1 (the follower window start, 15 to 25 ms) and the 512-B ring stay open (§5). N-2's caveat for the ring (the cross-check's finding, not re-checked here): a 512-B ring makes the AVR core's receive indices 16-bit, and the core reads them without disabling interrupts, so the ring could add rare garbled relay lines, the symptom it is meant to remove. If a larger ring is chosen, patch the core too (an `ATOMIC_BLOCK` around the head reads); the one-constant window change avoids the question.

**Root fix (not possible in src):** drain the follower links during FRONT's blocking writes, or raise `SERIAL_RX_BUFFER_SIZE`. That needs an `arduino.ino` change or a Makefile (`-DSERIAL_RX_BUFFER_SIZE=512`) change; both are open (section 5).

### D11. LSM6DS3 support and the boot I2C scan (items 11, 12)

The IMU adapter now checks WHO_AM_I itself (the library's check has an `&&` bug):
- accepted chips: 0x6C LSM6DSO, 0x69 LSM6DS3, 0x6A LSM6DS3TR-C;
- temperature scale per chip: 256 LSB/°C for 0x6C and 0x6A, 16 for 0x69;
- an unknown chip prints `IMU: unknown id 0xNN at 0xNN, not used` and is not used.

Boot lines on FRONT (not ERR):
- `IMU: <chip> id 0x<id> at 0x<addr>`;
- `I2C scan: 0x6A <ok|-|timeout|skipped> 0x6B ... 0x3D ... 0x40 ... 0x41 ...`.

Every accepted chip except the LSM6DSO (0x6C), so both the LSM6DS3 (0x69) and the LSM6DS3TR-C (0x6A), gets a 100 ms turn-on delay before configuration, on the boot path only; the LSM6DSO keeps its 5 ms. **The 100 ms is an estimate**, not a datasheet figure (`imu_constants.h` says the datasheet figure was not checked offline), and it is not verified on hardware (open, section 5).

`test_lsm6dso_adapter` has 34 tests. About 8 are LSM6DS3-specific; the rest are the boot scan (7), the LSM6DSO regressions, recovery and calibration.

### D12. A line cut short (item 2, found by the sketch harness; B, J and C in host review round 2, A1)

- The command ports' Stream timeout is now 100 ms (was 1000). A line whose read took the whole timeout may be cut short ("0.48" read as "0.4", "B FLHL 0 FLKL 0" as "B FLHL 0 FLK", a typed "C WDOG" as "C").
- **T, B and J** stamp their line's start in the hook the sketch calls before reading the rest of the line. A line whose read took the timeout is refused whole: `ERR T|B|J refused (line cut short): send each line in one write`, every joint of the board stopped, and FRONT holds the followers. A T cut before its first whole pair is refused too. A B cut before its first pair (a stop `B FLKL` + a late ` 0`) reaches no handleJog; it is judged at the end of its loop pass (`finishJogLine` in updateAll): every joint stopped, the followers sent an H line, the same ERR (round-2 review F4).
- **C** has no hook before its read. The board stamps the end of its src work in each loop pass: the manager's updateAll, printTelemetry, applyCommands, handleJog, holdAll and line hooks, the robot calibration's update and follower lines, and the leader's IMU and power-monitor reads, whose I2C recovery can block (`src/actuator/loop_activity.h`).
  - A C dispatched 100 ms or more after the last stamp waited out the timeout. It is refused whole: `ERR C refused (line cut short): send each line in one write`. Nothing starts, nothing stops, and a running calibration goes on.
  - The line is ERR, not a `CAL ROBOT` line, so a host's calibration wait does not take it for the run's end.
  - The sketch-only work between a stamp and the next C read stays well under 100 ms: a blocking telemetry or forwarded-line print of about 10-15 ms, and the 29 ms OLED write.
  - A C read before the board's first loop pass finished (no stamp yet) is judged cut (round-2 review F5): wait for the boot lines. The OLED frame and panel reset stamp too (F6).
  - **A C KA or C WDOG parsed whole is never judged cut** (host review round 3, A2): one that is only late (a V or a cut line ahead of it in the batch) is accepted and relayed, so it still feeds the followers. Run and malformed C lines are judged. The refusal line prints at most once a second (`test_a_late_keepalive_is_relayed_and_a_cut_c_line_is_rate_limited`). The boundary is exactly 100 ms: refused at 100, accepted at 99 (`test_the_c_cut_short_boundary_is_one_hundred_ms`).
  - A pairless cut B line is also judged when the next command line's hook runs in the same pass (host review round 3, B1).
  - **Caveats:**
    - a V answered just before a Run C in the same batch makes the C look cut: send V alone (the SDK pauses its keep-alive around V);
    - a C whose bytes have a gap of more than about 100 ms minus the loop's tail is refused, a little stricter than T's rule;
    - **`C PWR_SENSE ...` is not judged**: it goes to the frozen sketch's power-calibration tail, so a cut one is applied truncated (round-2 review F8). It is bench-only: send it whole.
- **Typed lines.** A terminal that sends each keystroke (a byte every 150 ms) can no longer move anything (`test_typed_lines_never_move_anything`: C WDOG, C KA, C FL SEEK 150, C, T, J, B). Before, a typed `C WDOG` dispatched a bare C and ran the whole robot until the watchdog stopped it. Split lines are refused whole, and lines in time are applied (`test_split_lines_are_refused_whole`).
- FRONT refuses it whole: `ERR T refused (line cut short): send each line in one write`, and its six joints stop.
- The frozen sketch then forwards the cut payload to LEFT and RIGHT as a complete line, where it would apply as a different target. FRONT now writes a bare `H` to each follower link first, so each follower reads `HT  <payload>` as an H line and holds.
- No board applies a cut-short T. The late rest of the line is dropped as an unknown line.
- This works with any follower firmware. Shown end to end through the sketch's own code by `test_cut_short_t_is_never_applied_on_any_board`.

## 2. HOST-1 / X1 stage table (PLAN.md stages, default build)

Hip and knee counts are from each joint's curl switch. Knee T = 1 − k/S.

| Stage | What is commanded | Firmware answer |
|---|---|---|
| Stage −1 (a) | FLHL/FLKL single-joint leashed moves of 30-150 counts, hip ≤ 400, knee 25-160 | **accept** |
| Stage −1 (b) | a step against nothing on FLHL (leash pre-empt) | **accept**; the host's 0.4 s pre-empt comes before ERR STALL (1.0 s) |
| Stage −1 (c) | H from a moving FLKL | **accept**; motors off at once on all three boards (H is forwarded). A PWM-0 frame within the PLAN's 0.7 s |
| Hip "home" | T 0 | **clamp**: the target goes to 8 (the switch inset), with `WARN T clamped FLHL (to its limits)` (a report, not ERR) |
| S0.1 | knee 25 → 160, hip at home | **accept** (knee 25 is exactly the stop inset: no clamp line) |
| S0.2 | hip → pre-hover 539-620, knee 160 | **accept** (≤ 760; HOST-1 is not involved without a failed C) |
| S0.3 | knee 160 → 338-385, hip 539-620 | **accept**: a knee with its hip past 560 is refused only after a failed or aborted C. ("Every hip ≤ 535 before a C" is the laptop's own rule; the firmware's HipOut refuses only past 560) |
| S0.5 | coordinated descent to hover, hips up to 668 (pad 0) | **accept** |
| Stage 1 touch | hips 691-713, window to 734 (pad 0) | **accept** |
| Stage 2a | FL from touch, press ≤ 1.5 in (+33 hip), cap 755 | **accept** |
| Stages 2-4 | six legs, every hip ≤ the 755 cap | **accept** |
| beyond the cap | any hip T past 760 | **refuse** with `ERR T refused <hip> (hip limit 760)`; that hip stops |
| 2.8 unload / return | the reverse moves, J or T, down to hip home and knee 25 | **accept** |
| 2.9 HOLD ALL | `\nH\n` × 3 | **accept**: all motors off, targets cleared, homes kept; the empty lines are ignored |
| 2.9 hip home lost | J pulses hip curl ≤ PWM 80, ≤ 0.3 s | **accept** (a hip jog is never HOST-1-refused). If the watchdog tripped first, the HOLD's H re-armed it |
| 2.9 knee home lost | hip retract by T or J; the knee never jogged | **accept** |
| 2.9 host crash / USB pulled | — | **watchdog**: motors off about 0.9-1.0 s after the host's last line (typical; FRONT's loop pass is unbounded), or 0.12 s if it dies mid-T (cut-short). A hung host on the SDK's gated keep-alive: about 1.25-1.45 s. Better than the PLAN's 1-4 s leash. Recover as for a power loss (H, then T) |
| 2.9 power loss / restore | — | unchanged; a reset board's joints read home-lost (T refused `no position`) |
| Step 2 pose A | hip 591, knee 451 from the switch, knee T live | **accept** (`test_x1_hip_limit_refuses_past_760_and_passes_pose_a_and_the_plan`, `test_host1_aborted_sweep_locks_the_knee_until_its_hip_is_home`) |
| after a failed or aborted C with a hip past 560 | knee T or knee uncurl jog on that leg | **refuse** with the HOST-1 line, until the hip reads ≤ 560; hip T and hip jogs are accepted. Only legs the run was selected to run are marked |
| a `C` sent while standing at pose A (hips past 560) | — | **refuse** with C's HipOut line; nothing moves and **nothing is marked** (the host put the hip there), so the stand stays drivable (review F-7) |
| a `C` sent while standing at the 11-30 pose (hips 434) or 535 | — | **not refused**: HipOut needs a hip past 560, so the first knee curls under load, as on hallcal-1125. **Host rule: never send C unless the robot is on the table** (host review S-6) |
| a typed or cut `C`, `T`, `B` or `J` line | — | **refuse** (D12); nothing moves |

## 3. Wire changes (summary; details in SETUP.md Feature 1 and krabby_mcu.py)

New lines and commands:
- `C KA` (keep-alive) and `C WDOG` (status).
- The `WDOG <ROLE> ...` line, at boot and on `C WDOG`.
- `ERR WDOG <ROLE> no host command for <ms> ms: motors off, homes kept; send H to re-arm`, `ERR WDOG <ROLE> stopped: T|jog refused, send H` and `ERR WDOG FRONT stopped: follower watchdog, motors off, homes kept; send H to re-arm`.
- `CAL ROBOT|<ROLE> ERROR watchdog stopped: send H first`.
- `ERR T|B|J|C refused (line cut short): send each line in one write` (T in round 1; B, J and C in round 2).
- `ERR T refused <names> (hip limit 760)`, and `ERR T|J refused <KNEE> (hip <HIP> left out at <x>: jog it home)`.
- `WARN T clamped <names> (to its limits)`.
- `WARN T quiet stop <JOINT> err <n> tgt <t>` (round 3, the laptop's request): one line per quiet stop (the T stall guard's slow window: PWM above the drive floor but under 60, under 3 edges in 3 s), from the board that stopped it. `<n>` is the signed error left (target − position) and `<t>` the target, both in the joint's raw T units: edges from home on the Hall hip and knee joints, raw pot ADC counts on a pot joint (the yaws). The line is advisory (a follower's line can be lost or spliced in FRONT's ring during a T hold): hosts parse it as SETUP's stand-tool checklist item 10 says (`krabby_mcu.parse_quiet_stop_line`, anchored at both ends). Nothing for a re-sent identical T held by the latch; a different target that re-arms and quiet-stops again prints another. A follower's line waits for its status-line window (D10), and a board prints at most one per loop pass (six at once, about 260 B, would overflow FRONT's 256-B ring). Motion is unchanged: before this the same stop happened with no line.
- The FRONT boot lines `I2C scan: ...` and `IMU: ...`.

Changed lines:
- `CAL ROBOT START ... legs=<...>` and `CAL ROBOT DONE passes=<...> legs=<...>`.
- `C [LEGS] [SEEK|SWEEP] [pwm]` and its usage text.
- `CAL <ROLE> PASS ... legs=XX` when a board runs one of its legs.
- The KNEE line's `(nominal N)`.
- The F2 FAIL line.
- PARK about 513 from the switch.
- Follower result lines repeated once.
- VER's commit token `<sha>-REV3` (match by prefix).

T, B, J, H, C and V formats are unchanged.

**EEPROM:** same v2 record (30 B, magic 0xCA2B). A hallcal-1125 record loads unchanged, and a fw3 save of the same limits writes the same bytes (`test_hallcal_1125_record_bytes_load_and_save_unchanged`). A leg-selected SWEEP rewrites only its legs' bytes.

**The laptop stand driver's three items:**
1. **Keep-alive format and period:** exactly `C KA\n` in one write, every 100 ms from its own thread, never more than 250 ms between lines while a joint is live or C runs. Only after a WDOG line from every board, since hallcal-1125 answers it with a calibration end line. `KrabbyMCUSDK.start_keepalive()`, gated by default on the driver loop calling `keepalive_heartbeat()` at least every 0.5 s. Tests: `test_fw3_host_sdk.py`, `test_sketch_dispatch` (the keep-alive through the sketch's own code).
2. **Watchdog detection:** `C WDOG` → three lines `WDOG FRONT|LEFT|RIGHT on timeout_ms=750 state=... cal=on fw=... pins=REV3`, with no WDOG line within about 1 s meaning old firmware. SDK `query_watchdog()`, `parse_wdog_line()`, `watchdog_ready()`. Tests: `test_watchdog_status_query_answers_for_three_boards`, `test_fw3_host_sdk.py`.
3. **Stop behaviour and latency per board:** about 0.9-1.0 s typical after the host's last line (FRONT about 0.91 s, LEFT/RIGHT about 0.92 s; not a bound, since FRONT's loop pass is unbounded), and about 1.25-1.45 s after a host hangs on the SDK's gated keep-alive. **Dead-host bound** (round 4): from a host's death to motors off is 0.75 s + the 0.1 s read timeout (+ one loop pass), plus up to 0.6 s on all three boards when its last write was a C KA queued behind a V (FRONT dispatches it, feeding itself and relaying it, only after its V wait). Motors off, targets cleared, homes kept, latched until H; any board's trip stops all three, and the latch is held on FRONT. Tests: `test_follower_watchdog_keepalive_relay_and_trip` (750 ms in the sim), `test_watchdog_trips_latches_and_rearms_on_h`.

**Stand-tool checklist:** the canonical list is SETUP.md's watchdog section (13 items: round 4 made it the only one, host review 3 R3-V2, and round 6 added item 13, F10). It covers the C WDOG handshake after the first telemetry frame, one WDOG line per role with up to 3 tries, C KA for the whole session with `keepalive_heartbeat()` beaten at least every 0.5 s and around blocking waits (round 5: without it the gated thread sends no C KA), one write lock and one write per line, no V while a joint is live, `J<joint> 0`, the 0.5 Hz tick and the spent budget, a C that does not start (no `CAL ROBOT START` within about 2 s means not started), the WARN lines (reports; the quiet-stop line is advisory, parsed anchored, its `tgt` checked within 1 against `expected_quiet_stop_tgt`), the VER commit against MANIFEST.md, the dead-host bound, and a reset FRONT's bootloader (write nothing automatic while FRONT is silent; F10). The SDK comment in `krabby_mcu.py` summarises it and points there.

## 4. The stand-net runner with this firmware (read only, branch `stand-net-robot-runner`, not edited)

Line numbers are at the runner's commit `a359e70d` (files under `.../2026-11-26_stand_net_robot_test/runner/`).

The runner sends no keep-alive yet. Its HoldTicker and NetTicker re-send every T at `1/net_hz` = 0.1 s (worst gap about 0.2-0.3 s), and those phases are safe. Phases that trip the 750 ms watchdog:

| Phase | Why it trips |
|---|---|
| `seek` / C SEEK (`snr/runner.py:747-800`, `send_seek` at :755, 900 s timeout) | one C line, then silence while the run is live (D2 covers calibration). The monitor is disarmed, so the failure shows as `CAL ROBOT FAIL FRONT: ABORTED W` rather than an ERR abort |
| the menu idle after Neutral or any armed step (`snr/steps.py:41`; `neutral()` at `snr/runner.py:801-830` drops its ticker at :824 and leaves 12 targets live) | the targets stay live and nothing refreshes them |
| B2 (`snr/steps.py:225-280`: `ticker=None` at :256, `r.confirm` at :274) | an operator `confirm` with no H |
| C1 loaded step (`snr/steps.py:696-735`: one single-joint T at :716, `wait(3.0)` at :725, `settle(2.0)` at :726) | the T is never refreshed |
| D1 (`snr/steps.py:743-784`: `ticker=None` at :772, flex `confirm` at :773) | 12 live targets (and D1 → D2 → D3 then cannot complete, since each trip clears `proc_pass`) |
| `jog_back` (`snr/runner.py:923-950`: one J at :932, loop `while ... < max_s` at :935) | any jog_back longer than 0.75 s trips: `max_s` is 6 s normally and 1 s when the homes are stale |
| B4 and the D2 shadow (`shadow_gate`, `snr/steps.py:402-432`, `:811`; 300 s of no sends) | trip only if targets are live at entry; depends |

Safe or marginal phases:
- connect/version (V is sent only before any T);
- Neutral during its settle;
- fixed/run, B3, B5 (it sends H before the inclinometer prompts, :536);
- C1 pose (H at :574);
- **C1 push (`snr/steps.py:601-625`): marginal.** One J line (:612), then a wait until the push ends, normally about 0.5 s (`c1_push_s`), before its H. That is about 0.5 s against 0.75 s, a 0.25 s margin; the `+ 0.2` in `wait(c1_push_s + 0.2)` (:619) is only that wait's timeout cap (0.7 s, a 0.05 s margin if the push never ends early). **That margin holds only at the default `c1_push_s` = 0.5 s** (host review 3, R3-V4): a setting of 0.75 s or more trips the watchdog, since the runner sends no keep-alive;
- shutdown.

**Stop latency for the runner** is the same as any host: about 0.9-1.0 s typical after its last line.

**Where the runner's keep-alive should go** (its own note, read only):
- a third write helper in `link.py`, beside `_write_stop` and `_send_motion`, gated on `armed or cal_running` (C SEEK runs disarmed);
- fed only while the runner's main loop is alive (a heartbeat on `last_service_t`);
- started after `arm()`'s post-H watch, stopped on H, `emergency_h`, `close()` and the first `ERR WDOG`.
- Its `config.py:32-33` pins `hallcal-1125` / `6cb51640` and needs the new version and the commit prefix.

## 5. Open decisions (owner / follow-up)

1. **D1-D9 defaults** above. Each has a compile-time alternative; nothing needs a decision before flashing unless the owner prefers an alternative.
2. **Runner keep-alive** (section 4): the stand-net runner needs a `C KA` sender running from before its first live-target phase and through C SEEK (D1: a T stream alone is not a safe feed) before it can run on fw3. A `cal=exempt` build covers only C SEEK, not its idle targets. The runner is another job's code and was not edited.
3. **Relay overflow root fix (item 10):** draining the follower links during FRONT's blocking writes, or a 512-B receive ring (`-DSERIAL_RX_BUFFER_SIZE=512` in the Makefile's build flags), needs an `arduino.ino` or Makefile change. Not done (the sketch is frozen for this job).
4. **The sketch harness stubs the `C PWR_SENSE` tail** of `handleCalibrationCommand`. That bench-only power calibration was untouched by fw3, and its final `if` has a false branch no parsed command can take, so it cannot be held at the sketch gate's 100 %. Everything before it, and the whole dispatch block, is exercised natively.
5. **LSM6DS3 turn-on delay** (100 ms, an estimate) and the chip's register map: verified only against the fakes, not on hardware.
6. **FL's final-curl drag** (D7): 11-30 short, against RR 0-21, MR up to 18 on a loose-pivot run and the others up to 7. This is a mechanical inspection item.
7. **V while live**: the firmware cannot stop FRONT's 0.6 s V wait (it is in the frozen sketch). The rule lives in the hosts: send V alone, never with a joint live and never batched with a C.
8. **Loaded small corrections (item 9 under load)**: owner choice between a host lead of 60 or more on loaded joints and a loaded-correction law above PWM 60 with its own home-keeping stall window (D9).
9. **The fw2 F1 hot-crawl term: partly done.** The crawl rule ends crawls of 5 edges/s or less (3 s). A term for hot crawls (≤ 15 edges/s at ≥ 125 % of iRef for 1.5 s) was built and reverted. It ended two recorded drives early that crawled hot for 1.5 s and then ran on 660+ edges: FLKL quicktest-164238#12 at PWM 80, and MLKL gui-1125-s3#21708 at PWM 128. The review's ≤ 25 % of vRef form would also end FLHL's hard-spot return, which runs 20-25 edges/s at 150-190 % for over 3 s and then reaches its switch. **A hot crawl at 6-20 edges/s** still runs to its switch or the 120 s move timeout (the open range). A discriminating rule needs more traces (for example, require a fall from normal speed before the crawl).
10. **A travel change over 12 on a knee** (D5) fails every SWEEP until the EEPROM record is wiped or a WARN-only hex is used: decide the recovery beforehand.
11. **The tk GUI tests**, including the Neutral refusal (mutant U03) and a Tk event-loop stall during C (host DP-3: measure it on the laptop by dragging and resizing the window), must run on the laptop.
12. **The laptop stand tool** needs C WDOG detection, a heartbeat-gated C KA sender running from before C SEEK and through every hold, H after any ERR WDOG, DONE matched by prefix, and coast re-measured (host S-1, DP-1, DP-7). It is not in this repo.
13. **The 2 s correction refill against creep under partial load** (D9): a joint creeping 20 edges/s under a partial load can drift about 30 edges between refills, and a shorter refill brings back more of the spring-back tick. Decide before partial-load holds.

## 6. Independent review (Fable, high effort)

**Round 1** (on `ddd968f3`): READY-WITH-CAVEATS. No critical finding. The findings and what was done:

| Id | Severity | Finding | Done |
|---|---|---|---|
| F-1 | major | A latched FRONT refused T but the frozen sketch still forwarded it, so LEFT and RIGHT moved | Fixed: a latched FRONT holds the followers on every refused T/J/B line; any board's trip stops all three, latched on FRONT (D3). Tests: `test_a_latched_leader_holds_its_followers`, `test_a_follower_trip_stops_the_leader`, `test_a_latched_leader_keeps_the_followers_still` (three-board sim), `test_a_follower_watchdog_line_stops_the_robot`, the sketch harness |
| F-2 | major | The follower result-line repeat was off on the robot (the plant never enabled it) | Fixed: on for LEFT and RIGHT; the three-board sim shows the repeat once and the leader ignoring it |
| F-3 | medium | A refusal or clamp of a second joint within 1 s printed nothing | Fixed: the limiter is per reason and joint set |
| F-4 | medium | After one reversal, an error under 60 on one side was never corrected | Fixed: a push off the rest position restores the budget (D9). Test: `test_a_push_after_rest_is_corrected_after_a_reversal`; the no-limit-cycle tests still pass |
| F-5 | medium | The SDK keep-alive was free-running by default | Fixed: gated on the host loop's heartbeat by default (D1) |
| F-6 | low | DECISIONS said V feeds the watchdog and the SDK refuses V | Corrected (D1) |
| F-7 | low | A stray `C` at pose A marked the FRONT legs and locked their knees | Fixed: a HipOut refusal marks nothing new, and a run marks only its selected legs |
| F-8 | low | 3a nominal ratchet; instant reversal; "or rerun at 150" in SETUP | Ratchet documented (D5); reversal now goes through a stop (D9); SETUP says jog the hip home first, then rerun at 150 |

**Round 2** (on `53910fc4`): **ROBOT-READY** (source tree). Every round-1 finding was fixed and independently reproduced. On the four points asked:
- a bare-H prefix is always followed by the sketch's forward;
- the robot-wide latch cannot deadlock or loop;
- F-4 does not reintroduce a limit cycle in 5,616 swept cases (only an adversarial spring-back plant hunted);
- F-7 regresses no calibration flow.

Three new low findings, fixed after round 2 (no third round, as the brief allows two):

| Id | Finding | Done |
|---|---|---|
| N-1 | The per-mask limiter stopped limiting when two joints alternated (20 lines/s) | Fixed: the joints reported within the interval are unioned; one line per joint per reason per second. Test: `test_alternating_refusals_print_once_per_joint` |
| N-2 | A stale follower result repeat could be taken for a restarted run's result (plausible, not reproduced; safe either way) | Fixed: any H drops a pending repeat (the leader sends H at a run's start). Tests: `test_an_h_drops_a_pending_result_repeat` (three-board sim), the LegCalibration repeat test |
| N-3 | The rest rule restored the reversal budget without limit | Fixed: at most 3 restores per target. Test: `test_a_spring_back_plant_cannot_hunt` (fails with the cap removed: 33 starts) |

Not closed by either round, and not closable here:
- the tk GUI tests (no tkinter on the build host; the laptop's Docker run must run them);
- the LSM6DS3 path on hardware;
- the three AVR-only `setTimeout` lines (no native build compiles them);
- **RAM: free RAM is a compile-time figure.** It does not see heap objects: the six `LinearActuator`s and the `ActuatorManager` (with its `LegCalibration`) are allocated with `new`, so the compile-time free RAM excludes the base's heap as well as fw3's additions. fw3 adds about 18 B per actuator (108 B for six: round 2's correction count and refill clock, and round 3's 2-B quiet-stop error for the WARN line, included) and about 85-90 B to the manager and its sequencer, **about 197 B of heap in all** (round 2 stated about 185 B; the host counted about 158 B before round 2's few bytes; the first draft's "about 7 B and 40 B" was wrong). The loop-activity stamp and the cut-C rate limit (about 10 B) are static and are in the compile-time figure. The base's heap is roughly 1 KB (six `LinearActuator`s and the manager), so the true free RAM at run time is about 3,277 − 1,000 − 197 ≈ 2.1 KB on round 3's tagged Rev 3 hex, less the stack. **First-flash check:** watch for resets or garbled telemetry during C, keep-alive and V (the deepest stacks).

## 7. Host review 1 (HOST_REVIEW_1.md, on 4a986945) and what this round did

The host reproduced every gate and both hexes. Its safety review found no critical issue and no path that leaves a motor running. The fix list:

| Id | What | Done |
|---|---|---|
| A1 | A cut or typed C, B or J line applied truncated; a typed `C WDOG` ran the whole robot | Fixed (D12). B and J use T's line hook; C is judged by the loop's last src work. All four refuse whole with `ERR <T\|B\|J\|C> refused (line cut short)`. The sketch harness's byte-timed Stream drives typed lines (a byte every 150 ms) and split lines through the sketch's own dispatch: nothing moves (`test_typed_lines_never_move_anything`, `test_split_lines_are_refused_whole`) |
| A2 | The small-error law hunts when a joint relaxes back after each stop | Fixed: `ACTUATOR_ENC_MAX_CORRECTIONS` = 3 starts per target, then hold (D9; `test_a_relaxing_joint_stops_restarting`) |
| B1-B5 | GUI/menu keep-alive gating, C WDOG retries, ESC/hold H, key 9 heartbeat, version blocking, bench harness keep-alive | See the round's DONE report (host tools) |
| C | Mutation survivors W03, W04, W10, H01, U03 | W04/W10: T-only, J-only and B-only streams feed, through the sketch (`test_each_command_letter_feeds_or_not`) and across the relay (`test_t_j_and_b_streams_feed_the_followers`). W03: V does not feed (same sketch test). H01: 560 not marked, 561 marked (`test_hip_left_out_marks_on_failures_only_when_the_hip_is_out`). U03: see the host tools |
| D | Docs and claims | D1 (0.641 s T gaps; latency wording; hung host), D5 (park window, and the cap built), D7 (ranges), D8 (1.00-1.05 s), D9 (old dead zone, item 9 in the air only, A2), D10 (lost lines), D11 (estimate; DS3 test count), §4 (a359e70d lines, jog_back, C1 push marginal), §5, §6 (heap), the stage table (C while standing, typed lines), HOST-1 scope (D4), and the fw2-id table below |
| F1 hot term | | Partly done: built, then reverted on replay evidence (§5 item 9) |

## 8. fw2 review follow-ups (laptop-fw2-review.json), by id

| Id | Status | What / test |
|---|---|---|
| F1 crawl never Stuck | partly | Crawls of 5 edges/s or less end Stuck after 3 s (`test_armed_retract_crawl_is_stuck_after_three_seconds`, `test_a_crawl_faster_than_five_edges_per_second_never_counts`); hot crawls at 6-20 edges/s not covered (§5 item 9) |
| F2 travel WARN runs on | done | FAIL before the park by default (D6; `test_table_safe_knee_travel_window_boundaries`) |
| F3 park overshoot | done | The park stops 8 short; long knees capped at 304 out (D5; PARK expectations in `test_leg_calibration`) |
| F4 knee band on the reaching loop and settle | done | `test_knee_out_of_band_on_the_loop_the_hip_reaches_its_target_fails`, `test_knee_drifting_out_during_the_sweep_settle_fails` |
| F5 sweep timeout without retract | done | `test_hip_sweep_move_timeout_retracts_then_fails` |
| F6 kept home locks a hip out | done | LostCounts drops the kept home (`test_retract_ending_far_from_home_fails_lost_counts`) |
| F7 knees keep T after an abort | done | HOST-1 interlock (D4; `test_host1_aborted_sweep_locks_the_knee_until_its_hip_is_home`, `test_hip_left_out_is_latched_and_released_by_update_idle`) |
| F8 V cannot tell Rev 2 from Rev 3 | done | VER commit token `<sha>-REVn` (`test_watchdog_status_line`, the sketch harness VER tests; both `.elf`s checked with `strings`) |
| F9 'left out' WARN at the switch | done | `test_hip_curl_back_ending_at_its_switch_warns_nothing_out` |
| ED-1 ramp stall goldens | done | `test_ml_knee_ramp_stalls_are_stuck_from_every_later_start` |
| ED-2 Still at a knee's extend switch (docs) | done | SETUP paragraph |
| FC-1 follower hip press margin note | not done | Optional, no safety need |
| FC-2 follower currents | done | `follower_end_current_replay.hpp` and its detector tests |
| HOST-1 Neutral after Hold All with a hip out | done | Firmware interlock (D4) plus the GUI/menu Neutral refusal (`test_gui_calibration_logic.py`; the tk tests run on the laptop) |
| HOST-2 one CAL line in the GUI | done | CAL log pane (tk test, run on the laptop) |
| HOST-3 "inside 0-560" rule | done | SETUP rule 6 reworded |
| HOST-4 no Rev 3 check | done | VER `-REV3`; this round the GUI and menu block Calibrate and Neutral unless all three boards report the same version and `-REV3` |
| HOST-5 menu jog-key stop wording | done | Menu text; this round ESC always sends H |
| HOST-6 Neutral pose on the margin | done | SETUP wording |
| HOST-7 status-line docs | done | SETUP status and failure tables |
| G1 Neutral with a hip left out | done | As HOST-1 |
| G2 phone-test expectation | done (docs) | SETUP |
| G3 the stand limit as a T fraction | partly | T 0.524 / 0.711 in SETUP; docs only |
| G4 knee band on the curl back and retract | partly | Watched on the sweep and its settle only |
| BE-1 committed hex vs a laptop rebuild | partly | SETUP "Flashing a committed hex"; the laptop must not judge the hex by a local rebuild |
| Missed: the hip curl back from 843 in FRHL's hard spot; "or rerun at 150" | partly | SETUP now says jog the hip home first, then rerun at 150; the hard spot itself is mechanical |
| Missed: no replay with the firmware's own ramp | done | ED-1's ramp goldens |
| Missed: thinner follower stall margins (MRKL 4.0 counts) | done | FC-2's follower goldens cover them; the margin is unchanged |
| Missed: full-stroke GUI jogs in SETUP's measurement bullet | done | SETUP: knees only, hip curled |
| Missed: Neutral moves only the knee after Hold All | done | As HOST-1 |
| Missed: no documented command flashes the committed hex | done | SETUP "Flashing a committed hex" (as BE-1) |

## 9. Independent review of this round (Fable, high effort, on c7f305fe)

**Verdict: READY-WITH-CAVEATS.** No critical issue, and no firmware path that leaves a motor running. A1, A2 and D5 do what they claim in every case driven through the sketch's own dispatch, and the gates reproduce. Findings and what was done:

| Id | Severity | Finding | Done |
|---|---|---|---|
| F1 | major (process) | No round-2 hex yet; the version gate cannot tell round 1 from round 2 under one tag | Hexes rebuilt after the fixes (MANIFEST.md). The GUI, menu and single-joint script now also require the same commit token on all three boards |
| F2 | medium | A2 left a long hold uncorrected after 5 sags (11-51 edges off) | Fixed: one start regained per 2 s (D9) |
| F3 | medium | Menu: a jog kept running after its key was released while K, V or 0 was held | Fixed in `firmware/__main__.py`: every pass sends the jog frame |
| F4 | medium-low | A B stop cut before its first pair was dropped silently | Fixed: judged at the end of its pass (D12) |
| F5 | low | The first C after boot was never judged | Fixed: unstamped means cut |
| F6 | low | OLED work unstamped; the GUI stayed "run in progress" after a refused C | Fixed: OLED stamps; the GUI clears its wait on `ERR C refused` |
| F7 | low (sim) | A pairless B line refused a later direct jog | Fixed with F4 (the line is done after its pass) |
| F8 | low | A cut `C PWR_SENSE` is applied truncated | Documented (bench-only; the frozen sketch's tail) |
| F9 | low | read_version's quiet flag outside the write lock; query_watchdog's heartbeat masks a hung Tk loop | Fixed in `krabby_mcu.py` |
| F10 | low | Bench harness `keepalive` field read after close; no try/finally | Fixed |
| F11 | low | Docs: D5's lower end, SETUP's park `<switch> + 521`, the quiet-stop "12 edges" | Corrected |
| F12 | low | `single_joint_t.py` had no version gate, went on without WDOG answers, exited 0 after ERR lines | Fixed |

No further review round was run on these fixes (the brief asked for one round); all gates were rerun on the final tree.

## 10. Host review 2 (HOST_REVIEW_2.md, on f5655817) and what round 3 did

The host reproduced every gate and both hexes. Its safety review drove 7,434 split and typed lines through the frozen dispatch: nothing moved differently from the whole line, and no whole line was refused. 45 of 48 items were done.

| Id | What | Done |
|---|---|---|
| A1 | Menu key 0 sent an all-zero B frame before each Neutral T, defeating ERR STALL | Fixed in the menu: a jog frame only when a jog key is held or a joint is still jogging, zeroing only those; key 0 sends its T alone (the sim's stuck FLHY trips ERR STALL at 1.04 s). Round-3 review F1 found key 0 with a jog key held still defeated it: Neutral is now refused while a jog key is held (§11) |
| A2 | A refused C KA fed FRONT but was not relayed; the ERR line was unthrottled | Fixed: a whole C KA / C WDOG is never judged cut, so it is relayed; the refusal line is rate-limited to one per second |
| A3 | J<joint> 0 pinned only at the actuator level (mutant J0f) | Sketch-level tests on a leader, a follower, a B pair and a latched leader; J0f now fails them |
| A4 | The C boundary (mutant C2, `>`) | 100 ms refused, 99 ms accepted, through the sketch; C2 now fails it |
| A5 | single_joint_t --seek aborted on ERR FWD | Fixed in the script (see the DONE report) |
| B1 | A pairless cut B lost when the next line's hook overwrote it | Fixed: judged at the next hook (`test_a_pairless_cut_b_is_judged_before_the_next_line`) |
| B2-B4 | SDK tries default, bench harness refusal, commit token everywhere | Fixed in the host tools |
| B5 | No test of the budget reset on a target move (mutant A5) | `test_a_target_move_resets_the_correction_budget` (whole budget back) and `test_a_target_move_starts_a_correction_from_the_stop_band`; dropping the count reset or the settled reset now fails them (§11, F3) |
| Addition | `WARN T quiet stop <JOINT> err <n> tgt <t>` on each quiet stop (the laptop's request, via the host) | Done: a pending flag (`ACTUATOR_FLAG_WARN_QUIET_STOP`, a spare `encFlags` bit) and the signed error are set only in the slow-window branch; the manager prints the line from flash strings, on a follower inside its status-line window, at most one per loop pass. Nothing for the latched early return in `setTarget`. `test_each_quiet_stop_prints_one_warn_line` (one line per stop, none for 10 re-sent identical T, a second after a re-armed target, a negative error, a follower that holds the line until its window, and two joints stopping in one pass reported a pass apart; the cap's and the window's mutants fail it). Cost: no static RAM, 2 B of heap per actuator (12 B per board) |
| C | Docs | C1 push (0.5 s vs 0.75 s), A2's 0.5 Hz tick and 12 starts, the spent-budget behaviour and the refill owner decision, the stand-tool checklist (§3), config.py lines, S0.3, D11's chips, the hot-crawl range, the runner's keep-alive need, D3's zero jogs, the RAM note |

## 11. Independent review of round 3 (Fable, high effort, on b72c8b65)

**READY-WITH-CAVEATS.** The firmware changes were correct and safe in every trace the reviewer ran, and its rerun on a snapshot of `b72c8b65` matched every firmware-dependent number (native, coverage, sketch regions); its Python count there was 1589, and the final 1593 is from the gate run on `4746dd19`, after the review fixes added tests (host review 3, R3-V3). The A2 deviation was judged sound: the parser returns KeepAlive or WatchdogStatus only for exactly one token `KA` or `WDOG`. Of 2,192 head and tail fragments of 46 host lines, none parses as either. `C`, `C K` and `C WD` stay refused when late. The quiet-stop WARN addition was reviewed too: its flag-set, one-per-pass cap and follower-window mutants all fail its test. Mutants J0f, C2, the KA exemption, the rate limit and the B1 call each fail exactly their pinning test.

| Id | Sev | Finding | Done |
|---|---|---|---|
| F1 | medium | Menu key 0 with a jog key held still defeated ERR STALL: the jog key's full 18-joint frame (17 zero pairs) went out before each Neutral T, and B (131 B) + T (134 B) back to back passed the 255-B ring limit | Fixed: the menu refuses Neutral while a jog key is held (once per press, as K and V do), and the jog key keeps its frame. Tests: no T with 0 + `q` held, in the fake and in the sim; T alone once `q` is released, after its one FLKL stop frame. All three fail with the refusal removed |
| F2 | medium, release | No round-3 hex or manifest; DECISIONS' RAM line used round 2's figures and said both 185 and 182 B | Hexes built from the final commit; MANIFEST and the RAM note restated (below, and MANIFEST.md) |
| F3 | minor | B5's test passed with the count reset (or only the settled reset) dropped | The B5 test now requires the whole budget back (3 more starts within 1.4 s), and a new test sends a settled joint a target 8 further on with a new error of 5, which must drive at once. Both mutants fail |
| F4 | minor | A second refused C within 1 s prints nothing (the rate limit) | Kept, as HOST_REVIEW_2 A2 asked: it stops a burst of cut C fragments from printing one line each. Documented in SETUP (the `ERR C refused` row and the one-write bullet): wait more than 1 s before re-sending a refused C. Nothing starts or moves either way |
| F5 | minor, docs | `krabby_mcu.py`'s V comment said a KA behind a V "would be refused"; SETUP justified the rate limit with a KA stream; "pairless cut B or J" (only a B can be pairless); a sentence between "with that board's port:" and its avrdude block; `single_joint_t`'s docstring on relay loss in the target loop | All corrected |
| F6 | minor | `single_joint_t` and the bench harness never print the commit | `single_joint_t` now prints the version line with each board's commit before any target ("check the commit against MANIFEST.md"). The bench harness reads no `V` at all; its operator checks the commit from the GUI or menu first (SETUP step 0 says so). Left by procedure |
| F7 | low | `test_keepalive_never_interleaves_with_other_lines` failed 2 of 21 full runs | The test never beat the heartbeat the keep-alive is gated on, so under load the writes outlasted the heartbeat age. It now beats it, yields between batches and waits (5 s deadline) for 5 KAs: 30 of 30 runs pass |
| F8 | info | The stuck-joint sim test uses FLHY, a pot yaw (the stall guard is shared); the Python sim cannot see a late C (A2 is native-only); gcovr marks `calibration_command_dispatch.h:107-112` uncovered though the mutants die | Noted |

**Unverified (reviewer).** In the menu's only-if-needed mode the stop frame for a released jog key goes out once. If FRONT's relay lost that frame on the way to a follower, the yaw jog would run on while 0 is held, because the relayed KA keeps feeding that follower. Not reproduced; listed for the laptop (ESC or SPACE sends H).

## 12. Host review 3 (HOST_REVIEW_3.md, on d3a8382b) and what round 4 did

The host accepted the round-3 firmware and the 4746dd19 hexes. Every gate reproduced and both hexes rebuilt byte-identical. Its safety review found no firmware path that moves a joint, blocks an H or leaves a jog running (13,040 cut C lines, 600 fuzzed menu key sequences). 23 of 24 mutants were killed; the survivor C5 (the OLED stamp) is hardware-only and fails safe. Round 4 is host tools and docs only: **no firmware source changed and the hexes were not rebuilt** (MANIFEST stays at 4746dd19).

| Id | What | Done |
|---|---|---|
| 1 (S3-1) | Menu: V or K right after a tap of 0 went out with Neutral's 12 targets live, and Neutral kept running while V or K was held | The menu tracks a Neutral-live flag (set by a Neutral T, cleared by a whole jog frame or H). V, K, 9 and a refused 0 or 9 send the whole zero frame first when it is set; the held 0 still sends its T alone (round 3 A1). Tests: the zero frame precedes V, the K query and the C; a refused 9 or 0 sends it in that same pass; one zero frame is enough; H clears the flag; a held 0 sends only T lines. Five fail with the flag's effect removed |
| 2 (DP3-1) | single_joint_t crashed on a NaN position after ERR STALL | NaN, an infinity or a non-number reads as "no position", so the run stops on its own line with the ERR summary and H. Tests with a NaN end on FLHL and a NaN start |
| 3 (DP3-2) | The bench harness's flash stage would overwrite hallcal boards with the S3 release | `run_smoke` refuses (step `hallcal_refuse_flash`, flash skipped) when any board reports a `hallcal-*` version, naming `--skip-flash --skip-bringup`; SETUP step 0 says so. Tests with `requests` stubbed (not installed here) |
| 4 | Widening A2's exemption to Invalid C lines survived every test | `test_a_late_partial_keepalive_or_status_query_is_refused`: a late `C K` and a late `C WD` print ERR C refused, no usage line, nothing relayed; the whole lines at the same lateness pass. The widened-exemption mutant fails it. Test only |
| 5 (R3-V1) | The WARN line's units | Edges from home on Hall hips and knees, raw pot ADC counts on pot joints (yaws), in SETUP, GLOSSARY, the SDK comment and §3; "a target 60 or more away" is for Hall joints only |
| 6 (S3-2) | WARN parsing advice | SETUP checklist item 10, GLOSSARY, the SDK: anchored regex (`krabby_mcu.parse_quiet_stop_line`, tested), a joint the tool holds, `tgt` equal to its own target (within 1 edge), on a Hall joint `\|err\|` 4-59, confirmed by PWM 0, never assume every stop gets a line. **One deviation:** the host's range was 8-59, but any quiet stop with the drive active can end at 4-59 (the review's probe: blocked at 4, 5, 7, 8, 30 or 59, a quiet stop with that error; at 3 it settles; at 60 ERR STALL; a settled joint pushed to 9 restarts and quiet-stops at 6; a first T at an error of 5 quiet-stops at 5), so 4-59. `tgt` matches only when the host computes it as the board does (the 3-decimal wire value x stroke, truncated, inside the insets) |
| 7 (R3-V2) | One stand-tool checklist | SETUP's is canonical (12 items: the old 9, plus the refused-C rule, the VER commit check and the dead-host bound, with the WARN advice in item 10); §3 points to it; the SDK comment summarises it |
| 8 (S3-4) | A refused C repeated within 1 s is silent | Host rule in SETUP (item 9) and the SDK comment: no `CAL ROBOT START` within about 2 s of a C write means "not started"; wait a second and send again; never wait for an end line without the start. The GUI and menu are unchanged: the menu gives up after its 10 s no-reply timeout, and the GUI waits until Hold All (a follow-up for the tools) |
| 9 (S3-3) | The dead-host bound | 0.75 s + the 0.1 s read timeout (+ one loop pass), plus up to 0.6 s on all three boards when the last write was a C KA queued behind a V (the review measured FRONT at 770 ms after a lone C KA, 1370 ms after V + C KA): SETUP (stop latency, checklist item 12), the SDK comment, §3 item 3 |
| 10 (S3-5) | The first press of key 0 | SETUP step 6: with a 500 ms OS key-repeat delay, ERR STALL comes about 1.5 s after the press |
| 11 (R3-V3, R3-V4) | The reviewer's rerun numbers; the C1 push margin | §11 now says the b72c8b65 rerun matched the firmware-dependent numbers and the Python count is from 4746dd19; §4 says the 0.25 s margin holds only at the default `c1_push_s` 0.5 s, and 0.75 s or more trips the watchdog |

**Independent review of round 4 (Fable, high effort, on 03225466): READY-WITH-CAVEATS.** The menu fix, the NaN handling, the parser and the new native test held under fuzzing and mutation (6,000 random key sequences x 40 passes: no V, K or C with Neutral live, against 4,022 such events on the round-3 code; mutants M1-M9 killed, M10 equivalent). The firmware sources and both hexes were untouched. Its findings, all handled before the DONE:

| Id | Sev | Finding | Done |
|---|---|---|---|
| F1 | medium | The bench refusal failed open: with the followers silent to V, `show` prints `  <port>  front: hallcal-1130 (...)`, which `_parse_versions` does not read, so `update` ran | `run_smoke` now refuses on any `hallcal-` in the whole `show` text (case-insensitive), before the dev-local checks. The parser was not widened: one more role form would break the aggregated legacy line the bench tests pin. A board that answers no V cannot be told from a blank one, so SETUP's rule (`--skip-flash --skip-bringup` on hallcal boards) still carries that case. Tests: the single-port form, an all-caps tag, and the no-reply limit |
| F2 | low, doc | The dead-host +0.6 s applies to FRONT too (it feeds its watchdog at dispatch, after the V wait; measured 770 ms vs 1370 ms) | "On all three boards" in SETUP (twice), the SDK comment (twice) and §3 |
| F3 | low, doc | 4-59 is right but its reason was too narrow; `tgt` matches only when computed as the board does | "Any quiet stop with the drive active"; `tgt` from the 3-decimal wire value x stroke, truncated, inside the insets (hip `T 0` gives 8, knee `T 1` gives -25), in SETUP item 10 and the SDK |
| F4 | low (not from this round) | 9 could send C with a jog running (pressed with a jog key, or within the hold window after one); a refused C then left the jog on the keep-alive | The menu refuses 9 while a jog key is held (once per press) and always sends the stop frame for a just-released jog key, and a live Neutral, before C. Tests fail without it |
| F5 | nits | Checklist item 9 read literally loops on a BUSY or FAIL answer; SETUP's menu text did not mention the V/K/9 stop; mutants S1/S2 (redundant `_position` calls) and B3 (case) survived | Item 9: re-send only on silence (BUSY/FAIL/ERROR and ERR lines are answers); the Neutral text says V, K and 9 stop it and 9 is refused while jogging; B3 is now pinned by the all-caps test; S1/S2 left (equivalent: `format_result` normalises too) |

## 13. Host review 4 (HOST_REVIEW_4.md, on b1f5f438) and what round 5 did

The host verified round 4: items 1-11 and F1-F5 in, `firmware/arduino` unchanged, the hexes byte-identical, and the menu fuzz over 10,200 runs clean (0 V, K or C with Neutral or a jog live, against 799, 1522 and 931 on round 3's code). 17 of 18 mutants were killed. The `|err|` 4-59 deviation was confirmed for the Hall joints (540 sim lines, none at 1-3). Round 5 is SDK and docs only: no firmware change and no new hexes.

| Id | What | Done |
|---|---|---|
| 1 | The documented `tgt` rule could not be implemented for knees and yaws (FLKL at T 0.508 with S 777 prints -383) | `krabby_mcu.expected_quiet_stop_tgt(joint, val, *, stroke, pot_limits)` replicates `targetFor`: the 3-decimal wire value as a float32, clamped to [0, 1], `lo + (long)(float32(val) * float32(hi - lo))`, then the Hall clamp (hip [8, hi - 10], knee [-S + 8, -25]; none on a yaw). It returns None when a knee's S or a yaw's limits are unknown (match on joint and PWM 0 alone). The SDK's insets are tested against `actuator_constants.h`. Unit tests: hip T 0 gives 8, knee T 1 gives -25, the FLKL case, yaws, the float32 edges (limits 100..900: T 0.145 gives 216 and T 0.265 gives 311, where double arithmetic gives 215 and 312), out-of-range values, unknown ranges. SETUP item 10's example numbers are pinned and recomputed by the helper. Acceptance is `\|tgt - expected\| <= 1`. S comes from the knee's SWEEP `JOINT` or `KNEE ... travel=` line |
| 2 | Ranges | SETUP item 10 and the SDK: Hall 4-59 (rarely 3 or 60-61 on hardware), yaws 10-29 (rarely 9 or 30-31); a strict parser may drop the rare ones |
| 3 | The checklist omitted the heartbeat | SETUP item 4, the SDK comment and §3: beat `keepalive_heartbeat()` at least every 0.5 s and around blocking waits, or pass `heartbeat_max_age_s=None` knowingly; without it no C KA goes out |

## 14. Host review 5 (HOST_REVIEW_5.md, on 8593ccd0) and what round 6 did

The host reviewed the laptop's fw3 review (no firmware blocker) and cross-checked it. Nick approved this host-tools-and-docs round on 12-03. **No firmware source, native test, hex, MANIFEST.md, Makefile or bench/ file changed:** `git rev-parse 8593ccd0:firmware/arduino HEAD:firmware/arduino` and the same for `tests/native` print the same tree twice, and both hexes still match MANIFEST.md. The only new wire bytes are the `~\n` resync line.

| Item | What | Done |
|---|---|---|
| 1 (laptop 11, BC-4, FW3C-3) | A torn write swallowed the next line (a torn C then `H\n` reads `CH`) | Every write goes through one `_write_locked`. A `write()` or `flush()` that raises, or a `write()` returning an int other than the length (None counts as whole), sets a resync flag. The next write of any kind starts with `~\n` in the same write, no sooner than 150 ms after the torn one (`RESYNC_PAUSE_S`: a J torn before its space would swallow `~\nH\n` into its name). The automatic hold always writes `~\nH\n`. Tests: a port raising after `C`, a short count, every kind of next write, the 150 ms pause after a short `JFL`. Mutants: no flag on a short count, None as short, prefix on H only, no pause, all killed |
| 2 (H14, BC-5) | An unrequested calibration ran on; the GUI did not see it; the label showed an old DONE | `send_command_calibrate` opens a requested-run window. It closes 2 s after the run's end line, after an ERROR or BUSY before START, or after the C with no START. Outside it, `^CAL ROBOT START\b` or a role's `PASS SEEK|SWEEP`, `MOVE`, `END`, `SENSOR`, `HOME`, `KNEE`, `PARK`, `JOINT` line triggers one `~\nH\n` (re-armed after 1 s), an error log and the notice `ERR HOST unrequested calibration, H sent (...)`. Result lines never match. The keep-alive keeps running (BC-9). `calibration_live` runs from START to its end, an H from this process, `connect()` or `close()`. The GUI's run state is `run_live` (its own C or the SDK's live run). `cal_status_line` shows only an end line after the newest START. Mutants: no requested check, MOVE dropped, PASS_DONE added, no 1 s re-arm, H not ending the live state, the old label loop, the GUI using its own run only; all killed |
| 3 (H9, F10) | The keep-alive fed the boards with no reader and no telemetry; `connect()` wrote H after a blind 5 s; a reset FRONT is held in its bootloader by any byte | `front_frames_fresh()`: the reader alive and running, and FRONT's (or UNKWN's) last frame no older than **0.7 s** on the monotonic clock. It gates the keep-alive (paused and resumed, logged once), C WDOG and V. The GUI's and menu's re-checks skip, the menu sends no jog frame, the GUI's jog hold ends, and the GUI's status line shows it. Hold All, SPACE and ESC still send H, with the bootloader note. `connect()` starts the reader at the open, waits 5 s, then writes nothing until a FRONT frame received after them (boot lines do not count). It is bounded at **18 s**; with no frame it writes nothing, closes and returns False. Mutants: reader check, frame age, the fixed sleep then H, the banner counted, wall-clock age; all killed |
| 4 (H11) | A GUI jog outlived its button | `firmware/gui/jog_hold.py` (tk-free `JogHold`): a held button re-sends every 100 ms through `_jog_joint`, so the gates and the knee guard run each time. Release, Leave, FocusOut, a lost grab or a refusal sends `J<joint> 0`. An H (`hold_count`) or stale frames end the hold silently, and nothing resumes before a new press. Four mutants killed |
| 5 (H16) | One lost release left a joint driving | The same `J<joint> 0` again 150 ms later, unless that joint is pressed again (another joint does not cancel it). Three mutants killed |
| 6 (H3) | Windows scan codes jogged joints; board select lapsed in 150 ms | `decode_win32_keys` drops a `\x00`/`\xe0` prefix and its scan code. Board select is an idempotent latch: 1 LEFT, 2 RIGHT, 3 FRONT (start-up), 4 all 18. A repeat cannot flip it, a change prints once, and the next frame zeroes the board just left. Two mutants killed |
| 7 (H15) | An ERROR during a run counted as its end | `calibration_run_end(lines)`: before START, ERROR, DONE, FAIL or ABORTED ends the wait; after START only DONE, FAIL or ABORTED. It is used by the menu's watch, the GUI's own-run state, `wait_for_seek` and `cal_status_line`; `cal_robot_finished` keeps its meaning for `arming_reason`. Mutant killed (SDK, menu, single_joint_t) |
| 8 (F9) | A knee could uncurl with its hip jogged out | `knee_guard_note` / `knee_guard_from_joints`: a knee T or uncurl jog (sign opposite to the knee's curl sign) is refused while that leg's hip reads past 560 edges, `round(pos x 1069)`. It runs in GUI jogs, the menu's B frame and single_joint_t's targets (before any T). `decide_neutral` refuses Neutral whole when a hip reads past 560, armed or not. A hip with no position blocks only the armed rule, as before. Mutants: `>=`, the sign dropped, the unarmed check dropped, the menu guard dropped; all killed |
| 9 (H10) | A console selection froze the reader | Console handlers on the root logger (a plain StreamHandler, as basicConfig makes) and the raw-RX print go through a queue and one writer thread. `disable_console_quick_edit()` (0x40 cleared, 0x80 set, STD_INPUT_HANDLE) runs at the start of the menu, the GUI and single_joint_t. Mutants: no queue (the test times out), 0x40 left set; both killed |
| 10 (H17) | Stale `Error:` and notice lines | A write failure clears on the next whole write or a keep-alive restart; a reader error stays. Hold All's re-check clears the notice when no board reports stopped. Mutants killed |
| 11 (H7) | Calibration speed 128 by default | `HOST_CAL_DEFAULT_PWM = 150` for the GUI dialog and `single_joint_t --pwm` (`C SEEK 150`). `CAL_DEFAULT_PWM` stays 128. Menu key 9 is unchanged (a bare C at 128; Nick decides). Mutants killed |
| 12 (H8) | A tolerated relay loss set the exit status | Relay losses before the first target are printed as their own count and leave rc 0. Any other ERR line, or a relay loss after the first target, gives 1. Mutant killed |
| 13 | Docs H1, H4, H12, H13 | SETUP: the LEFT flash line (`-b 117647 -D -V`, a read-back compare), the watchdog step after acceptance step 5, `--device`, msvcrt, the bench harness Linux-only |
| 14 | Docs N-1, F4, F6, F1/N-3, F10, D10 | SETUP's watchdog section and checklist (F10 is its new item 13, so the canonical list has 13 items; §3 says so), the SDK's policy comment, D10's lost-lines list with the laptop's model rates quoted as the laptop's |

**Readings of the NOTEs.**
- Item 1: every next write is prefixed (the laptop's and FW3C-3's reading), and H is not sent twice.
- Item 2: one `~\nH\n` per matching burst, re-armed after 1 s; the keep-alive keeps running (BC-9).
- Item 3: the frame-age limit is 0.7 s (1.7x the laptop's 0.41 s batch gaps; FRONT prints every 50 ms, during calibration too). The 5.0 s wait is kept, then a frame after it; the operator's H is kept, with the note. The menu also sends no jog frame while FRONT is silent, since an idle frame every 40 ms would hold a reset FRONT in its bootloader.
- Item 5: once, not on every poll.
- Item 7: one sequence-aware helper.
- Item 8: uncurl jogs and T only, and an unknown hip does not block the new guard.
- Item 11: menu key 9 unchanged.
- Item 14, F6: the cross-check.

**Tests changed on purpose** (updated, not deleted):
- `connect()` now needs a FRONT frame. `test_krabby_mcu.py` (TestConnectClearsHostState, TestReadVersion), `test_imu_telemetry.py` and `test_fw3_host_sdk.py` (its `_sdk` helper, TestWatchdogReady) use `tests/unit/firmware/fw3_sdk_fakes.py`: a booting port and a fake clock, or a live FRONT for bare SDKs.
- Item 12: `test_fw3_round3_tools.py` (relay loss rc 0).
- Item 7: `test_main_menu_calibration.py` (an ERROR after START); item 8: its unarmed Neutral case.
- Item 8: `test_gui_calibration_logic.py` (unarmed Neutral).
- Item 11: `test_gui_calibration.py` (tk; the dialog's speed text).
- `test_fw3_host_sdk.py`: the calibrate docstring pin.

**Not run here:** the tk GUI tests and the Tk wiring (bindings, the 50 ms jog tick, `instate(["pressed"])`, FocusOut delivery, the status line, the notice clear). The laptop's tk 8.6 run covers them.

## 15. Host review 6 (HOST_REVIEW_6.md, on 62e60739) and what round 7 did

The host's review of round 6 did not accept it (one critical, three majors). This round is host tools, tests and docs, plus `hal/server/isaac/firmware_serial_loop.py` and its integration test. **No firmware source, native test, hex, MANIFEST.md, Makefile, bench/ file, `firmware/gui/stm_adapter.py` or `hal/server/jetson/krabby_mcusdk.py` changed:** `git rev-parse 62e60739:firmware/arduino HEAD:firmware/arduino` and the same for `tests/native` print the same tree twice, and both hexes still match MANIFEST.md. The wire bytes are unchanged: no new line, and the `~\n` resync line is round 6's.

**Correction to §14 row 4.** Row 4 says an H or stale frames "end the hold silently". For stale frames that was the host's spec error (HOST_REVIEW_5 item 4, "with nothing sent"), carried into round 6's code, test (e), SETUP and the jog_hold docstring. The firmware keeps the last `J` (`manualDrive`), and the keep-alive resumes on the first new frame, so a frame gap of about 0.7 to 1.45 s during a held jog never tripped the watchdog and the joint drove on after its release. Only an H this process wrote ends a hold silently. Row 1 below gives the rule now. §14 itself is left as it was.

| Item | What | Done |
|---|---|---|
| 1 (S-1, D-3 critical; S-4) | A GUI jog hold that ended on stale frames sent nothing, and its joint drove on | `JogHold`: a hold that ends with no `J<name> 0` and no H of this process's leaves an owed zero. On stale frames `J<name> 0` goes out at once (the one write allowed while stale), and the owed zero goes out again with its 150 ms repeat on the first fresh call, before anything else. A pending second zero is deferred while stale, never dropped. A release while a zero is owed sends nothing extra. An H written by this process (`hold_count` moved) settles every owed and pending zero, and so does `end_for_hold()` before an H that goes out whole. `JogHold.hold_all(write_h)` (the GUI's Hold All): when the H write raises, the held joint, any pending zero and any owed zero become owed, and the exception propagates (the GUI shows "Hold (H) failed"). `_on_close` tries the H a second time when the first raises. S-4: `_stop` arms the repeat in a `finally`. Tests: `test_fw3_round7_jog_hold.py` (rig cases, GUI pins, a board model with the real SDK, reader and keep-alive at gaps 0.5, 1.0 and 1.6 s, three runs in a row); round 6's two stale tests rewritten, not deleted. 11 mutants, all killed |
| 2 (S-2 and spec S-1 major; M-3) | single_joint_t's knee guard ran once, on the first target; pot hips were judged as hall hips | `knee_guard_from_joints(..., states=)` skips a hip whose SENS state is `P`; new `knee_guard_from_targets(targets, states)` refuses a knee after the last earlier hip target of its leg past 560 edges. single_joint_t checks up front on the live hips for every target, up front on the list (nothing sent, exit 1), and again before each `T` ("no further target is sent"; H still goes). The menu and the GUI pass the states. Tests: `test_fw3_round7_knee_guard.py`. 10 mutants killed, Y13 among them (re-expressed on the new text; it stays killed) |
| 3 (D-1 major) | The Isaac serial_sdk transport could not connect: its caller ticked the sim firmware only after connect() returned | `firmware/sim/connect_while_ticking.py`: connect() runs on a worker while the caller keeps ticking (the tick reads the articulation, so it stays on the caller), bounded at `CONNECT_FRAME_TIMEOUT_S` + 4 s, re-raising the worker's exception. `start_serial_sdk_session` and the integration test's jog helper use it, with `auto_connect=False`, and close the PTY and the SDK on a failed connect. Test: `tests/integration/firmware/test_fw3_round7_serial_sdk.py` (real `libkrabby_host`, no Isaac; skips without zmq). With a zmq stub outside the repo it passes at HEAD and fails at 62e60739 with `RuntimeError` after 18 s; the old-shape mutant fails it |
| 4 (T-1 major) | 99 tk-gated tests failed at 62e60739 | Fixtures, not behaviour: `test_gui_calibration.py`'s `_row` drives a real `JogHold`, `_gui()` sets a fake `_jog_hold` and `calibration_live = False` (`run_live` stays fail-closed on an unknown value), and three pre-round-6 Neutral pins follow round 6's rule; `test_battery_telemetry.py` uses the booting port and fake clock; `test_gui_sensor_state.py` gives `JointRow` a `JogHold`. With the import-only tk stub: 8593ccd0 0 failed and 12 errors, 62e60739 99 failed and the same 12 errors, HEAD 0 failed and the same 12 errors |
| 5 (S-5, M-8 medium) | A jog re-send could land after an H | Each hold carries the `hold_count` it began with (`send(name, pwm, hold_epoch)`); `send_command_jog` drops a nonzero line whose epoch is older than the current count, checked under `_write_lock`. `hold_count` moves under the same lock, only after the H's write returned whole. A zero, and a line with no epoch, always go. Tests: `test_fw3_round7_sdk.py` (an H between JogHold and the SDK, after `send_command_jog` entered, right after the tick's read; a short or failed H moves nothing; real threads, 100 trials, no nonzero J after an H). 6 mutants, all killed |
| 6 (S-6 medium) | The menu went silent with a joint still driven | While FRONT is silent, `send_jog_frame` sends one whole zero frame (18 joints) when `prev_jog` has a nonzero entry, or a Neutral is live and the call is not the accepted-0 branch's; then `prev_jog` is zeroed, `neutral_live` cleared, and nothing more goes until frames return. The comment and SETUP no longer say "a joint it cannot hear is not driven either". Tests: `test_fw3_round7_menu_silent.py`. 5 mutants, all killed |
| 7 (S-3, D-2 medium) | Our own H made its run's in-flight lines "unrequested" | `_write_hold` (replaces `_note_hold`): the live run ends at once; a whole H turns an open window into a CLOSING one (`started` False, 2 s more, its own `closing` flag), and a START inside a closing window, or after the run's end line, does not re-open it. A raised or short H drops the window at once. `connect()` and `close()` still drop it; a new C opens a fresh one. Tests in `test_fw3_round7_sdk.py`, including a long own run. 5 mutants, all killed |
| 8 (S-7) | DEFERRED: `decode_win32_keys` blocks on a lone prefix character | No code change this round: the laptop checks `msvcrt.kbhit()` after a prefix first |
| 9 (M-1, M-2, M-4..M-7, T-2, T-3; mutation D-1) | Tests for the reviewers' surviving mutants | Tests only, no behaviour change. `test_fw3_round7_item9.py`: a run of 100 s (X18), late follower lines after our DONE (M20), an ERROR or BUSY before START (X3, X4), a failed connect ending a live run (M21), a lone UNKWN frame (X16), `running` False with a live thread (Y15), the 0.5 s and 0.71 s frame ages and the keep-alive (Y19), the knee note naming its own hip (X32). `test_fw3_round6_sdk.py`: the result-line test over every robot-level and follower result, error and busy line (Y1-Y8, M4), T-2 on the real clock source (`_real_monotonic = time.time`), QuickEdit from a mode with 0x80 clear (Y14). The Tk wiring: `test_fw3_round7_tk_wiring.py` (source pins that run without tkinter) and `test_gui_calibration.py::TestTheJogHoldWiring` (fake ttk: the bindings, `__init__`'s FocusOut, tick and `JogHold` inputs, the FocusOut filter, the tick's `finally`, Hold All, close); A1-A8, J4b2, J4c2 (re-expressed on `hold_all`), the three-line deletion. Doc pins D4, D7, D11 in `test_fw3_round7_docs.py`. Every test passes at 62e60739 except five that pin item 1's new call sites (Hold All through `hold_all`, its disconnected branch, close's second H; source pin and fake-ttk each); A5 and J4c2 also have version-agnostic tests (the hold ends before the H, by behaviour), which pass at both. Mutants, the reviewers' specs verbatim on a 62e60739 copy: 35 applied, **35 killed** (X18, Y1-Y8, M4, M20, X3, X4, M21, X16, Y15, Y19, X32, Y14, T-2's `_real_monotonic = time.time`, A1-A8, J4b2, J4c2, the three-line deletion, the tick outside `finally`, D4, D7, D11). On a HEAD copy, with X18, M20, X3, X4 and J4c2 re-expressed on round 7's text, plus close's second H removed: 36 applied, **36 killed** |
| 10 (D-4 minor) | The automatic hold could write inside connect()'s boot wait | A ready flag, True by default: `connect()` clears it before starting the reader and sets it after its first post-wait frame, before its H (and on abandon). While it is clear a matching line is logged at error level and kept, with no H, no notice and no re-arm clock. Tests: the repro as a test, START and MOVE during the wait with frames flowing, a matching line after connect. 1 mutant (the gate removed), killed |
| 11 (spec S-2 minor) | The GUI label showed an ERROR during a run as a red failure | `cal_status_view(lines)` (tk-free, next to `cal_status_line`, which is unchanged): an ERROR while a START has no end line after it shows as `damaged line, the run goes on: <line>` in the running colour. `[ERROR]` alone is still "fail", `[START, ERROR, DONE]` "done". 1 mutant, killed |

**Readings.**
- Item 1: the GUI shows the failed-H note and leaves the hold ended; the owed zero is paid by the next fresh tick. "Before anything else" holds because `_check_automatic_ends` runs first in every `on_press`, `tick` and stop event. A press while stale returns False and sends nothing; a press after an H is a new intent and goes out.
- Item 5: a line the SDK dropped for its epoch is not a gate refusal; the next tick ends the hold on the moved count.
- Item 7: a short H counts as failed (`_write_locked` returned False).
- Item 10: the flag is also set on `_abandon_connect`, so a failed connect does not leave the gate closed.

**Not run here:** the Tk wiring on real tk (no tkinter on this desktop: the source pins and the fake-ttk tests under an import-only stub stand in; the laptop's tk 8.6 run covers the real bindings), the serial_sdk test on real zmq (zmq is not installed here: run with a stub outside the repo), and the isaacsim-marked tests (no Isaac launch this round: the desktop's disk is low).

## 16. Host review 7 (HOST_REVIEW_7.md, on 4092fc0a) and what round 8 did

The host's review of round 7 did not accept it (one major, three behaviour mediums, test gaps). This round is host tools, tests and docs. `firmware/__main__.py` changed only in its SPACE branch. **No firmware source, native test, hex, MANIFEST.md, Makefile, bench/ file, `firmware/gui/stm_adapter.py`, `hal/server/jetson/krabby_mcusdk.py`, HOST_REVIEW_5.md or HOST_REVIEW_6.md changed.** `git rev-parse 4092fc0a:firmware/arduino HEAD:firmware/arduino` gives 980bf9d5 twice, and `tests/native` gives 0b6e1b15 twice. The wire gains no command: the only new bytes are still `~\n`. The mutants below were run in scratch copies of HEAD with the tkinter and zmq stubs outside the repository, and none was committed.

| Item | What | Done |
|---|---|---|
| 1 (S7-1 major) | A Hold All, a SPACE or a close whose `H` came back short counted as sent, and the jogged joint drove on | `send_command_joints_hold()` returns `_write_hold`'s bool (False on a short write or a closed port; an exception propagates). `JogHold.hold_all` treats False like a raise: the held joint, every pending zero and every owed zero become owed (paid on the next fresh call), and it returns `write_h()`'s value unchanged. Only False is a failure: None (the STM adapter's H, a fake) counts as whole. The GUI shows `Hold (H) failed: the H did not go out whole. Press Hold All again.` and returns as after a raise; `_on_close` tries the H again on False as on a raise. The menu's SPACE keeps `prev_jog` and `neutral_live` on False, prints `Hold (H) did not go out whole. Press SPACE again.` and ends the pass (see the deviation below). Docs: the `hold_all` docstring, SETUP's jog paragraph and the menu keys, pinned in `test_fw3_round8_docs.py`; round 7's two `tk_wiring` pins follow the new lines. Tests: `test_fw3_round8_jog_hold.py` (`TestAShortHoldAllOwesItsZeros`, the reviewers' `test_s7_1`, and a real-time board model whose short Hold All ends with `FLKL` 0), `test_fw3_round8_sdk.py::TestTheHoldSaysWhetherItWentOut`, `test_fw3_round8_menu.py::TestALostSpaceH`, `test_gui_calibration.py::TestAShortHoldAll`. 11 mutants, 11 killed, round 7's J9 and close's second H among them |
| 2 (S7-3 medium) | A failed owed zero dropped the other owed joints | The owed loop sends every owed joint's zero, arms each one's 150 ms repeat in a `finally`, and re-raises the first error after the loop. Tests: `TestEveryOwedJointIsPaid` (the first raising still pays the second in the same call with both repeats armed; both raising propagates the first) and the reviewers' `test_s7_3`. 8 mutants, 8 killed, round 7's J2, J3, O37 and J6 among them |
| 3 (S7-2 medium, a regression) | A press in the same tick period as an H went out on stale frames | `on_press` refuses whenever `_check_automatic_ends()` returned "stale" or the frames are not fresh, whatever the check returned ("hold" is checked before freshness). With fresh frames a press after an H is a new intent and goes out, as before. Tests: `TestAPressAfterAnHWhileStale` (refused with nothing sent and nothing owed; kept on fresh frames; the SDK's real automatic hold) and the reviewers' `test_s7_2`. 4 mutants, 4 killed, round 7's X19 (= J11) and J4d among them |
| 4 (S7-4 medium, a regression) | An exception inside connect()'s wait left the automatic hold off for good | `connect()` restores `_connect_ready` in a `try`/`finally` that runs from just after the flag is cleared to the return, so a `KeyboardInterrupt` or any exception inside the wait, or an abandon, leaves it True. The explicit `= True` after the first post-wait frame (before connect's `H`) stays. The `__init__` comment says so. Tests: `TestTheReadyFlagOnEveryExit` (a KeyboardInterrupt and an Exception in the 5 s pause, an Exception in a later 0.02 s frame-wait pause; each time a later run's START and MOVE draw `~\nH\n`). 2 mutants, 2 killed |
| 5 (M7-1, M7-3, M7-4 = T7-1, M7-5, M7-6, T7-2, T7-3 = spec S7-3; T7-4, T7-5, spec S7-4) | Tests the review asked for | Tests only, no behaviour change; each new test passes on a copy of 4092fc0a. M7-1: `test_the_epoch_moves_inside_the_write_lock` (O3). M7-3: `TestItemOnesBookkeeping` (O6/N37, N38, O25). M7-4 and T7-1: `TestConnectsWaitDeterministically` (O10, O17, N18) on a synchronous boot port (`SyncBootPort`, `_sync_connect`: the clock moves only once the reader has handled every due line), and round 7's `test_start_and_move_during_the_wait_with_frames_flowing` rewritten on it, so R1 and "gate only while `front_frame_monotonic` is None" are killed. M7-5: `test_fw3_round8_cwt.py` (O15a to O15e; the session test needs zmq and runs with the stub). M7-6: `TestTheClosingWindowsEdges` (O26, N11) and, in `test_fw3_round8_menu.py`, N15 and O34 (k, v and 9). T7-2: `test_a_press_as_the_first_fresh_call_pays_the_owed_zero_first`. T7-3: `TestTheGuiKneeGuardReadsTheHipsState` (round 7 item 2's GUI call-site mutant `states=None`). T7-4: the closing-window tests feed lines with `_feed_settled`, which waits until `_on_cal_line` has returned for each, not a fixed sleep; with a `time.sleep(0.03)` first in `_automatic_hold` they still pass, and W1 is still killed. T7-5: round 7's stale-frame jog tests now assert what was owed and pending. Spec S7-4: round 7's held-key silent-menu test runs with the watchdog on and with no status. 21 mutants for 22 ids, 21 killed: O3, O6 and N37 (one mutant now that both paths share `_owe`), N38, O25, O10, O17, N18, O15a to O15e, N15, O34, O26, N11, T7-2's owed-zero stash, T7-3's `states=None`, R1, the `front_frame_monotonic` gate and W1 |
| 6 (S7-5 minor) | The automatic hold recorded "H sent" for an H that failed, and its comment said the next line retries | `_automatic_hold` records `UNREQUESTED_CAL_NOTICE` only after a whole write; a raised or short write, or a closed port, records `UNREQUESTED_CAL_FAILED_NOTICE` (`ERR HOST unrequested calibration, H failed (retried after 1 s)`), which starts with the same words so the GUI's red notice and every reader of the prefix still match. The 1 s re-arm stays: the retry comes at the run's first matching line more than `AUTO_HOLD_REARM_S` later. The comment and the `_write_hold` docstring say so. SETUP names both notices, pinned; round 6's pin on the "H sent" notice stays true. Tests: `TestTheAutomaticHoldsNotice` (raise and short: the failed notice and `~\nH\n` again only after 1 s; a whole H records only the sent notice; a closed port; the shared prefix). 3 mutants, 3 killed |
| 7 (spec S7-2 minor) | The docs still said the menu sends no jog frame while FRONT is silent | The `front_frames_fresh` docstring lists the menu's one whole zero frame among the writes that still go out. SETUP's connect bullet says "the menu sends only its one zero frame (below)". Both are pinned, with a test that the old clause is gone. Doc mutants, run on scratch copies through `FW3_ROUND8_DOCS_DIR`: each of the 17 round-8 pins removed in turn, the old clause put back, and the docstring without the menu's frame; 19, 19 killed |
| S-7 | DEFERRED: `decode_win32_keys` blocks on a lone prefix character | No change this round: the laptop checks `msvcrt.kbhit()` after a prefix first |

**A deviation in item 1.** The spec keeps the rest of the SPACE branch unchanged. Round 8 changes one more thing: a SPACE whose `H` came back short ends its pass with `continue`, so that pass sends no `C WDOG`. Otherwise the same pass would run `recheck_watchdog` (with the heartbeat beaten) while the jogged joint or Neutral is still live on the boards, which is S3-1's hazard. On the next pass the menu stops the live joint the usual way before anything else goes out: `K`, `V`, `0` and `9` send the stop frame first, and a silent FRONT gets the one zero frame. The menu's `cal_watch.stop()` and its hip-check arming come before the check and are unchanged.

**Readings.**
- Item 1: the GUI's early return on False leaves `_cal_awaiting_end` and the hip check as they were, as round 7 does after a raise: the boards got no `H`.
- Item 3: a press refused here owes nothing, since the `H` already ended the hold.
- Item 4: after the `finally`, O9 (no `= True` in `_abandon_connect`) stays redundant, as the review says.
- Item 5: the item-4 tests fail on 4092fc0a before they stop their SDK, and the reader threads they left kept calling `time.sleep`, which the menu tests patch to step their scripts. Every reader-based round-8 SDK test now stops its SDK at teardown, round 7's reader-side helpers keep the real sleep, and in `test_fw3_round7_sdk.py` every SDK made by `_connect` or `_sync_connect` is stopped at teardown too, so the 4092fc0a check fails only the tests for items 1 to 4 and 6, and R1 fails only its 5 tests.
- T7-4: with the `time.sleep(0.03)`, seven round-6 tests that still feed through `_feed_at`'s fixed 20 ms wait fail (`test_fw3_round6_sdk.py::TestUnrequestedCalibration`, five; `TestTheLiveRun`, one; `test_fw3_round6_hosts.py::TestRunLive`, one). The spec asked for the four item-7 tests and preferred a new helper, so `_feed_at` is unchanged.

**Not run here:** the Tk wiring on real tk (no tkinter on this desktop: the source pins and the fake-ttk tests under an import-only stub stand in; the laptop's tk 8.6 run covers the real bindings), the serial_sdk tests on real zmq (zmq is not installed here: they ran with a stub outside the repository), and the isaacsim-marked tests (no Isaac launch this round).

## 17. Host review 8 (HOST_REVIEW_8.md, on 683360fe) and what round 9 did

The host's review of round 8 did not accept it: two mediums from the review (S8-2 and M8-1) and one from the host's fact-check (C3). This round is host tools, tests and docs. `firmware/__main__.py` changed only for item 2 (the owed-`H` state, its refusal in `K`, `V`, `0` and `9` with its own once-per-press bookkeeping, one note constant, the SPACE comment, and one sentence in `send_jog_frame`'s docstring); `send_jog_frame`'s code and the jog path did not change. `firmware/krabby_mcu.py` changed in one docstring and two log strings, no code. **No firmware source, native test, hex, MANIFEST.md, Makefile, bench/ file, `firmware/gui/app.py`, `firmware/gui/stm_adapter.py`, `hal/server/jetson/krabby_mcusdk.py`, HOST_REVIEW_5.md, HOST_REVIEW_6.md or HOST_REVIEW_7.md changed.** `git rev-parse 683360fe:firmware/arduino HEAD:firmware/arduino` gives 980bf9d5 twice, and `tests/native` gives 0b6e1b15 twice. The wire gains no command. The mutants below were run in scratch copies of HEAD with the tkinter and zmq stubs outside the repository, and none was committed.

| Item | What | Done |
|---|---|---|
| 1 (S8-2 medium) | After a Hold All whose `H` raised or came back short, the owed zero's "150 ms repeat" went out 0 to 50 ms after it | The owed loop's `finally` arms each repeat at `self._clock() + self._repeat_zero_delay_s`, read after that joint's send returned or raised, as `_stop` does; the clock read before the loop is gone. The rest of the loop stays: every owed joint is paid in the same call, each repeat is armed even when its send raised, the first error is re-raised after the loop, and a joint pressed again before its repeat still cancels it. `_stop` and the owed loop are the only places that arm a repeat, and both read the clock after the send. Docs: SETUP's jog paragraph (a new sentence after round 8's whole "Every owed zero ..." sentence) and the module docstring, pinned. Tests: `test_fw3_round9_jog_hold.py`, (a) to (d) on the rig with a send that advances the fake clock 0.15 s as the SDK's resync pause does, and (e) round 8's board-model case copied with its assertions plus the gap (0.050 s on a copy of 683360fe and 0.150 to 0.151 s at HEAD, three runs each). 4 mutants, 4 killed (the list's 1 to 4; mutant 4 is also round 8's "repeat armed only when sent") |
| 2 (M8-1 medium, C3 medium, S8-1 minor; a host decision) | After a lost SPACE `H`, `K`'s `C WDOG`, `V`, `0`'s `T` (hips home) and `9`'s `C` could go out behind a live calibration run, and the two lines the spec kept on a False `H` (`cal_watch.stop()` and the hip-check arming) were unpinned | The menu has one more state, an `H` is owed. A SPACE whose `H` answers False sets it; a later SPACE whose `H` answers anything else (True, or None from the STM adapter) clears it; ESC and Ctrl-C still send `H` and quit. While it is set, `K`, `V`, `0` and `9` are refused with `HOLD_NOT_WHOLE_REFUSED_TEXT` (`Refused: the last Hold (H) did not go out whole. Press SPACE again first.`), printed once per press: its own bookkeeping (`h_owed_note_key`, reset when that key is released), not `refusal_note` or `neutral_note`. The refused pass sends what an idle pass sends (`send_jog_frame()` with no arguments) and debounces: with fresh frames and no jog key held, the whole zero frame, which stops a jogged joint and Neutral and aborts a run; while FRONT is silent, the one zero frame for a jogged joint or a live Neutral, and nothing for a run. No `C WDOG`, `V`, `T` or `C` goes out. Jog keys are not refused, and a jog key held with a refused key keeps its frame. `cal_watch.stop()` and the hip-check arming on a False `H` stay as round 8 has them; SPACE's own pass still ends with `continue`. Tests: `test_fw3_round9_menu.py`, (a) to (h) as the list words them (41 cases, plus a test that the note is a module constant), and in `test_fw3_round8_menu.py`'s `TestALostSpaceH` the `[k]`/`[v]` case changes both assertions (the whole zero frame first, then the note and no query or `V`) and the live-Neutral case its last; both are renamed, none is deleted. The list's 15 mutants, 15 killed, plus mutant 12's spec-literal form (the clears in an `else`, the pass falling through to the re-check) and M8-1(c), both killed; M8-1(b) survives, equivalent (below) |
| 3 (S8-1 minor, spec S8-1 minor) | SETUP and the SPACE comment said the `H` changed nothing on the boards and that the next pass stops what is driven first, and the logs and docstrings said no `H` reached the boards | SETUP's menu keys now say the `H` may not have reached the boards and the menu treats it as lost; that SPACE sends nothing more in its pass; the refusal and its note (round 9, item 2); the whole zero frame on fresh frames, the one zero frame or nothing while FRONT is silent; and the SDK's own `H` at a run's next progress line. The bullet's opening, up to "says so (`Hold (H) did not go out whole. Press SPACE again.`)", is kept. The SPACE comment says the same. `send_command_joints_hold`'s docstring, its error log, the automatic hold's short-write log and the `hold_all` docstring say "the H may not have reached the boards"; "no H was written" stays for the closed port only. Pinned in `test_fw3_round9_docs.py` (`FW3_ROUND9_DOCS_DIR` for doc mutants), with a test that "changed nothing on the boards" is gone from SETUP.md and `__main__.py`; round 8's pins "1 SPACE short" and "1 SPACE no query" are re-pointed at the new text and no other round-8 pin changed. Doc mutants through `FW3_ROUND9_DOCS_DIR`: each round-9 pin removed in turn, and eight old texts put back (SETUP's lost-H text; SETUP's jog paragraph without the new sentence; the old SPACE comment; the two old logs; the old hold docstring; the old `hold_all` docstring; the module docstring without the new sentence), all killed (counts in Readings). Round 8's doc-pin run on HEAD (its 17 pins, the two re-pointed ones included, and its two old-clause cases): 19, 19 killed |
| 4 (M8-2 minor, M8-3 minor) | Two unpinned lines: the closed-port re-arm, and where `on_press` checks freshness | Tests only. (a) `test_fw3_round9_sdk.py`: on a closed port, a START at t and a matching MOVE at t + 0.5 s leave `auto_hold_count` at 1 with one failed notice and nothing written. (b) `test_fw3_round9_jog_hold.py`: with `frames_fresh` scripted so `_check_automatic_ends` reads True and `on_press`'s own read False, `on_press("FRKL", 200)` returns False, nothing goes out and FLKL stays the active hold; the next tick ends it the stale way. 2 mutants, 2 killed: `self._last_auto_hold_at = None` in the closed-port branch, and the freshness test moved after the missed-release `_stop` |
| 5 (T8-1 minor) | The DONE's count of failures at the base was incomplete | The DONE gives the test set behind every count, and the base check runs all of HEAD's `tests/unit/firmware/*.py`, the doc tests included, on a copy of 683360fe, with the doc-pin failures reported apart (Readings) |
| S-7 | Still DEFERRED: `decode_win32_keys` blocks on a lone prefix character | No change this round, as HOST_REVIEW_8 says: the laptop checks `msvcrt.kbhit()` after a prefix first |

**Item 2, the host's decision.** Stopping comes first, and nothing but a stop goes out while the `H` is lost. The watch must stop on a False `H`, so that the next pass with fresh frames sends the whole zero frame that aborts a run. The SDK stops a run too: `_write_hold` ended the live run before the write and dropped the requested window after the short write, so the SDK answers the run's next progress line with its own `~\nH\n`.

**One path is slower than 683360fe, on purpose.** A run, a lost `H`, FRONT silent, every hall hip reading home, then `0`: at 683360fe the `T` went out behind the run, and the one zero frame followed on release. Now nothing goes out, as with no key; the run ends at the next SPACE, at ESC, or at the zero frame when frames return.

**M8-1(b) is equivalent.** The hip check armed only on a whole `H` cannot change what goes out: no `0` goes out until a whole `H`, and that `H` arms the check again. It survives, as expected, and no kill is required. M8-1(c), both lines gated, is killed by test (a), as mutant 11 is.

**§16's deviation, amended.** §16's sentence "`K`, `V`, `0` and `9` send the stop frame first" is replaced by item 2: while an `H` is owed they are refused, and their pass sends what an idle pass sends. The deviation itself stays (a SPACE whose `H` answers False ends its pass with `continue`, so that pass sends no `C WDOG`); the host accepted it, and mutant 12 and its spec-literal form are still killed.

**Readings corrected.** §16's reading of item 1, "the boards got no `H`", is not exact: a short write can still deliver the `H` byte (1 byte of `H\n`, or 3 of `~\nH\n`), and the firmware acts on a lone `H`. The `H` may not have reached the boards, and the GUI and the menu treat it as lost. HOST_REVIEW_7.md's "since the H changed nothing on the boards" (its line 101) was the host's own wording; that file stays byte-identical, and this section records the correction.

**Readings.**
- Item 1: at 683360fe tests (a), (b), (c) and (e) fail and (d) passes, as the list says. Item 4's two tests pass at 683360fe: they pin lines that are already there.
- Item 2: the refusal is `refuse_while_h_owed(key)`, a helper defined just before the loop. It prints the note when `h_owed_note_key` is not that key, calls `send_jog_frame()` and debounces. Each pass resets `h_owed_note_key` at its top once that key is no longer held, so a key held over several passes prints once, and a key released and pressed again, or another refused key, prints again. Of the 42 tests in `test_fw3_round9_menu.py`, 35 fail at 683360fe and 7 pass there, the ones the list says pass: (a), (d) twice, (e), (f) with no key twice and (g) with no key. Round 8's three changed `TestALostSpaceH` cases fail there too.
- Mutation: round 8's item 1 mutants on `hold_all` (five) and on the SPACE branch (two: a False `H` treated as whole, and no note), and its item 2 mutants on the owed loop (seven, plus the one that is item 1's mutant 4), re-expressed where the text moved, are all killed. Mutant 13 is killed only by (f)'s five Neutral cases, as the list says. The 38 code mutants ran on 19 test files with both stubs: `test_fw3_round{6,7,8,9}_jog_hold.py`, `test_fw3_round{6,7,8,9}_sdk.py`, `test_fw3_round7_item9.py`, `test_fw3_round6_hosts.py`, `test_fw3_round7_menu_silent.py`, `test_fw3_round{8,9}_menu.py`, `test_main_menu_calibration.py`, `test_gui_calibration.py`, `test_fw3_round7_tk_wiring.py`, `test_fw3_round7_knee_guard.py`, `test_fw3_round8_cwt.py` and `tests/integration/firmware/test_fw3_round7_serial_sdk.py`. The unmutated copy gives 698 passed and the 12 `TestCalibrateDialog*` tk-stub errors, and a mutant counts as killed only on a failure outside those 12.
- Doc mutants: the 24 round-9 pins removed in turn (16 for items 1 and 3, 8 for this section) and the eight old texts put back, 32, 32 killed.
- Item 5's base check: all of HEAD's `tests/unit/firmware/*.py` on a slim copy of 683360fe (no `parkour/` or `hardware/`), with both stubs, gives 73 failed, 2497 passed and 12 errors. 29 of the 73 are doc pins: round 8's two re-pointed pins and 27 in `test_fw3_round9_docs.py`. 42 are item 1 and 2 tests: 4 in `test_fw3_round9_jog_hold.py`, 35 in `test_fw3_round9_menu.py` and round 8's 3 changed `TestALostSpaceH` cases. The last 2 are `test_cam_hip_slave.py`, which imports from `parkour/`; the slim copy leaves that out, they fail there with 683360fe's own tests too, and they pass in the checkout. The 12 errors are the `TestCalibrateDialog*` tk-stub errors, the same at 8593ccd0, 683360fe and HEAD.

**Not run here:** the Tk wiring on real tk (no tkinter on this desktop: the source pins and the fake-ttk tests under an import-only stub stand in), the serial_sdk tests on real zmq (zmq is not installed here: they ran with a stub outside the repository), and the isaacsim-marked tests (no Isaac launch this round).

## 18. Host review 9 (HOST_REVIEW_9.md, on 526467ff) and what round 10 did

The host's review of round 9 did not accept it, on five medium test gaps (M9-1 to M9-5); the host's check of its list found more of the same kind (item 9, and two more Ctrl-C cases in item 4). The review found no behaviour defect at any severity, and round 9's product code holds. **Round 10 adds tests and changes one docstring word; it changes no behaviour.** `git diff 526467ff HEAD` outside `tests/` and the two fix-round files is the one docstring line in `firmware/gui/jog_hold.py`; inside `tests/` it is the two new files and the one re-pointed pin line in `test_fw3_round9_docs.py`. `firmware/__main__.py`, `firmware/krabby_mcu.py`, `firmware/SETUP.md`, `firmware/gui/app.py`, `firmware/gui/stm_adapter.py`, `hal/server/jetson/krabby_mcusdk.py`, `firmware/arduino` (980bf9d5), `tests/native` (0b6e1b15), the hexes, MANIFEST.md, `firmware/Makefile`, `bench/`, HOST_REVIEW_5.md to HOST_REVIEW_8.md and every other test file are byte-identical to 526467ff. No test pins this section. The mutants were run in scratch copies of HEAD with the tkinter and zmq stubs outside the repository, and none was committed.

| Item | What | Done |
|---|---|---|
| 1 (M9-1 medium) | No test drove two lost SPACE `H` in a row | `test_fw3_round10_menu.py::test_1_two_lost_space_h_in_a_row`, per key: SPACE (False), release, SPACE (False), release, the key held to the end; `NOT_WHOLE` twice, the note once, nothing sent after the second `H`. H1 (a False SPACE toggles the state) killed by the four cases |
| 2 (M9-2 medium) | No test held a jog key together with a refused key | `test_2a_...` (idle: `q` with the key; the note once, none of the four old refusal texts, the first event after the `H` is the jog frame with FLKL at `JOG_PWM`, nothing sent) and `test_2b_...` (a run, then `a` with the key, FLHL at 0.80 so the knee guard zeroes the frame; the note once, the whole zero frame first, nothing sent), per key. H2, H3, H4 and H5 (each key's refusal skipped while a jog key is held), H6 (`K`'s refusal after its run-or-jog refusal) and H7 (`9`'s refusal after its jog-key check) killed, each by (a) and (b) for its key |
| 3 (M9-3 medium) | Every round-9 case had the hips home, so the hip check always allowed | `test_3_zero_after_a_run_with_the_hips_not_home`: the fake's default joints, a run, a lost `H`, then `0`; the note once, "a hip may still be out" not printed, the whole zero frame first, nothing sent. H8 (`0`'s refusal after the hip check) killed by this test, and by item 2's two `0` cases |
| 4 (M9-4 medium; older than round 9) | No menu test raised KeyboardInterrupt, so Ctrl-C's `H` was unpinned | `test_4_ctrl_c_sends_h_then_closes`, four runs (a whole or a lost SPACE, FRONT fresh or silent at Ctrl-C), with the fake's `close()` recorded as an event: `main()` returns, exactly two `H` (SPACE's, Ctrl-C's), the last two events Ctrl-C's `H` then `close`, `close()` once. H25 (`except KeyboardInterrupt: pass`) and X4 (the `H` after `close()`) killed in all four runs, H14 (no `H` while owed) in both lost runs, X5 (no `H` while FRONT is silent) in both silent runs |
| 5 (M9-5 medium) | Nothing pressed a refused key after a jog | `test_5_a_jog_key_does_not_clear_it`, per key: SPACE (False), `q` one pass, released one pass, the key held to the end; the jog frame first, the note once, nothing sent. H27 (a held jog key clears the state) killed by the four cases, and by item 2's eight |
| 6 (M9-6 minor) | Round 9's (b) and (c) slowed only the first owed send | `test_fw3_round10_jog_hold.py::test_6_each_owed_joint_repeats_after_its_own_zero`: round 9's `_two_owed`, each of the first two owed sends slowed 0.15 s; the paying call sends `FLHL 0`, `FLKL 0`, `FLHL 0`, and over the run each joint gets exactly one repeat 0.15 to 0.20 s after its own zero (both 0.150 s here). J1 (the first joint's clock read reused) and J2 (one clock read after the whole loop) killed by this test |
| 7 (H-1 minor, the host's) | `hold_all`'s docstring said "the firmware keeps the last J" after "the H may not have reached the boards" | `jog_hold.py:155` now says "may keep", as the SDK's `send_command_joints_hold` docstring does; the line is 92 characters, one past the file's longest before, and stays one line. Round 9's pin "3 hold_all docstring" follows it. `jog_hold.py:16` and `krabby_mcu.py:1287` stay: they describe a hold that ended on stale frames, where no `H` went out. Doc mutant ("keeps" put back): killed by that pin |
| 8 (spec S9-1 = tests T9-1 minor) | Round 9's DONE split the +76 as `_menu.py` 43 and `_docs.py` 26 | pytest collects `test_fw3_round9_jog_hold.py` 6, `_menu.py` 42, `_sdk.py` 1 and `_docs.py` 27 (76); the round-10 DONE gives this split and every count with its test set |
| 9 (medium by the review's standard; the host's) | Every case pressed SPACE alone with FRONT fresh | `test_9a_...` (an `H` lost while FRONT is silent is owed), `test_9b_...` (a whole `H` while FRONT is silent goes out and clears it: three `H`, exactly one sent event after the second, the key's own) and `test_9c_...` (SPACE held with a refused key still sends its `H`, and the key is not refused), per key. X1 (a lost `H` during silence owes nothing) killed by (a) for every key; Y2 (no `H` during silence while owed) and Y3 (a whole `H` during silence does not clear) by (b) for every key; X3 (refusals hoisted above SPACE) by (c) for every key, and X2 (SPACE loses to `K` while owed) by (c) for `K` |
| S-7 | Deferred, as in §16 and §17: `decode_win32_keys` blocks on a lone prefix character | No change, as round 9's "Not this round" and HOST_REVIEW_9 say |

**The equivalent mutants.** H13 (ESC also sets `h_owed`: ESC quits at once), H15 (the helper calls `send_jog_frame(stop_neutral=True)`), H18 (the note printed after the frame) and M8-1(b) (the hip check armed only on a whole `H`) are equivalent or unobservable, and get no test.

**Not this round.**
- M9-7 (minor): a second refused key pressed while the first is still held prints the note again only once the first is released (H33 survives). The note count with overlapping keys is a judgment call at HEAD too (hold `V`, add `K`, release `K` with `V` still held: the note prints three times), so a test would pin an arbitrary number. No change.
- A refused key held across a second lost SPACE (minor, the host's): the note is not printed again, since the key was never released, and a mutant that resets the note key on every SPACE (X9) prints it twice and survives. It is cosmetic: the key is refused either way and the frames are the same. No change.
- Safety S9-1 (refuted): a clock that raises in the owed loop's `finally` would lose the joints not yet reached, but the GUI's clock is `time.monotonic`, which does not raise, and the loop has the shape HOST_REVIEW_8 item 1 prescribed, as `_stop` has. No change.
- Everything under round 9's "Not this round" stays there, S-7 included.

**How round 10 is accepted** (HOST_REVIEW_9): the gates match; `git diff 526467ff HEAD` outside `tests/` and the two fix-round files is the one docstring line, and inside `tests/` the two new files and the one pin line; each mutant gate 6 lists is killed by the test its item names, and item 7's doc mutant fails the pin; the new tests pass on 526467ff; and a tests-lens review finds every Expect line of each item asserted by that item's test, for every key and run the item names. A new survivor found then on unchanged product code goes on a list for later, not into a round 11, unless it shows a behaviour defect.

**Readings.**
- Gate 6: the 20 named mutants (H1 to H8, H14, H25, H27, J1 and J2 exactly as the host's `mutate_host3.py` defines them; X1 to X5, Y2 and Y3 as its `extra.py` does) were each run against all of `tests/unit/firmware` and `tests/integration/firmware` with both stubs, in a slim copy of HEAD (no `parkour/` or `hardware/`). The unmutated copy gives 2 failed, 2631 passed, 113 skipped and 12 errors: the 2 are `test_cam_hip_slave.py`'s, which import from `parkour/`, and the 12 are the `TestCalibrateDialog*` tk-stub errors. Every mutant is killed, every failure it adds is a round-10 test, and each fails the test its item names; no older test fails under any of them, as the review found.
- The new tests on a copy of 526467ff (HEAD's two new files and its `test_fw3_round9_docs.py`, both stubs): 60 passed and 1 failed, the failure being item 7's re-pointed pin; all 34 new tests pass there.
- Gates at d26a2528 (masked, offline, native first): native 50/50; `tests/unit/firmware` 2263 passed (2229 + 34), 3 skipped, 2 errors; `tests/unit/` 225 failed, 5917 passed, 142 skipped, 593 errors, the 818-line failure set identical to 526467ff's; `tests/integration/firmware` 28 passed, 108 skipped, 4 errors. With the tk stub, `test_gui_calibration.py` and `test_battery_telemetry.py` give 262 passed and the same 12 `TestCalibrateDialog*` errors; all of `tests/unit/firmware` with both stubs gives 2604 passed (2570 + 34) and those 12 errors. With the zmq stub, `test_fw3_round7_serial_sdk.py`, the round-8 files and the round-9 files give 1, 76 and 76 passed, and the two round-10 files 34. The baselines at 526467ff, run before the first edit, match HOST_REVIEW_9's table.
