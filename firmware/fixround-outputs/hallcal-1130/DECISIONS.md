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

Four runs bound the typical maximum, not the tail. The single 0.41 s event shows the tail goes past it, so the margins below use 0.41 s and say how much headroom is left beyond it.

**Margin with the keep-alive** (`C KA` every 0.1 s from its own thread; SDK `start_keepalive`):

| Board | Longest silence it can see | Margin to 750 ms | Margin to 1000 ms |
|---|---|---|---|
| FRONT | 0.1 s period + 1 FRONT loop pass (≤ about 60 ms) = 0.16 s | 0.59 s | 0.84 s |
| LEFT / RIGHT | 0.16 s + the relay (≤ 1 FRONT pass, about 60 ms) + 1 follower pass (about 12 ms) + link (about 1 ms) = 0.23 s | 0.52 s | 0.77 s |

**Margin without the keep-alive** (a host streaming T at 10 Hz but batching like the laptop):

| Board | Longest silence | Margin to 750 ms | Margin to 1000 ms |
|---|---|---|---|
| FRONT | 0.41 + 0.06 = 0.47 s | 0.28 s | 0.53 s |
| LEFT / RIGHT | 0.47 + 0.06 + 0.012 = 0.54 s | 0.21 s | 0.46 s |

**V during motion can trip a follower.** FRONT answers V by blocking up to 2 × 300 ms in readVerLine and relays nothing meanwhile. A follower with a live joint then sees up to 0.6 s plus the host gap before it: 0.6 + 0.16 = 0.76 s with the keep-alive. So **no V while any joint is live or a calibration runs**. SETUP rule 8 and the SDK's comments say so. The menu refuses V during a run or while a jog key is held; it does not know about live T targets, so after Neutral the rule is the operator's. V does not feed the watchdog, so FRONT with a live joint can trip too if a V is the only line it gets for 750 ms. A follower that answers V at once (the normal case) costs FRONT only milliseconds.

**Stop latency** (worst case, from the host's last line to motors off):
- FRONT: 750 + one loop pass (≤ 60) + a pending partial line's 100 ms Stream timeout = **about 0.91 s** (1.16 s at 1000 ms).
- Follower: 750 + 12 + 100 = 0.86 s after the last relayed line, so **up to about 0.97 s** after the host's (1.22 s at 1000 ms).
- The three-board sim measures 750 ms at 10 ms loops (`test_follower_watchdog_keepalive_relay_and_trip`).

**A hung host.** `KrabbyMCUSDK.start_keepalive()` is gated on the host loop's heartbeat by default (`heartbeat_max_age_s` 0.5 s; `None`, a free-running thread, is the looser opt-out). The GUI and the menu beat it from their loops. The boards stop about 0.5 + 0.1 + 0.75 s after the host loop hangs. A free-running keep-alive thread would otherwise keep a held jog alive indefinitely.

**Safety analysis.**
- 750 ms leaves 0.2-0.6 s of margin and stops a dead host's motors within about 1 s. That is close to the firmware's own ERR STALL (about 1.0 s) and well inside the PLAN's "if any motor is still running after 2 s, cut main power".
- 1000 ms doubles the no-keep-alive margin (worth it only for a host that cannot run a keep-alive thread) and costs 0.25 s of stop latency.
- Recommendation: 750 ms, with every host running the keep-alive.

### D2. Watchdog during calibration (item 2)

| | Value | Select with |
|---|---|---|
| **Default** | **covered** (`cal=on`): a running pass arms the board | `KRABBY_HOST_WATCHDOG_COVERS_CALIBRATION` |
| Alternative | exempt (`cal=exempt`): a pass runs on without a host | `-DKRABBY_HOST_WATCHDOG_COVERS_CALIBRATION=0` |

- **Covered:** a host that dies, or a USB cable pulled during C, stops the run 0.75 s later (`CAL <ROLE> ABORTED W`, leader `CAL ROBOT FAIL <ROLE>: ABORTED W`). Homes are kept, and HOST-1 marks any hip left out past 560. The cost is that every host running C must send `C KA`. Old tools and the stand-net runner do not yet (section 4), and their C runs abort about 0.75 s in.
- **Exempt:** the run continues unattended until its own timeouts. That is up to 120 s per move, and the leader's 135 s follower-silence limit, with the hip possibly at 840 when the host is gone.
- Covered is the safer default.

### D3. Latch until H, and the robot stops as one (item 2; review round 1, F-1)

After a trip, T, nonzero jogs and C runs are refused until an H reaches that board. Each refusal prints a line (at most one per second per kind). `C KA` and `C WDOG` are accepted and print nothing extra.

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
- Hip T, hip jogs, knee curl jogs and a jog of 0 are allowed. They are the recovery.
- A plain H outside calibration marks nothing, so pose A stays drivable after the host's per-step H.
- C's own HipOut rule (no knee move while its hip is past 560) is unchanged.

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
| FL | 10 | 13-30, plus one 50 (11-25 session 2: the stale kept home that FAILed run 3) |
| RR | 5 | 2-21 |
| FR, RL, ML, MR | 25 | 0-4 |

The limit is `CAL_HALL_CURL_END_TOLERANCE_EDGES` = **40**, not 30 as the brief assumed.

| | Value | Select with |
|---|---|---|
| **Default** | **40** (unchanged): FL's worst valid end (30) has 10 of margin, RR's (21) has 19 | `KRABBY_KNEE_FINAL_CURL_TOLERANCE_EDGES` |
| Alternative A | 50: would have passed the 11-25 stale-home run, which was a real fault | `-DKRABBY_KNEE_FINAL_CURL_TOLERANCE_EDGES=50` |
| Alternative B | change the Stop end rule for knee curls | rejected: it turns the knees' clean by=stop ends into Stuck |

- Keep 40. A loosened limit would hide exactly the fault it caught.
- FL's 13-30 pattern (higher at PWM 128) points to a mechanical drag near FL's curl end since its mount change. That is for inspection, not firmware.

### D8. T ramp law and ERR STALL timing (item 8)

| | Law | Select with |
|---|---|---|
| **Default** | ramp paced by time: 5 PWM per 10 ms (0 → 150 in 0.3 s) at any loop rate. One pass catches up at most 6 steps (`ACTUATOR_RAMP_MAX_CATCHUP_STEPS`). A new target after idle restarts its ramp clock. The stall guard's clock runs only while PWM ≥ the drive floor (20), so a stuck joint trips ERR STALL **1.00-1.04 s after T at any loop rate** | constants in `actuator_constants.h` |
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
| `ACTUATOR_ENC_DRIVE_FLOOR_PWM` | 20 | unchanged |

The alternative is hallcal-1125's law (PWM = error, deadband 12, floor 20): a dead zone of about 20 counts, where corrections under about 20 never happen.

Before and after (plant: breakaway 40-59, coast min(17, 0.155·v) as measured, or a fixed 9 or 17):

| Case | hallcal-1125 | fw3 |
|---|---|---|
| Errors 8-59 in the air, final \|error\| (worst of 104 per breakaway) | 39 / 49 / 58 (none corrected) | 3.8 / 2.1 / 0.6, all within the hold band |
| No limit cycle, errors 8-300, 10 s, coast as measured | final error up to 30 | final error ≤ 2.9, 1 start, no reversal, quiet after 5 s |
| Same, fixed 17 coast (the runs' worst) | up to 30 | ≤ 13.9, ≤ 2 starts, ≤ 1 reversal, quiet |
| C6 sag 9 / 12 / 20 / 33 on a loaded held joint (needs PWM 100) | 9 and 12: target live, drive under the floor forever; 20 and 33: quiet stop | all: correction ≤ PWM 59, then the **quiet stop at 3.0 s**, home kept, no ERR STALL |

**Safety.**
- A correction can never enter the ERR STALL band, so it never clears a home.
- A loaded joint that will not move at 59 ends in the quiet stop (no line, target cleared, home kept).
- A T at the current position now stops a joint at once. Hosts should re-measure coast estimates (smaller now).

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

**Root fix (not possible in src):** drain the follower links during FRONT's blocking writes, or raise `SERIAL_RX_BUFFER_SIZE`. That needs an `arduino.ino` change or a Makefile (`-DSERIAL_RX_BUFFER_SIZE=512`) change; both are open (section 5).

### D11. LSM6DS3 support and the boot I2C scan (items 11, 12)

The IMU adapter now checks WHO_AM_I itself (the library's check has an `&&` bug):
- accepted chips: 0x6C LSM6DSO, 0x69 LSM6DS3, 0x6A LSM6DS3TR-C;
- temperature scale per chip: 256 LSB/°C for 0x6C and 0x6A, 16 for 0x69;
- an unknown chip prints `IMU: unknown id 0xNN at 0xNN, not used` and is not used.

Boot lines on FRONT (not ERR):
- `IMU: <chip> id 0x<id> at 0x<addr>`;
- `I2C scan: 0x6A <ok|-|timeout|skipped> 0x6B ... 0x3D ... 0x40 ... 0x41 ...`.

An LSM6DS3 gets a 100 ms turn-on delay before configuration. That value is from the datasheet and not verified on hardware (open, section 5).

### D12. A T line cut short (item 2, found by the sketch harness)

- The command ports' Stream timeout is now 100 ms (was 1000). A T whose read took the whole timeout may be cut short ("0.48" read as "0.4").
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
| S0.3 | knee 160 → 338-385, hip 539-620 | **accept**: a knee with its hip past 560 is refused only after a failed or aborted C, and C needs every hip ≤ 535 first |
| S0.5 | coordinated descent to hover, hips up to 668 (pad 0) | **accept** |
| Stage 1 touch | hips 691-713, window to 734 (pad 0) | **accept** |
| Stage 2a | FL from touch, press ≤ 1.5 in (+33 hip), cap 755 | **accept** |
| Stages 2-4 | six legs, every hip ≤ the 755 cap | **accept** |
| beyond the cap | any hip T past 760 | **refuse** with `ERR T refused <hip> (hip limit 760)`; that hip stops |
| 2.8 unload / return | the reverse moves, J or T, down to hip home and knee 25 | **accept** |
| 2.9 HOLD ALL | `\nH\n` × 3 | **accept**: all motors off, targets cleared, homes kept; the empty lines are ignored |
| 2.9 hip home lost | J pulses hip curl ≤ PWM 80, ≤ 0.3 s | **accept** (a hip jog is never HOST-1-refused). If the watchdog tripped first, the HOLD's H re-armed it |
| 2.9 knee home lost | hip retract by T or J; the knee never jogged | **accept** |
| 2.9 host crash / USB pulled | — | **watchdog**: motors off within about 0.91 s (FRONT) / 0.97 s (followers), better than the PLAN's 1-4 s leash. Recover as for a power loss (H, then T) |
| 2.9 power loss / restore | — | unchanged; a reset board's joints read home-lost (T refused `no position`) |
| Step 2 pose A | hip 591, knee 451 from the switch, knee T live | **accept** (`test_x1_hip_limit_refuses_past_760_and_passes_pose_a_and_the_plan`, `test_host1_aborted_sweep_locks_the_knee_until_its_hip_is_home`) |
| after a failed or aborted C with a hip past 560 | knee T or knee uncurl jog on that leg | **refuse** with the HOST-1 line, until the hip reads ≤ 560; hip T and hip jogs are accepted. Only legs the run was selected to run are marked |
| a `C` sent while standing (hips past 560, e.g. pose A) | — | **refuse** with C's HipOut line; nothing moves and **nothing is marked** (the host put the hip there), so the stand stays drivable (review F-7) |

## 3. Wire changes (summary; details in SETUP.md Feature 1 and krabby_mcu.py)

New lines and commands:
- `C KA` (keep-alive) and `C WDOG` (status).
- The `WDOG <ROLE> ...` line, at boot and on `C WDOG`.
- `ERR WDOG <ROLE> no host command for <ms> ms: motors off, homes kept; send H to re-arm`, `ERR WDOG <ROLE> stopped: T|jog refused, send H` and `ERR WDOG FRONT stopped: follower watchdog, motors off, homes kept; send H to re-arm`.
- `CAL ROBOT|<ROLE> ERROR watchdog stopped: send H first`.
- `ERR T refused (line cut short): send each line in one write`.
- `ERR T refused <names> (hip limit 760)`, and `ERR T|J refused <KNEE> (hip <HIP> left out at <x>: jog it home)`.
- `WARN T clamped <names> (to its limits)`.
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
3. **Stop behaviour and latency per board:** FRONT about 0.91 s, LEFT/RIGHT about 0.97 s after the host's last line. Motors off, targets cleared, homes kept, latched until H; any board's trip stops all three, and the latch is held on FRONT. Tests: `test_follower_watchdog_keepalive_relay_and_trip` (750 ms in the sim), `test_watchdog_trips_latches_and_rearms_on_h`.

## 4. The stand-net runner with this firmware (read only, branch `stand-net-robot-runner`, not edited)

The runner sends no keep-alive yet. Its HoldTicker and NetTicker re-send every T at `1/net_hz` = 0.1 s (worst gap about 0.2-0.3 s), and those phases are safe. Phases that trip the 750 ms watchdog (each trip is an `ERR` line, so the runner aborts):

| Phase | Why it trips |
|---|---|
| `seek` / C SEEK (`runner.py:812-844`) | one C line, then up to 900 s of silence while the run is live (D2 covers calibration) |
| the menu idle after any armed step (`steps.py:45`, `runner.py:193-237`) | the 12 Neutral/step targets stay live and nothing refreshes them |
| B2 (`steps.py:253-282`) | `ticker=None` then an operator `confirm` with no H |
| C1 loaded step (`steps.py:751-794`) | one single-joint T, then `wait(3.0)` |
| D1 (`steps.py:827-836`) | the flex `confirm` after `ticker=None` with 12 live targets (and D1 → D2 → D3 then cannot complete, since each trip clears `proc_pass`) |
| `jog_back` when homes are stale (`runner.py:992-1018`) | one J line, refreshed for up to 6 s |
| B4 and the D2 shadow (300 s of no sends) | trip only if targets are live at entry; depends |

Safe phases:
- connect/version (V is sent only before any T);
- Neutral during its settle;
- fixed/run, B3, B5 (it sends H before the inclinometer prompts);
- C1 pose and push (a gap of about 0.5-0.6 s);
- shutdown.

**Worst-case stop latency for the runner** is the same as any host: about 0.91 s on FRONT and 0.97 s on a follower after its last line.

**Where the runner's keep-alive should go** (its own note, read only):
- a third write helper in `link.py`, beside `_write_stop` and `_send_motion`, gated on `armed or cal_running` (C SEEK runs disarmed);
- fed only while the runner's main loop is alive (a heartbeat on `last_service_t`);
- started after `arm()`'s post-H watch, stopped on H, `emergency_h`, `close()` and the first `ERR WDOG`.
- Its `config.py:34-35` pins `hallcal-1125` / `6cb51640` and needs the new version and the commit prefix.

## 5. Open decisions (owner / follow-up)

1. **D1-D9 defaults** above. Each has a compile-time alternative; nothing needs a decision before flashing unless the owner prefers an alternative.
2. **Runner keep-alive** (section 4): the stand-net runner needs a `C KA` sender (or a `cal=exempt` build plus no idle targets) before it can run on fw3. The runner is another job's code and was not edited.
3. **Relay overflow root fix (item 10):** draining the follower links during FRONT's blocking writes, or a 512-B receive ring (`-DSERIAL_RX_BUFFER_SIZE=512` in the Makefile's build flags), needs an `arduino.ino` or Makefile change. Not done (the sketch is frozen for this job).
4. **The sketch harness stubs the `C PWR_SENSE` tail** of `handleCalibrationCommand`. That bench-only power calibration was untouched by fw3, and its final `if` has a false branch no parsed command can take, so it cannot be held at the sketch gate's 100 %. Everything before it, and the whole dispatch block, is exercised natively.
5. **LSM6DS3 turn-on delay** (100 ms, datasheet) and the chip's register map: verified only against the fakes, not on hardware.
6. **FL's final-curl drag** (D7): 13-30 short, against 0-4 on the other knees except RR (2-21). This is a mechanical inspection item.
7. **V while live**: the firmware cannot stop FRONT's 0.6 s V wait (it is in the frozen sketch). The rule lives in the hosts.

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
- the free-RAM gate does not see heap objects (the six `LinearActuator`s and the `ActuatorManager` are allocated with `new`). fw3 adds about 7 B per actuator and about 40 B to the manager on the heap.
