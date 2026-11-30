#pragma once

#include <stdint.h>

#include "actuator_constants.h"

// Actuator auto-calibration tuning (C [SEEK|SWEEP] [pwm]). The per-board pass
// logic lives in leg_calibration.h and the leader's robot sequencing in
// robot_calibration.h. Every millisecond value is uint32_t: int is 16-bit on AVR.

// Calibration PWM magnitude: default and the accepted range for C <pwm>.
// 128 (the owner's choice, 2026-11-24): at 80 the FRKL knee could not break
// free of its curl end (nor at 100), FLKL and FRKL uncurls stalled short of
// their switch, and the FR knee's curl end showed only an 11% current rise. At
// 120 and 150 every end of the front legs showed its current signature.
// CAL_PWM_MIN 110 (owner decision F4, 2026-11-24): PWM 80 stalls mid-stroke
// with no current signature on today's supply (FLHL 229 edges short of its
// curl switch, clearance-FL-173941), and below about 110 drives may never
// reach arming speed.
static constexpr int CAL_DEFAULT_PWM = 128;
static constexpr int CAL_PWM_MIN = 110;
static constexpr int CAL_PWM_MAX = 150;

// Soft start: the magnitude climbs from 0 by this step every interval, never
// past the requested calibration PWM.
static constexpr int CAL_PWM_RAMP_STEP = 5;
static constexpr uint32_t CAL_PWM_RAMP_INTERVAL_MS = 20;

// Windowed end of travel (proven Pot joints, builds without quadrature halls,
// and the verification nudge's drive): after the ramp completes and the grace
// period passes, each window must advance the joint in the move's direction: a
// proven pot (smoothed reading, avgPot) by at least CAL_STALL_MIN_PROGRESS
// counts, a hall joint by at least CAL_HALL_STALL_MIN_EDGES edges. The first
// window that does not marks the end of travel. Hall joints on quadrature
// builds use the end detector below; its unarmed uncurl keeps the same
// CAL_START_GRACE_MS + CAL_STALL_WINDOW_MS break-free allowance.
static constexpr uint32_t CAL_START_GRACE_MS = 1500;
static constexpr uint32_t CAL_STALL_WINDOW_MS = 1000;
static constexpr int CAL_STALL_MIN_PROGRESS = 3;
// Motor stopped, sensors still updating, before the end reading is taken.
static constexpr uint32_t CAL_SETTLE_MS = 300;
// Hard per-move limit from move start: the move fails instead of driving on.
// The longest move measured at PWM 80 took 36 s (FLHL curling back from about
// 1000 edges, 2026-11-23), so 120 s leaves margin at the lowest PWM; moves at
// the default 128 are faster. It also ends a joint that creeps on forever
// (an edge at least every CAL_END_STUCK_STILL_MS keeps a drive alive).
static constexpr uint32_t CAL_MOVE_TIMEOUT_MS = 120000UL;
// Pot counts: an uncurl move that changes the pot by less than this fails the
// pass, and it is the travel at which a pot is told from a hall-B line.
static constexpr int CAL_MIN_TRAVEL_COUNTS = 30;
// A window with no motion cannot tell "already at the curl end" from "stalled",
// so a curl move only counts as reaching its curl end with evidence: it moved
// the pot at least CAL_MIN_TRAVEL_COUNTS, or it ended within this many counts of
// a known curl end (where this joint's curl end read earlier, or a measured
// stored limit on the curl side). A SWEEP move back to curl must also leave the
// uncurl end by
// CAL_MIN_TRAVEL_COUNTS and end within this many counts of the curl end read
// before the uncurl. Otherwise the pass fails before the partner joint moves.
static constexpr int CAL_CURL_END_TOLERANCE_COUNTS = 30;
// Longest follower reason the leader echoes into "CAL ROBOT FAIL <role>: ...",
// so that line stays under ~100 characters ("CAL ROBOT FAIL RIGHT: " is 22)
// even when a follower line arrives corrupted. Every reason the firmware itself
// prints fits (LegCalibration::printFailureReason).
static constexpr uint8_t CAL_ROBOT_REASON_MAX_CHARS = 78;
// Leader watchdog: longest silence from a calibrating follower's CAL lines.
static constexpr uint32_t CAL_FOLLOWER_SILENCE_MS = CAL_MOVE_TIMEOUT_MS + 15000UL;

// Curl direction, confirmed on the robot and identical on all six legs:
// +PWM extends a rod and -PWM retracts it. A hip curls by retracting, a knee
// by extending.
static constexpr int CAL_HIP_CURL_PWM_SIGN = -1;
static constexpr int CAL_KNEE_CURL_PWM_SIGN = +1;

// Hall encoder joints (quadrature builds). A joint is a hall when it counts at
// least CAL_HALL_DETECT_EDGES edges in the driven direction; the same number
// against the drive fails the move. Edges are x2 counts (both edges of A).
// The largest count change seen without motion is 6 (boot artifact 1, relaxation
// 1-3, coast at PWM 80 of 0-2, measured 2026-11-23), so 12 is twice it. Rest noise: 0 in ~301k frames.
static constexpr int CAL_HALL_DETECT_EDGES = 12;
// A curl that drove this many edges and then stalled is accepted as reaching its
// curl end (an obstacle looks the same after a boot).
static constexpr int CAL_HALL_CURL_EVIDENCE_EDGES = 12;
// Least progress per window: PWM 80 mid-stroke is 42-65 edges/s, PWM 40-50
// about 20/s (2026-11-23).
static constexpr int CAL_HALL_STALL_MIN_EDGES = 3;
// A curl may end this many edges short of a curl end proven this boot (one-sided:
// deeper is accepted). The knee end is compliant: a PWM 200 curl parks a knee
// about 17 edges deeper than a PWM 80 curl reaches, and the PWM 80 end itself
// varies 3-24 edges with the approach (FLKL, 2026-11-23).
static constexpr int CAL_HALL_CURL_END_TOLERANCE_EDGES = 40;
// Stroke bounds in edges: a knee's measured stroke must fall inside them, and the
// minimum is also the least a knee uncurl, or any SWEEP curl back, must travel.
// PROVISIONAL: one knee measured (FLKL, full stroke 776 edges with its hip
// curled, 2026-11-23): about 0.6 x and 2 x that stroke. A hall hip's stroke is
// not measured by calibration on a solid stand: it is CAL_HIP_STROKE_EDGES.
static constexpr int CAL_HALL_MIN_STROKE_EDGES = 450;
static constexpr int CAL_HALL_MAX_STROKE_EDGES = 1500;
// Table-safe SWEEP of a hall leg (fix round 2026-11-24, from the FL leg's
// measured geometry: firmware/fixround-inputs/2026-11-24, table-safe-schedule):
// with its hip proven curled (0) the knee curls to its stop, uncurls to its
// switch (about 785 out) and parks CAL_KNEE_PARK_EDGES out of its curl stop
// (the knee frame is [-S, 0], so it parks at -264), inside
// [CAL_KNEE_PARK_BAND_MIN_EDGES, CAL_KNEE_PARK_BAND_MAX_EDGES] out. With the
// knee held there the hip sweeps by count to CAL_HIP_SWEEP_EDGES and comes
// back to its curl switch, which must read within
// CAL_HIP_REHOME_TOLERANCE_EDGES of 0 (else lost counts); the knee moves again
// only once its hip is home. Any end of the hip sweep before its target is an
// obstacle: the hip retracts to its curl switch and the pass fails, with no
// retry. The model's worst case allows 864; a robot check at 866 put the toe
// about 5 in from the table side against about 8 in modelled, so 840 keeps
// margin. With the knee curled the tibia meets the body at 941-1003, and no
// knee setting keeps the leg clear of the belly, a solid table and the floor at
// the hip's extend switch: calibration never seeks it on a solid stand.
// PROVISIONAL: only FL is modelled; every leg uses FL's values (flagged per leg
// in the PARK and JOINT lines).
static constexpr int CAL_KNEE_PARK_EDGES = 264;
static constexpr int CAL_KNEE_PARK_BAND_MIN_EDGES = 244;
static constexpr int CAL_KNEE_PARK_BAND_MAX_EDGES = 280;
// The knee parks in its switch frame (host F1 design, 2026-11-25). The numbers
// above are at FL's stroke CAL_KNEE_STROKE_EDGES (785, its curl stop to its
// switch); the schedule's knee model counts from the switch (KNEE_SWITCH =
// 785: the k1 angles were jogged where the switch read exactly 785). The
// uncurl switch repeats within 0-1 count in a boot (FL 781/781 and 790/790, FR
// 789/789), while the curl stop moves by up to about 24 counts with PWM and
// approach. So the knee parks CAL_KNEE_SWITCH_PARK_EDGES toward curl from the
// switch its own uncurl proved this run (a raw count: no home is involved),
// and must stay inside [CAL_KNEE_SWITCH_BAND_MIN_EDGES,
// CAL_KNEE_SWITCH_BAND_MAX_EDGES] of it, at its park and on every loop of the
// hip sweep: at a 785 stroke exactly -264 in [-280, -244].
static constexpr int CAL_KNEE_STROKE_EDGES = 785;
static constexpr int CAL_KNEE_SWITCH_PARK_EDGES = CAL_KNEE_STROKE_EDGES - CAL_KNEE_PARK_EDGES;
static constexpr int CAL_KNEE_SWITCH_BAND_MIN_EDGES = CAL_KNEE_STROKE_EDGES - CAL_KNEE_PARK_BAND_MAX_EDGES;
static constexpr int CAL_KNEE_SWITCH_BAND_MAX_EDGES = CAL_KNEE_STROKE_EDGES - CAL_KNEE_PARK_BAND_MIN_EDGES;
// The knee's travel S (its home to its switch), checked at its uncurl, before
// its park. Silent while S - CAL_KNEE_SWITCH_PARK_EDGES lies in the home-frame
// band [CAL_KNEE_PARK_BAND_MIN_EDGES, CAL_KNEE_PARK_BAND_MAX_EDGES] (765..801):
// then the park is inside its band even if the stop frame were the true one.
// Outside that but within CAL_HALL_CURL_END_TOLERANCE_EDGES of 785 (745..764,
// 802..825) a WARN: the park is still right in the switch frame, but T and
// Neutral on that knee are off by 785 - S. Beyond that the pass fails before
// the park (the hip at its curl switch, the knee at its uncurl switch, nothing
// saved): a home that far off its stop is an obstacle or a bind at its curl
// end. FL's switch-ended travels: 778-789 stop to switch and 775-781 switch to
// stop at PWM 120-150 (2026-11-24); FR 788-789.
// PROVISIONAL: FL's values, used for every leg (flagged FL in its lines).
static constexpr int CAL_KNEE_TRAVEL_QUIET_MIN_EDGES = CAL_KNEE_SWITCH_PARK_EDGES + CAL_KNEE_PARK_BAND_MIN_EDGES;
static constexpr int CAL_KNEE_TRAVEL_QUIET_MAX_EDGES = CAL_KNEE_SWITCH_PARK_EDGES + CAL_KNEE_PARK_BAND_MAX_EDGES;
static constexpr int CAL_KNEE_TRAVEL_MIN_EDGES = CAL_KNEE_STROKE_EDGES - CAL_HALL_CURL_END_TOLERANCE_EDGES;
static constexpr int CAL_KNEE_TRAVEL_MAX_EDGES = CAL_KNEE_STROKE_EDGES + CAL_HALL_CURL_END_TOLERANCE_EDGES;
// fw3 item 3: per-leg knee travel (owner decision 3a/3b; DECISIONS.md).
// 3a (the default): each knee's quiet band is centred on its own nominal S, the
// stroke its last verified SWEEP saved in EEPROM (calibration data from a
// completed run, as today), or, with none saved, its leg's measured travel
// below (2026-11-28/30 runs: FL 777, FR 790, RL 797, ML 792, RR 812, MR 807),
// else FL's 785. The quiet band is nominal +- CAL_KNEE_TRAVEL_QUIET_HALF_EDGES.
// The FAIL limits stay FL's absolute 745-825 (CAL_KNEE_TRAVEL_MIN/MAX_EDGES).
// 3b (alternative, compile-time): one wide quiet band, 765-815, for every leg.
#ifndef KRABBY_KNEE_TRAVEL_PER_LEG
#define KRABBY_KNEE_TRAVEL_PER_LEG 1
#endif
static constexpr int CAL_KNEE_TRAVEL_QUIET_HALF_EDGES = 12;
static constexpr int CAL_KNEE_TRAVEL_WIDE_QUIET_MIN_EDGES = 765;
static constexpr int CAL_KNEE_TRAVEL_WIDE_QUIET_MAX_EDGES = 815;
// A saved stroke is used as the nominal only inside the FAIL limits.
static constexpr int CAL_KNEE_TRAVEL_FL_NOMINAL_EDGES = 777;
static constexpr int CAL_KNEE_TRAVEL_FR_NOMINAL_EDGES = 790;
static constexpr int CAL_KNEE_TRAVEL_RL_NOMINAL_EDGES = 797;
static constexpr int CAL_KNEE_TRAVEL_ML_NOMINAL_EDGES = 792;
static constexpr int CAL_KNEE_TRAVEL_RR_NOMINAL_EDGES = 812;
static constexpr int CAL_KNEE_TRAVEL_MR_NOMINAL_EDGES = 807;
// fw3 F2 (owner decision): a travel outside the quiet band fails the pass at
// the knee's uncurl switch, before its park and before the hip sweep (stop and
// inspect: "travel <S> edges, outside <lo>-<hi>"). Alternative (looser,
// compile-time): 0, hallcal-1125's WARN that runs on into the park and sweep.
#ifndef KRABBY_KNEE_TRAVEL_WARN_FAILS
#define KRABBY_KNEE_TRAVEL_WARN_FAILS 1
#endif
// fw3 F3: the park stops this many edges short of its target, the knee's
// overshoot (loop latency x 130-160 edges/s plus 3-9 of coast) then settles it
// near the centre of its band instead of in its upper half (FRONT parks of
// 2026-11-28: 522-527 from the switch on a 521 target).
static constexpr int CAL_KNEE_PARK_STOP_SHORT_EDGES = 8;
// D5 (host review round 2): the geometry review's cleared window for the
// park is 224-304 edges out of the knee's home. A knee's park sits 513-521+
// edges in from its switch, so S - 513.. out of its home: past 304 for a
// travel S above about 817 (3a's quiet top for RR is 824). Such a knee parks
// further in, so that it stops at least S - 304 in from its switch.
static constexpr int CAL_KNEE_PARK_HOME_FRAME_MAX_EDGES = 304;
// fw3 item 6: how far a SWEEP's final knee curl (back from its park) may end
// short of its home. FL's ended 19-28 short (by=stop) at PWM 128-150 since its
// mount change. Default unchanged at CAL_HALL_CURL_END_TOLERANCE_EDGES (40);
// a looser value is a compile-time alternative (DECISIONS.md).
#ifndef KRABBY_KNEE_FINAL_CURL_TOLERANCE_EDGES
#define KRABBY_KNEE_FINAL_CURL_TOLERANCE_EDGES 40
#endif
static constexpr int CAL_KNEE_FINAL_CURL_TOLERANCE_EDGES = KRABBY_KNEE_FINAL_CURL_TOLERANCE_EDGES;
// fw3 item 10: a follower's status lines (CAL, SENS) go out only this long
// after its last telemetry line (ms), so they never share the leader's 256-B
// receive ring with it. Also when its telemetry has been quiet for longer than
// the stale limit.
static constexpr uint16_t CAL_FOLLOWER_LINE_WINDOW_START_MS = 15;
static constexpr uint16_t CAL_FOLLOWER_LINE_WINDOW_END_MS = 35;
static constexpr uint16_t CAL_FOLLOWER_LINE_STALE_TELEMETRY_MS = 120;
// fw3 item 10: a follower prints its pass's result line (PASS_DONE, FAIL or
// ABORTED) once more this long after the first, unless a new pass started:
// the leader advances on the first copy that arrives and ignores the rest.
static constexpr uint32_t CAL_RESULT_REPEAT_MS = 1000;
static constexpr int CAL_HIP_SWEEP_EDGES = 840;
static constexpr int CAL_HIP_REHOME_TOLERANCE_EDGES = 10;
// Up to this hip position any knee is clear of the body, the table and the
// floor (the schedule's stand envelope, worst case); beyond it the knee must
// stay parked, so a knee never moves while its hip is known to be further out.
static constexpr int CAL_HIP_ANY_KNEE_EDGES = 560;
// The hip's saved range is [0, CAL_HIP_STROKE_EDGES]: its curl switch to its
// extend switch, FL measured switch to switch 3 of 3 on 2026-11-24 (it matches
// the 203.2 mm label at 5.26 counts/mm). It is derived, not switch-verified:
// T stays ACTUATOR_ENC_HIP_EXTEND_INSET_EDGES short of it. An extend switch
// found more than CAL_HIP_EXTEND_SWITCH_TOLERANCE_EDGES short of (or past) it
// means lost counts.
static constexpr int CAL_HIP_STROKE_EDGES = 1069;
static constexpr int CAL_HIP_EXTEND_SWITCH_TOLERANCE_EDGES = 20;
// Optional "hollow stand" sweep (CAL_OPT_HOLLOW_STAND, off by default, a build
// opt-in only): the knee parks CAL_KNEE_HOLLOW_PARK_EDGES out (band
// CAL_KNEE_HOLLOW_BAND_MIN/MAX_EDGES) and the hip sweeps on to its extend
// switch, which the detector must find within the tolerance of
// CAL_HIP_STROKE_EDGES; that leg's range is then switch-verified. On a solid
// table this sweep drives the toe into the table's side: never on one.
static constexpr int CAL_KNEE_HOLLOW_PARK_EDGES = 192;
static constexpr int CAL_KNEE_HOLLOW_BAND_MIN_EDGES = 157;
static constexpr int CAL_KNEE_HOLLOW_BAND_MAX_EDGES = 232;
// The hollow-stand park in the switch frame (at a 785 stroke -192 in [-232, -157]).
static constexpr int CAL_KNEE_HOLLOW_SWITCH_PARK_EDGES = CAL_KNEE_STROKE_EDGES - CAL_KNEE_HOLLOW_PARK_EDGES;
static constexpr int CAL_KNEE_HOLLOW_SWITCH_BAND_MIN_EDGES = CAL_KNEE_STROKE_EDGES - CAL_KNEE_HOLLOW_BAND_MAX_EDGES;
static constexpr int CAL_KNEE_HOLLOW_SWITCH_BAND_MAX_EDGES = CAL_KNEE_STROKE_EDGES - CAL_KNEE_HOLLOW_BAND_MIN_EDGES;

// Verification nudge of a joint that shows no motion on its curl: out, then a
// full curl back. A hip nudge runs 24 edges or 2000 ms from nudge start (ramp
// included), whichever comes first. The knee nudge (CAL_OPT_KNEE_NUDGE, on by
// default) is bounded tighter. A pot nudge stops after CAL_POT_NUDGE_COUNTS.
// A knee with no hall feedback (hall A dead, cable off) is stopped only by the
// 1 s cap: a stored knee needs 0.36-0.77 s of drive to break free of its curl
// end (FLKL, 2026-11-23), so an earlier no-edge stop would also stop healthy
// knees, and a deadline at 0.9 s or later would save under 0.1 s of blind drive.
// At PWM 80 such a blind knee ended up to about 41 edges out. At the PWM 128
// nudge cap it is about twice that, measured 2026-11-24: FLKL driven out of its
// curl end at 128 had moved 72 edges 1.0 s after its drive started (with a
// 0.64 s ramp; the firmware ramps in 0.52 s), the FR knees ran about 120-130
// edges/s at 128, and a knee coasts 3-9 edges after its stop, so a blind knee
// that breaks free at once ends up to about 95 edges out (inside the 776-edge
// knee stroke) before it is curled back and fails NoFeedback. Its hip is not
// proven curled yet: the nudge is the one move allowed before that.
// A curled knee springs out 5-9 edges after its nudge stops: a 12-edge nudge
// ends about 18-21 edges out. The owner accepted that spring-out (2026-11-23).
// Those break-free times were measured at PWM 80 (2026-11-23); on 2026-11-24
// FRKL could not break free at 80 or 100, so the default is now 128 and a
// nudge below it may not break free in time: it then fails NoFeedback naming
// its PWM.
static constexpr int CAL_HIP_NUDGE_EDGES = 24;
static constexpr uint32_t CAL_HIP_NUDGE_MAX_MS = 2000;
static constexpr int CAL_KNEE_NUDGE_EDGES = 12;
static constexpr uint32_t CAL_KNEE_NUDGE_MAX_MS = 1000;
static constexpr int CAL_POT_NUDGE_COUNTS = 30;
// The knee nudge never ramps past this PWM, whatever the C pwm (less overshoot
// and coast past its 12 edges). Tied to the default: pinned at 80 it could not
// break FRKL free, nor at 100 (2026-11-24). The cost is the blind knee bound
// above (about 95 edges out at 128 against about 41 at 80); a lower cap (about
// 110) would shorten it, but a knee that cannot break free then fails
// NoFeedback. The owner's choice.
static constexpr int CAL_KNEE_NUDGE_MAX_PWM = CAL_DEFAULT_PWM;
// R4: the hip nudge never ramps past this PWM either (C 150 nudges at 128),
// and a hip nudge that has counted no edge (at most CAL_POT_DETECT_MAX_EDGES)
// CAL_HIP_NUDGE_BLIND_MS after it started stops there instead of driving on to
// CAL_HIP_NUDGE_MAX_MS: a blind hip (hall A dead) with its knee curled would
// otherwise drive out about 140 edges in 2 s at 128 (hips at 128 uncurl
// 134-144 edges in 2.0 s), toward where the curled tibia meets the body. A
// healthy hip counts its first edges within about 0.3 s and makes its 24 edges
// in about 0.6 s at 128 (clearance-FL-173941#14).
static constexpr int CAL_HIP_NUDGE_MAX_PWM = CAL_DEFAULT_PWM;
static constexpr uint32_t CAL_HIP_NUDGE_BLIND_MS = 1000;
// The curl back after a hall knee nudge is accepted when it stalls no more than
// CAL_HALL_CURL_END_TOLERANCE_EDGES short of where the knee rested before the
// nudge and moved at least this many edges toward curl: any motion beyond the
// 1-edge tolerance (CAL_POT_DETECT_MAX_EDGES), not CAL_HALL_DETECT_EDGES. A knee
// parked by a PWM 200 curl came back only 5 edges at PWM 80, stalling at the
// PWM 80 curl end; one parked at the PWM 80 end came back 14 (FLKL,
// 2026-11-23). A knee whose curl drive cannot move it at all is not accepted:
// it may be stuck mid-stroke (blocked toward curl), and accepting it would move
// its hip with the knee out. (A hall Return is a short drive of the end
// detector: unarmed, it ends Still, after at least as long as the nudge drove.)
// The cost, at PWM 80: a knee parked by a PWM 200 curl whose spring-out after
// the nudge is at the low end (5-6 edges) can come back 0-1 and fail "curled
// back only"; it is then at its calibration-speed curl end, so a second Curl
// only passes (at 128 that curl end is closer to the PWM 200 park). The hip
// return still needs CAL_HALL_DETECT_EDGES.
static constexpr int CAL_KNEE_RETURN_MIN_EDGES = 2;

// End detector (calibration_end_detector.h): hall joints on quadrature builds
// (every drive but the nudge out, while the joint is not proven Pot). Tuned on
// the 2026-11-24 front-leg traces (scripted jogs at PWM 80/120/150): a hip
// curl end and a knee uncurl end are the actuator's limit switch (the count
// stops dead and the current drops to the joint's switch-open level, 20-50%
// below running); the knee curl end is the leg's compliant stop (speed falls
// below 25% over 0.3-0.5 s while the current rises 30-80% at 120-150). Noise
// is +-3-5 counts frame to frame; running is only 2-8 counts above switch-open.
// Currents are tenths of an IS count (10 x avgIS), speeds edges per 200 ms.
static constexpr uint32_t CAL_END_SAMPLE_MS = 50;        // one sample: boxcar mean over it
static constexpr uint8_t CAL_END_RING = 24;              // samples kept (int16 edges, uint16 current)
static constexpr uint32_t CAL_END_LEARN_DELAY_MS = 200;  // after the ramp, before arming counts
static constexpr int CAL_END_RUN_MIN_EDGES = 4;          // per 200 ms (20 edges/s) is running
static constexpr uint8_t CAL_END_ARM_SAMPLES = 6;        // running samples in a row to arm (300 ms)
static constexpr int CAL_END_NORMAL_SPEED_PCT = 75;      // of vRef: the sample updates the references
static constexpr int CAL_END_IREF_STEP = 3;              // iRef moves at most this per sample
// Switch end (a retract, or a hip extend): the count still for 3 samples
// (150 ms); reference = median (and min) of the 20 samples (1 s) before the
// last forward edge, frozen per stop. It ends when the highest of the last 3
// currents is <= 88% of it (hips drop 20-40%), after a slow arrival (a joint
// crawling into its switch with its current raised: knee uncurls, hips curling
// back from deep, a hip slowing into its extend switch) also below the
// reference minimum and <= 90% of iRef, and in every case only with the
// switch-open signature (switchOpen, below). A switch opens below the running
// level; a motor stalled mid-stroke draws more: FRHL curling at 128 from the
// body stalled 878 edges short of its switch (2026-11-24) with its current
// wobbling 17-31 counts over a running level of 16, and three samples at 17
// were 68% of the reference and below its minimum, but above 90% of iRef and
// never flat at its floor.
static constexpr uint8_t CAL_END_SWITCH_STILL_SAMPLES = 3;
static constexpr uint8_t CAL_END_SWITCH_REF_SAMPLES = 20;
static constexpr int CAL_END_ARRIVE_FAST_PCT = 50;
static constexpr int CAL_END_SWITCH_FAST_PCT = 88;
// A slow arrival needs the same 88% drop (it was 70% before the switch-open
// signature existed: FLHL slows into its extend switch, then sits at 85% of
// its pre-stop current, flat at the switch-open level) plus the two guards
// below.
static constexpr int CAL_END_SWITCH_SLOW_PCT = 88;
static constexpr int CAL_END_SWITCH_SLOW_IREF_PCT = 90;
// Mechanical stop (extend): 3 samples in a row with the speed <= 25% of vRef
// and the median of the last 4 currents >= 125% of iRef.
static constexpr int CAL_END_STOP_SPEED_PCT = 25;
static constexpr int CAL_END_STOP_CURRENT_PCT = 125;
static constexpr uint8_t CAL_END_STOP_HOLD_SAMPLES = 3;
// Stuck mid-stroke (armed, no signature): fewer than CAL_HALL_STALL_MIN_EDGES
// edges over CAL_STALL_WINDOW_MS and no forward edge for this long (a knee
// crawling into its switch at 120 made an edge at least every ~0.3 s).
static constexpr uint32_t CAL_END_STUCK_STILL_MS = 400;
// Short curl drive: a curl that starts 50-130 edges from its end arms in the
// deceleration into it, so iRef and vRef are learned at the end and no later
// sample is normal running: its end never shows a signature against them. Such
// a stall ends Still (the plain stall) when the curl had fewer than this many
// normal-speed samples since arming (every 2026-11-24 curl end at PWM 120-150,
// replayed from each later start down to 14 edges, had at most 6; the FRKL
// curl at PWM 80 that ended stuck had 27, the slowly stalling FRHL above 7) ...
static constexpr uint8_t CAL_END_SHORT_NORMAL_SAMPLES = 12;
// ... and its last forward edge came fewer than this many samples after arming
// (at most 33 on those replays; the FRHL stall above ran 71). A retract whose
// median current is above iRef (a motor stalled mid-stroke) stays Stuck.
static constexpr uint8_t CAL_END_SHORT_RUN_SAMPLES = 40;
// Unarmed curl (a press at its end, a short return, a joint slower than
// CAL_END_RUN_MIN_EDGES per 200 ms): Still after fewer than
// CAL_HALL_STALL_MIN_EDGES edges in this window, not before the minimum drive
// time (a Return drives at least as long as its nudge did, and a Return whose
// nudge proved no motion, a blind one, CAL_STALL_WINDOW_MS longer). Pressing
// at an end thus takes about 1 s instead of about 3 s. Once the drive has made
// CAL_HALL_CURL_EVIDENCE_EDGES edges the window is CAL_STALL_WINDOW_MS: a slow
// joint (PWM 40-50 hips run 10-20 edges/s) pausing 0.5 s mid-stroke is not at
// its curl end, as it was not before the detector.
static constexpr uint32_t CAL_END_STILL_WINDOW_MS = 500;
static constexpr uint32_t CAL_END_STILL_MIN_DRIVE_MS = 1000;
// Switch-open signature (V1/R1, 2026-11-24 fix round). Once a limit switch
// opens the motor stops conducting and the current sits flat at the IS
// channel's offset: FL hip and knee 7-8 counts, FRHL 11, every switch end of
// the FL end test (clearance-FL-173941) and of fr-recover flat to within one
// count. The same channel reads that offset at the start of each drive, with
// EN high and the PWM still low (a running motor adds 2-9 counts, a stalled
// one more: FL at PWM 80 sat at 9-14 counts 229 edges short of its curl
// switch, FRHL at 128 at 17-31, 878 short). The floor is the lowest current of
// samples CAL_END_FLOOR_FIRST_SAMPLE (200-250 ms after EN went high: FL's
// channel reads its offset less a count until about 200 ms, FRHL's until about
// 150 ms) through the ramp, at least through CAL_END_FLOOR_LAST_MIN_SAMPLE; the
// PWM there is still about 50-60, so a stall's floor stays well under its
// current at full PWM.
// switchOpen: the last CAL_END_OPEN_SAMPLES currents at most
// CAL_END_OPEN_MARGIN_TENTHS above the floor (FRHL's IS reaches its 11 only
// about 150 ms after EN goes high, so its floor reads up to 1 count low) and
// within CAL_END_OPEN_FLAT_TENTHS of each other.
static constexpr uint8_t CAL_END_FLOOR_FIRST_SAMPLE = 4;
static constexpr uint8_t CAL_END_FLOOR_LAST_MIN_SAMPLE = 5;
static constexpr uint8_t CAL_END_OPEN_SAMPLES = 6;
static constexpr uint16_t CAL_END_OPEN_MARGIN_TENTHS = 15;
static constexpr uint16_t CAL_END_OPEN_FLAT_TENTHS = 10;
// An unarmed stall of a switch-end drive is judged once the count has been
// still this many samples: the current takes about 3 samples to fall to the
// switch-open level after the count stops, and switchOpen then looks at the
// CAL_END_OPEN_SAMPLES after it.
static constexpr uint8_t CAL_END_OPEN_SETTLE_SAMPLES = 9;
// An unarmed stall of a switch-end drive that does not show switchOpen yet is
// judged again on each later sample while its newest current is at the floor
// (within CAL_END_OPEN_MARGIN_TENTHS) or still falling, up to this many
// samples, before it is Stuck: a press at an open switch whose IS is still
// creeping up by a count is not a stall.
static constexpr uint8_t CAL_END_OPEN_WAIT_SAMPLES = 10;
// V3: on a switch-end drive Stuck needs CAL_END_SWITCH_STUCK_STILL_MS without
// a forward edge (CAL_END_STUCK_STILL_MS elsewhere), so the switch's drop and
// its switchOpen samples come first, and it waits on while the newest current
// is more than CAL_END_FALL_TENTHS below the higher of the two before it (a
// switch drop in progress: FLKL crawling into its switch at PWM 120 dropped
// 10, 8, 7 counts starting 0.41 s after its last edge, endcur-111808#10) or
// already sits within CAL_END_OPEN_MARGIN_TENTHS of the floor (the motor is
// not pressing: switchOpen is due), but no longer than
// CAL_END_STUCK_STILL_MAX_MS without a forward edge.
static constexpr uint32_t CAL_END_SWITCH_STUCK_STILL_MS = 600;
static constexpr uint16_t CAL_END_FALL_TENTHS = 5;
static constexpr uint32_t CAL_END_STUCK_STILL_MAX_MS = 1000;
// fw3 F1: an armed switch-end drive (a retract, a hip curl back, a hip
// extend) crawling is Stuck: this many samples in a row (3 s) at most
// CAL_END_CRAWL_MAX_EDGES per 200 ms (5 edges/s), still making a forward edge
// within the last stall window, not at the switch-open level. Before, a
// crawl of an edge every 0.6 s or faster ran to the 120 s move timeout. A
// slow but normal return never counts: FLHL's hard spot at PWM 150 ran 20-25
// edges/s with its current up 50-90 % for over 3 s and then reached its
// switch (clearance-FL-152754#5).
static constexpr uint8_t CAL_END_CRAWL_SAMPLES = 60;
static constexpr int CAL_END_CRAWL_MAX_EDGES = 1;
// fw3 item 4: after a switch end's drop, up to this many edges past the
// count where its stop reference froze are switch chatter (the actuator's limit
// switch bouncing: one sample spikes to 13-15 with a 1-count tick, RRKL and
// MRKL 2026-11-28), not forward progress: the stop keeps its reference.
static constexpr uint8_t CAL_END_CHATTER_EDGES = 2;
// ... and up to this many of the switch-open window's samples may spike.
static constexpr uint8_t CAL_END_CHATTER_SPIKES = 2;
// ... the drop must first show this many calm samples in a row, and a calm
// sample is at most this share of iRef (every switch end of 2026-11-28 read
// 35-59 %; a motor stalled mid-stroke conducts at or above its running level).
static constexpr uint8_t CAL_END_CHATTER_DROP_SAMPLES = 3;
static constexpr int CAL_END_CHATTER_CALM_IREF_PCT = 65;
// V3: the arrival speed of a switch stop is the fastest of the speeds at the
// last forward edge and this many samples before it (FLHL curling into its
// switch at 120 turned slow when its last edge came one sample late,
// endcur-111808#17).
static constexpr uint8_t CAL_END_ARRIVE_LOOKBACK_SAMPLES = 2;
// R2: a hip's extended end is a limit switch too (FLHL 3 of 3 on 2026-11-24:
// 11-12 counts falling to 7-8 at 1070, after a 25-50% rise over its last
// edges). On a hip extend the stop rule (then an obstacle) also needs the
// count still CAL_END_SWITCH_STOP_STILL_SAMPLES samples, so the switch can
// show its drop first, unless its streak reaches
// CAL_END_SWITCH_STOP_LONG_SAMPLES (an obstacle the hip still creeps into).
static constexpr uint8_t CAL_END_SWITCH_STOP_STILL_SAMPLES = 5;
static constexpr uint8_t CAL_END_SWITCH_STOP_LONG_SAMPLES = 8;

// Pot evidence on quadrature builds, read at rest (mean of direct reads). The
// analog pins also carry hall B, which rests at 0-19 or 1013-1020, so a pot has
// to read inside this band at rest (both snapshots to classify, one once proven).
static constexpr int CAL_POT_DETECT_MIN_RAW = 32;
static constexpr int CAL_POT_DETECT_MAX_RAW = 990;
// A pot never counts hall edges. The +-1 boot artifact is gone; 1 is tolerance.
static constexpr int CAL_POT_DETECT_MAX_EDGES = 1;
// Observed hall-B rest levels; the band above keeps a margin of 10 to them.
static constexpr int CAL_HALLB_REST_LOW_MAX = 19;
static constexpr int CAL_HALLB_REST_HIGH_MIN = 1013;

// Calibration option bits (C options, LegCalibration::start).
// Knee verification nudge before its hip is proven curled (12 edges, 1 s, then
// straight back): the one approved exception to "a knee moves only with its hip
// curled".
static constexpr uint8_t CAL_OPT_KNEE_NUDGE = 0x01;
// The "hollow stand" SWEEP (see CAL_KNEE_HOLLOW_PARK_EDGES): the hip sweeps on
// to its extend switch with the knee parked at the hollow-stand knee, and its
// range becomes switch-verified. Off by default; only a build with
// -DKRABBY_CAL_HOLLOW_STAND=1 runs it from the C command (there is no command
// token, so it cannot be typed by mistake on a solid stand).
static constexpr uint8_t CAL_OPT_HOLLOW_STAND = 0x02;
// fw3 F2 and item 3 alternatives (the looser options, compile-time only;
// no command token): a knee travel outside its quiet band only WARNs and the
// pass parks and sweeps on (hallcal-1125's behaviour); and option 3b's one
// wide quiet band instead of 3a's per-leg bands.
static constexpr uint8_t CAL_OPT_TRAVEL_WARN_ONLY = 0x04;
static constexpr uint8_t CAL_OPT_TRAVEL_WIDE_BAND = 0x08;
static constexpr uint8_t CAL_OPT_ALL =
    CAL_OPT_KNEE_NUDGE | CAL_OPT_HOLLOW_STAND | CAL_OPT_TRAVEL_WARN_ONLY | CAL_OPT_TRAVEL_WIDE_BAND;
#ifndef KRABBY_CAL_HOLLOW_STAND
#define KRABBY_CAL_HOLLOW_STAND 0
#endif
// Shipped default, used by every C command run (the command cannot change it):
// the knee nudge, approved by the robot's owner on 2026-11-23, and the
// table-safe (solid stand) hip sweep; fw3: a travel outside the knee's
// quiet band fails before the park (F2), and the bands are per leg (3a). The
// strict path (no knee nudge) is options 0, passed explicitly to
// startCalibration.
static constexpr uint8_t CAL_DEFAULT_OPTIONS =
    CAL_OPT_KNEE_NUDGE | (KRABBY_CAL_HOLLOW_STAND ? CAL_OPT_HOLLOW_STAND : 0) |
    (KRABBY_KNEE_TRAVEL_WARN_FAILS ? 0 : CAL_OPT_TRAVEL_WARN_ONLY) |
    (KRABBY_KNEE_TRAVEL_PER_LEG ? 0 : CAL_OPT_TRAVEL_WIDE_BAND);

// Pass selection bits: SEEK curls every leg, SWEEP measures each hip and knee.
static constexpr uint8_t CAL_PASS_SEEK = 0x01;
static constexpr uint8_t CAL_PASS_SWEEP = 0x02;
static constexpr uint8_t CAL_PASS_ALL = CAL_PASS_SEEK | CAL_PASS_SWEEP;

// True for a pass set and PWM that the calibration sequencers accept.
inline bool isValidCalibrationRequest(uint8_t passes, int pwm)
{
    return (passes & CAL_PASS_ALL) != 0 &&
           (passes & ~CAL_PASS_ALL) == 0 &&
           pwm >= CAL_PWM_MIN &&
           pwm <= CAL_PWM_MAX;
}

static_assert(CAL_PWM_MIN > 0 && CAL_PWM_MIN <= CAL_PWM_MAX,
              "calibration PWM range is empty");
static_assert(CAL_PWM_MAX <= ACTUATOR_PWM_MAXIMUM_MAGNITUDE,
              "calibration PWM exceeds the actuator PWM range");
static_assert(CAL_DEFAULT_PWM >= CAL_PWM_MIN && CAL_DEFAULT_PWM <= CAL_PWM_MAX,
              "default calibration PWM is outside the accepted range");
static_assert(CAL_PWM_RAMP_STEP > 0, "calibration ramp must climb");
static_assert(CAL_HIP_CURL_PWM_SIGN * CAL_HIP_CURL_PWM_SIGN == 1 &&
                  CAL_KNEE_CURL_PWM_SIGN * CAL_KNEE_CURL_PWM_SIGN == 1,
              "curl signs must be +1 or -1");
static_assert(CAL_CURL_END_TOLERANCE_COUNTS > 0 &&
                  CAL_CURL_END_TOLERANCE_COUNTS <= CAL_MIN_TRAVEL_COUNTS,
              "a curl end match must be tighter than the travel a sweep requires");
static_assert(CAL_FOLLOWER_SILENCE_MS > CAL_MOVE_TIMEOUT_MS + CAL_SETTLE_MS,
              "follower watchdog must outlast one calibration move");
static_assert(CAL_HALL_DETECT_EDGES >= 2 * (1 + 3 + 2),
              "hall detection must be twice the worst edges seen without motion");
static_assert(CAL_HALL_CURL_EVIDENCE_EDGES >= CAL_HALL_DETECT_EDGES,
              "curl evidence must be at least the detection threshold");
static_assert(CAL_HIP_NUDGE_EDGES >= 2 * CAL_HALL_DETECT_EDGES,
              "a hip nudge must leave room for a return of the detection threshold");
static_assert(CAL_KNEE_NUDGE_EDGES >= CAL_HALL_DETECT_EDGES,
              "a knee nudge must be able to reach the detection threshold");
static_assert(CAL_START_GRACE_MS + CAL_STALL_WINDOW_MS >= CAL_HIP_NUDGE_MAX_MS,
              "a windowed (pot) return curl must drive at least as long as the nudge");
static_assert(CAL_HIP_NUDGE_MAX_MS + 1000UL < 0xFFFFUL &&
                  CAL_END_STILL_MIN_DRIVE_MS >= CAL_KNEE_NUDGE_MAX_MS,
              "a nudge's drive time must fit uint16 and bound the unarmed return");
static_assert(CAL_HIP_NUDGE_MAX_MS >= CAL_KNEE_NUDGE_MAX_MS,
              "the knee nudge must not outlast the hip nudge");
static_assert(CAL_KNEE_NUDGE_MAX_PWM >= CAL_PWM_MIN && CAL_KNEE_NUDGE_MAX_PWM <= CAL_PWM_MAX,
              "the knee nudge PWM cap must be a valid calibration PWM");
static_assert(CAL_KNEE_RETURN_MIN_EDGES > CAL_POT_DETECT_MAX_EDGES &&
                  CAL_KNEE_RETURN_MIN_EDGES < CAL_HALL_DETECT_EDGES,
              "the knee return must show motion beyond the 1-edge tolerance, less than evidence");
static_assert(CAL_POT_DETECT_MIN_RAW >= CAL_HALLB_REST_LOW_MAX + 10 &&
                  CAL_POT_DETECT_MAX_RAW + 10 <= CAL_HALLB_REST_HIGH_MIN,
              "the pot band must keep a margin of 10 to the hall-B rest levels");
static_assert(CAL_HALL_MIN_STROKE_EDGES > CAL_HIP_NUDGE_EDGES + CAL_HALL_CURL_END_TOLERANCE_EDGES,
              "the minimum stroke must exceed a nudge plus the curl-end tolerance");
static_assert(CAL_HALL_MIN_STROKE_EDGES > ACTUATOR_ENC_SWITCH_INSET_EDGES + ACTUATOR_ENC_STOP_INSET_EDGES,
              "the stroke must be wider than the T insets");
static_assert(CAL_END_SAMPLE_MS > 0 && CAL_STALL_WINDOW_MS % CAL_END_SAMPLE_MS == 0 &&
                  CAL_END_STILL_WINDOW_MS % CAL_END_SAMPLE_MS == 0 &&
                  CAL_END_LEARN_DELAY_MS % CAL_END_SAMPLE_MS == 0 &&
                  (CAL_START_GRACE_MS + CAL_STALL_WINDOW_MS) % CAL_END_SAMPLE_MS == 0,
              "end detector windows must be whole samples");
static_assert(CAL_END_RING >= CAL_END_SWITCH_REF_SAMPLES + CAL_END_SWITCH_STILL_SAMPLES + 1 &&
                  CAL_END_RING > CAL_STALL_WINDOW_MS / CAL_END_SAMPLE_MS &&
                  CAL_END_RING > CAL_END_STILL_WINDOW_MS / CAL_END_SAMPLE_MS &&
                  CAL_END_RING >= CAL_END_ARM_SAMPLES + 4 + 1 &&
                  CAL_END_RING > CAL_END_SWITCH_STILL_SAMPLES + 4 &&
                  CAL_END_RING <= 255,
              "the end detector ring must hold every window it looks back over");
static_assert(CAL_END_SWITCH_STILL_SAMPLES >= 1 && CAL_END_STOP_HOLD_SAMPLES >= 1 &&
                  CAL_END_ARM_SAMPLES >= 1 && CAL_END_RUN_MIN_EDGES > 0 &&
                  CAL_END_SWITCH_REF_SAMPLES >= CAL_END_ARM_SAMPLES &&
                  CAL_END_SWITCH_REF_SAMPLES >= 4,
              "end detector counts must be positive and fit the median buffer");
static_assert(CAL_END_SWITCH_SLOW_PCT <= CAL_END_SWITCH_FAST_PCT && CAL_END_SWITCH_FAST_PCT < 100 &&
                  CAL_END_STOP_CURRENT_PCT > 100 && CAL_END_STOP_SPEED_PCT < CAL_END_NORMAL_SPEED_PCT,
              "end signatures: a switch drops the current, a stop raises it and slows the joint");
static_assert(CAL_END_STUCK_STILL_MS < CAL_STALL_WINDOW_MS,
              "stuck needs less stillness than the stall window");
static_assert(CAL_END_SWITCH_SLOW_IREF_PCT < 100 && CAL_END_SHORT_NORMAL_SAMPLES > 0 &&
                  CAL_END_SHORT_RUN_SAMPLES > 0,
              "a slow switch opens below the running level; the short-curl bounds must be positive");
static_assert(CAL_HIP_NUDGE_MAX_MS + CAL_STALL_WINDOW_MS < 0xFFFFUL,
              "a blind Return's minimum drive time must fit uint16");
static_assert(CAL_END_OPEN_SAMPLES >= 2 && CAL_END_OPEN_SAMPLES < CAL_END_RING &&
                  CAL_END_OPEN_SETTLE_SAMPLES >= CAL_END_SWITCH_STILL_SAMPLES + CAL_END_OPEN_SAMPLES &&
                  CAL_END_FLOOR_FIRST_SAMPLE <= CAL_END_FLOOR_LAST_MIN_SAMPLE &&
                  CAL_END_FLOOR_LAST_MIN_SAMPLE < CAL_STALL_WINDOW_MS / CAL_END_SAMPLE_MS,
              "the switch-open test must fit the ring and follow the floor");
static_assert(CAL_END_SWITCH_STUCK_STILL_MS >= CAL_END_STUCK_STILL_MS &&
                  CAL_END_SWITCH_STUCK_STILL_MS / CAL_END_SAMPLE_MS > CAL_END_OPEN_SETTLE_SAMPLES &&
                  CAL_END_STUCK_STILL_MAX_MS > CAL_END_SWITCH_STUCK_STILL_MS &&
                  CAL_END_STUCK_STILL_MAX_MS <= CAL_STALL_WINDOW_MS,
              "the falling-current wait must be bounded inside the stall window");
static_assert(CAL_END_SWITCH_STILL_SAMPLES + CAL_END_ARRIVE_LOOKBACK_SAMPLES + 4 < CAL_END_RING,
              "the arrival lookback must fit the ring");
static_assert(CAL_END_SWITCH_STOP_STILL_SAMPLES > CAL_END_SWITCH_STILL_SAMPLES &&
                  CAL_END_SWITCH_STOP_LONG_SAMPLES > CAL_END_STOP_HOLD_SAMPLES,
              "a hip extend's stop must leave its switch time to show");
static_assert(CAL_HALL_MIN_STROKE_EDGES < CAL_HALL_MAX_STROKE_EDGES,
              "the stroke bounds are empty");
static_assert(CAL_HALL_MAX_STROKE_EDGES + ACTUATOR_ENC_RANGE_MARGIN_EDGES <=
                      ACTUATOR_HALL_POSITION_LIMIT &&
                  ACTUATOR_HALL_POSITION_LIMIT < 32767,
              "the largest stroke and range margin must fit the int16 hall frame");
static_assert(CAL_HIP_SWEEP_EDGES >= CAL_HALL_MIN_STROKE_EDGES &&
                  CAL_HIP_SWEEP_EDGES <= CAL_HALL_MAX_STROKE_EDGES,
              "the hip sweep must leave room for the curl back's minimum travel and fit the stroke bounds");
static_assert(CAL_HIP_SWEEP_EDGES > CAL_HIP_NUDGE_EDGES + CAL_HALL_CURL_END_TOLERANCE_EDGES,
              "the hip sweep must exceed a nudge plus the curl-end tolerance");
static_assert(CAL_HIP_SWEEP_EDGES < CAL_HIP_STROKE_EDGES - CAL_HIP_EXTEND_SWITCH_TOLERANCE_EDGES &&
                  CAL_HIP_STROKE_EDGES + CAL_HIP_EXTEND_SWITCH_TOLERANCE_EDGES <= CAL_HALL_MAX_STROKE_EDGES &&
                  CAL_HIP_STROKE_EDGES >= CAL_HALL_MIN_STROKE_EDGES,
              "the hip sweep must stop short of the extend switch, whose stroke fits the bounds");
static_assert(CAL_HIP_REHOME_TOLERANCE_EDGES > 0 &&
                  CAL_HIP_REHOME_TOLERANCE_EDGES <= ACTUATOR_ENC_HIP_EXTEND_INSET_EDGES,
              "lost counts within the re-home tolerance must not reach the extend switch");
static_assert(CAL_KNEE_SWITCH_PARK_EDGES == 521 && CAL_KNEE_SWITCH_BAND_MIN_EDGES == 505 &&
                  CAL_KNEE_SWITCH_BAND_MAX_EDGES == 541 && CAL_KNEE_HOLLOW_SWITCH_PARK_EDGES == 593 &&
                  CAL_KNEE_HOLLOW_SWITCH_BAND_MIN_EDGES == 553 && CAL_KNEE_HOLLOW_SWITCH_BAND_MAX_EDGES == 628,
              "the switch-frame park and bands are FL's (at a 785 stroke: -264 in -280..-244, -192 in -232..-157)");
static_assert(CAL_KNEE_TRAVEL_QUIET_MIN_EDGES == 765 && CAL_KNEE_TRAVEL_QUIET_MAX_EDGES == 801 &&
                  CAL_KNEE_TRAVEL_MIN_EDGES == 745 && CAL_KNEE_TRAVEL_MAX_EDGES == 825,
              "the knee travel window is FL's 785: quiet 765-801, fail below 745 or above 825");
static_assert(CAL_KNEE_TRAVEL_MIN_EDGES < CAL_KNEE_TRAVEL_QUIET_MIN_EDGES &&
                  CAL_KNEE_TRAVEL_QUIET_MAX_EDGES < CAL_KNEE_TRAVEL_MAX_EDGES,
              "the quiet band lies inside the accepted travels");
static_assert(CAL_KNEE_TRAVEL_MIN_EDGES >= CAL_HALL_MIN_STROKE_EDGES &&
                  CAL_KNEE_TRAVEL_MAX_EDGES <= CAL_HALL_MAX_STROKE_EDGES,
              "a knee travel the window accepts is a valid stroke");
static_assert(CAL_KNEE_TRAVEL_MIN_EDGES - CAL_KNEE_SWITCH_BAND_MAX_EDGES > ACTUATOR_ENC_STOP_INSET_EDGES &&
                  CAL_KNEE_TRAVEL_MIN_EDGES - CAL_KNEE_HOLLOW_SWITCH_BAND_MAX_EDGES > ACTUATOR_ENC_STOP_INSET_EDGES,
              "at the shortest accepted travel a parked knee stays clear of its curl stop's inset");
static_assert(CAL_KNEE_PARK_BAND_MIN_EDGES < CAL_KNEE_PARK_EDGES &&
                  CAL_KNEE_PARK_EDGES < CAL_KNEE_PARK_BAND_MAX_EDGES &&
                  CAL_KNEE_HOLLOW_BAND_MIN_EDGES < CAL_KNEE_HOLLOW_PARK_EDGES &&
                  CAL_KNEE_HOLLOW_PARK_EDGES < CAL_KNEE_HOLLOW_BAND_MAX_EDGES &&
                  CAL_KNEE_PARK_BAND_MAX_EDGES + ACTUATOR_ENC_SWITCH_INSET_EDGES < CAL_HALL_MIN_STROKE_EDGES &&
                  CAL_KNEE_HOLLOW_BAND_MIN_EDGES > ACTUATOR_ENC_STOP_INSET_EDGES,
              "a knee park band must hold its park and lie inside the knee's stroke");
static_assert(CAL_HIP_NUDGE_MAX_PWM >= CAL_PWM_MIN && CAL_HIP_NUDGE_MAX_PWM <= CAL_PWM_MAX &&
                  CAL_HIP_NUDGE_BLIND_MS < CAL_HIP_NUDGE_MAX_MS,
              "the hip nudge cap must be a valid calibration PWM, its blind stop before its time cap");
static_assert((CAL_DEFAULT_OPTIONS & ~CAL_OPT_ALL) == 0,
              "the default options contain an unknown bit");
