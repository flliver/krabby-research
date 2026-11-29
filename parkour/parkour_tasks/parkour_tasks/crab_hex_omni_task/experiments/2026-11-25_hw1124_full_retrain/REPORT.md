# hw1124 full retrain (H19): report

PLAN step 9. The omni lineage retrained from scratch on the measured-leg plant `A15+B_hw1124` (159.3 kg, hip
YH8-523D 500 N), training seed 19, every stage gated as its campaign gated it. Chain H19, 2026-11-26 18:20 to
2026-11-29 15:05 (68.8 h wall-clock, under the 90 h stop), then the step-8 zero-shot control. Nothing is baked,
pushed or written into `policy/`; branch `robot-stand-network-retrain`, local commits only. The CHARTER's DATA log
has every number below with its source file.

## 1. Summary

**What the chain produced.** A walker, a depth student and two stand nets, all on `A15+B_hw1124`:

| Role | Head | Checkpoint (sha8) | Gate |
|---|---|---|---|
| Walker T* | p3c model_28991 | `108a36f4` | stage 1: every gate PASS, payload-stable to 270 kg |
| Teacher (student's, stands') | TDR model_31990 (T* + 3000 its rod-speed DR) | `a3b201c1` | G1 FAIL-REGRESSION, **accepted by Nick** ("Accept", 11-28) |
| Rough-terrain teacher | none: both RT candidates regressed | -- | empty pick pool → TDR stays the teacher (PLAN rule) |
| Depth student | PICK c35000 (distilled from TDR, field terrain) | `8327babd` | selection PASS, N PASS |
| Stand network SN | SN model_4000 (beside TDR) | `e27177dd` | PASS 35/35 (after a reader fix, §2) |
| Stand network SH | SH model_5000 (warm-started from SN) | `3cdde4bf` | PASS 101/101 (after a reader fix, §2) |

**Not what the record has.** There is no rough-terrain walker: RT training made slopes and ledge_down *worse* on
this plant, so the student learned from TDR on field terrain only. The record's student C1S learned from the
rough-terrain c1. The new student is a field walker.

**Against the zero-shot control** (the record's c1, C1S and SH_RT run unchanged on this plant): §3.

## 2. Per-stage gates, HALTs and resolutions

| Stage | Wall-clock | Verdict | HALTs and how they resolved |
|---|---|---|---|
| s1 → c4 → c5 → c6 → c6x → p2a → p3a → p3b → p3c | 24.9 h | all PASS, no halt lines, no watch flags | one GUARD (p3b.1: free disk 138 < 150 GB), fixed with Nick's OK, retried; T* = p3c (max stable 270 kg; F19's T* was p3b at 135 kg) |
| Post-T* dry (short, D16) | -- | 21/21 | fixed 7 real-run bugs before stage 2 |
| Refarm + TDR (3000 its, DR 0.6:1.35:12000) + G1 rows | 2.2 + 1.25 + 3.5 h | **G1 FAIL-REGRESSION** | S PASS (5 stress cells, both env seeds), N PASS, R FAIL on side / diag tracking and turn yaw progress. A PLAN stop-and-ask: Nick answered "Accept" (TDR feeds RT, disclosed) |
| TCTL control (T* + 3000 its, no DR) | 2.3 h | evidence only | side loss = DR; diag loss half the extra its, half DR; turn loss = the extra its (DR wins most of it back); DR buys no completion on this plant (the x0.7 rod cells no longer stress field_light) |
| RT baseline, freeze, train (1010 its), screen | 2.6 + 0.6 + 1.4 h | **empty pick pool** | c1 (32500): slopes b3 0.28 vs TDR 0.525, ledge_down b2 0.625 vs 0.76; c2 (32999): 0.445 vs 0.525, 0.475 vs 0.76. Both regress on both kinds → TDR is the teacher (PLAN rule, disclosed) |
| Distill (5000 its from TDR) + selection | 9.6 + 2.9 h | PASS, pick c35000 | -- |
| Student N (fresh es9-12) | 1.25 h | PASS | field_hard 0.9625 vs TDR 0.945; field_light L000 1.000 vs 1.000; x0.7 L090 0.995 vs 1.000 (double launch) |
| Stand preflight, REFS, controls, R_h rows / table | 0.1 + 0.6 + 1.2 + 0.5 h | ok | R_h alone on the gated 0.635 m tables STOOD 100/100 |
| SN (4000 its) + rows + read | 1.7 + 0.6 h | **PASS 35/35** | the queue read HALT; it was a reader-key bug (below) |
| SH (5000 its) + table + rows + read | 2.5 + 0.1 + 1.0 h | **PASS 101/101** | the queue read HALT; same bug. K1 20/20, K2 4/4, K3 4/4 (tables STOOD 1.00, 0 falls, both env seeds), K4 6/6 (0 exit falls), K5 43/43, K6 24/24 |

**The stand reader bug.** On this plant the Z1 control is dropped (D8) and its stand-falls line falls to its floor
term. `sn_calib` writes that clause under a floor-term key, but the thresholds file keeps v1.2's
`... <= max(1, Z1's count)` text, so the gate found no clause and failed the line as missing. Both heads had 0
walk-stop stand falls on both env seeds (line 1). The queue had accepted both HALTs as chance (the PLAN's rule for
a capability HALT); by the PLAN it was an INVALID read, so the cause was fixed (de0f0ab3: the gate resolves that
one line to the floor-term clause, only where the calib doc discloses D8) and both reads re-run (CPU only). Only the
four Z1 lines changed. The pre-fix gate files are kept as `gates/*.keymismatch_20261129.json`.

**Body height.** The R and HOLD controls sit within 0.005 m of the 0.03 m body-height line against REFS on all four
suite / walk-stop cells (KNIFE-EDGE); the heads pass them.

## 3. The new lineage vs the zero-shot control

ZERO-SHOT SECTION PENDING (step 8 rows running).

## 4. Against the record on its own plant (cross-plant, descriptive only)

The record ran on the 350 lb legacy body (`A15+B_350lb` on this branch) with the 2000 N hip; these are its recorded
gate files, not a same-plant comparison.

| Stage | Record (legacy plant) | H19 (`A15+B_hw1124`) |
|---|---|---|
| T* | p3b, max stable 135 kg (0.59 × its 230 kg robot) | p3c, max stable 270 kg (1.70 × this 159.3 kg robot) |
| G1 (TDR vs T*) | PASS; DR lifted x0.7 L090 field_light 0.60 → 0.93; TDR's side and diag tracking better than T*'s | FAIL-REGRESSION; T* already 0.99 at x0.7, TDR 0.99; side / diag / turn tracking slower |
| RT | c1 (T* + 509 its): fresh es5-8 slopes b2 0.920 vs TDR 0.790, ledge_down b2 0.520 vs 0.345 (G PASS; R tracking FAIL, overruled) | both candidates regress on slopes b3 and ledge_down b2: no RT walker |
| Student | C1S from c1 on the rough mix; N PASS; camera use unverified | PICK from TDR on field terrain; N PASS; camera use not tested |
| SN | HALT on 4 G5 body-height lines, all re-anchored | PASS 35/35 |
| SH | HALT on 7 of 101 lines, all re-anchored | PASS 101/101 |

## 5. Actuator rod loads (report-only; force-free sim)

`payload_read.py actuator` on the raw npz, hw linkage, the plant's own mass and ratings (hip and knee rated 500 N,
self-lock 4500 N). Walking = TDR's nominal suite rows (es1); standing = the SH head's rows (es1).

| Case | hip rod p50 / p90 | knee rod p50 / p90 | effort-cap share hip / knee |
|---|---|---|---|
| walking, 0 kg | 364 / 3654 N | 184 / 2994 N | 0.006 / 0.132 |
| walking, 90 kg | 616 / 5641 N | 290 / 3725 N | 0.096 / 0.315 |
| walking, 270 kg | 1972 / 8035 N | 837 / 4572 N | 0.710 / 0.761 |
| standing, height walk-stop | 862 / 3465 N | 391 / 2335 N | 0.005 / 0.075 |
| standing, raise / lower | 994 / 3444 N | 438 / 2053 N | 0.003 / 0.069 |
| standing, K5 walk-stop (1.064 m) | 1040 / 3538 N | 440 / 2680 N | 0.006 / 0.114 |

The nets use rod forces well above the 500 N rating, as the PLAN predicted for a force-free sim: the 90th
percentile is 6-7 × rated when walking unloaded (16 × at the hip at 270 kg), 4-7 × when standing. At 270 kg the hip p90 passes the 4.5 kN
self-lock. Nothing here was trained or gated on force; force-aware training waits on the MEAS f1 bench test.
Files: `results/H19/report/actuator_*.json`.

## 6. Disclosures

- **One training seed** (19) per network; nothing is replicated. Same-seed training replays bit-identically, so
  the TCTL / TDR contrast is one contrast, not a sample.
- **Force-free sim.** The rod loads in §5 are not enforced; 270 kg is a sim capability only.
- **Payload ratio.** Levels stay in absolute kg: 90 / 180 / 270 kg are 0.57 / 1.13 / 1.70 × this robot's mass
  (the record's 90 / 180 kg were 0.39 / 0.78 ×).
- **G1 FAIL-REGRESSION, accepted.** TDR tracks side / diag / turn commands 2.5-7 % slower than T* at nominal; Nick
  accepted it ("Accept", 2026-11-28 11:58) and TDR fed RT. Every later stage trained under the same DR.
- **No rough-terrain walker** (RT empty pick pool, cause undetermined on one seed): the student and stands use TDR,
  the PLAN's fallback. The terrain WATCH was dropped by the same rule.
- **Stand HALTs were a reader bug** (§2), fixed and re-read; `decisions.json` still carries the queue's
  accept_chance entries for them, superseded by the CHARTER.
- **Thresholds** are v1.2 (h_meas line 0.733 m) calibrated on the legacy plant: a miss reads "below the record's
  bar", cause undetermined.
- **Camera use** of the new student is not tested.

## 7. Bake decision (PLAN step 10: Nick's)

BAKE SECTION PENDING (after §3).
