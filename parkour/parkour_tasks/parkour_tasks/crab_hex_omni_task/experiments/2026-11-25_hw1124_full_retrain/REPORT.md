# hw1124 full retrain (H19): report

PLAN step 9. The omni lineage retrained from scratch on the measured-leg plant `A15+B_hw1124` (159.3 kg, hip
YH8-523D 500 N), training seed 19, every stage gated as its campaign gated it. Chain H19, 2026-11-26 18:20 to
2026-11-29 15:05 (68.8 h wall-clock, under the 90 h stop), then the step-8 zero-shot control. BAKED 2026-11-30
(Nick "Yes, bake"): H19 is the omni policy of record in `policy/` (BAKE_PLAN.md, commit B); nothing is pushed;
branch `robot-stand-network-retrain`, local commits only. Every number below traces
to a result file named in its section; the CHARTER's DATA log has the decisions and the stage numbers.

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

**Against the zero-shot control** (the record's c1, C1S and SH_RT run unchanged on this plant, §3): every new net
is non-inferior to the record's net in its place on every row compared. The gaps are large at x0.7 rod speed with
90 kg (student 0.995 vs 0.715, walker 1.000 vs 0.640). The record's stand stack passes 99 of the 101 SH lines
(two knife-edge misses), and its rough-terrain walker does worse than TDR on this plant's terrain screen.

## 2. Per-stage gates, HALTs and resolutions

| Stage | Wall-clock | Verdict | HALTs and how they resolved |
|---|---|---|---|
| s1 → c4 → c5 → c6 → c6x → p2a → p3a → p3b → p3c | 24.9 h | all PASS, no halt lines, no watch flags | one GUARD (p3b.1: free disk 138 < 150 GB), fixed with Nick's OK, retried; T* = p3c (max stable 270 kg; F19's T* was p3b at 135 kg) |
| Post-T* dry (short, D16) | -- | 21/21 | fixed 7 bugs before stage 2 (4 the real run would have hit, 3 dry-only) |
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

**Body height.** The R and HOLD controls sit within 0.005 m of the 0.03 m body-height line against REFS on three of
the four suite / walk-stop cells (KNIFE-EDGE; suite es1 is 0.0053 m under it); the heads pass all four.

## 3. The new lineage vs the zero-shot control

PLAN step 8: the record's nets (policy/manifest.yaml, shas checked: c1 `6d1f29be`, C1S `6b48ef33`, SH_RT
`6f8b558e`) run unchanged on `A15+B_hw1124`, on the same rows as the new nets. This is the floor for "keep the old
nets on the new leg". Rule (PLAN step 9): the new net is **non-inferior** when its completion >= the zero-shot net's
- max(0.05, 2 SE).

**Student and walker (N rows, fresh es9-12): NON-INFERIOR on every row** (`results/H19/p2/zs/zs_n.json`).

| Side | Row | New | Zero-shot | Line | Gap |
|---|---|---|---|---|---|
| student: PICK vs C1S (2 launches pooled; n per launch) | field_hard (n 400) | 0.961 | 0.884 | 0.834 | +0.0775 |
| | field_light L000 (n 200) | 1.000 | 0.965 | 0.915 | +0.035 |
| | field_light x0.7 rod speed, 90 kg, L090 (n 200) | 0.995 | 0.715 | 0.652 | +0.280 |
| walker: TDR vs c1 (1 launch) | field_hard (n 400) | 0.945 | 0.8975 | 0.8475 | +0.0475 |
| | field_light L000 (n 200) | 1.000 | 0.960 | 0.910 | +0.040 |
| | field_light x0.7 rod speed, 90 kg, L090 (n 200) | 1.000 | 0.640 | 0.573 | +0.360 |

Each student pair's two launches agree within 0.0075 on every row (no launch-class flip). The walker side is one
launch, both nets' rows on 2026-11-29 (teacher evals are launch-insensitive). The large gap is the slow-rod cell:
the record's nets, trained on the legacy plant, fail 28.5-36 % of its episodes on this one (cause not tested).

**Stand: the new stack passes the SH gate 101/101, the record's stack 99/101** (`gates/sh.json` vs
`gates/sh_zs.json`; the SH head's 4 height rows, 9 K5 rows and table test, es1-2, same thresholds and controls).

A stand net carries its walker's frozen estimator, so SH_RT runs only beside c1: the eval refused it beside TDR (the
first launch lost 1 GPU-h to that, CHARTER 18:24). The comparison is therefore stack against stack, TDR + SH vs
c1 + SH_RT, which is what "keep the old nets" means. The K5 lines that read walking against REFS (TDR's) compare c1's
walking with TDR's and are descriptive only; `sh_read` marks that K5 cell INVALID for the same reason.

| Line group | Lines | TDR + SH | c1 + SH_RT |
|---|---|---|---|
| Stand only: K1 height tracking, K2 raise / lower, K3 tables, K4 restore + hand-back, K5 G1 stillness / G2 homing / G3 stand falls, K6 homing + stillness | 88 | 88 | 87 |
| Read against TDR's REFS / HOLD rows: K5 G4 completion and stand-fall rate, G5 onset and body height | 13 | 13 | 12 |

The record stack's two misses are knife-edge: K6 homed share, lowest height bin, es2, 0.855 vs a 0.857 line (SH
0.885), and K5 G5 walk-stop body height vs REFS, es1, 0.0302 m vs 0.03 (SH 0.02895; the body-height line is the
knife-edge one of §2). Line by line the new stack is worse than the old on 15 of 101 lines, by at most 0.02 s
(walk-stop onset median), 0.013 taps/s (stillness), 0.004 m/s (post-settle KS) and 1.7 mm (K1 height-tracking
p90): inside every margin. The largest stack gap on a gated line favours H19: K5 G4 field_hard completion with the
stand net armed, 0.95 vs 0.8775 (c1 + SH_RT passes the gate's line 0.845 and misses `sh_read`'s own 0.895). Both
stacks stand up from the gated 0.635 m tables 1.00 with 0 falls on both env seeds.

**Terrain: the record's rough-terrain walker c1 does worse than TDR on this plant** (`results/H19/rt/zs_read.json`;
RT's frozen screen rows, es1-2, n 200 each, the RT pick's own reader with c1 in a candidate's place).

| Row | c1 (record, zero-shot) | TDR (H19) | H19's own RT candidates 32500 / 32999 (§2) |
|---|---|---|---|
| slopes b3, success | 0.455 | 0.525 | 0.28 / 0.445 |
| ledge_down b2, success | 0.66 (regresses: -0.10 vs a 0.084 margin) | 0.76 | 0.625 / 0.475 |
| 0 kg suite, es1-2 (22 lines) | z = -6.8: fwd / side tracking error +0.04 to +0.06, move-turn ratio -0.07, yaw progress -0.01; survival 1.00 | reference | -- |

So TDR, which had no rough-terrain training, is non-inferior to the record's terrain walker on both screen kinds, and
neither RT recipe (the record's on its own plant, H19's on this one) beats TDR here. On terrain rows the record's
nets also see a height-scan baseline shifted about 0.15 m (PLAN step 8), so part of c1's gap is being
off-distribution.

**Students on terrain (run after §7's first draft, on Nick's "1" = measure, then bake): PICK is non-inferior to C1S,
by a wide margin** (`results/H19/rt/szs_read.json`: the same RT screen rows with the role swapped to student, es1-2,
each row launched twice and pooled per (es, env_index); n 200 per row).

| Row | PICK (H19) | C1S (record, zero-shot) | Line | Gap |
|---|---|---|---|---|
| slopes b3, success | 0.475 | 0.195 | 0.131 | +0.280 |
| slopes b3, completion | 0.845 | 0.595 | 0.534 | +0.250 |
| ledge_down b2, success | 0.850 | 0.595 | 0.531 | +0.255 |
| ledge_down b2, completion | 0.880 | 0.605 | 0.543 | +0.275 |

The two launches agree within 0.01 on every row. PICK never trained on the terrain kinds (it was distilled from TDR
on the field mix); C1S was distilled from c1 on the rough mix of the legacy plant. Descriptive only: on ledge_down b2
PICK's success (0.85) is above its teacher TDR's on the same env seeds (0.76).

**In one line:** on `A15+B_hw1124` every new net is non-inferior to the record's net in its place, on every row
compared, terrain included; the old nets keep no measured advantage on this leg.

## 4. Against the record on its own plant (cross-plant, descriptive only)

The record ran on the 350 lb legacy body (`A15+B_350lb` on this branch) with the 2000 N hip; these are its recorded
gate files, not a same-plant comparison.

| Stage | Record (legacy plant) | H19 (`A15+B_hw1124`) |
|---|---|---|
| T* | p3b, max stable 135 kg (0.59 × its 230 kg robot) | p3c, max stable 270 kg (1.70 × this 159.3 kg robot) |
| G1 (TDR vs T*) | PASS; DR lifted x0.7 L090 field_light 0.60 → 0.93; TDR's side and diag tracking better than T*'s | FAIL-REGRESSION; T* already 0.99 at x0.7, TDR 0.99; side / diag / turn tracking slower |
| RT | c1 (TDR + 509 its): fresh es5-6 slopes b2 0.920 vs TDR 0.790, ledge_down b2 0.520 vs 0.345 (G PASS; R tracking FAIL, overruled) | both candidates regress on slopes b3 and ledge_down b2: no RT walker |
| Student | C1S from c1 on the rough mix; N PASS; camera use unverified | PICK from TDR on field terrain; N PASS; camera use not tested |
| SN | HALT on 4 G5 body-height lines, all re-anchored | PASS 35/35 |
| SH | HALT on 7 of 101 lines, all re-anchored | PASS 101/101 |

## 5. Actuator rod loads (report-only; force-free sim)

`payload_read.py actuator` on the raw npz, hw linkage, the plant's own mass and ratings (hip and knee rated 500 N,
self-lock 4500 N). Walking = TDR's nominal suite rows (es1); standing = the SH head's rows (es1). The actuator files
record no input paths; their step counts match those es1 stamps.

| Case | hip rod p50 / p90 | knee rod p50 / p90 | effort-cap share hip / knee |
|---|---|---|---|
| walking, 0 kg | 364 / 3654 N | 184 / 2994 N | 0.006 / 0.132 |
| walking, 90 kg | 616 / 5641 N | 290 / 3725 N | 0.096 / 0.315 |
| walking, 270 kg | 1972 / 8035 N | 837 / 4572 N | 0.710 / 0.761 |
| standing, height walk-stop | 862 / 3465 N | 391 / 2335 N | 0.005 / 0.075 |
| standing, raise / lower | 994 / 3444 N | 438 / 2053 N | 0.003 / 0.069 |
| standing, K5 walk-stop (0.913 m) | 1040 / 3538 N | 440 / 2680 N | 0.006 / 0.114 |

The nets use rod forces well above the 500 N rating, as the PLAN predicted for a force-free sim: the 90th
percentile is 6-7 × rated when walking unloaded (16 × at the hip at 270 kg), 4-7 × when standing. The hip p90 passes
the 4.5 kN self-lock from 90 kg (5.6 kN), the knee p90 at 270 kg (4.6 kN). Nothing here was trained or gated on force; force-aware training waits on the MEAS f1 bench test.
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
- **Zero-shot control (§3).** The stand rows compare stacks (TDR + SH vs c1 + SH_RT), because a stand net carries its
  walker's frozen estimator; the SH_RT gate read uses TDR's REFS and controls, so its K5 walking lines are
  descriptive. The walker side of the N rows is one launch. The student terrain rows cover two kinds (slopes b3,
  ledge_down b2) at es1-2.

## 7. Bake decision (PLAN step 10: Nick's)

**Outcome:** Nick chose option 2 ("1": measure, then bake); the student terrain read came back NON-INFERIOR (§3), and on
2026-11-30 he answered "Yes, bake": H19 was baked as the omni policy of record (BAKE_PLAN.md; CHARTER "BAKE DONE").
The options as they were put:

**What a bake would ship.** The stand nets carry TDR's frozen estimator, so the walker of record has to be TDR, not
T*: TDR (`a3b201c1`) as `current`, PICK c35000 (`8327babd`) as the depth student, SH (`3cdde4bf`) as the stand
network with SN (`e27177dd`) its warm-start ancestor; T* (p3c) stays a lineage stage. The record's c1, C1S, SH_RT
and SN_RT would be superseded, their files kept.

**What it would change.** The manifest has one `plant:`; a bake moves it from `A15+B` to `A15+B_hw1124`. That plant
exists only on this branch (`robot-stand-network-retrain`, not merged, not pushed). Merging it is a separate
decision: it needs your call on the default plant's mass (194 lb here, 350 lb on main and robot-stand) and a
Task 4 relock.

**What it would not change.** Every net is force-free: rods at 4-16 × rated (§5). None is a robot net until
force-aware training after the MEAS f1 bench test; a bake makes H19 the sim reference for this leg, not a hardware
release.

**What it gives up.** A rough-terrain walker and a terrain-trained student, on paper only: on this plant the
record's terrain walker does worse than TDR (§3), and the record's terrain student does worse than PICK on both
screen kinds (slopes b3 success 0.475 vs 0.195, ledge_down b2 0.85 vs 0.595; §3, measured on Nick's "1").

| Option | What happens |
|---|---|
| 1. Bake H19 now | the set above becomes the omni policy of record on this branch, then the bake sample videos (walker + stand mixes, a student clip); merge stays separate |
| 2. Measure, then bake | DONE 2026-11-29 21:35 (Nick "1"): PICK non-inferior to C1S on terrain by +0.25 to +0.28 |
| 3. No bake | H19 stays evidence on this branch; the record stays the policy of record for its own plant; revisit after force-aware training |

Every row compared favours H19 on this plant, terrain included. Its costs are the G1 tracking regression you
accepted and the lineage having no RT walker. The bake is laid out step by step in `BAKE_PLAN.md`; it waits for your
yes.
