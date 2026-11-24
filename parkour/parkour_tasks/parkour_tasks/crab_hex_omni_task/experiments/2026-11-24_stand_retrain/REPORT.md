# REQ stand1 — measured leg geometry and a stand-network fine-tune (2026-11-24)

Card job from the robot-laptop session, posted by the desktop build host. Job branch `robot-stand-network-retrain`, cut from
`robot-stand` @ 5fb6439b. Nick steered every decision point. The decision log, with every DATA reply from the laptop, is
[CHARTER.md](CHARTER.md). Nothing is merged into `robot-stand` or pushed; nothing is baked into `policy/`.

**Result in one line:** the sim now has an opt-in plant `A15+B_hw1124` whose leg matches the robot measurements within
~1–2.6 in at the ruler poses and reproduces the belly-contact facts. A short, force-free fine-tune of the stand net of
record on it is §c. By statics, the robot's ~500 N actuators — and its visibly flexing hip mounts — cannot hold its weight
at any stand height (§d), so this sim net is a kinematic reference, not something to run on the robot as is.

## (a) Geometry changes (before → after)

The measured leg is a new named plant, `KRABBY_PLANT=A15+B_hw1124` (USD
`assets/variants/crab_simple__splay15_axis2p5in_body194lb_hw1124.usda` + `KRABBY_LEG_GEOMETRY=hw_2026_11_24` +
`KRABBY_HIP_ACTUATOR=yh8_500` + `KRABBY_HEX_SPAWN_Z=0.940`). Every other plant and every default code path is
bit-identical (unit tests pin it); the policies of record still replay on their own plants. The 194 lb body comes from
the two cherry-picked hip commits (194bcf87 / 4cbe9e00, Nick's call).

| Quantity | Legacy plant (every trained policy) | Measured leg `A15+B_hw1124` (refit v4) | Source |
|---|---|---|---|
| Femur pivot: out of the side wall / vs the belly | 2.5 in / 3.25 in below (CAD) | 3.04 in in the leg plane (3.0 in from the wall at the measured 14.7° leg yaw) / **2.56 in ABOVE** | DATA p1 (corrected), h3 tape |
| Hip plate | centred on the body, 6.6 in past both faces | raised with the pivot: bottom flush with the belly | DATA p2 |
| Femur pivot → knee | 23.0 in | 23.0 in | h3 tape |
| Hip range (+ = femur down) | −45 … +60° | **−42.3 … +67.9°** = hall counts 0 … 1069 | femur angle by tape / phone / square at 0, 478, 482, 612, 846, 1069 |
| Hip rod travel, counts/mm | 200 mm (SLA08), — | 202.7 mm, **5.27 counts/mm** (label 203.2 mm) | label, exposed-rod ruler |
| Hip linkage | pin 4.74 in on the femur axis, anchor (0, −21.0) in | an **equivalent** four-bar fitted to the measured angle-vs-counts map (pin 6.73 in at 3.2°, anchor (+0.68, −6.70) in, rod 131–334 mm) | see note 1 |
| Hip angle at counts 0 / 300 / 600 / 800 / 1000 / 1069 | — | −42.3 / −20.6 / +4.2 / +24.3 / +52.2 / +67.9° | refit v4 |
| Knee mount | hip plate (coupled to the hip) | **femur** (independent of the hip) | owner observation, two-hip-angle check |
| Knee range (interior) | 5 … 140° | **19.5 … 132.8°** = counts 0 (curl stop) … 779 | six tibia inclinations, ruler poses |
| Knee interior at counts 157 / 300 / 500 / 700 | — | 48.0 / 67.5 / 92.3 / 119.1° | refit v4 |
| Knee linkage | 3.0 in lever, anchor on the hip plate | 3.45 in lever phased 17.1°, anchor on the femur axis **17.14 in** from the knee (the femur's outer hole) | hole check |
| Knee rod window | 450–650 mm (assumed) | 362–508 mm (146.2 mm at 5.33 counts/mm) | ruler |
| Actuator force / speed (hip; knee) | 2000 N / 28 mm/s; 500 N / 33 mm/s | 500 N (rating) / **26.6 mm/s**; 500 N / **33.5 mm/s** | a1 at PWM 200, leg hanging |
| Hip torque available at the neutral pose | 233 N·m | 63 N·m | rating × moment arm |
| Mid-stroke neutral pose | hip +1.6°, knee 72.2° | hip −1.7°, knee 78.7° | — |
| Settled height at the zero action / spawn | 1.064 m / 1.085 m | **0.913 m** / 0.940 m | Isaac settle test |

Note 1 — the hip. The measured hip triangle (rod pin 4.5–4.75 in, plate anchor 15.75–16 in from the femur bolt, rod
330 → 530 mm) cannot reproduce the femur angles the tape, phone and square measured: pinned at the bolt it turns 41–48°
over counts 0 → 478 where the robot turns 32–33° (two methods). Hall-count drift (ruled out: the count returns to 0) and
mount compliance (~2° by a hand-lift test) do not explain it; the real rotation axis is the open question. The plant
therefore uses an equivalent rigid linkage fitted to the measured angle-vs-counts map and the measured rod travel. By
virtual work its rod travel per radian — hence rod speed → joint speed and rod force → joint torque — is the measured one
for a rigid joint, whatever the real axis.

Files: `crab_hex_dimensions.py` (HW_FIT_2026_11_24 + per-geometry ROM, pivot, plate, actuators), `crab_hex_linkage.py`
(hip pin phase; femur-mounted knee with a phased lever), `observations.py` (the current-sense knee lever on the measured
leg), `assets/scripts/generate_crab.py` (per-variant pivot, plate height, limits), `crab_hex_phases.py` (plant + env),
`crab_hex_scene_cfg.py` (refuses a USD / linkage mismatch), `docs/crab-hexapod-plant.md`, `tests/unit/
test_crab_hex_hw_leg_geometry.py`. Fit: `scripts/refit_leg.py`, frozen `results/refit_leg_v4.json` (data
`results/refit_data_v4.json`; earlier versions kept).

## (b) Check against the measured poses and contact facts

Toe position, model − ruler, inches (side from the wall, height below the belly) at the refit's toe reference point:

| Pose (hip, knee counts) | Ruler | First fit (CAD pivot) | Refit v4 (plant) |
|---|---|---|---|
| A (0, 0) | (+5, −10) | (−1.3, −2.4) | (−0.8, +0.9) |
| B (0, 157) | (+16, −13) | (+0.9, +0.3) | (+2.6, −0.3) |
| C (475, 157) | (+5, −19) | (−0.5, −1.5) | (+1.7, −0.8) |
| D (1069, 157) | (−16.5, −6) | (+1.9, +0.3) | (−0.4, −1.2) |

The generated USD in Isaac reproduces the plant's numpy forward kinematics exactly at all four poses
(`results/pose_check_isaac.json`, run on the v4 plant; the Isaac script reads the toe 31.3 in down the tibia axis and
leaves out the fit's ~1 in sideways toe offset, so its raw numbers sit ~0.5-1 in from the table's). B's side error (+2.6 in)
is the one above 2 in; with the measured leg yaw (y1) it can no longer hide in the fit's yaw term.

Direct measurements the refit reproduces: femur angle at hip 0 / 478 / 612 / 846 / 1069 within 1.6 / 1.0 / 1.8 / 1.7 /
2.9° (the 1069 square read 65°, the tape 69°); six tibia inclinations within 4.7°; the knee anchor (17.14 in), pivot,
rod travel and leg yaw within their errors. The knee four-bar runs 3–6.6° below the phone's interior angles at 508–706
counts (a shape limit of the four-bar; ~2–3 in of toe).

Contact facts (Isaac sweeps of the hip 0 → 1069 at fixed knee on the v4 plant, `scripts/pose_check_isaac.py`): with the
knee curled the tibia meets the belly from hip **938** (knee 0) and **999** (knee 24) counts — robot: 941–1003. With the
knee at 157 / 175 the full sweep clears the belly by 7.05 / 8.42 in — robot: no contact, "lots" of clearance. (The first plant, with the CAD
pivot and plate, missed both: its plate blocked the curled tibia.)

Independent geometry review: a fresh-context fable 5.2 (high) review of the diff found 9 items; each was resolved with
Nick or fixed (CHARTER, "Fable geometry review"), including the raised plate (Nick: "Move it now") and the stand
kinematics port below.

## (c) Stand-network fine-tune vs rt_stand_net

**What ran** (Nick: "run a short fine tuning run now, force free"). The SH_RT recipe (DAgger of the height-aware scripted
controller R_h as a residual on the posture map q(h); mask arm, seed 19, deadband 0.25, trim branch; β 1 → 0 over the
first third; 10 % R_h control episodes; 1024 envs) for **1500 iterations** on `A15+B_hw1124`, warm-started from **SH_RT**
(`policy/rt_stand_net/model_5000.pt`, 6f8b558e) with its height-input column KEPT, c1 walking every non-stand hold.
Run `SH_HW1124_FT_s19` in the MAIN checkout's `parkour/outputs/omni_plan/stand_height_stand1/runs/` (checkpoints
model_500 / 1000 / 1500; **model_1500.pt sha256 57d8e8bb…**); 1.75 s/iter, 44 min; the recorded sh_kin / sh_core /
sh_starts / facts hashes are this worktree's. Not bundled in `policy/` (that is a bake).

Port it needed (all opt-in, legacy bit-identical, stand unit tests pass): `sh_kin` measured-leg branch (pinned to the
torch linkage < 1e-12); settled height **0.913 m** from an Isaac settle test (`scripts/settle_isaac.py`; 0.9097 m + the
3.7 mm the same test reads low on the legacy plant); height range **0.602–1.289 m** (`facts_hw1124.json`: the legacy
hip-room rule for the floor, knee room for the top, no force cap); the trainer's `SN_PLANT` override, a phase-aware
hip-rod deviation, `SH_KEEP_HEIGHT_COL=1`, walk-handover starts only, and a trainer fix so a refusal / traceback prints
before Kit's close() swallows it (its first smoke exited rc 0 silently). Smoke: 25 / 33 checks PASS; the 8 others need
≥ 1 table / ground / random start, which this walk-only run excludes by design (their walk-side values were healthy).

**Result** (`scripts/compare_stands.py` → `results/compare_stands.json`; the trainer's own per-stand records,
walk-handover stands without DART noise; the campaign's K-gate eval rows replay legacy env stamps and were not run):

| Stands (executor, window) | n | reached | homed | fell | height error mean / p90 |
|---|---|---|---|---|---|
| **SH_RT on its own (legacy) plant**, student, its 4000–4999 of its training | 4748 | 0.843 | 0.791 | 0.36 % | 6.3 / 8.2 mm |
| R_h control on the legacy plant, same window | 1002 | 0.853 | 0.761 | 0.50 % | 6.1 / 8.5 mm |
| Fine-tune on the measured leg, student, its 0–499 (≈ SH_RT, β ramp) | 1866 | 0.874 | 0.816 | 0.11 % | 7.2 / 9.7 mm |
| **Fine-tune on the measured leg, student, its 1000–1499** | 4704 | **0.856** | **0.801** | **0** | **8.3 / 10.8 mm** |
| R_h control on the measured leg, its 1000–1499 | 1055 | 0.866 | 0.793 | 0.09 % | 8.1 / 10.2 mm |

- The fine-tuned net matches its teacher on the measured leg, as SH_RT matched it on the legacy plant, with no student falls
  in the last 500 iterations; the imitation loss fell from 0.0055 to 0.0011 (MSE).
- SH_RT itself transferred well kinematically: its first student stands on the new plant (β ramp) already reached / homed
  0.874 / 0.816.
- Height tracking is 2 mm worse than on the legacy plant, almost all at commands > 0.15 m above the new neutral (student
  17.0 mm mean, R_h 16.8 mm there; legacy 8.8): the teacher's own limit near the top of the range (knee near its stop).
  Within ±0.15 m of neutral the student is within 0.7 mm of SH_RT on its own plant.
- **Rod force in this force-free sim:** settled at the 0.91 m neutral on 6 feet, the PD holds each hip rod at ~1.70 kN and
  each knee rod at ~0.96–1.03 kN (`results/settle_hw.json`) — 2× the best-posture statics (~795 N) and 2–3.5× the 500 N
  rating. The fine-tuned net stands like this; it is a kinematic reference for the measured leg, not a net for the robot.
- Not covered: stand-up from tables / ground (starts not ported), the K1–K6 gates, the hand-back to a walker trained on
  this leg (c1 is legacy).

## (d) Open risks

1. **Force — central.** The robot's hip and knee actuators are the YH8-523D class (500 N rating). Statics on the
   measured leg (159 kg: 194 lb body, six 11.9 kg legs; load even on 6 feet, best posture, friction allowed) need
   ~680 N per rod at a 0.70 m body height, ~795 N at the 0.913 m neutral and ~1090 N at 1.35 m; a tripod doubles it.
   Without batteries (139 kg) it is still ~600–950 N. The sim limits a rod only by speed plus a holding cap, never by
   force, and this fine-tune is force-free (Nick's call), so the net uses postures the robot cannot lift into. The bench
   push / hold force (MEAS f1) is on hold.
2. **Hip mounts.** The FL hip actuator's mount bolts flex visibly and elastically holding just the hanging leg
   (~115–150 N of rod load) and are slightly flexed even at the curl end; standing asks 4–6× that. The femur gives ~2°
   under the leg's own weight; under stance load (reversed, 4–6×) a linear mount could put it ~8–12° off the fitted map
   (extrapolation, unmeasured). Treat mount stiffness and strength as a limit alongside the rating.
3. **The hip linkage is equivalent, not physical** (note 1). Speed and force map correctly only for a rigid joint, and
   only to ±7–15 % in moment arm against the measured angle map (past 846 counts the shape is the fit family's). If the
   real lever is the measured 4.75 in, rod forces are ~22 % above what the equivalent model implies.
4. **Knee map** 3–6.6° below the phone's interior angles at 508–706 counts; pose B's side error 2.6 in.
5. **Speeds** are mid-stroke at PWM 200 with the leg hanging; no slowdown under load is modelled (the knee crawled
   ~3 mm/s lifting the outstretched leg at PWM 128).
6. **The fine-tune's scope.** Walk-handover starts only (table / random-fold / ground starts still place legs with the
   legacy hip-plate model, `sn_table_core`); the walker in the loop is c1, trained on the legacy leg (off-distribution);
   the campaign's K-gate eval rows replay legacy env stamps, so §c compares the trainer's own per-stand records, not
   K1–K6.
7. **Mass model**: link masses are the legacy measured 26.2 lb legs with the SLA08 booked to the hip and the knee
   actuator on the hip link (it rides on the femur); the real plate looks ~1.7 in shorter and ~0.5 in wider than CAD.
8. **Yaw cam** (out of this job's scope, logged): the measured FL swing (−10.6 … ~+41–44°) and quick-return timing (0.63–0.65
   of a turn front → back) agree with the sim's cam model (−10 … +40°, 0.639); the cam has ~25–28 counts (~9–10° of
   crank) of backlash the sim does not model.
9. **Instruments / guards**: the contact sensor does not report the tibia–body contact (the knee motor saturating is how
   the sweep sees it); `crab_hex_foot_fk` and `sn_table_core` load private copies of the dimensions module that the scene
   guard does not cover (sh_kin now refuses an unexpanded plant); a pre-set `KRABBY_HEX_SPAWN_Z` overrides the plant's.
10. **Task 4 lock.** `crab_hex_dimensions.py`, `crab_hex_linkage.py`, `observations.py`, `crab_hex_scene_cfg.py` and
   `crab_hex_phases.py` changed, so the Task 4 pipeline lock's code_sha moves: **a relock is due at merge**. The stand
   scripts changed too (`sh_kin`, `sh_core`, `sh_dagger*`, `sh_starts`, `sn_dagger_spec`): stamps that record their shas
   (e.g. the video recorder's REFERENCE_CHECKS) need fresh pins. One pre-existing unit failure
   (`test_rod_speed_dr_campaign::test_fx_verdict_layer_on_recorded_sweep_stamps`) fails at the base commit too.

## (e) Branch state

- Branch `robot-stand-network-retrain` (local, not pushed), cut from `robot-stand` @ 5fb6439b. Work through `0f120bad`;
  this report's final section is the commit on top of it (`git log -1` on the branch).
- Main commits: 194bcf87 / 4cbe9e00 (the cherry-picked hip commits), 70555412 → f692c0f1 (the measured-leg plant through
  refit v3 and the raised plate), 0a46953c (stand pipeline on the measured leg + refit v4), 22bd8a51 (trainer fixes),
  0f120bad (fine-tune results).
- Tests: the crab-hex / stand / fault / Task 4 unit suite — 4974 passed, 3 failed, all three failing identically at the
  base commit 5fb6439b (`test_rod_speed_dr_campaign::test_fx_verdict_layer_on_recorded_sweep_stamps`,
  `test_task4_pipeline::test_student_full_block_records_the_tracking_watch` and `::test_retarget_tstar_on_a_copy_of_the_
  recorded_f19_and_r18_runs`: recorded raw files they read are gone).
- Not done here (Nick's sync points): merging into `robot-stand`, pushing, the Task 4 relock, a bake.
- Outside git: the fine-tune and smoke runs live in the MAIN checkout's `parkour/outputs/omni_plan/stand_height_stand1/`.

