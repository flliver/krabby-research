# REQ stand1 — measured leg geometry and a stand-network fine-tune (2026-11-24)

Card job from the robot-laptop session, posted by the desktop build host. Job branch `robot-stand-network-retrain`, cut from
`robot-stand` @ 5fb6439b. Nick steered every decision point. The decision log, with every DATA reply from the laptop, is
[CHARTER.md](CHARTER.md). Nothing is merged into `robot-stand` or pushed; nothing is baked into `policy/`. Corrected after
the build host's check of dcb270af (§f lists what changed).

**Result in one line:** the sim now has an opt-in plant `A15+B_hw1124` whose leg matches the robot measurements within
~1–2.6 in at the ruler poses and reproduces the belly-contact facts. A short, force-free fine-tune of the stand net of
record on it is §c. By statics, standing on six feet needs ~490–690 N per rod over the stand range against the ~500 N
rating (only a crouch near 0.60 m is at the rating), and a tripod ~1.5–2.0 kN; the hip mounts visibly flex (§d). So this
sim net is a kinematic reference, not something to run on the robot as is.

## (a) Geometry changes (before → after)

The measured leg is a new named plant, `KRABBY_PLANT=A15+B_hw1124` (USD
`assets/variants/crab_simple__splay15_axis2p5in_body194lb_hw1124.usda` + `KRABBY_LEG_GEOMETRY=hw_2026_11_24` +
`KRABBY_HIP_ACTUATOR=yh8_500` + `KRABBY_HEX_SPAWN_Z=0.940`). The new settings do nothing when unset: the legacy leg
geometry, linkage and stand kinematics are bit-identical (unit tests pin the linkage; the host's check matched 50 linkage
and 9 sh_kin output hashes against the base), and the 8 earlier variant USDs regenerate byte-identical. **The default
plant is not unchanged, though:** the cherry-picked hip commit 194bcf87 (Nick's call, with 4cbe9e00) moves
`assets/crab.usda` — plant A15+B, the one every policy of record names — from a 350 to a 194 lb body; the old bytes live
on as `A15+B_350lb`, and main and `robot-stand` still have 350 lb. What that breaks and the decision it needs before a
merge: §d item 11.

| Quantity | Legacy plant (every trained policy) | Measured leg `A15+B_hw1124` (refit v4) | Source |
|---|---|---|---|
| Femur pivot: out of the side wall / vs the belly | 2.5 in / 3.25 in below (CAD) | 3.04 in in the leg plane (2.94 in from the wall at the fitted 14.7° leg yaw; DATA y1 measured 13.2 ± 2.5°) / **2.56 in ABOVE** | DATA p1 (corrected), h3 tape |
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
| Settled height at the zero action / spawn | 1.064 m / 1.085 m | **0.913 m** (the frozen H_SETTLED) / 0.940 m | Isaac settle test (§c) |

Note 1 — the hip. The measured hip triangle (rod pin 4.5–4.75 in, plate anchor 15.75–16 in from the femur bolt, rod
330 → 530 mm) cannot reproduce the femur angles the tape, phone and square measured: pinned at the bolt it turns 43–48°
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
| D (1069, 157) | (−16.5, −6) | (+1.9, +0.3) | (−0.4, −1.1) |

The generated USD in Isaac reproduces the plant's numpy forward kinematics exactly at all four poses
(`results/pose_check_isaac.json`, run on the v4 plant; the Isaac script reads the toe 31.3 in down the tibia axis and
leaves out the fit's ~1 in sideways toe offset, so its raw numbers sit ~0.5-1 in from the table's). B's side error (+2.6 in)
is the one above 2 in; with the measured leg yaw (y1) it can no longer hide in the fit's yaw term.

Direct measurements the refit reproduces: femur angle at hip 0 / 478 / 482 / 612 / 846 / 1069 within 1.6 / 1.0 / 2.3 /
1.8 / 1.7 / 2.9° (the 1069 square read 65°, the tape 69°); six tibia inclinations within 4.7°; the knee anchor
(17.14 in), pivot and leg yaw within their errors, the rod travel within ~1σ (0 → 846: 1.06σ). The knee four-bar runs
6.9 / 5.2 / 3.2° below the interior angles read at knee 508 / 608 / 706 counts (femur and tibia both read; against the
tibia directions alone, which do not depend on the femur reading, 4.7 / 3.4 / 1.5°): a shape limit of the four-bar,
~1–3 in at the toe.

Contact facts (Isaac sweeps of the hip 0 → 1069 at fixed knee on the v4 plant, `scripts/pose_check_isaac.py`): with the
knee curled the tibia starts pushing the knee off its target between hip **906 and 938** counts (knee 0: the coarse
trace's last clear and first displaced rows) and between **972 and 999** (knee 24); the knee lags its target by > 1°
from 954 / 1011 counts. Robot: contact at 941–1003 with the knee curled; the numpy fit: 932 / 1005. With the knee at
157 / 175 the full sweep clears the belly by 7.05 / 8.42 in — robot: no contact, "lots" of clearance. (The first plant,
with the CAD pivot and plate, missed both: its plate blocked the curled tibia.)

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
torch linkage < 1e-12); settled height **0.913 m** from an Isaac settle test (`scripts/settle_isaac.py`: an earlier run
read 0.9097 m, plus the 3.7 mm the same test reads low on the legacy plant, frozen as H_SETTLED 0.9134; the rerun committed
as `results/settle_hw.json` reads 0.9095 m, 0.2 mm lower, and H_SETTLED stays at the value the fine-tune used); height
range **0.602–1.289 m** (`facts_hw1124.json`: the legacy hip-room rule for the floor, knee room for the top, no force
cap); the trainer's `SN_PLANT` override, a phase-aware hip-rod deviation, `SH_KEEP_HEIGHT_COL=1`, walk-handover starts
only, and a trainer fix so a refusal / traceback prints before Kit's close() swallows it. The first smoke exited rc 0
silently; the second died on a ValueError building the legacy-plate pose bank (`max_clear_knee_fold`), fixed by the
walk-only placeholder bank. Smoke 3 (`SH_HW1124_FT_smoke3/smoke.json`): 25 / 33 checks PASS; the 8 others need ≥ 1
table / ground / random start, which this walk-only run excludes by design (their walk-side values were healthy).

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
  each knee rod at ~0.96–1.03 kN (`results/settle_hw.json`) — 2–3.5× the 500 N rating, 2.7× the best-posture six-foot
  statics at that height (639 N, §d item 1) and 2× the statics of the neutral posture itself (849 N at hip 534 / knee
  390 counts). The rest is presumably the horizontal foot forces the six legs push against each other through friction,
  which the PD stance does not minimise (inferred, not measured). The fine-tuned net stands like this; it is a kinematic
  reference for the measured leg, not a net for the robot.
- Not covered: stand-up from tables / ground (starts not ported), the K1–K6 gates, the hand-back to a walker trained on
  this leg (c1 is legacy).

## (d) Open risks

1. **Force — central.** The robot's hip and knee actuators are the YH8-523D class (500 N rating). Statics on the plant
   itself (`scripts/statics_v4_plant.py` → `results/statics_v4_plant.json`: refit v4 through the sim's own linkage, the
   link masses and footpad box read from the plant USD, load at the pad's lowest corner; 159.3 kg = 194 lb body + six
   11.9 kg legs; body level, the best posture per height, the larger of the hip and knee rod forces):
   - six feet, even load, vertical forces: **493 N at 0.60 m**, 557 N at 0.70 m, **639 N at the 0.913 m neutral**,
     667 N at 1.064 m, 692 N at 1.35 m. Floor friction (μ 0.45, the sim's plywood, or 0.8) lowers these by ≤ 8 %
     (464 / 551 / 633 / 632 / 648 N at μ 0.45);
   - without batteries (139.3 kg): under 500 N up to ~0.74 m (422 N at 0.60 m, 495 N at 0.74 m), 549 N at neutral;
   - alternating tripod, vertical forces: the lone middle foot carries 44–48 % of the weight, so the worst rod needs
     ~3× the six-foot figure — **1.55–2.0 kN** over 0.60–1.35 m with the middle leg free to take its own posture
     (1.61–2.23 kN with every leg in the same posture). The host's reviewer reached a 1.15 kN low end only in an
     idealised case — corner-leg cam yaw anywhere within ±25° with the corner feet 0.10–0.15 m out, the full μ 0.8
     friction cone, and the out-of-plane foot force (up to ~285 N) carried free by the yaw cam — a floor, not a stance;
   - sensitivity: the bare tibia tip instead of the pad corner adds ≤ 3 %; ignoring the legs' own weight adds 12–15 %.

   The sim limits a rod only by speed plus a holding cap, never by force, and this fine-tune is force-free (Nick's call),
   so the net uses postures and stances the robot cannot hold: on six feet only a crouch near 0.60 m is at the rating,
   and a tripod needs ≥ 3× it. The bench push / hold force (MEAS f1) is on hold. (Superseded: the first version of this
   report gave ~680 / 795 / 1090 N from `statics_refit_prelim.json`, computed on the preliminary fit `refit_leg.json`
   with the bare toe and no leg weight; its 795 N row was at 1.064 m, not the neutral.)
2. **Hip mounts.** The FL hip actuator's mount bolts flex visibly and elastically holding just the hanging leg
   (~115–150 N of rod load) and are slightly flexed even at the curl end; standing asks 4–6× that. The femur gives ~2°
   under the leg's own weight; under stance load (reversed, 4–6×) a linear mount could put it ~8–12° off the fitted map
   (extrapolation, unmeasured). Treat mount stiffness and strength as a limit alongside the rating.
3. **The hip linkage is equivalent, not physical** (note 1). Speed and force map correctly only for a rigid joint, and
   only to ±7–15 % in moment arm against the measured angle map (past 846 counts the shape is the fit family's). If the
   real lever is the measured 4.75 in, rod forces are ~22 % above what the equivalent model implies.
4. **Knee map** 3.2–6.9° below the interior angles read at 508–706 counts (§b); pose B's side error 2.6 in.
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
10. **Task 4 lock and pins.** The lock's code_sha moves 6cbd66e4 (base 5fb6439b) → 8bdb4da6 (dcb270af) → **2760fcea**
   (32c65a97, which edits a comment in `crab_hex_dimensions.py`; the report-only commit after it leaves it there);
   eval_sha is unchanged (29668608). The base
   was already off the lock (lock 9376f6b1), so **a relock is due at merge** either way. Code-bearing files changed:
   `crab_hex_dimensions.py`, `crab_hex_linkage.py`, `observations.py`, `crab_hex_scene_cfg.py`, `crab_hex_phases.py`,
   `crab_hex_omni_phases.py` (passes the plant's env through) and `assets/crab.usda`. The lock's files map pins 8 files
   that changed: `assets/crab.usda`, `sn_dagger_spec`, `sh_core`, `sh_dagger`, `sh_dagger_core`, `sh_dagger_spec`,
   `sh_kin`, `sh_starts`. Of the stand scripts, the video recorder's REFERENCE_CHECKS enforces only `sh_core` (already
   stale at the base) and `sh_kin` (newly stale); those tests skip rather than fail, so the pins need refreshing at merge.
11. **The default plant's body mass — Nick's decision before any merge** (host check). With 194bcf87 the default plant
   A15+B is a 194 lb body, but the policies of record were trained on 350 lb (now `A15+B_350lb`) and every manifest,
   README and preset still names A15+B: the forward `manifest.yaml` and its `mdp_pins` usd_path, the omni
   `manifest.yaml`, `policy/README`, the sideways README. `sn_dagger_spec` defaults to A15+B and its `SN_PLANT` whitelist
   refuses `A15+B_350lb`. sh_kin's default statics follow the new mass (foot load 376 → 260 N;
   `static_rod_forces_at_h(1.064)` (1633, −1396) → (1084, −959) N), so `sh_facts` can no longer reproduce the committed
   stand `facts.json`, and `crab_hex_phases`' reverse lookup now labels `crab_simple__splay15_axis2p5in.usda` as
   `A15+B_350lb`. The unit tests pin the new mass, not identity (`test_crab_hex_usd_generation.py`). Either keep 194 lb
   and repoint the manifests, READMEs and the whitelist to `A15+B_350lb`, or keep 350 lb as the default on `robot-stand`.

## (e) Branch state

- Branch `robot-stand-network-retrain` (local, not pushed), cut from `robot-stand` @ 5fb6439b. Work through `0f120bad`,
  the report at dcb270af, and the corrections of §f as the commit on top of it (`git log -1` on the branch).
- Main commits: 194bcf87 / 4cbe9e00 (the cherry-picked hip commits), 70555412 → f692c0f1 (the measured-leg plant through
  refit v3 and the raised plate), 0a46953c (stand pipeline on the measured leg + refit v4), 22bd8a51 (trainer fixes),
  0f120bad (fine-tune results), dcb270af (report), then the corrections.
- Tests: the crab-hex / stand / fault / Task 4 unit suite — 4974 passed, 3 failed, all three failing identically at the
  base commit 5fb6439b. `test_rod_speed_dr_campaign::test_fx_verdict_layer_on_recorded_sweep_stamps` fails on
  `tp_row.json` paths its stamps pin to the dr-stress-sweep worktree (`rsd_lib.row_problems`; the stamps and raw files
  exist); `test_task4_pipeline::test_student_full_block_records_the_tracking_watch` and `::test_retarget_tstar_on_a_copy_
  of_the_recorded_f19_and_r18_runs` lack their R18 raw files. The host's rerun of all of `tests/unit` at dcb270af vs the
  base: 7,025 vs 7,004 passed, the same 81 failing or erroring at both, all 23 new tests passing.
- Not done here (Nick's sync points): the default-plant mass decision (§d item 11), merging into `robot-stand`,
  pushing, the Task 4 relock, a bake.
- Outside git: the fine-tune and smoke runs live in the MAIN checkout's `parkour/outputs/omni_plan/stand_height_stand1/`.

## (f) Corrections after the build host's check of dcb270af

The host checked dcb270af against its results files, reran `tests/unit`, recomputed the statics without seeing this
report's numbers, and reviewed what changes by default. Its training, settle-force and height-range checks confirmed §c.
Changed here, each verified against the files before editing:

- §a: the default plant is NOT unchanged — 194bcf87 moves A15+B to a 194 lb body (new §d item 11). The first version
  said every default path was bit-identical.
- §d item 1 (and the one-line result): the statics are recomputed on the plant itself (`statics_v4_plant.py`, new); the
  first version's numbers came from the preliminary fit, and its "a tripod doubles it" was wrong (≈ 3×: the middle foot
  carries about half the weight). "Cannot hold its weight at any stand height" was too strong.
- §d item 10: `crab_hex_omni_phases.py` and `assets/crab.usda` added to the changed files, the hash chain and the pinned
  files listed; §e: the causes of the three pre-existing failures (one is a pinned worktree path, not missing data).
- Numbers: pivot 2.94 in from the wall at the fitted yaw; toe D height −1.1; knee gap 3.2–6.9° (also in the
  `crab_hex_dimensions.py` comment and `docs/crab-hexapod-plant.md`, with the v4 knee range 19.5–132.8°); note 1's
  43–48°; the settle rerun's 0.9095 m; smoke 3 for the 25 / 33; the contact onsets as a bracket; rod travel 1.06σ.

