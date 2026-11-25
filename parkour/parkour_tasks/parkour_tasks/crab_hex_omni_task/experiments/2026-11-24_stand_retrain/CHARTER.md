# Stand retrain on the measured leg — CHARTER (decision log)

Card job **REQ stand1 (train)**, posted by the desktop build host for the robot-laptop session on 2026-11-24.
Job branch `robot-stand-network-retrain`, cut from `robot-stand` @ 5fb6439b. Nick steers. Nothing is merged into
`robot-stand` or pushed from this job; those are Nick's sync points.

Goal: bring the sim leg in line with the 2026-11-24 robot measurements (`docs/leg-geometry-measurements-2026-11-24.md`,
fit `../2026-11-24_leg_geometry_fit/`) and retrain the stand network (campaign `2026-10-11_stand_network` /
`2026-10-13_stand_height` recipe) on it, compared with the stand nets of record `policy/rt_stand_net/` (SH_RT
model_5000, SN_RT model_4000).

## Log

- **2026-11-24 13:5x — branch.** `robot-stand-network-retrain` @ 5fb6439b. The branch's femur-mounted-knee unit tests
  re-run on the desktop: 183 passed (`test_crab_hex_knee_mount`, `test_crab_hex_linkage`, `test_rod_speed_dr`).
- **Measurement requests sent to the laptop** (MEAS k1 knee angle at 300/500/600/700/779 counts; h1 hip actuator body,
  pin-to-pin and anchor/pin positions; p1 femur pivot position; a1 rod speeds at PWM 128/200). ACKed; DATA pending.
  Why k1 first: standing at ~1.06 m needs the knee near 500 counts, where the fit is prior-only.
- **Nick, Q1: cherry-pick both hip commits** from `feat/plant-mass-500n-hip` → 194bcf87 (f406412e: body 350 → 194 lb
  on the main plant, `A15+B_350lb` / `A15+B_nobatt` / `A15+B_yh8hip` plants, `KRABBY_HIP_ACTUATOR`) and 4cbe9e00
  (0ad2f83e: sh_kin follows the hip anchor). One conflict in `crab_hex_linkage.py` (comment + knee-mount block),
  resolved keeping both. Crab-hex unit suite after the picks: 3054 passed, 20 skipped.
- **Nick, Q2: the measured geometry is a NEW NAMED PLANT** (`A15+B_hw1124`), opt-in; defaults stay bit-identical so the
  policies of record and the Task 4 lock replay unchanged. (Corrected after the host's check: the leg code is
  bit-identical, but Q1's 194bcf87 already moved the default plant A15+B to a 194 lb body; REPORT §d item 11.)
- **Nick, Q3: the robot's hips are the YH8-523D with the plate anchor moved** (the 2026-11-16 re-drill). Consistent
  with the fit: moving the anchor along the rod line while shortening the rod leaves the angle map unchanged to ~1 mm,
  so the fit's 20.7-in anchor / 438-mm rod is the kinematic equivalent of the real layout. The sim uses the fit's
  numbers; MEAS h1 will give the real anchor (moment arm within a few percent).
- **Statics (scratch, numpy on the fitted leg; 159.3 kg = 194 lb body + 6 × 11.88 kg legs).** Best posture per body
  height, load even on 6 feet, foot friction allowed (μ ≤ 0.5): BOTH rods need ≥ ~600 N at a 0.70 m body-centre
  height, ~825 N at 1.064 m, ~1040 N at 1.35 m; a tripod doubles it. Friction barely helps (hip and knee torques move
  together with the horizontal foot force). Against a 500 N rating the robot cannot lift its body on 6 legs at any
  height, by these numbers; at 128 kg (no batteries) ~480–660 N, marginal at the lowest heights only.
- **Nick, Q4 (rod force): "Geometry now, measure force first".** Build the measured plant, the pose check and the fable
  geometry review now; get the real push force and the static hold (MEAS f1: stall push into a scale at PWM 128 / 200,
  powered-off creep under load) BEFORE choosing the force model and training. MEAS f1 sent; ACKed.
- **Measured plant built** (`KRABBY_LEG_GEOMETRY=hw_2026_11_24`, plant `A15+B_hw1124`): see `REPORT.md` §a once
  written; `results/geometry_table.json` has the before/after numbers.
- **Measured plant v1 committed (70555412)**, from the first fit: hip -68.0 .. +70.7 deg, knee interior 8.0 .. 133.7
  deg, femur-mounted knee, YH8-class 500 N / 33 mm/s on both. Pose check v1 (`results/geometry_table.json`, numpy FK;
  `results/pose_check_isaac.json`, the generated USD in Isaac, root pinned, gravity off): Isaac reproduces the FK to
  0.01 in; vs the ruler at the fit's reference point B (+0.8, +0.3), C (-0.6, -1.4), D (+2.0, +0.4), A (-1.5, -2.4)
  in. Hip sweeps: knee 157 / 175 clear the belly by 4.5 / 5.6 in (fit 4.6 / 5.7). Knee 0 does NOT reproduce the belly
  contact: the folded tibia meets another link first (355 N unfiltered contact, the knee pushed 10-15 deg open), and the
  belly gap bottoms at 1.0 in near hip 976. Superseded by the measured pivot (below).
- **DATA p1 / h1 (laptop, 2026-11-24): the femur pivot is 3.75 in outboard and 2.5 in ABOVE the belly** (the CAD and
  the first fit: 2.5 out, 3.25 below; 5.75 in higher). Hip triangle at count 0: PA 15.75 in, PF 4.75 in, A-F 13.0 in
  (330 mm = the YH8-523D's datasheet retracted length). Inconsistency found: at 5.33 counts/mm the rod would reach
  530.8 mm at 1069 > PA + PF = 520.7 mm (past dead centre); at the hip's rough 5.5 counts/mm it is 3.9 mm short, inside
  ruler error. MEAS h2 sent (pin-to-pin at the extend switch).
- **DATA h1-femur: femur 40.6 deg above horizontal at hip count 0** (phone along the femur edge; sigma 3 deg because
  the edges taper ~7 deg). Photo estimates (+-5 deg): anchor ~7.5 deg inboard of vertical, femur pin ~6 deg below the
  centreline, curl-stop knee ~15 deg; femur pivot-to-knee 27.6 in in the photo vs CAD 23.0 is UNVERIFIED (tape pending;
  23.0 kept).
- **Refit (preliminary, `scripts/refit_leg.py`, `results/refit_leg.json`)** on the measured pivot + triangle + femur
  angle + poses + contact facts: hip -43.6 deg at count 0 -> +65.2 at 1069; knee interior 18.7 deg at the curl stop,
  41.8 at 157, ~84 at 500 (prior-driven above ~175); poses within 1.5 in (A now fits: +0.4, +0.3). Tension: the hip
  scale goes to 5.78 counts/mm (prior 5.33 +- 0.25) to stay clear of dead centre; h2 settles it. The plant is NOT yet
  rebuilt on the refit: waiting for h2, the femur angle at ~600 and k1.
- **Statics on the refit leg** (`results/statics_refit_prelim.json`): 6 feet ~680 N at 0.70 m, ~795 N at 1.064 m,
  ~1090 N at 1.35 m (194 lb body, 159 kg). Correction to my message to Nick: without batteries the robot is 139 kg
  (sim legs 11.9 kg each), not 128 kg: ~600-950 N, still above 500 N at every height.
- **Plant code made pivot-aware (8e1b2eaa)**: pivot and hip counts/mm are per-geometry, so the refit drops in as numbers.
- **DATA h1-femur-600: femur +3.5 deg at hip 612** (knee 163; phone asked to be centred). Refit: count 0 -> -45.4 deg,
  612 -> ~+5.1 (50.5 deg of rotation vs the measured 44.1). Consistent if the 40.6 reading carried ~5 deg of edge taper;
  a centred recheck at count 0 was requested. Hip scale still 5.79 counts/mm pending h2.
- **Launch rules (build host, 2026-11-24):** Isaac runs here launch from the worktree's `parkour/` with
  `PYTHONPATH=<worktree>/parkour/parkour_tasks:<worktree>/parkour` (the pose check records `linkage_file` = this
  worktree's). The stand trainers re-insert their own checkout's paths, so they need no PYTHONPATH. Their run dirs go
  OUTSIDE the worktree: `SH_OUT=/home/nickmagus/krabby/krabby-research/parkour/outputs/omni_plan/stand_height_stand1`,
  `SN_OUT=/home/nickmagus/krabby/krabby-research/parkour/outputs/omni_plan/stand_network_stand1`. Ignored inputs are
  referenced in the main checkout by absolute path. Nothing goes into `policy/` without Nick (that is a bake).
- **DATA h2: A-F 21 1/8 in (536.6 mm) at the extend switch, exactly 1069 counts** -> 206.4 mm / 1069 = 5.18 counts/mm
  (ruler; the laptop and I keep 5.33). Triangle broken: AF at 1069 (530.8 at 5.33, 536.6 as read) > PA + PF (520.7 mm)
  by 10-16 mm. Refit with h2: PF stretched to 5.07 in (+2.7 sigma) and still 0.35 in short at 1069; hip map ~-46 -> +66
  deg. Hypothesis sent: the rod is on the femur's OUTER hole (5.86 in; the CAD has 4.74 / 5.86), which would fix the
  triangle and the 44 deg (not 50) rotation over 0->612. The laptop is re-measuring A-P / P-F at full extension.
  Speed (PWM 128, leg hanging): 0->612 ~65 counts/s (12 mm/s), 612->1069 ~36 counts/s (6.8 mm/s) mid-run.
- **DATA h1-remeasure at hip 1069:** A-P 16.0 in (15.75 at count 0), P-F 4.5 in (4.75), inner hole of the 4.74 / 5.86
  pattern (not yet confirmed). Sum 20.5 in still < AF 21 1/8. Laptop hypothesis: the AF readings were pin edge to edge
  (+ one pin diameter, ~3/8-1/2 in); that would put count-0 centre-to-centre at ~318-321 mm, below the YH8-523D's
  330 mm datasheet length, so how each AF was read and the pin diameter are asked. Refit held until answered.
- **Isaac hygiene:** two pose-check runs hung in Kit's close() after writing results (one timed out, overlapping the next
  run's start); the second was stopped by PID (SIGTERM). DerivedDataCache 17 GB, kit logs show no datastore corruption.
  The script now exits 60 s after its results are on disk (2c29fc16).
- **DATA h1-method:** both A-F readings (13.0 in, 21 1/8 in) were outer edge to outer edge of the pins (~one pin diameter
  long each); the 206.4 mm stroke is unaffected. Pending: pin diameters, and whether A-P / P-F were edge readings too
  (if so the triangle gap widens by one pivot-pin diameter rather than closing; noted to the laptop).
- **DATA h1-method2:** A-P and P-F were same-side edge to same-side edge (~centre to centre); A-F outer edge to outer
  edge. Refit with PROVISIONAL 3/8 in actuator pins (A-F centre = read - 0.375 +- 0.125 in): hip -46.2 deg at count 0 ->
  +63.4 at 1069 (stable within ~3 deg across every refit variant today), 5.41 counts/mm, dead-centre margin 8.6 mm, all
  poses within 1.6 in. Remaining tension: the model rotates ~50 deg over 0->612 against the measured 44.1 (PF pulled to
  5.13 in); the centred count-0 femur recheck and the real pin diameters are pending. Laptop moves on to k1, a1, f1.
- **DATA h1-offset + STRUCTURAL FINDING (laptop, Nick):** P sits 1-2 in off the A-F line at full extension (the refit's
  triangle gives 1.6 in: consistent). The FL hip actuator's MOUNT BOLTS VISIBLY FLEX holding the hanging leg at full
  extension (motor idle, leg on the self-locking screw). By the refit, holding the hanging leg (femur + tibia + knee
  actuator, knee ~163) needs only ~115-150 N on the hip rod (highest near count 600; arm ~41 mm/rad at full extension).
  Standing needs ~600-800 N per hip rod on 6 feet, i.e. 4-6x that: mount stiffness and strength join the 500 N rating as
  an open structural risk for the force model. f1 is on hold on that leg until Nick inspects the mounts.
- **DATA mount-inspection:** at hip 604 / knee 163 the hip mount bolts are straight again: the flex was elastic, no
  permanent bend. Still a risk (visible elastic flex at ~115-150 N). k1 next (hip ~475 with a centred femur angle; knee
  300 / 500 / 600 / 700 / ~779). Refit prediction for the femur at hip 475: -6.6 deg. f1 stays on hold on FL.
- **Plant rebuilt on refit v1 (87e54289)** while measuring is paused: measured pivot (3.69 out, +2.45 above the belly),
  hip -46.2 .. +63.4 deg at 5.41 counts/mm, knee interior 18.0 .. 133.6 deg (above ~175 counts provisional), neutral
  hip -1.5 / knee 69.5 deg, spawn 0.910 m. The hip plate stays at the CAD height in the USD (the moved pivot is a moved
  hole). Speed: hip ~12 mm/s at PWM 128 mid-stroke (sim assumes 33 mm/s; PWM 200 pending). DATA mount-inspection-2: the
  bolts are slightly flexed even at the curl ends: mount compliance is a likely real limit on standing force.
- **Pose check v2 (Isaac, refit plant; `results/pose_check_isaac.json`):** vs the ruler at the refit's toe point A (+0.6,
  +0.1), B (+1.7, -0.05), C (-0.25, +0.4), D (+1.0, +0.2) in -- all within 2 in; Isaac = refit to ~0.15 in; the knee
  reaches its command at every pose. Knee 157 / 175 sweeps: no contact, belly gap 5.1 / 6.3 in (refit 5.2 / 6.4; robot:
  "lots" of clearance). Knee 0 / 24 sweeps: NOT reproduced -- the curled tibia meets another link first (unfiltered contact
  from hip ~250 / ~530, up to 850 N, knee pushed 14 / 10 deg open, hip blocked at ~1047), belly gap bottoms at 0.85 in
  near 990. Most likely the hip plate's lower end, which the USD leaves 6.6 in below the belly (CAD); MEAS p2 sent (plate
  extent vs the body).
- **DATA k1 point 1 (hip 482 / knee 296):** femur -8.4 deg (centred; refit v1 said ~-6), knee interior 65.6 deg (62.6-68.6;
  refit v1 said ~58 -- the prior-driven region). Ruler-pose cross-check with the measured pivot: knee ~19 deg at count 0,
  ~40 at 157 (refit 18.1 / 43.8). **DATA p2 partial:** the hip plate slants ~5.5 deg, top toward the robot's centre; axis
  asked (in the leg plane = already captured by the measured anchor / pivot; fore-aft = a tilted yaw or pitch axis the sim
  lacks). Refit v2-draft (`results/refit_leg.json`, not in the plant): knee 300 -> 62.9, 500 -> 88.4, 779 -> 141.4 deg;
  hip -47.5 .. +66.3; the leg-plane yaw term drifts to -22 deg to absorb B's ~2 in side mismatch (a sign of an unmodelled
  lateral effect). The plant stays on refit v1 until k1 has its remaining points and the slant axis is known.
- **DATA pivot CORRECTION (Nick):** pivot 3.0 in outboard (the 3.75 was read on the far side of the hinge mount), 2.65 in
  above the belly; plate anchor ~1.0 in outboard of the wall (~2 in inboard of P). Refit draft with it
  (`results/refit_leg.json`): anchor (-1.9, +15.6) in from P, hip -47.6 .. +66.6 deg, knee 18.6 / 44.2 / 88.7 / 141.5 deg
  at 0 / 157 / 500 / 779, poses within 1.7 in (D +0.4 / 0.0). The leg-plane yaw sits at ~22 deg (splay 15 + ~7 of cam),
  plausibly real; MEAS y1 (plan-view leg yaw during poses A-D) sent. Plant still on refit v1 (pivot 3.69 / +2.45).
- **DATA p2 (lean): in the leg plane** (no new axis): the A-P line is 5.5 deg off vertical, A toward the body (~1.5 in
  inboard of P, ~15.8 in up). Entered as A_dir -5.5 +- 1 deg and u_A -1.5 +- 0.25 in. Plate dimensions and y1 pending.
- **DATA k1 point 2 (hip 0 / knee 296):** femur -40.5 deg centred (the 40.6 edge reading was fine), knee interior 69.25
  (66.5-72.0); knee 296 read 65.6 at hip 482 and 69.25 at hip 0 -- inside the edge spread: consistent with the uncoupled
  knee. **Conflict:** the phone's offset-free rotations are 32.1 deg over hip 0 -> 482 and 11.9 over 482 -> 612; any rigid
  linkage with the measured triangle gives 44-48 over 0 -> 482 (12-13 over 482 -> 612), and the ruler poses A / C give
  ~40. No plausible lengths reproduce 32 + 12 (a scan of PA, PF, A-F, counts/mm: best 33.5 / 10 with PF 6.45 in).
  Suspects: non-rigid behaviour near the curl end (the flexing mounts), a contact at hip 0, count drift, or the phone.
  MEAS h3 sent (knee-pivot position by ruler at hip 0 and ~482). Refit data updated (centred angles; knee 296 = 67.4 +- 2);
  no refit until h3 decides which data to trust.
- **Laptop reproduces the conflict independently** (PA 15.9, PF 4.6: >= ~46 deg over 0 -> 482; 32 deg would need PF ~6.6 in).
  Hip count drift ruled out: 0 -> 482 -> back to the curl switch read exactly 0 after 482 edges. h3 (knee-pivot position
  by ruler) in progress at hip 0 / knee 508, the second point at hip ~482 after the knee series.
- **DATA k1 point 3 (hip 0 / knee 508):** femur -40.0 (centred), tibia centreline 39.75 below horizontal, toe outboard;
  interior 100.25 by the phone. Interior angles at hip 0 inherit the disputed femur reading, so the refit now takes the
  RAW tibia direction (knee -> toe vs gravity) and supplies the femur from its own hip model. Knee 296's tibia direction
  moved 35.75 deg between hip 0 and 482: with the uncoupled knee that is the femur's own rotation (phone femur 32.1; the
  rigid triangle 44-48). Refit draft: tibia directions within 2.6 deg; knee 300 -> 65.6, 500 -> 91.6, 779 -> 146.4; femur
  at hip 0 -45.5 (phone -40.5). Waiting on h3.
- **DATA k1 point 4 (hip 0 / knee 608):** femur -40.5, tibia 28.25 below horizontal (direction 331.75); h3 try 1: nothing
  touches at hip 0; the knee-to-belly-corner diagonal (27 in) can't discriminate 40.5 from 47.6 deg; the laptop is taking
  floor heights of both pivots + the pivot-to-pivot length instead.
- **DATA h3 at hip 0 (tape) CONFIRMS the phone:** hip pivot 36.5 in / knee pivot 51.5 in above the floor (table 34 in ->
  pivot 2.5 in above the belly), femur 23.0 in pivot to pivot (CAD confirmed) -> femur 40.7 deg up (39.6-41.9). The rigid
  triangle as measured is therefore wrong somewhere. **k1 point 5** (hip 0 / knee 706): tibia 16.25 below horizontal
  (direction 343.75). Refit on all angle data with the triangle as measured (`results/refit_leg.json`): cost 32.5,
  femur off 2.4-3.5 deg. Variant with the triangle's side lengths loosened (`results/refit_leg_tri_loose.json`): cost 15.9,
  every angle within ~2 deg, PF = 6.13 in and PA = 14.63 in (measured 4.5-4.75 / 15.75-16.0) -- the angles want the rod
  ~6 in from the pivot, i.e. the CAD's OUTER femur hole (5.86 in). Asked: which hole carries the rod eye (P to that pin),
  then h3 at hip ~482 and the knee switch point. Refit pin-radius bound widened to 8 in.
- **DATA k1 point 6 -- k1 COMPLETE:** knee switch at 785 counts this session (plant uses 779; 779-790 seen); tibia 6.75 deg
  below horizontal (direction 353.25), interior 132.75 by the phone. Femur at hip 0 stayed 40.0-40.5 throughout (<= 0.5 deg
  droop). Refit with all six tibia directions -- the KNEE MAP IS SETTLED and independent of the hip-triangle question:
  both variants give 19 / 48.5 / 68 / 93 / 105-106 / 132-133 deg at 0 / 157 / 300 / 500 / 600 / 779-785 counts (within
  ~1.5 deg of each other), tibia residuals 2-4 deg. Hip maps of the two variants (as-measured triangle: PF 5.24, cost 35.5;
  loosened: PF 6.06, cost 19.9) differ by <= ~2 deg over the range; the femur-hole check now mainly decides the hip
  moment arm (~15 %). Plant still on refit v1 (its knee: 41 / 59 / 83 / 134 deg at 157 / 300 / 500 / 779 -- up to ~10 deg
  off at 500); v2 waits only on the hole check.
- **DATA h3 at hip 478 (tape):** femur 7.5 deg up (phone 9.0) -> hip 0 -> 478 rotates 33.2 deg by tape (31.5 by phone);
  the as-measured triangle's ~46 is ruled out. Refits: loosened triangle (PF 6.11, PA 14.65) fits femur -42.0 / -7.2 vs
  tape -40.7 / -7.5 (cost 20.0); as-measured (PF 5.29) cannot (cost 37.8). The femur-hole answer (diagram sent to Nick)
  decides refit v2.
- **DATA hole check (Nick):** the hip rod eye is in the INNER femur hole, 4.75 in from P; the outer hole (5.86 in) carries the
  KNEE actuator's anchor -> knee anchor 17.14 in from the knee, matching the knee refit's 16.8-17.0 from angle data alone
  (now entered as a measurement; knee map unchanged). The hip conflict stands: the femur turns ~0.78 of the pinned-about-P
  bound for a 4.75-in lever (an effective ~6.1 in). Candidates: (1) the femur's real rotation axis is not the measured bolt,
  (2) the anchor moves (mount compliance), (3) the hip counts/mm is ~6.9 (contradicts the 8.1-in A-F stroke). The laptop
  is measuring the exposed rod at 478 (settles 3); I proposed a load test for (2) (femur angle hanging vs leg held up).
- **DATA far end point 1 (hip 846, knee 170):** tape femur +31.4 deg (phone +30.0 hanging, +28.0 with the leg's weight
  lifted by hand: ~2 deg of compliance); exposed hip rod 7.25 in vs 1.125 at count 0 -> 6.125 in over 846 counts = 5.44
  counts/mm (the hip scale matches the knee's: candidate (3) OUT). Rotation vs the pinned-about-the-bolt minimum for a
  4.75-in lever: 0 -> 478 ~9 deg UNDER, 478 -> 846 above, 0 -> 846 2-3 under -- not constant slack, and compliance is only
  ~2 deg, so (1) a rotation axis other than the measured bolt leads (the femur hangs on a hinge on the plate). Refits with
  it: no rigid linkage about the measured bolt fits 0 / 478 / 846 together (as-measured cost 43.4; loosened 28.7 with PF
  5.7, femur misses <= 2.2 deg). Asked: the hinge pin axis relative to the bolt, and what PA / PF were measured from.
  Refit leg-plane-yaw bound widened to -40 deg (cam throw +-25 about the 15 deg splay).
- **DATA far end point 2 (hip 1069 switch):** femur 65 deg down by the square (tape 69.2, weak at that steepness on a mat
  floor). **Hip rod exposed** 9.0 in at 1069 (1.125 at 0): 200 +- 3 mm; the actuator **label says 203.2 mm** stroke, so
  5.26 counts/mm (weighted over the ruler). The hip angle is now measured directly at 0 / 478 / 482 / 612 / 846 / 1069.
- **Decision (mine, reversible): the plant's hip linkage becomes an EQUIVALENT four-bar** fitted to the measured femur
  angle vs counts and the measured rod travel. For a rigid one-DOF joint, virtual work makes torque per rod force = rod
  travel per radian, which the angle map and the counts/mm fix whatever the real axis; the measured triangle (4.75-in pin,
  ~15.9-in anchor pinned at the bolt) cannot reproduce the angles and is kept out of the hip fit. Caveats: ~2 deg of
  compliance under the leg's weight is not modelled; if the real lever is shorter (4.75 in), rod forces in the statics should
  be read with the measured triangle as a cross-check.
- **Refit v2 FROZEN** (`results/refit_leg_v2.json`, data `results/refit_data_v2.json`): hip -42.3 / -20.7 / 4.1 / 24.3 /
  52.4 / 68.5 deg at 0 / 300 / 600 / 800 / 1000 / 1069 (femur data within ~2 deg; the 1069 square 65 vs tape 69 / model
  68.5), knee interior 19.3 / 48.2 / 67.8 / 92.6 / 105.3 / 132.8 at 0 / 157 / 300 / 500 / 600 / 779 (tibia within 4 deg),
  hip 5.27 counts/mm, pivot (2.96 out, +2.57 above the belly), poses within 1.6 in. **Plant moved to v2**: neutral hip
  -1.7 / knee 79.1 deg, spawn 0.940 m; tests pin v2; USD regenerated. The as-measured-triangle and loosened variants stay
  in `results/` for the record.
- **Pose check v3 (Isaac, v2 plant; `results/pose_check_isaac.json`):** joints reach their commands; vs the ruler at the
  refit's toe point (tibia offset tb = 0.66 in not applied by the Isaac script; the refit's own residuals include it):
  A (-0.5, +0.4), B (+2.2, -0.4), C (+2.0, -1.4), D (+0.3, -1.9) in [refit with tb: A (-1.0, +0.7), B (+1.6, -0.4),
  C (+1.5, -1.1), D (+0.5, -1.3)]. Knee 157 / 175 sweeps: no contact, belly gap 6.9 / 8.3 in. Knee 0 / 24: the curled
  tibia still meets another link (likely the hip plate's lower end, MEAS p2 pending) before the belly; belly gap 0.83 in near
  hip ~980 (the robot touches at 941-1003). The script's sweep counts were ~1 % high (it converted with the knee's 5.33
  counts/mm; fixed for later runs; true = reported x 0.989).
- **DATA a1 (FL, leg hanging, mid-run, PWM 200 = the highest in use):** knee out 33.2 / back 33.8 mm/s (current 10-11);
  hip extend 27.8 / retract (lifting) 25.5 mm/s (current 14-17). PWM 128: knee ~10.8-21 mm/s (pose-dependent), hip
  13.8 mm/s; PWM 150 hip retract 15.5 mm/s. Slow-downs where the actuator lifts the outstretched leg (knee 706 -> 785 at
  ~3 mm/s at PWM 128). The plant assumes 33 mm/s loaded on both: right for the knee at PWM 200 unloaded, ~20-30 % fast for
  the hip, and no load derating. To settle with the force model (after f1): hip ~26 mm/s, knee ~33 mm/s at PWM 200, and a
  load-dependent slowdown / DR range.
- **Fable geometry review (fresh context, fable 5.2 high, read-only) of 5fb6439b..a1abe812**, findings and resolutions:
  1. BLOCKER for the retrain: `2026-10-13_stand_height/scripts/sh_kin.py` restates the LEGACY linkage (4.74-in pin, no
     phase, hip-plate knee, 3.0-in lever) and shifts the anchor by the plant's non-physical retracted length; under the
     plant env it gives a wrong posture map without error (TK0 -82.9 deg, U0 1.47 m); also legacy-bound H_SETTLED 1.064,
     h range 0.719-1.346, `sn_dagger_spec.PLANT = "A15+B"`. -> To port before any training (plan step); not done yet.
  2. MAJOR: the USD hip plate at CAD height blocks the curled tibia (overlap from hip ~244 / 752, matching Isaac); raised
     with the pivot, the tibia meets the belly at 928 / 1004 (robot 941-1003). -> **Nick: "Move it now"**: the plate rides
     with the pivot in the generator (bit-identical for the CAD pivot). MEAS p2 still to confirm.
  3. MAJOR: the knee map runs 5-6.6 deg below the phone's interior angles at 508-706. -> Refit v3 drops the stale first-fit
     knee priors (b0 8 +- 5, dk 40 +- 20; lever prior widened to 3.0 +- 1.0): the map barely moves (500 -> 92.7); a probe at
     tibia sigma 1 only shifts the misfit (-3 / +2). It is the four-bar's SHAPE: the residual stays ~3-6 deg at 500-700
     counts (~2-3 in of toe). Recorded as an error band; a lookup-table knee is a possible follow-up.
  4. MAJOR (risk): the equivalent hip is right by virtual work for a rigid joint, nothing at run time uses absolute rod
     lengths except sh_kin; segment-mean moment arms within -13..+7 % of the measured map; past 846 counts the shape is the
     family's. Compliance: the map was fitted hanging (femur ~2 deg down); stance load is reversed and 4-6x larger, so a
     linear mount could put the femur ~8-12 deg UP from the map (extrapolation, unmeasured). -> Report risk.
  5. MINOR: the pivot datum was compared in the leg plane while the ruler reads pu * cos(psi). -> Fixed in refit v3 (pu 3.24
     in in the plane = 2.94 in from the wall at the fitted 25-deg yaw). Pose agreement rests on that fitted yaw (MEAS y1).
  6. MINOR: the current-sense proxy fed |theta_k| into the knee arm; with the 16-deg lever phase that under-reads knee force
     by 7-23 % at 110-132 deg. -> Fixed for the measured leg only (left-convention angle by joint name); legacy unchanged.
  7. MINOR: force and speed not limiting (effort caps 1000 / 400 N m vs 63 N m; hip slew 33 vs 25.5-27.8 mm/s measured).
     -> Speeds set to the a1 measurements (hip 26.6, knee 33.5 mm/s at PWM 200, leg hanging); force waits on f1.
  8. MINOR: transcription / stale comments (pivot-height and stroke notes, v1 numbers in the linkage, dims, generator note,
     MANIFEST; pose-check JSON before the counts fix). -> Fixed; pose check re-run on the v3 plant.
  9. MINOR: guard gaps (foot_fk and sh_kin load private dims copies; a non-table USD path skips the plant check; a pre-set
     KRABBY_HEX_SPAWN_Z wins). -> sh_kin gets a geometry guard in its port; the rest go to the report's open items.
- **Refit v3 FROZEN** (`results/refit_leg_v3.json`, data `results/refit_data_v3.json`) and in the plant: hip -42.3 .. +68.4
  deg (5.27 counts/mm), knee 19.6 .. 132.7 deg, pivot 3.24 in (leg plane) / +2.57 in, plate raised with it; neutral hip -1.67
  / knee 79.1 deg; spawn 0.940 m; speeds hip 26.6 / knee 33.5 mm/s.
- **Pose check v4 (Isaac, v3 plant with the raised plate; `results/pose_check_isaac.json`, with per-sweep traces):**
  poses vs the ruler at the refit's toe point (tb not applied) A (-0.1, +0.3), B (+2.7, -0.4), C (+2.3, -1.5), D (+0.3,
  -2.0) in; the refit's own residuals (with tb) A (-0.7, +0.7), B (+1.9, -0.5), C (+1.7, -1.1), D (+0.6, -1.2). No plate
  contact anywhere (the raised plate is clear). Knee 157 / 175: no contact, belly gap 7.0 / 8.4 in. **Curled-knee belly
  contact REPRODUCED:** the knee holds its target until the tibia is ~0.8 in under the belly at hip ~905-965 (knee 0) /
  ~1020 (knee 24) counts, then the knee motor saturates at its 400 N m cap and is pushed open up to 15 / 10 deg while the
  tibia stays ~0.8-1.0 in from the belly plane (PhysX contact-offset scale) -- the robot touches at 941-1003. Instrument
  gap: the contact sensor reports 0 N for this tibia-chassis contact (filtered and net) though it reported the earlier
  tibia-plate contacts.
- **DATA p2 COMPLETE (Nick):** the hip plate's bottom end is ~flush with the belly (0-0.25 in above), its top 24 in above the
  belly, its outer edge ~5.5 in out from the side wall (CAD: 5.0), and the A-P line leans 5.5 deg in the leg plane. The
  raise is confirmed (CAD had 6.6 in below the belly). The USD now places the plate's bottom end 0.125 in above the belly
  (`dims.hip_plate_center_z_m`; CAD length kept, so its top sits ~25.8 in up vs the measured 24 -- the real plate looks
  ~1.7 in shorter; the 0.5 in of extra width is not modelled).
- **Pose check v5 (Isaac):** poses as v4; no plate contact; knee 157 / 175 clear by 7.0 / 8.4 in; **curled-knee belly contact
  from hip 937 (knee 0) and 998 (knee 24) counts -- the robot's 941-1003.** The geometry step is complete: measured plant,
  pose check, fable review (findings resolved with Nick, sh_kin port open for the retrain).
- **DATA y1 (leg yaw during poses A-D) = 13.2 +- 2.5 deg** -> refit v4 (`results/refit_leg_v4.json`): leg yaw 14.7 (was a
  free 25), pivot 3.04 in in the leg plane; hip / knee maps move < 0.5 deg; pose B's side residual is now exposed (+2.6 in)
  instead of absorbed. Plant moved to v4 (a 0.2-in pivot change).
- **Nick (2026-11-24): "run a short fine tuning run now, force free".** Port done for it (default legacy bit-identical; the
  stand unit tests pass, 333):
  - `sh_kin`: measured-leg branch (equivalent hip linkage with pin phase, femur-mounted knee with the phased lever, no
    coupling), H_SETTLED 0.9134 on that plant; refuses KRABBY_PLANT=A15+B_hw1124 without its expansion; pinned to the torch
    linkage by `test_stand_kinematics_follow_the_measured_leg` (< 1e-12).
  - `settle_isaac.py`: settled root height at the zero action 0.9097 m (hw) / 1.0603 m (legacy plant, whose in-env value is
    1.064) -> H_SETTLED 0.9134 = 0.9097 + 0.0037.
  - `sh_core`: HW_LEG from the env selects `2026-10-13_stand_height/facts_hw1124.json` (h_min 0.602 by the legacy hip-room
    rule at the -42.25 deg stop; h_max 1.289 by knee room, force-free) and H_SETTLED; `hip_rod_dev` applies the pin phase;
    `SH_KEEP_HEIGHT_COL=1` keeps the warm start's height column (the smoke check accepts a kept column).
  - `sn_dagger_spec`: `SN_PLANT` opt-in plant (A15+B default; A15+B_hw1124 the only alternative).
  - `sh_dagger_spec`: walk-handover starts only on the measured leg (the table / random-fold starts use the legacy plate
    model; not ported).
  Run plan: warm start SH_RT model_5000 (6f8b558e) with its height column KEPT, c1 walking every non-stand hold (trained on
  the legacy leg -- off-distribution), the SH_RT recipe (mask arm, seed 19, deadband 0.25, trim branch), 1500 iterations,
  smoke first; run dirs under main's `outputs/omni_plan/stand_height_stand1`.
- **DATA y2 (FL plan-view yaw across the cam swing):** start +13.2, back extreme -10.6 (+-2.5), front extreme ~+41..+44
  (+-5) deg -> a 52-55 deg swing centred ~+16; cam timing at PWM 60: front -> back 0.63-0.65 of a turn. The sim's yaw model
  agrees: 15 deg splay +- 25 deg throw (-10 .. +40, a 50 deg swing) and the Whitworth K = sin 25 deg puts the extremes at
  crank +-115 deg, i.e. 0.639 / 0.361 of a turn. No yaw change made (out of this job's scope; the measured throw is
  ~1-2.5 deg wider per side, inside the readings' error).
- **Smoke SH_HW1124_FT_smoke (rc 0, 11 s, silent)**: Kit's close() ended the process before the trainer's error surfaced;
  run_kit now prints refusals / tracebacks first. **smoke2**: the start state built the legacy-plate pose bank (fails on
  this plant) -> walk-only runs use a neutral-pose placeholder bank. **smoke3**: 25 / 33 checks PASS, the 8 others need a
  table / ground / random start (excluded by design); 1.75 s/iter.
- **Fine-tune SH_HW1124_FT_s19 DONE** (17:29-18:13; main checkout `outputs/omni_plan/stand_height_stand1/runs/`;
  model_1500.pt sha256 57d8e8bbb58982ce14d762f9cccf0423b6cbb248b08dd8baa65799648f899816, model_1000 1c95a6e9...): student its
  1000-1499 reached / homed / fell 0.856 / 0.801 / 0, height error 8.3 / 10.8 mm (mean / p90) vs R_h on the same plant
  0.866 / 0.793 / 0.09 %, 8.1 / 10.2 mm; SH_RT on its own plant 0.843 / 0.791 / 0.36 %, 6.3 / 8.2 mm. The extra error sits at
  commands > +0.15 m (student 17.0, R_h 16.8 mm). MSE 0.0055 -> 0.0011. Recorded code hashes = this worktree's.
- **Settle forces (force-free sim, 0.91 m neutral, 6 feet):** hip rods ~1.70 kN, knee rods ~0.96-1.03 kN each.
- **Pose check v6 (Isaac, v4 plant):** Isaac = numpy FK exactly; curled-knee belly contact from hip 938 / 999 (robot
  941-1003); knee 157 / 175 clear by 7.05 / 8.42 in.
- **DATA y3:** yaw cam backlash ~25-28 counts (~9-10 deg of crank); not modelled (report risk).
- **Host check of dcb270af (build host, 2026-11-24) -> Nick: "Yes, fix it".** Each claim verified here before editing:
  (1) 194bcf87 moves the default plant A15+B 350 -> 194 lb (the "defaults bit-identical" line was wrong; leg code is
  bit-identical) -> REPORT §a + new §d item 11 (Nick's decision before a merge: keep 194 lb and repoint the
  policy-of-record manifests / READMEs / the SN_PLANT whitelist to `A15+B_350lb`, or keep 350 lb on robot-stand).
  (2) The report's statics came from the preliminary fit (`statics_refit_prelim.json`, bare toe, no leg weight, tripod
  split evenly) -> new `scripts/statics_v4_plant.py` on the plant itself (sim linkage, USD link masses, pad corner):
  six feet 493 / 557 / 639 / 667 / 692 N at 0.60 / 0.70 / 0.913 / 1.064 / 1.35 m (host: 499 / 562 / 641 / - / 692);
  no batteries under 500 N up to ~0.74 m; tripod ~3x (middle foot 44-48 % of the weight): 1.55-2.0 kN with per-leg
  postures (host 1.15-2.23 kN; its 1.15 low end is an idealised floor: free corner cam yaw, full mu 0.8 cone, out-of-plane
  foot force carried free by the cam -- host follow-up). (3) Task 4: code_sha 6cbd66e4 -> 8bdb4da6 at dcb270af (recomputed with
  run_candidates.code_sha_at), eval_sha unchanged; `crab_hex_omni_phases.py` was missing from the list; 8 lock-pinned
  files changed (listed). (4) The rod-speed-DR test fails on tp_row.json paths pinned to the dr-stress-sweep worktree.
  (5) Small numbers (pivot 2.94 in from the wall, toe D -1.1, knee gap 3.2-6.9 deg on v4, 43-48 deg, settle rerun
  0.9095 m, smoke3, contact onset brackets 906-938 / 972-999, rod travel 1.06 sigma) -> REPORT §a/§b/§c, the
  `crab_hex_dimensions.py` comment and `docs/crab-hexapod-plant.md`. Record of changes: REPORT §f.
