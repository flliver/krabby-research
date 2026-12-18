# Leg slop: decision log

PLAN.md (rev 2, audited 2 passes; rev 2 not audited) is the plan. Branch `robot-stand-network-retrain-leg-slop` @
0809db28 (the H19 bake), local commits only; nothing pushed, merged or written to `policy/`.

## 2026-11-30

- **Plan requested** by Nick through the laptop session: "lets ask the stand net retraining session to make a plan to
  model the flexible sloppy legs". Direction: "build the slop in based on the logs and make it variable since it is
  unlikely to stay consistent across even different runs of the same robot. dont rely on precisely measures
  parameters from this robot". D1 (no geometry refit) settled by Nick.
- **D4 settled** (Nick, "Yes, like the runner"): slop cells, their rigid control and any step-7 training build the
  stand net's synthesized inputs exactly as the runner's `ObsBuilder` does (f8699f9f).
- **Q2 default** (no answer yet): a posture-map shift that absorbs the toe-drop mean counts as a calibration, not a
  refit.
- **Steps 1-5 approved** (Nick, "Yes, steps 1–5"): build and run on a side branch, stop at D3.

### Step 1 (CPU, `scripts/slop_centres.py` -> `results/slop_params_v0.json`, `results/slop_centres.md`)

- No STOP flag.
- **Stiffness:** run 8's common-k secant is 4494-5593 N/m per leg (128-159.3 kg), or 2746-6836 N/m with equal loads.
  The §3 range 2.5-10 kN/m stands.
- **Decision S1-a, the hip/knee split is rod-axial, not a share of the vertical sag.** The tibia is near vertical at
  the stand poses (knee vertical lever 0.08-0.27 m), so a knee carrying 80 % of the sag would be 18 N*m/rad, floppy
  sideways. Instead each joint's spring is an axial spring in its actuator's load path (k_j = k_rod_j * arm_j^2),
  with the knee/hip rod-stiffness ratio drawn log-uniform over 1/3-3. That gives a hip share of the run-8 sag of
  0.14-0.97, and joint stiffness of hip 399-6742 and knee 74-2195 N*m/rad. It is a reparametrization of the plan's
  "hip share 0.2-0.8"; no gate moves.
- **Check (a):** 38 % of the drawn joint stiffnesses exceed the explicit-stable 2000 N*m/rad. **Decision S1-b:**
  pin play (#6) is a target-shifted dead band on the existing implicit drive (passive, stable at any k), not an
  explicit actuator and not folded into stiffness. It is the same construct as the yaw dead band (#4).
- **Check (b):** worst-case stance pitch ratio 1.09 at 2.5 kN/m (knee/hip ratio 3, 159.3 kg, CoM bound = the settled
  root height); stable floor 2291 N/m < run 8's secant. The low end stays 2.5 kN/m. The 9 % margin is thin, so step
  3's "low end stands without tipping" is the real test.
- **Check (c):** with the toe drop's mean (2.95 in) and the sag together, the body stands +0.9 to +1.3 in above h_cmd
  at the centre, -1.1 to -0.3 in at the soft end and about +2 in at the stiff end, over the K1 heights. Run 8 stood
  within about +-1 in.
- **Hanging leg:** gravity holding torque at the neutral is hip -17.0 and knee +1.0 N*m; at the centre stiffness the
  hanging sag is 0.7-0.8 deg at the hip. The spring's rest angle is offset by it (B5).
- **Other centres:** homes knee -13..0 and hip -1..+12 counts (laptop: knee +-15 boot to boot); run 8's post-cycle
  offsets -10..+12 counts (dead zone); breakaway to the first 2 counts p50 0.28 s, p90 0.36 s, max 0.61 s (host
  batching inflates it).
- **Step 2 spec:** DESIGN.md (the knobs, the physics, D4 and the tests). Two opus·high builders in parallel (A:
  physics §1-§3; B: D4 §4), then sonnet·high tests and a fable·high physics review.

### Step 3 pre-registration (written before any Kit run; `scripts/slop_kit_check.py`)

Two processes on the H19 eval env: a rigid control (no slop knob) and the slop run (KV 2500:10000, RATIO 1/3:3, ZETA
0.1:1.0, TOE 0:5.5, HOME_HIP 0:15, HOME_KNEE 0:20, YAW 15:40; PLAY / DEADZONE / BREAKAWAY off: step 4 doses them; no
mass DR: 159.3 kg, the heavy end). Legs at run 8's per-leg stand counts. Pass lines:
- **Hang:** |live - physical target| <= 0.15 deg (hip) and <= 0.3 deg (knee) on every leg; physical - encoder =
  the drawn offsets + the rest angle within 0.01 deg; the encoder angle within 0.5 deg of the commanded pose.
- **Yaw:** the +T / -T swing minus 2T/kp within +-15 % (+-0.1 deg) of the drawn full band on >= 90 % of legs.
- **Lower:** delta_i inside [F_i / S_zz - 0.25 in, F_i * C_zz + 0.25 in] on >= 90 % of legs; legs in the softest
  third of the drawn vertical stiffness average delta >= 2.5 in and the stiffest third <= 1.6 in (run 8's 1.5-3 in
  bracketed). Rigid control: every delta <= 0.4 in.
- **Stand:** every env, 10 s on the floor: |roll|, |pitch| <= 10 deg and the belly >= 5 cm above the floor.
- A miss is a build bug to fix before step 4, unless it is the stand line at the soft end: then PLAN §3's rule applies
  (raise the low end to the stable limit and report it; if that limit is above run 8's secant, 4494 N/m, stop and ask).

**Revised 21:20, before any slop run** (a rigid plumbing run on the unmodified 125ac5d6 code, 4 envs, detached copy):
- **The pose.** Run 8's per-leg counts carry the real robot's own per-leg geometry errors. On the sim's identical legs
  they leave the toes 0.6-1.7 in apart, so rigid legs read "delta" 0.7-2.1 in and the robot stands on 3-4 feet. The
  check therefore commands ONE pose on all six legs: run 8's per-leg stand pose averaged.
- **Two slop processes instead of one.** (i) Spring: KV, RATIO, ZETA and YAW. This one is for the delta, bracket, yaw
  and stand lines. (ii) Offsets: (i) plus TOE 0:5.5, HOME_HIP 0:15 and HOME_KNEE 0:20. This one is for the hang and
  offset lines, and the stand line under offsets. A per-leg toe drop makes the loads uneven, so the bracket line reads
  process (i) only.
- **The yaw kp** comes from the actuator cfg (2000). PhysX reads 0 for an explicit drive. The rigid swing was 0.859
  deg = 2T/kp exactly.
- **The delta line reads each leg's own compression in the body frame**, not run 8's table-height delta. That is the
  foot's body-frame height at belly free minus its hanging value, against [F_i / S_zz, F_i * C_zz] +- 0.25 in, on
  >= 90 % of the touching legs. The bracket line reads the same measure. A second rigid plumbing run (averaged pose)
  showed why: the ring floor is rough by +-2-3 cm and the body tilts, so run 8's measure read 0.15-0.83 in against a
  predicted 0.01-0.40 in. Run 8's table-height delta is still recorded and reported. The rigid control line becomes:
  compression inside its own bracket +- 0.25 in.

### Step 2 built (~21:30)

Builder B: 427504d7 (D4 and the stand-harness layering; 596 CPU tests pass). Builder A: e326bf38 (slop physics;
test_slop_dr 57 and test_slop_knobs 40 pass, bitwise against 0809db28 when unset). One expected red test:
`test_hw1124_launch_hygiene::test_lock_pins_the_hw_files_and_a_legacy_lock_is_unchanged`. The new
`sh_runner_obs.py` sits in the Task 4 lock's pinned scripts directory, and PLAN §5 already says merging needs a Task 4
relock. The first-row-of-episode history (B's deviation 5) keeps the env's previous-episode hip / knee / last-action
frames for one step. It is left as is.

### Step 3 first read (21:46; `results/step3_check.{json,md}`; runs in `outputs/omni_plan/leg_slop/step3/`)

- **Passes (pre-registered).** Rigid control: every line. Physical target = an independent prediction from the encoder
  rod, the drawn home offset and the toe + rest offsets: error 0.000 deg (spring and offsets). Encoder vs command
  < 2e-5 deg. Yaw: the swing minus 2T/kp = the drawn full band on 144 / 144 legs in both processes (worst 0.002 deg).
  Stand: every env (worst tilt 5.5 deg spring, 9.8 deg offsets; belly >= 0.52 m). Compression line, spring: 91 % of
  legs inside the bracket.
- **Fails (pre-registered), each a mis-specified line, not a build fault; reasons stated before any re-run:**
  - **Hang "live = physical target"** (up to 2.06 deg hip, 0.75 deg knee). That holds only for rigid legs. A soft
    leg hangs below its spring's zero-load target by tau_hang / k (17 N*m / 399 N*m/rad = 2.4 deg at the softest
    draw), which is the rest angle by design. The plan's requirement is "a hanging leg settles at the map angle",
    i.e. live = encoder + the hidden toe / home offsets. It is read as a separate, POST-HOC line from per-leg arrays
    (added to the script). The residual is expected to be (tau_true - tau_sh_kin) / k: the rest angle uses sh_kin's
    femur + tibia + pad weight at the neutral, without the actuator point masses.
  - **Compression line, offsets: 84 % < 90 %.** Every miss is ABOVE the free-toe prediction by 10-30 %. The rigid
    control shows the same excess ratio (0.47 vs 0.40 in, 0.41 vs 0.30 in): base-sim compliance outside the two joint
    springs (contact, linkage). The 0.25-in absolute tolerance fits rigid compressions, not 2-4 in. Reported, not
    re-scored.
  - **Bracket, soft third 2.25 in < 2.5.** With per-leg draws the legs of one robot share the load by stiffness, so
    soft and stiff legs compress about alike and the soft-third / stiff-third split measures nothing. The plan's
    bracket ("the centre, low and high draws bracket run 8's 1.5-3 in") needs whole robots at each end. Two more
    processes run that (KV 2500:2500 and 10000:10000, 16 envs each); the 2500 one is also the soft-end tipping test
    step 1 (b) asked for. Run 8's own table-height delta over the full range: median 2.15 in (spring), 2.28 in
    (offsets), inside run 8's 1.5-3 in.
- **Rigid before / after the build** is not bit-identical in the table phase (hang agrees to 1e-5 deg; the lowering's
  load sharing diverges). A second rigid run on the built code tells GPU non-determinism from a default-path change.

### Step 3 second read (21:57; post-hoc lines, labelled as such)

- **Rigid repeat:** two rigid runs of the built code also differ in the table phase, so this Kit check is not
  bit-reproducible. The before / after difference is not evidence of a default-path change. The default path's proof
  stays with the CPU bitwise tests and step 4's H19-row replay through the deterministic eval harness.
- **Bracket (whole robots, the plan's wording):**
  - At KV 2500 (16 envs), compression averages 3.39 in (env means 2.87-3.76 in); run 8's table-height delta median is
    3.80 in.
  - At KV 10000, compression averages 0.94 in (0.84-1.02 in); run 8's delta median is 1.19 in.
  - Run 8's 1.5-3 in is bracketed. PASS.
- **Soft-end stance** (step 1 (b)'s question): every KV-2500 env stands 10 s on the floor (worst tilt 6.5 deg, belly
  >= 0.47 m). PASS; the low end stays 2.5 kN/m.
- **Hanging leg at the map angle** (the plan's requirement), live - encoder: hip -0.115 to -0.031 deg and knee -0.208
  to -0.031 deg at KV 2500; hip within 0.03 deg at KV 10000. Without the rest angle it would be 0.6-2.3 deg. Inside the
  pre-registered 0.15 / 0.3 deg. PASS. The residual is the rest angle's sh_kin weight (no actuator point masses).
- **Step 3: the mechanism is verified.** What remains is the base sim's 10-30 % extra compliance, present in rigid
  too; it is reported. Step 3 closes once the fable physics review is in (a code fix would re-run it).

### Step 4, doses (22:07; `slop_kit_check.py --dose`, `outputs/omni_plan/leg_slop/step4/dose_{centre,lo,hi}`)

Every knob at once, in narrow bands at its centre and at each end (§3), plus KRABBY_DR_MASS and ROD_OBS. 8 envs each,
legs hanging. Read back from the sim:
- **Gains:** PhysX hip and knee stiffness and damping equal the drawn values exactly (rel. error 0.0) at all three.
- **Mass:** total 143.3-144.1, 128.3-129.2 and 158.5-159.3 kg, as drawn.
- **Rod-side obs:** policy obs columns 29-40 equal the encoder angle minus the default exactly (0.0 deg). They differ
  from the live joint by up to 16 deg at the high end (the hidden offsets).
- **Pin play** (a +-40 / +-6 N*m feed-forward, above the hanging gravity torque): free swing / drawn full band is
  hip 0.98 / knee 0.97 (centre) and 0.99 / 1.00 (high). At the low end the bands (0.006-1.0 deg) are below what the
  2T/k subtraction resolves.
- **Dead zone / breakaway** (rod steps relative to the rod's actual position): a 0.5 x dz step moves nothing (0.000
  mm, hip and knee, all three); a 3 x dz step moves every rod, starting 0.020-0.045 s after the drawn delay (1-2
  control steps) and stopping 2.0-3.0 dz away (the stop band).
- A first pass read hip play ~0 and a sub-dead-zone hip move. Both were test faults, not code faults: the +-8 N*m
  push was under the hanging leg's 17 N*m gravity, and the steps were relative to the old command, not the rod. They
  were fixed before this read.

### Physics review (fable·high, 2026-11-30 ~22:10) and the fix round

Clean on signs and frames, spring numbers, dead-band continuity and passivity, the dead zone and breakaway, and D4's
parity. On D4 it independently re-ran the runner's ObsBuilder against RunnerObs: 0.0 difference on every column.
Four majors, all fixed before step 5:
- **M1:** the re-sync's window clamp made the joint targets jump 6-17 deg at the table test's retracted starts when
  TOE or HOME is armed. The legs then unfold at PD speed. Fix (builder A): no stroke-window clamp on the encoder rod
  at a reset; the normal slew brings it back at rod speed.
- **M2:** pin play was in vertical-toe inches, so the knee band was 10.6 deg (~6 in of lateral toe lash) at 1 in.
  **Decision S2-a:** PLAY becomes rod-pin lash in mm, full width per joint, range 0:7 mm (the hip's old 1-in-toe
  equivalent). This is the same rod-axial reasoning as S1-a.
- **M3:** ROD_OBS was a separate opt-in. Fix (builder B): every stand harness refuses a physics slop knob without
  KRABBY_DR_SLOP_ROD_OBS=1.
- **M4:** the table test recorded a mass draw it never applies (DR off). Fix (builder B): the table test refuses
  KRABBY_DR_MASS; tables run at 159.3 kg, the heavy end. The rows harness is checked the same way.
- **Also fixed:** m1 (refuse a non-hw1124 plant) and m2 (the first obs after a reset reads the encoder frame, not the
  live joint).
- **Accepted, recorded:**
  - m3: under D4 the env's hip/knee history frames differ from the runner's on an episode's first steps.
  - m4: physical targets can sit past a joint stop (the leg rests on its stop with preload, as a real offset leg
    would).
  - m5: inside a play band the implicit drive is a k*dt dashpot. At rigid gains a band takes seconds to cross, so the
    sweep pairs PLAY with KV.
  - m6: two lock-file tests fail, as PLAN §5 expects. The second is
    `test_task4_pipeline::test_the_lock_pins_every_out_of_hash_dependency`.
  - m7 and m8: small; listed in the review.
- **Interpretation:** each episode starts with an "offset reveal" (the rods drive up to ~30 mm toward the commanded
  pose in ~1 s), which the robot never does. Metrics skip the first 2 s; the K1 window and the K3 last-3-s window
  already do.

### Step 4, default path (22:13)

**Bitwise replay PASS.** The H19 SH head on hwalkstop__omni@1 was re-run on this branch with no knob (`slop_rows.py
replay`, P2_REANCHOR=1). It equals the bake's own stamp (`SH_HW_a3b201c1_sh_s19/.../2026-11-29_19-05-21`) bit for bit:
100 raw files, 4700 arrays (`results/step4_replay.json`). It is re-run after the fix round.

### Step 4 complete (22:36)

- **The fix rounds:** builder A a58f8fb4 (M1, M2 / S2-a, m1, m2) and builder B 4a0bce34 (M3, M4). Step 3's results
  stand: its starts were mid-range, where the old re-sync clamp never acted, and it armed no PLAY.
- **Doses re-read after the fixes** (PLAY now 3:4 / 0:0.5 / 6:7 mm): gains exact, mass as drawn, rod obs exact.
  Play free swing / band is hip 0.99 / knee 0.96 (centre) and 0.99 / 0.99 (high); the knee band is 2.1-2.8 deg
  (centre) and 4.2-4.9 deg (high), no longer 10 deg. Dead zone and breakaway unchanged and pass.
- **Bitwise replay on the final code:** SLOPRB2_a3b201c1 equals the bake row bit for bit
  (`results/step4_replay_SLOPRB2_a3b201c1.json`).
- **Launchers, every knob at centre + D4 zeros (+ mass on rows):**
  - Rows (SLOPSM_C hwalkstop@1): run_meta carries slop_env (13 keys). runner_obs: 7475 steps = calls =
    limiter_notes, fallback 0. mass_event: startup / add / (-16, -15) on "body"; realized body 72.78 kg. The log has
    the [SLOP] line and "D4 ... ARMED".
  - Table (SLOPSMT_C2, 0.635 knee_folded, 100 envs x 2 seeds): meta slop_env + runner_obs (825 = 825, fallback 0).
    The table test refuses < 100 envs per cell without --smoke, so the first try at 16 envs was refused.
  - DAgger (SLOPSMD_C, 2 iterations x 64 envs, warm start SH): [SLOP] line, D4 armed, run done. runner_obs: 48 steps,
    49 calls, 1 fallback, as predicted.
- **Early signal, not a step-5 result:** the table smoke stood 10 / 100 (both seeds) with a 9 cm median height error,
  against 100 / 100 for the bake. The step-5 rigid + D4 cell separates D4's share from the slop's.

### Step 5 cells (launched 22:36; `scripts/slop_sweep.py`, log `outputs/omni_plan/leg_slop/logs/sweep.log`)

- **Every cell:** ROD_OBS=1; SH cells add SH_RUNNER_OBS=zeros (live in one cell); mass on rows only. Tables are the
  two gated K3 cells (0.635 m x knee_folded / random), 100 envs x 2 seeds.
- **Key cells, SH:** rigid (D4 + ROD_OBS only), centre, full range; rows hwalkstop + hraise @1,@2 + table each.
- **Key cells, R_h:** rigid, centre, full; rows hwalkstop@1 + hraise@1 + table each.
- **IMU cell:** SH centre with SH_RUNNER_OBS=live; rows @1 x2 + table.
- **Family ends** (SH only, other knobs off; rows hwalkstop@1 + table): spring soft (KV 2500-3200, ZETA 0.1-0.3,
  PLAY 5-7 mm), spring stiff, offsets max, actuator slowest, yaw max, mass low (rows only).
- **Deviation from PLAN step 5:** the per-knob extremes are grouped into one-sided family ends, and R_h runs only the
  three key cells, to fit the budget: 26 rows (~6.5 min each) + 12 tables (~3 min) ~= 3.4 GPU-h, against the plan's
  ~3 GPU-h.
- **The rigid-sim reference** is the bake's own SH rows and table (D4 off).

### Step 5 first cell: rigid + D4 (23:02)

- **Rows** (SLOPZS_SH_RIGID, hwalkstop + hraise @1,@2; 400 episodes) are identical in outcome to the bake's rigid-sim
  rows: 0 falls; |h err| median 0.5 cm, p90 0.9 cm; 100 % of holds within 2 cm.
- **But the stand net's executed residual is 0.000 on every stand step** (bake: non-zero on 15.2 %). Under the
  runner's inputs its output never leaves the 0.25 deadband: the stand net is inert, and the posture map q(h) alone
  holds the height. That is stronger than PLAN §3's "expect the net to see almost none of the sag".
- **R_h's label** (the DAgger label, not executed here) is non-zero on 96 % of stand steps, against 15 % in the bake,
  once the hip columns are rod-side. This is for step 7, if training is chosen.
- **Table** (0.635 m, knee_folded / random, 100 envs x 2 seeds): 100 / 100 in every cell, h err median 2-3 mm, the
  same as the bake. D4 alone costs nothing on rigid legs.
- **So the smoke's centre-slop collapse is the slop's, not D4's.** That smoke: table 10 / 100 with 9 cm h err; on the
  rows, 98 / 100 episodes failed, 70 of them during the WALK segments (median 7.7 s, before the first stand). The H19
  walker, trained on rigid legs, mostly falls under centre slop before the stand net takes over. The rows' stand
  numbers are therefore read only on the stands reached; the table test is the stand-only measure.

### Step 5 interim (00:20; key cells done, families running)

- **SH centre** rows: 365 / 400 episodes fall (87 under the stand net, 278 walking). On the 240 stands reached, |h
  err| median is 2.4 cm and 27 % are within 2 cm; the settled offset is +1.5..+2.7 cm above h_cmd. The stand net acts
  again (residual share 0.17): the dead zone leaves the rods off the command, so the encoder columns move.
- **SH centre table:** 8-25 / 100 stood, 0 falls; the body ends 5.5-9.3 cm BELOW h_cmd. **SH full table:** 16-25 /
  100, falls 13-35, 6-8 cm low.
- **R_h centre table: 8-27 / 100, 6-9.5 cm low, the same as SH.** So the table deficit is the physics plus the posture
  map, not the stand net. R_h rigid table: 100 / 100, -0.4 cm.
- **Traces** (R_h centre, seed 1): the rise ends by ~8 s and the height then stays flat to 16 s (-9.4 cm knee_folded,
  -5.8 cm random). It is a settled offset that no controller corrects, not a slow rise. It grows with h_cmd (-4 cm at
  0.95-1.01 m, -12 cm at 1.22-1.29 m) and depends on the start pose.
- **Open:** why the rows' reached stands sit +2.5 cm while table starts sit 6-9 cm low. Candidates: selection bias in
  the rows (stands are reached mostly by envs whose walker survived), and the review's m4 (hidden offsets put knee
  targets past the stop at high h). The family cells (offsets / spring / actuator / yaw, table starts) separate them.

### Step 5 complete (01:27; `results/step5_read.{json,md}`, `results/step5_manifest.json`)

- **The sweep:** 13 cells plus the bake's rigid rows, all valid under the reader's checks. 26 rows + 12 tables in
  2 h 51 min (~2.9 GPU-h, under the 3.4 estimated).
- **Tables (0.635 m, knee_folded / random x 2 seeds = 400 envs per cell): stood / falls / end height offset.**
  - Rigid + D4: 400 / 0 / -0.2 cm (SH) and 400 / 0 / -0.4 (R_h); the bake: 400 / 0 / -0.4.
  - Centre: SH 64 / 1 / -5.5..-9.3 cm; R_h 71 / 0 / -5.8..-9.5. IMU live: 63 / 4, the same.
  - Full range: SH 81 / **98** / -6..-8; R_h 88 / **35** / -6..-7.
  - Family ends (SH): soft springs 0 / 0 / -13 cm; stiff springs 16 / 0 / -6..-8; offsets max 0 / 0 / +11; slowest
    actuators 400 / 0 / -1.2; yaw max 400 / 0 / -0.3.
- **Rows (walk segments by the H19 walker TDR, stands by SH / R_h).** The walker falls in 65-95 % of slop episodes
  that include soft springs (centre 278 / 400, full 259 / 400, soft 95 / 100 walking falls). It does not fall with
  stiff springs, offsets, actuators, yaw or light mass alone. On the stands reached, the settled offset is centre
  +1.5..+2.7 cm, stiff springs -1.2..-3.0, offsets +10..+12.6, actuators within 1.4, yaw and mass within 0.8. The
  actuator family has 9 / 100 falls under the stand net.
- **Reading:**
  1. Under the runner's inputs the H19 stand net is inert on rigid legs (residual share 0.000): the posture map q(h)
     does the standing, and on rigid legs that works perfectly. Under slop the net acts (share 0.12-0.39) and falls
     more than R_h at the full range (98 vs 35 / 400). Its inputs give it nothing to correct with.
  2. Slop moves the standing height, not the robot's ability to stand. Sag lowers it (soft -13 cm, stiff -6..-8 cm
     at table heights), the toe drop raises it (+11 cm at 4-5.5 in), and the mix (centre) is -6..-9 cm from a table.
     Every K3 miss is the |h - h_cmd| <= 4 cm clause, not a fall (except the full range's extremes).
  3. The offset is not one number. It depends on each robot's draw (-13 to +12 cm across families), on the height
     (bigger when tall; at 1.28 m the centre draw puts every knee on its -42.8 deg stop), and on the path. Table starts
     sit 4-6 cm lower than walked-into stands with the same springs (stiff family, no selection bias): compliant legs
     with friction-pinned feet hold a path-dependent stance.
  4. The robot runner's inputs carry no height signal (scan = commanded h - 0.3, IMU zeros; live IMU changed
     nothing). No retraining can learn to correct the height error. A posture-map shift can remove only a guessed mean
     of a spread wider than the gate's 4 cm.
  5. Yaw backlash, light mass and the actuator dead zone / breakaway barely touch standing.
- **Outside this plan but material:** the H19 walker cannot walk on soft legs.
- **Step 6 (D3) goes to Nick:** `D3_BRIEF.md`.

### Step 6 (D3) decided: A (2026-12-02)

- **Nick, 2026-12-02: "A: no training".** No fine-tune and no posture-map shift. Step 7 does not run. Q2 is moot (only
  B needed it).
- **Asked first: does a robot IMU change this?** Not for the height.
  - The stand net's IMU columns are angular rate (0-2) and roll / pitch (3-4). Most of the height error is common to
    all legs and tilts nothing, so no IMU column sees it.
  - The centre live-IMU cell agrees: the net acts more (residual share 0.387 vs 0.167, mean |.| 0.073 vs 0.010), but
    table stood 63 vs 64 / 400 and the end height is the same.
  - An IMU might cut the full-range tip-overs (table tilt p90 113-131 deg), untested. A full-range live-IMU cell
    (~12 min GPU) was offered and declined ("No, decide now").
  - What would make the height trainable is a sensor that measures it: a downward range finder, or a depth camera
    filling scan columns 89-196.
- **What A means on the robot:** the stand test runs the posture map as it is, beside the H19 SH (inert on the
  runner's inputs on rigid legs). Treat the standing height as uncalibrated: the sim puts it -13..+12 cm from the
  command by draw, larger at taller commands, and path dependent. The robot test sets its table catch from the real
  belly (~3 cm under it), not from the command.
- **Step 8 (report):** `D3_BRIEF.md` plus this CHARTER. Its table numbers were rechecked by hand against
  `results/step5_read.json` on 12-02 and match within rounding. No fable check ran (no new numbers).
- **Campaign closed.** Branch `robot-stand-network-retrain-leg-slop`, local commits only. The slop knobs and D4 stay
  default-off. Merging needs Nick's yes and a Task 4 relock. Open outside this plan: the H19 walker falls on soft legs.
- **Laptop told** (Nick, "Yes, tell it"): DONE leg-slop sent 12-02 with the height expectations above. It is
  informational, with no procedure change; delivery is not confirmed (the Remote Control route reports nothing back).
