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
