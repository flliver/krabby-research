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
- **Step 2 spec:** DESIGN.md (the knobs, the physics, D4 and the tests).
