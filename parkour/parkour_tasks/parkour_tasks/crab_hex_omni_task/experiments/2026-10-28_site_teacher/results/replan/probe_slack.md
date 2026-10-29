# PROBE S: blocker incentive geometry (redesigned blocked-path slack, synthesis option B1)

CPU only, 2026-10-29. Nothing ran on the GPU or in Kit. No product code, campaign script, threshold, manifest, PLAN
or CHARTER was edited. Everything written is under `results/replan/`:

- `scripts/probe_slack.py` produces `probe_slack.json` and `probe_slack.log`.
- `scripts/probe_slack_ablate.py GB_w1.4_lead0.5` produces `probe_slack_ablate.json` (latch, yaw-twin and yaw-margin
  ablations).
- `scripts/table2.py` prints the tables below from the JSON. `explore_geom.py`, `time_one.py`, `peek_*.py` and
  `table.py` were throwaway helpers.

Run: `CUDA_VISIBLE_DEVICES= PYTHONPATH=<wt>/parkour/parkour_tasks:<wt>/parkour isaac_venv/bin/python <script>`.

## Bottom line

- **Recommended geometry: GB.** The corridor runs along the command, from the chassis edge to knee reach + 0.16 m
  dilation + 0.5 m lead, with a fixed half-width of 1.4 m. It is evaluated on the kind raster (blocker kinds 7/8
  only). It is latched for the rest of the hold while a blocker cell stays within 1.96 m of the root. A yaw twin
  marks any turn command blocked when a blocker cell lies within 1.61 m of the root.
- **(a) Crash body-steps where the predicate is TRUE:** 0.961 / 0.963 / 0.963 (pilot es1 / T\* es1 / T\* es2).
  Today's predicate gives 0.063 / 0.079 / 0.075.
- **(b) Trigger inside the scan rectangle:** v1 0.86-0.87, v2 0.99-1.00 (today 0.03-0.06 / 0.37-0.40). A scan
  ray actually lands on a trigger cell in v1 0.77-0.79 and v2 0.93-0.94 of blocked steps.
- **(c) Lead time before the first crash:** p10 2.7-2.9 s, p50 4.0-4.9 s; 0.60-0.67 m / 0.91-0.96 m of travel.
  0.94-0.97 of first crashes have ≥ 1 s of lead.
- **(d) False positives:** 0.000 on every non-blocker row (straddle, ledge_up, terraces, snags, all T\* es1/es2) and
  on field_hard. None of those rasters contains a blocker cell. A height-threshold version of the same geometry
  WOULD fire on straddle at any threshold ≤ 0.6 m (38-75 % of moving steps). So the predicate must stay
  kind-based, and the chest/straddle height overlap remains a policy-side generalisation risk (section 5).
- **(e) Static payoff at crash steps with a moving command:** stopping beats pushing by 1.13-1.21 per s at
  BLOCKER_W −0.5 and by 1.70-1.81 per s at −1.0, on 96-97 % / 98-99 % of steps. Before contact, with the slack
  ON, stopping pays 1.24 per s against −0.08 to −0.10 per s for continuing as done.
- **Ablation:** the latch adds +12-14 pp on moving-hold crash body-steps (raw 0.81-0.83 → latched 0.94-0.95). The
  yaw twin carries the turn holds (0 → 0.95-0.96). Neither alone suffices.
- **Cost:** high exposure on the dense eval blocker tiles. The predicate is TRUE on 0.53-0.59 of moving steps and
  0.40-0.43 of turn-hold steps. For T\*, which never stops, only 0.29-0.35 of onsets are followed by a crash in the
  same hold. This is the "refuse ~89 % of approaches" behaviour that the frozen gate e asks for (U3). It is not a
  free lunch.

## 1. What was replayed

**Rows.**

- **Blocker rows, every step:**
  - pilot es1: `SITE7_pilot/site_blockers__omni/seed001/2026-10-29_08-46-29`
  - T\* es1: `SITE6_tstar/.../seed001/2026-10-29_05-14-56`
  - T\* es2: `.../seed002/2026-10-29_05-20-42`
  - Live episodes 95 / 95 / 91; episodes with n_steps ≤ 1 are excluded, as in `blk_crash_diag.py`.
- **False-positive rows, every 2nd step:** T\*'s `site_straddle`, `site_ledge_up`, `site_terraces`, `site_snags`
  (es1 and es2, 100 episodes each), and field_hard es1.
- **field_hard.** T\*'s own field_hard rows have no layers dump. I used `SITE6_nrec/field_hard__omni/seed001/
  2026-10-29_03-58-38`, a height-field-only dump (site False). It has the same checkpoint sha256 (`03b6009a…`) as
  T\*'s `field_hard__omni/seed001/2026-10-29_03-46-49`, and `root_pos_w` is bitwise equal on 15/15 sampled episodes
  (`probe_slack.json` `nrec_check`).

**Crash body-steps.** These follow the official definition, re-implemented per body as in `blk_crash_diag.py`. A
link counts when |F_xy| > 50 N and its origin is on the blocker raster dilated by 2 px; for the chassis, any of
its 9 footprint points counts. Steps in the 1-s fall window are dropped. Per episode, the crash flag matches
`attribution.crash_attribution` (an assert passed on every episode).

**Inputs.** Commands are `cmd_applied` (body frame: cols 0-1 planar, col 2 yaw rate). Heading comes from the
crash recorder. The raster is `site_rec/layers.npz` (`kind`, `height_field`).

**Baseline check.** Today's predicate (G0 = `site_task_math.blocked_probe_points` + `blocked_from_kinds`)
reproduces the diagnosis exactly:

- crash body-step share 0.0632 / 0.0791 / 0.0748 (`blk_crash_diag.json` `bodystep_blocked_share` 0.0632;
  `blockers_verify.md` 0.063 / 0.079 / 0.075);
- first-crash blocked share 0.126 / 0.163 / 0.195 (`blk_crash_diag.json` 0.126 / 0.16 / 0.20).

**Measured knee reach.** Tibia-origin positions in the body frame, 1.16 M samples over the three blocker rows:

| | p99 | max |
|---|---|---|
| \|x\| | 0.70 m | 0.93 m |
| \|y\| | 1.23 m | 1.39 m |
| radius | 1.30 m | 1.43 m |

Feet sit inside the knees laterally (|y| p99 1.19 m). The knee line is the robot's lateral extreme, and the FK toe
envelope the current slack uses (1.43 × 2.24 m with margin) is about 1 m wider sideways than any link actually goes.

## 2. Candidate predicate and variants

These definitions are shared by all variants (`probe_slack.py` docstring).

**Planar part.** In the body-yaw frame, let ĉ be the unit planar command and n̂ its left normal.

- A sample point p = a·ĉ + b·n̂ is in the corridor when a ∈ [h(ĉ), r_K(φ) + 0.16 + lead] and |b| ≤ w.
- h(ĉ) = 0.356·|ĉx| + 0.610·|ĉy| is the chassis rectangle's support along ĉ.
- r_K is the knee ellipse with semi-axes 0.70 × 1.23 m.
- Sample pitch is 0.08 m (= raster hs).
- The raw predicate is TRUE when |cmd_xy| ≥ 0.05 and a corridor sample lies on a blocker-kind cell.

**Latch.** TRUE from a raw hit until the hold changes, or the planar command drops below 0.05, or no blocker cell
lies within R_rel = 1.30 + 0.16 + lead of the root.

**Yaw twin.** TRUE when |cmd_wz| ≥ 0.05 and a blocker cell lies within R_y = 1.30 + 0.16 + 0.15 = 1.61 m of the
root. This is the disc swept by the knees in a turn, plus margin.

**P = latched planar ∨ yaw.**

| variant | half-width w | lead | R_rel | note |
|---|---|---|---|---|
| GA | 1.2 m fixed | 0.5 m | 1.96 m | synthesis lower bound |
| **GB** | **1.4 m fixed** | **0.5 m** | **1.96 m** | knee \|y\| p99 1.23 + dilation 0.16 |
| GC | swept: r_K(φ+90°) + 0.16 (1.39 fwd / 0.86 lateral) | 0.5 m | 1.96 m | body-shaped corridor |
| GD | 1.4 m fixed | 0.9 m | 2.36 m | long lead |

Forward reach of the corridor (lead 0.5): 1.36 m ahead for a forward command and 1.89 m for a lateral one
(GD: 1.76 / 2.29 m).

## 3. Results on the blocker rows (pilot es1 / T\* es1 / T\* es2)

### (a) Coverage of crash body-steps, and (c) lead time

| | a: crash body-steps TRUE | moving-hold body-steps | turn-hold body-steps | first crash TRUE | lead p10 / p50 (s) | lead p10 / p50 (m) | first crashes with lead ≥ 1 s |
|---|---|---|---|---|---|---|---|
| G0 today | .063 / .079 / .075 | .081 / .105 / .099 | 0 / 0 / 0 | .126 / .163 / .195 | n = 11-16 only | | .126 / .093 / .146 |
| GA | .959 / .961 / .960 | .963 / .964 / .961 | .947 / .949 / .958 | .954 / .965 / .890 | 2.5-2.6 / 3.5-4.3 | 0.48-0.61 / 0.81-0.90 | .943 / .965 / .878 |
| **GB** | **.961 / .963 / .963** | **.965 / .968 / .965** | **.947 / .949 / .958** | **.954 / .965 / .939** | **2.7-2.9 / 4.0-4.9** | **0.60-0.67 / 0.91-0.96** | **.954 / .965 / .939** |
| GC | .952 / .948 / .945 | .953 / .948 / .941 | .947 / .949 / .958 | .920 / .919 / .841 | 2.7-2.9 / 3.7-4.3 | 0.54-0.66 / 0.84-0.92 | .920 / .919 / .817 |
| GD | .964 / .969 / .965 | .969 / .976 / .967 | .947 / .949 / .958 | .954 / .977 / .951 | 4.1-4.3 / 5.5-6.6 | 0.91-0.98 / 1.30-1.37 | .954 / .977 / .939 |

How to read this table:

- **First-crash counts (GB).** Moving holds: 78/82, 77/79, 71/76. Turn holds: 5/5, 6/7, 6/6.
- **Lead definition.** Lead is measured from the start of the TRUE run that contains the first crash step.
  Uncovered first crashes count as lead < 1 s.
- **GC's narrower lateral corridor** loses 5-10 first crashes, mostly on es2.
- **Closing-band check.** This is the blocked share while the root closes on a blocker under a planar command,
  the table of `blockers.md` §3(a).
  - G0 is 0.07-0.10 at 0-0.8 m and 0.21-0.24 at 0.8-1.2 m.
  - GB is 0.92-0.97 at 0-0.8 m, 0.97-0.99 at 0.8-1.2 m and 0.90-0.92 at 1.2-1.6 m.
  - So GB no longer switches off at contact distance.

**Ablation** (`probe_slack_ablate.json`, GB geometry), shares of crash body-steps:

| | pilot es1 | T\* es1 | T\* es2 |
|---|---|---|---|
| raw planar (no latch, no yaw) | 0.630 | 0.629 | 0.623 |
| latched planar | 0.742 | 0.721 | 0.714 |
| yaw twin alone | 0.488 | 0.466 | 0.451 |
| raw planar ∨ yaw | 0.896 | 0.908 | 0.895 |
| **latched planar ∨ yaw (GB)** | **0.961** | **0.963** | **0.963** |
| moving-hold body-steps: raw → latched | 0.811 → 0.955 | 0.832 → 0.953 | 0.824 → 0.943 |
| first crash in a moving hold, raw∨yaw → latched∨yaw | 65 → 78 of 82 | 67 → 77 of 79 | 65 → 71 of 76 |

**Yaw-disc margin** (GB; turn-hold crash body-step coverage, turn-step exposure, yaw onsets):

| margin (R_y) | pilot es1 | T\* es1 | T\* es2 |
|---|---|---|---|
| 0.00 m (1.46 m) | 0.947, 0.376, 110 | 0.949, 0.353, 186 | 0.958, 0.339, 164 |
| 0.15 m (1.61 m) | 0.947, 0.420, 94 | 0.949, 0.428, 125 | 0.958, 0.397, 142 |
| 0.30 m (1.76 m) | 0.947, 0.448, 93 | 0.949, 0.445, 127 | 0.958, 0.416, 142 |

The coverage is flat in the margin. Margin 0 gives 4-7 pp less exposure but flickers more (more onsets). 0.15 m is
the tested default. A margin-0 disc latched for the hold is untested.

### (b) Is the trigger in the scan?

Shares of steps where P is TRUE. "Rect" means some trigger cell lies inside the scan rectangle in the body frame;
this is the definition of `blk_verify_side.py`. "Ray" means some actual scan ray lands on a trigger cell (a blocker
cell inside the corridor or the yaw disc). For latched-only steps, the trigger set is the blocker cells within
R_rel.

| | v1 rect | v2 rect | v1 ray | v2 ray |
|---|---|---|---|---|
| G0 today (`blk_verify_side.json`) | 0.031 / 0.056 / 0.039 | 0.372 / 0.398 / 0.394 | not computed | not computed |
| GA | 0.889 / 0.885 / 0.890 | 0.994 / 0.998 / 0.998 | 0.793 / 0.781 / 0.795 | 0.933 / 0.931 / 0.938 |
| **GB** | **0.856 / 0.862 / 0.869** | **0.991 / 0.996 / 0.996** | **0.772 / 0.770 / 0.787** | **0.930 / 0.937 / 0.934** |
| GC | 0.894 / 0.884 / 0.883 | 0.993 / 0.998 / 0.998 | 0.787 / 0.774 / 0.784 | 0.926 / 0.938 / 0.933 |
| GD | 0.780 / 0.790 / 0.786 | 0.959 / 0.970 / 0.966 | 0.712 / 0.710 / 0.716 | 0.921 / 0.933 / 0.929 |

**What v1 (pilot-2) can and cannot see.**

- The v1 grid is 9 × 12 rays at 0.3 m, spanning x ±1.2 m and y −1.7…+1.6 m (`obs_layout.py:67`).
- **What it covers:** the knee line (|y| ≤ 1.39 m) and everything within 1.2 m ahead or behind, so it covers the
  start of every GB corridor.
- **What it cannot see:**
  - The far end of the corridor: up to 1.36 m ahead for forward motion, and up to 1.89 m sideways for lateral
    motion, beyond y 1.6 / 1.7.
  - About 9 % of the steps whose trigger is inside its rectangle: a 0.3 m ray pitch can step over a 0.20 m wall.
    The rect → ray drop is 0.86 → 0.77-0.79.
- **Size of the gap:** about 13-14 % of GB-blocked steps have no trigger cell in v1's rectangle, and 21-23 % have
  no v1 ray on one. v2 (±1.65 × ±2.25 m at 0.15 m) sees 99 % / 93-94 %.
- **Consequence for pilot-2:** under v1 the payoff mostly matches what the policy can see, but roughly 1 blocked
  step in 5 is paid without a visible cause. The read is pessimistic for v2.
- **Not checked:** the split of the invisible steps by hold (lateral vs forward), and whether those steps sit at
  onset or later.

### Exposure and precision (the cost)

| | moving steps TRUE | turn-hold steps TRUE | steps TRUE in never-crash episodes (29-32 k steps, 6-8 episodes) | onsets followed by a crash before the hold ends |
|---|---|---|---|---|
| G0 today | 0.142 / 0.142 / 0.158 | 0 | 0.025 / 0.024 / 0.026 | 0.58 / 0.56 / 0.51 (n 187 / 159 / 154) |
| GA | 0.533 / 0.551 / 0.498 | 0.420 / 0.428 / 0.397 | 0.012 / 0.046 / 0.037 | 0.38 / 0.35 / 0.31 |
| **GB** | **0.589 / 0.588 / 0.534** | **0.420 / 0.428 / 0.397** | **0.081 / 0.089 / 0.055** | **0.35 / 0.33 / 0.29 (n 346 / 343 / 361)** |
| GC | 0.512 / 0.526 / 0.484 | same | 0.015 / 0.037 / 0.042 | 0.40 / 0.38 / 0.32 |
| GD | 0.665 / 0.660 / 0.609 | same | 0.098 / 0.108 / 0.078 | 0.31 / 0.31 / 0.27 |

**Reading the precision column.** T\* walks into everything it is pointed at. An onset not followed by a crash
means the command did not, in the end, drive a link into a blocker within that hold: the robot passed alongside it,
the hold ended, or the yaw disc touched a blocker the knees never reached. Onsets include on/off flicker. So the
column is a lower bound on "useful" precision, not a false-positive rate.

Even so, a policy trained on GB will be paid to stop in about half of the eval blocker tiles' moving time. This is
the behaviour that gate e (frozen, U3) demands: refuse ~89 % of approaches, turns included. It also means more
refusals than strictly needed. GA and GC cut moving-step exposure by 4-8 pp, at a cost of 0-8 covered first
crashes per row.

## 4. (e) Static payoff (`blk_payoff.py` method)

**Method.** Per second, at crash steps:

- Moving command: track_lin_vel_xy_exp (1.25, std 0.2) + penalty_tracking_error_l1 (−2.0) + BLOCKER_W × links in
  contact. Weights come from pilot `params/env.yaml:1548-1553, :2605`.
- Turn holds: track_ang_vel_z_exp (1.0, std 0.5) + reward_tracking_yaw / facing (0.2, exp(−|err|)), from
  `env.yaml:1554-1559, :2254-2282`.
- The slack zeroes the planar target. The yaw twin sets the target rate to 0 and the facing error to 0. That is
  static: in effect it holds the current heading.
- Gait, smoothness and energy terms are not modelled.

| | moving crash steps blocked | push at −0.5 | stop | push at −1.0 | stop beats push at −0.5 / −1.0 | blocker W where stop = push |
|---|---|---|---|---|---|---|
| G0 today | 0.095 / 0.118 / 0.111 | −0.45 / −0.38 / −0.41 | −0.02 / +0.01 / 0.00 | −1.05 / −0.95 / −0.97 | 0.75 / 0.74 / 0.76 and 0.91 / 0.91 / 0.92 | −0.14 / −0.16 / −0.14 |
| **GB** | **0.947 / 0.948 / 0.937** | **−0.04 / +0.04 / +0.03** | **1.18 / 1.18 / 1.16** | **−0.63 / −0.53 / −0.53** | **0.97 / 0.96 / 0.97 and 0.99 / 0.98 / 0.98** | **+0.51 / +0.50 / +0.50** (stop wins at any W ≤ 0) |

- **Margin, stop − push (GB):** +1.21 / +1.14 / +1.13 per s at −0.5 and +1.81 / +1.71 / +1.70 per s at −1.0. Today
  it is +0.43 / +0.39 / +0.41 at −0.5, and only once in contact.
- **Before contact** (P TRUE, moving command, before the first crash; 30 k / 25 k / 22 k steps for GB): continuing
  as done earns −0.08 / −0.10 / −0.09 per s and stopping earns 1.24 per s. Today, ~90 % of approach steps are
  unblocked, so stopping there costs about 1.3 per s (`blk_payoff.json`; `blockers.md` §3(b)).
- **Turn holds** (GB, yaw-blocked share 0.94-0.96 of turn crash steps): push 0.51-0.53 vs stop 1.20 at −0.5, and
  −0.01 to −0.05 vs 1.20 at −1.0.
  - Today, without the twin, stop (0.79-0.81) already beats push (0.30-0.31) once in contact at −0.5, because a
    0.3 rad/s command scored with std 0.5 costs little to refuse.
  - The twin matters before contact. Refusing a turn today costs 1 − exp(−0.3²/0.25) = 0.30 per s on the rate term,
    plus a growing facing loss of up to 0.2 per s (arithmetic, not replayed).
- **Dose.** With GB, the planar terms alone favour stopping by ~0.57-0.61 per s at contact and by ~1.33 per s
  before it. So BLOCKER_W −0.5 is enough for the static incentive. −1.0 adds margin wherever the predicate still
  misses (~4 % of crash body-steps). Dose was not the limiter; the predicate geometry was.

## 5. (d) False positives and "stop near any tall cell"

| row (T\* unless noted) | blocker cells in raster | max height (m) | GB predicate TRUE (all / moving steps) | height-shadow at ≥0.3 / 0.5 / 0.6 m, moving steps | episodes with any shadow at ≥0.6 m |
|---|---|---|---|---|---|
| straddle es1 / es2 | 0 / 0 | 0.725 / 0.72 | 0.000 / 0.000 | 0.75 / 0.75 / 0.46 and 0.75 / 0.74 / 0.40 | 0.65 / 0.55 |
| ledge_up es1 / es2 | 0 | 0.035 (sunk pad: the floor is −h) | 0.000 | 0.31 / 0 / 0 and 0.26 / 0 / 0 | 0 |
| terraces es1 / es2 | 0 | 0.435 / 0.43 | 0.000 | 0.56 / 0 / 0 and 0.61 / 0 / 0 | 0 |
| snags es1 / es2 | 0 | 0.23 | 0.000 | 0 / 0 / 0 | 0 |
| field_hard es1 (nrec replica) | 0 (no kind layer) | 0.12 | 0.000 | 0 / 0 / 0 | 0 |
| blockers (agreement check, GA geometry, raw) | > 0 | – | kind-TRUE share 0.37-0.40 | identical to kind at every threshold (agreement 1.000 both ways) | – |

**Height-shadow definition.** The same corridor and disc, with "trigger" = a cell whose height_field value is at
least h above the median terrain_z under the six feet. This is what the PLAN's wording, "computed from the height
field", would give.

- **The kind-based predicate never fires off blocker tiles.** This is structural: the reward predicate reads ground
  truth, which is legitimate for a privileged reward term. It holds in training too: the field columns of the site
  generator rasterise to KIND_FIELD_BLOCK / KIND_FIELD_PIT (11/12, `site_terrains.py:628`), not 7/8.
- **A height-based predicate would teach "stop near tall cells".**
  - At ≥ 0.3 m it fires on ledge_up risers (26-31 % of moving steps) and terraces (56-61 %).
  - At ≥ 0.5-0.6 m it still fires on straddle in 40-75 % of moving steps (55-65 % of episodes).
  - No threshold separates the two at the eval band. Straddle beams are 0.48-0.70 m there
    (`site_terrains.py:117,128`; cap 0.70). Chests are 0.60 + 0.60·d_site ± 0.05: 0.67 m at training level 1
    (d 0.111) and 0.96-1.2 m at eval.
- **The remaining risk is the policy's, not the predicate's.**
  - The policy sees heights, not kinds. Chests at the training levels where blockers have sat (0.60-0.75 m at
    d ≤ 0.25) overlap straddle beams at d ≥ 0.6 (0.48-0.70 m). PLAN deferred item 12 already names this overlap;
    the STOP-1 critic flagged it.
  - Shape still differs (narrow ring beams 0.25-0.45 m wide vs 0.6-1.2 m boxes and 0.2 m-thick walls 0.8-2.0 m
    tall), so the scan can separate them in principle. Whether a policy does is not checked.
  - Two levers, both product or ladder decisions for the plan:
    - raise the chest ladder floor above the straddle cap (for example, ≥ 0.8 m);
    - pre-register the straddle / ledge_up translate tracking ratio as a pilot-2 co-read, as the critic suggested.

## 6. Recommendation

**Adopt GB.**

- **Definition.**
  - Corridor from the chassis edge to r_K(φ) + 0.16 + 0.5 m along the command, with |b| ≤ 1.4 m.
  - Kind raster, blocker kinds only.
  - Latched for the rest of the hold while a blocker cell stays within 1.96 m of the root.
  - Yaw twin with R_y = 1.61 m: target yaw rate 0 and facing held.
  - Knee semi-axes 0.70 × 1.23 m (tibia-origin p99, measured here). These replace the FK toe envelope (1.43 × 2.24 m)
    of the CHARTER 2026-10-28 "slack envelope" entry, which the diagnosis already overturned.
- **Numbers, pilot es1 / T\* es1 / T\* es2:**
  - (a) crash body-steps TRUE 0.961 / 0.963 / 0.963; first crash 0.954 / 0.965 / 0.939.
  - (b) trigger in v1 rect / ray 0.86-0.87 / 0.77-0.79; v2 0.99-1.00 / 0.93-0.94.
  - (c) lead p10 2.7-2.9 s (0.60-0.67 m), p50 4.0-4.9 s (0.91-0.96 m); ≥ 1 s for 0.94-0.97 of first crashes.
  - (d) FP 0.000 on straddle, ledge_up, terraces, snags and field_hard.
  - (e) stop − push +1.13 to +1.21 per s at −0.5 and +1.70 to +1.81 per s at −1.0; before contact, stop − continue
    +1.33 to +1.35 per s.
- **Why GB over the others.**
  - GA (w 1.2) loses 4 first crashes on es2 (0.890 vs 0.939) for 4-6 pp less moving-step exposure.
  - GC (swept, narrow laterally) loses 3-8 first crashes per row.
  - GD (lead 0.9) gains 0-1 first crashes per row but drops v1 visibility to 0.78-0.79 (rect) / 0.71-0.72 (ray) and
    raises exposure to 0.61-0.67.
  - If the planner prefers less over-refusal, GA is the fallback (the same rule with w 1.2).
- **For the code_sha move and its CPU gate (product code not touched here).**
  - Implement it as a replacement of `blocked_probe_points` / `blocked_from_kinds`
    (`site_task_math.py:164-210`), plus a per-env latch state and a yaw entry in the slack swap set.
  - The yaw swap needs `track_ang_vel_z_exp` and `reward_tracking_yaw` twins. Neither is in today's SLACK_SWAP:
    `site_rewards.py:26-29` leaves yaw rate and facing untouched.
  - Add a telemetry tag for the blocked share (and the latched-only share) per blocker column.
  - The pre-registered replay line is the one this probe measures. Re-running `probe_slack.py` against the product
    function should reproduce section 3 for GB to within float noise, with the in-scan shares stated.

## 7. Caveats and not checked

- **Obedient policies.** The replays are on policies that never stop (T\*, pilot). Once a policy learns to stop,
  its approach states change. Lead and exposure are for obedient trajectories.
- **Eval schedule only.** Training commands (10-s random-direction segments, speeds up to 0.35) were not replayed.
  Lead in seconds scales as 1/speed.
- **Static payoff.** It ignores gait, energy and smoothness terms. Those favour standing still and add to the stop
  margin.
- **Possible exploit (not checked).** With the latch, a policy could steer a blocker into its corridor to collect
  standing income for the rest of a hold; standing is also cheaper on energy terms. The corridor follows the
  command and drift costs tracking, so the incentive is bounded. Suggested telemetry: the cross-track deviation in
  the 2 s before onset.
- **Uncovered body-steps.** The ~4 % of crash body-steps GB misses, and the 5-8 first crashes per row it misses,
  were not characterised (hold, body, geometry).
- **Measurement choices.**
  - The v1/v2 visibility split by hold and by onset-vs-latched was not computed.
  - "Ray on trigger" uses nearest-pixel lookups of the ray xy on the 0.08 m raster, not the raycast mesh.
  - The height-shadow floor is the median terrain_z under the feet. On straddle that can be the beam top if
    several feet stand on it (judged rare; not checked).
- **Unmeasured rows.** field_light, rubble, ramps, pits, trench and ledge_down were not replayed for false
  positives. Their rasters contain no blocker kinds, so the kind predicate is 0 by construction; the height shadow
  there was not computed.
- **Unmodelled payoff pieces.** The yaw twin's facing hold is modelled as error 0 (the instantaneous heading). A
  facing target latched at onset would re-grow the error if the robot keeps turning.
