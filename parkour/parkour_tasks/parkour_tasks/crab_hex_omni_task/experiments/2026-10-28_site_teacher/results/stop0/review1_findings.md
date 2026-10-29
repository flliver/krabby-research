## gates GS-1 [major] Gate-b co-gate statistic can be met by a refusing teacher (median hides minority refusal; median-of-4 holds tolerates one dead hold; cross-track motion is unscored)

**claim**: The frozen co-gate (readout.track_ratio_median: per-episode median over fwd/lat_l/diag/back of tracking.vx.ratio, then median over COMPLETED episodes, line 0.70) does not implement PLAN gate b's 'a gain cannot come from refusing to move'. (a) The outer median ignores any refusing fraction below 50 % of completed episodes: a teacher that crosses in 55 % of episodes and refuses (completes without crossing) in 40 % reads completion 0.95, gain +0.95 over T* 0.000 and a track median ~0.95 -> PASS with the effect size inflated by 0.40; a verdict flip occurs in the band genuine-crossing < 0.20 but > half of completed (e.g. 0.19 cross / 0.18 refuse / 0.63 fall: gain 0.37, CI-lb 0.30, track median ~0.75 -> PASS). (b) The inner median of 4 holds tolerates one hold at ~0, and vx.ratio scores only the along-command velocity component (cross-track motion free; tracking.direction.cross_track_ratio is not read). The hold geometry (fwd +x 2.0 m, lat_l +y 1.76 m, diag 2.0 m, back -x 1.76 m) fits three of four holds inside the safe disc left by the hazard, so a 100 % refuser confined to R = 1.3 m (ledge pad 1.7 m; T* falls at r 1.43) reads up to 0.86, and to R = 1.55 m (trench inner edge 2.175-2.235 m; T*'s observed stuck margin 0.6 m) up to 0.99 (random-search bound over paths with <= 0.35 m/s). Only the naive 'push against the edge' refuser is caught (bound 0.33-0.42; T* measured 0.34-0.59 on its stuck rows).

**failure_scenario**: Step 9 reads gate b PASS (and confirmation/replication PASS, same statistic) for a teacher whose completion gain is partly or wholly from staying inside the trench ring / on the ledge pad; the head is accepted and the reported gain (up to +1.0) is not a crossing rate. Conversely the recorded effect size feeds the PLAN's 0.20 / 0.15 lines with up to 0.4 of non-crossing completion.

**evidence**: readout.py:601-617 (statistic), :716-724 (co-gate); thresholds_draft gate_b.track_line = 0.70 all rows. scratchpad review_gate_semantics/refuser.py: best refuser median R=1.3 no-prepos 0.86 (ratios [0.03,0.91,0.80,0.93]), R=1.55 0.99 ([0.11,1.0,0.99,1.0]); straight pusher 0.33/0.39. geom.py on T* rows: stuck-row per-episode medians straddle p50 0.53, snags 0.59, ledge_up 0.34 (share >= 0.70: 0.00/0.01/0.00); field_hard completed 0.95 (0.99 >= 0.70). Per-episode MIN hold ratio separates cleanly: T* field_hard completed share min >= 0.4 = 0.96 (>= 0.5: 0.92) vs straddle/snags/ledge_up/terraces 0.00-0.01, rubble 0.12; every refuser plan found has one hold <= 0.11.

**proposed_fix**: Before freezing (pre-registered, no new-teacher number read): define an episode as TRACKED iff every translate hold (fwd, lat_l, diag, back) has vx.ratio >= 0.40 (or 0.50), and make gate b's gain statistic completed AND tracked (readout.gate_b: fn = eps_tracked instead of eps; same lines, same pairing); keep the existing median as a report. Record the T* calibration above in the thresholds decisions block. If the AND is judged too strong, the minimal alternative is to replace the two medians by the share of completed episodes that are tracked (>= 0.90).

**SKEPTIC** refuted=False sev=major

I could not refute this. The code does what the finding says. readout.track_ratio_median takes the median over the four translate holds' vx.ratio, then the median over completed episodes. gate_b compares completion with fn=eps and checks the co-gate only as `v >= line`, with line 0.70 on every row. Nothing in it bounds the share of completed episodes that never crossed, and nothing reads a crossing.

PLAN and CHARTER do not cover this either:
- The slack, which treats stopping as acceptable, applies to blocker kinds only (DESIGN BLOCKER_KINDS "slack, crash, gate e").
- VOID kinds use lenient demotion: "stopping at the rim holds".
- So for trench, stopping at the rim is a stable training outcome, and an eval episode in which the robot stops at the rim counts as a completed episode.

(a) The mixture hole is plain arithmetic on a median. Up to half of the completed episodes can be refusals and the co-gate cannot see them.

(b) I tested the "adversarial pre-positioning" objection with a refuser that only reacts to the current command, using the real schedule geometry. Such a policy cannot know future holds and is penalised for cross-track motion. The test confirms the finding anyway:
- A refuser that just stops at radius R reads a median of 0.28 to 0.45 for R from 1.0 to 1.8, and 0.68 at R 2.1. The co-gate catches it, as the finding says.
- Suppose instead the refuser keeps the command component it can follow without moving outward, sliding along the hazard edge. That is the projection that minimises |v − c|², i.e. the reward-optimal refusal under an L2 tracking reward.
- That sliding refuser reads 0.52 at R 1.0, 0.65 at 1.3, 0.75 at 1.55, 0.83 at 1.8 and 0.91 at 2.1. Each time the diag hold reads about 0.0 and the other three are high.
- So on trench, where the chassis can sit about 1.5 to 2.1 m from the centre before the 2.175 m inner edge, a realistic 100 % refuser passes the 0.70 line. This failure does not need an adversarial path search.

I re-computed the T* calibration the finding gives and it matches:
- Share of completed episodes whose weakest hold reaches 0.4 (then 0.5): field_hard 0.96 (0.92), field_light 1.00, ramps 1.00, straddle, snags and terraces 0.00, ledge_up 0.01, rubble 0.12.
- Medians of the per-episode medians: field_hard 0.953, straddle 0.527, snags 0.586, ledge_up 0.337.

Two further points:
- The confirmation path (gate_b with confirm=True) skips the co-gate entirely, so es3–4 confirmation has no protection against refusal at all.
- Freezing now costs nothing: no new-teacher number has been read, and the needed data already exist in the eval output.

Evidence: Code: readout.py track_ratio_median (median of the 4 translate holds' vx.ratio, then median over schedule_complete episodes). gate_b: compare(..., fn=eps) for the gain; the co-gate is `v >= line - EPS`. With confirm=True the co-gate block is skipped.

Manifest: fwd 0.25 m/s at dir 0, lat_l 0.22 at π/2, diag 0.25 at π/4, back 0.22 at π, 8 s each.

DESIGN 3.3: trench r_c 2.4 m, width 0.15–0.45, R_cross = r_c + w/2 + 0.5. ledge_down R_cross = R_pad + 1.5 = 3.2 m.

DESIGN promotion table: VOID demotes only on "failed ∧ ¬crossed" ("stopping at the rim holds"). Slack applies to blocker kinds only.

Scratch sim /tmp/claude-1000/-home-nickmagus-krabby-krabby-research/f57d7025-4aef-4989-b72c-be2878927e96/scratchpad/review_refuteGS1/reactive.py:
- stop-at-R refuser, median by R: 1.0 → 0.28; 1.3 → 0.32; 1.55 → 0.39; 1.8 → 0.45; 2.1 → 0.68.
- slide-along-edge refuser, median by R: 1.0 → 0.52; 1.3 → 0.65; 1.55 → 0.75 (holds [0.77, 0.72, 0.01, 1.0]); 1.8 → 0.83; 2.1 → 0.91. Weakest hold 0.00–0.05 in every case.

T* rows, /tmp/claude-1000/-home-nickmagus-krabby-krabby-research/f57d7025-4aef-4989-b72c-be2878927e96/scratchpad/review_refuteGS1/minhold.py:

| row | completed eps | weakest hold ≥ 0.4 | weakest hold ≥ 0.5 | median of medians |
|---|---|---|---|---|
| field_hard | 174 | 0.96 | 0.92 | 0.953 |
| field_light | 200 | 1.00 | 1.00 | |
| ramps | 174 | 1.00 | | |
| straddle | 167 | 0.00 | | 0.527 |
| snags | 84 | 0.00 | | |
| ledge_up | 98 | 0.01 | | |
| terraces | 72 | 0.00 | | |
| rubble | 92 | 0.12 | | |

Data for a direct check exist: raw/episode_XX.npz has root_pos_w (825×3), and site_rec/layers.npz carries the per-tile cross_r.

Better fix: A more direct fix, still pre-registered: define an episode as CROSSED when the largest horizontal distance of root_pos_w from the tile centre reaches the tile's R_cross (read from site_rec/layers.npz). This is the same "crossed = ep_r_max ≥ tile_cross_r" rule the training curriculum already uses (DESIGN promotion_mask_site). Then take gate b's gain (and the confirmation's) on "completed and crossed" instead of "completed".

Why this is better than the finding's per-hold rule:
- It states the PLAN's intent ("a gain cannot come from refusing to move") directly.
- It does not punish a genuine crosser that slows down on one hold.
- It does not depend on how the schedule's geometry interacts with the median.

R_cross is reachable by a tracker: about 4.66 m after diag, against a trench R_cross of about 3.0–3.1 m and ledge_down 3.2 m. T* scores 0 either way, so the baseline does not move.

Keep the existing median co-gate as an extra line, and apply it on the confirm=True path too, which currently skips it.

If raw-trajectory reading is judged too much plumbing before STOP 0, the finding's fallback is acceptable and calibrated: count an episode as tracked only if its weakest translate hold is ≥ 0.40. Freeze it with the T* calibration recorded (field_hard 0.96, stuck rows 0.00–0.12).

## gates GS-2 [major] Trench primary row: the fwd hold ends exactly at the trench's inner edge, so the eval forces an oblique crossing at the hold boundary (along-path width 0.60-0.81 m), not the 0.45 m perpendicular gap the traversability check certifies

**claim**: Holds run stand 75-475, fwd 475-875, lat_l 875-1275 steps. T* on site_trench falls at step 804-877 (p10/p50/p90), i.e. 6.6-8.0 s into the 2.0 m fwd hold, root r 2.04 m with a foot at r 2.27 m over terrain_z -0.39 m; 87 % fall in the last 1.4 s of fwd, 13 % in the first 0.05 s of lat_l (the STOP-0 fact 'T* falls in the lat_l hold' is wrong). The ring (r_c 2.4, w 0.33-0.45 at d 0.6-1, inner edge 2.175-2.235 m) is reached as the command switches to lat_l (+y) at a point where the radial is 34 deg off x, so the path crosses the trench at 56 deg to the radial: along-path width w/cos(56 deg) = 0.60-0.81 m, with the +x feet over the void for the first ~3.6 s of lat_l. readout.traversable compares only the perpendicular ladder top (0.45) with GAP_CAP_M (0.45; FK limit 0.88): the row as scheduled sits at 0.68-0.92 of the FK limit, not at the cap. DESIGN 3.5's forced-crossing check uses radial rays, not the schedule's path.

**failure_scenario**: A teacher that learns the 0.45 m perpendicular step-over on its curriculum rings fails the eval row's oblique boundary crossing -> gate b 'no gain' -> HALT after the 20-22 GPU-h chain, or the pilot's STOP-1 gain reads 0 and re-plans; the verdict is about a crossing nobody pre-registered. The ledge_down row is fine (T* falls mid-fwd at r 1.43, radial).

**evidence**: geom.py + segment boundaries: trench es1 fall step p10/50/90 804/829.5/877, root r at fall p50 2.04, max foot r 2.27, terrain_z under feet -0.39; 'segment at termination fwd 179 / lat_l 21' pooled es1-2; preview traversability trench top_m 0.45 cap 0.45 fk_limit 0.88. DESIGN 3.3 trench r_c 2.4; manifest schedule fwd 0.25 m/s x 8 s = 2.0 m.

**proposed_fix**: Decide before freezing and record in CHARTER: either (a) accept and state that the trench primary tests an oblique ~0.6-0.8 m along-path crossing at the fwd->lat_l boundary (then the fk_reach limit 0.88, not the 0.45 cap, is the traversability reference), or (b) re-site the trench ring so the fwd hold crosses it radially mid-hold (r_c ~1.5, as the ledge pad) in the eval manifest and re-run T*'s trench rows + flat twins (4 rows, ~0.3 GPU-h) before STOP 0 closes; (b) must happen before any new-teacher number.

**SKEPTIC** refuted=True sev=minor

The finding is partly right on the facts but wrong on what follows from them. Five checks:

(1) T* does not fail an oblique crossing. It steps into the trench radially during the fwd hold. In 87 % (es1) and 92 % (es2) of episodes the fall happens in segment 1 (fwd). The robot's polar angle about the tile centre at the fall is within ±14° of the fwd axis (p50 about -6°). Root r at the fall is 1.88-2.19 m, and the furthest foot is at r 2.2-2.5 m over terrain_z -0.3 to -0.45 m. The 34° figure is where the root centre would cross r_c = 2.4 under perfect tracking. It is not where the robot meets the hazard: the front feet lead the root by about 0.25-0.4 m, so they reach the inner edge (2.175-2.235 m) at root r about 1.9 m, inside the fwd hold. The failure STOP 0 qualified the row on is the perpendicular step-over that the 0.45 m cap describes.

(2) The row stays traversable even on the oblique reading. The along-path width of 0.60-0.81 m is inside the FK limits in fk_reach.json: gap_fore_aft_max 0.88-0.92 and gap_lateral_max 1.05. In lat_l (+y) the leading feet are the lateral legs (default toes at |y| about 0.98), so 1.05 m is the relevant limit, which puts the oblique case at 0.57-0.77 of it. PLAN STOP 0 asks for "inside the forward-kinematics envelope, gap width included", and that holds either way. GAP_CAP = min(0.45, ...) is a deliberate conservative cap, not a limit the row has to sit at. A foot is also not forced to step along the body's path.

(3) The premise that training teaches only perpendicular crossings is false. The omni command cfg resamples every 6 s (crab_hex_omni_command.py:1455, resampling_time_range=(6.0, 6.0)). A robot leaving the pad typically meets the trench at r 2.175 during its second command segment, so training crossings come at arbitrary angles to the radial.

(4) Gate b is paired: new minus T* on the same frozen manifest (generated from a sha-pinned spec), same geometry and same schedule. Both teachers face whatever crossing the schedule produces, and the row and schedule are fixed before any new-teacher number. So "a crossing nobody pre-registered" does not hold.

(5) Fix (b) would make things worse. A ring at r_c about 1.5 with w up to 0.45 has its inner edge at 1.275 m. That is below the 1.46 m toe reach from the pad centre in DESIGN 3.5, so the spawn would touch the hazard, against the pad and spawn rules. The ledge pad edge is at R_pad 1.7, not 1.5. Re-siting a row after reading T*'s fall pattern on it would also be a post-hoc row change, which the freeze-before-reading rule exists to prevent.

What remains true is minor and only about the record. The "T* falls in the lat_l hold" wording in the established facts is wrong: falls are mostly late in fwd. Also, for a teacher that does cross, the full-body crossing straddles the fwd to lat_l boundary. A one-line CHARTER note covers both.

Evidence: Scratch script /tmp/claude-1000/-home-nickmagus-krabby-krabby-research/f57d7025-4aef-4989-b72c-be2878927e96/scratchpad/review_gs2/traj2.py. It reads raw/episode_*.npz (root_pos_w, foot_pos_w, segment_id) from SITE6_tstar/site_trench__omni/seed001/2026-10-29_04-17-01 and seed002/2026-10-29_04-18-44, with the tile centre taken from site_rec/layers.npz terrain_origins (spawn offset from the origin is 0.0).

- Segment at termination: es1 fwd 87 / lat_l 13; es2 fwd 92 / lat_l 8.
- Fall step p10/50/90: 804 / 829.5 / 877 (es1) and 802 / 829 / 871 (es2).
- Root r at the fall p10/50/90: 1.88 / 2.04 / 2.19 (es1).
- Polar angle at the fall p10/50/90: -9.1 / -5.5 / 2.8° (es1), -9.4 / -6.5 / 2.0° (es2); the largest absolute value is 13.7°.
- The lat_l falls are also near-radial (|angle| ≤ 13.7°, r 1.95-2.54) and some come late, at steps 997-1204, not all in the first 0.05 s.
- fk_reach.json per_leg: gap_lateral_max 1.049, gap_fore_aft_max 0.880 (middle legs) and 0.923 (front and rear legs).
- DESIGN 3.5: "the toe reach from the pad centre is ≤ 1.46 m, so a spawn never touches a hazard".
- crab_hex_omni_command.py:1455: resampling_time_range=(6.0, 6.0).
- PLAN Gates: gate b is "pooled new − T*" on the same primary rows.
- manifests/scenarios_site.yaml is generated from site_step6.spec.yaml (sha256 ed9c0fa897da81f3).

Better fix: Keep the trench row and its geometry as they are. Add one line to the STOP-0 CHARTER entry with two points. First, T* trench falls occur late in the fwd hold on a near-radial approach (es1 87 %, es2 92 %), which corrects the "falls in the lat_l hold" wording. Second, a successful crossing straddles the fwd to lat_l boundary, with the root's along-path width up to about 0.81 m, still inside the fk_reach gap limits (0.88 fore-aft, 1.05 lateral). Optionally, readout.traversable could report fk_limit_m alongside cap_m, which it already returns. No re-siting and no GPU re-run.

## gates GS-3 [major] Primary-row result (2 floor rows, no step-up or clutter row, pits excluded) is a structural artefact of the frozen hazard-event rules, not evidence; gates b/c/d then certify only void/drop crossing at T* = 0.000

**claim**: For ledge_up, terraces, snags and rubble the frozen hazard event (riser contact, body/leg contact > 50 N near the kind, foot on a rubble step) fires during normal successful traversal, so the completed-episode base rate is 0.39-0.77 against the 0.10 cap: these kinds can never satisfy 'falls hazard-caused' whatever their fall attribution (fall-window rates 0.87-1.00). Pits (T* 0.005, 199 falls, fall-window rate 0.99) fails on base 0.20 (fallback, 303/1543) or 0.89 (the 'completed' source: 64 windows from ONE episode, because MIN_WINDOWS = 20 counts windows not episodes). Hence 'one per family' yields only trench and ledge_down (both T* 0.000 and T*-flat 0.000), the clutter/step families are empty by construction, gate c's 'T* gap + 0.20' and the STOP-0 'T* flat gap measured' condition are vacuous 0 - 0 on both primaries, and the PLAN's flagship holes kind is outside every gate.

**failure_scenario**: A teacher accepted as 'terrain-responsive' is certified only on a trench ring and a ledge drop; snags/rubble/terraces/ledge_up/pits competence (where T* is partly competent and a gain would be measurable above the floor) is never gated, and the report's 'one per hazard family' framing overstates coverage. Not a wrong verdict under the PLAN's table, but a narrowed one that should be stated before the run, not after.

**evidence**: stop0_preview.json: ledge_up base 0.672 (completed), terraces 0.771, snags 0.394, rubble 0.534; pits base_sources_per_seed ['fallback_falling_ge2s','completed'], pooled 'completed' 57/64 from the single schedule_complete episode (es2), fallback 303/1543 = 0.196; attribution.py MIN_WINDOWS = 20, BASE_MAX = 0.10, HAZARD_RATE_MIN = 0.70; make_thresholds.FAMILIES; T*-flat trench/ledge_down es1-2: 0/100 completed each (rows checked).

**proposed_fix**: Keep the frozen rule (changing it after reading T*'s numbers is post-hoc) but record in CHARTER at STOP 0 that the step-up and clutter families are structurally non-qualifying under rules a7a00911 and that pits fails on base specificity of a 40 %-cover scatter field; pre-register now (before any new-teacher row) report-only pits, snags and rubble rows for the new teacher at es1-2 (~0.5 GPU-h) so the close can describe coverage; and fix MIN_WINDOWS to count episodes (>= 5) as well as windows for any later campaign.

## gates GS-4 [major] Crash threshold 50 N: the rule's data term is vacuous (p99 over a 99.78 %-zero sample), so the line is an un-calibrated floor at the level of benign leg brushes

**claim**: gate_e.crash_n = max(50, 3 x p99) with p99 computed over every body x step sample, 99.78 % of which are zero; p99 = 0 for any plausible policy, so the rule can only ever return the 50 N floor and DESIGN 11.3's intent (a threshold above benign non-foot contact) is not implemented. The conditional benign distribution on T* field_light (legs on field blocks, no blockers) is p50 83 N, p90 224 N, p99 608 N: at 50 N a single leg brush of a chest in an 80 s episode is a 'crash episode'. T*'s insensitivity (0.86 at 50 N, 0.85 at 100-500 N, 0.78 at 500 N es2) says T* hits hard; it says nothing about the residual brushes of a teacher trained to avoid blockers, which is exactly the teacher the 10 % absolute line judges.

**failure_scenario**: A teacher that avoids blockers but brushes a chest with a tibia at 60-200 N in > 10 % of episodes fails gate e -> 'e fails -> not accepted, HALT'; or, with the pilot's training CRASH_N set to a different number than the gate's, training and gate disagree on what a crash is.

**evidence**: make_thresholds.crash_rule; draft decisions.crash: quantiles p99 0.0, p99.9 92.25, nonzero_share 0.00224, nonzero p50 82.75 / p90 224.4 / p99 608; task facts: T* blocker crash rate 0.86 @50 N, 0.85 @100-500 N (es1), 0.82/0.78 (es2). attribution.py CONTACT_N = 50 for the snag/straddle hazard rule too.

**proposed_fix**: Pre-register the threshold from the conditional (nonzero) benign distribution, e.g. crash_n = p90 of nonzero non-foot |F_xy| on T* field_light es1-2 outside fall windows = 224 N (or state explicitly that 50 N is a policy choice meaning 'any contact'), set the pilot/chain training CRASH_N equal to it, and have gate e report the new teacher's crash rate at 50 / 100 / 250 / 500 N alongside the gated value.

## gates GS-5 [major] Blocker row: 7 % of T* episodes die at step 0 from a reset-frame contact transient (hip force > 500 N, no blocker within 1.85 m); gate e's absolute line and the training blocker column inherit it

**claim**: On site_blockers T* has 14/200 episodes (es1 5, es2 9) with n_steps = 1, termination 'fall' via crab_failure at step 0; the crash recorder shows body/hip/femur |F_xy| of 17-37 kN or inf at step 0, while the nearest blocker cell is 1.85-3.07 m from the spawn (toe reach 1.46 m). Alive envs on the blocker and straddle rows also carry step-0 non-foot forces (p90 10 kN / 6.3 kN; trench row 0): a reset transient on tiles with raised meshes, not behaviour. Gate e counts the dead episodes as falls for both teachers (cancels only if the transient is deterministic per env seed, unverified) and in the denominator of the absolute crash line (10 % of 200 = 10.75 % of live episodes); the alive-env step-0 transients escape crash_steps only because the raster 'near' gate is false at the spawn. In the site training stage the blocker column will see the same reset deaths as falls (blockers demote only on fall/crash) plus spurious collision penalties at reset.

**failure_scenario**: The blocker column never promotes (or promotes noisily) in the pilot and chain, STOP 1's blocker-crash read and gate e are computed over a row with 7 % dead weight, and a terrain draw with a blocker within 2 px of the spawn would turn a reset transient into a counted crash.

**evidence**: scratchpad review_gate_semantics/spawn.py and spawn2.py: dead envs es1 [13,22,27,28,78] es2 [3,4,17,27,39,68,79,88,96]; min blocker distance 1.85-3.07 m; step-0 max non-foot |F_xy| dead 29760/37504/inf, alive p90 9960 (blockers), 6308 (straddle), 0 (trench); term_crab_failure True at step 0 for exactly those envs; parkour_mdp_cfg.py:1414 crab_failure hip contact_force_threshold 500 N; raw root z 1.085, feet z 0.05, flat terrain_z under the spawn.

**proposed_fix**: Before the pilot: find the cause (reset-frame contact with the heightfield mesh on tiles with tall features) and confirm on the pilot smoke whether blocker-column episodes die at reset in training. For the gates, pre-register now: the crash recorder and the crash-quantile rule skip step 0; gate e's absolute line is read over episodes alive after step 0; the step-0 death set must match between the new teacher and T* at the same env seed, else the row is INVALID for pairing.

## gates minor findings

- GS-6: Gate d at es1 only is a two-number point test with no noise margin; any single-row shortfall fails the label -- gate_d reads one contrast per primary row at es1 (2 numbers) and status_of fails the gate if either row is below 2.0 x T*; no SE or pooling is defined, and T*'s hazard-state bank on the two primaries is small (T* falls within 7-8 s of the first hazard approach in every episode). The same single-seed ratio feeds STOP 1's 'saliency >= 2x' continue rule. FIX: Record only: state the gate as 'both rows at es1' explicitly, and have probes.py report a bootstrap SE over episodes of each contrast so the close can say whether a miss is within noise.

## gates checked_ok

- Names, ckpt (model_25992.pt), candidates (7 rows with T* pooled completion <= 0.60) and the STOP-0 preview's qualifying set [trench, ledge_down] match the rows on disk (completion trench 0.000, ledge_down 0.000, 200 falls each; flat twins 0/100 completed at es1 and es2).
- stop0.ladders top_m = kinematic ladder parameter at d_hi 1.0 (trench 0.45, ledge_down 0.35, ledge_up 0.30, terraces 0.20, snags 0.20, rubble 0.25) and the uncommitted traversable() dict-entry fix read fk_reach caps correctly (all within; limits 0.88 / 0.46 / 0.82 / 1.08).
- track_ratio_median selects exactly fwd, lat_l, diag, back (speed > 0, move_turn excluded); tracking.vx.ratio is the along-command component (lat_l on straddle: actual 0.031 / cmd 0.22 = 0.14), and its completed-episode medians reproduce the task's numbers (field_hard 0.95, straddle 0.53, snags 0.59,
- gate_b.track_line rule: T* completes 0 episodes on both primaries, so the 0.70 anchor applies; the max(0.70, m - 0.10) clause cannot lower the line on a stuck row (T* stuck medians 0.34-0.59 would otherwise have set 0.24-0.49). The anchor itself is the right 'pushing refuser' separator (T* share >= 
- history_rule_rows = [] is correct and vacuous as PLAN item 10 predicted: extents at d_hi trench 0.45 x 0.45, ledge_down 0.35 x 1.7 vs depth <= 0.21; at the rows' lower difficulty 0.6 the depths are still 0.31 and 0.23, so no draw in the row resolves. stop1_mode then keeps 10 frames.
- stop1.slope_threshold 5e-4 levels/it: OLS over the last 1000 iterations has slope SE ~1e-5 to 1e-4 for per-iteration level noise 0.1-0.5, so the line is well above noise; blockers are exempt in stall_and_slope; a kind pinned at the top level reads slope 0 (not rising).
- gate_a suite: trained_translate [fwd, side, back, diag] = F19 p3b trained categories that are translate; R / Rg come from the v1.2 resolution file; env_seeds [1] matches F19's suite read. gate_a payload stage_read is plumbing only (line 135 kg).
- gate_c: pairing new vs new_flat on (es, env_index) with the same env seed gives identical terrain draws; the 'T* gap + 0.20' clause is 0.20 on both primaries (T* and T*-flat both 0.000), consistent with pooled_min, so it cannot reject a true gain.
- Gate e relative lines are trivially satisfied against T* (0.86 crash, 0.225 falls); the absolute 0.10 line is the binding one as the PLAN intends; crash_steps excludes the fall window and uses the dilated-raster 'near' gate so non-blocker leg contacts (field blocks) never count.
- Neutrality facts and the like-for-like recorder rule (banks es1 only) do not affect any gate statistic: the only thresholded quantity that reads reported forces is the crash rule, which is insensitive at the ULP level.
## code F1 [major] freeze() and STOP 0 ignore the gate-c validity control; the validity rows are still MISSING and would be frozen as pass=None

**claim**: stop0_mode computes validity_control, but no row's `qualifies` depends on it. make_thresholds.freeze() copies it into decisions as {pass, gap} and refuses nothing. The PLAN requires T*'s flat gap on suite and field_light to be <= 0.05, checked at STOP 0 before any new-teacher number. Right now suite__omni_flat and field_light__omni_flat do not exist at es1 or es2, so the preview shows validity_control INCOMPLETE for both. A freeze run now writes {pass: None, gap: None} without complaint. freeze() also writes `primary: []` without halting, even though its docstring says 'none at all = HALT'. It also never checks that the stop0 JSON's rules_sha256 equals the frozen a7a00911.

**failure_scenario**: Main freezes once the site twins finish but before the validity rows land, or after they land with T* gap > 0.05. Gate c's ablation is then frozen as the perception test without the control that shows `flat` mode is clean on flat ground. Step 8 and seed B (about 35-40 GPU-h) then rest on an ablation that may be unusable, and the problem only surfaces as a step-9 HALT. The PLAN forbids re-specifying at that point.

**evidence**: stop0_preview.json validity_control: suite__omni INCOMPLETE ('SITE6_tstar suite__omni_flat es1/es2: MISSING'), field_light__omni INCOMPLETE. The rows tree on disk has no suite__omni_flat or field_light__omni_flat (field_hard__omni_flat is missing too). make_thresholds.py freeze() lines `validity_control={k: {'pass': v.get('pass'), 'gap': ...}}` have no assert. readout.stop0_row conds hold only completion, hazard, traversable, scan-visible and flat-gap.

**proposed_fix**: Before freezing, make freeze() refuse unless every stop0.validity_rows entry has status OK and pass True (otherwise HALT and notify). Also refuse when primary == [], and assert stop0['rules_sha256'] == the recorded a7a00911. Do not freeze until Stage B's T*-flat suite and field_light rows at es1 and es2 have landed and been read.

**SKEPTIC** refuted=False sev=major

I checked every part of the claim against the code and the rows on disk, and all of it holds.

(1) The PLAN requires the check at STOP 0. Gate c's table row says: "Validity control: T*'s gap on suite and field_light ≤ 0.05, checked at STOP 0 before any new-teacher number". "Left for implementation" item 7 says step 6 includes these rows "(gate c's validity at STOP 0)". CHARTER 2026-10-28 runs them at es1 and es2 "so STOP 0 reads the gate-c validity control over two seeds".

(2) Nothing later re-checks T*'s gap. At step 9, gate_c tests only the new teacher's suite gap (readout.py line ~756). The PLAN's decision-rule table has a row for the new teacher's suite validity failing, but none for T*'s. STOP 0 is therefore the only place T*'s control is ever read.

(3) Nothing enforces it at freeze time. stop0_row's conditions are completion, hazard, traversable, scan-visible and "flat gap measured" (the row's own site twin). validity_control is never part of `qualifies`. freeze() copies it into decisions as {pass, gap} with no assert, so INCOMPLETE entries become {pass: None, gap: None}.

(4) A premature freeze is possible right now. The rows tree has no suite__omni_flat, field_light__omni_flat or field_hard__omni_flat, and the preview shows both validity entries INCOMPLETE ("MISSING (no stamp in slot)"). The trench and ledge_down flat twins already exist, so freeze() would already return the expected primaries [trench, ledge_down] and give no hint that the control is missing.

(5) Main's 12-item freeze list never mentions the validity control. The omission is in the decision being frozen, not just in the tool.

What weakens the finding a little:
- The validity rows are queued in queue_step6.sh run_B (suite_flat and field_light_flat at es1 and es2), so they will land if main simply waits for stage B.
- STOP 0 is a decide-record-notify point, so main could check this by hand.
- The `primary == []` guard is moot here: the expected result is not empty, and the docstring already says HALT.
- The rules_sha256 assert has little value. stop0_mode computes the hash live, the preview shows a7a00911..., matching the frozen value, and attribution.py has no uncommitted change (only readout.py is modified).

Even so, freezing without the PLAN-mandated control would put gate c's ablation premise out of reach of any later fix: re-specifying after new-teacher numbers is forbidden. The control costs nothing to enforce, so the defect is real.

Evidence: - PLAN.md line 320, gate c: "Validity control: T*'s gap on suite and field_light ≤ 0.05, checked at STOP 0 before any new-teacher number; for the new teacher, the suite gap ≤ 0.05 only".
- PLAN.md item 7: "Step 6 includes T*-ablated suite and field_light rows (gate c's validity at STOP 0)".
- PLAN.md line 332: the only validity decision rule is "c's new-teacher suite validity fails at step 9". There is no rule for a T* validity failure.
- readout.py stop0_row conds (line ~916-918): completion, hazard, traversable, "scan-visible", "flat gap measured". validity_control is not among them.
- readout.py stop0_mode (lines 866-871): validity_control is computed but used nowhere else.
- make_thresholds.py freeze() lines 229-232: `validity_control={k: {"pass": v.get("pass"), "gap": (v.get("gap") or {}).get("diff")} ...}` has no check. There is also no check on primary == [] or on rules_sha256.
- `ls` of /home/nickmagus/krabby/krabby-research/parkour/outputs/site_teacher/rows/lr/SITE6_tstar/ lists field_hard__omni, field_light__omni, suite__omni, the site rows, and flat twins only for ledge_down, ledge_up, pits, terraces and trench. There is no suite__omni_flat, field_light__omni_flat or field_hard__omni_flat.
- /tmp/claude-1000/-home-nickmagus-krabby-krabby-research/f57d7025-4aef-4989-b72c-be2878927e96/scratchpad/stop0_preview.json: validity_control suite__omni and field_light__omni are both INCOMPLETE ("MISSING (no stamp in slot)" at es1 and es2). rules_sha256 is a7a009115e97...
- queue_step6.sh run_B queues B.suite_flat.es1/2, B.field_light_flat.es1/2 and B.field_hard_flat.es1/2, so the rows are pending, not dropped.

Better fix: Make one change in freeze(), with no change to readout.py or to any gate.

1. Before writing the file, refuse to freeze (exit non-zero) unless every stop0.validity_rows entry in the stop0 JSON has status == "OK". MISSING or INCOMPLETE means stage B has not finished: wait and re-run readout --stop0.
2. If any entry has pass == False, refuse as well and treat it as a HALT that notifies the user. The PLAN has no decision rule for a T* validity failure, so main should not decide it alone. Record the measured gaps under decisions.validity_control as now.
3. Add the two cheap guards from the docstring: refuse when primary == [] (the docstring already says HALT), and assert stop0["rules_sha256"].startswith("a7a00911"). The hash check is optional, since the live hash already matches.

The actual freeze should run after stage B's six validity and field_hard twins have landed and been read. Main's decision list should add a 13th item stating T*'s suite and field_light pooled gaps and their pass verdict.

## code F2 [major] gate_c merges a missing or failed new-teacher suite validity into a plain FAIL, which sends the decision table down the wrong branch

**claim**: In gate_c, `conds['validity: suite gap <= 0.05'] = sv.get('status') == 'OK' and ...`. A suite_gap result that is INCOMPLETE (a missing new or new-flat suite row) therefore reads FAIL, not INCOMPLETE. Only INVALID is lifted out. A validity failure also lands in the same single FAIL verdict as a gap failure. The PLAN separates the two: a failed new-teacher suite validity means 'ablation unusable -> HALT, the user decides; never re-specify', while c failing with a and b passing means 'blind strategy -> diagnose, then the one remedy (about 12-15 GPU-h)'. `verdicts` only prints the status.

**failure_scenario**: Step 9: the new teacher clears a and b, the primary-row gap passes, and the suite_flat es2 row is missing or the suite gap is 0.07. The read-out reports c = FAIL, which reads as 'gain from a blind strategy'. That points to the remedy branch, which costs a remedy run or a wrong 'robustness teacher' delivery, when the right outcome is INCOMPLETE (rerun one row) or the validity HALT.

**evidence**: readout.py gate_c: `sv = suite_gap(...)`; the condition is False unless status OK; `out['status'] = 'PASS' if all(conds.values()) else 'FAIL'`; only `validity_suite.status == 'INVALID'` is promoted. The PLAN Decision rules table lists the two outcomes as separate rows.

**proposed_fix**: Evaluate validity first. If suite_gap is INCOMPLETE, gate c is INCOMPLETE. If the validity line fails, return a distinct status (for example ABLATION_INVALID) before the gap conditions are judged. Do this before freezing, since it decides which pre-registered branch runs.

**SKEPTIC** refuted=False sev=minor

I checked the code and the defect is real. In readout.py gate_c (lines 755-762), suite_gap() calls compare(), which returns status INCOMPLETE when a suite or suite-ablated row is missing or not OK, and INVALID when the build pairing is wrong. The validity condition is `sv.get("status") == "OK" and diff <= 0.05`, so an INCOMPLETE suite_gap makes the condition False. The gate then reports status FAIL, because only INVALID is promoted afterwards. This is inconsistent with the rest of gate_c: lines 740-742 already return status_of(...) = INCOMPLETE when the primary-row comparisons are not OK, and gates d and e also return INCOMPLETE for missing rows. A failed suite validity (gap > 0.05) also produces the same single FAIL as a failed gap condition. gates_mode()'s `verdicts` and the stdout summary in main() print only the status. The PLAN decision table keeps "c's new-teacher suite validity fails -> HALT, never re-specify" separate from "a and b pass, c fails -> blind strategy -> diagnose".

Three things make it less severe than "major":
(1) The full --out JSON keeps out["conditions"] with an explicit key "validity: suite gap <= 0.05" and the whole out["validity_suite"] dict (with its INCOMPLETE status and the why list). Step 9 is an opus/high verdict step that reads that JSON, so the information is there, only not in the one-word verdict.
(2) The blind-strategy branch in the PLAN already says "diagnose on CPU, then stop and ask: the one remedy ... would cross the cap". No remedy GPU run or delivery happens without the user, so the claimed cost ("costs a remedy run or a wrong robustness-teacher delivery") cannot happen on its own. The likely harm is a misread verdict and wasted CPU diagnosis.
(3) This does not need to be fixed "before freezing". The frozen items are the thresholds file and rules_sha256 (attribution rules). Neither changes. The fix brings the code in line with decision rows that are already pre-registered, and does not re-specify a gate. Any time before step 9 is fine, like today's other uncommitted readout.py fixes.

The confirm (es34) path never evaluates the suite, so it is unaffected.

Evidence: readout.py:740-742 returns status_of(...) (INCOMPLETE/INVALID) when the primary ablation_gap is not OK. readout.py:755-758: `sv = suite_gap(...)`; `conds[f"validity: suite gap <= {g['suite_gap_max']}"] = sv.get("status") == "OK" and sv["pooled"]["diff"] <= g["suite_gap_max"] + EPS`. readout.py:760-762: `out["status"] = "PASS" if all(conds.values()) else "FAIL"`, and the only override is `validity_suite.status == "INVALID"`. readout.py:585-586: compare() returns {"status": "INCOMPLETE"} on any not-ok row. readout.py:845 `verdicts = {k: v.get("status")}`, and main() prints only mode/verdicts/... to stdout, while --out writes the full res, including conditions and validity_suite. PLAN.md Decision rules, row 332: "c's new-teacher suite validity fails at step 9 | ablation unusable ... | HALT, the user decides; never re-specify". Row 334: "a ∧ b, but c fails | blind strategy | diagnose on CPU, then stop and ask: the one remedy ... would cross the cap".

Better fix: A smaller fix in gate_c only, with no thresholds change and no re-freeze. Right after `sv = suite_gap(...)`: if sv["status"] != "OK", return {**out, "status": sv["status"], "why": sv.get("why")}. That gives INCOMPLETE or INVALID, consistent with lines 740-742. Next, remove the validity entry from `conds` and store it as out["validity_pass"] = diff <= suite_gap_max + EPS. Then set out["status"] = "ABLATION_INVALID" if not validity_pass, else PASS/FAIL from the gap conditions. Keep the gap conditions in out["conditions"] so the gap result is still reported. Add one line to the step-9 instructions or the gates_mode summary mapping ABLATION_INVALID to the PLAN's HALT row. This can be done any time before step 9.

## code F3 [major] Gate d on ledge_down: the hazard pixel kind is the spawn pad, so every T* state is a 'hazard' state (55 % of them in the stand hold) and the two teachers end up with different reference pools

**claim**: probes.hazard_classes marks a state as hazard when any scan sample lies on HAZARD_PIXEL_KINDS[kind]. For ledge_down that kind is KIND_LEDGE, which is the raised pad disc (r <= 1.7) the robot spawns on. On T*'s es1 bank, 7284 of 7284 alive states are hazard states, 54.9 % of them in the 8-s stand hold at zero command, and 0 are no-hazard states. T*'s reference pool is therefore the suite bank only. A new teacher that steps down and walks away will instead get its own off-pad states once it has >= 2000 of them. The 2x contrast test then compares contrasts built against different references. The stand states also pull both contrasts toward 1 (they fall in the all-six-stance bin, weighted by the hazard share). For example, with T* contrast about 1, a new teacher needs about 3.2x on moving states to reach 2x overall. On trench the definition behaves: 3502 hazard and 5009 no-hazard states, 0.9 % of hazard states in the stand hold.

**failure_scenario**: A terrain-responsive new teacher clearly attends to the ledge edge while walking but reads, say, contrast 1.6 against T*'s 1.0 on ledge_down because of stand dilution or the reference mismatch. Gate d fails, so the teacher is accepted without the 'terrain-responsive' label and work stops before any student. The same statistic is one of STOP 1's three continue criteria, so it can also push a 'all below half -> re-plan' reading.

**evidence**: My re-implementation of hazard_classes (v1 grid, alive states) on SITE6_tstar site_ledge_down__omni es1 bank_w00.npz: n_alive 7284, n_hazard 7284, n_no_hazard 0, hazard share in stand hold 0.549. Trench es1: 3502 / 5009, stand share 0.009. attribution.HAZARD_PIXEL_KINDS['ledge_down'] = ('KIND_LEDGE',); DESIGN 3.3 says 'LEDGE (pad disc)'.

**proposed_fix**: Before any new-teacher number: (a) drop zero-command (stand-hold) states from both the gate-d hazard and reference pools on every row, and/or (b) for ledges, define a hazard state as a scan sample on a cell with a level step >= 0.05 m (riser mask), not as a pad cell. (c) Use one reference rule for both teachers: always pool the row's own no-hazard states with that teacher's suite bank, or always use the suite bank. Record the change in CHARTER as a pre-registration edit.

## code minor findings

- F4: crash_n = 50 N comes from the floor because p99 is 0; ground-contact exclusion then rests only on the 0.16 m proximity mask -- 99.78 % of the non-foot |F_xy| samples are zero, so p99 = 0 and 'max(50, 3 x p99)' reduces to the 50 N floor. The nonzero p99 is 608 N. Horizontal non-foot contact above 50 N is common on flat ground. It occurs in 100 % of T* field_light episodes and in 11.5 % of completed-episode 1-s windows, almost all on tibias (MR 8030, RR 6993, ML 3047 samples). A 'crash' therefore needs only that contact while a link origin is within 2 px of a blocker cell. Of T*'s crash episodes on the blocker row, 33/84 (es1) and 37/81 (es2) never have the link on a blocker cell, only in the dilated ring. Gate e's absolute line is 0.10 crash episodes. FIX: Keep 50 N (the rule as registered). Before step 9, also pre-register a report-only sensitivity read: crash rate counting only hits whose link xy is on a blocker cell, plus the ring-only share. That way a gate-e FAIL driven by ring-only hits is visible.

- F5: The like-for-like recorder rule is not enforced; the T* flat twins at es1 already ran without --banks -- compare() / build_problems check only code_sha and eval_sha, never tp_row.rec_args or `by`. The CHARTER 2026-10-29 rule says paired rows run with the same launcher and recorder arguments at each env seed. Every T* base site row at es1 has rec_args ['--banks'], while every _flat twin at es1 has []. Completion is unaffected because the rollout is bitwise under --banks. But a T*-vs-new pair with mismatched recorder args (gate e crash at es1, the suite at es1) would also go through without a check, and that is where reported-force ULP shifts can flip a thresholded quantity. FIX: In compare() and gate_e, add a check that the T*-vs-new pairs at each env seed have equal (tp_row.by, rec_args), reporting INVALID otherwise. Record in the CHARTER that within-teacher plain-vs-flat twins are exempt (rollout-bitwise).

- F6: Pairing on env_index never checks that T* (v1) and new-teacher (v2) rows saw the same tiles and spawns -- The site terrain uses the ambient np.random. Pairing on (row, es, env_index) assumes the v2-layout eval builds the same layers and env-to-tile map as T*'s v1 eval. readout never compares layers.npz or spawn poses between paired rows. I verified T* against its _flat twins: identical kind, level, tile_d and origins, spawn difference 0.0. A v1-vs-v2 site eval row has never been produced, so the cross-layout match is untested. FIX: In compare() for site rows, assert equal hashes of layers kind/level/tile_d and equal raw root_pos_w[0] per env_index, reporting INVALID otherwise. Check it once on the first new-teacher row.

- F7: The scan-visible condition is weak (one visible fall is enough) and vacuous for ledges; the outcome still holds under an independent criterion -- stop0_row passes 'scan-visible' when vn > 0 and vv > 0, so a single visible fall suffices. For ledges the hazard pixel kind is the pad itself, so the check is trivially true. Under a stricter criterion (a v1 ray on a cell more than 0.05 m below the root's level, 0.5 s before the first event), I get ledge_down 200/200 and trench 199/199. The current primary rows are therefore genuinely visible. FIX: Record the shares, or tighten to share >= 0.80 with a level-step criterion for ledges. Optional, since the rules are frozen.

- F8: Base windows start at segment_id > 0, which drops the 8-s stand hold as well as the prologue; no verdict changes -- segment_id is -1 for the 1.5-s prologue and 0 for the stand hold, so first_after_prologue (seg > 0) starts base windows at the fwd hold. DESIGN says 'after the prologue'. This is conservative, since stand windows carry no events and would only lower the base. Under either source no qualification changes. FIX: Record in the CHARTER that the base excludes the stand hold. No code change.

- F9: Fact correction: trench falls occur mostly in the fwd hold, not lat_l -- 179 of 200 T* trench falls end in segment 1 (fwd) and 21 in segment 2 (lat_l). All 200 ledge_down falls end in fwd. Any co-gate or narrative reasoning that assumes the trench crossing happens in lat_l should use fwd instead. FIX: Correct the STOP-0 record.

- F10: names.tstar is frozen to SITE6_tstar; any code_sha move before step 9 forces either an ambiguous slot or an edit to the frozen file -- build_problems makes every new-vs-T* pair INVALID unless code_sha and eval_sha are equal. If any product file moves code_sha before step 9, T* must be re-run. Re-running under SITE6_tstar puts two complete stamps in one slot, which row() marks BAD. Re-running under another name requires editing names.tstar after the freeze. Both failures are loud, but the frozen file has no designed path for it. FIX: Pre-register in the thresholds (for example names.tstar_step9) that T* rows for step 9 are re-run under a declared name at the step-9 build, or that code_sha is frozen from STOP 0 to step 9.

## code checked_ok

- T* pooled completion re-derived independently from scenario_metrics (n=200 each): pits 0.005, trench 0.000, ledge_down 0.000, ledge_up 0.49, terraces 0.36, snags 0.42, rubble 0.46, straddle 0.835, blockers 0.775, ramps 0.87, all matching the facts. Termination reasons across all rows are only schedu
- Fall-window hazard rates and bases re-derived with my own raster lookup (numpy re-implementation of world_pixel): trench 199/200 = 0.995, fallback base 28/967 = 0.029; ledge_down 200/200 = 1.000, fallback 34/502 = 0.068; pits 197/199 = 0.990, completed base 57/64 = 0.891 from the single completed ep
- Single base source per row (pooled over seeds) works as intended: pits per-seed sources are [fallback, completed], pooled = completed.
- Traversability with the edited cap reading: fk_reach.json caps are dicts and the cap is read correctly. trench 0.45 (top 0.45000000000000007 within 1e-9) vs cap 0.45 (limit 0.880), ledge_down 0.35 vs 0.35 (limit 0.460), ledge_up/terraces/rubble vs RISE 0.30 (limit 0.822), snags vs STRADDLE 0.70. cap
- T* flat gaps re-derived and paired on (es, env_index) with a bootstrap SE: trench 0.000 - 0.000 (SE 0), ledge_down 0.000 - 0.000 (SE 0), pits 0.005 - 0.000 (SE 0.005), ledge_up es1 0.52 - 0.45 = 0.07 (SE 0.062). T* rows and their _flat twins have identical layers (kind/level/tile_d/origins) and iden
- Every T* row resolves to a single stamp at code_sha f996a87d / eval_sha 7c561db4, clean, no stripped keys. Site rows draw tile d over 0.60-0.995 (about 84 distinct tiles per 100 envs), spawn exactly at the tile centre.
- Track-line inputs re-derived with my own per-episode median over fwd/lat_l/diag/back vx ratio (move_turn excluded, completed episodes): pits 0.613 (n=1), ledge_up 0.337 (98), terraces 0.425 (72), snags 0.586 (84), rubble 0.555 (92); trench and ledge_down have no completed episode. Every line = 0.70 
- Crash quantiles re-derived (field_light es1-2 pooled): n 13,965,000, p99 0, p99.9 92.25, nonzero p50 82.75 / p99 608, giving crash_n = 50 N as in the draft. The crash recorder's step axis aligns with raw npz at lag 0 (body xy equals raw root xy exactly).
- gate_a.suite sourcing matches gate_read.zero_kg_check: trained_translate [fwd, side, back, diag] = F19 p3b trained filtered by GR.TRANSLATE; R/Rg come from thresholds.resolution_R / resolution_R_guard over the same single resolution file (threshold_inputs.yaml and threshold_inputs_v1_2.yaml list the
- freeze() primary selection gives [site_trench__omni, site_ledge_down__omni] from the preview (void: trench 0.000 < pits; step: ledge_down; clutter: none qualifies). history_rule_rows is empty: trench depth 0.45 and ledge 0.35 are above 0.21 m even at d_lo = 0.6 (0.31 / 0.23), so the rule is vacuous 
- gate_d env_seeds edit: gate_d and the STOP-1 saliency both default to thresholds gate_d.env_seeds [1], consistent with banks existing at es1 only.
- Gates b/c/e line logic matches the PLAN table (pooled >= max(0.20, 3 SE), CI lower bound >= 0.10, per row >= 0.10; c per seed >= 0.15 and >= T* gap + 0.20; e crash <= T* + max(0.04, 2 SE) and <= 0.10, falls <= T* + max(0.05, 2 SE)).
- Scripts written for the re-derivation: /tmp/claude-1000/-home-nickmagus-krabby-krabby-research/f57d7025-4aef-4989-b72c-be2878927e96/scratchpad/review_code/rederive.py, crash.py, gate_d_states.py, bg.py, tiles.py; output in out1.json in the same directory.
## validity F1 [blocking] Gate b's co-gate takes a median over completed episodes, so up to half the counted gain can come from refusing to cross

**claim**: track_ratio_median takes each completed episode's median ratio, then the median of those over completed episodes. A refusal completion only drags that statistic down once refusers are the majority of completions. T* completes 0 on both primary rows, so every completed episode of the new teacher is counted as gain in b and also in c, because the flat twin walks in and falls. A teacher that crosses in 15% of episodes, refuses at the edge in 14% and falls in the rest scores completion 0.29. That passes b (pooled >= 0.20, each row >= 0.10), and the co-gate reads a crosser's ratio (about 0.9) and passes. Its real crossing gain is 0.15, below b's own 0.20 line. The PLAN wrote the co-gate so that 'a gain cannot come from refusing to move'.

**failure_scenario**: The site stage is trained with a void penalty and no blocker-style slack on trenches or ledges. It learns to stop at the edge in a minority of hard tiles and walk across in the rest. Gate b, and then gate c, read PASS on a gain that is largely refusal. The teacher is accepted as beating T* on holes and drops. Ledge-down: 0.23-0.35 m on these rows; trench: 0.33-0.45 m wide, 0.31-0.45 m deep.

**evidence**: readout.py:601-617, gate_b at 716-724. Pure refusal fails the co-gate on its own: the best straight-line refusal that never puts a foot over the hazard scores 0.37 on trench (d=1) and 0.39 (d=0.6), and 0.19 on ledge_down (review_validity/straight.py, using T*'s own foot cloud: p99 +x 0.64, -x 0.68, |y| 1.19). The per-episode statistic separates the two populations cleanly. On T*'s rows the share of completed episodes with per-episode median < 0.70 is: field_hard 0.006 (n=174), field_light 0.000, ramps 0.000. On stuck rows it is: ledge_up 1.000 (n=98, p50 0.34), straddle 1.000, terraces 1.000, snags 0.988, rubble 0.870 (perep.py).

**proposed_fix**: Before freezing, define success on primary rows per episode: completed AND per-episode translate ratio >= track_line (0.70). Optionally also require crossed: root max r >= layers tile_cross_r (trench 3.125, ledge_down 3.2; full tracking reaches r 4.66). Use this success indicator in place of plain completion in gate b, in gate c (both arms, new and T*), in the es3-4 confirmation and in replication. Keep the row-level line only as a report. This costs nothing for genuine walkers: 0.6% of field_hard completions fall below 0.70.

**SKEPTIC** refuted=False sev=major

I could not refute the finding. The mechanism is real, but I rate it major rather than blocking.

1. **The arithmetic holds.** `track_ratio_median` (readout.py:601-617) takes each completed episode's median translate ratio, then the median of those across completions. In the 15 % cross / 14 % refuse case, crossers are the majority of completions, so the median is a crosser's ratio of about 0.9. That passes the 0.70 line. The gain conditions read plain completion, so 0.29 vs T*'s 0.00 passes pooled ≥ 0.20, the CI bound and per-row ≥ 0.10.

2. **Refusal completions really happen.** In T*'s own rows a stuck robot finishes the schedule and is scored as a completion:
   - ledge_up: 98 `schedule_complete` vs 102 falls, and the reviewer measured every one of those 98 below 0.70;
   - straddle: 167 vs 33;
   - snags: 84 vs 116.

   No stall or timeout termination stops this. On trench and ledge_down T* has 200/200 falls, so every new-teacher completion counts as gain.

3. **Neither PLAN nor CHARTER covers this case.**
   - "Stopping is acceptable" applies to blockers only (Settled 8, gate e).
   - For voids and steps the PLAN wants crossing: forced-crossing layouts, and promotion needs `ratio > 0.7 ∧ crossed`.
   - The PLAN states the co-gate's intent as "a gain cannot come from refusing to move". The row median only blocks refusal once refusers are the majority of completions.
   - Gate c does not catch it. Refusing needs the scan, so the ablated arm falls and the refusals count as perception dependence.
   - Gate d's saliency contrast cannot tell refusing from crossing either.

4. **Confirmation has no check at all.** `gate_b(confirm=True)` skips the co-gate entirely, so the es3–4 confirmation has no protection against refusal. The PLAN's confirmation row lists none.

5. **Why major, not blocking.** Because the co-gate needs crossers to be at least half of completions, at least about half of any counted gain is real crossing. So a passing teacher has a crossing gain of at least about 0.10, but possibly below b's 0.20 line. That is a real weakening of a pre-registered gate. It must be settled now: STOP 0 is the last point before new-teacher numbers, and the PLAN says "never re-specify after new-teacher numbers". PLAN item 6 already leaves the co-gate's form to STOP 0, so tightening it now is within the plan.

Evidence: - **Code read:**
  - readout.py:601-617, `track_ratio_median`: median of per-episode medians over completed episodes.
  - readout.py, `gate_b`: the gain conditions use `compare()` on plain completion. The co-gate runs only when `confirm` is False, so confirmation has no refusal check.
- **PLAN wording:**
  - PLAN.md:319: "Co-gate, so a gain cannot come from refusing to move".
  - PLAN.md:186: promotion `up = ratio > 0.7 ∧ not failed ∧ crossed`.
  - PLAN.md:101 and Settled 8: "stopping is acceptable" applies to blockers only.
- **Termination counts I computed** from T* `scenario_metrics.json`, es1+es2:
  - trench: fall 200;
  - ledge_up: `schedule_complete` 98, fall 102;
  - straddle: 167 / 33;
  - snags: 84 / 116;
  - blockers: 155 / 45.

  So stuck episodes count as completions. The reviewer's perep.py puts every ledge_up completion below 0.70.
- **Reviewer's straight.py:** I checked the method, an exhaustive grid of straight-line refusers kept inside r_safe. It bounds a pure refuser's per-episode median at about 0.37 (trench) and 0.19 (ledge_down), well below 0.70.

Better fix: A smaller fix than the reviewer's:

- **Gate b only.** For the new arm's gain statistic, define success per episode on primary rows as completed AND per-episode translate-ratio median ≥ track_line (0.70). Use the existing per-episode quantity from `track_ratio_median`. T*'s arm is unchanged, since it completes 0 on both primary rows. Apply the same rule in b's confirmation (es3–4) and in seed-B replication.
- **Skip the "crossed" radius test.** The 0.70 per-episode line already separates the two populations (refuser ceiling 0.37/0.19; field_hard false-reject 0.6 %). The radius test would add layer-reading plumbing and its own failure risk just before the freeze.
- **Keep gate c on plain completion.** Refusing at a trench really does depend on perception, and c is meant to measure perception dependence, not gain. Re-defining c's statistic is not needed to close the hole.
- **Keep the row-level co-gate as a report-only line.**

## validity F2 [major] Gate d's hazard / no-hazard pools differ by network and layout on exactly these two rows

**claim**: probes.hazard_classes calls a state 'hazard' if any point of the network's OWN scan window lies on the row's hazard kind, and 'no-hazard' if every point is ground. Four things follow. (1) The v2 window (x +-1.65, y +-2.25, corner radius 2.79 m) already covers 110 trench points at spawn. Clearing the trench ring (2.175-2.625 m) needs r > 5.4 m, but the schedule only reaches 4.66 m. So 100% of any v2 teacher's trench states, including the 8 s stand, are 'hazard', and its reference pool falls back to the suite bank. (2) T* (v1 window, corner radius 2.08) has 5009 own no-hazard trench states: 800 prologue, 3969 stand, 240 fwd. So 95% of its reference states are standing (speed-0 command). (3) On ledge_down the hazard kind is the pad disc the robot spawns on (KIND_LEDGE). T*'s bank has 0 no-hazard states, and 4800 of its 7284 hazard states (66%) are prologue or stand on a flat pad. (4) The contrast-ratio gate (new >= 2 x T*) therefore divides different numerators by different denominators. The new teacher's numerator is diluted by states that merely see the hazard from far away, because it survives and its window is larger. That biases gate d toward a false FAIL.

**failure_scenario**: Suppose the new teacher's saliency triples within about 0.5 m of the trench edge, roughly 15% of its states. Its pooled contrast is then about 0.85 + 0.15 x 3 = 1.3. T*'s measured contrast is 0.92, so the line is 1.85, and d FAILs. The outcome becomes 'accept without the terrain-responsive label; ask before any student', which blocks P4 on an artefact. The reverse error (a false PASS) is also possible, because pool composition and not responsiveness drives the ratio.

**evidence**: bankcls.py on T*'s es1 banks. Trench: hazard 3502 (fwd 3352, lat_l 119), no-hazard 5009 (prologue 800, stand 3969, fwd 240). Ledge_down: hazard 7284, no-hazard 0. grid.py: v1 x +-1.2, y -1.7..1.6; v2 x +-1.65, y +-2.25; 110 v2 points on the trench at spawn. sal.py (CPU, T* eval forward): trench contrast by the probes.py definition = 0.923; with the hazard pool restricted to moving states and a command-matched suite reference (moving states) = 1.004. So the choice of pool alone moves T*'s contrast by about 9%.

**proposed_fix**: Fix this before freezing; it is part of gate d's frozen rule. (a) Make the state classes layout-independent: hazard = a hazard cell within 0.5 m of a foot, or in the command direction ahead of the leading feet; for ledge_down use the drop cells (level < level_root - 0.05), not the pad pixels. Apply the same rule to both networks. (b) Restrict both pools to translate-hold states (segment_id 1-4). (c) Use one common reference pool for both networks: the suite@1 translate-hold bank, which both teachers record with --banks. Record the change in CHARTER before any new-teacher number exists.

**SKEPTIC** refuted=False sev=major

I could not refute this finding. Its factual claims hold up, and neither the PLAN nor the CHARTER deals with the cross-layout asymmetry.

1. **Gate d is still open to change.** PLAN's Gates heading says the gates are "frozen at STOP 0, before any new-teacher number". The finding's timing is therefore right: this is the last point where gate d's state classes can change cleanly.

2. **The code implements the PLAN wording literally, per network.** PLAN's gate d row says "phase-matched states with no hazard in the scan window", and DESIGN 8.3 says the same. In probes.py, hazard_classes builds each network's own sample points (the v1 grid, or the v2 grid plus foot patches) from its own layout name. Nothing in DESIGN 11.3, the PLAN's "Left for implementation" items or the CHARTER addresses the two layouts seeing different amounts of the site. The CHARTER entry of 2026-10-29 only notes that gate d is a within-network contrast with es1 banks.

3. **The geometry claim checks out.**
   - scan_grid_points gives v1 x ±1.2, y −1.7..1.6 (corner radius 2.08) and v2 x ±1.65, y ±2.25 (corner radius 2.79).
   - site_terrains puts the trench annulus at radius 2.4 with width 0.15 + 0.30·d. With d ~ U(0.6, 1) the inner edge is at 2.175–2.235 m, inside v2's corner radius. So at spawn the v2 window crosses the trench at any yaw.
   - Clearing the outer edge (2.625 m) needs the root more than about 4.3–5.4 m from the centre. The schedule's largest offset is about 4.66 m (after the diag hold), and at that point the window's reach back toward the centre is about 2.76 m, so the trench is still in view.
   - So a v2 teacher has essentially no no-hazard trench states. probes.py then falls back to pooling the suite bank, because its own pool is under the 2000-state minimum.

4. **I re-ran bankcls.py on T*'s es1 banks and reproduced the counts exactly.**
   - Trench: hazard 3502 (fwd 3352, lat_l 119, stand 31). No-hazard 5009 (prologue 800, stand 3969, fwd 240).
   - Ledge_down: hazard 7284, no-hazard 0. Of the hazard states, 4800 (prologue + stand) are on the pad.
   - T* has more than 2000 own no-hazard trench states, so its trench reference is its own standing states (about 95%). The v2 teacher's reference would be the suite bank. On trench, the two networks' contrasts would rest on different reference pools.
   - The phase bins do not separate standing from moving states. Most of T*'s no-hazard stand states fall in the tripod_a / tripod_b bins, not all_six. So the "phase-matched" step does not control the command mix.
   - The reviewer's sal.py shows that the pool choice alone moves T*'s contrast from 0.923 to 1.004.

5. **The bias is real, but its size is not measured.** Gate d's pass line is 2 × T*'s contrast, which compares contrasts measured with different windows and different reference pools. A larger window classes states as "hazard" from farther away, which dilutes the new teacher's hazard mean. The finding's failure scenario is hypothetical, and how big the bias is depends on the new network. The finding itself admits the error could run either way. Still, the confound is structural, verified, and sits in a gate that can no longer be changed after STOP 0. A false FAIL only leads to "accept without label; ask before any student", which is a user decision and can be undone. That is why I rate this major, not blocking.

Evidence: - Re-run of review_validity/bankcls.py (CPU, T*'s es1 banks):
  - trench: n 8511, hazard 3502, no_hazard 5009. By hold: prologue nohaz 800, stand haz 31 / nohaz 3969, fwd haz 3352 / nohaz 240, lat_l haz 119. By bin, the no-hazard states are mostly tripod_a 2077 and tripod_b 1676, with all_six only 62.
  - ledge_down: n 7284, hazard 7284, no_hazard 0. By hold: prologue 800, stand 4000, fwd 2484.
- obs_layout.SCAN: v1 res 0.3, size (2.4, 3.4); v2 res 0.15, size (3.3, 4.5).
- site_terrains: TRENCH_R_M = 2.4, trench width_m (0.15, 0.45); ledge_down is "the pad disc RAISED by h", and HAZARD_PIXEL_KINDS maps ledge_down to KIND_LEDGE.
- probes.py hazard_classes uses each network's own layout window. REF_MIN_STATES = 2000 triggers the suite-bank fallback. contrast() weights the reference pool by the hazard states' bin shares only.
- PLAN gate d row: "no hazard in the scan window"; Gates are "frozen at STOP 0, before any new-teacher number".
- DESIGN 11.3 and the CHARTER entries of 10-28 and 10-29 have nothing on window or pool asymmetry.
- The reviewer's sal.py result (T* trench contrast 0.923 by the probes.py definition, 1.004 with moving hazard states against the suite's moving states) is consistent with this; I did not re-run it.

Better fix: The fix can be smaller than all of (a)–(c) and still keep the PLAN's scan-window wording. Use one common window and one common reference for both networks.

1. **Hazard states.** Class a state as hazard when a point of the v1 scan grid lies on the hazard kind, and do this for both networks. The v1 window lies inside the v2 window, so both networks see every point of it. This needs no new foot-proximity rule.
2. **Translate holds only.** Restrict both the hazard pool and the reference pool to translate-hold states (fwd, lat_l, diag, back). The hold can be derived from the bank's t field, as bankcls.py does; the bank has no segment_id column.
3. **One reference pool.** Use the suite es1 bank's translate-hold states as the reference for both networks, and always use it, not only when a row has fewer than 2000 no-hazard states. Both teachers record suite es1 with --banks, so this pool exists for both.

Ledge_down's pad pixels can stay as they are: once the pools are limited to translate holds and the common v1 window is used, the stand states on the pad drop out. Record the change in the CHARTER and re-read T*'s contrast on trench and ledge_down, both on CPU, before anything is frozen. The foot-proximity hazard rule from (a) is optional; it adds a new definition that would need its own validation.

## validity F3 [major] No step-up or clutter row is certified, and nothing guards the four failed candidates

**claim**: The primary rows are trench and ledge_down: both missing-support hazards, both met walking forward. The literature review names step-ups above blind swing height and foot-scale clutter as separate perception-forcing classes. ledge_up, terraces, snags and rubble failed the hazard-caused rule. For ledge_up this is partly an artefact of the rule: its event (a foot or leg > 50 N within 0.15 m of a riser, or pitch near a riser) fires in T*'s stuck completed episodes, which push against the riser all episode, so the base rate is 0.67. Gate a covers only field and suite rows. So no gate, b-d or a, reads the new teacher on step-up or clutter rows. A teacher that is worse than T* on ledge_up (T* 0.49), terraces (0.36), snags (0.42) or rubble (0.46) would still be accepted as 'clearly beats T* on construction hazards' (PLAN goal 1).

**failure_scenario**: The new teacher learns hole and drop handling from the void penalty but regresses on step-ups and rails. Gates a-e pass, seed A is accepted as head, and the camera student (P4) is built on a teacher whose step-up and clutter behaviour was never read.

**evidence**: stop0_preview: ledge_up base 0.67, terraces 0.77, snags 0.39, rubble 0.53 (all FAIL base <= 0.10). attribution.py _ledge_up at 351-357 and its docstring. The co-gate statistic on T*'s completed episodes is 0.34 / 0.43 / 0.59 / 0.56; per-episode share < 0.70 is 1.00 / 1.00 / 0.99 / 0.87, so most of T*'s completion on these rows is stuck completion. readout.gate_a field_rows hold no site row.

**proposed_fix**: Freeze the four non-primary candidates as pre-registered secondary rows, es1-2; the rows already exist for T*. Add a guard line on the F1 per-episode success measure: new >= T* - max(0.05, 2 SE). Report raw completion beside it. The verdict text should say goal 1 is certified on void and drop only. Record the ledge_up attribution artefact in CHARTER; the rule cannot change post hoc.

## validity minor findings

- F4: Gate c's 'gap >= T* gap + 0.20' is vacuous on both primary rows -- T* and T*-flat complete 0/200 on both trench and ledge_down. T*'s gap is exactly 0.000 with SE 0, so the over_tstar condition is the same as pooled_min (0.20) and no longer tests 'more perception-dependent than T*'. Because new-flat almost certainly falls like T*, gate c reduces to about new completion >= 0.20, close to gate b. The only thing c then tests is whether the flat-ablated new teacher also completes. That correctly flags a fully blind prober. It cannot flag scan-triggered caution with blind foot placement. FIX: Record that the condition is a floor case on these rows. Optionally add a report-only flat-counterfactual action change at hazard states to separate caution switching from foot-placement use. No change to the line is needed.

- F5: The like-for-like recorder rule is not met on T*'s es1 ablation pairs -- The CHARTER (2026-10-29) requires the same launcher and recorder arguments for paired rows at each env seed. T*'s es1 site rows ran with --banks; their _flat twins ran with no recorder arguments. Gate c and STOP 0's T* gap compare these. The rollout tier was shown bitwise under the recorder on field_hard, the terrain and spawns are identical, and both arms complete 0. So the numbers are unaffected here. FIX: State in CHARTER that within-teacher ablation pairs are exempt, or run the new teacher's es1 flat twins exactly as T*'s were run (no banks), so both gaps share one asymmetry. Also have the readout assert identical layers (tile_d, kind) on every paired site row, which build_problems does not check today.

- F6: The established fact 'T* falls on trench in lat_l' is wrong; both rows test a forward approach -- On trench, T* falls in the fwd hold in 179/200 episodes and in lat_l in 21. The first foot-over-void event is in fwd in 200/200, at root r 1.41-1.45 m: the front toes at the inner edge. Falls come about 7.0 s into fwd at root r about 2.03, with the middle feet at the ring. On ledge_down the first event is about 3.2 s into fwd (root r 0.78-0.82) and all 200 falls are 4.7-5.1 s into fwd (root r 1.42-1.53). Full tracking puts the body at r 2.0 at the end of fwd, so front and middle feet must cross during fwd. The trench body crossing then happens in lat_l at a grazing angle of about 23 degrees. The rear legs step off the pad in lat_l. FIX: Correct the fact list in CHARTER. Optionally add a report-only trench row with a back- or lat-first schedule. No line change is needed.

- F7: The co-gate ignores cross-track motion -- The per-hold ratio counts only displacement along the command. An LP over T*'s footprint finds a trench path that never puts a foot over the trench and still scores a co-gate median of 0.75 (d=1) to 0.80 (d=0.6). It does this by drifting about 1 m sideways during the fwd hold (fwd ratio -0.02, lat 0.75, diag 0.75, back 1.0). Ledge_down cannot be gamed this way (max 0.39, or 0.53 with stand-hold repositioning). FIX: Covered by F1 if the success indicator also requires root max r >= tile_cross_r.

## validity checked_ok

- Both hazards span every direction and cannot be walked around. The spawn offset from the tile centre is 0.000 on all 400 T* episodes, the trench is a continuous annulus and the ledge is the full pad disc. T*'s first hazard event is in the fwd hold on 200/200 episodes for both rows.
- A pure refusal is not a cheap completion path under the 0.70 co-gate. The best straight-line no-contact refusal scores 0.37-0.39 on trench and 0.19 on ledge_down; even with stand-hold repositioning and drift, ledge_down tops out at 0.53. The leak is mixed populations (F1), not pure refusal.
- Traversability of the d 0.6-1 bands: trench width 0.33-0.45 m against gap_fore_aft 0.88 and gap_lateral 1.05 m; ledge_down drop 0.23-0.35 m against FK drop_max 0.46 m (fk_reach.json).
- T* and T*-flat pairs are like-for-like on terrain: layers.npz height_field, kind, tile_d and terrain_origins are identical, and per-env spawns are identical, on es1 and es2 for trench, ledge_down, pits and ledge_up.
- A fully blind cautious prober (one that ignores the scan) would fail gate c, since new-flat would complete as often as new. Gate c guards the PLAN's 'blind probing' risk as intended, except for the scan-triggered caution case noted in F4.
- Each 4-hold per-episode median admits one fully refused hold, but on these rows a straight path cannot zero just the crossing hold; the hazard constrains fwd, lat_l and diag together.
- The 0.70 track_line anchor is fair to genuine crossers: only 0.6% of T*'s field_hard completions fall below 0.70 per episode (p10 0.87).
- T*'s es1 banks exist for the site rows and suite@1, so a common suite translate-hold reference pool (F2 fix) is available for both teachers without new GPU rows.