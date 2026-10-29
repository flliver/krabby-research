# PROBE F: force-proportional blocker contact and approach / TTC terms (lit review OA rec 2 + rec 3)

CPU only, 2026-10-29. Nothing ran on the GPU or in Kit. No product code, campaign script, threshold, manifest, PLAN,
CHARTER or PLAN_rev1 was edited. Written under `results/replan/` only:

- `scripts/probe_force.py` → `probe_force.json`, `probe_force.log` (≈ 110 s).
- `scripts/probe_force_gate.py` → adds `replay_gate_3x_with_reset_deaths` to `probe_force.json`.
- `scripts/table_force.py` prints every table below from the JSON.

Run: `CUDA_VISIBLE_DEVICES= PYTHONPATH=<wt>/parkour/parkour_tasks:<wt>/parkour isaac_venv/bin/python <script>`.

Rows: the probe S blocker rows (pilot es1 `SITE7_pilot/.../seed001/2026-10-29_08-46-29`, T\* es1 `05-14-56`, T\* es2
`05-20-42`; live episodes 95 / 95 / 91). Every triple below is pilot es1 / T\* es1 / T\* es2. Crash body-steps follow
probe S (`probe_slack.crash_bodysteps`: |F_xy| > 50 N on a link whose origin, or a chassis footprint point, is on the
blocker raster dilated 2 px; fall window dropped). The force is the recorder's float16 horizontal norm of each link's
total net contact force (`site_rec.py:180-187`; `blockers.md` §1). GB = probe S's recommended predicate.

## Bottom line

- **(B) force-proportional: reject as a replacement for (A).** At the dose that matches (A)'s 0.5 per crash
  body-step (w = 0.40 per 500 N of excess over 50 N, i.e. 0.080 per 100 N), (B) is the same as (A) where GB
  already acts: stop − push is +1.22 / +1.22 / +1.25 per s against (A)'s +1.21 / +1.14 / +1.13. It is **worse**
  than (A) in three places:
  - on the GB-missed crash steps (−0.16 / −0.41 / −0.14 vs +0.03 / −0.20 / +0.01);
  - in turn holds (+0.44-0.49 vs +0.67-0.69);
  - on 50-150 N contacts (−0.47 to −0.51 vs −0.03 to 0.00, no slack). Gate e still counts these as crashes.

  It is better only on pushes above 500 N, where GB at −0.5 already wins 0.99 of steps. Doubling (A) to −1.0 buys
  everything that (B) at 2× buys, and more on the missed steps.
- **(C) approach velocity / TTC: defer (do not adopt with GB).**
  - At contact the root is stalled: approach speed p50 0, mean 0.024-0.026 m/s. So C_root adds ≤ 0.23 per s even
    at k = 8.
  - Before contact it adds +0.12 to +0.30 per s (k 1-2) on top of GB's +1.33-1.35 per s, which is not material.
  - Without the slack it needs k ≈ 8 to break even before contact (−0.16 / 0.00 / +0.07 per s). At that weight it
    fires on 39-41 % of moving steps.
  - TTC (REASAN form) saturates to 1 at contact (TTC p50 0 at crash steps), so it acts as a near-contact indicator.
- **The ~4 % of crash body-steps GB misses** (1297-1435 moving crash steps per row). None of (B) or (C) at the
  tested doses makes stopping pay there on average. Only (A) at −1.0 (+0.54 / +0.30 / +0.52 per s; stop wins 0.59-0.73
  of steps), (A) at −2.0, (B) at 4× or Bcap at 2-4× do. This is PLAN_rev1's existing "−1.0 adds margin on the ≈ 4 %"
  option. If more margin is wanted, raise the (A) weight; do not swap the term.
- **False positives.** All the replayed terms are 0 on every non-blocker row, by construction: 0 blocker cells and
  0 dilated "near" cells on straddle, ledge_up, terraces, snags es1/es2 and field_hard. An UNGATED
  `contact_forces`-style version would fire, because horizontal tibia force > 50 N occurs in normal walking there:
  27-39 % of steps on straddle, ledge_up and snags, 20-22 % on terraces and 3.7 % on field_hard.
- **The STOP-0 "0.70×" gate is reproduced and explained.**
  - (A) on T\* es1 gives healthy 0.175 bodies per step (the CHARTER's "0.17") and degenerate 0.123, ratio 0.707.
    The degenerate set there includes the 5 reset-frame deaths (n_steps 1, value 0).
  - On live episodes the ratio is 0.94.
  - Every term, (B) and (C) included, fails the 3× line on every row (live ratios 0.90-1.75).
  - This is structural: 90 % of the "healthy" completed episodes crash. The completed / fallen split does not
    separate blocker behaviour, so the gate cannot rank these terms.

## 1. Terms and doses

| term | per-step value (cost per s, before env dt) | dose |
|---|---|---|
| A (today) | W · #links with \|F_xy\| > 50 N and near (tibia included; `site_rewards.py:207-238`) | W 0.5 (and 1.0, 2.0 for reference) |
| B | w · Σ_links near · max(0, \|F_xy\| − 50) / 500 N | w_eq = 0.400 so that mean per crash body-step = 0.5 (pooled, 160 411 body-steps); 2× = 0.80, 4× = 1.60. Equivalent: 0.080 / 0.160 / 0.320 per 100 N |
| Bcap | B with the per-link excess clipped at 1000 N | w_eq = 0.471; 2×, 4× |
| C_root | k · max(0, v_root · n̂) while a blocker cell lies within 1.96 m of the root (GB's latch radius). n̂ = root pixel → nearest blocker pixel (distance transform); v from `root_lin_vel_b` rotated by the recorded heading | k 1, 2, 4, 8 |
| C_rootP | the same, gated by GB's P | k 2 |
| C_link | k · Σ_links max(0, v_link · n̂_link) for non-foot links within 0.5 m of a blocker cell; v_link = finite difference of recorder link xy | k 1, 2, 4 |
| C_ttc | q · exp(−2 t_TC) (REASAN, OA §5 [41]). t_TC = distance the knee ellipse dilated to 0.86 × 1.39 m can translate along v_root before a blocker cell enters it, ÷ \|v\|. It is ∞ for \|v\| < 0.02 m/s or receding motion, and 0 when a cell is already inside and the motion is toward it | q 0.5, 1, 2 |

**Force distribution at crash body-steps (pooled).**

- Quantiles: p10 146, p25 290, p50 557, p75 883, p90 1270, p99 7278 N. Per row, p99 is 2440 / 2680 / 2978 N.
  The pooled tail comes from impact spikes.
- 16 % of body-steps have an excess above 1000 N.
- Band shares (pilot / T\* es1 / T\* es2):

| band | share of crash body-steps |
|---|---|
| 50-150 N | 0.11 / 0.10 / 0.10 |
| 500-600 N | 0.09 / 0.09 / 0.08 |
| > 1000 N | 0.15 / 0.19 / 0.21 |

## 2. Where the penalty lands

**Share of the term's crash-step penalty by force band** (A / B / Bcap):

| band | pilot es1 | T\* es1 | T\* es2 |
|---|---|---|---|
| 50-150 N | .109 / .010 / .011 | .102 / .008 / .010 | .101 / .008 / .009 |
| 150-300 N | .169 / .052 / .059 | .151 / .042 / .049 | .147 / .038 / .046 |
| 300-500 N | .211 / .128 / .146 | .183 / .100 / .118 | .178 / .093 / .113 |
| 500-600 N | .089 / .077 / .088 | .087 / .069 / .081 | .083 / .062 / .075 |
| 600-1000 N | .271 / .346 / .395 | .284 / .328 / .386 | .280 / .307 / .373 |
| > 1000 N | .151 / .388 / .300 | .192 / .453 / .356 | .212 / .493 / .383 |

**By body group** (A / B share, median force):

| group | pilot es1 | T\* es1 | T\* es2 |
|---|---|---|---|
| tibia | .855 / .872, 519 N | .836 / .857, 586 N | .822 / .844, 603 N |
| femur | .082 / .075 | .086 / .078 | .106 / .100 |
| chassis | .063 / .052 | .078 / .064 | .072 / .055 |
| hip | 0 | 0 | 0 |

- The site term already charges the tibia: it carries 82-86 % of (A). Rec 2's premise holds only for F19's
  `reward_collision`.
- A lower bound for `reward_collision`'s count at crash steps is 0.19 / 0.20 / 0.22 non-tibia links with |F_xy| >
  0.1 N. The recorder has no vertical force, so this undercounts.
- (B) moves only +1-2 pp of the penalty onto the tibia.

**Brush vs push.** A contact run is a run of crash steps with gaps ≤ 0.1 s merged.

- Brush runs (< 0.5 s) are 6.5-6.8 % of crash time and are not light (peak force p50 572-718 N).
- Push runs (≥ 2 s) are 51-54 % of crash time (peak p50 2.7-2.8 kN, median force p50 562-616 N).

Per-second penalty inside runs, p10 / p50 / p90:

| run class | A 0.5 | B 1× | B 4× | C_root k2 | C_link k1 | C_ttc q1 |
|---|---|---|---|---|---|---|
| brush < 0.5 s (T\* es1) | .37 / .50 / .50 | .04 / .26 / .94 | .15 / 1.02 / 3.78 | 0 / .01 / .21 | .01 / .16 / .65 | 0 / .21 / 1.00 |
| push ≥ 2 s (T\* es1) | .45 / .49 / .72 | .30 / .57 / .77 | 1.20 / 2.28 / 3.08 | .01 / .05 / .10 | .14 / .28 / .46 | .12 / .51 / .78 |

- The pilot and es2 rows read the same to ±0.05 (`probe_force.json` `runs`).
- Share of the term's in-run penalty mass on push runs: A 0.55 / 0.56 / 0.56; B 0.59 / 0.60 / 0.60; C_ttc
  0.58-0.59.
- So (B) shifts about 4 pp of the mass from brushes to pushes. The brush-vs-push separation it buys is small,
  because brushes are already hard contacts.

## 3. Static payoff, stop − push per s at crash steps (probe S method)

**Method.**

- Moving-hold crash steps (turn holds excluded). Push = planar tracking as done + term. Stop = planar tracking at
  v = 0, with term 0.
- Static assumption: stopping removes the contact and the approach.
- "GB on": the planar target is zeroed where GB's latched planar flag is TRUE. "Off": no slack at all.
- Win = the share of steps where stop > push.
- Gait, energy and `reward_collision` are not modelled.

| subset (n per row) | no term | A 0.5 | A 1.0 | B 1× | B 2× | B 4× | Bcap 2× | C_root k2 / k8 | C_link k2 | C_ttc q1 / q2 |
|---|---|---|---|---|---|---|---|---|---|---|
| GB on, all (35 149 / 37 774 / 33 150) | +.62/+.57/+.57 | +1.21/+1.14/+1.13 (win .96-.97) | +1.81/+1.71/+1.70 | +1.22/+1.22/+1.25 | +1.82/+1.86/+1.93 | +3.03/+3.16/+3.30 | +1.84/+1.83/+1.86 | +.67/+.63/+.63 ; +.84/+.80/+.80 | +1.18/+1.10/+1.06 | +1.14/+1.08/+1.06 ; +1.66/+1.59/+1.56 |
| off, all | −.23/−.24/−.22 | +.37/+.33/+.35 (win .73-.75) | +.97/+.90/+.91 | +.38/+.40/+.47 (win .68-.71) | +.98/+1.05/+1.15 | +2.19/+2.34/+2.51 | +1.00/+1.02/+1.07 | −.17/−.18/−.16 ; .00/−.01/+.02 | +.34/+.29/+.28 | +.29/+.27/+.28 ; +.82/+.78/+.77 |
| GB-missed (1435 / 1353 / 1297; slack is off there) | −.48/−.71/−.49 | +.03/−.20/+.01 (win .29-.49) | +.54/+.30/+.52 (win .59-.73) | −.16/−.41/−.14 | +.17/−.12/+.21 | +.82/+.47/+.91 | +.23/−.03/+.18 | −.46/−.70/−.46 ; −.40/−.66/−.37 | −.20/−.50/−.23 | −.25/−.59/−.27 ; −.03/−.47/−.06 |
| off, ≥ 500 N | −.11/−.14/−.12 | +.51/+.45/+.46 | +1.13/+1.03/+1.04 | +.75/+.74/+.80 | +1.61/+1.61/+1.72 | +3.33/+3.36/+3.57 | +1.60/+1.53/+1.58 | −.06/−.09/−.07 ; +.06/+.06/+.08 | +.41/+.37/+.33 | +.39/+.36/+.35 ; +.88/+.86/+.82 |
| off, 500-600 N | −.21/−.26/−.23 | +.39/+.33/+.34 | +.98/+.91/+.90 | +.23/+.18/+.20 | +.67/+.61/+.63 | +1.56/+1.48/+1.48 | +.83/+.77/+.78 | −.16/−.20/−.18 ; −.02/−.05/−.02 | +.37/+.33/+.25 | +.31/+.29/+.27 ; +.82/+.84/+.77 |
| off, < 150 N | −.53/−.55/−.52 | .00/−.03/.00 | +.53/+.48/+.51 | −.49/−.51/−.47 | −.45/−.47/−.43 | −.36/−.38/−.35 | −.43/−.45/−.41 | −.43/−.46/−.42 ; −.13/−.18/−.14 | +.12/+.08/+.07 | +.05/+.01/−.01 ; +.63/+.57/+.50 |
| GB on, ≥ 500 N | +.57/+.53/+.54 | +1.19/+1.11/+1.11 (win .99) | +1.81/+1.69/+1.69 | +1.43/+1.40/+1.46 | +2.29/+2.27/+2.38 | +4.01/+4.02/+4.22 | +2.27/+2.19/+2.23 | +.61/+.58/+.58 ; +.74/+.72/+.73 | +1.09/+1.03/+.99 | +1.07/+1.03/+1.01 ; +1.56/+1.52/+1.48 |

**Turn holds** (yaw terms; "GB on" = yaw twin):

| | no term | A 0.5 | B 1× | B 2× | C_root k2 | C_ttc q1 |
|---|---|---|---|---|---|---|
| GB on | +.12/+.12/+.13 | +.67/+.68/+.69 | +.44/+.49/+.49 | +.76/+.85/+.85 | +.15/+.16/+.16 | +.42/+.46/+.45 |
| off | −.06/−.07/−.07 | +.48/+.49/+.49 | +.26/+.29/+.29 | +.58/+.66/+.65 | −.04/−.04/−.04 | +.23/+.27/+.26 |

Turn-hold contacts are lower-force: (B) charges 0.32-0.36 per s there against (A)'s 0.54-0.56.

**Pre-contact.** Steps with P TRUE, a moving command, before the first crash (n 30 108 / 24 534 / 22 358). The
column is stop − continue as done, per s:

| | no term | C_root k1 | C_root k2 | C_root k8 | C_link k2 | C_ttc q1 | C_ttc q2 |
|---|---|---|---|---|---|---|---|
| GB on | +1.33/+1.35/+1.33 | +1.45/+1.49/+1.48 | +1.57/+1.63/+1.63 | +2.29/+2.46/+2.52 | +1.62/+1.65/+1.66 | +1.56/+1.56/+1.52 | +1.78/+1.78/+1.70 |
| off | −1.12 (all rows) | −1.00/−.98/−.97 | −.88/−.84/−.82 | −.16/.00/+.07 (win .46-.62) | −.82/−.81/−.79 | −.89/−.90/−.93 | −.66/−.69/−.74 |

(A) and (B) are 0 before contact by definition.

**Approach speeds.**

| | p10 | p50 | p90 | mean |
|---|---|---|---|---|
| v_root · n̂ at crash steps | 0 | 0 | 0.08 m/s | 0.024-0.026 m/s |
| v_root · n̂ in the 2 s before the first crash | 0 | 0.14-0.17 m/s | 0.25 m/s | – |

t_TC at crash steps: p50 0, p90 2.5-4.6 s.

**Exposure (C terms).** Shares of moving steps on the blocker rows with a nonzero value:

- C_root: 0.39-0.41
- C_rootP: 0.34-0.36
- C_link: 0.34-0.37
- C_ttc > 0.01: 0.27-0.29

Means in never-crash episodes are 0.002-0.013 per unit weight.

C_link is dominated by swing-leg motion toward the wall: it charges 0.26-0.28 per unit k at crash steps and only
0.15 before contact. So it behaves like a contact term, not an approach term.

## 4. False positives (non-blocker rows, T\* es1/es2; field_hard = the SITE6_nrec replica)

| row | blocker / near cells | A, B, C (kind-gated) nonzero body-steps | ungated: steps with any link \|F_xy\| > 50 N (tibia) | ungated B 1× mean per s |
|---|---|---|---|---|
| straddle es1 / es2 | 0 / 0 | 0 / 0 | 0.296 / 0.297 (tibia the same) | 0.150 / 0.152 |
| ledge_up es1 / es2 | 0 / 0 | 0 / 0 | 0.387 / 0.388 | 0.221 / 0.214 |
| terraces es1 / es2 | 0 / 0 | 0 / 0 | 0.198 / 0.218 | 0.081 / 0.087 |
| snags es1 / es2 | 0 / 0 | 0 / 0 | 0.270 / 0.267 | 0.125 / 0.126 |
| field_hard es1 | 0 / 0 | 0 | 0.037 | 0.010 |

Notes:

- Step 0 is dropped (reset transient).
- C_root, C_rootP, C_link and C_ttc read the kind raster's blocker cells, so they are 0 wherever there are none:
  the distance transform returns ∞.
- The ungated column is why any force term must stay kind-gated. Horizontal tibia force above 50 N is routine on
  hazard terrain: up to 39 % of steps on ledge_up.

## 5. The STOP-0 "0.70×" blocker replay gate

**Definition** (DESIGN §7.6, `replay_site_rewards.py` docstring; CHARTER STOP-0 entry). The degenerate set is the
fallen episodes; the healthy set is the completed ones. The gate passes when the degenerate episode-mean is at least
3× the healthy episode-mean. The CHARTER replay was on T\*'s es1 site rows.

**Reproduction.** On T\* es1, (A) per step:

- healthy: 0.175 (n 80; the CHARTER's "0.17 bodies per step");
- degenerate: 0.123 over 20 fallen episodes, which include the 5 reset-frame deaths {13, 22, 27, 28, 78}, each
  valued 0;
- ratio **0.707**.

Over the 15 live falls the ratio is 0.94. So the published 0.70× is partly a denominator artefact; on either count
the term fails the line.

Ratios, live falls only / with the reset deaths (`replay_gate_3x_with_reset_deaths`):

| term | pilot es1 | T\* es1 | T\* es2 |
|---|---|---|---|
| A | 1.38 / 1.02 | 0.94 / 0.71 | 1.09 / 0.70 |
| B | 1.31 / 0.96 | 0.92 / 0.69 | 0.93 / 0.60 |
| Bcap | 1.33 / 0.98 | 0.95 / 0.72 | 0.97 / 0.62 |
| C_root | 1.66 / 1.22 | 1.61 / 1.20 | 1.74 / 1.11 |
| C_rootP | 1.68 / 1.24 | 1.69 / 1.27 | 1.55 / 0.99 |
| C_link | 1.27 / 0.94 | 1.11 / 0.83 | 1.32 / 0.85 |
| C_ttc | 1.59 / 1.18 | 1.63 / 1.22 | 1.39 / 0.89 |

- **Verdict: FAIL for every term on every row, under either definition.**
- **Why the gate cannot work here.** 0.89-0.90 of completed episodes contain a crash (`completed_with_crash`), so
  "completed" is not healthy. The degenerate share of each term only reflects how long the falls lasted.
- **What a usable line needs.** The over-refusal review (OA §8, rec 4) points to a pre-registered healthy set
  defined by behaviour: crash-free approaches, or FS / FU of the predicate. Pre-registering it is a plan decision; it
  was not done here.
- The approach terms read 1.4-1.7× (live). That is the only direction in which any term separates falls at all,
  and it is still far from 3×.

## 6. Recommendation

| term | verdict | numbers |
|---|---|---|
| (A) at −0.5 (keep), with −1.0 as the margin option | **keep** | With GB: +1.13-1.21 per s, win 0.96-0.97. On the GB-missed 4 %: −0.5 gives +0.03 / −0.20 / +0.01 (win 0.29-0.49), −1.0 gives +0.54 / +0.30 / +0.52 (win 0.59-0.73). In turn holds with the twin: +0.67-0.69 at −0.5. |
| (B) force-proportional, w 0.40 per 500 N (1×) | **reject** as a replacement; no add-on value | Equal to (A) on the GB-covered mass (+1.22-1.25). Worse on GB-missed steps (−0.14 to −0.41), on turn holds (+0.44-0.49) and on 50-150 N contacts (−0.47 to −0.51, which gate e still counts). Better only on > 500 N straight pushes, which GB already wins at 0.99. Its brush-vs-push redistribution is +4 pp of mass. |
| (B) 2× / 4× | **reject** | They match (A) at −1.0 / −2.0 on the covered mass. On missed steps 2× gives +0.17 / −0.12 / +0.21, below (A) −1.0. 4× (+0.47 to +0.91) costs 2.4-2.7 per s on every push. |
| C_root / C_rootP, k 1-8 | **defer** | ≤ 0.23 per s at contact (the root is stalled). +0.12-0.30 per s before contact at k 1-2 on top of GB's +1.33. Without the slack it needs k ≈ 8 (exposure 39-41 % of moving steps). Revisit only if a two-field B1 (rec 1) leaves the outer field unpaid. Its replay is in this script. |
| C_link | **reject** | Swing-leg dominated: it is a noisy contact term, not an approach term. |
| C_ttc (REASAN), q 0.5-2 | **defer** | At contact it is ≈ 1 (an indicator). Before contact: +0.19-0.45 per s with GB. Without slack, q 2 still leaves −0.66 to −0.74 before contact. |

**Answer to the question.** Given GB already makes stopping pay +1.13-1.21 per s at −0.5, neither (B) nor (C) adds
anything material:

- On the ~4 % of crash body-steps GB misses, (B) at equal dose is worse than (A), and (C) is ≈ 0 there (stalled
  root).
- On the 500-600 N pushes, (B) 1× charges less than (A): 0.43-0.44 vs 0.57-0.60 per s, because 500-600 N is below
  (B)'s 676 N mean.
- On brush-vs-push, brushes are 7 % of crash time and are already hard contacts.

The one lever that moves the missed steps is the (A) weight: −1.0 lifts the stop margin there from ≈ 0 to +0.30 to
+0.54 per s at a known cost (1.13-1.20 per s per push step).

## 7. Caveats and not checked

- **Static payoff.** It assumes that stopping removes both contact and approach. It ignores gait, energy,
  smoothness and `reward_collision`; the latter adds ≥ 2.0 × 0.19-0.22 per s to push at crash steps (lower bound,
  horizontal force only).
- **Obedient policies.** The replays are on policies that never stop. A learning policy's states differ.
- **Force data.** f_xy is float16 and the link's TOTAL contact force, with ground and self contact included. Near
  a blocker, the near gate attributes it to the blocker.
- **Gating and direction.** n̂ uses pixel-centre directions (≤ 0.04 m per axis). C_link uses finite differences at
  the policy step. The TTC ellipse is the p99 knee ellipse + 0.16 m: a static footprint, not a swept leg model.
- **Not checked:**
  - training-time command schedules;
  - dose effects on learning dynamics (credit assignment of graded vs indicator terms);
  - the per-direction yaw swept-footprint test (rec 9);
  - REASAN's ray-based TTC in its exact form: its rays come from the policy's sensor, while here TTC is
    footprint-based on the kind raster.
- **Single replay definition.** The pre-registered 3× gate definition is applied as written. No alternative healthy
  set was pre-registered or read.
