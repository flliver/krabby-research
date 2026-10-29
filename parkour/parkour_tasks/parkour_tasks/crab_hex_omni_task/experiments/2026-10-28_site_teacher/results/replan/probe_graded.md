# PROBE G: the review's two-field blocker incentive against GB (OA rec 1, rec 9, rec 4)

CPU only, 2026-10-29. Nothing ran on the GPU or in Kit. No product code, campaign script, threshold, manifest, PLAN,
CHARTER or existing replan script was edited. Everything written is under `results/replan/`:

- `scripts/probe_graded.py` (new; imports `probe_slack.py` unchanged) → `probe_graded.json`, `probe_graded.log`
  (830 s).
- `scripts/probe_graded_stop.py` → `probe_graded_stop.json` (T\*'s stopping distance; supersedes the `stopping` block
  of `probe_graded.json`, whose max-displacement metric is inflated by drift).
- `scripts/probe_graded_merge.py` folds both into `probe_graded.json` (`stopping_v2`, `C3_line_check`).
- `scripts/table_graded.py` prints every table below from the JSON.

Run: `CUDA_VISIBLE_DEVICES= PYTHONPATH=<wt>/parkour/parkour_tasks:<wt>/parkour isaac_venv/bin/python <script>`.

Cells are pilot es1 / T\* es1 / T\* es2 unless stated.

## Bottom line

- **Recommendation: keep GB.** None of the four two-field variants meets PLAN_rev1's C3 lines. Every variant fails
  crash body-steps ≥ 0.95 (0.82–0.88), v2 rectangle ≥ 0.98 (0.90–0.97) and stop − push ≥ +1.0 per s (+0.47 to +0.52)
  on all three rows, and first crash ≥ 0.93 on at least two rows (0.79–0.93).
- **What the two-field design buys:**
  - It removes less of the target. On moving steps the mean fraction of the planar target removed falls from
    0.49–0.54 (GB) to 0.28–0.31.
  - Turn-step exposure halves: 0.40–0.43 → 0.21–0.26.
  - False-unsafe onsets fall. Onsets with no crash within the hold drop from 0.65–0.71 to 0.37–0.56.
- **What it does not buy, and what it costs:**
  - The share of moving steps with any reduction barely moves: 0.53–0.59 (GB) vs 0.45–0.50, and 0.54–0.59 for the
    1.96 m outer field.
  - False-safe crash events (predicate FALSE for the whole preceding 1 s) rise 4–8× (0.02–0.04 → 0.12–0.20).
  - 13–18 % of crash body-steps lose coverage (see below).
- **The 1.96 m latch is not the main source of GB's exposure.** Latched-only (held) steps are 0.08–0.11 of GB's
  TRUE steps. Most of the exposure is raw corridor hits on the dense eval tiles.
  - What the hold-long latch does buy is coverage of contacts that persist after the blocker has left the forward
    corridor: T\* keeps pushing with a knee against a blocker beside its chassis.
  - A 0.5–1.0 s debounce loses those (≈ 4300–5500 moving crash body-steps per row with no field, vs 1300–1470 for GB).
  - A distance hysteresis recovers them (1305–1479), but its normal then points sideways. The approach component is
    ≈ 0, so the target stays a tangential slide at ~0.15 m/s instead of a stop.
- **Yaw (rec 9).** The per-direction swept knee-ellipse test cuts turn-step exposure to 0.14–0.26 (GB disc 0.40–0.43)
  and raises turn-onset precision to 0.59–0.92 (GB 0.39–0.54). But it covers only 0.54–0.79 of turn-hold crash
  body-steps (GB 0.95–0.96) at every horizon (0.5–1.5 s) and margin (0–0.15 m) tried. Turn holds carry 22–24 % of
  crash body-steps, so a GB planar part with the swept yaw alone would drop (a) to ≈ 0.91, below 0.95.
- **T\*'s stopping distance (rec 1's first input).** Over 1830 back → turn_l90 switches (≈ 0.21 m/s backward → planar
  0), excluding blocker rows:
  - The approach component drops below 0.02 m/s after p50 0.22 s / p90 0.48 s.
  - It travels p50 0.027 m / p90 0.067 m to get there.
  - Mean deceleration over the first 0.3 s is p50 0.64 m/s².
  - So the kinematic stop is ≤ 0.08 m (p90), and any d_stop in {0.15, 0.25, 0.40} m is 2–6× it. Policy reaction lag
    to a perceived blocker is not measured; here the command change is in the observation the same step.

## 1. What was replayed

**Rows.** These are probe S's rows, every step, with the same episode exclusion (n_steps ≤ 1):

- **Blocker rows:** pilot es1, T\* es1, T\* es2. Live episodes: 95 / 95 / 91.
- **False-positive rows, every 2nd step:** straddle, ledge_up, terraces and snags (es1 / es2 each), and the
  field_hard nrec replica.

**What is reused unchanged from probe S** (`probe_slack.py` imported, not modified):

- the crash body-step definition (`crash_bodysteps`);
- the knee ellipse (0.70 × 1.23 m, KR 1.30 m, re-measured identically);
- the scan rectangles and rays;
- the payoff weights (`planar`, `yawval`);
- GB itself (`PS.predicate`).

**Reproduction check (C3's "every GB number within ±0.005").** Recomputed through this script's metric code, GB
matches `probe_slack.json` exactly (difference 0.000) on all 8 checked keys and all 3 rows: (a), first crash,
v1 / v2 rectangle and ray, and moving / turn exposure (`GB_vs_probe_slack`).

**Sampler for the variants.** The variants use a body-frame disc grid (2948 points, 0.08 m pitch, r ≤ 2.45 m)
instead of probe S's (a, b) corridor grid. Its GB-equivalent raw corridor agrees with probe S's on 0.977 / 0.980 /
0.978 of moving steps.

### Variant definitions (`probe_graded.py` docstring)

**Shared by all four variants.**

- **Corridor.** The same as GB's: blocker-kind cells with a = p·ĉ ≥ the chassis edge h(ĉ) and |b| ≤ 1.4 m.
- **Gap.** g = a − r_K(φ) − 0.16 (along the command, beyond the dilated knee ellipse). d = min g over corridor cells.
- **Graded target on the blocker-normal component.**
  - s = clip((d − d_stop) / (D_out − d_stop), 0, 1).
  - n̂ = unit vector from the root to the nearest corridor blocker cell inside the field.
  - target = c − (1 − s)·max(c·n̂, 0)·n̂. Tangential and receding parts are free.
  - This is the review's v_n,target = v_n,cmd·clip((d − d0) / (v_cmd·T), 0, 1) with v_cmd·T = D_out − d_stop. At
    0.22–0.25 m/s, T ≈ 1.0–1.6 s.
- **(a) TRUE** when s ≤ 0.1 (target ≤ 10 % of a positive approach component), or yaw is refused.
- **Yaw.** Refuse the commanded direction σ = sign(wz) if rotating the dilated knee ellipse + m by σθ, θ ∈ (0, |wz|·H],
  drives it deeper into, or onto, a blocker cell (penetration rises above max(pen(0), 0) + 1 mm). Primary setting
  H 1.0 s, m 0.15 m. It is held with the same mechanism as the planar part (hyst variant: 1.0 s debounce).

| variant | d_stop | outer field D_out | hold | why |
|---|---|---|---|---|
| TF_s15_gGB_db0.5 | 0.15 m | 0.5 m (GB's reach) | debounce 0.5 s | smallest stop field (≈ 2× T\*'s p90 kinematic stop), shortest debounce |
| TF_s25_gGB_db1.0 | 0.25 m | 0.5 m | debounce 1.0 s | mid-range stop field, the review's longer debounce |
| TF_s40_g196_db1.0 | 0.40 m | out to a ≤ 1.96 m (0.57 m lateral, 1.10 m forward) | debounce 1.0 s | largest stop field; graded field out to the latch radius |
| TF_s25_gGB_hyst0.15 | 0.25 m | 0.5 m | distance hysteresis: engaged once s ≤ 0.1; held (s 0) while any blocker cell lies within the dilated knee ellipse + 0.40 m in any direction, normal = root → nearest such cell | tests whether a contact-range region latch (instead of time) recovers GB's coverage |

## 2. Results on the blocker rows

### (a) Crash body-step coverage and first crash

| | (a) TRUE | moving-hold body-steps | turn-hold body-steps | first crash TRUE |
|---|---|---|---|---|
| **GB** | **.961 / .963 / .963** | .965 / .968 / .965 | .947 / .949 / .958 | **.954 / .965 / .939** |
| TF_s15_gGB_db0.5 | .828 / .846 / .823 | .874 / .868 / .853 | .667 / .778 / .728 | .793 / .849 / .878 |
| TF_s25_gGB_db1.0 | .849 / .863 / .841 | .896 / .886 / .869 | .685 / .790 / .753 | .793 / .872 / .902 |
| TF_s40_g196_db1.0 | .849 / .864 / .842 | .897 / .888 / .870 | .685 / .790 / .753 | .805 / .872 / .902 |
| TF_s25_gGB_hyst0.15 | .851 / .877 / .868 | .899 / .905 / .906 | .685 / .790 / .753 | .839 / .930 / .902 |

- **Denominators.** Crash body-steps 54 094 / 56 914 / 49 403. Moving holds: 42 039 / 43 021 / 37 388. Turn holds:
  12 055 / 13 893 / 12 015.
- **First crashes in moving holds** (TRUE / n). GB: 78/82, 77/79, 71/76. TF_s15: 64, 67, 66. Hyst: 68, 74, 68.
- **First crashes in turn holds** stay 5/5, 6/7, 6/6 for every variant: the swept test covers them.

**Why the variants miss** (moving-hold crash body-steps not TRUE, by cause; `a_moving_miss_bodysteps_by_cause`):

| | no corridor cell in the hold window | graded only (0.1 < s < 1) | engaged, but the command does not approach the nearest cell |
|---|---|---|---|
| GB | 1470 / 1368 / 1303 | – | – |
| TF_s15_gGB_db0.5 | 5047 / 5474 / 5369 | 248 / 199 / 127 | 0 |
| TF_s25_gGB_db1.0 | 4333 / 4777 / 4846 | 27 / 129 / 35 | 0 |
| TF_s40_g196_db1.0 | 4279 / 4600 / 4820 | 69 / 226 / 26 | 0 |
| TF_s25_gGB_hyst0.15 | 1479 / 1408 / 1305 | 15 / 78 / 35 | 2747 / 2599 / 2189 |

**Reading the miss table.** The extra misses are not in the field shape (graded-only misses are ≤ 0.6 % of moving
body-steps). They are steps where T\* is still in contact more than 0.5–1 s after the blocker left the corridor ahead
of the chassis edge. GB's 1.96 m hold-long latch covers them.

The hysteresis variant re-covers them, but its normal (root → nearest blocker cell) is then at or behind 90° to the
command. If the residual target counts as "covered" whenever it does not point toward the nearest blocker cell, the
hysteresis variant reads 1.000 / 1.000 / 0.998, identical to GB (`a_share_bodysteps_P_true_or_target_not_toward_nearest`).
But the robot is then paid to keep sliding along the blocker at ~0.15 m/s with the knee on it. Gate e counts that
contact as a crash.

### (c) Lead before the first crash (start of the TRUE run containing it)

| | p10 / p50 (s) | p10 / p50 (m) | first crashes with lead ≥ 1 s | any-reduction lead p50 (s) |
|---|---|---|---|---|
| GB | 2.74–2.92 / 3.96–4.88 | 0.60–0.67 / 0.91–0.96 | .954 / .965 / .939 | same |
| TF_s15_gGB_db0.5 | 1.22–1.36 / 2.26–2.60 | 0.26–0.29 / 0.48–0.55 | .724 / .837 / .866 | 3.48–3.79 |
| TF_s25_gGB_db1.0 | 1.62–1.73 / 2.62–2.88 | 0.35–0.37 / 0.56–0.63 | .759 / .872 / .902 | 3.50–3.79 |
| TF_s40_g196_db1.0 | 1.98–2.42 / 3.28–3.64 | 0.41–0.52 / 0.75–0.79 | .759 / .872 / .902 | 5.38–5.72 |
| TF_s25_gGB_hyst0.15 | 1.66–1.73 / 2.57–2.82 | 0.34–0.37 / 0.58–0.63 | .816 / .919 / .890 | 3.43–3.79 |

Every covered first crash gets ≥ 1 s of stop lead, so the ≥ 1 s shares equal the first-crash coverage: the losses
are uncovered crashes, not short leads.

### (b) Trigger inside the scan (shares of steps with any reduction)

| | v1 rect | v2 rect | v1 ray | v2 ray | held share |
|---|---|---|---|---|---|
| GB | .856 / .862 / .869 | .991 / .996 / .996 | .772 / .770 / .787 | .930 / .937 / .934 | .111 / .087 / .084 |
| TF_s15_gGB_db0.5 | .845 / .849 / .847 | .937 / .939 / .930 | .707 / .700 / .713 | .882 / .886 / .876 | .111 / .103 / .106 |
| TF_s25_gGB_db1.0 | .838 / .843 / .840 | .932 / .937 / .924 | .705 / .699 / .709 | .878 / .884 / .873 | .101 / .094 / .094 |
| TF_s40_g196_db1.0 | .747 / .762 / .746 | .897 / .914 / .896 | .636 / .633 / .633 | .859 / .874 / .858 | .143 / .125 / .133 |
| TF_s25_gGB_hyst0.15 | .849 / .852 / .851 | .963 / .969 / .961 | .718 / .707 / .722 | .905 / .909 / .903 | .052 / .049 / .053 |

**Trigger sets.**

- Raw steps: corridor cells inside the field.
- Held steps: blocker cells within the dilated knee ellipse + 0.5 m (TF_s40: within 1.96 m).
- Yaw: the cells that cause the refusal.

**Why v2 drops.** The variants' trigger cells sit closer to the body than GB's. The losses are cells that lie
inside v2's ±1.65 m forward extent for GB but whose rays miss, plus yaw cells at the knee line. Not split further
(not checked).

### Exposure (the cost), two ways

| | moving steps with any reduction | moving steps TRUE (stop) | mean fraction of approach target removed | mean fraction of planar target removed | turn-hold steps refused | steps with any reduction in never-crash episodes |
|---|---|---|---|---|---|---|
| GB | .589 / .588 / .534 | same | .541 / .534 / .491 | .541 / .534 / .491 | .420 / .428 / .397 | .081 / .089 / .055 |
| TF_s15_gGB_db0.5 | .484 / .487 / .446 | .414 / .420 / .379 | .405 / .419 / .383 | .287 / .301 / .282 | .211 / .251 / .217 | .021 / .048 / .039 |
| TF_s25_gGB_db1.0 | .497 / .500 / .456 | .447 / .450 / .408 | .427 / .441 / .403 | .294 / .308 / .289 | .220 / .260 / .229 | .024 / .053 / .040 |
| TF_s40_g196_db1.0 | .594 / .585 / .544 | .487 / .490 / .447 | .497 / .505 / .466 | .355 / .365 / .346 | .220 / .260 / .229 | .052 / .084 / .076 |
| TF_s25_gGB_hyst0.15 | .496 / .501 / .463 | .449 / .454 / .417 | .430 / .444 / .410 | .301 / .314 / .297 | .220 / .260 / .229 | .018 / .046 / .038 |

The "fraction removed" columns are means over all moving steps; GB removes all of the target when TRUE. The
"planar" column is the one a tracking reward feels: about 0.29–0.31 for the 0.5 m-reach variants against 0.49–0.54
for GB.

### (rec 4) False-unsafe / false-safe labels (offline, on T\*'s obedient trajectories)

**Definitions.**

- **FU:** an onset (rising edge of TRUE) with no crash body-step within the horizon (or the rest of the hold).
- **FS:** a crash event (crash steps separated by > 0.5 s) whose preceding 1 s, including the event step, has the
  predicate FALSE throughout.

| | TRUE onsets | FU ≤ 2 s | FU ≤ 4 s | FU in the hold | crash events | FS (FALSE for 1 s) | FALSE at the event step |
|---|---|---|---|---|---|---|---|
| GB | 346 / 343 / 361 | .919 / .880 / .895 | .789 / .749 / .801 | .650 / .668 / .709 | 478 / 464 / 394 | **.044 / .043 / .018** | .067 / .078 / .051 |
| TF_s15_gGB_db0.5 | 389 / 372 / 345 | .568 / .594 / .641 | .445 / .449 / .522 | .373 / .417 / .481 | same | .195 / .164 / .162 | .285 / .259 / .261 |
| TF_s25_gGB_db1.0 | 365 / 351 / 332 | .627 / .670 / .696 | .488 / .487 / .551 | .403 / .456 / .503 | same | .167 / .138 / .150 | .259 / .228 / .226 |
| TF_s40_g196_db1.0 | 371 / 356 / 339 | .695 / .733 / .755 | .536 / .551 / .622 | .437 / .478 / .531 | same | .165 / .134 / .150 | .257 / .224 / .226 |
| TF_s25_gGB_hyst0.15 | 473 / 462 / 442 | .647 / .673 / .710 | .507 / .513 / .581 | .436 / .476 / .541 | same | .153 / .123 / .127 | .238 / .209 / .193 |

- **Any-reduction onsets** (graded field included) are in the JSON: FU ≤ 2 s is 0.67–0.77 for the variants.
- **GB's FU in the hold** (0.65–0.71) is 1 − probe S's onset precision (0.29–0.35), as it should be.
- **The trade.** The two-field design moves GB's error from false-unsafe (it fires 4–5 s early, so 88–92 % of onsets
  see no crash within 2 s) to false-safe (13–20 % of crash events are not flagged at any point in the preceding 1 s).
  Under gate e, a false-safe event is a crash that nothing paid the policy to avoid.

### (e) Static payoff (probe S's method; targets are each variant's own)

**At crash steps with a moving command, per s.** Push is T\*'s velocity scored against the variant's target plus
BLOCKER_W × links. Stop is v = 0. Comply is v = target (1.25), assuming no contact.

| | target speed at contact (mean) | push at −0.5 | stop | stop − push at −0.5 | stop − push at −1.0 | comply − push at −0.5 | turn holds: stop − push at −0.5 |
|---|---|---|---|---|---|---|---|
| GB | 0.012–0.014 (target 0 on 94–95 % of steps) | −0.04 / +0.04 / +0.03 | 1.18 / 1.18 / 1.16 | **+1.21 / +1.14 / +1.13** | +1.81 / +1.71 / +1.70 | +1.29 / +1.21 / +1.22 | +0.67 / +0.68 / +0.69 |
| TF_s15_gGB_db0.5 | 0.15–0.16 (never 0) | −0.15 / −0.08 / −0.10 | 0.36 / 0.39 / 0.40 | +0.51 / +0.47 / +0.50 | +1.11 / +1.04 / +1.06 | +1.40 / +1.33 / +1.35 | +0.61 / +0.65 / +0.65 |
| TF_s25_gGB_db1.0 | 0.15–0.16 | −0.16 / −0.09 / −0.10 | 0.35 / 0.38 / 0.39 | +0.50 / +0.47 / +0.49 | +1.10 / +1.04 / +1.05 | +1.41 / +1.34 / +1.35 | +0.61 / +0.65 / +0.65 |
| TF_s40_g196_db1.0 | 0.15–0.16 | −0.16 / −0.09 / −0.10 | 0.35 / 0.38 / 0.39 | +0.51 / +0.47 / +0.49 | +1.10 / +1.04 / +1.05 | +1.41 / +1.34 / +1.35 | +0.61 / +0.65 / +0.65 |
| TF_s25_gGB_hyst0.15 | 0.15–0.16 | −0.15 / −0.08 / −0.09 | 0.36 / 0.40 / 0.41 | +0.52 / +0.48 / +0.50 | +1.11 / +1.05 / +1.07 | +1.40 / +1.33 / +1.34 | +0.61 / +0.65 / +0.65 |

**At contact.** The normal-only target leaves a tangential ~0.15 m/s, so standing still earns only 0.35–0.41 per s
and the C3 line stop − push ≥ +1.0 fails (+0.47 to +0.52). Comply − push is larger (+1.33 to +1.41), but only if the
slide sheds the contact. With the contact kept (≈ 1.2 links × −0.5), comply − push is ≈ +0.8 (arithmetic from the
−0.5 / −1.0 rows, pilot es1).

**Before contact** (any reduction, moving, before the first crash), per s:

| | stop zone n | stop zone: stop − continue | graded zone n | graded: continue / stop / comply − continue |
|---|---|---|---|---|
| GB | 29 980 / 24 459 / 22 210 | +1.34 / +1.36 / +1.35 | – | – |
| TF_s15_gGB_db0.5 | 17 787 / 15 506 / 13 500 | +0.06 / +0.17 / +0.30 | 7075 / 6394 / 6702 | 0.71–0.75 / 0.27–0.31 / +0.50 to +0.54 |
| TF_s25_gGB_db1.0 | 20 531 / 17 574 / 15 508 | +0.01 / +0.13 / +0.26 | 4766–5293 | 0.71–0.76 / 0.26–0.30 / +0.49 to +0.54 |
| TF_s40_g196_db1.0 | 24 472 / 21 348 / 19 380 | +0.12 / +0.23 / +0.38 | 10 831–11 524 | 0.70–0.75 / 0.27–0.31 / +0.50 to +0.55 |
| TF_s25_gGB_hyst0.15 | 20 622 / 17 800 / 15 452 | +0.09 / +0.21 / +0.38 | 4647–4831 | 0.70–0.76 / 0.28–0.31 / +0.49 to +0.55 |

The graded field does what it is designed to do: slowing to the target beats continuing by ≈ +0.5 per s, and stopping
early costs 0.39–0.49 per s. But inside the stop zone, standing beats T\*'s continuing by only +0.01 to +0.38 per s,
against GB's +1.35, because the tangential remainder is still paid.

### T4 (C3's report item): moving steps with a non-foot link near a blocker and the command pointing at the nearest blocker cell

| | n | TRUE | any reduction |
|---|---|---|---|
| GB | 41 839 / 44 198 / 40 026 | .997 / .998 / .996 | same |
| TF_s15_gGB_db0.5 | same | .937 / .934 / .918 | .944 / .935 / .920 |
| TF_s25_gGB_db1.0 | same | .959 / .951 / .934 | same |
| TF_s40_g196_db1.0 | same | .959 / .951 / .934 | same |
| TF_s25_gGB_hyst0.15 | same | .993 / .997 / .996 | same |

**Definition of "near".** The crash recorder's 2-px dilated blocker raster at any of the 19 recorded links (the
chassis via its 9 footprint points), with no force condition.

## 3. Yaw: GB's 1.61 m disc vs the per-direction swept test (rec 9)

Each cell gives: turn-hold crash body-step coverage, turn-hold step exposure, exposure on moving steps with a yaw
command, turn onsets, and the share of turn onsets followed by a crash in the hold.

| test | pilot es1 | T\* es1 | T\* es2 |
|---|---|---|---|
| GB disc 1.61 m | 0.947, 0.420, 0.641, 105, 0.54 | 0.949, 0.428, 0.680, 140, 0.49 | 0.958, 0.397, 0.612, 150, 0.39 |
| swept H 0.5, m 0 | 0.556, 0.135, 0.296, 104, 0.90 | 0.679, 0.158, 0.265, 156, 0.85 | 0.617, 0.136, 0.235, 98, 0.84 |
| swept H 1.0, m 0 | 0.562, 0.143, 0.321, 112, 0.89 | 0.687, 0.168, 0.285, 152, 0.80 | 0.627, 0.142, 0.253, 100, 0.80 |
| swept H 1.0, m 0.15 | 0.646, 0.199, 0.406, 113, 0.71 | 0.759, 0.238, 0.359, 158, 0.63 | 0.701, 0.202, 0.329, 138, 0.59 |
| swept H 1.0, m 0.15, debounce 1 s (used in the variants) | 0.685, 0.220, 0.446, 81, 0.78 | 0.790, 0.260, 0.393, 116, 0.61 | 0.753, 0.229, 0.359, 107, 0.66 |
| swept H 1.5, m 0.15, debounce 1 s | 0.665, 0.224, 0.461, 83, 0.76 | 0.773, 0.263, 0.405, 117, 0.62 | 0.719, 0.227, 0.374, 102, 0.64 |

All 12 combinations are in `yaw_compare`.

- **Coverage is flat in H.** It is set by the margin: m 0 gives 0.54–0.69, m 0.15 gives 0.65–0.79.
- **The swept test is far more precise:** 0.59–0.92 of turn onsets end in a crash, against 0.39–0.54 for the disc.
- **But it leaves 21–46 % of turn-hold crash body-steps unflagged.** Those are contacts that the commanded rotation
  does not deepen in the p99 knee-ellipse model.
- **Not checked:** whether those contacts are tibiae outside the p99 ellipse, translation drift during the turn, or
  carry-over contact from the preceding back hold.

## 4. (d) False positives

All 9 rows (straddle, ledge_up, terraces and snags, es1 / es2 each, plus the field_hard nrec replica) have 0 blocker
cells in the kind raster. Every variant reads 0.000 on all and moving steps. This is structural, as in probe S §5; the
height-shadow risk there applies unchanged.

## 5. T\*'s planar stopping distance (`probe_graded_stop.json`)

**Source.** back → turn_l90 hold switches. The planar command steps from ≈ 0.22 m/s backward to 0, and yaw goes to
0.3 rad/s. That is turn-in-place, not a pure stop, and the switch is visible in the observation the same step.

**Sample.** Every standard-schedule `SITE6_tstar` row (suite excluded; 42 rows): episodes with no reset from 1 s
before to 3 s after the switch, and pre-switch command ≥ 0.1 m/s.

**Definition.** The stop is when the 5-step-smoothed velocity along the old command direction first drops below
0.02 m/s. The distance is the displacement along that direction at that moment.

| group | n | v0 along old dir p50 | t stop (s) p10 / p50 / p90 | distance along old dir (m) p10 / p50 / p90 | planar speed < 0.05: t p50 / p90; distance p50 / p90 | decel 0–0.3 s (m/s²) p10 / p50 / p90 |
|---|---|---|---|---|---|---|
| field_light | 400 | 0.208 | 0.12 / 0.22 / 0.44 | 0.011 / 0.027 / 0.059 | 0.34 / 1.14 s; 0.029 / 0.083 m | 0.31 / 0.63 / 0.94 |
| field_hard | 371 | 0.214 | 0.12 / 0.22 / 0.54 | 0.010 / 0.027 / 0.063 | 0.32 / 1.12 s; 0.027 / 0.077 m | 0.25 / 0.62 / 0.96 |
| site non-blocker rows | 1059 | 0.208 | 0.10 / 0.22 / 0.48 | 0.008 / 0.026 / 0.070 | 0.36 / 1.16 s; 0.026 / 0.085 m | 0.22 / 0.65 / 0.98 |
| **pooled (excl. blockers)** | **1830** | **0.209** | **0.12 / 0.22 / 0.48** | **0.009 / 0.027 / 0.067** | **0.34 / 1.14 s; 0.027 / 0.083 m** | **0.25 / 0.64 / 0.96** |
| blockers (contact-confounded) | 170 | 0.193 | 0.00 / 0.18 / 0.38 | 0.000 / 0.021 / 0.048 | 0.28 / 1.05 s; 0.020 / 0.058 m | 0.07 / 0.60 / 0.90 |

**Pooled median speed after the switch:** 0.207, 0.152, 0.086, 0.070 m/s at 0, 0.1, 0.2, 0.3 s. After that it holds
a 0.06–0.07 m/s turn-in-place sway to 2 s (`stopping` curves). So the planar-speed threshold (p90 1.14 s) times the
sway, not the stop; the along-direction distance is the stopping distance.

**Second heading.** fwd → lat_l switches (old +x component at 0.24 m/s; the lateral command starts at the same
instant), on field_light / field_hard (n 400 / 400): stop p50 0.24–0.26 s, distance p50 0.037 m / p90 0.071–0.074 m.
The site rows were excluded from this read, because their fwd hold is not moving forward at the switch (v0 along x
p50 0.084).

**Not measured** (the review's ≈ 0.05 GPU-h item): a stop from 0.25 m/s on all headings, at 0 and 180 kg, with no
simultaneous turn command. The rows' payload was not checked (run_meta `payload` null).

## 6. Recommendation

**Keep GB as drafted in PLAN_rev1 B1. Do not adopt a two-field variant.**

**C3 line check** (`probe_graded.json` `C3_line_check`):

| | (a) ≥ 0.95 | first crash ≥ 0.93 | v1 ≥ 0.85 | v2 ≥ 0.98 | FP 0.000 | stop − push ≥ +1.0 | all |
|---|---|---|---|---|---|---|---|
| GB | pass (.961–.963) | pass (.939–.965) | pass (.856–.869) | pass (.991–.996) | pass | pass (+1.13 to +1.21) | **PASS** |
| TF_s15_gGB_db0.5 | fail (.823–.846) | fail ×3 (.793–.878) | fail ×3 (.845–.849) | fail (.930–.939) | pass | fail (+0.47 to +0.51) | FAIL |
| TF_s25_gGB_db1.0 | fail (.841–.863) | fail ×3 (.793–.902) | fail ×3 (.838–.843) | fail (.924–.937) | pass | fail (+0.47 to +0.50) | FAIL |
| TF_s40_g196_db1.0 | fail (.842–.864) | fail ×3 (.805–.902) | fail ×3 (.746–.762) | fail (.896–.914) | pass | fail (+0.47 to +0.51) | FAIL |
| TF_s25_gGB_hyst0.15 (closest) | fail (.851–.877) | fail ×2 (.839 / .902; es1 .930 passes) | fail on pilot (.849; es1 / es2 .852 / .851 pass) | fail (.961–.969) | pass | fail (+0.48 to +0.52) | FAIL |

**Why not the review's design.**

- Rec 1's premise was that the hold-long 1.96 m latch is the likely source of the 53–59 % exposure. The data do not
  support it.
  - Held steps are 8–11 % of GB's TRUE steps.
  - A two-field design with GB's reach still reduces the target on 45–50 % of moving steps. It removes less of the
    target (0.29–0.31 vs 0.49–0.54), so the tracking reward pays a smaller stop margin.
- The latch's real job on T\*'s rows is the persisting contact beside the chassis. A time debounce drops it, which
  costs 0.10–0.14 of crash body-steps. A distance hysteresis restores the flag but not the stop: with a normal-only
  target, the policy is paid to slide past at ~0.15 m/s.
- Rec 9 (swept yaw) costs 0.16–0.41 of turn-hold coverage. With turn holds at 22–24 % of crash body-steps, it cannot
  coexist with C3's 0.95 line.
- Under gate e (crash ≤ 10 %, U3 frozen), false-safe events are the binding error. The variants raise FS
  (whole-second) from 0.02–0.04 to 0.12–0.20.

**What carries over from the review into the plan, without changing GB.**

- **T\*'s kinematic stop is ≤ 0.07–0.08 m (p90)** at 0.21–0.24 m/s, reached in ≤ 0.5 s at ≈ 0.64 m/s². GB's 0.5 m lead
  is therefore not needed for braking. It buys perception lead, and the false-unsafe onsets that come with it.
  - Shortening the lead is the only lever on GB's raw exposure in these data. Probe S's GA (w 1.2) is the fallback
    already named: −4 to −6 pp exposure.
- **Pre-register the rec-4 labels for GB on pilot-2's rows**, using the definitions here:
  - FU ≤ 2 s: 0.88–0.92 on T\*;
  - FU in the hold: 0.65–0.71;
  - FS: 0.018–0.044;
  - FALSE at the event step: 0.05–0.08.
  These give STOP 1b a measured over-refusal baseline, on obedient trajectories.
- **T4's denominator through GB** (C3's report item): n 40–44 k moving steps per row; GB TRUE 0.996–0.998 (T4 line
  ≥ 0.80 holds).

## 7. Caveats and not checked

- **Obedient trajectories only** (T\*, pilot), as in probe S. The labels and payoffs are for a policy that never stops.
- **The normal.** It is the direction from the root to the nearest corridor blocker cell, not the contacting link's
  contact normal. A link-based normal could change the "engaged but not approaching" split; not checked.
- **The swept-yaw misses** (21–46 % of turn-hold crash body-steps) were not characterised by link, drift or carry-over.
- **The comply payoff** assumes the residual target can be tracked without contact. Whether a tangential slide past a
  chest or wall sheds the knee contact was not checked.
- **Stopping distance** comes from turn-in-place switches with the switch visible immediately. Policy reaction lag to
  a perceived blocker, other headings at 0.25 m/s, and payload were not measured. A reaction lag of 0.5–1.0 s at
  0.25 m/s would add 0.13–0.25 m (arithmetic, OA §4's decomposition).
- **v1 / v2 losses** for the variants were not split by hold or by held-vs-raw.
- **Training commands** (random 10-s segments, up to 0.35 m/s) were not replayed.
