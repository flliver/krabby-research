# STOP 1b decision memo: site teacher, 2026-10-29

Three stop-and-ask rows fired:
- pilot-2 did not learn to stop at blockers (R2);
- the trench and ledge_down curricula did not climb (T1);
- shallow trenches regressed.

**Sources.** `results/stop1b/stop1b_read.json`; this folder's `blockers2.md`, `curriculum2.md` and
`trench_regression.md`, with their JSON; `results/stop1/stop1_read.json`; PLAN_rev1 Budget.

**Spot-checks.** All matched.
- **Pilot-2's tfevents, re-read:** clip share 1.0 on every iteration, lr_applied 1.92e-5, KL 0.0124. Crash given
  blocked, run → last 500 its: chests 0.252 → 0.267, walls 0.309 → 0.275. T1 metres 0.0751 / 0.0631 m.
- **The shallow-trench pair, re-counted per episode:** 21 : 1 discordant falls, p 1.1e-5.
- **Not re-derivable:** blockers2's 1.4e-6 action match. Its JSON stores only the unclipped gap.

## 1. What pilot-2 showed (es1)

| | T\* | pilot-1 | pilot-2 | line |
|---|---|---|---|---|
| blocker crash-episode rate | 0.905 | 0.916 | **0.926** | R2: ≤ T\* − 0.10 |
| blocker-row fall rate | 0.158 | 0.147 | 0.242 | report |
| V (blocker visible ≥ 0.5 s before the crash) | 1.00 | — | 1.00 | excuses R2 below 0.80 |
| speed / command, latched, before contact | 0.973 | 0.957 | 0.956 | — |
| crash given blocked, training (run → last 500 its) | — | no tag | chests 0.25 → 0.27, walls 0.31 → 0.27 | — |
| T1 metres, trench / ledge_down | — | 0.105 / 0.090 | **0.075 / 0.063** | 0.198 / 0.148 |
| trench d 0–0.3 completion (falls) | 0.82 (18) | not measured | **0.62 (38)** | report |
| ledge_down d 0–0.3 / 0.3–0.6 completion | 0.97 / 0.27 | not measured | 0.93 / 0.19 | report |
| primaries, d 0.6–1 | 0 / 200 | 0 / 200 | 0 / 200 | gate b |
| field_hard | 0.88 | 0.95 | 0.92 | R1 met |
| stop share, straddle / ledge_up | 0.244 / 0.169 | — | 0.229 / 0.120 | R4 met |

## 2. Causes

### Blockers: the incentive is right, but PPO does not act on it

Confidence: medium-high.

- **The incentive is there.** The slack is on for 0.95 of the crash body-steps, at least 2.9 s ahead in 90 % of
  episodes. Stopping beats pushing by +1.18 per s at contact and +1.33 per s before it.
- **No response.** No training tag moved and the robot never decelerated. The actor changed from T\* by the same amount
  on latched and free states (0.448 vs 0.445).
- **Why:**
  - Latched samples are 3.5 % of each batch.
  - KL sits inside the adaptive dead band (`ppo_with_extractor.py:1104-1107`), so the learning rate stays near its
    1e-5 floor.
  - The weights moved like a random walk (net over path 0.18).
  - Under Adam a steady gradient clip is close to a constant rescale. So the learning rate and the sample share bind,
    not the clip (my reading, not measured).
- **Not known:** the per-step reward twins inside Kit, the critic's error on latched states, how a policy that does stop
  behaves, es2.

### T1: a skill ceiling, not the curriculum

Confidence: high on the mechanism, medium as a forecast.

- **The columns sit inside the no-skill-gain null band.** Trench reads 0.075 m against a null mean of 0.083 m;
  ledge_down 0.063 m against 0.076 m. The null meets T1 in 0 of 4000 replicas. "M missed: trench" is a coin flip,
  since the null meets M on trench in only 0.53 of replicas.
- **Both teachers fall off a sharp cliff at about 0.12–0.17 m.** T1 needed that cliff 0.10–0.15 m deeper. The primaries
  need about 0.25 m (extrapolated).
- **Running 8000 its instead of 2000 changes nothing.** The null reads 0.082 m.
- **Not known:** whether v2, a from-c6x start or no payload moves the cliff; why every fall rate rose after it 1000.

### Shallow-trench regression: real, and a gait effect, not the corridor

Confidence: high that it is real on es1, medium on the cause.

- **Same exposure, worse recovery.** Pilot-2 drops a foot in as often as T\* (12.1 vs 12.3 per episode). Per drop it
  falls 3–4× as often on 0.12–0.17 m slots, and 5–8× as often when the onset state is matched.
- **The gait changed.** Pilot-2 has a higher cadence and a 1.6 cm taller stance. Its actions show no drop-specific
  difference.
- **The slack is not involved.** It cannot fire on trench tiles.
- **Training stayed below the lost band.** B4 + loc kept the trench column shallower than the depths that regressed.
- **Not known:** whether pilot-1 also regressed, es2, other checkpoints or seeds.

## 3. Options

All figures in GPU-h; cap 60, 11.9 spent.

**The rest of the plan as specified** (PLAN_rev1 Budget, no extension):

| item | GPU-h |
|---|---|
| seed A | 22.7–23.4 |
| `SITE9_tstar` remainder | 3.0–3.4 |
| step 9 | 8.4–10.5 |
| seed B | ≈ 11.6 |
| **remaining** | **45.7–48.9** |

That makes **57.6–60.8 in total**. A step-9 HALT stops spending at 46.0–49.2. The brief's rounded costs give 54.9–60.9.

| | now | total with the plan | prediction | T1 / trench | overrules |
|---|---|---|---|---|---|
| a. constraint (N-P3O or blocker CaT) + pilot-3 | +2.7–3.2 (code move) | 60.3–64.0 | the only in-teacher remedy not ruled out; low-medium; same pinned optimiser | no effect | U4 |
| b. pilot-3, BLOCKER_W −1.0 | +1.64–1.88 | 59.2–62.7 | null: the pre-contact margin stays +1.33 per s | no effect | U4 at the top end |
| c. step 8 as specified | 0 | 57.6–60.8 | gate e fails; gate b reads 0 / 200 unless v2 moves the cliff about 0.25 m | first test of v2 skill | — |
| d. gate e keeps only its "no worse than T\*" lines; refusal goes to the command layer; step 8 as locked | 0 | 57.6–60.8 | pilot-2 reads +0.021 crash, +0.084 falls (2·SE not checked). A GB command filter uses T\*'s zero-command march (0.032 m/s; p90 stop 0.48 s) | as (c); gate b binds | U3 |
| e. same-code optimiser / sample-share pilot-3 (`KRABBY_PPO_*` knobs, `KRABBY_SITE_MIX`) | +1.64–1.88 | 59.2–62.7 | aims at the diagnosed cause; untested; field_hard risk; driver acceptance not checked | might speed hazard learning | U4 at the top end |
| f. stop and re-plan | 0 | — | re-specify gate b or the skill route; delays the only v2 test | — | — |

The evidence predicts a longer pilot, a stand bonus or a reward redesign would also fail. The trends are flat, the
incentive is already +1.3–1.6 per s, and the p2s stand income regressed walking.

## 4. Recommendation

**Choose (d).**

- Drop gate e's 10 % absolute line and keep its relative lines.
- Hand blocker refusal to the command-side layer you already plan.
- Run step 8 as locked, with one stop-and-ask line pre-registered now. At the site-iteration-3000 read, stop and ask if
  trench and ledge_down both sit at or below the null p95 (0.103 / 0.096 m).

**Why:**

- **The teacher is unlikely to learn stopping.** Two pilots had a verified, early incentive and learned nothing
  latch-specific. The only in-teacher route left, (a), is low-medium confidence and breaks the cap. A separate layer is
  the literature's dominant design, and the lit review's fallback condition for it ("if B1 cannot reach 89 %") is now
  met.
- **Only a v2 run can answer the skill questions** behind T1 and the trench. Options a, b and e are v1 pilots. Seed A
  needs no code move, so the code_sha pairing holds.
- **The new line bounds the bet.** The null chain settles within a pilot's length. Stopping at site iteration 3000
  costs about 11 GPU-h (18000 its × 2.211 s) and saves about 23–26 GPU-h.

**What would change it:**

- **If you keep U3:** run (e), then (a) with a cap of about 64 GPU-h.
- **If you judge a 0.25 m skill shift implausible:** choose (f).
- **If pilot-1's low-band trench row shows no regression** (eval only, 0.045–0.065 GPU-h): B4 or loc is implicated, and
  the trench rung needs a re-plan before step 8.
