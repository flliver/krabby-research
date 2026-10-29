# Construction-site teacher — LOG (execution record)

Decisions live in `CHARTER.md`; this file records what ran, where its output is, and what it cost.
Outputs root: `/home/nickmagus/krabby/krabby-research/parkour/outputs/site_teacher/` (logs/, smokes/, neutrality/,
rows/lr/). GPU-h are wall-clock hours of the one Isaac process.

## Step 6 — GPU measurement (2026-10-28 23:31 → 2026-10-29 03:07, ≈ 3.4 GPU-h)

| Queue run (`scripts/queue_step6.sh`) | Log | Result |
|---|---|---|
| smokes, try 1–3 (23:31–23:36) | `logs/queue_step6_A.try{1,2,3}.log` | obs_dump expectation errors (check-script fixes ed41d30f, cdde9ecb, d2e809a1) |
| smokes + neutrality, try 4 (23:37–00:02) | `logs/queue_step6_A.try4.log` | smokes PASS; neutrality classes PASS; site_rec pair FAIL (1 ULP) → two-tier rule (f79d978e) |
| `--stage neutrality,A --from neu.reccmp` (00:09–01:52) | `logs/queue_step6_A.log` | pair PASS; stage A 25 T* rows rc 0 |
| `--stage B pits trench ledge_down ledge_up terraces snags rubble` (01:52–03:07) | `logs/queue_step6_B.log` | 20 rows rc 0 |

Rows: `rows/lr/SITE6_tstar/<scenario>/seed00k/<stamp>` (T* = `model_25992.pt`, Student-Play `--policy-role
teacher`, code_sha `f996a87d…`, eval_sha `7c561db4…`). Stage A: the 10 site kinds es1 (`site_row.sh --banks`) and es2
(`site_row.sh`), suite es1 (banks) / es2, field_light es1–2 (`site_row.sh`), field_hard es2 (`gate_row.sh`; es1 is the
neutrality edit1 row). Stage B: `_flat` twins of the 7 candidates es1–2 (`site_row.sh`, no banks), suite / field_light
/ field_hard `_flat` es1–2 (`gate_row.sh`).

CPU products (campaign dir): `results/stop0/stop0_read.json` (the STOP-0 read), `results/stop0/thresholds_draft.json`
(the draft it read), `thresholds_site_v1.json` (frozen), `results/probes/SITE6_tstar.site_{trench,ledge_down}__omni.es1.json`
(T*'s gate-d reference, IG report), `results/replay/replay_site_tstar_es1.json` (pilot task-term replay),
`results/stop0/review{1,2}_findings.md` (the two independent reviews).
