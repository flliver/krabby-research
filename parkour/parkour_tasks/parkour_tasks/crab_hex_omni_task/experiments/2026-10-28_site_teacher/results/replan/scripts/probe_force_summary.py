"""Append the probe-F verdicts (probe_force.md section 6) to ../probe_force.json as "summary"."""
import json
from pathlib import Path

P = Path(__file__).resolve().parents[1] / "probe_force.json"
res = json.loads(P.read_text())
res["summary"] = {
    "rows": "pilot_es1 / tstar_es1 / tstar_es2",
    "A_keep": "-0.5 with GB: stop-push +1.21/+1.14/+1.13 per s; GB-missed steps -0.5 +0.03/-0.20/+0.01, -1.0 "
              "+0.54/+0.30/+0.52 (win 0.59-0.73); -1.0 is the margin option",
    "B_reject": "w_eq 0.400 per 500 N excess (0.080 per 100 N): GB-on +1.22/+1.22/+1.25 (= A); GB-missed "
                "-0.16/-0.41/-0.14 (< A); turn +0.44-0.49 (< A 0.67-0.69); <150 N -0.47..-0.51 (A ~0); >=500 N "
                "better but GB already wins 0.99; push-run mass share 0.55-0.56 -> 0.59-0.60",
    "C_root_defer": "approach speed at crash steps p50 0, mean 0.024-0.026 m/s; pre-contact +0.12-0.30 per s at k1-2 "
                    "on top of GB +1.33-1.35; without slack breakeven k~8 (exposure 0.39-0.41 of moving steps)",
    "C_link_reject": "swing-leg dominated; behaves as a contact term",
    "C_ttc_defer": "TTC p50 0 at crash steps (saturates); pre-contact +0.19-0.45 per s at q1-2 with GB",
    "fp": "all kind-gated terms 0 on straddle/ledge_up/terraces/snags es1-2 and field_hard (0 blocker cells); "
          "ungated tibia |F_xy|>50 N on 0.20-0.39 of steps on hazard rows, 0.037 field_hard",
    "stop0_gate": "A T* es1 healthy 0.175, degenerate 0.123 incl. 5 reset deaths -> 0.707 (reproduces 0.70x); live "
                  "falls 0.94; every term FAILS 3x on every row (live 0.90-1.75)",
}
P.write_text(json.dumps(res, indent=1, default=float))
print("ok")
