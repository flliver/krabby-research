"""Fold probe_graded_stop.json into probe_graded.json (key stopping_v2) and add the C3 line check per variant."""
import json
from pathlib import Path

REPLAN = Path(__file__).resolve().parent.parent
J = json.loads((REPLAN / "probe_graded.json").read_text())
J["stopping_v2"] = json.loads((REPLAN / "probe_graded_stop.json").read_text())
J["stopping_note"] = ("'stopping' (max displacement along the old direction over 3 s) is inflated by post-stop drift "
                      "(peak time p50 2.4 s); use 'stopping_v2' (displacement when the along-direction velocity first "
                      "drops below 0.02 m/s).")
LINES = {"a_share_bodysteps_P_true": 0.95, "first_crash_P_true": 0.93, "b_share_trig_v1": 0.85,
         "b_share_trig_v2": 0.98}
c3 = {}
for name in ["GB"] + list(J["variants"]):
    rows = {}
    for r, v in J["blocker_rows"].items():
        x = v[name]
        chk = {k: [x[k], x[k] >= t] for k, t in LINES.items()}
        sp = x["e_payoff_moving_crash_steps_per_s"]["W-0.5"]["stop_minus_push"]
        chk["stop_minus_push_W-0.5"] = [sp, sp >= 1.0]
        rows[r] = chk
    fp = all(all(vv.get("d_share_steps_P_any", 0.0) == 0.0 for vv in f.values() if isinstance(vv, dict))
             for f in J["fp_rows"].values()) if name != "GB" else "0.000 (probe_slack.json, unchanged predicate)"
    c3[name] = {"rows": rows, "false_positives_zero": fp,
                "all_lines_pass": all(c[1] for rr in rows.values() for c in rr.values()) and fp is not False}
J["C3_line_check"] = c3
(REPLAN / "probe_graded.json").write_text(json.dumps(J, indent=1, default=float))
for k, v in c3.items():
    print(k, v["all_lines_pass"], {r: {kk: round(c[0], 3) for kk, c in rr.items() if not c[1]} for r, rr in v["rows"].items()})
