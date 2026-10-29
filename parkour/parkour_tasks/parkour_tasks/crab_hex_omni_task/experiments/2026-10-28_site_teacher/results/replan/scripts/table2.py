"""One line per (row, variant) from ../probe_slack.json (report helper)."""
import json
from pathlib import Path

d = json.loads((Path(__file__).resolve().parents[1] / "probe_slack.json").read_text())


def f(x, n=3):
    return "-" if x is None else (f"{x:.{n}f}" if isinstance(x, float) else str(x))


print("row variant | a_all a_planar a_yaw a_mov a_turn | first(mov,turn) | b_v1 b_v2 ray1 ray2 | lead_s p10/p50 lead_m p10/p50 "
      ">=1s | prec onsets | exp_mov exp_turn exp_nocrash | bands")
for lab, r in d["blocker_rows"].items():
    for v, x in r.items():
        if not isinstance(x, dict):
            continue
        ls, lm = x["c_lead_s"], x["c_lead_m"]
        print(lab, v, "|", f(x["a_share_bodysteps_P_true"]), f(x["a_share_bodysteps_planar_latched_true"]),
              f(x["a_share_bodysteps_yaw_true"]), f(x["a_share_moving_bodysteps_P_true"]),
              f(x["a_share_turn_bodysteps_P_true"]), "|", f(x["first_crash_P_true"]), x["first_crash_moving"],
              x["first_crash_turn"], "|", f(x.get("b_share_trig_v1")), f(x.get("b_share_trig_v2")),
              f(x.get("b_share_ray_v1")), f(x.get("b_share_ray_v2")), "|", f(ls.get("p10"), 2), f(ls.get("p50"), 2),
              f(lm.get("p10"), 2), f(lm.get("p50"), 2), f(x["c_share_lead_ge_1s_of_first_crashes"]), "|",
              f(x["precision_onset_crash_in_hold"]), x["precision_onsets"], "|", f(x["exposure_moving_steps_P"]),
              f(x["exposure_turn_steps_P"]), f(x["exposure_noncrash_episode_steps_P"]), "|",
              {k: (round(b, 2) if b is not None else None) for k, b in x["closing_band_latched_share"].items()})
print()
print("row variant | moving crash steps: blocked, push@-0.5, stop, push@-1.0, share stop>push @-0.5/-1.0, breakeven | "
      "turn: yaw_blocked push@-0.5 stop push@-1 | precontact cont stop")
for lab, r in d["blocker_rows"].items():
    for v, x in r.items():
        if not isinstance(x, dict):
            continue
        e = x["e_payoff_moving_crash_steps_per_s"]
        t = x.get("e_payoff_turn_crash_steps_per_s", {})
        p = x.get("e_precontact_P_true_moving_per_s", {})
        print(lab, v, "|", f(e["blocked_share"]), f(e["W-0.5"]["push"]), f(e["W-0.5"]["stop"]), f(e["W-1.0"]["push"]),
              f(e["W-0.5"]["share_steps_stop_beats_push"]), f(e["W-1.0"]["share_steps_stop_beats_push"]),
              f(e["breakeven_W"]), "|", f(t.get("yaw_blocked_share")), f(t.get("W-0.5", {}).get("push")),
              f(t.get("yaw_stop")), f(t.get("W-1.0", {}).get("push")), "|", f(p.get("continue_as_done")),
              f(p.get("stop")), p.get("n_steps"))
print()
for lab, r in d["fp_rows"].items():
    print(lab, "blocker_cells", r["blocker_cells_in_raster"], "hf_max", r["hf_max_m"])
    for v, x in r.items():
        if not isinstance(x, dict):
            continue
        print("   ", v, "P", x["d_share_steps_P_true"], x["d_share_moving_steps_P_true"], "shadow moving",
              {k: round(b, 3) for k, b in x["height_shadow_share_moving_steps"].items()}, "all",
              {k: round(b, 3) for k, b in x["height_shadow_share_steps"].items()}, "eps",
              x["height_shadow_share_episodes_any"])
