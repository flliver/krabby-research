"""Compact print of ../probe_slack.json (report helper)."""
import json
from pathlib import Path

d = json.loads((Path(__file__).resolve().parents[1] / "probe_slack.json").read_text())
print(json.dumps(d["variants"]))
rows = d["blocker_rows"]
keys = ["a_share_bodysteps_P_true", "a_share_bodysteps_planar_latched_true", "a_share_bodysteps_yaw_true",
        "a_share_moving_bodysteps_P_true", "a_share_turn_bodysteps_P_true", "first_crash_P_true", "first_crash_moving",
        "first_crash_turn", "b_share_trig_v1", "b_share_trig_v2", "b_share_ray_v1", "b_share_ray_v2", "b_P_steps",
        "c_share_lead_ge_0.5s_of_first_crashes", "c_share_lead_ge_1s_of_first_crashes",
        "c_share_lead_ge_2s_of_first_crashes", "precision_onset_crash_in_hold", "precision_onsets",
        "exposure_moving_steps_P", "exposure_turn_steps_P", "exposure_noncrash_episode_steps_P",
        "noncrash_episode_steps"]
for lab, r in rows.items():
    print("=====", lab, "n_live", r["n_live"])
    for v, x in r.items():
        if not isinstance(x, dict):
            continue
        print("--", v)
        for k in keys:
            if k in x:
                val = x[k]
                print(f"   {k}: {round(val, 3) if isinstance(val, float) else val}")
        for k in ("c_lead_s", "c_lead_m"):
            print("   ", k, {kk: round(vv, 2) for kk, vv in x[k].items()})
        print("    bands", {k: (round(v2, 2) if v2 is not None else None)
                            for k, v2 in x["closing_band_latched_share"].items()})
        for k in ("e_payoff_moving_crash_steps_per_s", "e_payoff_turn_crash_steps_per_s",
                  "e_precontact_P_true_moving_per_s"):
            if k in x:
                print("   ", k, json.dumps(x[k]))
print("===== FP")
for lab, r in d["fp_rows"].items():
    print(lab, {k: r[k] for k in ("blocker_cells_in_raster", "hf_max_m")})
    for v in ("GA_w1.2_lead0.5", "GB_w1.4_lead0.5", "GC_swept_lead0.5", "GD_w1.4_lead0.5"):
        x = r[v]
        print("  ", v, x["d_share_steps_P_true"],
              {kk: round(vv, 3) for kk, vv in x["height_shadow_share_moving_steps"].items()},
              {kk: round(vv, 3) for kk, vv in x["height_shadow_share_steps"].items()},
              x["height_shadow_share_episodes_any"])
