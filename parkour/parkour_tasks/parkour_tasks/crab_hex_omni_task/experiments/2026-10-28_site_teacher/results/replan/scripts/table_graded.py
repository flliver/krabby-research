"""Print probe G tables from ../probe_graded.json (pilot es1 / T* es1 / T* es2 per cell)."""
import json
from pathlib import Path

J = json.loads((Path(__file__).resolve().parent.parent / "probe_graded.json").read_text())
ROWS = ("pilot_es1", "tstar_es1", "tstar_es2")
B = J.get("blocker_rows", {})
NAMES = ["GB"] + list(J["variants"])


def f(x, d=3):
    return "-" if x is None else (f"{x:.{d}f}" if isinstance(x, float) else str(x))


def cell(name, path, d=3):
    out = []
    for r in ROWS:
        v = B.get(r, {}).get(name)
        for p in path:
            v = None if v is None else v.get(p) if isinstance(v, dict) else None
        out.append(f(v, d))
    return " / ".join(out)


def table(title, cols):
    print(f"\n## {title}")
    print("| variant | " + " | ".join(c[0] for c in cols) + " |")
    for nm in NAMES:
        print(f"| {nm} | " + " | ".join(cell(nm, c[1], c[2] if len(c) > 2 else 3) for c in cols) + " |")


table("a / first crash", [("a P_true", ["a_share_bodysteps_P_true"]),
                          ("moving", ["a_share_moving_bodysteps_P_true"]),
                          ("turn", ["a_share_turn_bodysteps_P_true"]),
                          ("any red", ["a_share_bodysteps_any_reduction"]),
                          ("state", ["a_share_bodysteps_field_state_engaged_any_direction"]),
                          ("P|not-toward", ["a_share_bodysteps_P_true_or_target_not_toward_nearest"]),
                          ("mov resid", ["a_share_moving_bodysteps_resid_toward_nearest_le_10pct"]),
                          ("first", ["first_crash_P_true"]), ("first any", ["first_crash_any_reduction"])])
table("miss causes / first-crash counts", [("miss", ["a_moving_miss_bodysteps_by_cause"]),
                                           ("first mov", ["first_crash_moving"]), ("first turn", ["first_crash_turn"])])
table("lead", [("p10 s", ["c_lead_s", "p10"], 2), ("p50 s", ["c_lead_s", "p50"], 2), ("p10 m", ["c_lead_m", "p10"], 2),
               ("p50 m", ["c_lead_m", "p50"], 2), (">=1s", ["c_share_lead_ge_1s_of_first_crashes"]),
               (">=0.5s", ["c_share_lead_ge_0.5s_of_first_crashes"]), ("any p50 s", ["c_lead_any_s", "p50"], 2)])
table("b scan", [("v1 rect", ["b_share_trig_v1"]), ("v2 rect", ["b_share_trig_v2"]), ("v1 ray", ["b_share_ray_v1"]),
                 ("v2 ray", ["b_share_ray_v2"]), ("held", ["b_held_share_of_P_any"])])
table("exposure", [("mov any", ["exposure_moving_steps_any_reduction"]), ("mov TRUE", ["exposure_moving_steps_P_true"]),
                   ("frac app", ["exposure_moving_mean_frac_approach_removed"]),
                   ("frac planar", ["exposure_moving_mean_frac_planar_target_removed"]),
                   ("turn", ["exposure_turn_steps_any"]), ("noncrash", ["exposure_noncrash_episode_steps_any"])])
table("FU / FS", [("onsets T", ["onsets", "true"], 0), ("FU T 2s", ["FU_share", "true_2.0"]),
                  ("FU T 4s", ["FU_share", "true_4.0"]), ("FU T hold", ["FU_share", "true_hold"]),
                  ("onsets any", ["onsets", "any"], 0), ("FU any 2s", ["FU_share", "any_2.0"]),
                  ("FU any hold", ["FU_share", "any_hold"]), ("events", ["crash_events"], 0),
                  ("FS T 1s", ["FS_share_P_false_whole_preceding_1s", "true"]),
                  ("FS any 1s", ["FS_share_P_false_whole_preceding_1s", "any"]),
                  ("FS T@crash", ["FS_share_P_false_at_event_step", "true"])])
table("payoff", [("push -0.5", ["e_payoff_moving_crash_steps_per_s", "W-0.5", "push"], 2),
                 ("stop", ["e_payoff_moving_crash_steps_per_s", "planar_stop"], 2),
                 ("stop-push -0.5", ["e_payoff_moving_crash_steps_per_s", "W-0.5", "stop_minus_push"], 2),
                 ("comply-push -0.5", ["e_payoff_moving_crash_steps_per_s", "W-0.5", "comply_minus_push"], 2),
                 ("stop-push -1", ["e_payoff_moving_crash_steps_per_s", "W-1.0", "stop_minus_push"], 2),
                 ("|tgt|", ["e_payoff_moving_crash_steps_per_s", "mean_target_speed"], 3),
                 ("tgt0", ["e_payoff_moving_crash_steps_per_s", "share_target_zero"]),
                 ("turn s-p -0.5", ["e_payoff_turn_crash_steps_per_s", "W-0.5", "stop_minus_push"], 2)])
table("pre-contact", [("eng n", ["e_precontact_per_s", "engaged", "n_steps"], 0),
                      ("eng stop-cont", ["e_precontact_per_s", "engaged", "stop_minus_continue"], 2),
                      ("eng cont", ["e_precontact_per_s", "engaged", "continue_as_done"], 2),
                      ("grd n", ["e_precontact_per_s", "graded", "n_steps"], 0),
                      ("grd cont", ["e_precontact_per_s", "graded", "continue_as_done"], 2),
                      ("grd stop", ["e_precontact_per_s", "graded", "stop"], 2),
                      ("grd stop-cont", ["e_precontact_per_s", "graded", "stop_minus_continue"], 2),
                      ("grd comply-cont", ["e_precontact_per_s", "graded", "comply_minus_continue"], 2)])
table("T4", [("n", ["T4_near_blocker_moving_cmd_points_at_blocker", "n"], 0),
             ("P_true", ["T4_near_blocker_moving_cmd_points_at_blocker", "P_true"]),
             ("any", ["T4_near_blocker_moving_cmd_points_at_blocker", "any_reduction"])])
print("\n## yaw compare (turn body-step cov, turn exposure, mov-wz exposure, onsets, onset precision)")
keys = list(B.get("tstar_es1", {}).get("yaw_compare", {}))
for k in keys:
    vals = []
    for r in ROWS:
        y = B.get(r, {}).get("yaw_compare", {}).get(k, {})
        vals.append(f"{f(y.get('turn_bodystep_share'))}, {f(y.get('turn_step_exposure'))}, "
                    f"{f(y.get('moving_steps_with_wz_cmd_exposure'))}, {y.get('turn_onsets')}, "
                    f"{f(y.get('turn_onset_crash_in_hold'), 2)}")
    print(f"| {k} | " + " | ".join(vals) + " |")
print("\n## GB check / sampler")
for r in ROWS:
    if r in B:
        print(r, B[r]["GB_vs_probe_slack"], B[r]["sampler_check_raw_corridor_agreement_vs_probe_slack_on_moving_steps"])
print("\n## FP")
for r, v in J.get("fp_rows", {}).items():
    print(r, v["blocker_cells_in_raster"], {k: (vv["d_share_steps_P_any"], vv["steps_sampled"]) for k, vv in v.items()
                                           if isinstance(vv, dict)})
print("\n## stopping")
st = J.get("stopping", {})
for grp in ("back_to_turn_l90", "fwd_to_lat_l_along_old_x"):
    for fam, o in st.get(grp, {}).items():
        if not o.get("n"):
            continue
        print(grp, fam, "n", o["n"], {k: (round(o[k].get("p10", float('nan')), 3), round(o[k].get("p50", float('nan')), 3),
                                             round(o[k].get("p90", float('nan')), 3), o[k].get("n_nan"))
                                         for k in ("v0", "v0_par", "stop_dist_par_m", "t_par_peak_s", "t_speed_lt_0.05_s",
                                                   "path_until_speed_lt_0.05_m")})
        print("   t", o["curve_t_s"])
        print("   speed p50", [round(x, 3) for x in o["curve_speed_p50"]])
        print("   vpar p50", [round(x, 3) for x in o["curve_vpar_p50"]], "p90", [round(x, 3) for x in o["curve_vpar_p90"]])
