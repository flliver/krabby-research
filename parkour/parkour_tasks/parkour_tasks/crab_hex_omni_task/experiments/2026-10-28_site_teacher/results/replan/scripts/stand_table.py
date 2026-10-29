"""PROBE K helper: print the probe_stand.json tables."""
import json
from pathlib import Path

D = json.loads((Path(__file__).resolve().parents[1] / "probe_stand.json").read_text())
SHORT = {"track_lin_vel_xy_exp": "trk", "penalty_tracking_error_l1": "l1", "penalty_lin_vel_y": "cross",
         "reward_forward_progress": "prog", "reward_feet_air_time_positive": "air",
         "penalty_foot_idle_when_forward": "idle", "penalty_excess_feet_contact_forward": "xs6",
         "penalty_tibia_deviation_in_stance": "tib", "reward_action_rate": "arate", "reward_delta_torques": "dtq",
         "reward_lin_vel_z": "vz", "reward_collision": "coll", "track_ang_vel_z_exp": "ang",
         "reward_yaw_progress": "yawp", "reward_tracking_yaw": "face", "penalty_site_blocker_contact": "blk",
         "TOTAL": "TOTAL"}


def line(name, d):
    return f"{name:22s} " + " ".join(f"{SHORT[k]}={v:+.3f}" for k, v in d.items())


for label, r in D["rows"].items():
    print("=" * 20, label, "live", r["n_live"])
    print("march gait", json.dumps(r["march_gait"]))
    print(line("march (eff 0)", r["march_terms_per_s"]))
    print(line("march RAW-keyed", r["march_raw_keyed_counterfactual_per_s"]))
    print(line("stand RAW-keyed", r["stand_raw_keyed_counterfactual_per_s"]))
    for ck in ("mov", "mt", "turn"):
        c = r[ck]
        if c is None:
            print(ck, "none")
            continue
        print(f"-- {ck} n={c['n_steps']} yaw_blk={c['share_yaw_blocked']:.3f} rawwz_gate={c['share_raw_wz_gate_on']:.3f} "
              f"effwz_gate={c['share_eff_wz_gate_on_one']:.3f}")
        for g in ("one", "today"):
            o = c[g]
            print(f"  [{g}] stand-march={o['stand_minus_march']:+.3f} stand-push={o['stand_minus_push']:+.3f}")
            print("   " + line("push", o["push"]))
            print("   " + line("stand(tib up)", o["stand_tib_upper"]))
            print("   " + line("stand(tib 0)", o["stand_tib_default"]))
            print("   " + line("march", o["march"]))
