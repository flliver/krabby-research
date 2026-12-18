#!/usr/bin/env python3
"""sn3 step 4: build exports/step4/res0_bands.json from the re-run's bands (sn3_res0_read.py) and the 8b set
(sn3_bands8b.py), and re-pin it in exports/step4/step4_keys.json. Stdlib only.

    python -I sn3_step4_bands_export.py   (paths fixed: results/step4_res0_v4 -> exports/step4)
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
V4 = EXP / "results" / "step4_res0_v4"
OUT = EXP / "exports" / "step4"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main() -> int:
    v4 = json.loads((V4 / "res0_bands_v4.json").read_text())
    b8 = json.loads((V4 / "bands8b_v4.json").read_text())
    trig = set(b8["triggers"])
    bands = {}
    for k, b in v4["bands"].items():
        b = dict(b)
        if k in trig:
            b["status"] = "8b trigger: see eightb.quantities." + k
        elif b.get("status") in (None, "reference"):
            b["status"] = "reference"
        if k == "redrives_total":
            b["what"] = ("re-drive trips (re-drives that tripped again); re-drives sent are not counted (sn3_wrapper "
                         "stats['redrives'])")
        bands[k] = b
    doc = {
        "schema": "sn3-res0-bands-v2",
        "status": b8["status"],
        "source_run": "outputs/omni_plan/sn3_real/res0_v4 (sn3_res0.py at 7bb27eff: world floors, refit q, IN seeds, "
                      "step-first limiter; 16 nominal + 112 spread envs, seed 11, table 23.0 in, rise 3.0 in, T_end 5 s, "
                      "60-s hold)",
        "trigger_rule": "8b scores ONLY eightb.triggers. Rows under bands carry no 8b edges (reference, no data, or a "
                        "pointer to eightb.quantities); the triggers' edges are in eightb.quantities",
        "not_a_stop": "any eightb trigger out of band (clamps included) is not a stop: main reports it to Nick before "
                      "step 9 and he decides (PLAN-DRAFT:77 lists rise, tilt change, pauses and E 83-88; clamps are the "
                      "host's reading)",
        "scope": "the 8b bands hold only at table 23.0 in and a +3.0-in command; otherwise 8b is reported to Nick "
                 "unscored, or re-banded at the run's table and command [host fix list r2 B4 / C (the early-end widening: the host's recheck of 88ff630d); Nick told 12-10 13:31 EST (the job showed him the scope and the IMU-stop part at 13:07)]",
        "floors": "world-fixed from the 23.5-in L1 fit: clearance at table T = fit - (23.5 - T) in, clamped at 0 (Nick 3a); "
                  "at 23.0 FL and RR rest on their floors at the hover (toe load 0.12). These are the L1 plant's "
                  "EFFECTIVE floors, not the shop floor; on 12-07 every up 1 ran in the air from the 23.5-in hover, so "
                  "this does not predict that the robot's toes touch at 23.0",
        "step_n_timing": "step-first: driven ticks k = 0 .. N_end - 1 (0.02 s apart; tick k uses h_lim = min(h_start + "
                         "0.005 x 0.02 (k + 1), h_cmd)); h_lim reaches h_cmd at tick 761 (15.22 s) at 3 in; N_end = 762 + "
                         "250 = 1012 (J0 at 20.24 s from the first tick). Both sims currently run one more tick (1013, "
                         "J0 at 20.26 s); fixed at the next code touch. The T_end evidence counts from 15.24 s",
        "limiter": "step-first per 0.02-s net tick; goal ticks (9.2 Hz) send q18 of that tick's h_lim",
        "reader": {"value": "per-run median over the selected frames (c / E rows)",
                   "time": "t from step N's first T write to step N's end (J0)",
                   "tilt": "sim: the change between two single, noise-free states, before step N's first tick and at "
                           "J0, firmware frame (= -sim); robot: END - PRE on 1-s medians (END the second ending at the J0 "
                           "write, PRE the second ending at step N's first T write, also the runner's stop reference) "
                           "(host reading, open with Nick (Q-TILT-SCORE))",
                   "angle_rule": "the 180-degree rule applies to the network's E 0-4 only; the tilt rows compare "
                                 "firmware-frame degrees, not negated",
                   "gate": "sn3_cs.gate(t - the first driven frame of the stretch), the same as CurrentSense.st[j].g",
                   "early_end": "a step N that ends early (the IMU stop, the 10-s pause clear-timeout of PLAN-DRAFT:109, "
                                "or ERR) goes to Nick with its cause (an IMU stop also as an out-of-band tilt); its gap, "
                                "roll and lift rows are reported, not scored (bands from full-length runs). The pitch cut "
                                "follows the laptop's runner rule of 12-10: NET_IMU_DEG = 4.0; it stops when d = max(|droll|, |dpitch|) > 4.0, strictly, on 1-s medians by time on the laptop's receive clock (at least 5 OK frames); the reference is the trailing 1-s median taken when step N's move is created, before the first T write (logged as step_N_start imu_ref); checked on every engine tick through J0 and the settle; per-joint pauses don't suspend it (stand_drive.py md5 915b0416, L408-410, L464, L2449-2461, L3276-3285, L4010, L4019, the laptop's build of record) [host fix list r2 B4 / C (the early-end widening: the host's recheck of 88ff630d); Nick told 12-10 13:31 EST (the job showed him the scope and the IMU-stop part at 13:07)]",
                   "pauses": "every pause goes to Nick as a per-pause list (joint, step-N time, start out -> goal, breakaway or creep, window, re-drives, how and when it cleared) with the counts 'f far-hip of k hip pauses; m pauses in all' ('n/a' when k = 0). Far-hip = a hip breakaway trip whose move started at out > 558 (the 0.5-s window; whole counts, so 559 or more), either direction. A creep trip is never far-hip. A joint still paused at J0 goes to Nick the same way [host fix list r2 B4 / C (the early-end widening: the host's recheck of 88ff630d); Nick told 12-10 13:31 EST (the job showed him the scope and the IMU-stop part at 13:07)]. The sim's 3 far-hip pauses (res0_v4, host reading) are downward corrections at the top: start out 558.39-558.91, goal 550.16, at about 16 s; in whole counts at most 1 of them is far-hip; the hip delay law they trip on was fitted to upward L-150 breakaways only.",
                   "no_data_rows": "the laptop computes the no-data rows (per-leg first-jump c and E, pooled) on the robot "
                                   "run and reports them unscored"},
        "eightb": b8,
        "selection_rules": {
            "time": "step-N time t from its first T write (tick 0)",
            "gate": "the shared function's gate of the joint (sn3_cs), computed identically on both sides",
            "lift": "c_lift_<joint>: gate = 1 and t >= 3.0 s; E_lift_<leg>: either joint of the leg at gate = 1 and "
                    "t >= 3.0 s",
            "first_jump_c": "c_jump_<joint>: gate = 1 and t <= 1.0 s; pooled rows pool their joints' samples per env",
            "first_jump_E": "E_jump_<leg>: either joint of the leg at gate > 0 (max of the hip and knee gates > 0) and t <= 1.0 s (Nick 3b-2, adopted as exported)",
            "toe_load_check": "sim only: the share of selected samples with toe load < 0.15 x weight/6 (first jump) or "
                              ">= 0.7 (lift), per row (bands.<row>.toe_load_check)",
            "no_data": "FRONT first-jump c / E (group drop); first-jump rows with < 50 % air samples (touchdown-dominated); "
                       "rows with no nominal sample or < 5 spread envs. Listed, never dropped"},
        "first_jump_counts": {"what": "hover -> q(h_start) jump per joint (out counts), reference band per joint; "
                                      "supersedes PLAN section 3 step 3's ASSUMED ranges",
                              "bands": {k: v.get("band_reference") for k, v in v4["bands"].items()
                                        if k.startswith("first_jump_")}},
        "t_end_evidence": v4["last_motion"],
        "pooled": v4["pooled"],
        "pooled_notes": {"far_hip_share_of_hip_pauses": "denominator = hip pauses; the nominal 0.0 is 0 of 0 hip "
                                                        "pauses (n/a): the reader divides by max(.., 1)",
                         "redrives": "bands.redrives_total counts re-drive trips (re-drives that tripped again); "
                                     "re-drives sent are not counted"},
        "reference_band_rule": "reference band = [min(spread p5, nominal min), max(spread p95, nominal max)] (Nick 12-10 "
                               "round 1). Reference rows are context only; the 8b edges are eightb.quantities.<trigger>",
        "bands": bands,
    }
    (OUT / "res0_bands.json").write_text(json.dumps(doc, indent=1) + "\n")
    kp = OUT / "step4_keys.json"
    k = json.loads(kp.read_text())
    k["res0_bands"] = {"file": "res0_bands.json", "sha256": sha(OUT / "res0_bands.json"),
                       "status": b8["status"], "triggers": b8["triggers"]}
    k["deadband"] = {"value": 0.25, "units": "action",
                     "status": "spec default 0.25 (IO-MAP section 2); passed the pre-GPU teacher test and the "
                               "corrected-plant re-check; no question needed (brief)"}
    k["key_status_note"] = (
        "Status objects, exactly: top level {value, status}: command_rise_in, t_end_s, deadband (deadband also has "
        "units); res0_bands carries a status beside its file and sha; nested: current_sense.G {value, status}, "
        "current_sense.alpha {HL, KL, status}, current_sense.sim_only.a_type {hip, knee, status}, "
        "current_sense.sim_only.driven_after_T_write_s {value, status}; the rest are plain values. 8b's MOTION depends on "
        "(final): q (q_table.json), maps, knee_switch_count, knee S, h_start_rule, limiter_*, goal_hz, command_rise_in, "
        "t_end_s, and row3_gate.top_pose_out_per_leg / envelope_hip_max (they feed the run-on gate). SCORING only (may "
        "be re-issued): res0_bands, the current-sense bands, the rest of row3_gate. h0 0.9134 is final (round 2 kept "
        "H19 SH model_5000, whose encoding it is)")
    kp.write_text(json.dumps(k, indent=1) + "\n")
    for f in ("q_table.json", "maps.json", "sn3_cs.py", "res0_bands.json", "step4_keys.json"):
        print(f, sha(OUT / f)[:16])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
