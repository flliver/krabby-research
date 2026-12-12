#!/usr/bin/env python3
"""walk1b read-out (CPU, numpy): per-cell tables from walk1b_run.py's json/npz, and the K1 gate against eval_v2.

    python -I walk1b_read.py --root <outputs>/omni_plan/walk1b --out ../results [--arms S,D]

Directions are given in leg labels and the firmware frame: the sim frame is the firmware frame turned 180 deg (sn3
eval ``front``: front_sign -1, left_sign -1), so sim +x = toward the RL/RR end (firmware -X) and sim +y = toward the
FR/MR/RR side (firmware -Y).

Per cell: success (no fall, no sat-on-table, standing at the end of the hold: tilt <= 20 deg, root >= 0.79 m above
the floor plane), falls by phase, walk-phase displacement (toward RL/RR, toward the FR/MR/RR side) and yaw change,
root height above the plane while walking, the end position vs the table, contacts, per-leg stance rod forces by phase
(sh_kin.rod_forces, feet > 50 N; the L1 plant enforces no rod force), the walk/stand ratio per leg (Nick via the
laptop: walk p50 / p90 over the same env's settled-stand p50, median over envs), cams, the lead servo's segment stats
(arm S), the hand-back.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
EXPS = HERE.parents[1]
TASKS = EXPS.parents[1]
SH_KIN = EXPS / "2026-10-13_stand_height" / "scripts" / "sh_kin.py"
PHASES = TASKS / "crab_hex_forward_task" / "config" / "crab_hex" / "crab_hex_phases.py"
EVAL_V2 = Path("/home/nickmagus/krabby/krabby-research/parkour/outputs/omni_plan/sn3_real/eval_v2/eval.json")
LEGS = ("FL", "FR", "ML", "MR", "RL", "RR")
STANCE_N, RATED_N = 50.0, 500.0
PH_RAMP, PH_SETTLED, PH_PRE, PH_WALK, PH_POST, PH_HB_PRE, PH_HB, PH_HOLD, PH_DONE = range(9)
SEGS = {"stand": (PH_SETTLED,), "tdr_pre": (PH_PRE,), "walk": (PH_WALK,), "tdr_post": (PH_POST,), "hb": (PH_HB,),
        "hold": (PH_HOLD,)}
FALL_PHASE = {0: "stand", 1: "TDR", 2: "hand-back", 3: "hand-back", 4: "hold", 5: "hold"}
TABLE_HALF = (0.75, 0.2605)
GOAL_DT = 0.109
K1_GATE = {"rise_mm": 3.0, "rp_deg": 0.3}


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def sh_kin():
    for k in [k for k in os.environ if k.startswith("KRABBY_")]:
        del os.environ[k]
    os.environ["KRABBY_PLANT"] = "A15+B_hw1124"
    ph = load(PHASES, "_w1b_phases")
    ph.activate_phase(os.environ)
    kin = load(SH_KIN, "_w1b_sh_kin")
    if not kin.HW_LEG:
        raise SystemExit("sh_kin did not load the measured leg")
    return kin


def pct(x, p):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return float(np.percentile(x, p)) if x.size else float("nan")


def med(x):
    return pct(x, 50)


def rod_forces(z, kin):
    """(T, N, 6) |hip|, |knee| rod force (N) and the stance mask."""
    side = np.asarray(kin.SIDE)
    th = z["q_hip"].astype(float)
    tk = z["q_knee"].astype(float) * side
    fh, fk = kin.rod_forces(th, tk, z["tau_hip"].astype(float), z["tau_knee"].astype(float) * side)
    return np.abs(np.asarray(fh)), np.abs(np.asarray(fk)), z["foot_f"] > STANCE_N


def cell_rows(js, z, kin):
    pe = js["per_env"]
    gname = np.asarray(pe["group"])
    phase = z["phase"].astype(int)
    pos = z["root_pos"]
    fh, fk, st = rod_forces(z, kin)
    seg_mask = {k: np.isin(phase, v) for k, v in SEGS.items()}
    origin = np.asarray(js["env_origin"])[:, :2] if "env_origin" in js else pos[0, :, :2]
    rows = []
    for g in js["groups"]:
        m = gname == g
        idx = np.nonzero(m)[0]
        n = int(m.sum())
        fell_t = np.asarray(pe["fell_t"])[m]
        fell_ph = np.asarray(pe["fell_phase"])[m]
        sat = np.asarray(pe["sat_on_table_t"])[m] >= 0
        stand_end = np.asarray(pe["standing_end"])[m]
        succ = np.asarray(pe["success"])[m]
        falls = {}
        for fp in fell_ph[fell_t >= 0]:
            falls[FALL_PHASE.get(int(fp), str(fp))] = falls.get(FALL_PHASE.get(int(fp), str(fp)), 0) + 1
        ws = np.asarray(pe["pos"]["walk_start"])[m]
        we = np.asarray(pe["pos"]["walk_end"])[m]
        dxy = we[:, :2] - ws[:, :2]
        dyaw = np.rad2deg(np.angle(np.exp(1j * (np.asarray(pe["yaw"]["walk_end"])[m] - np.asarray(pe["yaw"]["walk_start"])[m]))))
        hs = np.asarray(pe["pos"]["hold_start"])[m]
        he = np.asarray(pe["pos"]["hold_end"])[m]
        end_rel = he[:, :2] - origin[m]
        over_table = (np.abs(end_rel[:, 0]) <= TABLE_HALF[0]) & (np.abs(end_rel[:, 1]) <= TABLE_HALF[1])
        wk = seg_mask["walk"][:, m]
        hpl = z["h_plane"][:, m][wk]
        after = np.isin(phase[:, m], (PH_PRE, PH_WALK, PH_POST, PH_HB_PRE, PH_HB, PH_HOLD, PH_DONE))
        gap_after = z["gap_min"][:, m][after]
        # rod forces per leg per segment (pooled stance samples)
        forces = {}
        for sg, sm in seg_mask.items():
            mm = sm[:, m][..., None] & st[:, m]
            forces[sg] = {
                "hip_p50": [pct(fh[:, m, j][mm[..., j]], 50) for j in range(6)],
                "hip_p90": [pct(fh[:, m, j][mm[..., j]], 90) for j in range(6)],
                "knee_p50": [pct(fk[:, m, j][mm[..., j]], 50) for j in range(6)],
                "knee_p90": [pct(fk[:, m, j][mm[..., j]], 90) for j in range(6)],
                "stance_samples": [int(mm[..., j].sum()) for j in range(6)]}
        # walk/stand ratio per env per leg, then the median over envs
        ratio = {"hip_p50": [], "hip_p90": [], "knee_p50": [], "knee_p90": []}
        for j in range(6):
            r = {k: [] for k in ratio}
            for i in idx:
                s_m = seg_mask["stand"][:, i] & st[:, i, j]
                w_m = seg_mask["walk"][:, i] & st[:, i, j]
                if s_m.sum() < 5 or w_m.sum() < 5:
                    continue
                for jt, F in (("hip", fh), ("knee", fk)):
                    s50 = np.percentile(F[s_m, i, j], 50)
                    r[f"{jt}_p50"].append(np.percentile(F[w_m, i, j], 50) / s50)
                    r[f"{jt}_p90"].append(np.percentile(F[w_m, i, j], 90) / s50)
            for k in ratio:
                ratio[k].append(med(r[k]) if r[k] else float("nan"))
        # cams during TDR
        tdr = np.isin(phase[:, m], (PH_PRE, PH_WALK, PH_POST))
        cq = z["cam_q"][:, m][tdr]
        cv = z["cam_v"][:, m][tdr]
        cams = {"q_min": cq.min(0).tolist() if cq.size else None, "q_max": cq.max(0).tolist() if cq.size else None,
                "v_peak": np.abs(cv).max(0).tolist() if cv.size else None}
        # servo segment stats
        ss = pe.get("seg_stats", {})
        servo = {}
        for sg in ("stepN", "tdr", "hb"):
            if sg not in ss:
                continue
            d = {k: np.asarray(v)[m] for k, v in ss[sg].items()}
            servo[sg] = {k: float(d[k].sum(1).mean()) for k in ("clamps", "pauses", "skips", "starts", "redrives")
                         if k in d}
            if sg == "tdr" and "clamps" in d and n:
                n_tl = np.floor((np.asarray(pe["walk_s"])[m] + 6.0 - 0.02) / GOAL_DT) + 1
                share = d["clamps"] / n_tl[:, None]
                servo[sg]["clamp_share_per_joint"] = share.mean(0).tolist()
        hb_start = np.asarray(pe["trans"]["hb_start"])[m]
        settle = np.asarray(pe["hb_last_servo_move_t"])[m] - hb_start
        rows.append({
            "group": g, "n": n, "success": float(succ.mean()) if n else float("nan"),
            "falls": falls, "sat_on_table": int(sat.sum()), "standing_end": float(stand_end.mean()) if n else float("nan"),
            "walk_toward_RLRR_m": {"p10": pct(dxy[:, 0], 10), "p50": med(dxy[:, 0]), "p90": pct(dxy[:, 0], 90)},
            "walk_toward_FR_side_m": {"p10": pct(dxy[:, 1], 10), "p50": med(dxy[:, 1]), "p90": pct(dxy[:, 1], 90)},
            "walk_yaw_deg": {"p10": pct(dyaw, 10), "p50": med(dyaw), "p90": pct(dyaw, 90)},
            "walk_h_plane_m": {"p10": pct(hpl, 10), "p50": med(hpl), "p90": pct(hpl, 90)},
            "end_root_rel_table_m": {"x_p50": med(end_rel[:, 0]), "y_p50": med(end_rel[:, 1])},
            "end_root_over_table": float(over_table.mean()) if n else float("nan"),
            "belly_contact_s_p50": med(np.asarray(pe["belly_contact_s"])[m]),
            "belly_contact_envs": int((np.asarray(pe["belly_contact_s"])[m] > 0).sum()),
            "corner_gap_min_after_handin_in": (float(gap_after.min()) / 0.0254) if gap_after.size else float("nan"),
            "nonfoot_contact_envs": int((np.asarray(pe["nonfoot_contact_s"])[m] > 0).sum()),
            "nonfoot_peak_N_max": float(np.max(np.asarray(pe["nonfoot_peak_N"])[m])) if n else float("nan"),
            "rod_forces": forces, "walk_over_stand": ratio, "cams_tdr": cams, "servo": servo,
            "hb_settle_s_p50": med(settle), "hb_settle_s_max": pct(settle, 100),
            "hold_end_tilt_deg_p50": med(np.asarray(pe["end"]["tilt_deg"])[m]),
            "hold_end_tilt_deg_max": pct(np.asarray(pe["end"]["tilt_deg"])[m], 100),
            "hold_drift_xy_m_p50": med(np.linalg.norm(he[:, :2] - hs[:, :2], axis=1)),
            "hold_drift_z_m_p50": med(he[:, 2] - hs[:, 2]),
            "paused_at_hb_J0_envs": int(np.asarray(pe["paused_at_hb_J0"])[m].any(1).sum()),
            "stop_flag_end_envs": int(np.asarray(pe["stop_flag_end"])[m].sum()),
        })
    return rows


def k1_gate(js):
    pe = js["per_env"]
    g = np.asarray(pe["group"])
    ev = json.loads(EVAL_V2.read_text())
    ex = np.asarray(ev["env_executor"])
    nom = np.asarray(ev["draws"]["nominal"], dtype=bool)
    ref = (ex == "net") & nom
    out = {"ref_n": int(ref.sum())}
    for name in ("K1_pads", "K2_plane"):
        m = g == name
        if not m.any():
            continue
        rise = np.asarray(js["stepN"]["rise_N_in"])[m]
        roll = np.asarray(pe["roll_hold_last1s_deg"])[m]
        pitch = np.asarray(pe["pitch_hold_last1s_deg"])[m]
        stop = np.asarray(js["stepN"]["stop_N"])[m]
        fell = np.asarray(pe["fell_t"])[m] >= 0
        d = {"n": int(m.sum()),
             "rise_N_in_median": med(rise), "ref_rise_N_in_median": med(np.asarray(ev["rise_N_in"])[ref]),
             "roll_hold_median": med(roll), "ref_roll_hold_median": med(np.asarray(ev["roll_hold_last1s_deg"])[ref]),
             "pitch_hold_median": med(pitch), "ref_pitch_hold_median": med(np.asarray(ev["pitch_hold_last1s_deg"])[ref]),
             "falls": int(fell.sum()), "stops": int(stop.sum())}
        d["d_rise_mm"] = (d["rise_N_in_median"] - d["ref_rise_N_in_median"]) * 25.4
        d["d_roll_deg"] = d["roll_hold_median"] - d["ref_roll_hold_median"]
        d["d_pitch_deg"] = d["pitch_hold_median"] - d["ref_pitch_hold_median"]
        d["pass"] = bool(abs(d["d_rise_mm"]) <= K1_GATE["rise_mm"] and abs(d["d_roll_deg"]) <= K1_GATE["rp_deg"]
                         and abs(d["d_pitch_deg"]) <= K1_GATE["rp_deg"] and d["falls"] == 0 and d["stops"] == 0)
        out[name] = d
    return out


def f(x, nd=2):
    return "nan" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def fmt(rows, k1):
    L = ["| cell | n | success | falls (phase) | sat on table | toward RL/RR m p50 (p10-p90) | toward FR side m p50 | "
         "yaw deg p50 | root above floor m p50 | end over table | hand-back settle s p50 | hold-end tilt deg p50/max |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['group']} | {r['n']} | {f(r['success'])} | {r['falls'] or 0} | {r['sat_on_table']} | "
                 f"{f(r['walk_toward_RLRR_m']['p50'])} ({f(r['walk_toward_RLRR_m']['p10'])}-{f(r['walk_toward_RLRR_m']['p90'])}) | "
                 f"{f(r['walk_toward_FR_side_m']['p50'])} | {f(r['walk_yaw_deg']['p50'], 1)} | {f(r['walk_h_plane_m']['p50'], 3)} | "
                 f"{f(r['end_root_over_table'])} | {f(r['hb_settle_s_p50'])} | {f(r['hold_end_tilt_deg_p50'], 1)}/"
                 f"{f(r['hold_end_tilt_deg_max'], 1)} |")
    L += ["", "Stance rod force per leg (N, p50), settled stand -> walk; walk/stand ratio p50 and p90 (median over envs):",
          "", "| cell | joint | " + " | ".join(LEGS) + " |", "|---|---|" + "---|" * 6]
    for r in rows:
        rf, ws = r["rod_forces"], r["walk_over_stand"]
        for jt in ("hip", "knee"):
            cells = [f"{f(rf['stand'][f'{jt}_p50'][j], 0)} -> {f(rf['walk'][f'{jt}_p50'][j], 0)} "
                     f"(x{f(ws[f'{jt}_p50'][j])} / x{f(ws[f'{jt}_p90'][j])})" for j in range(6)]
            L.append(f"| {r['group']} | {jt} | " + " | ".join(cells) + " |")
    L += ["", "Contacts, cams, servo:", ""]
    for r in rows:
        sv = r["servo"].get("tdr", {})
        L.append(f"- {r['group']}: belly contact envs {r['belly_contact_envs']} (p50 {f(r['belly_contact_s_p50'])} s), "
                 f"min corner gap after hand-in {f(r['corner_gap_min_after_handin_in'])} in, non-foot contact envs "
                 f"{r['nonfoot_contact_envs']} (peak {f(r['nonfoot_peak_N_max'], 0)} N); cam peak |rate| "
                 f"{[round(x, 2) for x in (r['cams_tdr']['v_peak'] or [])]} rad/s; TDR-phase servo clamps "
                 f"{f(sv.get('clamps'), 1)} pauses {f(sv.get('pauses'), 1)} skips {f(sv.get('skips'), 1)} per env; "
                 f"paused at the hand-back J0 {r['paused_at_hb_J0_envs']}, stop flags {r['stop_flag_end_envs']}")
    if k1:
        L += ["", f"K1 gate (vs eval_v2 net-nominal, n={k1.get('ref_n')}): "]
        for name in ("K1_pads", "K2_plane"):
            if name in k1:
                d = k1[name]
                L.append(f"- {name}: rise {f(d['d_rise_mm'])} mm, roll {f(d['d_roll_deg'])} deg, pitch "
                         f"{f(d['d_pitch_deg'])} deg vs ref; falls {d['falls']}, stops {d['stops']}; "
                         f"{'PASS' if d['pass'] else 'FAIL'}{' (gate)' if name == 'K1_pads' else ' (informational)'}")
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arms", default="S,D")
    ap.add_argument("--tag", default="walk1b_table")
    o = ap.parse_args()
    kin = sh_kin()
    root, out = Path(o.root), Path(o.out)
    out.mkdir(parents=True, exist_ok=True)
    res, md = {}, []
    for arm in o.arms.split(","):
        jp = root / arm / f"walk1b_{arm}.json"
        if not jp.is_file():
            print(f"missing {jp}")
            continue
        js = json.loads(jp.read_text())
        z = np.load(root / arm / f"walk1b_{arm}.npz")
        z = {k: z[k] for k in z.files}
        rows = cell_rows(js, z, kin)
        k1 = k1_gate(js) if arm == "S" else None
        res[arm] = {"rows": rows, "k1": k1, "all_asserts_pass": js.get("all_asserts_pass"),
                    "failed_asserts": [k for k, v in js["asserts"].items() if not v["pass"]]}
        md += [f"## arm {arm} (asserts pass: {js.get('all_asserts_pass')})", "", fmt(rows, k1), ""]
    (out / f"{o.tag}.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    (out / f"{o.tag}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
