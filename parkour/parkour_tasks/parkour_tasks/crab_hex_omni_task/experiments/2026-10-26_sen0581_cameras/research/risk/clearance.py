"""CPU-only clearance analysis of saved omni eval rollouts (read-only on the repo).

For each eval run dir (has run_meta.json + raw/episode_*.npz) compute, per step:
  root z, roll, pitch, and the world z of candidate camera points given in the BODY frame,
  minus a local-ground proxy (median of the six per-foot terrain_z samples).
Output: JSON with per-group percentiles and per-fall details.
"""
import glob, json, os, sys
import numpy as np

OUT = os.path.dirname(os.path.abspath(__file__))
BASE = "/home/nickmagus/krabby/krabby-research/parkour/outputs/omni_plan"

HB = 0.3175 / 2  # body half height 0.15875
XB = 0.7112 / 2  # 0.3556
YB = 1.2192 / 2  # 0.6096
PLATE_BOT = -25.667 / 2 * 0.0254  # -0.32597
PIVOT_Z = -(12.5 / 2 + 3.25) * 0.0254  # -0.2413
# candidate points (body frame, sim convention: R row at +x, L legs at -y). Each entry = list of
# points; the statistic uses the LOWEST of the list at each step (worst side).
PTS = {
    "top_centre_+0.159": [(0, 0, HB)],
    "belly_centre_-0.159": [(0, 0, -HB)],
    "belly_lowest_corner": [(sx * XB, sy * YB, -HB) for sx in (-1, 1) for sy in (-1, 1)],
    "belly_edge_under_mid_hip(y=+-0.55)": [(0, sy * 0.55, -HB) for sy in (-1, 1)],
    "side_face_lower_edge_between_mid_and_R_row(x=0.146,z=-0.159)": [(0.146, sy * YB, -HB) for sy in (-1, 1)],
    "side_face_mid_between_mid_and_R_row(x=0.146,z=0)": [(0.146, sy * YB, 0.0) for sy in (-1, 1)],
    "end_face_lower_edge_x=+-0.356_y=0": [(sx * XB, 0, -HB) for sx in (-1, 1)],
    "femur_pivot_bracket_mid(y=+-0.673,z=-0.271)": [(0, sy * 0.673, PIVOT_Z - 0.03) for sy in (-1, 1)],
    "plate_bottom_mid_hip(z=-0.326)": [(0, sy * 0.70, PLATE_BOT) for sy in (-1, 1)],
    "plate_bottom_any_hip(z=-0.326)": [(x, sy * 0.70, PLATE_BOT) for x in (-0.292, 0.0, 0.292) for sy in (-1, 1)],
    "centre_z=-0.326_(x=0,y=0)": [(0, 0, PLATE_BOT)],
}
QS = [0.0, 0.001, 0.01, 0.5]


def rot_row2(q):
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1)


def roll_pitch(q):
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
    return roll, pitch


def load_run(d):
    meta = json.load(open(os.path.join(d, "run_meta.json")))
    tr = meta.get("termination_reason")
    if isinstance(tr, str) and tr.startswith("["):
        tr = eval(tr)
    files = sorted(glob.glob(os.path.join(d, "raw", "episode_*.npz")))
    return meta, tr, files


def analyse(group, dirs):
    acc = {k: [] for k in ["rootz", "rootz_rel", "g", "gspread", "roll", "pitch"] + list(PTS)}
    falls = []
    n_eps = 0
    n_fall = 0
    hip_contact_steps = 0
    nsteps = 0
    ckpts = set()
    for d in dirs:
        meta, tr, files = load_run(d)
        ckpts.add(os.path.basename(os.path.dirname(meta.get("checkpoint", "?"))) + "/" + os.path.basename(meta.get("checkpoint", "?")))
        names = meta["leg_link_names"]
        hip_idx = [i for i, n in enumerate(names) if n.endswith("_Hip")]
        for fi, f in enumerate(files):
            z = np.load(f)
            rp = z["root_pos_w"].astype(np.float64)
            q = z["root_quat_w"].astype(np.float64)
            tz = z["terrain_z"].astype(np.float64)
            T = rp.shape[0]
            if T == 0:
                continue
            n_eps += 1
            nsteps += T
            g = np.median(tz, 1)
            r2 = rot_row2(q)
            roll, pitch = roll_pitch(q)
            acc["rootz"].append(rp[:, 2])
            acc["rootz_rel"].append(rp[:, 2] - g)
            acc["g"].append(g)
            acc["gspread"].append(tz.max(1) - tz.min(1))
            acc["roll"].append(np.abs(roll))
            acc["pitch"].append(np.abs(pitch))
            clr = {}
            for k, pts in PTS.items():
                P = np.array(pts, dtype=np.float64)  # (n,3)
                zw = rp[:, 2:3] + r2 @ P.T  # (T,n)
                c = zw.min(1) - g
                acc[k].append(c)
                clr[k] = c
            lcf = z["leg_contact_force"]
            hip_contact_steps += int((lcf[:, hip_idx] > 1.0).any(1).sum())
            is_fall = bool(z["crab_failure"].any()) or (isinstance(tr, list) and fi < len(tr) and tr[fi] == "fall")
            if is_fall:
                n_fall += 1
                w = slice(max(0, T - 150), T)  # last 3 s
                hipF = lcf[:, hip_idx].max(1)
                falls.append({
                    "run": d.replace(BASE + "/", ""), "file": os.path.basename(f), "T": int(T),
                    "reason": (tr[fi] if isinstance(tr, list) and fi < len(tr) else None),
                    "crab_failure_flag": bool(z["crab_failure"].any()),
                    "final_rootz_rel": round(float(rp[-1, 2] - g[-1]), 3),
                    "min_rootz_rel_last3s": round(float((rp[w, 2] - g[w]).min()), 3),
                    "final_roll_deg": round(float(np.degrees(roll[-1])), 1),
                    "final_pitch_deg": round(float(np.degrees(pitch[-1])), 1),
                    "max_hip_contact_N_last3s": round(float(hipF[w].max()), 1),
                    "min_clear_last3s": {k: round(float(clr[k][w].min()), 3) for k in PTS},
                })
    out = {"group": group, "dirs": [d.replace(BASE + "/", "") for d in dirs], "checkpoints": sorted(ckpts),
           "episodes": n_eps, "steps": nsteps, "falls": n_fall, "hip_contact_steps(any hip >1N)": hip_contact_steps}
    stats = {}
    for k, v in acc.items():
        if not v:
            continue
        a = np.concatenate(v)
        if k in ("roll", "pitch"):
            a = np.degrees(a)
            stats[k + "_deg"] = {"p50": round(float(np.quantile(a, .5)), 2), "p99": round(float(np.quantile(a, .99)), 2),
                                  "p99.9": round(float(np.quantile(a, .999)), 2), "max": round(float(a.max()), 2)}
        else:
            stats[k] = {("min" if qq == 0 else f"p{qq*100:g}"): round(float(np.quantile(a, qq)), 3) for qq in QS}
            stats[k]["max"] = round(float(a.max()), 3)
    out["stats"] = stats
    out["fall_details"] = falls
    return out


def dirs_for(pattern):
    return sorted(d for d in glob.glob(os.path.join(BASE, pattern)) if os.path.isdir(os.path.join(d, "raw")))


GROUPS = {
    "T*_suite_flat(ring geom, d~0)": "task4/F19/lr/T4F19_sel_tstar/suite__omni/seed*/*",
    "T*_side22_25lr": "task4/F19/lr/T4F19_sel_tstar/side22_25lr__omni/seed*/*",
    "T*_field_light(d0.05-0.2)": "task4/F19/lr/T4F19_sel_tstar/field_light__omni/seed*/*",
    "T*_ring_obst(d0.2-0.7)": "task4/F19/lr/T4F19_sel_tstar/ring_obst__omni/seed*/*",
    "T*_field_hard(d0.7-1.0,walls)": "task4/F19/lr/T4F19_sel_tstar/field_hard__omni/seed*/*",
    "T*_field_turn": "task4/F19/lr/T4F19_sel_tstar/field_turn__omni/seed*/*",
    "T*_payload180_suite": "task4/F19/lr/T4F19_p3b_L180/suite__omni/seed*/*",
    "T*_payload180_field_light": "task4/F19/lr/T4F19_p3b_L180/field_light__omni/seed*/*",
    "T*_payload135_suite": "task4/F19/lr/T4F19_p3b_L135/suite__omni/seed*/*",
    "student_c28000_suite": "task4/F19/lr/T4F19_sel_c28000/suite__omni/seed*/*",
    "student_c28000_field_hard": "task4/F19/lr/T4F19_sel_c28000/field_hard__omni/seed*/*",
    "student_c28000_ring_obst": "task4/F19/lr/T4F19_sel_c28000/ring_obst__omni/seed*/*",
    "stand_SH_T4F19_hwalkstop": "phase2/lr/SH_T4F19_sh_s19/hwalkstop__omni/seed*/*",
    "stand_SH_T4F19_hraise": "phase2/lr/SH_T4F19_sh_s19/hraise__omni/seed*/*",
    "SH_T4F19z_field_hard": "phase2/lr/SH_T4F19_sh_s19z/field_hard__omni/seed*/*",
    "SH_T4F19z_walkstop": "phase2/lr/SH_T4F19_sh_s19z/walkstop__omni/seed*/*",
}

if __name__ == "__main__":
    sel = sys.argv[1:] or list(GROUPS)
    res = []
    for gname in sel:
        ds = dirs_for(GROUPS[gname])
        if not ds:
            print("NO DIRS", gname, flush=True)
            continue
        r = analyse(gname, ds)
        res.append(r)
        s = r["stats"]
        print(f"== {gname}: eps {r['episodes']} steps {r['steps']} falls {r['falls']} hipc {r['hip_contact_steps(any hip >1N)']} ckpt {r['checkpoints']}", flush=True)
        for k in ["rootz", "rootz_rel", "gspread", "roll_deg", "pitch_deg"] + list(PTS):
            print(f"   {k:70s} {s[k]}", flush=True)
    tag = os.environ.get("TAG", "all")
    json.dump(res, open(os.path.join(OUT, f"clearance_{tag}.json"), "w"), indent=1)
