"""Probe G add-on: T*'s planar stopping distance from back -> turn_l90 hold switches (planar command -> 0, yaw 0.3).

probe_graded.stopping() takes the MAX displacement along the old direction over 3 s, which slow post-stop drift
inflates (peak time p50 2.4 s). Here the stop is the first time the 5-step-smoothed velocity component along the old
command direction falls below 0.02 m/s (and, separately, the planar speed below 0.05 m/s); the distance is the
displacement along the old direction at that time. Also the same for fwd -> lat_l (old +x component; lateral command
starts at the same instant). Rows: every standard-schedule SITE6_tstar row (suite excluded), episodes with no reset
from 1 s before to 3 s after the switch. Writes ../probe_graded_stop.json.
"""
from __future__ import annotations

import glob
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import probe_slack as PS  # noqa: E402

AT = PS.AT
DT = 0.02


def fam_of(s):
    return ("blockers" if "blockers" in s else "field_light" if "field_light" in s else
            "field_hard" if "field_hard" in s else "site_nonblocker")


def first_below(x, thr):
    w = np.where(x < thr)[0]
    return int(w[0]) if w.size else None


def main():
    rows = sorted(p for p in glob.glob(str(PS.ROWS / "SITE6_tstar" / "*" / "seed00*" / "*")) if "suite" not in p)
    rec = {"back_to_turn_l90": {}, "fwd_to_lat_l": {}}
    for p in rows:
        p = Path(p)
        hl = json.loads((p / "run_meta.json").read_text())["hold_labels"]
        pairs = {"back_to_turn_l90": (hl.index("back"), hl.index("turn_l90")),
                 "fwd_to_lat_l": (hl.index("fwd"), hl.index("lat_l"))}
        sm = json.loads((p / "scenario_metrics.json").read_text())
        fam = fam_of(str(p))
        for e in sm["episodes"]:
            ei, n = int(e["env_index"]), int(e["n_steps"])
            if n < 1000:
                continue
            with np.load(p / "raw" / f"episode_{ei:02d}.npz") as z:
                seg = z["segment_id"][:n].astype(int)
                pos = z["root_pos_w"][:n, :2].astype(np.float64)
                hd = AT.quat_yaw(z["root_quat_w"][:n])
                cmd = z["cmd_applied"][:n].astype(np.float64)
                done = z["done"][:n]
            for key, (io, inew) in pairs.items():
                ts = np.where((seg[1:] == inew) & (seg[:-1] == io))[0]
                if not ts.size:
                    continue
                t0 = int(ts[0]) + 1
                w = int(round(3.0 / DT))
                if t0 + w >= n or done[t0 - 50:t0 + w].any():
                    continue
                cb = cmd[t0 - 1, :2]
                if np.linalg.norm(cb) < 0.1:
                    continue
                ch, sh = math.cos(hd[t0 - 1]), math.sin(hd[t0 - 1])
                cw = np.array([ch * cb[0] - sh * cb[1], sh * cb[0] + ch * cb[1]])
                cw /= np.linalg.norm(cw)
                vel = np.diff(pos[t0 - 26:t0 + w + 1], axis=0) / DT
                ker = np.ones(5) / 5
                vpar = np.convolve(vel @ cw, ker, mode="same")[25:]
                spd = np.convolve(np.linalg.norm(vel, axis=1), ker, mode="same")[25:]
                xpar = (pos[t0:t0 + w + 1] - pos[t0]) @ cw
                v0 = float((vel[:25] @ cw).mean())
                j = first_below(vpar, 0.02)
                k = first_below(spd, 0.05)
                rec[key].setdefault(fam, []).append({
                    "v0_par": v0,
                    "t_vpar_lt_0.02_s": np.nan if j is None else j * DT,
                    "d_par_at_vpar_lt_0.02_m": np.nan if j is None else float(xpar[j]),
                    "t_speed_lt_0.05_s": np.nan if k is None else k * DT,
                    "d_par_at_speed_lt_0.05_m": np.nan if k is None else float(xpar[k]),
                    "d_par_at_0.5s_m": float(xpar[25]), "d_par_at_1s_m": float(xpar[50]),
                    "decel_0_0.3s_mps2": float((vpar[0] - vpar[15]) / 0.3)})
    out = {"rows": len(rows)}
    for key, fams in rec.items():
        out[key] = {}
        groups = dict(fams)
        groups["pooled_excl_blockers"] = [d for f, v in fams.items() if f != "blockers" for d in v]
        for f, lst in groups.items():
            o = {"n": len(lst)}
            for m in lst[0]:
                v = np.array([d[m] for d in lst], float)
                o[m] = {**PS.q(v, (0.1, 0.5, 0.9)), "n_nan": int(np.isnan(v).sum())}
            out[key][f] = o
    (PS.REPLAN / "probe_graded_stop.json").write_text(json.dumps(out, indent=1, default=float))
    for key in rec:
        for f, o in out[key].items():
            print(key, f, o["n"], {m: (round(v.get("p10", np.nan), 3), round(v.get("p50", np.nan), 3),
                                        round(v.get("p90", np.nan), 3)) for m, v in o.items() if isinstance(v, dict)})


if __name__ == "__main__":
    main()
