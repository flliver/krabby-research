"""PROBE F follow-up: the STOP-0 "0.70x" blocker replay figure. Hypothesis: STOP 0's fallen (degenerate) set
included the reset-frame deaths (n_steps <= 1), which carry no blocker contact. Recompute the 3x ratio of every
probe-F term with the dead episodes' actual step-0 values included in the degenerate set; append the result to
../probe_force.json under "replay_gate_3x_with_reset_deaths".
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe_slack as PS  # noqa: E402
import probe_force as PF  # noqa: E402

AT = PS.AT


def main():
    out_p = PF.REPLAN / "probe_force.json"
    res = json.loads(out_p.read_text())
    PS.KNEE.update(res["consts"]["knee"])
    terms = {"A": lambda T: T["hit"].sum(-1).astype(float), "B": lambda T: T["exc"].sum(-1) / PF.F_REF,
             "Bcap": lambda T: np.minimum(T["exc"], PF.CAP_N).sum(-1) / PF.F_REF, "C_root": lambda T: T["c_root"],
             "C_rootP": lambda T: T["c_rootP"], "C_link": lambda T: T["c_link"], "C_ttc": lambda T: T["c_ttc"]}
    allres = {}
    for label, stamp in PS.BLOCKER_STAMPS.items():
        eps = AT.load_episodes(stamp)
        R = PF.Ras2(stamp / "site_rec" / "layers.npz")
        crash = AT.load_crash(stamp / "site_rec")
        comp, fall_live, dead = [], [], []
        for ep in eps:
            T = PF.episode_terms(stamp, ep, R, crash, None)
            if ep["n_steps"] <= 1:
                dead.append((ep["env_index"], ep["reason"], T))
            elif ep["reason"] == "schedule_complete":
                comp.append(T)
            elif AT.is_fall(ep):
                fall_live.append(T)
        r = {"n_completed": len(comp), "n_fallen_live": len(fall_live),
             "dead": [[ei, rs] for ei, rs, _ in dead]}
        for name, fn in terms.items():
            h = np.array([fn(T).mean() for T in comp])
            dl = np.array([fn(T).mean() for T in fall_live])
            dd = np.array([fn(T).mean() for _, rs, T in dead if AT.is_fall({"reason": rs})])
            dg = np.concatenate([dl, dd])
            r[name] = {"healthy": float(h.mean()), "degenerate_live": float(dl.mean()),
                       "dead_values": dd.tolist(), "degenerate_with_dead": float(dg.mean()),
                       "ratio_live": float(dl.mean() / h.mean()), "ratio_with_dead": float(dg.mean() / h.mean())}
        allres[label] = r
        print(label, json.dumps({k: (v if not isinstance(v, dict) else
                                     {kk: round(vv, 3) for kk, vv in v.items() if isinstance(vv, float)})
                                 for k, v in r.items()}), flush=True)
    res["replay_gate_3x_with_reset_deaths"] = allres
    out_p.write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
