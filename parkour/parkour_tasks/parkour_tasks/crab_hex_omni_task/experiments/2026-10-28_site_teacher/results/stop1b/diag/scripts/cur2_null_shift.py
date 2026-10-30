"""What skill gain would T1 have needed, and does stage length matter? Re-runs T1's pinned null chain
(results/replan/scripts/t1_null_replay.py: PRODUCT loc rule, PRODUCT B4 ladder, fstar_rules ghost paths) with the
fail-vs-depth curve SHIFTED right by delta metres (x0 and x_bar both + delta: the same fail rate delta metres deeper,
i.e. a skill gain of delta at matched fail rate), at 2000 and 8000 its. Report-only sensitivity: the flat share 0.15.
CPU only. Usage: cur2_null_shift.py OUT_JSON [REPLICAS]"""
import copy
import json
import sys
from pathlib import Path

import numpy as np

CAMP = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(CAMP / "results" / "replan" / "scripts"))
import t1_null_replay as NR  # noqa: E402

FR = NR.FR
reps = int(sys.argv[2]) if len(sys.argv) > 2 else 400
doc = json.loads((CAMP / "pilot2_lines.json").read_text())
nm0 = doc["t1"]["null_model"]
FR.STM = FR.load_stm()
STM = FR.STM
ST = NR.product_ladder()
pts, sp = FR.ghost_paths(np.random.default_rng(int(nm0["pool_seeds"][0])), nm0["yaw_model"])
tf = NR._flat_times(nm0)
N_ENV = {"trench": 12, "ledge_down": 13}
out = {"replicas": reps, "n_env": N_ENV, "line_m": doc["t1"]["line_m"], "cases": []}
cases = [(dl, its, nm0["flat_share"]) for dl in (0.0, 0.025, 0.05, 0.075, 0.1, 0.125, 0.15) for its in (2000, 8000)]
cases += [(0.0, 2000, 0.15), (0.0, 8000, 0.15)]
for dl, its, flat in cases:
    nm = copy.deepcopy(nm0)
    nm["its"] = its
    nm["flat_share"] = flat
    for k in ("trench", "ledge_down"):
        nm["x0_m"][k] = nm0["x0_m"][k] + dl
        nm["x_bar_m"][k] = nm0["x_bar_m"][k] + dl
    rec = {"delta_m": dl, "its": its, "flat_share": flat, "kinds": {}}
    for kind in ("trench", "ledge_down"):
        col = NR.Column(kind, nm, (pts, sp, tf), ST, STM, float(nm["rim_offset_m"]))
        metres = [g["x_m"] for g in col.geo]
        r = NR.chain(col, nm, N_ENV[kind], reps, int(nm["chain_seed"]) + N_ENV[kind], metres)
        line = float(doc["t1"]["line_m"][kind])
        rec["kinds"][kind] = {"t1_mean_m": float(r["t1_m"].mean()), "t1_p05": float(np.quantile(r["t1_m"], 0.05)),
                              "t1_p95": float(np.quantile(r["t1_m"], 0.95)),
                              "share_meeting_line": float(np.mean(r["t1_m"] >= line)),
                              "level_mean": float(r["level"].mean()),
                              "share_level_ge_1": float(np.mean(r["level"] >= 1.0))}
    out["cases"].append(rec)
    print(json.dumps(rec), flush=True)
Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
