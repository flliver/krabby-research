"""Print a compact table of ../promo_replay.json (helper)."""
import json
from pathlib import Path

d = json.loads((Path(__file__).resolve().parents[1] / "promo_replay.json").read_text())
for row, v in d.items():
    for k, r in v["kinds"].items():
        f = r["facts"]
        print(f"{row:40s} {k:10s} n={f['n']:3d} d={f['d_range'][0]:.2f}-{f['d_range'][1]:.2f} F={f['failed']:.3f} "
              f"X={f['crossed']:.3f} XnF={f['crossed_not_failed']:.3f} r>.7={f['ratio_gt_0.7']:.2f} "
              f"r<.4={f['ratio_lt_0.4']:.2f} p50={f['ratio_p50']:.2f} gR={f['ghost_reach_R']:.2f} "
              f"gH={f['ghost_reach_rhaz']:.2f} crash={f['crash']:.2f} mm={f['fall_check_mismatch']} | " +
              " ".join(f"{nm}:{r[nm]['p_up']:.2f}/{r[nm]['p_down']:.2f}({r[nm]['drift']:+.2f}±{r[nm]['drift_se'] or 0:.2f})"
                       for nm in ("CUR", "B3", "B3loc", "F19")))
