"""PROBE S ablations on the blocker rows (CPU): what the latch and the yaw twin each contribute, and the yaw-disc
margin sensitivity, for one corridor geometry (argv[1], a key of probe_slack.variants(); default GB).

Per row: share of official crash body-steps TRUE under (raw planar), (latched planar), (yaw only), (raw | yaw),
(latched | yaw); first-crash coverage by hold class; yaw-disc margins 0.0 / 0.15 / 0.30 m: turn-hold crash
body-step coverage, turn-step exposure, and onset precision (a crash before the hold ends).
Writes ../probe_slack_ablate.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe_slack as PS  # noqa: E402

AT = PS.AT


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "GB_w1.4_lead0.5"
    PS.measure_knee()
    V = PS.variants()
    base = V[name]
    out = {"variant": name, "knee": dict(PS.KNEE), "rows": {}}
    for label, stamp in PS.BLOCKER_STAMPS.items():
        rm = json.loads((stamp / "run_meta.json").read_text())
        holds = rm["hold_labels"]
        turn_ids = [i for i, h in enumerate(holds) if h.startswith("turn")]
        eps = AT.load_episodes(stamp)
        R = PS.Ras(stamp / "site_rec" / "layers.npz")
        crash = AT.load_crash(stamp / "site_rec")
        cnt = {k: 0 for k in ("bs", "raw", "lat", "yaw", "raw_yaw", "lat_yaw", "bs_turn", "bs_move", "lat_move",
                              "raw_move")}
        ym = {m: {"bs_turn_true": 0, "turn_steps": 0, "turn_true": 0, "onsets": 0, "tp": 0} for m in (0.0, 0.15, 0.30)}
        first = {"move": [0, 0, 0], "turn": [0, 0, 0]}     # n, raw-or-yaw TRUE, latched-or-yaw TRUE
        for ep in eps:
            n = ep["n_steps"]
            if n <= 1:
                continue
            A = PS.episode_arrays(stamp, ep, crash)
            hit = PS.crash_bodysteps(ep, R, crash, n)
            nb = hit.sum(1)
            st = nb > 0
            tt = np.where(st)[0]
            turn = np.isin(A["seg"], turn_ids)
            prs = {}
            for m in (0.0, 0.15, 0.30):
                v = dict(base, yaw_margin=m)
                prs[m] = PS.predicate(R, A, v)
            pr = prs[base["yaw_margin"]]
            w = nb[tt]
            cnt["bs"] += int(w.sum())
            cnt["raw"] += int((w * pr["raw"][tt]).sum())
            cnt["lat"] += int((w * pr["lat"][tt]).sum())
            cnt["yaw"] += int((w * pr["yaw"][tt]).sum())
            cnt["raw_yaw"] += int((w * (pr["raw"] | pr["yaw"])[tt]).sum())
            cnt["lat_yaw"] += int((w * (pr["lat"] | pr["yaw"])[tt]).sum())
            mv = pr["active"][tt] & ~turn[tt]
            cnt["bs_move"] += int(w[mv].sum())
            cnt["lat_move"] += int((w * pr["lat"][tt])[mv].sum())
            cnt["raw_move"] += int((w * pr["raw"][tt])[mv].sum())
            cnt["bs_turn"] += int(w[turn[tt]].sum())
            if tt.size:
                t0 = int(tt[0])
                k = "turn" if turn[t0] else "move"
                first[k][0] += 1
                first[k][1] += int((pr["raw"] | pr["yaw"])[t0])
                first[k][2] += int((pr["lat"] | pr["yaw"])[t0])
            for m, p in prs.items():
                y = p["yaw"]
                ym[m]["bs_turn_true"] += int((w * y[tt])[turn[tt]].sum())
                ym[m]["turn_steps"] += int(turn.sum())
                ym[m]["turn_true"] += int((turn & y).sum())
                rise = np.where(y & ~np.r_[False, y[:-1]] & turn)[0]
                for r0 in rise:
                    sg = A["seg"][r0]
                    e = r0
                    while e < n and A["seg"][e] == sg:
                        e += 1
                    ym[m]["onsets"] += 1
                    ym[m]["tp"] += int(st[r0:e].any())
        bs = max(1, cnt["bs"])
        out["rows"][label] = {
            "crash_bodysteps": cnt["bs"],
            "share_raw_planar": cnt["raw"] / bs, "share_latched_planar": cnt["lat"] / bs, "share_yaw": cnt["yaw"] / bs,
            "share_raw_or_yaw": cnt["raw_yaw"] / bs, "share_latched_or_yaw": cnt["lat_yaw"] / bs,
            "moving_hold_bodysteps": cnt["bs_move"],
            "moving_share_raw_planar": cnt["raw_move"] / max(1, cnt["bs_move"]),
            "moving_share_latched_planar": cnt["lat_move"] / max(1, cnt["bs_move"]),
            "first_crash_move_n_rawyaw_latyaw": first["move"], "first_crash_turn_n_rawyaw_latyaw": first["turn"],
            "yaw_margin": {str(m): {"R_yaw": PS.KNEE["kr"] + PS.DIL + m,
                                    "turn_bodystep_share": v["bs_turn_true"] / max(1, cnt["bs_turn"]),
                                    "turn_step_exposure": v["turn_true"] / max(1, v["turn_steps"]),
                                    "onset_precision": v["tp"] / max(1, v["onsets"]), "onsets": v["onsets"]}
                           for m, v in ym.items()},
            "turn_hold_bodysteps": cnt["bs_turn"]}
        print(label, json.dumps(out["rows"][label]), flush=True)
    (PS.REPLAN / "probe_slack_ablate.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
