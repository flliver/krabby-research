"""STOP 1b curriculum diagnosis: fall / crossing by the episode's own tile d (B4 metres) on the U2 low-band rows and
the primaries, pilot-2 vs T* at code_sha 525161a7 (es1). Per episode the tile is the origin nearest the spawn
(readout.crossed_of's rule); d from site_rec/layers.npz tile_d; metres = readout.ladder_m(kind, d, ladder).
CPU only. Usage: cur2_eval_depth.py OUT_JSON"""
import json
import sys
from pathlib import Path

import numpy as np

CAMP = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(CAMP / "scripts"))
import readout as RO  # noqa: E402

ROWS = Path("/home/nickmagus/krabby/krabby-research/parkour/outputs/site_teacher/rows/lr")
WHO = {"pilot2": "SITE7b_pilot2", "tstar": "SITE9_tstar"}
SCEN = {"site_trench_d00_03__omni": ("trench", "b4"), "site_trench_d03_06__omni": ("trench", "b4"),
        "site_ledge_down_d00_03__omni": ("ledge_down", "b4"), "site_ledge_down_d03_06__omni": ("ledge_down", "b4"),
        "site_trench__omni": ("trench", None), "site_ledge_down__omni": ("ledge_down", None)}
EDGES = np.round(np.arange(0.0, 1.0001, 0.1), 3)


def stamp(who, sc):
    d = sorted((ROWS / WHO[who] / sc / "seed001").iterdir())
    d = [x for x in d if (x / "scenario_metrics.json").is_file()]
    return d[-1]


def episodes(st, kind, ladder):
    lay = RO._layers(st)
    org = np.asarray(lay["terrain_origins"], np.float64).reshape(-1, 3)[:, :2]
    td = np.asarray(lay["tile_d"], np.float64).reshape(-1)
    cr = np.asarray(lay["tile_cross_r"], np.float64).reshape(-1)
    out = []
    for e in RO.episode_list(st):
        i = int(e["env_index"])
        xy = RO._root_xy(st, i)
        k = int(np.argmin(np.linalg.norm(org - xy[0], axis=1)))
        r = np.linalg.norm(xy - org[k], axis=1)
        fell = e["termination_reason"] == "fall"
        out.append({"env": i, "d": float(td[k]), "metres": RO.ladder_m(kind, float(td[k]), ladder),
                    "b4_level": float(td[k]) * 9, "fell": bool(fell), "crossed": bool(r.max() >= cr[k] - 1e-12),
                    "complete": e["termination_reason"] == "schedule_complete",
                    "r_end": float(r[-1]), "t_end_s": float(len(xy)) * 0.02})
    return out


res = {"rows_root": str(ROWS), "who": WHO, "bins_d": EDGES.tolist(), "scenarios": {}}
for sc, (kind, lad) in SCEN.items():
    rec = {"kind": kind, "ladder": lad}
    for who in WHO:
        st = stamp(who, sc)
        ep = episodes(st, kind, lad)
        bins = []
        for lo, hi in zip(EDGES[:-1], EDGES[1:]):
            s = [x for x in ep if lo <= x["d"] < hi]
            if not s:
                continue
            bins.append({"d": [float(lo), float(hi)], "n": len(s),
                         "metres": [min(x["metres"] for x in s), max(x["metres"] for x in s)],
                         "fall": float(np.mean([x["fell"] for x in s])),
                         "crossed": float(np.mean([x["crossed"] for x in s])),
                         "complete_and_crossed": float(np.mean([x["complete"] and x["crossed"] for x in s]))})
        rec[who] = {"stamp": str(st), "n": len(ep), "fall": float(np.mean([x["fell"] for x in ep])), "bins": bins,
                    "episodes": ep}
    # paired by env (same seed -> same tile): fall difference by bin
    a = {x["env"]: x for x in rec["pilot2"]["episodes"]}
    b = {x["env"]: x for x in rec["tstar"]["episodes"]}
    same_tile = all(abs(a[i]["d"] - b[i]["d"]) < 1e-9 for i in a)
    pb = []
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        ids = [i for i in a if lo <= a[i]["d"] < hi]
        if not ids:
            continue
        diff = np.array([float(a[i]["fell"]) - float(b[i]["fell"]) for i in ids])
        pb.append({"d": [float(lo), float(hi)], "n": len(ids), "fall_p2_minus_tstar": float(diff.mean()),
                   "se": float(diff.std(ddof=1) / np.sqrt(len(ids))) if len(ids) > 1 else None,
                   "p2_only_falls": int(np.sum(diff > 0)), "tstar_only_falls": int(np.sum(diff < 0))})
    rec["paired_same_tiles"] = same_tile
    rec["paired_bins"] = pb
    res["scenarios"][sc] = rec

Path(sys.argv[1]).write_text(json.dumps(res, indent=1))
for sc, rec in res["scenarios"].items():
    print(sc, "same tiles", rec["paired_same_tiles"])
    for who in WHO:
        print("  ", who, "fall", round(rec[who]["fall"], 3), " | ".join(
            f"d{b['d'][0]:.1f}-{b['d'][1]:.1f} m{b['metres'][0]:.3f}-{b['metres'][1]:.3f} n{b['n']} "
            f"F{b['fall']:.2f} X{b['crossed']:.2f}" for b in rec[who]["bins"]))
    print("   paired", " | ".join(f"d{b['d'][0]:.1f} n{b['n']} dF{b['fall_p2_minus_tstar']:+.2f}"
                                  f"(se {b['se'] if b['se'] is None else round(b['se'], 2)}) "
                                  f"{b['p2_only_falls']}/{b['tstar_only_falls']}" for b in rec["paired_bins"]))
