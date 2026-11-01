import pickle, json
import numpy as np
D = "/tmp/claude-1000/-home-nickmagus-krabby-krabby-research/f57d7025-4aef-4989-b72c-be2878927e96/scratchpad/b9diag/curriculum/"
S = pickle.load(open(D + "scalars.pkl", "rb"))
P = "Metrics/base_parkour/"
KINDS = ("flat", "field_sparse", "field_dense", "pits", "trench", "ledge_down", "ledge_up", "terraces",
         "snags", "straddle", "chests", "walls", "rubble", "ramps")
NS = 24

def ser(sc, tag):
    if tag not in sc:
        return None, None
    return sc[tag]

def wmean(sc, tag, lo, hi, first):
    s, v = ser(sc, tag)
    if s is None:
        return None
    r = s - first
    m = (r >= lo) & (r < hi)
    return float(np.mean(v[m])) if m.any() else None

def wsum(sc, tag, lo, hi, first):
    s, v = ser(sc, tag)
    if s is None:
        return None
    r = s - first
    m = (r >= lo) & (r < hi)
    return float(np.sum(v[m]) * NS)

out = {}
for stage in ("site", "p3a", "p3b"):
    sc = S[stage]
    first = int(sc[P + "site_level/trench"][0].min())
    last = int(sc[P + "site_level/trench"][0].max())
    n = last - first + 1
    step = 1000 if n > 3000 else 500
    edges = list(range(0, n, step)) + [n]
    st = {"first_step": first, "last_step": last, "n_its": n, "window": step, "kinds": {}}
    for k in KINDS:
        rec = {"level_first100": wmean(sc, P + f"site_level/{k}", 0, 100, first),
               "level_last100": wmean(sc, P + f"site_level/{k}", n - 100, n, first),
               "level_last10": wmean(sc, P + f"site_level/{k}", n - 10, n, first),
               "metres_last100": wmean(sc, P + f"site_metres/{k}", n - 100, n, first),
               "windows": []}
        for a, b in zip(edges[:-1], edges[1:]):
            w = {"its": [a, b], "level": wmean(sc, P + f"site_level/{k}", a, b, first),
                 "metres": wmean(sc, P + f"site_metres/{k}", a, b, first)}
            for c in ("end", "up", "down", "held", "crossed", "failed"):
                w[c] = wsum(sc, P + f"site_cnt_{c}/{k}", a, b, first)
            w["crossed_frac"] = wmean(sc, P + f"site_crossed_frac/{k}", a, b, first)
            w["fail_frac"] = wmean(sc, P + f"site_fail_frac/{k}", a, b, first)
            w["track_p50"] = wmean(sc, P + f"site_track_p50/{k}", a, b, first)
            rec["windows"].append(w)
        st["kinds"][k] = rec
    out[stage] = st
json.dump(out, open(D + "traj.json", "w"), indent=1)

# compact print
for stage, st in out.items():
    print(f"== {stage} steps {st['first_step']}..{st['last_step']} ({st['n_its']} its), window {st['window']}")
    for k, rec in st["kinds"].items():
        lv = " ".join(f"{w['level']:.2f}" if w['level'] is not None else "-" for w in rec["windows"])
        print(f"{k:13s} L0={rec['level_first100']:.2f} Lend={rec['level_last100']:.2f} m_end={rec['metres_last100']} | {lv}")
