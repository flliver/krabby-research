import pickle
import numpy as np
D = "/tmp/claude-1000/-home-nickmagus-krabby-krabby-research/f57d7025-4aef-4989-b72c-be2878927e96/scratchpad/b9diag/curriculum/"
S = pickle.load(open(D + "scalars.pkl", "rb"))
P = "Metrics/base_parkour/"
for st in ("site", "p3a", "p3b"):
    s, v = S[st]["Policy/mean_noise_std"]
    print(st, "noise_std first100 %.3f last100 %.3f" % (v[:100].mean(), v[-100:].mean()))
# blockers per-level end counts at site end (level distribution sanity) and flat-share fail
sc = S["site"]
for k in ("chests", "walls"):
    e = [sc[P + f"site_cnt_end_l{L}/{k}"][1][-2000:].sum() * 24 for L in range(10)]
    print(k, "end counts by level (last 2000 its):", [int(x) for x in e])
# fail_frac for each kind last 2000 site its
for k in ("flat", "field_sparse", "field_dense", "trench", "ledge_down", "ramps"):
    print(k, "fail_frac last2000 %.3f" % sc[P + f"site_fail_frac/{k}"][1][-2000:].mean())
