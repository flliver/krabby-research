"""Speed confound check on the low-band gains (CPU, read-only).

Question: is the new teacher's low-band advantage explained by its faster approach
(speed 1 s before the rim/edge), or does it hold at matched speed and difficulty?
Logistic regression success ~ 1 + new + d + speed (IRLS), plus a matched-speed
stratified comparison (episodes whose approach speed falls in the overlap band).
"""
import json, sys
import numpy as np

SRC = sys.argv[1]
OUT = sys.argv[2]
E = json.load(open(SRC))

ROWS = ["site_ledge_down_d03_06__omni", "site_trench_d00_03__omni", "site_trench_d03_06__omni",
        "site_ledge_down_d00_03__omni"]


def recs(who, row):
    out = []
    for es in ("es1", "es2"):
        k = f"{who}|{row}|{es}"
        if k not in E:
            return None
        for ep in E[k]["episodes"]:
            ep = dict(ep)
            ep["es"] = es
            out.append(ep)
    return out


def logit(X, y, iters=50):
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ b))
        W = p * (1 - p) + 1e-9
        H = X.T @ (X * W[:, None]) + 1e-6 * np.eye(X.shape[1])
        g = X.T @ (y - p)
        step = np.linalg.solve(H, g)
        b = b + step
        if np.abs(step).max() < 1e-8:
            break
    p = 1 / (1 + np.exp(-X @ b))
    W = p * (1 - p) + 1e-9
    cov = np.linalg.inv(X.T @ (X * W[:, None]) + 1e-6 * np.eye(X.shape[1]))
    return b, np.sqrt(np.diag(cov))


res = {}
for row in ROWS:
    a, b = recs("new", row), recs("tstar", row)
    if a is None or b is None:
        res[row] = "missing"
        continue
    rows = []
    for who, L in (("new", a), ("tstar", b)):
        for ep in L:
            sp = ep.get("speed_1s_before_rim")
            succ = bool(ep.get("completed")) and bool(ep.get("crossed"))
            rows.append((1.0 if who == "new" else 0.0, ep["tile_d"], sp, float(succ), ep["es"], ep["env"]))
    have = [r for r in rows if r[2] is not None]
    X = np.array([[1.0, r[0], r[1], r[2]] for r in have])
    y = np.array([r[3] for r in have])
    # standardise d and speed for readable coefficients
    mu, sd = X[:, 2:].mean(0), X[:, 2:].std(0)
    Xs = X.copy(); Xs[:, 2:] = (X[:, 2:] - mu) / sd
    coef, se = logit(Xs, y)
    coef0, se0 = logit(Xs[:, :3], y)
    sp_new = np.array([r[2] for r in have if r[0] == 1.0])
    sp_t = np.array([r[2] for r in have if r[0] == 0.0])
    lo, hi = max(np.percentile(sp_new, 10), np.percentile(sp_t, 10)), min(np.percentile(sp_new, 90), np.percentile(sp_t, 90))
    band = [r for r in have if lo <= r[2] <= hi]
    def rate(L):
        return (float(np.mean([r[3] for r in L])) if L else None, len(L))
    # within-teacher speed effect: success vs speed tercile
    terc = {}
    for who in (1.0, 0.0):
        L = [r for r in have if r[0] == who]
        q = np.percentile([r[2] for r in L], [33.3, 66.7])
        terc["new" if who else "tstar"] = [rate([r for r in L if r[2] <= q[0]]),
                                            rate([r for r in L if q[0] < r[2] <= q[1]]),
                                            rate([r for r in L if r[2] > q[1]])]
    res[row] = {
        "n_with_speed": len(have), "n_total": len(rows),
        "success": {"new": rate([r for r in rows if r[0] == 1.0]), "tstar": rate([r for r in rows if r[0] == 0.0])},
        "speed_median": {"new": float(np.median(sp_new)), "tstar": float(np.median(sp_t))},
        "logit_std[1,new,d,speed]": {"coef": coef.round(3).tolist(), "se": se.round(3).tolist()},
        "logit_std[1,new,d] (no speed)": {"coef": coef0.round(3).tolist(), "se": se0.round(3).tolist()},
        "overlap_band_speed": [float(lo), float(hi)],
        "overlap_band_success": {"new": rate([r for r in band if r[0] == 1.0]), "tstar": rate([r for r in band if r[0] == 0.0])},
        "within_teacher_speed_terciles(lo,mid,hi)": terc,
    }
json.dump(res, open(OUT, "w"), indent=1)
print(json.dumps(res, indent=1))
