import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe_slack as PS  # noqa: E402

PS.measure_knee()
print(PS.KNEE)
V = PS.variants()
st = PS.BLOCKER_STAMPS["tstar_es1"]
eps = PS.AT.load_episodes(st)
R = PS.Ras(st / "site_rec" / "layers.npz")
crash = PS.AT.load_crash(st / "site_rec")
A = PS.episode_arrays(st, eps[0], crash)
t = time.time()
pr = PS.predicate(R, A, V["GB_w1.4_lead0.5"])
print("one ep one variant", time.time() - t, pr["P"].mean(), pr["raw"].mean(), pr["lat"].mean(), pr["yaw"].mean())
t = time.time()
fl = np.median(A["tz"], axis=1)
pr = PS.predicate(R, A, V["GB_w1.4_lead0.5"], shadow_h=PS.H_THR, floor=fl)
print("with shadow", time.time() - t, {h: v.mean() for h, v in pr["shadow"].items()})
