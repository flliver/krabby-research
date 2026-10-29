"""Peek at one eval row: npz keys/shapes, layers.npz keys, meta, tp_row keys."""
import glob, json, sys
import numpy as np
d = sys.argv[1]
f = sorted(glob.glob(d + "/raw/episode_*.npz"))
print(len(f), "episodes")
z = np.load(f[0], allow_pickle=True)
for k in z.files:
    a = z[k]
    print(" ", k, a.shape, a.dtype, (a.ravel()[:4] if a.size else a))
L = np.load(d + "/site_rec/layers.npz", allow_pickle=True)
for k in L.files:
    a = L[k]
    print(" L", k, a.shape, a.dtype, (a.ravel()[:6] if a.size < 50 else ""))
print(open(d + "/site_rec/meta.json").read()[:3000])
t = json.load(open(d + "/tp_row.json"))
print(list(t.keys()))
