import sys, numpy as np, json
D = sys.argv[1]
for f in [D + "/raw/episode_00.npz", D + "/site_rec/layers.npz", D + "/site_rec/crash_w00.npz", D + "/site_rec/bank_w00.npz"]:
    z = np.load(f, allow_pickle=True)
    print("==", f.split("/")[-1])
    for k in z.files:
        a = z[k]
        if a.dtype == object or a.ndim == 0:
            print(" ", k, a.dtype, a.shape, repr(a)[:400])
        else:
            print(" ", k, a.dtype, a.shape, a.reshape(-1)[:6])
