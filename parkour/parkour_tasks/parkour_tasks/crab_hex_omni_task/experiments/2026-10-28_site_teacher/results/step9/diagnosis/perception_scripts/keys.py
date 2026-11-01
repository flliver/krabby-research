import sys, json
import numpy as np
for f in sys.argv[1:]:
    with np.load(f) as z:
        print("==", f)
        for k in z.files:
            a = z[k]
            extra = ""
            if a.ndim == 1 and a.size and a.dtype.kind in "biuf":
                extra = f" min={a.min()} max={a.max()} uniq={len(np.unique(a)) if a.size < 10**6 else '-'}"
            print("  ", k, a.shape, a.dtype, extra)
